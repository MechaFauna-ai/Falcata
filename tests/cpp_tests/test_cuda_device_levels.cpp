/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * CUDA training must train the same model with or without cuda_plan key device_levels.
 *
 * The key runs the first levels of the quantized two-sync level prefix (those where the leaf budget cannot bind and
 * the children stay below max_depth) device-driven, and reads the levels back once. Where its depth bound holds, the
 * complete device tree (cuda_plan key device_tree, default on) replaces the prefix, so the prefix arms below set
 * device_tree:off; AssertSame also trains the default plan, which must match too.
 *
 * Moved from tests/python_package_test/test_cuda_device_levels.py.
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
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "train_harness.hpp"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

#ifdef USE_CUDA

using json11_internal_lightgbm::Json;
using train_harness::Booster;
using train_harness::Data;
using train_harness::Dataset;
using train_harness::ScopedSwitch;
using train_harness::StderrCapture;
using Params = std::map<std::string, std::string>;

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    cudaGetLastError();
    return false;
  }
  return true;
}

class DeviceLevelsOnCard : public testing::Test {
 protected:
  void SetUp() override {
#if CUDART_VERSION < 12040
    GTEST_SKIP() << "requires CUDA 12.4+ for device levels";
#endif
    if (!HasCudaDevice()) {
      GTEST_SKIP() << "no CUDA device is visible";
    }
  }
};

struct TempFile {
  std::string path;
  TempFile(const std::string& name, const std::string& contents) {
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

std::string JoinParams(const Params& base, const Params& extra = {}) {
  Params merged = base;
  for (const auto& [k, v] : extra) {
    merged[k] = v;
  }
  std::ostringstream out;
  bool first = true;
  for (const auto& [k, v] : merged) {
    if (!first) out << ' ';
    out << k << '=' << v;
    first = false;
  }
  return out.str();
}

Params BaseParams(const std::string& objective, int leaves, int depth, const std::string& quant,
                  const Params& extra = {}, int seed = 3) {
  Params p = {
      {"device_type", "cuda"},
      {"objective", objective},
      {"num_leaves", std::to_string(leaves)},
      {"max_depth", std::to_string(depth)},
      {"min_data_in_leaf", "10"},
      {"learning_rate", "0.1"},
      {"verbose", "-1"},
      {"quant_mode", quant},
      {"seed", std::to_string(seed)},
  };
  if (objective == "multiclass") {
    p["num_class"] = "4";
  }
  for (const auto& [k, v] : extra) {
    p[k] = v;
  }
  return p;
}

Data MakeData(int32_t rows, int32_t cols, const std::string& objective, uint32_t seed, int32_t few_bin_cols = 4,
              double nan_frac = 0.05) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_int_distribution<int> d6(0, 5);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  Data d{rows, cols, std::vector<float>(static_cast<size_t>(rows) * cols), {}, std::vector<float>(rows)};
  const int32_t split = std::max<int32_t>(0, cols - few_bin_cols);
  for (int32_t r = 0; r < rows; ++r) {
    float* row = d.x.data() + static_cast<size_t>(r) * cols;
    for (int32_t c = 0; c < split; ++c) row[c] = normal(rng);
    for (int32_t c = split; c < cols; ++c) row[c] = static_cast<float>(d6(rng));
    if (nan_frac > 0.0) {
      for (int32_t c = 0; c < cols; ++c) {
        if (u(rng) < nan_frac) row[c] = nan;
      }
    }
    const float x0 = std::isnan(row[0]) ? 0.0f : row[0];
    const float x1 = std::isnan(row[1]) ? 0.0f : row[1];
    const float x2 = std::isnan(row[2]) ? 0.0f : row[2];
    const float z = x0 + 0.5f * x1 * x2 + 0.3f * normal(rng);
    if (objective == "multiclass") {
      d.y[r] = z < -1.0f ? 0.0f : (z < 0.0f ? 1.0f : (z < 1.0f ? 2.0f : 3.0f));
    } else if (objective == "binary") {
      d.y[r] = z > 0.0f ? 1.0f : 0.0f;
    } else {
      d.y[r] = z;
    }
  }
  return d;
}

std::string TrainModel(const Data& data, const std::string& params, int rounds) {
  return train_harness::Train(data, params, rounds);
}

void AssertSame(const Params& params, const Data& data, int rounds, const std::string& base_plan = "auto") {
  const std::string off = TrainModel(data, JoinParams(params, {{"cuda_plan", base_plan + ",device_levels:off"}}),
                                     rounds);
  const std::string on = TrainModel(
      data, JoinParams(params, {{"cuda_plan", base_plan + ",device_levels:on,device_tree:off,device_level_graph:off"}}),
      rounds);
  const std::string graph = TrainModel(
      data, JoinParams(params, {{"cuda_plan", base_plan + ",device_levels:on,device_tree:off,device_level_graph:on"}}),
      rounds);
  const std::string def = TrainModel(data, JoinParams(params, {{"cuda_plan", base_plan}}), rounds);
  EXPECT_TRUE(on == off) << "device_levels:on (graph:off) diverged from device_levels:off";
  EXPECT_TRUE(graph == off) << "device_levels:on (graph:on) diverged from device_levels:off";
  EXPECT_TRUE(def == off) << "default plan diverged from device_levels:off";
}

TEST_F(DeviceLevelsOnCard, BitIdentical) {
  struct Case {
    const char* objective;
    int leaves;
    int depth;
    const char* quant;
    Params extra;
  };
  const std::vector<Case> cases = {
      {"regression", 255, 8, "stochastic", {}},
      {"binary", 511, 9, "fixedpoint", {}},
      {"multiclass", 127, 7, "fixedpoint", {}},
      {"regression", 1023, 10, "stochastic", {{"bagging_fraction", "0.5"}, {"bagging_freq", "1"}}},
      {"regression", 1024, 10, "fixedpoint", {}},
      {"regression", 100, 8, "stochastic", {}},
      {"binary", 300, 9, "stochastic", {{"bagging_fraction", "0.7"}, {"bagging_freq", "1"}}},
      {"regression", 255, 4, "stochastic", {}},
      {"regression", 255, -1, "fixedpoint", {}},
      {"binary", 255, 8, "stochastic", {{"min_data_in_leaf", "3000"}}},
      {"regression", 255, 8, "stochastic", {{"min_gain_to_split", "30.0"}}},
      {"regression", 255, 8, "fixedpoint", {{"feature_fraction", "0.5"}}},
      {"binary", 255, 8, "stochastic",
       {{"feature_fraction", "0.3"}, {"bagging_fraction", "0.5"}, {"bagging_freq", "1"}}},
      {"regression", 511, 9, "stochastic", {{"min_sum_hessian_in_leaf", "5.0"}}},
      {"regression", 255, 8, "stochastic", {{"quant_bins", "16"}}},
      {"regression", 255, 8, "stochastic", {{"max_bin", "15"}}},
  };
  const Data reg = MakeData(30011, 20, "regression", 29);
  const Data bin = MakeData(30011, 20, "binary", 29);
  const Data mc = MakeData(30011, 20, "multiclass", 29);
  for (const Case& c : cases) {
    SCOPED_TRACE(std::string(c.objective) + " L=" + std::to_string(c.leaves) + " D=" + std::to_string(c.depth) +
                 " q=" + c.quant);
    const Data& d = std::string(c.objective) == "binary" ? bin : (std::string(c.objective) == "multiclass" ? mc : reg);
    AssertSame(BaseParams(c.objective, c.leaves, c.depth, c.quant, c.extra), d, 12);
  }
}

TEST_F(DeviceLevelsOnCard, WideAndGoss) {
  const Data data = MakeData(20011, 700, "binary", 31, 300, 0.0);
  for (const char* quant : {"stochastic", "fixedpoint"}) {
    SCOPED_TRACE(quant);
    // Cross GOSS's ten-round unbagged warmup: the hessian ridge captured by the finder changes afterwards.
    AssertSame(BaseParams("binary", 255, 8, quant,
                          {{"data_sample_strategy", "goss"}, {"top_rate", "0.2"}, {"other_rate", "0.1"}}),
               data, 18);
  }
}

TEST_F(DeviceLevelsOnCard, FewValuesSampled) {
  std::mt19937 rng(41);
  std::uniform_int_distribution<int> d5(0, 4);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  constexpr int32_t kRows = 30011, kCols = 400;
  Data data{kRows, kCols, std::vector<float>(static_cast<size_t>(kRows) * kCols), {}, std::vector<float>(kRows)};
  for (int32_t r = 0; r < kRows; ++r) {
    float* row = data.x.data() + static_cast<size_t>(r) * kCols;
    float s = 0.0f;
    for (int32_t c = 0; c < kCols; ++c) {
      const float v = static_cast<float>(d5(rng));
      row[c] = v;
      if (c < 8) s += v;
    }
    data.y[r] = s + normal(rng);
  }
  for (const char* quant : {"stochastic", "fixedpoint"}) {
    SCOPED_TRACE(quant);
    AssertSame(BaseParams("regression", 1023, 10, quant, {{"feature_fraction", "0.1"}, {"min_data_in_leaf", "20"}}),
               data, 20);
  }
}

TEST_F(DeviceLevelsOnCard, HostFallbacks) {
  const Data base = MakeData(20011, 12, "regression", 37);
  AssertSame(BaseParams("regression", 255, 8, "stochastic", {{"feature_fraction_bynode", "0.5"}}), base, 8);
  AssertSame(
      BaseParams("regression", 255, 8, "stochastic", {{"interaction_constraints", "[0,1,2,3],[4,5,6,7,8,9]"}}), base,
      8);
  Data cat = base;
  std::mt19937 rng(5);
  std::uniform_int_distribution<int> d30(0, 29);
  for (int32_t r = 0; r < cat.rows; ++r) cat.x[static_cast<size_t>(r) * cat.cols] = static_cast<float>(d30(rng));
  AssertSame(BaseParams("regression", 255, 8, "stochastic", {{"categorical_feature", "0"}}), cat, 8);
}

TEST_F(DeviceLevelsOnCard, Engage) {
  const ScopedSwitch diag("FALCATA_DEBUG", "diag");
  StderrCapture err;
  const Data data = MakeData(20000, 10, "binary", 1, 0, 0.0);
  const std::string p = JoinParams(
      BaseParams("binary", 255, 8, "stochastic", {{"cuda_plan", "auto,device_levels:on,device_tree:off"}}));
  (void)TrainModel(data, p, 3);
  const std::string out = err.Take();
  EXPECT_NE(out.find("device_levels: 7 device-driven levels per tree"), std::string::npos) << out;
}

TEST_F(DeviceLevelsOnCard, FirstTreeStump) {
  const Data data = MakeData(12000, 24, "regression", 73);
  for (int mb : {15, 255}) {
    for (const char* graph : {"off", "on"}) {
      SCOPED_TRACE("max_bin=" + std::to_string(mb) + " graph=" + graph);
      const Params base =
          BaseParams("regression", 255, 8, "fixedpoint", {{"min_gain_to_split", "1e12"}, {"max_bin", std::to_string(mb)}});
      const std::vector<std::string> plans = {
          "auto,device_levels:off",
          std::string("auto,device_tree:off,device_level_graph:") + graph,
          "auto",
      };
      std::vector<std::string> models;
      for (const std::string& plan : plans) {
        const std::string p = JoinParams(base, {{"cuda_plan", plan}});
        const Dataset ds(data, p);
        Booster b(ds, p);
        b.Update(3);
        std::string err;
        const Json j = Json::parse(b.Dump(), &err);
        ASSERT_TRUE(err.empty()) << err;
        const auto& trees = j["tree_info"].array_items();
        ASSERT_EQ(trees.size(), 1u);
        EXPECT_EQ(trees[0]["num_leaves"].int_value(), 1);
        models.push_back(b.Model());
      }
      EXPECT_TRUE(models[0] == models[1]);
      EXPECT_TRUE(models[0] == models[2]);
    }
  }
}

TEST_F(DeviceLevelsOnCard, Dependencies) {
  const Data data = MakeData(30011, 24, "regression", 51);
  const std::vector<const char*> plans = {
      "pdl_level_chain:off",
      "sync_used_tasks:off",
      "sync_copy_batched:off",
      "warp_find:off",
      "fix_subtract_fused:off,fix_subtract_masked:off",
      "apply_row_batch:off,aggregate_load_first:off",
      "readback_fused:off",
      "final_map_only:off,final_readback_first:off",
  };
  for (const char* plan : plans) {
    SCOPED_TRACE(plan);
    AssertSame(BaseParams("regression", 255, 8, "fixedpoint"), data, 8, std::string("auto,") + plan);
  }
}

TEST_F(DeviceLevelsOnCard, InvalidLeavesAndTies) {
  std::mt19937 rng(53);
  std::uniform_int_distribution<int> d4(0, 3);
  constexpr int32_t kRows = 12000, kCols = 12;
  Data data{kRows, kCols, std::vector<float>(static_cast<size_t>(kRows) * kCols), {}, std::vector<float>(kRows)};
  for (int32_t r = 0; r < kRows; ++r) {
    const int x = d4(rng);
    for (int32_t c = 0; c < kCols; ++c) data.x[static_cast<size_t>(r) * kCols + c] = static_cast<float>(x);
    data.y[r] = (x == 1 || x == 2) ? 1.0f : 0.0f;
  }
  const std::vector<std::pair<int, int>> shapes = {{3, 2}, {7, 3}, {8, 4}, {16, 5}, {63, 6}, {100, 7}};
  for (const auto& [leaves, depth] : shapes) {
    SCOPED_TRACE("L=" + std::to_string(leaves) + " D=" + std::to_string(depth));
    AssertSame(BaseParams("binary", leaves, depth, "fixedpoint", {{"min_data_in_leaf", "2"}}), data, 10);
  }
}

TEST_F(DeviceLevelsOnCard, Reset) {
  const Data data = MakeData(30011, 16, "regression", 64);
  const Data data2 = MakeData(50013, 16, "regression", 65);
  auto run_reset = [&](const std::string& plan, const std::string& reset) {
    const int depth = (reset == "selective_to_bounded") ? -1 : 6;
    const std::string p = JoinParams(
        BaseParams("regression", 63, depth, "fixedpoint", {{"min_data_in_leaf", "3"}, {"cuda_plan", plan}}));
    const Dataset ds(data, p);
    Booster b(ds, p);
    b.Update(4);
    if (reset != "data") {
      b.ResetParameter("num_leaves=511 max_depth=9");
      b.Update(8);
    } else {
      const Dataset ds2(data2, p, &ds);
      b.ResetTrainingData(ds2);
      b.Update(8);
    }
    return b.Model();
  };
  for (const char* graph : {"off", "on"}) {
    for (const char* reset : {"budget", "data", "selective_to_bounded"}) {
      SCOPED_TRACE(std::string(reset) + " graph=" + graph);
      const std::string off = run_reset("auto,device_levels:off", reset);
      const std::string on = run_reset(std::string("auto,device_levels:on,device_tree:off,device_level_graph:") + graph,
                                       reset);
      const std::string def = run_reset(std::string("auto,device_level_graph:") + graph, reset);
      EXPECT_TRUE(on == off);
      EXPECT_TRUE(def == off);
    }
  }
}

TEST_F(DeviceLevelsOnCard, SampledwideUncapped) {
  std::mt19937 rng(0x5a3b1234u);
  std::uniform_int_distribution<int> d5(0, 4);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> w(40);
  for (float& v : w) v = normal(rng);
  constexpr int32_t kRows = 8000, kCols = 1200;
  Data data{kRows, kCols, std::vector<float>(static_cast<size_t>(kRows) * kCols), {}, std::vector<float>(kRows)};
  for (int32_t r = 0; r < kRows; ++r) {
    float* row = data.x.data() + static_cast<size_t>(r) * kCols;
    float s = 0.0f;
    for (int32_t c = 0; c < kCols; ++c) {
      const float v = static_cast<float>(d5(rng));
      row[c] = v;
      if (c < 40) s += v * w[c];
    }
    data.y[r] = s + normal(rng);
  }
  const Params base = BaseParams(
      "regression", 63, 6, "stochastic",
      {{"num_threads", "8"}, {"max_bin", "15"}, {"feature_fraction", "0.15"}}, 42);
  const std::string plan = "auto,pair_code5_words:off,pair_capped_rows:off";
  const std::string off = TrainModel(data, JoinParams(base, {{"cuda_plan", plan + ",device_levels:off"}}), 25);
  for (const char* graph : {"off", "on"}) {
    SCOPED_TRACE(graph);
    for (int rep = 0; rep < 3; ++rep) {
      const std::string on = TrainModel(
          data, JoinParams(base, {{"cuda_plan", plan + ",device_tree:off,device_level_graph:" + graph}}), 25);
      const std::string def =
          TrainModel(data, JoinParams(base, {{"cuda_plan", plan + ",device_level_graph:" + graph}}), 25);
      EXPECT_TRUE(on == off);
      EXPECT_TRUE(def == off);
    }
  }
}

TEST_F(DeviceLevelsOnCard, ForcedSplits) {
  const Data data = MakeData(20011, 16, "regression", 41);
  const TempFile forced("forced.json", R"({"feature": 0, "threshold": 0.0, "left": {"feature": 1, "threshold": 0.5}})");
  AssertSame(BaseParams("regression", 255, 8, "stochastic", {{"forcedsplits_filename", forced.path}}), data, 6);
}

TEST_F(DeviceLevelsOnCard, Nonquant) {
  const Data data = MakeData(12000, 16, "binary", 67);
  const Params base = BaseParams("binary", 63, 6, "none", {{"num_threads", "1"}});
  const std::string det = ",nonquant_deterministic:on";
  const std::string off = TrainModel(data, JoinParams(base, {{"cuda_plan", "auto,device_levels:off" + det}}), 6);
  for (const char* graph : {"off", "on"}) {
    SCOPED_TRACE(graph);
    EXPECT_TRUE(TrainModel(data, JoinParams(base, {{"cuda_plan", std::string("auto,device_tree:off,device_level_graph:") + graph + det}}),
                           6) == off);
    EXPECT_TRUE(TrainModel(data, JoinParams(base, {{"cuda_plan", std::string("auto,device_level_graph:") + graph + det}}),
                           6) == off);
  }
}

TEST_F(DeviceLevelsOnCard, ForestSlotsFallback) {
  const Data data = MakeData(30011, 16, "multiclass", 69);
  AssertSame(BaseParams("multiclass", 63, 6, "fixedpoint",
                        {{"boosting", "rf"}, {"bagging_fraction", "0.632"}, {"bagging_freq", "1"}}),
             data, 12, "auto,forest_group:3");
}

TEST_F(DeviceLevelsOnCard, ShallowLargeBudget) {
  const Data data = MakeData(12000, 64, "binary", 73);
  AssertSame(BaseParams("binary", 32767, 3, "fixedpoint"), data, 4);
}

TEST_F(DeviceLevelsOnCard, DeepHostContinuation) {
  constexpr int32_t kRows = 32768, kCols = 13;
  Data data{kRows, kCols, std::vector<float>(static_cast<size_t>(kRows) * kCols), {}, std::vector<float>(kRows)};
  for (int32_t r = 0; r < kRows; ++r) {
    float s = 0.0f;
    for (int32_t c = 0; c < kCols; ++c) {
      const float bit = static_cast<float>((static_cast<uint32_t>(r) >> c) & 1u);
      data.x[static_cast<size_t>(r) * kCols + c] = bit;
      s += bit * static_cast<float>(c + 1);
    }
    data.y[r] = s;
  }
  AssertSame(BaseParams("regression", 4095, 12, "fixedpoint", {{"min_data_in_leaf", "2"}, {"quant_bins", "16"}}),
             data, 4);
}

TEST_F(DeviceLevelsOnCard, SampledCodecs) {
  std::mt19937 rng(74);
  std::uniform_int_distribution<int> d5(0, 4);
  std::uniform_int_distribution<int> d6(0, 5);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  constexpr int32_t kRows = 20011, kCols = 100;
  Data data{kRows, kCols, std::vector<float>(static_cast<size_t>(kRows) * kCols), {}, std::vector<float>(kRows)};
  for (int32_t r = 0; r < kRows; ++r) {
    float* row = data.x.data() + static_cast<size_t>(r) * kCols;
    float s = 0.0f;
    for (int32_t c = 0; c < kCols; ++c) {
      const float v = static_cast<float>(c == 99 ? d6(rng) : d5(rng));
      row[c] = v;
      if (c < 8) s += v;
    }
    data.y[r] = s + normal(rng);
  }
  AssertSame(BaseParams("regression", 255, 8, "fixedpoint", {{"feature_fraction", "0.1"}, {"max_bin", "15"}}),
             data, 40, "auto,pack_radix5:on,pack_radix6:on");
}

#else

TEST(DeviceLevelsOnCard, DeviceChecks) { GTEST_SKIP() << "built without CUDA"; }

#endif  // USE_CUDA

}  // namespace
