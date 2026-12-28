/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Non-quantized training on the complete device tree (FULL_DEVICE_PLAN P3 + cap lift, #851).
 *
 * Depth-limited non-quantized trees (2^max_depth <= num_leaves + 1; single GPU, scalar leaves, including categoricals,
 * keyed per-node masks via feature_fraction_bynode, lambda_l1, and path_smooth) grow as the complete device tree.
 * With cuda_plan key nonquant_deterministic, histograms accumulate in 64-bit fixed point and convert in place, so the
 * device tree is deterministic across runs, matches graph-off enqueue and device_tree:off bit for bit, and matches CPU
 * training within rounding. Budget-limited shapes keep the selective one-sync flow.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "train_harness.hpp"

#ifdef USE_CUDA
#include <cuda_runtime.h>

namespace {

using train_harness::Booster;
using train_harness::Data;
using train_harness::Dataset;
using train_harness::ScopedSwitch;
using train_harness::StderrCapture;

constexpr const char* kDet = "nonquant_deterministic:on";

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

class DeviceTreeNonquantOnCard : public testing::Test {
 protected:
  void SetUp() override {
    if (!HasCudaDevice()) {
      GTEST_SKIP() << "no CUDA device is visible";
    }
  }
};

class DeviceTreeNonquantControllerOnCard : public DeviceTreeNonquantOnCard {
 protected:
  void SetUp() override {
    DeviceTreeNonquantOnCard::SetUp();
#if CUDART_VERSION < 12040
    GTEST_SKIP() << "requires CUDA 12.4+ for non-quantized device tree";
#endif
  }
};

std::string Tail(const std::string& log) { return log.size() > 3000 ? log.substr(log.size() - 3000) : log; }

struct Shape {
  std::string name;
  std::string objective;
  int32_t rows;
  int32_t cols;
  int num_leaves;
  int max_depth;
  int rounds;
  int num_class = 1;
  std::string extra = "";
};

const std::vector<Shape>& Shapes() {
  static const std::vector<Shape> kShapes = {
      {"binary-1023-10", "binary", 30000, 20, 1023, 10, 6, 1, "min_data_in_leaf=2"},
      {"compact-255-8", "regression", 12000, 200, 255, 8, 10, 1, "feature_fraction=0.3"},
      {"deep-2047-11", "regression", 40000, 20, 2047, 11, 3, 1, "min_data_in_leaf=1"},
      {"deep-2048-11", "regression", 40000, 20, 2048, 11, 3, 1, "min_data_in_leaf=1"},
      {"deep-4095-12", "regression", 40000, 20, 4095, 12, 3, 1, "min_data_in_leaf=1"},
      {"deep-8191-13", "regression", 60000, 20, 8191, 13, 2, 1, "min_data_in_leaf=1"},
      {"fourbit-l1", "regression", 20000, 20, 127, 7, 10, 1, "max_bin=15 objective=l1"},
      {"multiclass-31-5-bag", "multiclass", 20000, 20, 31, 5, 8, 3, "num_class=3 bagging_fraction=0.7 bagging_freq=1"},
      {"reg-63-6", "regression", 20000, 30, 63, 6, 20, 1, ""},
      {"stump", "regression", 20000, 30, 63, 6, 2, 1, "min_gain_to_split=1e12"},
  };
  return kShapes;
}

const Shape& FindShape(const char* name) {
  for (const Shape& s : Shapes()) {
    if (s.name == name) return s;
  }
  throw std::runtime_error(std::string("unknown shape: ") + name);
}

std::string MakeParams(const std::map<std::string, std::string>& base, const std::string& extra = "") {
  std::map<std::string, std::string> merged = base;
  std::istringstream in(extra);
  for (std::string tok; in >> tok;) {
    const size_t eq = tok.find('=');
    if (eq != std::string::npos) merged[tok.substr(0, eq)] = tok.substr(eq + 1);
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

std::string ShapeParams(const Shape& s, const std::string& plan = "auto") {
  std::map<std::string, std::string> m = {
      {"device_type", "cuda"},
      {"objective", s.objective},
      {"quant_mode", "none"},
      {"learning_rate", "0.1"},
      {"min_data_in_leaf", "5"},
      {"seed", "7"},
      {"verbose", "-1"},
      {"cuda_plan", plan},
      {"num_leaves", std::to_string(s.num_leaves)},
      {"max_depth", std::to_string(s.max_depth)},
  };
  return MakeParams(m, s.extra);
}

Data MakeData(const std::string& objective, int32_t rows, int32_t cols, uint32_t seed = 11) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  Data data{rows, cols, std::vector<float>(static_cast<size_t>(rows) * cols), {}, std::vector<float>(rows)};
  for (int32_t r = 0; r < rows; ++r) {
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f;
    for (int32_t c = 0; c < cols; ++c) {
      float v = normal(rng);
      if (uniform(rng) < 0.03) v = nan;
      data.x[static_cast<size_t>(r) * cols + c] = v;
      const float clean = std::isnan(v) ? 0.0f : v;
      if (c == 0) x0 = clean;
      if (c == 1) x1 = clean;
      if (c == 2) x2 = clean;
    }
    const double t = x0 + 0.5 * x1 * x2 + 0.3 * normal(rng);
    if (objective == "binary") {
      data.y[r] = t > 0.0 ? 1.0f : 0.0f;
    } else if (objective == "multiclass") {
      data.y[r] = static_cast<float>((t >= -0.5) + (t >= 0.5));
    } else {
      data.y[r] = static_cast<float>(t);
    }
  }
  return data;
}

std::pair<Data, std::string> MakeMixedCatData(const std::string& objective, int32_t rows = 12000, int32_t n_num = 16,
                                              const std::vector<int>& cat_cards = {10, 30, 80}, uint32_t seed = 19) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const int32_t n_cat = static_cast<int32_t>(cat_cards.size());
  const int32_t cols = n_cat + n_num;
  std::vector<std::vector<double>> cat_eff(n_cat);
  for (int j = 0; j < n_cat; ++j) {
    std::mt19937 crng(100 + j);
    cat_eff[j].resize(cat_cards[j]);
    for (int k = 0; k < cat_cards[j]; ++k) cat_eff[j][k] = normal(crng);
  }
  Data data{rows, cols, std::vector<float>(static_cast<size_t>(rows) * cols), {}, std::vector<float>(rows)};
  std::vector<double> ts(rows, 0.0);
  for (int32_t r = 0; r < rows; ++r) {
    double eff = 0.0;
    for (int j = 0; j < n_cat; ++j) {
      std::uniform_int_distribution<int> cat_dist(0, cat_cards[j] - 1);
      const int v = cat_dist(rng);
      data.x[static_cast<size_t>(r) * cols + j] = static_cast<float>(v);
      eff += cat_eff[j][v];
    }
    float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f;
    for (int j = 0; j < n_num; ++j) {
      float v = normal(rng);
      if (uniform(rng) < 0.04) v = nan;
      data.x[static_cast<size_t>(r) * cols + n_cat + j] = v;
      const float clean = std::isnan(v) ? 0.0f : v;
      if (j == 0) n0 = clean;
      if (j == 1) n1 = clean;
      if (j == 2) n2 = clean;
    }
    if (n_num > 0) eff += n0 - 0.6 * n1 + 0.3 * n2;
    ts[r] = eff + 0.4 * normal(rng);
  }
  if (objective == "binary") {
    for (int32_t r = 0; r < rows; ++r) data.y[r] = ts[r] > 0.0 ? 1.0f : 0.0f;
  } else if (objective == "multiclass") {
    std::vector<double> sorted = ts;
    std::sort(sorted.begin(), sorted.end());
    const double q1 = sorted[rows / 3];
    const double q2 = sorted[(2 * rows) / 3];
    for (int32_t r = 0; r < rows; ++r) data.y[r] = static_cast<float>((ts[r] >= q1) + (ts[r] >= q2));
  } else {
    for (int32_t r = 0; r < rows; ++r) data.y[r] = static_cast<float>(ts[r]);
  }
  std::ostringstream cats;
  for (int j = 0; j < n_cat; ++j) {
    if (j > 0) cats << ',';
    cats << j;
  }
  return {std::move(data), "categorical_feature=" + cats.str()};
}

int CountOccurrences(const std::string& haystack, const std::string& needle) {
  int count = 0;
  for (size_t pos = 0; (pos = haystack.find(needle, pos)) != std::string::npos; pos += needle.size()) {
    ++count;
  }
  return count;
}

struct TrainResult {
  std::string model;
  std::string err;
  std::vector<double> pred;
};

TrainResult TrainDiag(const Data& data, const std::string& params, int rounds, const std::string& ds_extra = "",
                      bool predict = true, const char* debug = "diag") {
  const ScopedSwitch sw("FALCATA_DEBUG", debug);
  StderrCapture stderr_capture;
  const std::string ds_params = ds_extra.empty() ? params : (params + " " + ds_extra);
  const Dataset ds(data, ds_params);
  Booster booster(ds, params);
  booster.Update(rounds);
  TrainResult res;
  res.model = booster.Model();
  if (predict) res.pred = booster.Predict(data, C_API_PREDICT_NORMAL);
  res.err = stderr_capture.Take();
  return res;
}

// Repeats each shape 3 times in-process (sharing the CUDA context) to verify nonquant_deterministic repeatability.
TEST_F(DeviceTreeNonquantControllerOnCard, CompleteAndDeterministic) {
  for (const Shape& s : Shapes()) {
    SCOPED_TRACE(s.name);
    const Data data = MakeData(s.objective, s.rows, s.cols);
    const int expected_trees = s.rounds * s.num_class;
    std::set<std::string> models;
    std::string first_err;
    for (int run = 0; run < 3; ++run) {
      const TrainResult res = TrainDiag(data, ShapeParams(s, std::string("auto,") + kDet), s.rounds, "", false);
      models.insert(res.model);
      if (run == 0) first_err = res.err;
    }
    EXPECT_EQ(models.size(), 1u) << s.name << " produced differing models across 3 runs";
    EXPECT_EQ(CountOccurrences(first_err, "device_tree: complete depth="), expected_trees) << Tail(first_err);
    EXPECT_EQ(first_err.find("device_tree: fallback"), std::string::npos) << Tail(first_err);

    const TrainResult def = TrainDiag(data, ShapeParams(s, "auto"), s.rounds, "", false);
    EXPECT_EQ(CountOccurrences(def.err, "device_tree: complete depth="), expected_trees) << Tail(def.err);
    EXPECT_EQ(def.err.find("device_tree: fallback"), std::string::npos) << Tail(def.err);
  }
}

TEST_F(DeviceTreeNonquantControllerOnCard, GraphMatchesEnqueue) {
  for (const char* name : {"reg-63-6", "compact-255-8", "multiclass-31-5-bag", "deep-4095-12", "deep-8191-13"}) {
    SCOPED_TRACE(name);
    const Shape& s = FindShape(name);
    const Data data = MakeData(s.objective, s.rows, s.cols);
    const TrainResult no_graph =
        TrainDiag(data, ShapeParams(s, std::string("auto,device_level_graph:off,") + kDet), s.rounds, "", false);
    const TrainResult with_graph = TrainDiag(data, ShapeParams(s, std::string("auto,") + kDet), s.rounds, "", false);
    EXPECT_TRUE(no_graph.model == with_graph.model) << name << " graph vs enqueue model mismatch";
  }
}

TEST_F(DeviceTreeNonquantControllerOnCard, OffTakesOneSyncAndRemovedKeysIgnored) {
  const Shape& s = FindShape("reg-63-6");
  const Data data = MakeData(s.objective, s.rows, s.cols);
  const TrainResult off = TrainDiag(data, ShapeParams(s, "auto,device_tree:off"), s.rounds, "", false);
  EXPECT_NE(off.err.find("device_tree: fallback (plan_off) route=one_sync"), std::string::npos) << Tail(off.err);
  EXPECT_EQ(off.err.find("device_tree: complete"), std::string::npos) << Tail(off.err);

  const TrainResult removed =
      TrainDiag(data, ShapeParams(s, std::string("auto,graph_loop:off,graph_det:on,") + kDet), s.rounds, "", false);
  EXPECT_NE(removed.err.find("device_tree: complete"), std::string::npos) << Tail(removed.err);
  EXPECT_EQ(removed.err.find("device_tree: fallback"), std::string::npos) << Tail(removed.err);
  const TrainResult ref = TrainDiag(data, ShapeParams(s, std::string("auto,") + kDet), s.rounds, "", false);
  EXPECT_TRUE(removed.model == ref.model) << "removed keys changed model";
}

TEST_F(DeviceTreeNonquantControllerOnCard, FallbackReasons) {
  const Data data = MakeData("regression", 20000, 30);
  const Shape& s = FindShape("reg-63-6");
  struct Case {
    std::string extra;
    std::string token;
  };
  const std::vector<Case> cases = {
      {"num_leaves=40 max_depth=6", "(nonquant_selective) route=selective_one_sync"},
      {"feature_fraction_bynode=0.5 cuda_plan=auto,device_bynode_masks:off", "(plan_off) route=one_sync"},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.extra);
    const std::string p = MakeParams({{"device_type", "cuda"},
                                      {"objective", s.objective},
                                      {"quant_mode", "none"},
                                      {"learning_rate", "0.1"},
                                      {"min_data_in_leaf", "5"},
                                      {"seed", "7"},
                                      {"verbose", "-1"},
                                      {"cuda_plan", "auto"},
                                      {"num_leaves", "63"},
                                      {"max_depth", "6"}},
                                     c.extra);
    const TrainResult res = TrainDiag(data, p, 3, "", false);
    EXPECT_NE(res.err.find("device_tree: fallback " + c.token + "\n"), std::string::npos) << Tail(res.err);
    EXPECT_EQ(res.err.find("device_tree: complete"), std::string::npos) << Tail(res.err);
  }
}

TEST_F(DeviceTreeNonquantControllerOnCard, DeepMatchesOneSync) {
  struct Case {
    std::string extra;
    int32_t rows;
    int rounds;
  };
  const std::vector<Case> cases = {
      {"num_leaves=2048 max_depth=11 min_data_in_leaf=1", 40000, 3},
      {"num_leaves=4095 max_depth=12 min_data_in_leaf=1", 40000, 3},
      {"num_leaves=8191 max_depth=13 min_data_in_leaf=1", 60000, 2},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.extra);
    const Data data = MakeData("regression", c.rows, 20);
    const std::map<std::string, std::string> base = {
        {"device_type", "cuda"},
        {"objective", "regression"},
        {"quant_mode", "none"},
        {"learning_rate", "0.1"},
        {"seed", "7"},
        {"verbose", "-1"},
        {"cuda_plan", std::string("auto,") + kDet},
    };
    const TrainResult dt = TrainDiag(data, MakeParams(base, c.extra), c.rounds);
    EXPECT_EQ(CountOccurrences(dt.err, "device_tree: complete depth="), c.rounds) << Tail(dt.err);
    EXPECT_EQ(dt.err.find("device_tree: fallback"), std::string::npos) << Tail(dt.err);
    const TrainResult off =
        TrainDiag(data, MakeParams(base, c.extra + " cuda_plan=auto,device_tree:off," + kDet), c.rounds);
    EXPECT_EQ(off.err.find("device_tree: complete"), std::string::npos) << Tail(off.err);
    EXPECT_EQ(dt.pred, off.pred);
  }
}

TEST_F(DeviceTreeNonquantControllerOnCard, PairChunkingParity) {
  const Data data = MakeData("regression", 40000, 20);
  const std::string p = MakeParams({{"device_type", "cuda"},
                                    {"objective", "regression"},
                                    {"quant_mode", "none"},
                                    {"learning_rate", "0.1"},
                                    {"min_data_in_leaf", "1"},
                                    {"seed", "7"},
                                    {"verbose", "-1"},
                                    {"num_leaves", "4095"},
                                    {"max_depth", "12"},
                                    {"cuda_plan", std::string("auto,") + kDet}});
  const TrainResult full = TrainDiag(data, p, 2, "", true, "diag");
  const TrainResult chunk = TrainDiag(data, p, 2, "", true, "diag,vramfree=16");
  static const std::regex kChunks(R"(device_tree: scratch estimate .*?(\d+) chunks of (\d+) pairs)");
  std::smatch m;
  EXPECT_EQ(CountOccurrences(full.err, "device_tree: complete depth=12 "), 2) << Tail(full.err);
  ASSERT_TRUE(std::regex_search(full.err, m, kChunks)) << Tail(full.err);
  EXPECT_EQ(std::stoi(m[1]), 1);
  EXPECT_EQ(CountOccurrences(chunk.err, "device_tree: complete depth=12 "), 2) << Tail(chunk.err);
  ASSERT_TRUE(std::regex_search(chunk.err, m, kChunks)) << Tail(chunk.err);
  EXPECT_GT(std::stoi(m[1]), 1);
  EXPECT_EQ(chunk.pred, full.pred);
}

TEST_F(DeviceTreeNonquantOnCard, HostLevelsConstructInFixedPoint) {
  const Data data = MakeData("regression", 20000, 30);
  const std::vector<std::string> extras = {
      "num_leaves=40 max_depth=6 cuda_plan=auto",
      "num_leaves=40 max_depth=-1 cuda_plan=auto",
      "num_leaves=4095 max_depth=12 min_data_in_leaf=1 cuda_plan=auto,device_tree:off",
      "num_leaves=63 max_depth=6 cuda_plan=auto,device_tree:off",
  };
  for (const std::string& extra : extras) {
    SCOPED_TRACE(extra);
    std::map<std::string, std::string> m = {
        {"device_type", "cuda"},
        {"objective", "regression"},
        {"quant_mode", "none"},
        {"learning_rate", "0.1"},
        {"min_data_in_leaf", "5"},
        {"seed", "7"},
        {"verbose", "-1"},
    };
    const std::string base = MakeParams(m, extra);
    std::string plan = "auto";
    std::istringstream in(base);
    for (std::string tok; in >> tok;) {
      if (tok.rfind("cuda_plan=", 0) == 0) plan = tok.substr(10);
    }
    const std::string p_on = MakeParams(m, extra + " cuda_plan=" + plan + "," + kDet);
    const std::string p_off = MakeParams(m, extra + " cuda_plan=" + plan + "," + kDet + ",nonquant_host_fixed:off");
    const TrainResult on = TrainDiag(data, p_on, 3);
    const TrainResult off = TrainDiag(data, p_off, 3);
    EXPECT_NE(on.err.find("nonquant host level construct: fixed_point\n"), std::string::npos) << Tail(on.err);
    EXPECT_NE(off.err.find("nonquant host level construct: double_slot\n"), std::string::npos) << Tail(off.err);
    EXPECT_EQ(on.err.find("device_tree: complete"), std::string::npos) << Tail(on.err);
    EXPECT_EQ(on.pred, off.pred);
  }
}

TEST_F(DeviceTreeNonquantOnCard, HostFixedLeavesFloatAtomicAlone) {
  const Data data = MakeData("regression", 20000, 30);
  const std::map<std::string, std::string> base = {
      {"device_type", "cuda"},
      {"objective", "regression"},
      {"quant_mode", "none"},
      {"learning_rate", "0.1"},
      {"min_data_in_leaf", "5"},
      {"seed", "7"},
      {"verbose", "-1"},
      {"num_leaves", "40"},
      {"max_depth", "6"},
      {"cuda_plan", "auto,nonquant_hist_cost:off"},
  };
  const TrainResult on = TrainDiag(data, MakeParams(base), 3);
  EXPECT_NE(on.err.find("nonquant host level construct: double_slot\n"), std::string::npos) << Tail(on.err);
  const TrainResult off =
      TrainDiag(data, MakeParams(base, "cuda_plan=auto,nonquant_hist_cost:off,nonquant_host_fixed:off"), 3);
  EXPECT_EQ(on.pred, off.pred);
}

TEST_F(DeviceTreeNonquantControllerOnCard, GossRfAndLinearTreeEngage) {
  const Data data = MakeData("regression", 20000, 30);
  struct Case {
    std::string extra;
    bool linear = false;
  };
  const std::vector<Case> cases = {
      {"data_sample_strategy=goss", false},
      {"boosting=rf bagging_fraction=0.632 bagging_freq=1 cuda_plan=auto,forest_batched:off", false},
      {std::string("linear_tree=true cuda_plan=auto,") + kDet, true},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.extra);
    const std::map<std::string, std::string> base = {
        {"device_type", "cuda"},
        {"objective", "regression"},
        {"quant_mode", "none"},
        {"learning_rate", "0.1"},
        {"min_data_in_leaf", "5"},
        {"seed", "7"},
        {"verbose", "-1"},
        {"num_leaves", "63"},
        {"max_depth", "6"},
        {"cuda_plan", "auto"},
    };
    const TrainResult res = TrainDiag(data, MakeParams(base, c.extra), 6);
    EXPECT_EQ(CountOccurrences(res.err, "device_tree: complete depth="), 6) << Tail(res.err);
    EXPECT_EQ(res.err.find("device_tree: fallback"), std::string::npos) << Tail(res.err);
    if (c.linear) {
      const TrainResult off =
          TrainDiag(data, MakeParams(base, c.extra + " cuda_plan=auto,device_tree:off," + kDet), 6);
      EXPECT_EQ(off.err.find("device_tree: complete"), std::string::npos) << Tail(off.err);
      EXPECT_EQ(res.pred, off.pred);
    }
  }
}

TEST_F(DeviceTreeNonquantControllerOnCard, FeaturesCompleteAndParity) {
  struct Case {
    std::string id;
    std::string objective;
    std::string extra;
    bool use_cats;
    int32_t n_num;
    int num_class = 1;
  };
  const std::vector<Case> cases = {
      {"l1-reg", "regression", "lambda_l1=1.5", false, 20},
      {"l1-bin", "binary", "lambda_l1=1.5", false, 20},
      {"l1-mc", "multiclass", "num_class=3 lambda_l1=1.0", false, 20, 3},
      {"smooth-reg", "regression", "path_smooth=8.0", false, 20},
      {"smooth-bin", "binary", "path_smooth=8.0", false, 20},
      {"smooth-mc", "multiclass", "num_class=3 path_smooth=5.0", false, 20, 3},
      {"l1-smooth-reg", "regression", "lambda_l1=1.5 path_smooth=8.0", false, 20},
      {"bynode-reg", "regression", "feature_fraction_bynode=0.5", false, 24},
      {"bynode-bin", "binary", "feature_fraction_bynode=0.5", false, 24},
      {"bynode-mc", "multiclass", "num_class=3 feature_fraction_bynode=0.5", false, 24, 3},
      {"bynode-l1", "regression", "feature_fraction_bynode=0.5 lambda_l1=1.2", false, 24},
      {"bynode-smooth", "regression", "feature_fraction_bynode=0.5 path_smooth=6.0", false, 24},
      {"bynode-l1-smooth", "binary", "feature_fraction_bynode=0.5 lambda_l1=1.2 path_smooth=6.0", false, 24},
      {"cat-reg", "regression", "", true, 16},
      {"cat-bin", "binary", "", true, 16},
      {"cat-mc", "multiclass", "num_class=3", true, 16, 3},
      {"cat-l1", "regression", "lambda_l1=1.5", true, 16},
      {"cat-smooth", "binary", "path_smooth=8.0", true, 16},
      {"cat-l1-smooth", "regression", "lambda_l1=1.5 path_smooth=8.0", true, 16},
      {"cat-bynode", "binary", "feature_fraction_bynode=0.5", true, 16},
      {"cat-bynode-l1-smooth", "regression", "feature_fraction_bynode=0.5 lambda_l1=1.2 path_smooth=6.0", true, 16},
      {"pure-cat-l1-smooth", "binary", "lambda_l1=1.0 path_smooth=5.0", true, 0},
      {"cat-extra-l1-smooth", "regression", "extra_trees=true lambda_l1=1.0 path_smooth=5.0", true, 16},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.id);
    Data data;
    std::string ds_extra;
    if (c.use_cats) {
      auto pair = MakeMixedCatData(c.objective, 12000, c.n_num);
      data = std::move(pair.first);
      ds_extra = pair.second;
    } else {
      data = MakeData(c.objective, 12000, c.n_num);
    }
    const int rounds = 5;
    const int expected_trees = rounds * c.num_class;
    const std::map<std::string, std::string> base = {
        {"device_type", "cuda"},
        {"objective", c.objective},
        {"quant_mode", "none"},
        {"num_leaves", "63"},
        {"max_depth", "6"},
        {"learning_rate", "0.1"},
        {"min_data_in_leaf", "10"},
        {"seed", "7"},
        {"verbose", "-1"},
    };
    const TrainResult on = TrainDiag(data, MakeParams(base, c.extra + " cuda_plan=auto," + kDet), rounds, ds_extra);
    EXPECT_EQ(CountOccurrences(on.err, "device_tree: complete depth="), expected_trees) << Tail(on.err);
    EXPECT_EQ(on.err.find("device_tree: fallback"), std::string::npos) << Tail(on.err);

    const TrainResult nograph =
        TrainDiag(data, MakeParams(base, c.extra + " cuda_plan=auto,device_level_graph:off," + kDet), rounds, ds_extra,
                  false);
    EXPECT_EQ(CountOccurrences(nograph.err, "device_tree: complete depth="), expected_trees) << Tail(nograph.err);
    EXPECT_TRUE(nograph.model == on.model) << c.id << " graph vs enqueue model mismatch";

    const TrainResult off =
        TrainDiag(data, MakeParams(base, c.extra + " cuda_plan=auto,device_tree:off," + kDet), rounds, ds_extra);
    EXPECT_EQ(off.err.find("device_tree: complete"), std::string::npos) << Tail(off.err);
    EXPECT_TRUE(off.model == on.model) << c.id << " device_tree vs off model mismatch";
    EXPECT_EQ(on.pred, off.pred);
  }
}

TEST_F(DeviceTreeNonquantControllerOnCard, FeaturesMatchCpu) {
  struct Case {
    std::string id;
    std::string objective;
    std::string extra;
    bool use_cats;
  };
  const std::vector<Case> cases = {
      {"l1-reg", "regression", "lambda_l1=1.5", false},
      {"smooth-reg", "regression", "path_smooth=10.0", false},
      {"l1-smooth-reg", "regression", "lambda_l1=1.5 path_smooth=10.0", false},
      {"l1-smooth-bin", "binary", "lambda_l1=1.5 path_smooth=10.0", false},
      {"cat-reg", "regression", "", true},
      {"cat-bin", "binary", "", true},
      {"cat-l1-smooth-reg", "regression", "lambda_l1=1.5 path_smooth=10.0", true},
      {"cat-l1-smooth-bin", "binary", "lambda_l1=1.0 path_smooth=5.0", true},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.id);
    Data data;
    std::string ds_extra;
    if (c.use_cats) {
      auto pair = MakeMixedCatData(c.objective, 6000, 12, {8, 20});
      data = std::move(pair.first);
      ds_extra = pair.second;
    } else {
      data = MakeData(c.objective, 6000, 14);
    }
    const std::map<std::string, std::string> base = {
        {"objective", c.objective},
        {"quant_mode", "none"},
        {"num_leaves", "32"},
        {"max_depth", "5"},
        {"learning_rate", "0.15"},
        {"min_data_in_leaf", "15"},
        {"lambda_l2", "1.0"},
        {"deterministic", "true"},
        {"seed", "11"},
        {"verbose", "-1"},
    };
    const std::string p_cpu = MakeParams(base, c.extra + " device_type=cpu num_threads=1");
    const std::string p_gpu = MakeParams(base, c.extra + " device_type=cuda cuda_plan=auto," + kDet);
    const std::string ds_cpu_p = ds_extra.empty() ? p_cpu : (p_cpu + " " + ds_extra);
    const Dataset ds_cpu(data, ds_cpu_p);
    Booster cpu(ds_cpu, p_cpu);
    cpu.Update(6);
    const std::vector<double> pred_cpu = cpu.Predict(data, C_API_PREDICT_NORMAL);

    const TrainResult gpu = TrainDiag(data, p_gpu, 6, ds_extra);
    EXPECT_EQ(CountOccurrences(gpu.err, "device_tree: complete depth="), 6) << Tail(gpu.err);
    for (double v : gpu.pred) ASSERT_TRUE(std::isfinite(v));
    if (c.objective == "binary") {
      constexpr double kEps = 1e-15;
      double ll_cpu = 0.0, ll_gpu = 0.0;
      for (size_t i = 0; i < data.y.size(); ++i) {
        const double pc = std::clamp(pred_cpu[i], kEps, 1.0 - kEps);
        const double pg = std::clamp(gpu.pred[i], kEps, 1.0 - kEps);
        ll_cpu -= data.y[i] * std::log(pc) + (1.0 - data.y[i]) * std::log(1.0 - pc);
        ll_gpu -= data.y[i] * std::log(pg) + (1.0 - data.y[i]) * std::log(1.0 - pg);
      }
      ll_cpu /= static_cast<double>(data.y.size());
      ll_gpu /= static_cast<double>(data.y.size());
      EXPECT_LT(std::abs(ll_gpu - ll_cpu), 5e-3) << "gpu=" << ll_gpu << " cpu=" << ll_cpu;
    } else {
      double mse_cpu = 0.0, mse_gpu = 0.0;
      for (size_t i = 0; i < data.y.size(); ++i) {
        const double dc = pred_cpu[i] - data.y[i];
        const double dg = gpu.pred[i] - data.y[i];
        mse_cpu += dc * dc;
        mse_gpu += dg * dg;
      }
      mse_cpu /= static_cast<double>(data.y.size());
      mse_gpu /= static_cast<double>(data.y.size());
      EXPECT_LT(std::abs(mse_gpu - mse_cpu), 5e-3) << "gpu=" << mse_gpu << " cpu=" << mse_cpu;
    }
  }
}

}  // namespace

#else

TEST(DeviceTreeNonquantOnCard, DeviceChecks) { GTEST_SKIP() << "built without CUDA"; }

#endif  // USE_CUDA
