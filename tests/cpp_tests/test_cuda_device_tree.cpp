/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Complete bounded device trees must engage, including final depth and changing sampled layouts.
 *
 * Every comparison uses one binary and identical data and parameters. The host arm disables both device controllers
 * (device_levels:off); the complete arm is the default plan (device_tree on), at any depth where
 * 2^max_depth <= num_leaves + 1. Diagnostics (FALCATA_DEBUG=diag) prove engagement on every eligible round, including
 * after graph misses, rather than merely comparing a fallback.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <Falcata/utils/json11.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "train_harness.hpp"

#ifdef USE_CUDA

#include <cuda_runtime.h>

namespace {

using json11_internal_lightgbm::Json;
using train_harness::Booster;
using train_harness::Data;
using train_harness::Dataset;
using Params = std::map<std::string, std::string>;
using Match = std::vector<std::string>;  // the capture groups of one line

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

/*! \brief Every test that trains derives from this: without a visible card it is skipped. */
template <typename Base>
class NeedsCard : public Base {
 protected:
  void SetUp() override {
    if (!HasCudaDevice()) {
      GTEST_SKIP() << "no CUDA device is visible";
    }
  }
};

class DeviceTree : public NeedsCard<testing::Test> {};

struct Case {
  Data data;
  Params params;
  int rounds;
};

std::string ParamString(const Params& params) {
  std::string out;
  for (const auto& kv : params) {
    out += kv.first + "=" + kv.second + " ";
  }
  return out;
}

void Set(Params* params, const Params& more) {
  for (const auto& kv : more) {
    (*params)[kv.first] = kv.second;
  }
}

Data Empty(int32_t rows, int32_t cols) {
  return {rows, cols, std::vector<float>(static_cast<size_t>(rows) * cols), {}, std::vector<float>(rows)};
}

/*! \brief Row i holds the low `bits` bits of i; the label weighs bit b with b + 1. */
Data BitData(int32_t rows, int bits) {
  Data data = Empty(rows, bits);
  for (int32_t r = 0; r < rows; ++r) {
    for (int b = 0; b < bits; ++b) {
      const float bit = static_cast<float>((r >> b) & 1);
      data.x[static_cast<size_t>(r) * bits + b] = bit;
      data.y[r] += bit * (b + 1);
    }
  }
  return data;
}

float At(const Data& data, int32_t row, int32_t col) { return data.x[static_cast<size_t>(row) * data.cols + col]; }

Case MakeCase(const std::string& name) {
  Case out;
  out.params = {{"objective", "regression"}, {"device_type", "cuda"}, {"num_leaves", "1024"}, {"max_depth", "10"},
                {"learning_rate", "0.001"}, {"min_data_in_leaf", "20"}, {"feature_fraction", "0.1"},
                {"quant_mode", "stochastic"}, {"seed", "42"}, {"metric", "None"},
                {"verbosity", "-1"}};
  out.rounds = 12;
  const Params exact = {{"feature_fraction", "1.0"}, {"min_data_in_leaf", "2"}, {"quant_mode", "fixedpoint"},
                        {"quant_bins", "64"}};
  if (name == "full" || name == "fullbig") {
    // All 1024 final leaves are necessary to represent this ten-bit linear target exactly. Repeated rows keep the
    // integer quantized histograms exact; the final-depth fixture must actually reach all 1024 leaves. On "fullbig"'s
    // 2^18 rows a depth-8 leaf needs 32-bit histogram bins and its depth-9 children 16-bit ones, so the bit-change
    // copy applies at the search of 256 pairs.
    out.data = BitData(name == "full" ? 65536 : 1 << 18, 10);
    Set(&out.params, exact);
    out.rounds = name == "full" ? 3 : 2;
    return out;
  }
  if (name.rfind("deep", 0) == 0) {
    // The same exact bit-linear target one to four levels deeper: every one of the 2^depth leaves (at least 16 rows
    // each) is reached, so the final level carries 1024 / 2048 splits (the shared select's widest levels) and
    // 4096 / 8192 splits (the select over global scratch).
    const int depth = std::stoi(name.substr(4));
    out.data = BitData(1 << std::max(16, depth + 4), depth);
    Set(&out.params, exact);
    Set(&out.params, {{"num_leaves", std::to_string(1 << depth)}, {"max_depth", std::to_string(depth)}});
    out.rounds = 3;
    return out;
  }
  if (name == "fivebin_wide" || name == "fivebin_wide_l1") {
    // five-bin features whose most frequent value (3, in 70% of the rows) is not the zero bin: the level
    // fix/subtract needs its most-frequent-bin fix. Every tree uses all 400 features.
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::normal_distribution<double> noise(0.0, 1.0);
    out.data = Empty(30011, 400);
    for (int32_t r = 0; r < out.data.rows; ++r) {
      double label = noise(rng);
      for (int32_t c = 0; c < out.data.cols; ++c) {
        const bool frequent = uniform(rng) < 0.7;
        const float value = frequent ? 3.0f : static_cast<float>(std::floor(uniform(rng) * 5));
        out.data.x[static_cast<size_t>(r) * out.data.cols + c] = value;
        label += c < 8 ? value : 0.0f;
      }
      out.data.y[r] = static_cast<float>(label);
    }
    out.params["feature_fraction"] = "1.0";
    if (name == "fivebin_wide_l1") {
      // the level finder's L1 / smoothing instantiations, per chunk when the search runs in pair chunks
      Set(&out.params, {{"lambda_l1", "0.7"}, {"path_smooth", "2.0"}});
    }
    out.rounds = 3;
    return out;
  }
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  std::normal_distribution<double> noise(0.0, 1.0);
  std::uniform_int_distribution<int> any_bins(3, 6);
  const int32_t cols = name == "reuse" ? 3555 : 400;
  std::vector<int> bins(cols, 5);
  if (name == "layouts") {
    for (int& b : bins) {
      b = any_bins(rng);
    }
  }
  out.data = Empty(30011, cols);
  Data& data = out.data;
  for (int32_t r = 0; r < data.rows; ++r) {
    double label = noise(rng);
    for (int32_t c = 0; c < cols; ++c) {
      const float value = static_cast<float>(std::floor(uniform(rng) * bins[c]));
      data.x[static_cast<size_t>(r) * cols + c] = value;
      label += c < 8 ? value : 0.0f;
    }
    data.y[r] = static_cast<float>(label);
  }
  Params& p = out.params;
  if (name == "layouts" || name == "reuse") {
    out.rounds = name == "reuse" ? 70 : 40;
  } else if (name == "root_offset" || name == "root_regularized") {
    // Disabling the initial average leaves a large, deterministic nonzero root output. A split records that output as
    // internal_value[0], even though its child leaf outputs still train correctly if lost.
    for (int32_t r = 0; r < data.rows; ++r) {
      float sum = 32;
      for (int c = 0; c < 8; ++c) {
        sum += At(data, r, c);
      }
      // Opposite-sign children still improve gain when the large positive root is clipped. A purely positive offset
      // with every output clipped to the same value would produce a stump instead.
      data.y[r] = name == "root_offset" ? sum : sum - At(data, r, 0) + 64 * (At(data, r, 0) - 2);
    }
    Set(&p, {{"boost_from_average", "false"}, {"quant_mode", "fixedpoint"}});
    if (name == "root_regularized") {
      Set(&p, {{"feature_fraction", "1.0"}, {"lambda_l1", "0.0"}, {"lambda_l2", "3.0"}, {"max_delta_step", "2.5"}});
    }
    out.rounds = 3;
  } else if (name == "stump") {
    p["min_gain_to_split"] = "1e12";
    out.rounds = 1;
  } else {
    static const std::map<std::string, Params> changes = {
        {"fivebin", {}},
        {"reset", {}},
        {"reset_auto_budget", {}},
        {"early", {{"min_data_in_leaf", "5000"}}},
        {"binding", {{"num_leaves", "100"}}},
        {"unbounded", {{"max_depth", "-1"}}},
        {"bynode", {{"feature_fraction_bynode", "0.5"}}},
        {"l1", {{"lambda_l1", "0.7"}}},
        {"smooth", {{"path_smooth", "3.0"}}},
        {"l1_smooth", {{"lambda_l1", "0.7"}, {"path_smooth", "3.0"}}},
        {"l1_nonquant", {{"lambda_l1", "0.7"}, {"path_smooth", "3.0"}, {"quant_mode", "none"}}},
        {"nonquant", {{"quant_mode", "none"}}},
        {"shallow", {{"num_leaves", "4"}, {"max_depth", "1"}}},
        {"two_leaf", {{"num_leaves", "2"}, {"max_depth", "1"}}},
        {"two_leaf_unbounded", {{"num_leaves", "2"}, {"max_depth", "-1"}}},
        {"two_leaf_nonquant", {{"num_leaves", "2"}, {"max_depth", "-1"}, {"quant_mode", "none"}}},
        {"l1_bynode", {{"lambda_l1", "0.7"}, {"feature_fraction_bynode", "0.5"}}},
        {"smooth_bynode", {{"path_smooth", "3.0"}, {"feature_fraction_bynode", "0.5"}}},
        {"l1_smooth_bynode", {{"lambda_l1", "0.7"}, {"path_smooth", "3.0"}, {"feature_fraction_bynode", "0.5"}}}};
    Set(&p, changes.at(name));
  }
  return out;
}

/*! \brief The capture groups of `pattern` on every line of `diag` it occurs on. */
std::vector<Match> FindAll(const std::string& diag, const std::string& pattern) {
  const std::regex re(pattern);
  std::vector<Match> out;
  std::istringstream lines(diag);
  for (std::string line; std::getline(lines, line);) {
    std::smatch match;
    if (std::regex_search(line, match, re)) {
      Match groups;
      for (size_t g = 1; g < match.size(); ++g) {
        groups.push_back(match[g]);
      }
      out.push_back(groups);
    }
  }
  return out;
}

int Count(const std::string& text, const std::string& what) {
  int count = 0;
  for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) {
    ++count;
  }
  return count;
}

bool Has(const std::string& text, const std::string& what) { return text.find(what) != std::string::npos; }

int Int(const std::string& s) { return std::stoi(s); }

std::string Tail(const std::string& log) { return log.size() > 3000 ? log.substr(log.size() - 3000) : log; }

const char* const kFallback = "device_tree: fallback \\((?!plan_off\\))";

int Fallbacks(const std::string& diag) { return static_cast<int>(FindAll(diag, kFallback).size()); }

// depth, applied_levels, splits, graph, hits, misses
std::vector<Match> Complete(const std::string& diag) {
  return FindAll(diag,
                 "device_tree: complete depth=(\\d+) applied_levels=(\\d+) splits=(\\d+) "
                 "growth_readbacks=1 host_tail=0 graph=(\\d+) hits=(\\d+) misses=(\\d+)");
}

std::vector<Match> ScratchPlans(const std::string& diag) {  // searched pairs, chunks, pairs per chunk
  return FindAll(diag, "device_tree: scratch estimate .* (\\d+) searched pairs, (\\d+) chunks of (\\d+) pairs");
}

std::vector<Json> Trees(const Booster& booster) {
  std::string error;
  const Json model = Json::parse(booster.Dump(), &error);
  EXPECT_EQ(error, "");
  return model["tree_info"].array_items();
}

int Depth(const Json& node) {
  if (node["split_index"].is_null()) {
    return 0;
  }
  return 1 + std::max(Depth(node["left_child"]), Depth(node["right_child"]));
}

struct Probed {
  std::vector<int> counts;    // leaves per tree of the device arm
  std::vector<int> depths;
  std::vector<double> roots;
  std::vector<int> budgets;   // the num_leaves the model records after each depth reset
  int rounds = 0;
  std::string diag;
};

/*! \brief Trains the case in the host arm and in the device arm, which have to agree bit for bit. */
Probed CompareArms(const std::string& name, const std::string& graph = "on", const std::string& base_plan = "auto") {
  const Case c = MakeCase(name);
  Probed out;
  out.rounds = c.rounds;
  const auto quant = c.params.find("quant_mode");
  // the two models are compared bit for bit: a non-quantized case asks for the deterministic histograms
  const std::string det = quant->second == "none" ? ",nonquant_deterministic:on" : "";
  std::vector<std::string> models;
  std::vector<std::vector<int>> counts, budgets;
  std::vector<std::vector<double>> roots;
  const train_harness::ScopedSwitch debug("FALCATA_DEBUG", "diag");
  train_harness::StderrCapture captured;
  for (const std::string& suffix : {std::string(",device_levels:off"),
                                    ",device_tree:on,device_level_graph:" + graph}) {
    Params p = c.params;
    p["cuda_plan"] = base_plan + suffix + det;
    const Dataset train(c.data, ParamString(p));
    Booster booster(train, ParamString(p));
    budgets.emplace_back();
    if (name == "reset" || name == "reset_auto_budget") {
      for (const char* bound : {"1", "10", "3", "10"}) {
        std::string reset = std::string("max_depth=") + bound;
        if (name == "reset") {
          // Config::Set auto-reduces num_leaves when omitted at a shallow depth. Preserve the explicit budget so this
          // case actually exercises complete-controller capacity/cache depth resets.
          reset += " num_leaves=" + p["num_leaves"];
        }
        booster.ResetParameter(reset);
        booster.Update(3);
        const std::vector<Match> native = FindAll(booster.Model(), "^\\[num_leaves: (\\d+)\\]$");
        EXPECT_EQ(native.size(), 1u);
        budgets.back().push_back(native.empty() ? -1 : Int(native[0][0]));
      }
    } else {
      booster.Update(c.rounds);
    }
    models.push_back(booster.Model());
    counts.emplace_back();
    roots.emplace_back();
    out.depths.clear();
    for (const Json& tree : Trees(booster)) {
      counts.back().push_back(tree["num_leaves"].int_value());
      roots.back().push_back(tree["tree_structure"]["internal_value"].number_value());
      out.depths.push_back(Depth(tree["tree_structure"]));
    }
  }
  out.diag = captured.Take();
  if (name == "root_offset" || name == "root_regularized") {
    for (size_t t = 0; t < counts[0].size(); ++t) {
      EXPECT_GT(counts[0][t], 1);
      EXPECT_GT(std::abs(roots[0][t]), 1e-6) << "host root must be nonzero to discriminate this regression";
    }
  }
  EXPECT_FALSE(models[0].empty());
  EXPECT_TRUE(models[0] == models[1]) << "host/device model bytes differ";
  EXPECT_EQ(counts[0], counts[1]);
  EXPECT_EQ(budgets[0], budgets[1]);
  out.counts = counts[1];
  out.roots = roots[1];
  out.budgets = budgets[1];
  return out;
}

/*! \brief One `device_tree: complete` line per round, each with the tree the model holds, and no fallback. */
std::vector<Match> CompleteEvents(const Probed& run) {
  const std::vector<Match> events = Complete(run.diag);
  EXPECT_EQ(events.size(), static_cast<size_t>(run.rounds)) << Tail(run.diag);
  EXPECT_EQ(Fallbacks(run.diag), 0) << Tail(run.diag);
  EXPECT_EQ(events.size(), run.counts.size());
  for (size_t i = 0; i < std::min(events.size(), run.counts.size()); ++i) {
    EXPECT_EQ(Int(events[i][2]) + 1, run.counts[i]) << i;
  }
  return events;
}

const char* const kLiveGrid = "device_tree_live_grid: pairs=(\\d+) budget=(\\d+) fix_subtract=([\\w-]+) "
"grid_x=(\\d+) copy=(\\w+) copy_grid_x=(\\d+)";
// cuda_plan key final_level_sub_in_find: the final searched level's line (its fix route; it runs no subtract)
const char* const kFinalSubInFind = "final_level_sub_in_find: pairs=(\\d+) fix=([\\w-]+)";

std::set<int> Levels(int count) {  // 1, 2, ..., 2^(count - 1)
  std::set<int> out;
  for (int level = 0; level < count; ++level) {
    out.insert(1 << level);
  }
  return out;
}

std::set<int> FirstColumn(const std::vector<Match>& lines) {
  std::set<int> out;
  for (const Match& line : lines) {
    out.insert(Int(line[0]));
  }
  return out;
}

using CaseGraph = std::tuple<const char*, const char*>;

std::string CaseGraphName(const testing::TestParamInfo<CaseGraph>& info) {
  return std::string(std::get<0>(info.param)) + "_graph_" + std::get<1>(info.param);
}

class DeviceTreeComplete : public NeedsCard<testing::TestWithParam<CaseGraph>> {};

TEST_P(DeviceTreeComplete, GrowsTheHostTree) {
  const std::string name = std::get<0>(GetParam());
  const std::string graph = std::get<1>(GetParam());
  const Probed data = CompareArms(name, graph);
  const std::vector<Match> events = CompleteEvents(data);
  ASSERT_FALSE(events.empty());
  if (name == "full") {
    EXPECT_EQ(data.counts, std::vector<int>(data.rounds, 1024));
    EXPECT_EQ(data.depths, std::vector<int>(data.rounds, 10));
    for (const Match& e : events) {
      EXPECT_EQ(Int(e[1]), 10);
    }
  } else if (name.rfind("deep", 0) == 0) {
    const int depth = std::stoi(name.substr(4));
    EXPECT_EQ(data.counts, std::vector<int>(data.rounds, 1 << depth));
    EXPECT_EQ(data.depths, std::vector<int>(data.rounds, depth));
    for (const Match& e : events) {
      EXPECT_EQ(Int(e[0]), depth);
      EXPECT_EQ(Int(e[1]), depth);
    }
    // the widest search's scratch fits the memory budget: one chunk per level, reported once
    const std::string widest = std::to_string(1 << (depth - 2));
    const std::vector<Match> estimates = FindAll(
        data.diag, "device_tree: scratch estimate .* for max_depth " + std::to_string(depth) +
                       ", (\\d+) searched pairs, (\\d+) chunks of (\\d+) pairs");
    EXPECT_EQ(estimates, (std::vector<Match>{{widest, "1", widest}})) << Tail(data.diag);
    // the live-grid route of every enqueued level that runs the fix/subtract; at the default budget these narrow
    // levels stay under it (DeviceTreeDeepLiveGrid runs them live). The final searched level (2^(depth-2) pairs) runs
    // no subtract by default (cuda_plan key final_level_sub_in_find: the warp finder computes parent - smaller
    // itself), so it reports its own line instead of a live-grid one.
    EXPECT_EQ(FirstColumn(FindAll(data.diag, kLiveGrid)), Levels(depth - 2));
    const std::vector<Match> final_level = FindAll(data.diag, kFinalSubInFind);
    EXPECT_EQ(FirstColumn(final_level), (std::set<int>{1 << (depth - 2)}));
    for (const Match& f : final_level) {
      EXPECT_EQ(f[1], "none");  // no feature of these fixtures needs the fix
    }
    if (name == "deep11") {
      // final_level_sub_in_find:off: the fix/subtract of every level, up to the 2^(depth-2)-pair search
      const Probed sub = CompareArms(name, graph, "auto,final_level_sub_in_find:off");
      CompleteEvents(sub);
      EXPECT_EQ(sub.counts, data.counts);
      EXPECT_EQ(FirstColumn(FindAll(sub.diag, kLiveGrid)), Levels(depth - 1));
      EXPECT_TRUE(FindAll(sub.diag, kFinalSubInFind).empty());
    }
  } else if (name == "reset") {
    EXPECT_EQ(data.budgets, std::vector<int>(4, 1024));
    std::vector<int> bounds, expected;
    for (const int bound : {1, 10, 3, 10}) {
      expected.insert(expected.end(), 3, bound);
    }
    for (const Match& e : events) {
      bounds.push_back(Int(e[0]));
    }
    EXPECT_EQ(bounds, expected);
    ASSERT_EQ(events.size(), data.depths.size());
    for (size_t i = 0; i < events.size(); ++i) {
      EXPECT_LE(data.depths[i], Int(events[i][0]));
    }
  } else if (name == "early") {
    for (const Match& e : events) {
      EXPECT_GT(Int(e[1]), 0);
      EXPECT_LT(Int(e[1]), 10);
    }
  } else if (name == "stump") {
    EXPECT_EQ(data.counts, std::vector<int>{1});
    EXPECT_EQ(Int(events[0][1]), 0);
  } else if (name == "two_leaf" || name == "two_leaf_unbounded") {
    EXPECT_EQ(data.counts, std::vector<int>(data.rounds, 2));
    for (const Match& e : events) {
      EXPECT_EQ((Match{e[0], e[1], e[2]}), (Match{"1", "1", "1"}));
    }
  } else if (name == "layouts" && graph == "on") {
    // Every tree samples another layout (column count, joint sizes, task counts). By default (cuda_plan key
    // device_graph_indirect) the captured kernels read those values from the per-tree graph params and the graph key
    // holds their buckets only, so the trees replay a few graphs instead of capturing one each.
    const int hits = Int(events.back()[4]);
    const int misses = Int(events.back()[5]);
    EXPECT_LT(misses, 9);
    EXPECT_GT(hits, misses);
    EXPECT_FALSE(Has(data.diag, "graphs off"));
    // device_graph_indirect:off keys the exact layout: exceed the ordinary prefix's nine-miss cutoff and still
    // require every complete tree.
    const Probed exact = CompareArms(name, graph, "auto,device_graph_indirect:off");
    const std::vector<Match> exact_events = Complete(exact.diag);
    ASSERT_EQ(exact_events.size(), static_cast<size_t>(exact.rounds)) << Tail(exact.diag);
    EXPECT_EQ(Fallbacks(exact.diag), 0);
    EXPECT_EQ(exact.counts, data.counts);
    EXPECT_GE(Int(exact_events.back()[5]), 9);
    EXPECT_FALSE(Has(exact.diag, "graphs off"));
  } else if (name == "reuse" && graph == "on") {
    // Five-bin sampled columns spread over several original partitions. The final whole-row code-word launch stays
    // invariant while the preliminary per-partition maxima change with each sample.
    EXPECT_GT(Int(events.back()[4]), 0);
    EXPECT_FALSE(Has(data.diag, "graphs off"));
    const std::vector<Match> layouts =
        FindAll(data.diag, "device_tree: layout partcols=(\\d+) partjoint=(\\d+) construct=(\\d+)");
    ASSERT_EQ(layouts.size(), static_cast<size_t>(data.rounds));
    ASSERT_EQ(events.size(), layouts.size());
    std::set<std::string> columns;
    bool word_launch = false;
    bool reused = false;
    for (size_t i = 0; i < layouts.size(); ++i) {
      columns.insert(layouts[i][0]);
      word_launch = word_launch || layouts[i][2] == "4";
      reused = reused || (i > 0 && layouts[i][0] != layouts[i - 1][0] && Int(events[i][4]) > Int(events[i - 1][4]));
    }
    EXPECT_GT(columns.size(), 1u);
    EXPECT_TRUE(word_launch);
    EXPECT_TRUE(reused) << "no graph reuse across changing preliminary partition maxima";
  }
  if (graph == "off") {
    for (const Match& e : events) {
      EXPECT_EQ(Int(e[3]), 0);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Cases, DeviceTreeComplete,
    testing::Combine(testing::Values("fivebin", "full", "deep11", "deep12", "deep13", "deep14", "early", "stump",
                                     "shallow", "layouts", "reuse", "reset", "bynode", "nonquant",
                                     // the level finders' L1 / path-smoothing instantiations (quantized,
                                     // non-quantized, and with per-node masks) and quantized stumps (depth 1)
                                     "l1", "smooth", "l1_smooth", "l1_nonquant", "l1_bynode", "smooth_bynode",
                                     "l1_smooth_bynode", "two_leaf", "two_leaf_unbounded"),
                     testing::Values("off", "on")),
    CaseGraphName);

class DeviceTreeDeepLiveGrid : public NeedsCard<testing::TestWithParam<CaseGraph>> {};

// device_tree_live_grid:1 (a budget of one block per SM) at depth 11 / 12: the widest searches (256 and 512 pairs, and
// 1024 at depth 12) run the live fix/subtract and the live bit-change copy, with the host flow's model bytes.
TEST_P(DeviceTreeDeepLiveGrid, RunsTheWidestSearchLive) {
  const std::string name = std::get<0>(GetParam());
  const int depth = std::stoi(name.substr(4));
  // final_level_sub_in_find and hist_subtract_vec4 off so the widest search level (2^(depth-2) pairs) still launches
  // the 1-bin-per-thread subtract/copy kernels whose live-grid routing this test exercises.
  const Probed data = CompareArms(name, std::get<1>(GetParam()),
                          "auto,device_tree_live_grid:1,final_level_sub_in_find:off,hist_subtract_vec4:off");
  const std::vector<Match> events = FindAll(data.diag, "device_tree: complete depth=(\\d+) applied_levels=(\\d+) ");
  EXPECT_EQ(events.size(), static_cast<size_t>(data.rounds));
  for (const Match& e : events) {
    EXPECT_EQ(e, (Match{std::to_string(depth), std::to_string(depth)}));
  }
  EXPECT_EQ(data.counts, std::vector<int>(data.rounds, 1 << depth));
  std::map<int, std::pair<std::string, std::string>> live;
  for (const Match& line : FindAll(data.diag, kLiveGrid)) {
    const int pairs = Int(line[0]), budget = Int(line[1]), grid_x = Int(line[3]), copy_grid_x = Int(line[5]);
    EXPECT_EQ(line[2].rfind("live", 0) == 0, grid_x * pairs > budget) << pairs << " " << line[2];
    EXPECT_EQ(line[4] == "live", copy_grid_x * pairs > budget) << pairs << " " << line[4];
    live[pairs] = {line[2], line[4]};
  }
  ASSERT_FALSE(live.empty()) << Tail(data.diag);
  EXPECT_EQ(live.rbegin()->first, 1 << (depth - 2));
  EXPECT_EQ(live.rbegin()->second, std::make_pair(std::string("live-subtract"), std::string("live")));
}

INSTANTIATE_TEST_SUITE_P(Cases, DeviceTreeDeepLiveGrid,
                         testing::Combine(testing::Values("deep11", "deep12"), testing::Values("off", "on")),
                         CaseGraphName);

struct LiveGrid {
  const char* name;
  const char* data;
  const char* extra;
  int budget;
  std::set<std::string> expect;
};

class DeviceTreeLiveGrid : public NeedsCard<testing::TestWithParam<std::tuple<LiveGrid, const char*>>> {};

// cuda_plan key device_tree_live_grid: a level whose worst-case launch (grid_x * pairs blocks) exceeds
// device_tree_live_grid blocks per SM runs the fix/subtract and the bit-change copy over its live pairs. The diag line
// of every enqueued level (direct or captured) names the route; the run compares the complete tree's model bytes with
// the host flow's.
TEST_P(DeviceTreeLiveGrid, TakesTheExpectedRoute) {
  const LiveGrid& config = std::get<0>(GetParam());
  // final_level_sub_in_find and hist_subtract_vec4 off so every searched level has separate fix/subtract and
  // bit-change copy routing to check, except when the used-feature kernel fuses both.
  const Probed data = CompareArms(config.data, std::get<1>(GetParam()),
                          "auto,device_tree_live_grid:" + std::to_string(config.budget) +
                              ",final_level_sub_in_find:off,hist_subtract_vec4:off" + config.extra);
  EXPECT_EQ(Count(data.diag, "device_tree: complete"), data.rounds);
  EXPECT_EQ(Fallbacks(data.diag), 0);
  const std::vector<Match> lines = FindAll(data.diag, kLiveGrid);
  ASSERT_FALSE(lines.empty()) << Tail(data.diag);
  std::set<std::string> routes;
  for (const Match& line : lines) {
    const int pairs = Int(line[0]), budget = Int(line[1]), grid_x = Int(line[3]), copy_grid_x = Int(line[5]);
    const std::string fix = line[2], copy = line[4];
    EXPECT_EQ(budget == 0, config.budget == 0);
    if (fix != "fused") {
      const bool live_fix = fix == "live-masked" || fix == "live-subtract" || fix == "warp-live";
      EXPECT_EQ(live_fix, budget > 0 && grid_x * pairs > budget) << pairs << " " << fix;
    }
    if (copy != "fused") {
      EXPECT_EQ(copy == "live", budget > 0 && copy_grid_x * pairs > budget) << pairs << " " << copy;
    }
    routes.insert(fix);
    routes.insert("copy-" + copy);
    if (copy == "live" && pairs == 256) {
      routes.insert("copy-live-at-256");
    }
  }
  if (config.expect.count("no-live") > 0) {
    for (const std::string& route : routes) {
      EXPECT_FALSE(Has(route, "live")) << route;
    }
  } else if (config.expect.count("fused") > 0) {
    EXPECT_EQ(routes, (std::set<std::string>{"fused", "copy-fused"}));
  } else {
    for (const std::string& route : config.expect) {
      EXPECT_EQ(routes.count(route), 1u) << route;
    }
  }
}

const LiveGrid kLiveGrids[] = {
    // no need-fix feature: the plain subtract, live (with the copy) at the 256-pair level only
    {"full", "full", "", 1, {"live-subtract", "copy-live"}},
    // the bit-change copy applies at the 256-pair level, which runs live
    {"fullbig", "fullbig", "", 1, {"live-subtract", "copy-live-at-256"}},
    // need-fix features and every feature sampled: warp fix/subtract uses a live grid above the budget
    {"wide", "fivebin_wide", "", 1, {"warp-live", "copy-live"}},
    {"wide_unmasked", "fivebin_wide", ",fix_subtract_masked:off", 1, {"live-subtract", "copy-live"}},
    // under the budget everywhere, or the key off: the batched kernels only
    {"wide_under_budget", "fivebin_wide", "", 4096, {"no-live"}},
    {"wide_key_off", "fivebin_wide", "", 0, {"no-live"}},
    // a sampled layout (feature_fraction 0.1, <= 8 bins) takes the fused used-feature fix/subtract and copy
    {"layouts", "layouts", "", 1, {"fused"}},
};

std::string LiveGridName(const testing::TestParamInfo<std::tuple<LiveGrid, const char*>>& info) {
  return std::string(std::get<0>(info.param).name) + "_graph_" + std::get<1>(info.param);
}

INSTANTIATE_TEST_SUITE_P(Cases, DeviceTreeLiveGrid,
                         testing::Combine(testing::ValuesIn(kLiveGrids), testing::Values("off", "on")), LiveGridName);

// Outside the depth bound the selective device levels grow the tree up to its first binding level (one hand-off line
// per tree); unsupported configurations use the host flow; the reason line names why and which controller grew the
// trees, once.
TEST_F(DeviceTree, UnsupportedConfigurationsSayWhichFlowRuns) {
  const std::vector<std::tuple<const char*, const char*, std::string>> cases = {
      // selective trees: the device levels up to the first binding level, then the host's selective loop
      {"binding", "auto,selective_r3_device:off", "selective hand-off"},
      {"unbounded", "auto,selective_r3_device:off", "selective hand-off"},
      // ... or, by default from 16 leaves (cuda_plan key selective_r3_device), the device's own selective loop
      {"binding", "auto", "selective_r3_device"},
      {"unbounded", "auto", "selective_r3_device"},
      // per-node masks drawn on the host: the host flow
      {"bynode", "auto,device_bynode_masks:off", "(plan_off) route=host_two_sync prefix=bynode_host_masks"},
      // non-quantized stumps keep the classic loop
      {"two_leaf_nonquant", "auto", "(num_leaves_le_2) route=classic"}};
  for (const auto& [name, plan, line] : cases) {
    SCOPED_TRACE(std::string(name) + " " + plan);
    const Probed data = CompareArms(name, "on", plan);
    const std::vector<Match> hand_offs =
        FindAll(data.diag, "device_tree: selective hand-off at level \\d+ \\((binding|complete)\\)");
    const std::vector<Match> r3 =
        FindAll(data.diag, "selective_r3_device: complete r1_levels=\\d+ r3_levels=\\d+ bodies=\\d+ splits=(\\d+) ");
    if (line == "selective hand-off") {
      EXPECT_EQ(hand_offs.size(), static_cast<size_t>(data.rounds)) << Tail(data.diag);
      EXPECT_TRUE(r3.empty()) << Tail(data.diag);
      EXPECT_EQ(Fallbacks(data.diag), 0) << Tail(data.diag);
    } else if (line == "selective_r3_device") {
      // every tree is grown to its leaf budget on the device: its own line with the tree's splits, no hand-off
      std::vector<int> leaves;
      for (const Match& m : r3) {
        leaves.push_back(Int(m[0]) + 1);
      }
      EXPECT_EQ(leaves, data.counts) << Tail(data.diag);
      EXPECT_TRUE(hand_offs.empty()) << Tail(data.diag);
      EXPECT_EQ(Fallbacks(data.diag), 0) << Tail(data.diag);
    } else {
      EXPECT_EQ(Fallbacks(data.diag), line.rfind("(plan_off)", 0) == 0 ? 0 : 1) << Tail(data.diag);
      EXPECT_TRUE(Has(data.diag, "device_tree: fallback " + line + "\n")) << Tail(data.diag);
    }
    EXPECT_FALSE(Has(data.diag, "device_tree: complete"));
  }
}

/*! \brief The model of the case under FALCATA_DEBUG=`debug`, and what it reported. */
std::pair<std::string, std::string> Train(const Case& c, const std::string& debug) {
  const train_harness::ScopedSwitch debug_switch("FALCATA_DEBUG", debug.c_str());
  train_harness::StderrCapture captured;
  const std::string model = train_harness::Train(c.data, ParamString(c.params), c.rounds);
  return {model, captured.Take()};
}

// FALCATA_DEBUG=vramfree=2 at depth 13: the tree's fixed scratch alone (descriptors, slots, journal, the global
// select's scratch) exceeds the 2 MiB "free", so not even one searched pair per chunk fits. The host level loop grows
// the trees, with the complete device tree's model bytes.
TEST_F(DeviceTree, ScratchTooLargeFallsBackToTheHostLoop) {
  const Case c = MakeCase("deep13");
  const auto [capped, diag] = Train(c, "diag,vramfree=2");
  EXPECT_EQ(FindAll(diag,
                    "device_tree: scratch too large: max_depth 13 needs [\\d.]+ MiB at one searched pair per chunk, "
                    "[\\d.]+ MiB free \\(budget half\\): host level loop")
                .size(),
            1u)
      << Tail(diag);
  EXPECT_EQ(Count(diag, "device_tree: fallback (scratch_too_large) route=host_two_sync\n"), 1) << Tail(diag);
  EXPECT_EQ(Count(diag, "device_tree: fallback ("), 1) << Tail(diag);
  EXPECT_FALSE(Has(diag, "device_tree: complete"));
  const auto [device, device_diag] = Train(c, "diag");
  EXPECT_EQ(Count(device_diag, "device_tree: complete"), c.rounds);
  EXPECT_EQ(capped, device);
}

class DeviceTreePairChunks : public NeedsCard<testing::TestWithParam<CaseGraph>> {};

// FALCATA_DEBUG=vramfree=2 (6 at depth 13) leaves a few MiB "free": the widest search's per-pair scratch (finder
// output, bit-change scratch, bynode rows) does not fit half of it, so each wide level's fix/subtract and find run over
// pair chunks. The complete tree still grows every tree, with the prefix's and the host flow's model bytes (the chunk
// boundary changes no float result).
TEST_P(DeviceTreePairChunks, MatchThePrefixAndTheHostFlow) {
  const std::string name = std::get<0>(GetParam());
  const Case c = MakeCase(name);
  // deep13's fixed scratch alone is over 2 MiB: 6 MiB leaves room for 8 chunks
  const std::string debug = std::string("diag,vramfree=") + (name == "deep13" ? "6" : "2");
  std::vector<std::string> models;
  std::string diag;
  for (const std::string& plan : {std::string("auto,device_level_graph:") + std::get<1>(GetParam()),
                                  std::string("auto,device_tree:off"), std::string("auto,device_levels:off")}) {
    Case arm = c;
    arm.params["cuda_plan"] = plan;
    const auto [model, arm_diag] = Train(arm, debug);
    models.push_back(model);
    diag += arm_diag;
  }
  EXPECT_TRUE(models[0] == models[1]) << "chunked complete tree and prefix model bytes differ";
  EXPECT_TRUE(models[0] == models[2]) << "chunked complete tree and host model bytes differ";
  const std::vector<Match> plans = ScratchPlans(diag);
  ASSERT_EQ(plans.size(), 1u) << Tail(diag);
  const int pairs = Int(plans[0][0]), chunks = Int(plans[0][1]), chunk = Int(plans[0][2]);
  EXPECT_GT(chunks, 1);
  EXPECT_LT(chunk, pairs);
  EXPECT_EQ(chunks, (pairs + chunk - 1) / chunk);
  EXPECT_EQ(Count(diag, "device_tree: complete"), c.rounds);
  EXPECT_EQ(Fallbacks(diag), 0) << Tail(diag);
  if (name == "bynode") {
    // the device masks in the chunk's row slots (1 + 2 * chunk pairs)
    EXPECT_TRUE(Has(diag, "row_slots=" + std::to_string(1 + 2 * chunk))) << Tail(diag);
  }
}

INSTANTIATE_TEST_SUITE_P(Cases, DeviceTreePairChunks,
                         testing::Combine(testing::Values("deep12", "deep13", "bynode", "fivebin_wide",
                                                          "fivebin_wide_l1"),
                                          testing::Values("off", "on")),
                         CaseGraphName);

// The L1 / smoothing level find over pair chunks (vramfree=2) gives the unchunked complete tree's model bytes.
TEST_F(DeviceTree, PairChunksWithL1MatchUnchunked) {
  const Case c = MakeCase("fivebin_wide_l1");
  const auto [chunked, diag] = Train(c, "diag,vramfree=2");
  const std::vector<Match> plans = ScratchPlans(diag);
  ASSERT_EQ(plans.size(), 1u) << Tail(diag);
  EXPECT_GT(Int(plans[0][1]), 1);
  EXPECT_EQ(Count(diag, "device_tree: complete"), c.rounds);
  const auto [whole, whole_diag] = Train(c, "diag");
  for (const Match& plan : ScratchPlans(whole_diag)) {
    EXPECT_EQ(Int(plan[1]), 1) << Tail(whole_diag);
  }
  EXPECT_EQ(Count(whole_diag, "device_tree: complete"), c.rounds);
  EXPECT_EQ(chunked, whole);
}

TEST_F(DeviceTree, RunsWithoutItsOptionalKernels) {
  for (const std::string plan : {"auto,fused_root_hist:off", "auto,pdl_level_chain:off", "auto,skip_empty_tail:off"}) {
    SCOPED_TRACE(plan);
    const Probed data = CompareArms("fivebin", "on", plan);
    EXPECT_EQ(Count(data.diag, "device_tree: complete"), data.rounds);
    EXPECT_EQ(Fallbacks(data.diag), 0);
    // the arms have to agree on grown trees, not on stumps
    ASSERT_FALSE(data.counts.empty());
    for (const int leaves : data.counts) {
      EXPECT_GT(leaves, 1);
    }
  }
}

class DeviceTreeRootOutput : public NeedsCard<testing::TestWithParam<CaseGraph>> {};

TEST_P(DeviceTreeRootOutput, IsKept) {
  const Probed data = CompareArms(std::get<0>(GetParam()), std::get<1>(GetParam()));
  for (const double root : data.roots) {
    EXPECT_GT(std::abs(root), 1e-6);
  }
  EXPECT_EQ(Count(data.diag, "device_tree: complete"), data.rounds);
  EXPECT_EQ(Fallbacks(data.diag), 0);
}

INSTANTIATE_TEST_SUITE_P(Cases, DeviceTreeRootOutput,
                         testing::Combine(testing::Values("root_offset", "root_regularized"),
                                          testing::Values("off", "on")),
                         CaseGraphName);

// No searchable feature is unreachable for the CUDA learner: the booster grows the one-leaf tree itself when the
// Dataset keeps no feature, and otherwise every tree's feature sample keeps at least one. Pin that: one identical
// one-leaf model under every controller, quantized or not, and no learner report at all.
TEST_F(DeviceTree, ADatasetWithoutFeaturesGrowsOneLeafEverywhere) {
  Case c = MakeCase("fivebin");
  std::fill(c.data.x.begin(), c.data.x.end(), 1.0f);  // every feature constant: the Dataset keeps none
  const train_harness::ScopedSwitch debug("FALCATA_DEBUG", "diag");
  train_harness::StderrCapture captured;
  std::vector<std::string> models;
  for (const std::string plan : {"auto", "auto,device_levels:off", "auto,device_tree:off"}) {
    for (const std::string quant : {"stochastic", "none"}) {
      Params p = c.params;
      p["quant_mode"] = quant;
      p["cuda_plan"] = plan + (quant == "none" ? ",nonquant_deterministic:on" : "");  // compared bit for bit
      const Dataset train(c.data, ParamString(p));
      Booster booster(train, ParamString(p));
      booster.Update(3);
      const std::vector<Json> trees = Trees(booster);
      EXPECT_EQ(trees.size(), 1u);
      for (const Json& tree : trees) {
        EXPECT_EQ(tree["num_leaves"].int_value(), 1);
      }
      // the trees only: the parameter block names each run's quant_mode and plan
      const std::string model = booster.Model();
      models.push_back(model.substr(0, model.find("\nparameters:")));
    }
  }
  const std::string diag = captured.Take();
  ASSERT_EQ(models.size(), 6u);
  for (const std::string& model : models) {
    EXPECT_EQ(model, models[0]) << "plans grow different trees without a feature";
  }
  EXPECT_TRUE(FindAll(diag, "device_tree: (complete|fallback)").empty()) << Tail(diag);
}

// A depth-only reset to one automatically reduces the native leaf budget to two. Later depth-only resets do not raise
// it again: this is the documented Config::Set adjustment. Two-leaf trees are complete device trees of depth 1 whatever
// max_depth says.
TEST_F(DeviceTree, ResetWithAnAutomaticLeafBudget) {
  for (const char* graph : {"off", "on"}) {
    SCOPED_TRACE(graph);
    const Probed data = CompareArms("reset_auto_budget", graph);
    EXPECT_EQ(data.budgets, std::vector<int>(4, 2));
    EXPECT_EQ(data.counts.size(), 12u);
    EXPECT_EQ(data.rounds, 12);
    for (size_t i = 0; i < data.counts.size(); ++i) {
      EXPECT_LE(data.counts[i], 2);
      EXPECT_LE(data.depths[i], 1);
    }
    EXPECT_EQ(FindAll(data.diag, "device_tree: complete depth=(\\d+) "), std::vector<Match>(12, Match{"1"}));
    EXPECT_EQ(Fallbacks(data.diag), 0);
  }
}

struct Snapshot {
  bool empty = false;
  std::string model;
  std::vector<double> scores;
};

/*! \brief Positions where two score vectors are not within 1e-12 of each other; not-a-number never is. */
size_t Differing(const std::vector<double>& a, const std::vector<double>& b) {
  size_t differing = 0;
  for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
    differing += !(std::abs(a[i] - b[i]) <= 1e-12);
  }
  return differing;
}

TEST(DeviceTreeScores, ANotANumberCountsAsDiffering) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(Differing({1.0, 2.0}, {1.0, nan}), 1u);
  EXPECT_EQ(Differing({nan}, {nan}), 1u);
  EXPECT_EQ(Differing({1.0, 2.0}, {1.0, 2.0}), 0u);
}

/*! \brief The model and the training scores, which have to be the scores the host predicts from that model. */
Snapshot TakeSnapshot(const Booster& booster, const Data& data, bool empty = false) {
  Snapshot out{empty, booster.Model(), booster.TrainScores()};
  const std::vector<double> predicted = booster.Predict(data, C_API_PREDICT_RAW_SCORE);
  EXPECT_EQ(out.scores.size(), predicted.size());
  EXPECT_EQ(Differing(out.scores, predicted), 0u) << "live training scores differ from the model's predictions";
  return out;
}

void ExpectSame(const std::vector<Snapshot>& host, const std::vector<Snapshot>& device) {
  ASSERT_EQ(host.size(), device.size());
  for (size_t i = 0; i < host.size(); ++i) {
    EXPECT_EQ(host[i].empty, device[i].empty) << "stage " << i;
    EXPECT_TRUE(host[i].model == device[i].model) << "model bytes differ at stage " << i;
    EXPECT_TRUE(host[i].scores == device[i].scores) << "training scores differ at stage " << i;
  }
}

// the host flow vs the complete device tree (the default; outside its bound, the device_levels prefix)
const char* const kControllers[] = {"device_levels:off", "device_tree:on"};

struct Stage {
  int leaves;
  int depth;
  double gain;
  int min_data;
};

std::string Reset(const Stage& s) {
  std::ostringstream out;
  out << "num_leaves=" << s.leaves << " max_depth=" << s.depth << " min_gain_to_split=" << s.gain
      << " min_data_in_leaf=" << s.min_data;
  return out.str();
}

class DeviceTreeEndReadback : public NeedsCard<testing::TestWithParam<CaseGraph>> {};

// publish/consume markers prove byte reuse; exact models and live training scores guard it. The gate is the second
// parameter of CaseGraph here.
TEST_P(DeviceTreeEndReadback, ReusesTheStagedBytes) {
  const std::string graph = std::get<0>(GetParam());
  const std::string gate = std::get<1>(GetParam());
  Case c = MakeCase("root_offset");
  // The same Dataset survives min-leaf resets in both directions; retain every feature during construction.
  Set(&c.params, {{"feature_fraction", "1.0"}, {"feature_pre_filter", "false"}});
  // First stump, growth, shrink, another stump, growth after stale staging, capacity growth, graph reuse, early
  // positive exhaustion and a final stump. Repeating an identical stage deliberately avoids a reset.
  const std::vector<Stage> stages = {{8, 3, 1e12, 20},   {1024, 10, 0.0, 20}, {4, 1, 0.0, 20},
                                     {4, 1, 1e12, 20},   {16, 3, 0.0, 20},    {2048, 10, 0.0, 20},
                                     {2048, 10, 0.0, 20}, {2048, 10, 0.0, 5000}, {2048, 10, 1e12, 20}};
  const train_harness::ScopedSwitch debug("FALCATA_DEBUG", "diag");
  train_harness::StderrCapture captured;
  std::vector<std::vector<Snapshot>> arms;
  for (const char* controller : kControllers) {
    Params p = c.params;
    p["cuda_plan"] = std::string("auto,") + controller + ",device_level_graph:" + graph + gate;
    std::istringstream first(Reset(stages[0]));
    for (std::string pair; first >> pair;) {
      p[pair.substr(0, pair.find('='))] = pair.substr(pair.find('=') + 1);
    }
    const Dataset train(c.data, ParamString(p));
    Booster booster(train, ParamString(p));
    std::string previous = Reset(stages[0]);
    arms.emplace_back();
    for (const Stage& stage : stages) {
      if (Reset(stage) != previous) {
        booster.ResetParameter(Reset(stage));
      }
      previous = Reset(stage);
      const bool empty = booster.Update(1);
      arms.back().push_back(TakeSnapshot(booster, c.data, empty));
    }
  }
  const std::string diag = captured.Take();
  ExpectSame(arms[0], arms[1]);
  const std::vector<Match> events = Complete(diag);
  const std::vector<Match> staged =
      FindAll(diag, "device_tree_end_readback: queued=(\\d+) ready=(\\d+) leaves=(\\d+) counts=(\\d+)");
  const std::vector<Match> consumed =
      FindAll(diag, "device_tree_end_readback: consume slab=(\\d+) counts=(\\d+) leaves=(\\d+)");
  ASSERT_EQ(events.size(), 9u) << Tail(diag);
  ASSERT_EQ(staged.size(), 9u) << Tail(diag);
  EXPECT_EQ(Fallbacks(diag), 0);
  std::vector<bool> stumps;
  for (const Match& e : events) {
    stumps.push_back(Int(e[2]) == 0);
  }
  EXPECT_EQ(stumps, (std::vector<bool>{true, false, false, true, false, false, false, false, true}));
  EXPECT_LT(Int(events[7][1]), 10) << "early-exhaustion fixture did not stop below the depth bound";
  const int enabled = gate.empty() ? 1 : 0;
  std::vector<int> grown;
  for (size_t i = 0; i < events.size(); ++i) {
    const int splits = Int(events[i][2]);
    const int leaves = Int(staged[i][2]);
    EXPECT_EQ(leaves, splits + 1);
    EXPECT_EQ(Int(staged[i][0]), enabled);
    EXPECT_EQ(Int(staged[i][1]), enabled && splits > 0 ? 1 : 0);
    EXPECT_EQ(Int(staged[i][3]), enabled && splits > 0 ? 1 : 0);
    if (splits > 0) {
      grown.push_back(leaves);
    }
  }
  if (gate == ",async_tree_start:off") {
    EXPECT_TRUE(consumed.empty());
  } else {
    ASSERT_EQ(consumed.size(), grown.size());
    for (size_t i = 0; i < grown.size(); ++i) {
      EXPECT_EQ(consumed[i], (Match{std::to_string(enabled), std::to_string(enabled), std::to_string(grown[i])}));
    }
  }
  if (graph == "off") {
    for (const Match& e : events) {
      EXPECT_EQ(Int(e[3]), 0);
    }
  } else {
    EXPECT_GT(Int(events[6][4]), 0) << "identical consecutive geometry did not reuse its captured graph";
  }
}

std::string ReadbackName(const testing::TestParamInfo<CaseGraph>& info) {
  std::string gate = std::get<1>(info.param);
  gate = gate.empty() ? "default" : gate.substr(1, gate.find(':') - 1);
  return std::string("graph_") + std::get<0>(info.param) + "_" + gate;
}

INSTANTIATE_TEST_SUITE_P(Cases, DeviceTreeEndReadback,
                         testing::Combine(testing::Values("off", "on"),
                                          testing::Values("", ",final_readback_first:off", ",readback_kernel:off",
                                                          ",async_tree_start:off")),
                         ReadbackName);

class DeviceTreeHostCache : public NeedsCard<testing::TestWithParam<CaseGraph>> {};

// A real host-grown tree between complete device trees must rebuild all current child caches from its new root.
// cuda_plan is resolved at learner Init, not at a parameter reset: each arm keeps its controller, and depth 11 at the
// same leaf budget (outside the bound: the device_levels prefix, then host levels) sits between two eligible depth-10
// trees.
TEST_P(DeviceTreeHostCache, IsRebuiltAfterAHostTree) {
  const std::string graph = std::get<0>(GetParam());
  const std::string scenario = std::get<1>(GetParam());
  Case c = MakeCase("root_offset");
  Set(&c.params, {{"feature_fraction", "1.0"}, {"feature_pre_filter", "false"}, {"quant_bins", "64"}});
  if (scenario == "transition") {
    c.params["quant_mode"] = "stochastic";
  }
  // weighted: the full host cache (device_tree_lean_end:off); weighted_lean: weights under the lean tree end
  const std::string lean_gate = scenario == "weighted" ? ",device_tree_lean_end:off" : "";
  if (scenario == "weighted" || scenario == "weighted_lean") {
    c.data.weight.resize(c.data.rows);
    for (int32_t r = 0; r < c.data.rows; ++r) {
      c.data.weight[r] = static_cast<float>(0.5 + static_cast<double>(r) / (c.data.rows - 1));
    }
  } else if (scenario == "renewal") {
    c.params["quant_train_renew_leaf"] = "true";
  }
  std::vector<Stage> stages = {{1024, 10, 0.0, 20}, {1024, 11, 0.0, 20}, {1024, 10, 0.0, 20}};
  if (scenario == "transition") {
    stages.insert(stages.end(), {{100, 10, 0.0, 20},    // a budget-binding fallback, then back to whole growth
                                 {1024, 10, 0.0, 20},
                                 {1024, 10, 0.0, 5000},  // early positive exhaustion
                                 {1024, 10, 1e12, 20},   // a stump after stale child caches
                                 {1024, 10, 0.0, 20}});
  }
  const train_harness::ScopedSwitch debug("FALCATA_DEBUG", "diag");
  train_harness::StderrCapture captured;
  std::vector<std::vector<Snapshot>> arms;
  for (const char* controller : kControllers) {
    Params p = c.params;
    p["cuda_plan"] = std::string("auto,") + controller + ",device_level_graph:" + graph + lean_gate;
    const Dataset train(c.data, ParamString(p));
    Booster booster(train, ParamString(p));
    arms.emplace_back();
    for (const Stage& stage : stages) {
      booster.ResetParameter(Reset(stage));
      booster.Update(1);
      arms.back().push_back(TakeSnapshot(booster, c.data));
    }
    if (scenario == "refit") {
      // as Booster.refit: leaf indices under the trained model, a booster on the new labels, merge, refit
      Data other = c.data;
      for (int32_t r = 0; r < other.rows; ++r) {
        other.y[r] += 0.25f * At(other, r, 0);
      }
      const std::vector<double> leaves = booster.Predict(other, C_API_PREDICT_LEAF_INDEX);
      Params refit_params = p;
      Set(&refit_params, {{"linear_tree", "false"}, {"refit_decay_rate", "0.4"}});
      const Dataset refit_data(other, ParamString(refit_params), &train);
      Booster fitted(refit_data, ParamString(refit_params));
      fitted.MergeAndRefit(booster, leaves, other.rows);
      arms.back().push_back(TakeSnapshot(fitted, c.data));
      const size_t n = arms.back().size();
      EXPECT_NE(arms.back()[n - 1].model, arms.back()[n - 2].model) << "refit must change the trained model";
      // continue the original learner after its eligible whole tree and the separate refit
      booster.Update(1);
      arms.back().push_back(TakeSnapshot(booster, c.data));
    }
  }
  const std::string diag = captured.Take();
  ExpectSame(arms[0], arms[1]);
  const std::vector<Match> events = Complete(diag);
  const std::vector<Match> caches =
      FindAll(diag, "device_tree_host_cache: skipped=(\\d+) split_info_bytes=(\\d+) stale=(\\d+)");
  const size_t expected = scenario == "transition" ? 6 : scenario == "refit" ? 3 : 2;
  ASSERT_EQ(events.size(), expected) << Tail(diag);
  ASSERT_EQ(caches.size(), expected) << Tail(diag);
  EXPECT_TRUE(Has(diag, "device_tree: fallback ("));
  const int skip = scenario != "weighted" && scenario != "renewal" ? 1 : 0;
  for (size_t i = 0; i < events.size(); ++i) {
    const int splits = Int(events[i][2]);
    EXPECT_EQ(caches[i], (Match{std::to_string(skip), std::to_string(skip ? 0 : 18 * 4 * 1023),
                                std::to_string(skip && splits > 0 ? 1 : 0)}))
        << "device tree " << i;
  }
  if (scenario == "transition") {
    EXPECT_LT(Int(events[3][1]), 10) << "early fixture did not exhaust below final depth";
    EXPECT_GT(Int(events[3][2]), 0) << "early fixture must split";
    EXPECT_EQ(Int(events[4][2]), 0) << "stump history did not engage";
    EXPECT_GT(Int(events[5][2]), 0) << "growth after stump did not engage";
  }
  if (scenario == "refit") {
    EXPECT_EQ(arms[1].size(), stages.size() + 2);
  }
  if (graph == "off") {
    for (const Match& e : events) {
      EXPECT_EQ(Int(e[3]), 0);
    }
  }
}

std::string ScenarioName(const testing::TestParamInfo<CaseGraph>& info) {
  return std::string("graph_") + std::get<0>(info.param) + "_" + std::get<1>(info.param);
}

INSTANTIATE_TEST_SUITE_P(Cases, DeviceTreeHostCache,
                         testing::Combine(testing::Values("off", "on"),
                                          testing::Values("transition", "weighted", "weighted_lean", "renewal",
                                                          "refit")),
                         ScenarioName);

struct Gap {
  int leaf;
  double value;
  bool operator==(const Gap& other) const { return leaf == other.leaf && value == other.value; }
};

struct Leaf {
  int index;
  int depth;
  double value;
  int count;
};

void CollectLeaves(const Json& node, int depth, std::vector<Leaf>* out) {
  if (node["split_index"].is_null()) {
    out->push_back({node["leaf_index"].int_value(), depth, node["leaf_value"].number_value(),
                    node["leaf_count"].int_value()});
    return;
  }
  CollectLeaves(node["left_child"], depth + 1, out);
  CollectLeaves(node["right_child"], depth + 1, out);
}

struct FinalMap {
  const char* name;
  const char* scenario;
  const char* gate;
};

struct Step {
  int leaves;
  int depth;
  double gain;
  int32_t rows;
};

std::string Reset(const Step& s) {
  std::ostringstream out;
  out << "num_leaves=" << s.leaves << " max_depth=" << s.depth << " min_gain_to_split=" << s.gain;
  return out.str();
}

struct Stepped {
  std::vector<std::vector<Snapshot>> arms;  // host, device
  std::vector<std::vector<int>> leaves;     // of the last tree after every step, per arm
  std::vector<std::vector<int64_t>> roots;  // rows at its root
  std::vector<std::vector<std::vector<Gap>>> gaps;
  std::string diag;
};

/*!
 * \brief Takes one booster per controller through `steps` (a step with other rows resets the training data) and
 * records after each one the model, the live scores and the last tree. Both arms have to agree bit for bit.
 */
Stepped RunSteps(const Case& c, const std::vector<Step>& steps, const std::string& graph, const std::string& gate) {
  const auto first_rows = [&c](int32_t rows) {
    Data part = c.data;
    part.rows = rows;
    part.x.resize(static_cast<size_t>(rows) * part.cols);
    part.y.resize(rows);
    if (!part.weight.empty()) {
      part.weight.resize(rows);
    }
    return part;
  };
  Stepped out;
  const train_harness::ScopedSwitch debug("FALCATA_DEBUG", "diag");
  train_harness::StderrCapture captured;
  for (const char* controller : kControllers) {
    Params p = c.params;
    Set(&p, {{"num_leaves", std::to_string(steps[0].leaves)}, {"max_depth", std::to_string(steps[0].depth)},
             {"min_gain_to_split", std::to_string(steps[0].gain)}});
    p["cuda_plan"] = std::string("auto,") + controller + ",device_level_graph:" + graph + gate;
    // every Dataset is kept: a later one takes its bin mappers from the one before
    std::vector<std::unique_ptr<Dataset>> datasets;
    datasets.push_back(std::make_unique<Dataset>(first_rows(steps[0].rows), ParamString(p)));
    Booster booster(*datasets.back(), ParamString(p));
    Step previous = steps[0];
    out.arms.emplace_back();
    out.leaves.emplace_back();
    out.roots.emplace_back();
    out.gaps.emplace_back();
    for (const Step& step : steps) {
      if (Reset(step) != Reset(previous)) {
        booster.ResetParameter(Reset(step));
      }
      const Data part = first_rows(step.rows);
      if (step.rows != previous.rows) {
        auto next = std::make_unique<Dataset>(part, ParamString(p), datasets.back().get());
        datasets.push_back(std::move(next));
        booster.ResetTrainingData(*datasets.back());
      }
      previous = step;
      const bool empty = booster.Update(1);
      out.arms.back().push_back(TakeSnapshot(booster, part, empty));
      const std::vector<Json> trees = Trees(booster);
      std::vector<Leaf> leaves;
      std::vector<Gap> found;
      if (!trees.empty()) {
        const Json& last = trees.back();
        out.leaves.back().push_back(last["num_leaves"].int_value());
        out.roots.back().push_back(static_cast<int64_t>(last["tree_structure"]["internal_count"].number_value()));
        CollectLeaves(last["tree_structure"], 0, &leaves);
      }
      double zero_value = 0;
      for (const Leaf& leaf : leaves) {
        zero_value = leaf.index == 0 ? leaf.value : zero_value;
      }
      for (const Leaf& leaf : leaves) {
        if (leaf.index > 0 && leaf.depth < step.depth && leaf.count > 0 && leaf.value != zero_value) {
          found.push_back({leaf.index, leaf.value});
        }
      }
      out.gaps.back().push_back(found);
    }
  }
  out.diag = captured.Take();
  ExpectSame(out.arms[0], out.arms[1]);
  EXPECT_TRUE(out.gaps[0] == out.gaps[1]);
  return out;
}

struct Mapped {
  std::vector<Step> steps;
  Stepped run;
};

/*! \brief The final-mapping fixture of `scenario`, with `gate` appended to the plan. */
Mapped RunFinalMap(const std::string& graph, const std::string& scenario, std::string gate) {
  Case c = MakeCase("full");
  Set(&c.params, {{"feature_pre_filter", "false"}, {"boost_from_average", "false"}});
  if (scenario != "full") {
    // Both root branches split X1, but only X0=1 splits X2 at the final depth. Terminal leaf 2 has a different value
    // from leaf 0: zeroing the map cannot conceal an omitted terminal-gap map store. min_gain 10 stays above the
    // observed fixedpoint noise (gain 0.11); the intended X2 splits have gain > 8000 even after the row-count shrink.
    for (int32_t r = 0; r < c.data.rows; ++r) {
      c.data.y[r] = 1 + 7 * At(c.data, r, 0) + 3 * At(c.data, r, 1) + 2 * At(c.data, r, 0) * At(c.data, r, 2);
    }
  }
  if (scenario == "weighted" || scenario == "weighted_lean") {
    c.data.weight.resize(c.data.rows);
    for (int32_t r = 0; r < c.data.rows; ++r) {
      c.data.weight[r] = static_cast<float>(0.5 + static_cast<double>(r) / (c.data.rows - 1));
    }
  }
  if (scenario == "weighted") {
    gate += ",device_tree_lean_end:off";  // the full host cache; weighted_lean: weights under the lean tree end
  }
  if (scenario == "renewal") {
    c.params["quant_train_renew_leaf"] = "true";
  }
  const int32_t all = c.data.rows;
  std::vector<Step> steps = {scenario == "full" ? Step{1024, 10, 0.0, all} : Step{16, 3, 10.0, all}};
  if (scenario == "history") {
    steps = {{16, 3, 10.0, all},
             {16, 3, 10.0, all},
             {16, 3, 10.0, all},
             {16, 3, 1e12, all},    // a stump after complete inline mapping must not inherit its ready flags
             {1024, 10, 10.0, all},  // positive early exhaustion requires the original FULL mapper
             {16, 3, 10.0, all},
             {4, 1, 10.0, all},
             {16, 3, 10.0, all / 2},
             {16, 3, 10.0, all / 2},
             {16, 3, 10.0, all}};
  }
  Mapped out{steps, RunSteps(c, steps, graph, gate)};
  if (scenario == "history") {
    for (size_t i = 0; i < std::min(steps.size(), out.run.gaps[1].size()); ++i) {
      if (steps[i].depth == 3 && !out.run.arms[1][i].empty) {
        EXPECT_FALSE(out.run.gaps[1][i].empty()) << "the fixture needs a terminal gap with an output distinct from leaf 0";
      }
    }
  }
  return out;
}

class DeviceTreeFinalAllMap : public NeedsCard<testing::TestWithParam<std::tuple<const char*, FinalMap>>> {};

// Complete final mapping, including distinct nonzero-ID terminal gaps and fallback histories.
TEST_P(DeviceTreeFinalAllMap, MapsEveryRow) {
  const std::string graph = std::get<0>(GetParam());
  const std::string scenario = std::get<1>(GetParam()).scenario;
  const Mapped mapped = RunFinalMap(graph, scenario, std::get<1>(GetParam()).gate);
  const std::vector<Step>& steps = mapped.steps;
  const std::vector<std::vector<std::vector<Gap>>>& gaps = mapped.run.gaps;
  const std::string& diag = mapped.run.diag;
  const std::vector<Match> events = Complete(diag);
  const std::vector<Match> inline_map =
      FindAll(diag, "device_tree_final_all_map: enabled=(\\d+) complete=(\\d+) final_splits=(\\d+) leaves=(\\d+)");
  const std::vector<Match> routes = FindAll(diag, "device_tree_final_all_map_branch: route=(\\S+) leaves=(\\d+)");
  ASSERT_EQ(events.size(), steps.size()) << Tail(diag);
  ASSERT_EQ(inline_map.size(), steps.size()) << Tail(diag);
  ASSERT_EQ(routes.size(), steps.size()) << Tail(diag);
  EXPECT_EQ(Fallbacks(diag), 0);
  for (size_t i = 0; i < steps.size(); ++i) {
    SCOPED_TRACE("tree " + std::to_string(i));
    const int depth = Int(events[i][0]), applied = Int(events[i][1]), splits = Int(events[i][2]);
    const int enabled = Int(inline_map[i][0]), complete = Int(inline_map[i][1]);
    const int final_splits = Int(inline_map[i][2]), leaves = Int(inline_map[i][3]);
    const std::string route = routes[i][0];
    EXPECT_EQ(leaves, Int(routes[i][1]));
    EXPECT_EQ(leaves, splits + 1);
    EXPECT_EQ(enabled, scenario != "weighted" && scenario != "renewal" ? 1 : 0);
    if (complete) {
      EXPECT_EQ(enabled, 1);
      EXPECT_EQ(applied, depth);
      EXPECT_GT(final_splits, 0);
      EXPECT_EQ(route, "inline-all") << "a completed final apply must skip both full and subset materialization";
    } else {
      EXPECT_EQ(final_splits, 0);
      if (splits) {
        EXPECT_EQ(route, "full");
      } else {
        EXPECT_TRUE(route == "stump" || route == "none") << route;
      }
    }
  }
  if (scenario == "full") {
    EXPECT_EQ(inline_map[0], (Match{"1", "1", "512", "1024"}));
    EXPECT_EQ(Int(events[0][2]), 1023);
  } else if (scenario == "history") {
    for (size_t i = 0; i < 3; ++i) {
      EXPECT_EQ(Int(inline_map[i][1]), 1);
      EXPECT_FALSE(gaps[1][i].empty()) << "fixture did not discriminate omitted gap stores";
    }
    EXPECT_EQ(Int(events[3][2]), 0);
    EXPECT_EQ(Int(inline_map[3][1]), 0);
    EXPECT_GT(Int(events[4][2]), 0);
    EXPECT_LT(Int(events[4][1]), Int(events[4][0]));
    EXPECT_EQ(routes[4][0], "full");
    EXPECT_EQ(inline_map[6], (Match{"1", "1", "1", "2"})) << "depth-one completion missed";
    if (graph == "on") {
      EXPECT_GT(Int(events[2][4]), 0) << "consecutive identical geometry did not reuse the graph";
    }
  } else if (scenario == "weighted_lean") {
    EXPECT_EQ(Int(inline_map[0][0]), 1) << "device_tree_lean_end must give weighted trees the inline final map";
  } else {
    EXPECT_EQ(Int(inline_map[0][0]), 0);
    EXPECT_EQ(Int(inline_map[0][1]), 0);
    EXPECT_EQ(routes[0][0], "full");
  }
  if (graph == "off") {
    for (const Match& e : events) {
      EXPECT_EQ(Int(e[3]), 0);
    }
  }
}

const FinalMap kFinalMaps[] = {
    {"full", "full", ""},
    {"history", "history", ""},
    {"history_no_zero_off", "history", ",leaf_map_no_zero:off"},
    {"history_batch_off", "history", ",pdl_level_chain:off,apply_row_batch:off,leaf_map_no_zero:off"},
    {"history_async_off", "history", ",async_tree_start:off"},
    {"history_early_map_off", "history", ",final_readback_first:off,early_leaf_map:off"},
    {"weighted", "weighted", ""},
    {"weighted_lean", "weighted_lean", ""},
    {"renewal", "renewal", ""},
};

std::string FinalMapName(const testing::TestParamInfo<std::tuple<const char*, FinalMap>>& info) {
  return std::string("graph_") + std::get<0>(info.param) + "_" + std::get<1>(info.param).name;
}

INSTANTIATE_TEST_SUITE_P(Cases, DeviceTreeFinalAllMap,
                         testing::Combine(testing::Values("off", "on"), testing::ValuesIn(kFinalMaps)), FinalMapName);

struct MapOnly {
  const char* name;
  const char* scenario;
  const char* gate;
};

class DeviceTreeFinalMapOnly : public NeedsCard<testing::TestWithParam<std::tuple<const char*, MapOnly>>> {};

// The final map deferred to the receipt: what is deferred, and that the model, the scores and the terminal gaps stay
// those of the host flow.
TEST_P(DeviceTreeFinalMapOnly, DefersOnlyWhatItCanRepair) {
  const std::string graph = std::get<0>(GetParam());
  const std::string setting = std::get<1>(GetParam()).name;
  const Mapped mapped = RunFinalMap(graph, std::get<1>(GetParam()).scenario, std::get<1>(GetParam()).gate);
  const std::string& diag = mapped.run.diag;
  const size_t stages = mapped.steps.size();
  const std::vector<Match> complete = Complete(diag);
  const std::vector<Match> mode =
      FindAll(diag, "device_tree_final_map_only: enabled=(\\d+) deferred=(\\d+) splits=(\\d+) gaps=(\\d+) flat=(\\d+)");
  const std::vector<Match> inline_map =
      FindAll(diag, "device_tree_final_all_map: enabled=(\\d+) complete=(\\d+) final_splits=(\\d+) leaves=(\\d+)");
  ASSERT_EQ(complete.size(), stages) << Tail(diag);
  ASSERT_EQ(mode.size(), stages) << Tail(diag);
  ASSERT_EQ(inline_map.size(), stages) << Tail(diag);
  EXPECT_EQ(Fallbacks(diag), 0);
  const int enabled = setting != "end_gate" && setting != "weighted" && setting != "renewal" ? 1 : 0;
  for (size_t i = 0; i < stages; ++i) {
    SCOPED_TRACE("tree " + std::to_string(i));
    const int depth = Int(complete[i][0]), applied = Int(complete[i][1]), total = Int(complete[i][2]);
    const int queued = Int(mode[i][0]), deferred = Int(mode[i][1]), splits = Int(mode[i][2]);
    const int gaps = Int(mode[i][3]), flat = Int(mode[i][4]);
    EXPECT_EQ(queued, enabled);
    EXPECT_EQ(deferred, enabled && applied == depth && total > 0 ? 1 : 0);
    if (deferred) {
      EXPECT_EQ(Int(inline_map[i][1]), 1);
      EXPECT_EQ(splits, Int(inline_map[i][2]));
      EXPECT_GT(splits, 0);
      EXPECT_GE(flat, splits);
      EXPECT_LE(splits + gaps, total + 1 - splits);
    } else {
      EXPECT_EQ(splits, 0);
      EXPECT_EQ(gaps, 0);
      EXPECT_EQ(flat, 0);
    }
  }
  if (setting == "full") {
    EXPECT_EQ((Match{mode[0][0], mode[0][1], mode[0][2], mode[0][3]}), (Match{"1", "1", "512", "0"}));
    EXPECT_EQ(Int(inline_map[0][3]), 1024);
    EXPECT_EQ(Int(complete[0][1]), 10);
  } else if (setting == "history" || setting == "history_pdl_off") {
    ASSERT_EQ(stages, 10u) << "data grow/shrink/reset history was shortened";
    for (size_t i = 0; i < 3; ++i) {
      EXPECT_EQ(Int(mode[i][1]), 1) << "no terminal gaps were deferred";
      EXPECT_GT(Int(mode[i][3]), 0) << "no terminal gaps were deferred";
      EXPECT_FALSE(mapped.run.gaps[1][i].empty()) << "gap fixture lost its discriminating nonzero ID";
    }
    EXPECT_EQ(Int(complete[3][2]), 0) << "stump inherited a pending final partition";
    EXPECT_EQ(Int(mode[3][1]), 0) << "stump inherited a pending final partition";
    EXPECT_GT(Int(complete[4][1]), 0);
    EXPECT_LT(Int(complete[4][1]), 10) << "early stop got static-final parity";
    EXPECT_EQ(Int(mode[4][1]), 0) << "early stop got static-final parity";
    EXPECT_EQ((Match{mode[6][0], mode[6][1], mode[6][2], mode[6][3]}), (Match{"1", "1", "1", "0"}))
        << "odd-depth shallow completion lost its correction";
    if (graph == "on") {
      EXPECT_GT(Int(complete[2][4]), 0) << "same geometry must really reuse the graph";
    }
  }
  if (graph == "off") {
    for (const Match& e : complete) {
      EXPECT_EQ(Int(e[3]), 0);
    }
  }
}

const MapOnly kMapOnly[] = {
    {"full", "full", ""},
    {"history", "history", ""},
    {"history_pdl_off", "history", ",pdl_level_chain:off,apply_row_batch:off"},
    {"end_gate", "history", ",final_readback_first:off"},
    {"weighted", "weighted", ""},
    {"weighted_lean", "weighted_lean", ""},
    {"renewal", "renewal", ""},
};

std::string MapOnlyName(const testing::TestParamInfo<std::tuple<const char*, MapOnly>>& info) {
  return std::string("graph_") + std::get<0>(info.param) + "_" + std::get<1>(info.param).name;
}

INSTANTIATE_TEST_SUITE_P(Cases, DeviceTreeFinalMapOnly,
                         testing::Combine(testing::Values("off", "on"), testing::ValuesIn(kMapOnly)), MapOnlyName);

const char* const kActiveReadback = "device_tree_active_readback: queued=(\\d+) ready=(\\d+) leaves=(\\d+)";

class DeviceTreeActiveReadback : public NeedsCard<testing::TestWithParam<CaseGraph>> {};

// The active whole-tree readback must preserve the model and the live score bytes. The second parameter of CaseGraph
// is the setting here.
TEST_P(DeviceTreeActiveReadback, KeepsModelAndScores) {
  const std::string graph = std::get<0>(GetParam());
  const std::string setting = std::get<1>(GetParam());
  if (setting == "weighted" || setting == "renewal") {
    // the final-mapping fixture's model and score comparisons, plus proof that no active readback is queued
    const Mapped mapped = RunFinalMap(graph, setting, "");
    const std::vector<Match> events = Complete(mapped.run.diag);
    const std::vector<Match> active = FindAll(mapped.run.diag, kActiveReadback);
    ASSERT_EQ(events.size(), 1u) << Tail(mapped.run.diag);
    ASSERT_EQ(active.size(), 1u) << Tail(mapped.run.diag);
    EXPECT_EQ(Fallbacks(mapped.run.diag), 0);
    EXPECT_GT(Int(events[0][2]), 0) << "disabled route must still grow a real whole tree";
    EXPECT_EQ(active[0], (Match{"0", "0", std::to_string(Int(events[0][2]) + 1)}));
    return;
  }
  Case c = MakeCase("full");
  // Exactly three genuine leaves: root X0, then only X0=1 splits X1. Odd N exercises double/int tails; odd
  // L5/7/1031 changes full-stride alignment and descriptor offsets.
  for (int32_t r = 0; r < c.data.rows; ++r) {
    c.data.y[r] = 1 + 7 * At(c.data, r, 0) + 2 * At(c.data, r, 0) * At(c.data, r, 1);
  }
  Set(&c.params, {{"feature_pre_filter", "false"}, {"boost_from_average", "false"}});
  const int32_t all = c.data.rows;
  const std::vector<Step> steps = {
      {5, 2, 10.0, all},
      {5, 2, 10.0, all},
      {5, 2, 10.0, all},       // same geometry must actually reuse the capture when graph is on
      {5, 2, 1e12, all},       // a stump must not publish stale staged bytes
      {1031, 10, 10.0, all},   // odd capacity growth, positive early exhaustion below depth 10
      {7, 2, 10.0, all / 2},   // other actual rows: reset the dataset and shrink the logical capacity
      {7, 2, 10.0, all / 2},
      {5, 2, 10.0, all}};      // restore dataset and offsets after another capacity change
  const Stepped run = RunSteps(c, steps, graph, setting == "enabled" ? "" : "," + setting + ":off");
  const std::vector<int> expected_leaves = {3, 3, 3, 1, 3, 3, 3, 3};
  for (size_t arm = 0; arm < run.arms.size(); ++arm) {
    ASSERT_EQ(run.arms[arm].size(), steps.size());
    ASSERT_EQ(run.leaves[arm].size(), steps.size());
    for (size_t i = 0; i < steps.size(); ++i) {
      if (steps[i].gain < 1e12) {
        EXPECT_FALSE(run.arms[arm][i].empty) << "stage " << i << " must produce another tree";
        EXPECT_EQ(run.leaves[arm][i], 3) << "stage " << i << " must reach the odd actual N";
        EXPECT_EQ(run.roots[arm][i], steps[i].rows) << "stage " << i;
      } else {
        EXPECT_TRUE(run.arms[arm][i].empty) << "stump stage must actually stop splitting";
      }
    }
  }
  const std::vector<Match> events = Complete(run.diag);
  const std::vector<Match> active = FindAll(run.diag, kActiveReadback);
  ASSERT_EQ(events.size(), steps.size()) << Tail(run.diag);
  ASSERT_EQ(active.size(), steps.size()) << Tail(run.diag);
  EXPECT_EQ(Fallbacks(run.diag), 0);
  const int enabled = setting == "enabled" ? 1 : 0;
  for (size_t i = 0; i < steps.size(); ++i) {
    const int splits = Int(events[i][2]);
    EXPECT_EQ(Int(active[i][2]), splits + 1) << i;
    EXPECT_EQ(splits + 1, expected_leaves[i]) << i;
    EXPECT_EQ(Int(active[i][0]), enabled) << i;
    EXPECT_EQ(Int(active[i][1]), enabled && splits > 0 ? 1 : 0) << i;
  }
  EXPECT_EQ(Int(events[4][0]), 10);
  EXPECT_EQ(Int(events[4][1]), 2) << "positive early exhaustion must stop at its two real splitting levels";
  if (graph == "off") {
    for (const Match& e : events) {
      EXPECT_EQ(Int(e[3]), 0);
    }
  } else {
    EXPECT_GT(Int(events[2][4]), 0) << "identical consecutive geometry must reuse capture";
  }
}

std::string SettingName(const testing::TestParamInfo<CaseGraph>& info) {
  return std::string("graph_") + std::get<0>(info.param) + "_" + std::get<1>(info.param);
}

INSTANTIATE_TEST_SUITE_P(Cases, DeviceTreeActiveReadback,
                         testing::Combine(testing::Values("off", "on"),
                                          testing::Values("enabled", "readback_kernel", "final_readback_first",
                                                          "async_tree_start", "weighted", "renewal")),
                         SettingName);

}  // namespace

#else

// the checks train on the card; a build without CUDA reports them as skipped instead of leaving them out
TEST(DeviceTree, DeviceChecks) { GTEST_SKIP() << "requires a CUDA build (USE_CUDA)"; }

#endif  // USE_CUDA
