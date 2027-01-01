/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * CUDA categorical split record: learner-owned growth buffers (CUDATreeCatArena) and retained per-tree records.
 *
 * Checks per shape (quantized stochastic and non-quantized deterministic): repeated-training identity, text
 * round-trip identity (text and predictions), device-maintained scores (validation and training under bagging) equal
 * host prediction, host level loop parity (device_tree:off), and [hybrid-diag] route / cat_level_record counters.
 * Also covers scratch_too_large memory fallback, pair-chunked wide categorical levels, quantized categorical stumps,
 * and single-counting of the categorical record estimate across parameter-reset re-plans.
 *
 * Moved from tests/python_package_test/test_cuda_categorical_record.py.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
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
#endif

namespace {

#ifdef USE_CUDA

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

class CategoricalRecordOnCard : public testing::Test {
 protected:
  void SetUp() override {
#if CUDART_VERSION < 12040
    GTEST_SKIP() << "requires CUDA 12.4+ for device-tree categorical records";
#endif
    if (!HasCudaDevice()) {
      GTEST_SKIP() << "no CUDA device is visible";
    }
  }
};

constexpr int kPresizeCapWords = 1 << 18;

struct CatData {
  int32_t rows = 0;
  int32_t cols = 0;
  std::vector<double> x;
  std::vector<double> y;
  std::vector<int> cats;
};

CatData MakeData(int32_t rows, uint32_t seed, const std::vector<int>& cards = {12, 40, 200}, int high = 0,
                 int num_class = 2, int exact_max = -1) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  const int n_extra = (exact_max >= 0 ? 1 : 0) + (high > 0 ? 1 : 0);
  const int n_cat = static_cast<int>(cards.size()) + n_extra;
  const int32_t cols = n_cat + 4;
  CatData d{rows, cols, std::vector<double>(static_cast<size_t>(rows) * cols), std::vector<double>(rows), {}};
  for (int j = 0; j < n_cat; ++j) d.cats.push_back(j);

  std::vector<std::vector<double>> cat_cols(n_cat, std::vector<double>(rows));
  int ci = 0;
  for (int card : cards) {
    std::uniform_int_distribution<int> dist(0, card - 1);
    for (int32_t r = 0; r < rows; ++r) cat_cols[ci][r] = static_cast<double>(dist(rng));
    ++ci;
  }
  if (exact_max >= 0) {
    std::uniform_int_distribution<int> dist(0, exact_max);
    for (int32_t r = 0; r < rows; ++r) cat_cols[ci][r] = static_cast<double>(dist(rng));
    ++ci;
  }
  if (high > 0) {
    std::mt19937 pool_rng(99);
    std::uniform_int_distribution<int> pick(0, high - 1);
    std::set<int> used;
    std::vector<int> values;
    while (values.size() < 200) {
      const int v = pick(pool_rng);
      if (used.insert(v).second) values.push_back(v);
    }
    std::uniform_int_distribution<size_t> dist(0, values.size() - 1);
    for (int32_t r = 0; r < rows; ++r) cat_cols[ci][r] = static_cast<double>(values[dist(rng)]);
    ++ci;
  }

  std::vector<double> effect(rows, 0.0);
  for (int32_t r = 0; r < rows; ++r) {
    double* row = d.x.data() + static_cast<size_t>(r) * cols;
    for (int j = 0; j < n_cat; ++j) row[j] = cat_cols[j][r];
    for (int j = 0; j < 4; ++j) row[n_cat + j] = normal(rng);
    effect[r] = row[n_cat] - 0.5 * row[n_cat + 1];
  }
  for (int j = 0; j < n_cat; ++j) {
    std::map<double, int> code;
    for (double v : cat_cols[j]) code.emplace(v, 0);
    int idx = 0;
    for (auto& [k, v] : code) v = idx++;
    std::mt19937 eff_rng(10 + j);
    std::vector<double> w(code.size());
    for (double& x : w) x = normal(eff_rng);
    for (int32_t r = 0; r < rows; ++r) effect[r] += w[code[cat_cols[j][r]]];
  }

  if (num_class > 2) {
    std::vector<double> sorted = effect;
    std::sort(sorted.begin(), sorted.end());
    std::vector<double> cuts;
    for (int c = 1; c < num_class; ++c) {
      cuts.push_back(sorted[static_cast<size_t>(rows) * c / num_class]);
    }
    for (int32_t r = 0; r < rows; ++r) {
      int cls = 0;
      for (double cut : cuts) {
        if (effect[r] >= cut) ++cls;
      }
      d.y[r] = static_cast<double>(cls);
    }
  } else {
    for (int32_t r = 0; r < rows; ++r) {
      d.y[r] = (effect[r] + 0.5 * normal(rng) > 0.0) ? 1.0 : 0.0;
    }
  }
  return d;
}

std::string JoinParams(const Params& base, const Params& extra = {}, const std::vector<int>& cats = {}) {
  Params merged = base;
  for (const auto& [k, v] : extra) merged[k] = v;
  if (!cats.empty()) {
    std::ostringstream cs;
    for (size_t i = 0; i < cats.size(); ++i) {
      if (i > 0) cs << ',';
      cs << cats[i];
    }
    merged["categorical_feature"] = cs.str();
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

Params BaseParams() {
  return {
      {"device_type", "cuda"},
      {"objective", "binary"},
      {"metric", "binary_logloss"},
      {"num_leaves", "31"},
      {"max_depth", "5"},
      {"max_bin", "63"},
      {"min_data_in_leaf", "20"},
      {"learning_rate", "0.1"},
      {"seed", "7"},
      {"verbose", "-1"},
  };
}

std::string StripParameters(const std::string& model) {
  std::istringstream in(model);
  std::string out;
  bool skip = false;
  for (std::string line; std::getline(in, line);) {
    if (line.rfind("parameters:", 0) == 0) skip = true;
    if (!skip) out += line + '\n';
    if (line.rfind("end of parameters", 0) == 0) skip = false;
  }
  return out;
}

int SumNumCat(const std::string& text) {
  std::istringstream in(text);
  int total = 0;
  for (std::string line; std::getline(in, line);) {
    if (line.rfind("num_cat=", 0) == 0) total += std::stoi(line.substr(8));
  }
  return total;
}

int MaxCatThresholdWords(const std::string& text) {
  std::istringstream in(text);
  int best = 0;
  for (std::string line; std::getline(in, line);) {
    if (line.rfind("cat_threshold=", 0) == 0) {
      std::istringstream ws(line.substr(14));
      int count = 0;
      for (std::string tok; ws >> tok;) ++count;
      best = std::max(best, count);
    }
  }
  return best;
}

struct BoosterHandleBox {
  BoosterHandle handle = nullptr;
  BoosterHandleBox() = default;
  ~BoosterHandleBox() {
    if (handle != nullptr) {
      EXPECT_EQ(FLC_BoosterFree(handle), 0) << FLC_GetLastError();
    }
  }
  BoosterHandleBox(const BoosterHandleBox&) = delete;
  BoosterHandleBox& operator=(const BoosterHandleBox&) = delete;
  BoosterHandleBox(BoosterHandleBox&& o) noexcept : handle(o.handle) { o.handle = nullptr; }

  static BoosterHandleBox FromString(const std::string& text) {
    BoosterHandleBox b;
    int it = 0;
    if (FLC_BoosterLoadModelFromString(text.c_str(), &it, &b.handle) != 0) {
      throw std::runtime_error(std::string("LoadModelFromString failed: ") + FLC_GetLastError());
    }
    return b;
  }

  std::string Text() const {
    int64_t len = 0;
    EXPECT_EQ(FLC_BoosterSaveModelToString(handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &len, nullptr), 0);
    std::vector<char> buf(static_cast<size_t>(len));
    EXPECT_EQ(FLC_BoosterSaveModelToString(handle, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, len, &len, buf.data()), 0);
    return buf.data();
  }

  std::vector<double> PredictCpu(const CatData& d) const {
    int64_t len = 0;
    EXPECT_EQ(FLC_BoosterCalcNumPredict(handle, d.rows, C_API_PREDICT_NORMAL, 0, -1, &len), 0) << FLC_GetLastError();
    std::vector<double> out(static_cast<size_t>(len));
    int64_t out_len = -1;
    EXPECT_EQ(FLC_BoosterPredictForMat(handle, d.x.data(), C_API_DTYPE_FLOAT64, d.rows, d.cols, 1,
                                       C_API_PREDICT_NORMAL, 0, -1, "", &out_len, out.data()),
              0)
        << FLC_GetLastError();
    EXPECT_EQ(out_len, len);
    return out;
  }

  std::vector<double> DeviceScores(int data_idx) const {
    int64_t len = 0;
    EXPECT_EQ(FLC_BoosterGetNumPredict(handle, data_idx, &len), 0) << FLC_GetLastError();
    std::vector<double> out(static_cast<size_t>(len));
    int64_t out_len = -1;
    EXPECT_EQ(FLC_BoosterGetPredict(handle, data_idx, &out_len, out.data()), 0) << FLC_GetLastError();
    EXPECT_EQ(out_len, len);
    return out;
  }
};

struct DatasetHandleBox {
  DatasetHandle handle = nullptr;
  DatasetHandleBox() = default;
  ~DatasetHandleBox() {
    if (handle != nullptr) {
      EXPECT_EQ(FLC_DatasetFree(handle), 0) << FLC_GetLastError();
    }
  }
  DatasetHandleBox(const DatasetHandleBox&) = delete;
  DatasetHandleBox& operator=(const DatasetHandleBox&) = delete;
  DatasetHandleBox(DatasetHandleBox&& o) noexcept : handle(o.handle) { o.handle = nullptr; }
  DatasetHandleBox& operator=(DatasetHandleBox&& o) noexcept {
    if (this != &o) {
      if (handle != nullptr) {
        EXPECT_EQ(FLC_DatasetFree(handle), 0) << FLC_GetLastError();
      }
      handle = o.handle;
      o.handle = nullptr;
    }
    return *this;
  }
};

DatasetHandleBox MakeDataset(const CatData& d, const std::string& params, DatasetHandle ref = nullptr) {
  DatasetHandleBox ds;
  if (FLC_DatasetCreateFromMat(d.x.data(), C_API_DTYPE_FLOAT64, d.rows, d.cols, 1, params.c_str(), ref, &ds.handle) !=
      0) {
    throw std::runtime_error(std::string("DatasetCreateFromMat failed: ") + FLC_GetLastError());
  }
  std::vector<float> y(d.y.begin(), d.y.end());
  if (FLC_DatasetSetField(ds.handle, "label", y.data(), d.rows, C_API_DTYPE_FLOAT32) != 0) {
    throw std::runtime_error(std::string("DatasetSetField failed: ") + FLC_GetLastError());
  }
  return ds;
}

struct TrainedBooster {
  DatasetHandleBox ds;
  DatasetHandleBox vds;
  BoosterHandleBox bst;
};

TrainedBooster TrainWithValid(const CatData& tr, const CatData* va, const Params& params, int rounds) {
  const std::string p = JoinParams(params, {}, tr.cats);
  TrainedBooster out;
  out.ds = MakeDataset(tr, p);
  if (va != nullptr) {
    out.vds = MakeDataset(*va, p, out.ds.handle);
  }
  if (FLC_BoosterCreate(out.ds.handle, p.c_str(), &out.bst.handle) != 0) {
    throw std::runtime_error(std::string("BoosterCreate failed: ") + FLC_GetLastError());
  }
  if (va != nullptr) {
    EXPECT_EQ(FLC_BoosterAddValidData(out.bst.handle, out.vds.handle), 0) << FLC_GetLastError();
  }
  int finished = 0;
  for (int i = 0; i < rounds; ++i) {
    EXPECT_EQ(FLC_BoosterUpdateOneIter(out.bst.handle, &finished), 0) << FLC_GetLastError();
  }
  return out;
}

struct DiagLine {
  int levels;
  int splits;
  int copies;
  int overflow;
};

struct DiagResult {
  std::vector<DiagLine> lines;
  std::vector<std::pair<std::string, std::string>> routes;
  std::string model;
  std::string stderr_text;
};

DiagResult DiagRun(const CatData& d, const Params& params, int rounds, const std::string& debug = "diag") {
  const ScopedSwitch sw("FALCATA_DEBUG", debug.c_str());
  StderrCapture err;
  const TrainedBooster trained = TrainWithValid(d, nullptr, params, rounds);
  const std::string raw = err.Take();
  static const std::regex kDiag(
      R"(cat_level_record: levels=(\d+) cat_splits=(\d+) record_launches=\d+ saved_launches=\d+ saved_d2d=\d+ )"
      R"(saved_length_readbacks=\d+ tohost_copies=(\d+) overflow_readbacks=(\d+))");
  static const std::regex kRoute(R"(\[hybrid-diag\] device_tree: (?:(complete) |fallback \((\w+)\) route=(\w+)))");
  DiagResult res;
  res.model = StripParameters(trained.bst.Text());
  res.stderr_text = raw;
  for (std::sregex_iterator it(raw.begin(), raw.end(), kDiag), end; it != end; ++it) {
    res.lines.push_back({std::stoi((*it)[1].str()), std::stoi((*it)[2].str()), std::stoi((*it)[3].str()),
                         std::stoi((*it)[4].str())});
  }
  for (std::sregex_iterator it(raw.begin(), raw.end(), kRoute), end; it != end; ++it) {
    const std::pair<std::string, std::string> entry =
        (*it)[1].matched ? std::make_pair(std::string("complete"), std::string(""))
                         : std::make_pair((*it)[2].str(), (*it)[3].str());
    if (std::find(res.routes.begin(), res.routes.end(), entry) == res.routes.end()) {
      res.routes.push_back(entry);
    }
  }
  return res;
}

void AssertAllClose(const std::vector<double>& a, const std::vector<double>& b, double rtol, double atol) {
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    ASSERT_LE(std::abs(a[i] - b[i]), atol + rtol * std::abs(b[i])) << "idx=" << i << " a=" << a[i] << " b=" << b[i];
  }
}

void AssertBitEqual(const std::vector<double>& a, const std::vector<double>& b) {
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    ASSERT_EQ(a[i], b[i]) << "idx=" << i;
  }
}

struct ShapeSpec {
  const char* name;
  Params extra;
  std::vector<int> cards;
  int high;
  int num_class;
  int exact_max;
  int rounds;
};

std::vector<ShapeSpec> AllShapes() {
  return {
      {"one_hot",
       {{"objective", "regression"}, {"metric", "l2"}, {"max_cat_to_onehot", "256"}},
       {12, 40, 200},
       0,
       2,
       -1,
       20},
      {"many_vs_many", {}, {12, 40, 200}, 0, 2, -1, 20},
      {"high_cardinality",
       {{"num_leaves", "63"},
        {"max_depth", "6"},
        {"max_cat_threshold", "128"},
        {"min_data_per_group", "5"},
        {"cat_smooth", "1"}},
       {12, 40, 200},
       2000000,
       2,
       -1,
       3},
      {"multiclass",
       {{"objective", "multiclass"}, {"num_class", "3"}, {"metric", "multi_logloss"}},
       {12, 40, 200},
       0,
       3,
       -1,
       15},
      {"dart", {{"boosting", "dart"}, {"drop_rate", "0.3"}}, {12, 40, 200}, 0, 2, -1, 20},
      {"bagging", {{"bagging_fraction", "0.7"}, {"bagging_freq", "1"}, {"metric", "auc"}}, {12, 40, 200}, 0, 2, -1, 20},
      {"rf_forest_slots",
       {{"boosting", "rf"},
        {"bagging_fraction", "0.632"},
        {"bagging_freq", "1"},
        {"cuda_plan", "auto,forest_group:4"}},
       {12, 40, 200},
       0,
       2,
       -1,
       12},
      {"rf_solo",
       {{"boosting", "rf"},
        {"bagging_fraction", "0.632"},
        {"bagging_freq", "1"},
        {"cuda_plan", "auto,forest_group:1"}},
       {12, 40, 200},
       0,
       2,
       -1,
       12},
      {"max_cat_32", {{"max_cat_to_onehot", "1"}}, {12, 40}, 0, 2, 32, 20},
      {"max_cat_64", {{"max_cat_to_onehot", "1"}}, {65}, 0, 2, 64, 20},
  };
}

TEST_F(CategoricalRecordOnCard, RecordAcrossShapes) {
  for (const ShapeSpec& s : AllShapes()) {
    const CatData tr = MakeData(20000, 3, s.cards, s.high, s.num_class, s.exact_max);
    const CatData va = MakeData(5000, 4, s.cards, s.high, s.num_class, s.exact_max);
    for (const char* quant : {"stochastic", "none"}) {
      SCOPED_TRACE(std::string(s.name) + " quant=" + quant);
      Params p = BaseParams();
      p["quant_mode"] = quant;
      for (const auto& [k, v] : s.extra) p[k] = v;
      if (std::string(quant) == "none") {
        const std::string cur = p.count("cuda_plan") ? p["cuda_plan"] : "auto";
        p["cuda_plan"] = cur + ",nonquant_deterministic:on";
      }

      const TrainedBooster trained = TrainWithValid(tr, &va, p, s.rounds);
      const BoosterHandleBox& bst = trained.bst;
      const std::string text = bst.Text();
      const std::string stripped = StripParameters(text);
      EXPECT_GT(SumNumCat(text), 0) << "no categorical split";

      // Repeated training identity
      const TrainedBooster again = TrainWithValid(tr, &va, p, s.rounds);
      EXPECT_TRUE(StripParameters(again.bst.Text()) == stripped);

      // Text round-trip
      const BoosterHandleBox loaded = BoosterHandleBox::FromString(text);
      EXPECT_TRUE(StripParameters(loaded.Text()) == stripped);
      const auto pred_va = bst.PredictCpu(va);
      AssertBitEqual(loaded.PredictCpu(va), pred_va);

      // Device-maintained scores match host prediction (GetPredict is class-major [cls * rows + row])
      auto to_row_major = [&](const std::vector<double>& scores, int32_t rows) {
        if (s.num_class <= 2) return scores;
        std::vector<double> out(scores.size());
        for (int c = 0; c < s.num_class; ++c) {
          for (int32_t r = 0; r < rows; ++r) {
            out[static_cast<size_t>(r) * s.num_class + c] = scores[static_cast<size_t>(c) * rows + r];
          }
        }
        return out;
      };
      AssertAllClose(to_row_major(bst.DeviceScores(1), va.rows), pred_va, 1e-9, 1e-12);
      if (p.count("bagging_freq") && p["bagging_freq"] != "0" && (!p.count("boosting") || p["boosting"] != "rf")) {
        AssertAllClose(to_row_major(bst.DeviceScores(0), tr.rows), bst.PredictCpu(tr), 1e-9, 1e-12);
      }

      if (std::string(s.name) == "high_cardinality") {
        EXPECT_GT(MaxCatThresholdWords(text), kPresizeCapWords);
      }

      // Host level loop (device_tree:off) matches
      Params hp = p;
      hp["cuda_plan"] = (p.count("cuda_plan") ? p["cuda_plan"] : "auto") + ",device_tree:off";
      const TrainedBooster host_loop = TrainWithValid(tr, &va, hp, s.rounds);
      EXPECT_TRUE(StripParameters(host_loop.bst.Text()) == stripped);
      AssertBitEqual(host_loop.bst.PredictCpu(va), pred_va);

      // Diagnostic checks
      const DiagResult diag = DiagRun(tr, p, std::min(s.rounds, 4));
      ASSERT_FALSE(diag.lines.empty()) << "no tree took the level record\n" << diag.stderr_text;
      for (const DiagLine& l : diag.lines) {
        EXPECT_GT(l.levels, 0);
        EXPECT_GT(l.splits, 0);
      }
      if (std::string(s.name) == "rf_forest_slots") {
        const std::vector<std::pair<std::string, std::string>> expected = {{"forest_slots", "forest_slots"}};
        EXPECT_EQ(diag.routes, expected);
      } else if (std::string(s.name) == "rf_solo" && std::string(quant) == "none") {
        const std::vector<std::pair<std::string, std::string>> expected = {{"forest_slots", "one_sync"}};
        EXPECT_EQ(diag.routes, expected);
        for (const DiagLine& l : diag.lines) {
          EXPECT_EQ(l.copies, 1);
          EXPECT_EQ(l.overflow, 0);
        }
        continue;
      } else {
        const std::vector<std::pair<std::string, std::string>> expected = {{"complete", ""}};
        EXPECT_EQ(diag.routes, expected);
      }
      for (const DiagLine& l : diag.lines) EXPECT_EQ(l.overflow, 0);
      if (std::string(s.name) == "high_cardinality") {
        EXPECT_TRUE(std::any_of(diag.lines.begin(), diag.lines.end(), [](const DiagLine& l) { return l.copies == 4; }));
        const DiagResult hdiag = DiagRun(tr, hp, 3);
        const std::string exp_route = std::string(quant) == "none" ? "one_sync" : "host_two_sync";
        const std::vector<std::pair<std::string, std::string>> expected = {{"plan_off", exp_route}};
        EXPECT_EQ(hdiag.routes, expected);
        EXPECT_TRUE(
            std::any_of(hdiag.lines.begin(), hdiag.lines.end(), [](const DiagLine& l) { return l.overflow > 0; }));
        EXPECT_TRUE(
            std::any_of(hdiag.lines.begin(), hdiag.lines.end(), [](const DiagLine& l) { return l.copies == 4; }));
      } else {
        for (const DiagLine& l : diag.lines) EXPECT_EQ(l.copies, 1);
      }
      if (std::string(s.name) == "rf_forest_slots") {
        Params sp = p;
        sp["cuda_plan"] = std::string("auto,forest_batched:off") +
                          (std::string(quant) == "none" ? ",nonquant_deterministic:on" : "");
        const TrainedBooster seq = TrainWithValid(tr, &va, sp, s.rounds);
        EXPECT_TRUE(StripParameters(seq.bst.Text()) == stripped);
      }
    }
  }
}

TEST_F(CategoricalRecordOnCard, MemoryFallback) {
  const ShapeSpec hc = AllShapes()[2];
  const CatData tr = MakeData(20000, 3, hc.cards, hc.high, hc.num_class, hc.exact_max);
  for (const char* quant : {"stochastic", "none"}) {
    SCOPED_TRACE(quant);
    Params p = BaseParams();
    p["quant_mode"] = quant;
    for (const auto& [k, v] : hc.extra) p[k] = v;
    if (std::string(quant) == "none") p["cuda_plan"] = "auto,nonquant_deterministic:on";
    const DiagResult full = DiagRun(tr, p, 3);
    EXPECT_EQ(full.routes, (std::vector<std::pair<std::string, std::string>>{{"complete", ""}}));
    const DiagResult capped = DiagRun(tr, p, 3, "diag,vramfree=16");
    const std::string exp_route = std::string(quant) == "none" ? "one_sync" : "host_two_sync";
    EXPECT_EQ(capped.routes, (std::vector<std::pair<std::string, std::string>>{{"scratch_too_large", exp_route}}));
    EXPECT_TRUE(capped.model == full.model);
  }
}

TEST_F(CategoricalRecordOnCard, PairChunks) {
  std::mt19937 rng(17);
  std::normal_distribution<double> normal(0.0, 1.0);
  constexpr int32_t kRows = 20000;
  const std::vector<int> cards = {12, 40, 200};
  CatData d{kRows, 203, std::vector<double>(static_cast<size_t>(kRows) * 203), std::vector<double>(kRows), {0, 1, 2}};
  std::vector<double> effect(kRows, 0.0);
  std::vector<std::vector<int>> cat_vals(3, std::vector<int>(kRows));
  for (int j = 0; j < 3; ++j) {
    std::uniform_int_distribution<int> dist(0, cards[j] - 1);
    std::mt19937 eff_rng(10 + j);
    std::vector<double> w(cards[j]);
    for (double& x : w) x = normal(eff_rng);
    for (int32_t r = 0; r < kRows; ++r) {
      const int v = dist(rng);
      cat_vals[j][r] = v;
      effect[r] += w[v];
    }
  }
  for (int32_t r = 0; r < kRows; ++r) {
    double* row = d.x.data() + static_cast<size_t>(r) * 203;
    for (int j = 0; j < 3; ++j) row[j] = static_cast<double>(cat_vals[j][r]);
    for (int j = 0; j < 200; ++j) row[3 + j] = normal(rng);
    double s = row[3] - 0.5 * row[4];
    for (int j = 5; j < 23; ++j) s += 0.3 * row[j];
    d.y[r] = (effect[r] + s + 0.5 * normal(rng) > 0.0) ? 1.0 : 0.0;
  }
  const Params p = {{"device_type", "cuda"}, {"objective", "binary"}, {"num_leaves", "1023"},
                    {"max_depth", "10"},     {"max_bin", "63"},       {"min_data_in_leaf", "5"},
                    {"quant_mode", "stochastic"}, {"seed", "7"},      {"verbose", "-1"}};
  auto parse_chunks = [](const std::string& raw) {
    static const std::regex kChunks(R"(searched pairs, (\d+) chunks of)");
    std::vector<int> out;
    for (std::sregex_iterator it(raw.begin(), raw.end(), kChunks), end; it != end; ++it) {
      out.push_back(std::stoi((*it)[1].str()));
    }
    return out;
  };
  auto count_complete = [](const std::string& raw) {
    int count = 0;
    const std::string needle = "device_tree: complete ";
    for (size_t pos = raw.find(needle); pos != std::string::npos; pos = raw.find(needle, pos + needle.size())) ++count;
    return count;
  };
  const DiagResult full = DiagRun(d, p, 3, "diag");
  EXPECT_GT(SumNumCat(full.model), 0);
  EXPECT_EQ(parse_chunks(full.stderr_text), (std::vector<int>{1}));
  EXPECT_EQ(count_complete(full.stderr_text), 3);

  const DiagResult capped = DiagRun(d, p, 3, "diag,vramfree=8");
  const auto chunks = parse_chunks(capped.stderr_text);
  ASSERT_EQ(chunks.size(), 1u);
  EXPECT_GT(chunks[0], 1);
  EXPECT_EQ(count_complete(capped.stderr_text), 3);
  EXPECT_TRUE(capped.model == full.model);
}

TEST_F(CategoricalRecordOnCard, Stump) {
  const CatData tr = MakeData(20000, 3);
  Params p = BaseParams();
  p["quant_mode"] = "stochastic";
  p["num_leaves"] = "2";
  p["max_depth"] = "-1";
  const DiagResult full = DiagRun(tr, p, 6);
  EXPECT_EQ(full.routes, (std::vector<std::pair<std::string, std::string>>{{"complete", ""}}));
  EXPECT_TRUE(std::any_of(full.lines.begin(), full.lines.end(), [](const DiagLine& l) { return l.splits > 0; }));
  Params hp = p;
  hp["cuda_plan"] = "auto,device_tree:off";
  const DiagResult host = DiagRun(tr, hp, 6);
  ASSERT_FALSE(host.routes.empty());
  EXPECT_EQ(host.routes[0].first, "plan_off");
  EXPECT_TRUE(host.model == full.model);
}

TEST_F(CategoricalRecordOnCard, ReplanCountsRecordOnce) {
  const ShapeSpec hc = AllShapes()[2];
  const CatData tr = MakeData(20000, 3, hc.cards, hc.high, hc.num_class, hc.exact_max);
  Params p = BaseParams();
  p["quant_mode"] = "stochastic";
  for (const auto& [k, v] : hc.extra) p[k] = v;
  const std::string ps = JoinParams(p, {}, tr.cats);

  const ScopedSwitch sw("FALCATA_DEBUG", "diag");
  StderrCapture err;
  DatasetHandleBox ds = MakeDataset(tr, ps);
  BoosterHandleBox bst;
  ASSERT_EQ(FLC_BoosterCreate(ds.handle, ps.c_str(), &bst.handle), 0) << FLC_GetLastError();
  const double lrs[4] = {0.1, 0.09, 0.08, 0.07};
  for (int i = 0; i < 4; ++i) {
    int finished = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(bst.handle, &finished), 0) << FLC_GetLastError();
    if (i + 1 < 4) {
      std::ostringstream rp;
      rp << "learning_rate=" << lrs[i + 1];
      ASSERT_EQ(FLC_BoosterResetParameter(bst.handle, rp.str().c_str()), 0) << FLC_GetLastError();
    }
  }
  const std::string raw = err.Take();
  static const std::regex kAlloc(R"(categorical record estimate [\d.]+ MiB \(to allocate ([\d.]+),)");
  std::vector<double> to_alloc;
  for (std::sregex_iterator it(raw.begin(), raw.end(), kAlloc), end; it != end; ++it) {
    to_alloc.push_back(std::stod((*it)[1].str()));
  }
  ASSERT_GE(to_alloc.size(), 2u) << raw;
  EXPECT_GT(to_alloc[0], 10.0);
  for (size_t i = 1; i < to_alloc.size(); ++i) EXPECT_LT(to_alloc[i], 0.5);
  EXPECT_EQ(raw.find("scratch too large"), std::string::npos);
}

#else

TEST(CategoricalRecordOnCard, DeviceChecks) { GTEST_SKIP() << "built without CUDA"; }

#endif  // USE_CUDA

}  // namespace
