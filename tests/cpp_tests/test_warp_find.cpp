/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * The warp-per-task quantized level finder must pick exactly the splits of the block kernel.
 *
 * cuda_plan key warp_find switches the quantized per-level split finder between one warp per (task, leaf) and one
 * 256-thread block per (task, leaf). Both scan the same integer histograms with the same fp64 gain math, so the
 * trained model must be byte-identical whichever runs. Covers 16- and 32-bit leaf histograms, forward and reverse
 * scans, NaN handling, stored/unstored MFB, unused features, bagging ridge, max_delta_step caps, min-gain cutoffs,
 * imbalanced binary and multiclass, narrow/wide/mixed tiers, tier boundary widths (8/9, 64/65, 128/129), narrow-only
 * trees on a mixed dataset, coalesced many-survivor and zero-gradient-side cases, and the intended kernel tier logs.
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
#endif

namespace {

#ifdef USE_CUDA

using train_harness::Booster;
using train_harness::Data;
using train_harness::Dataset;
using train_harness::LogCapture;
using train_harness::ScopedSwitch;

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

class WarpFindOnCard : public testing::Test {
 protected:
  void SetUp() override {
    if (!HasCudaDevice()) {
      GTEST_SKIP() << "no CUDA device is visible";
    }
  }
};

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

std::string BaseParams(const std::string& extra = "") {
  return MakeParams({{"objective", "regression"},
                     {"device_type", "cuda"},
                     {"num_leaves", "63"},
                     {"max_depth", "8"},
                     {"min_data_in_leaf", "20"},
                     {"learning_rate", "0.1"},
                     {"verbosity", "-1"},
                     {"seed", "5"}},
                    extra);
}

Data MakeData(const std::string& kind, int32_t rows, uint32_t seed, const std::string& objective = "regression") {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  int32_t cols = 0;
  std::vector<float> x;

  if (kind == "dense") {
    cols = 30;
    x.resize(static_cast<size_t>(rows) * cols);
    for (float& v : x) v = normal(rng);
  } else if (kind == "fewbin") {
    cols = 40;
    std::uniform_int_distribution<int> d5(0, 4);
    x.resize(static_cast<size_t>(rows) * cols);
    for (float& v : x) v = static_cast<float>(d5(rng));
    for (float& v : x) {
      if (uniform(rng) < 0.04) v = 0.0f;
    }
  } else if (kind == "nan") {
    cols = 30;
    x.resize(static_cast<size_t>(rows) * cols);
    for (float& v : x) v = normal(rng);
    for (int32_t r = 0; r < rows; ++r) {
      for (int32_t c = 0; c < 15; ++c) {
        if (uniform(rng) < 0.2) x[static_cast<size_t>(r) * cols + c] = nan;
      }
    }
  } else if (kind == "nan-mfb0") {
    cols = 40;
    std::uniform_int_distribution<int> d5(0, 4);
    x.resize(static_cast<size_t>(rows) * cols);
    for (float& v : x) v = static_cast<float>(d5(rng));
    for (float& v : x) {
      if (uniform(rng) < 0.04) v = 0.0f;
    }
    for (int32_t r = 0; r < rows; ++r) {
      for (int32_t c = 0; c < 20; ++c) {
        if (uniform(rng) < 0.2) x[static_cast<size_t>(r) * cols + c] = nan;
      }
    }
  } else if (kind == "mixed") {
    cols = 26;
    x.resize(static_cast<size_t>(rows) * cols);
    const std::vector<std::pair<int, int>> specs = {{2, 6}, {5, 6}, {12, 4}, {40, 2}, {100, 2}};
    int32_t c = 0;
    for (const auto& [k, n] : specs) {
      std::uniform_int_distribution<int> dk(0, k - 1);
      for (int j = 0; j < n; ++j, ++c) {
        for (int32_t r = 0; r < rows; ++r) {
          float v = static_cast<float>(dk(rng));
          if (k >= 40 && uniform(rng) < 0.1) v = nan;
          x[static_cast<size_t>(r) * cols + c] = v;
        }
      }
    }
    for (; c < cols; ++c) {
      for (int32_t r = 0; r < rows; ++r) {
        float v = normal(rng);
        if (uniform(rng) < 0.1) v = nan;
        x[static_cast<size_t>(r) * cols + c] = v;
      }
    }
  } else if (kind == "boundwidth") {
    const std::vector<int> ks = {8, 9, 64, 65, 128, 129};
    cols = static_cast<int32_t>(ks.size() * 3 + 2);
    x.resize(static_cast<size_t>(rows) * cols);
    int32_t c = 0;
    for (int k : ks) {
      std::uniform_int_distribution<int> d0(0, k - 1);
      std::uniform_int_distribution<int> d1(1, k);
      for (int32_t r = 0; r < rows; ++r) x[static_cast<size_t>(r) * cols + c] = static_cast<float>(d0(rng));
      ++c;
      for (int32_t r = 0; r < rows; ++r) x[static_cast<size_t>(r) * cols + c] = static_cast<float>(d1(rng));
      ++c;
      for (int32_t r = 0; r < rows; ++r) {
        float v = static_cast<float>(d1(rng));
        if (uniform(rng) < 0.15) v = nan;
        x[static_cast<size_t>(r) * cols + c] = v;
      }
      ++c;
    }
    for (; c < cols; ++c) {
      for (int32_t r = 0; r < rows; ++r) x[static_cast<size_t>(r) * cols + c] = normal(rng);
    }
  } else if (kind == "narrowplus") {
    cols = 58;
    x.resize(static_cast<size_t>(rows) * cols);
    int32_t c = 0;
    for (int k : {2, 4, 6}) {
      std::uniform_int_distribution<int> d1(1, k);
      for (int j = 0; j < 19; ++j, ++c) {
        for (int32_t r = 0; r < rows; ++r) x[static_cast<size_t>(r) * cols + c] = static_cast<float>(d1(rng));
      }
    }
    std::uniform_int_distribution<int> d33(1, 33);
    for (int32_t r = 0; r < rows; ++r) x[static_cast<size_t>(r) * cols + c] = static_cast<float>(d33(rng));
  } else {
    throw std::runtime_error("unknown kind: " + kind);
  }

  const int nw = std::min(8, cols);
  std::vector<double> w(nw);
  for (int j = 0; j < nw; ++j) w[j] = normal(rng);
  std::vector<double> y(rows);
  for (int32_t r = 0; r < rows; ++r) {
    double s = normal(rng);
    for (int j = 0; j < nw; ++j) {
      const float v = x[static_cast<size_t>(r) * cols + j];
      if (!std::isnan(v)) s += static_cast<double>(v) * w[j];
    }
    y[r] = s;
  }
  std::vector<float> yf(rows);
  if (objective == "binary") {
    std::vector<double> sorted = y;
    std::sort(sorted.begin(), sorted.end());
    const double q = sorted[static_cast<size_t>(0.95 * (rows - 1))];
    for (int32_t r = 0; r < rows; ++r) yf[r] = y[r] > q ? 1.0f : 0.0f;
  } else if (objective == "multiclass") {
    std::vector<double> sorted = y;
    std::sort(sorted.begin(), sorted.end());
    const double q1 = sorted[static_cast<size_t>(0.50 * (rows - 1))];
    const double q2 = sorted[static_cast<size_t>(0.85 * (rows - 1))];
    for (int32_t r = 0; r < rows; ++r) yf[r] = static_cast<float>((y[r] >= q1) + (y[r] >= q2));
  } else {
    for (int32_t r = 0; r < rows; ++r) yf[r] = static_cast<float>(y[r]);
  }
  return Data{rows, cols, std::move(x), {}, std::move(yf)};
}

std::string TrainModel(const Data& data, const std::string& params, int rounds) {
  const Dataset ds(data, params);
  Booster booster(ds, params);
  booster.Update(rounds);
  return booster.Model();
}

std::vector<std::string> FinderKernels(const Data& base_data, bool categorical, const std::string& extra,
                                       int rounds = 2) {
  Data data = base_data;
  std::string cat_extra;
  if (categorical) {
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> d6(0, 5);
    const int32_t new_cols = data.cols + 1;
    std::vector<float> nx(static_cast<size_t>(data.rows) * new_cols);
    for (int32_t r = 0; r < data.rows; ++r) {
      std::copy_n(data.x.begin() + static_cast<size_t>(r) * data.cols, data.cols,
                  nx.begin() + static_cast<size_t>(r) * new_cols);
      nx[static_cast<size_t>(r) * new_cols + data.cols] = static_cast<float>(d6(rng));
    }
    cat_extra = " categorical_feature=" + std::to_string(data.cols);
    data.cols = new_cols;
    data.x = std::move(nx);
  }
  const ScopedSwitch debug("FALCATA_DEBUG", "diag");
  LogCapture logs;
  const std::string p = BaseParams("quant_mode=stochastic verbosity=1 " + extra + cat_extra);
  (void)TrainModel(data, p, rounds);
  static const std::regex kRe(R"(split finder: (\S+) kernel for this tree's quantized levels([^\r\n]*))");
  std::vector<std::string> out;
  const std::string text = logs.text();
  for (std::sregex_iterator it(text.begin(), text.end(), kRe), end; it != end; ++it) {
    out.push_back((*it)[1].str() + (*it)[2].str());
  }
  return out;
}

TEST_F(WarpFindOnCard, BitIdenticalAcrossConfigsAndKinds) {
  const std::vector<std::string> configs = {
      "",
      "bagging_fraction=0.7 bagging_freq=1",
      "max_delta_step=0.5",
      "lambda_l2=2.0 min_gain_to_split=0.05",
      "feature_fraction=0.5",
      "min_data_in_leaf=2000",
  };
  for (const std::string kind : {"dense", "fewbin", "nan", "nan-mfb0", "mixed", "boundwidth"}) {
    const Data data = MakeData(kind, 60001, 0);
    for (const std::string quant : {"stochastic", "fixedpoint"}) {
      for (const std::string& cfg : configs) {
        SCOPED_TRACE(kind + " " + quant + " " + cfg);
        const std::string base = "quant_mode=" + quant + (cfg.empty() ? "" : " " + cfg);
        EXPECT_EQ(TrainModel(data, BaseParams(base + " cuda_plan=auto"), 12),
                  TrainModel(data, BaseParams(base + " cuda_plan=auto,warp_find:off"), 12));
      }
    }
  }
}

TEST_F(WarpFindOnCard, BitIdenticalWithNonConstantHessians) {
  const std::vector<std::pair<std::string, std::string>> objectives = {
      {"binary", "objective=binary"},
      {"multiclass", "objective=multiclass num_class=3"},
  };
  for (const std::string kind : {"dense", "fewbin", "nan", "nan-mfb0"}) {
    for (const auto& [obj_name, obj_params] : objectives) {
      const Data data = MakeData(kind, 60001, 0, obj_name);
      for (const std::string quant : {"stochastic", "fixedpoint"}) {
        SCOPED_TRACE(kind + " " + obj_name + " " + quant);
        const std::string base = "quant_mode=" + quant + " " + obj_params;
        EXPECT_EQ(TrainModel(data, BaseParams(base + " cuda_plan=auto"), 8),
                  TrainModel(data, BaseParams(base + " cuda_plan=auto,warp_find:off"), 8));
      }
    }
  }
}

TEST_F(WarpFindOnCard, KeysBitIdenticalWhenOff) {
  const std::vector<std::string> plans = {
      "warp_find_mid_ppl:off",
      "find_prune_fp32:off",
      "find_prune_sure:off",
      "find_select_int:off",
      "find_compact_survivors:off",
      "warp_find_mid_ppl:off,find_prune_fp32:off,find_prune_sure:off,find_select_int:off,find_compact_survivors:off",
  };
  for (const std::string kind : {"dense", "nan", "mixed", "boundwidth"}) {
    const Data data = MakeData(kind, 60001, 0, "binary");
    const std::string base = "quant_mode=stochastic objective=binary";
    const std::string def = TrainModel(data, BaseParams(base + " cuda_plan=auto"), 8);
    for (const std::string& plan : plans) {
      SCOPED_TRACE(kind + " " + plan);
      EXPECT_EQ(def, TrainModel(data, BaseParams(base + " cuda_plan=auto," + plan), 8));
    }
  }
}

TEST_F(WarpFindOnCard, NarrowOnlyTreesBitIdentical) {
  const Data data = MakeData("narrowplus", 60001, 0);
  for (const std::string quant : {"stochastic", "fixedpoint"}) {
    SCOPED_TRACE(quant);
    const std::string base = "quant_mode=" + quant + " feature_fraction=0.2";
    EXPECT_EQ(TrainModel(data, BaseParams(base + " cuda_plan=auto"), 16),
              TrainModel(data, BaseParams(base + " cuda_plan=auto,warp_find:off"), 16));
  }
}

TEST_F(WarpFindOnCard, BitIdenticalWith32BitLeafHistograms) {
  const Data data = MakeData("dense", 1200000, 0);
  const std::string base = "quant_mode=fixedpoint num_leaves=15 max_depth=4";
  EXPECT_EQ(TrainModel(data, BaseParams(base + " cuda_plan=auto"), 6),
            TrainModel(data, BaseParams(base + " cuda_plan=auto,warp_find:off"), 6));
}

TEST_F(WarpFindOnCard, DatasetsReachIntendedFinder) {
  struct Case {
    const char* kind;
    bool categorical;
    const char* extra;
    const char* expected;
    const char* objective;
  };
  const std::vector<Case> cases = {
      {"dense", false, "", "warp (tier: wide)", "regression"},
      {"fewbin", false, "", "warp (tier: few-position)", "regression"},
      {"nan", false, "", "warp (tier: wide)", "regression"},
      {"nan-mfb0", false, "", "warp (tier: few-position)", "regression"},
      {"mixed", false, "", "warp (tier: few-position + wide)", "regression"},
      {"mixed", false, "feature_fraction=0.5", "warp (tier: few-position + wide)", "regression"},
      {"boundwidth", false, "", "warp (tier: few-position + wide)", "regression"},
      {"dense", false, "objective=binary", "warp (tier: wide)", "binary"},
      {"dense", false, "objective=multiclass num_class=3", "warp (tier: wide)", "multiclass"},
      {"dense", false, "cuda_plan=auto,warp_find:off", "block", "regression"},
      {"dense", false, "cuda_precision=fp32", "warp (tier: wide)", "regression"},
      {"dense", false, "cuda_precision=fp32 cuda_plan=auto,warp_find_fp32:off", "block", "regression"},
      {"dense", true, "", "warp+block (tier: wide)", "regression"},
      {"dense", true, "cuda_plan=auto,warp_find_mixed_cat:off", "block", "regression"},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(std::string(c.kind) + " " + c.extra + (c.categorical ? " cat" : ""));
    const Data data = MakeData(c.kind, 20000, 0, c.objective);
    const auto kernels = FinderKernels(data, c.categorical, c.extra);
    ASSERT_FALSE(kernels.empty()) << "no split-finder launch was logged";
    for (const std::string& k : kernels) EXPECT_EQ(k, c.expected);
  }
}

TEST_F(WarpFindOnCard, MaxDeltaStepPruningBitIdentical) {
  for (const std::string kind : {"dense", "nan"}) {
    const Data data = MakeData(kind, 60001, 0, "binary");
    for (const std::string cap : {"0.01", "0.5", "1e-13"}) {
      SCOPED_TRACE(kind + " cap=" + cap);
      const std::string base = "quant_mode=stochastic objective=binary max_delta_step=" + cap;
      const std::string def = TrainModel(data, BaseParams(base + " cuda_plan=auto"), 8);
      const std::string no_prune = TrainModel(data, BaseParams(base + " cuda_plan=auto,find_prune_fp32:off"), 8);
      const std::string block = TrainModel(data, BaseParams(base + " cuda_plan=auto,warp_find:off"), 8);
      EXPECT_EQ(def, no_prune);
      EXPECT_EQ(def, block);
    }
  }
}

TEST_F(WarpFindOnCard, NarrowOnlyTreesTakeNarrowLaunch) {
  const Data data = MakeData("narrowplus", 20000, 0);
  const auto kernels = FinderKernels(data, false, "feature_fraction=0.2", 16);
  const std::set<std::string> unique(kernels.begin(), kernels.end());
  EXPECT_EQ(unique, (std::set<std::string>{"warp (tier: few-position)", "warp (tier: few-position + wide)"}));
}

TEST_F(WarpFindOnCard, CoalescedManySurvivorsBitIdentical) {
  constexpr int32_t kRows = 4096;
  constexpr int32_t kCols = 8;
  Data data{kRows, kCols, std::vector<float>(static_cast<size_t>(kRows) * kCols), {}, std::vector<float>(kRows, 1.0f)};
  for (int32_t r = 0; r < kRows; ++r) {
    const float v = static_cast<float>(r % 200);
    for (int32_t c = 0; c < kCols; ++c) data.x[static_cast<size_t>(r) * kCols + c] = v;
  }
  for (const std::string quant : {"fixedpoint", "stochastic"}) {
    SCOPED_TRACE(quant);
    const std::string base =
        "device_type=cuda objective=regression num_leaves=31 max_depth=6 min_data_in_leaf=20 learning_rate=0.1 "
        "seed=7 verbose=-1 max_bin=255 boost_from_average=false lambda_l2=0.0 quant_mode=" +
        quant;
    const std::string coal = TrainModel(data, base + " cuda_plan=auto,find_split_small:off", 6);
    const std::string no_p = TrainModel(data, base + " cuda_plan=auto,find_split_small:off,find_prune_fp32:off", 6);
    const std::string blk = TrainModel(data, base + " cuda_plan=auto,warp_find:off", 6);
    EXPECT_EQ(coal, no_p);
    EXPECT_EQ(coal, blk);
  }
}

TEST_F(WarpFindOnCard, ZeroGradientSideBitIdentical) {
  constexpr int32_t kRows = 4096;
  constexpr int32_t kCols = 8;
  Data data{kRows, kCols, std::vector<float>(static_cast<size_t>(kRows) * kCols), {}, std::vector<float>(kRows, 0.0f)};
  const int32_t half = kRows / 2;
  for (int32_t r = 0; r < kRows; ++r) {
    const float bin = static_cast<float>(r / (kRows / 128));
    for (int32_t c = 0; c < kCols; ++c) data.x[static_cast<size_t>(r) * kCols + c] = bin;
    if (r < half) {
      data.y[r] = (r % 2 == 0) ? 1.0f : -1.0f;
    } else {
      data.y[r] = bin >= 96.0f ? 2.0f : -0.5f;
    }
  }
  for (const std::string quant : {"fixedpoint", "stochastic"}) {
    SCOPED_TRACE(quant);
    const std::string base =
        "device_type=cuda objective=regression num_leaves=31 max_depth=6 min_data_in_leaf=20 learning_rate=0.1 "
        "seed=11 verbose=-1 max_bin=255 boost_from_average=false quant_mode=" +
        quant;
    const std::string coal = TrainModel(data, base + " cuda_plan=auto,find_split_small:off", 6);
    const std::string no_p = TrainModel(data, base + " cuda_plan=auto,find_split_small:off,find_prune_fp32:off", 6);
    const std::string blk = TrainModel(data, base + " cuda_plan=auto,warp_find:off", 6);
    EXPECT_EQ(coal, no_p);
    EXPECT_EQ(coal, blk);
  }
}

#else

TEST(WarpFindOnCard, DeviceChecks) { GTEST_SKIP() << "built without CUDA"; }

#endif  // USE_CUDA

}  // namespace
