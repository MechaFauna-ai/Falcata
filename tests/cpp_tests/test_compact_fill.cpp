/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * The tiled 4-bit compact fill must write exactly the bytes of the per-cell fill.
 *
 * cuda_plan key tiled_fill switches the per-tree compact-column fill between a shared-memory tiled kernel and the
 * per-cell kernel. Both gather the same nibbles, so the trained model must be byte-identical whichever runs. The sweep
 * covers source layout (column-major copy vs packed rows), row counts that do not fill the last tile, odd
 * sampled-column counts (padding slots), several feature partitions, and more byte slots than one tile holds (which
 * keeps the per-cell kernel). Only the deterministic (quantized) modes are compared.
 *
 * view_mode:compact is forced for kernel coverage because auto's view-pair rule can choose the masked full view and
 * bypass compact fill entirely. Default dispatch over the gate is checked separately, including model identity
 * against the forced compact view.
 *
 * Moved from tests/python_package_test/test_compact_fill.py.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <regex>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "train_harness.hpp"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

#ifdef USE_CUDA

using train_harness::Data;
using train_harness::LogCapture;
using train_harness::RandomData;
using train_harness::ScopedSwitch;
using train_harness::Train;

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    cudaGetLastError();
    return false;
  }
  return true;
}

class CompactFillOnCard : public testing::Test {
 protected:
  void SetUp() override {
    if (!HasCudaDevice()) {
      GTEST_SKIP() << "no CUDA device is visible";
    }
  }
};

constexpr const char* kCompact = "auto,view_mode:compact";
constexpr int kRounds = 12;

struct Shape {
  const char* name;
  int32_t rows;
  int32_t cols;
  double feature_fraction;
};

struct FillEntry {
  std::string kernel;
  int slots;
  int partitions;
};

std::string MakeParams(double feature_fraction, const std::string& quant, const std::string& plan, int verbosity) {
  std::ostringstream out;
  out << "objective=regression device_type=cuda num_leaves=31 max_depth=6 min_data_in_leaf=50 max_bin=15"
      << " learning_rate=0.1 seed=3 verbosity=" << verbosity << " feature_fraction=" << feature_fraction
      << " quant_mode=" << quant << " cuda_plan=" << plan;
  return out.str();
}

std::vector<FillEntry> ParseFillKernels(const std::string& log) {
  static const std::regex kPattern(R"(compact fill: (\S+) 4-bit kernel, (\d+) byte slots in (\d+) partitions)");
  std::vector<FillEntry> out;
  for (std::sregex_iterator it(log.begin(), log.end(), kPattern), end; it != end; ++it) {
    out.push_back({(*it)[1].str(), std::stoi((*it)[2].str()), std::stoi((*it)[3].str())});
  }
  return out;
}

int CountOccurrences(const std::string& text, const std::string& needle) {
  int count = 0;
  for (size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + needle.size())) {
    ++count;
  }
  return count;
}

std::string RunDiag(const Data& data, double feature_fraction, const std::string& plan, const std::string& quant,
                    std::string* model_out = nullptr) {
  const ScopedSwitch diag("FALCATA_DEBUG", "diag");
  LogCapture log;
  const std::string model = Train(data, MakeParams(feature_fraction, quant, plan, 1), kRounds);
  if (model_out != nullptr) {
    *model_out = model;
  }
  return log.text();
}

TEST_F(CompactFillOnCard, TiledFillIsBitIdentical) {
  const std::vector<Shape> shapes = {
      {"few-slots", 50001, 120, 0.15},        // one partition, odd row count
      {"odd-columns", 20000, 121, 0.55},      // odd sampled-column counts: padding slots
      {"many-tiles", 300000, 64, 0.5},
      {"multi-partition", 30001, 1200, 0.2},  // ~120 slots over several partitions, odd rows
      {"at-gate", 30000, 1200, 0.42},         // ~252 slots: just under the 256-slot tile
      {"more-partitions", 40003, 2000, 0.1},
      {"one-tile-plus", 131, 600, 0.3},       // barely more than one 128-row tile
      {"over-gate", 30000, 1200, 0.5},        // > 256 slots: per-cell kernel in both arms
  };
  for (const Shape& s : shapes) {
    // 14 values: bins span the full nibble, so a dropped or masked high bit changes the model
    const Data data = RandomData(s.rows, s.cols, 14, static_cast<uint32_t>(s.rows + s.cols), true);
    for (const char* colmajor : {"on", "off"}) {
      for (const char* quant : {"stochastic", "fixedpoint"}) {
        SCOPED_TRACE(std::string(s.name) + " colmajor=" + colmajor + " quant=" + quant);
        const std::string plan = std::string(kCompact) + ",colmajor_fill:" + colmajor;
        const std::string tiled = Train(data, MakeParams(s.feature_fraction, quant, plan, -1), kRounds);
        const std::string per_cell =
            Train(data, MakeParams(s.feature_fraction, quant, plan + ",tiled_fill:off", -1), kRounds);
        EXPECT_TRUE(tiled == per_cell) << s.name << " tiled vs per-cell mismatch";
      }
    }
  }
}

TEST_F(CompactFillOnCard, ShapesReachIntendedFillKernel) {
  struct DiagCase {
    int32_t rows;
    int32_t cols;
    double feature_fraction;
    const char* kernel;
    bool multi_partition;
  };
  const std::vector<DiagCase> cases = {
      {30001, 1200, 0.2, "tiled", true},
      {30000, 1200, 0.42, "tiled", true},
      {40003, 2000, 0.1, "tiled", true},
      {30000, 1200, 0.5, "per-cell", true},
  };
  for (const DiagCase& c : cases) {
    const Data data = RandomData(c.rows, c.cols, 14, 0, true);
    for (const char* colmajor : {"on", "off"}) {
      const std::string plan = std::string(kCompact) + ",colmajor_fill:" + colmajor;
      const std::vector<std::tuple<const char*, const char*>> arms = {
          {"", std::string(colmajor) == "on" ? c.kernel : "per-cell"},
          {",tiled_fill:off", "per-cell"},
      };
      for (const auto& [extra, expected_kernel] : arms) {
        SCOPED_TRACE(std::to_string(c.rows) + "x" + std::to_string(c.cols) + " ff=" +
                     std::to_string(c.feature_fraction) + " colmajor=" + colmajor + " extra=" + extra);
        const std::string log = RunDiag(data, c.feature_fraction, plan + extra, "stochastic");
        const std::vector<FillEntry> fills = ParseFillKernels(log);
        // A legacy column-major copy is ready from tree two; the direct store is ready at tree one.
        ASSERT_EQ(fills.size(), static_cast<size_t>(kRounds)) << log;
        for (size_t i = 1; i < fills.size(); ++i) {
          EXPECT_EQ(fills[i].kernel, expected_kernel);
          EXPECT_EQ(fills[i].partitions > 1, c.multi_partition);
        }
      }
    }
  }
}

TEST_F(CompactFillOnCard, DefaultOverGateUsesMaskWithoutChangingModel) {
  const Data data = RandomData(30000, 1200, 14, 0, true);
  for (const char* quant : {"stochastic", "fixedpoint"}) {
    SCOPED_TRACE(std::string("quant=") + quant);
    std::string default_model;
    std::string compact_model;
    const std::string default_log = RunDiag(data, 0.5, "auto", quant, &default_model);
    const std::string compact_log = RunDiag(data, 0.5, kCompact, quant, &compact_model);

    EXPECT_EQ(CountOccurrences(default_log, "colmajor_direct: mask regime"), 1) << default_log;
    EXPECT_EQ(CountOccurrences(default_log, "colmajor_direct: compact regime"), 0) << default_log;
    EXPECT_TRUE(ParseFillKernels(default_log).empty()) << default_log;

    EXPECT_EQ(CountOccurrences(compact_log, "colmajor_direct: compact regime"), 1) << compact_log;
    EXPECT_EQ(CountOccurrences(compact_log, "colmajor_direct: mask regime"), 0) << compact_log;
    const std::vector<FillEntry> fills = ParseFillKernels(compact_log);
    ASSERT_EQ(fills.size(), static_cast<size_t>(kRounds)) << compact_log;
    for (const FillEntry& f : fills) {
      EXPECT_EQ(f.kernel, "per-cell");
      EXPECT_GT(f.slots, 256);
      EXPECT_GT(f.partitions, 1);
    }

    EXPECT_FALSE(default_model.empty());
    EXPECT_TRUE(default_model == compact_model) << "auto vs view_mode:compact model mismatch";
  }
}

#else

TEST(CompactFillOnCard, DeviceChecks) { GTEST_SKIP() << "built without CUDA"; }

#endif  // USE_CUDA

}  // namespace
