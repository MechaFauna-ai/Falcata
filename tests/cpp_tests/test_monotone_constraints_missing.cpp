/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#include <Falcata/c_api.h>
#include <gtest/gtest.h>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace Falcata {
namespace {

void CheckMonotoneOnData(const char* device_type,
                         const char* method,
                         const std::vector<int>& mc,
                         bool missing_in_constrained,
                         bool missing_in_unconstrained,
                         bool zero_as_missing,
                         int seed) {
  const int32_t n_rows = 1000;
  const int32_t n_feat = static_cast<int32_t>(mc.size());
  std::mt19937 rng(static_cast<uint32_t>(seed));
  std::normal_distribution<double> norm(0.0, 1.0);
  std::uniform_real_distribution<double> unif(0.0, 1.0);

  std::vector<double> X(static_cast<size_t>(n_rows) * static_cast<size_t>(n_feat));
  std::vector<float> y(static_cast<size_t>(n_rows));
  for (int32_t r = 0; r < n_rows; ++r) {
    double target = 0.0;
    for (int32_t f = 0; f < n_feat; ++f) {
      const double v = norm(rng);
      X[static_cast<size_t>(r) * static_cast<size_t>(n_feat) + static_cast<size_t>(f)] = v;
      if (mc[static_cast<size_t>(f)] > 0) {
        target += v;
      } else if (mc[static_cast<size_t>(f)] < 0) {
        target -= v;
      } else {
        target += std::sin(2.0 * v);
      }
    }
    y[static_cast<size_t>(r)] = static_cast<float>(target + 0.5 * norm(rng));
    for (int32_t f = 0; f < n_feat; ++f) {
      const bool inject = (mc[static_cast<size_t>(f)] != 0) ? missing_in_constrained : missing_in_unconstrained;
      if (inject && unif(rng) < 0.12) {
        X[static_cast<size_t>(r) * static_cast<size_t>(n_feat) + static_cast<size_t>(f)] =
            zero_as_missing ? 0.0 : std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

  std::string mc_str;
  for (size_t i = 0; i < mc.size(); ++i) {
    if (i > 0) mc_str += ",";
    mc_str += std::to_string(mc[i]);
  }
  std::string params = "objective=regression verbosity=-1 num_threads=1 device_type=" + std::string(device_type) +
                       " monotone_constraints=" + mc_str + " monotone_constraints_method=" + std::string(method) +
                       " zero_as_missing=" + std::string(zero_as_missing ? "true" : "false") +
                       " seed=" + std::to_string(seed);

  DatasetHandle dtrain = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT64, n_rows, n_feat, 1, params.c_str(), nullptr,
                                     &dtrain),
            0);
  ASSERT_EQ(FLC_DatasetSetField(dtrain, "label", y.data(), n_rows, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(dtrain, params.c_str(), &booster), 0);
  int is_finished = 0;
  for (int it = 0; it < 20; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
    if (is_finished) break;
  }

  // Test dense grids along each constrained feature for multiple fixed backgrounds (all-finite and NaN-containing).
  constexpr int32_t kGrid = 120;
  std::vector<std::vector<double>> backgrounds = {
      std::vector<double>(static_cast<size_t>(n_feat), 0.25),
      std::vector<double>(static_cast<size_t>(n_feat), -0.75),
      std::vector<double>(static_cast<size_t>(n_feat),
                          zero_as_missing ? 0.0 : std::numeric_limits<double>::quiet_NaN()),
  };
  if (n_feat >= 3) {
    std::vector<double> mixed(static_cast<size_t>(n_feat), 0.4);
    mixed[static_cast<size_t>(n_feat - 1)] = zero_as_missing ? 0.0 : std::numeric_limits<double>::quiet_NaN();
    backgrounds.push_back(std::move(mixed));
  }

  std::vector<double> grid_x(static_cast<size_t>(kGrid) * static_cast<size_t>(n_feat));
  std::vector<double> preds(static_cast<size_t>(kGrid));
  for (int32_t c = 0; c < n_feat; ++c) {
    if (mc[static_cast<size_t>(c)] == 0) continue;
    const int sign = mc[static_cast<size_t>(c)];
    for (const auto& bg : backgrounds) {
      for (int32_t g = 0; g < kGrid; ++g) {
        for (int32_t f = 0; f < n_feat; ++f) {
          grid_x[static_cast<size_t>(g) * static_cast<size_t>(n_feat) + static_cast<size_t>(f)] =
              bg[static_cast<size_t>(f)];
        }
        double val = -3.0 + 6.0 * static_cast<double>(g) / static_cast<double>(kGrid - 1);
        if (zero_as_missing && std::abs(val) < 1e-6) {
          val = 1e-4;
        }
        grid_x[static_cast<size_t>(g) * static_cast<size_t>(n_feat) + static_cast<size_t>(c)] = val;
      }
      int64_t out_len = 0;
      ASSERT_EQ(FLC_BoosterPredictForMat(booster, grid_x.data(), C_API_DTYPE_FLOAT64, kGrid, n_feat, 1,
                                         C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &out_len, preds.data()),
                0);
      for (int32_t g = 0; g + 1 < kGrid; ++g) {
        const double diff = static_cast<double>(sign) * (preds[static_cast<size_t>(g + 1)] - preds[static_cast<size_t>(g)]);
        EXPECT_GE(diff, -1e-9) << "device=" << device_type << " method=" << method << " seed=" << seed
                               << " feat=" << c << " g=" << g << " diff=" << diff;
      }
    }
  }

  ASSERT_EQ(FLC_BoosterFree(booster), 0);
  ASSERT_EQ(FLC_DatasetFree(dtrain), 0);
}

TEST(MonotoneConstraintsMissing1497, CPUIntermediateAndAdvanced) {
  for (const char* method : {"intermediate", "advanced"}) {
    // Reproducer scenario: missing only in unconstrained feature.
    for (int s = 0; s < 10; ++s) {
      CheckMonotoneOnData("cpu", method, {1, 0}, false, true, false, s);
    }
    // Missing only in constrained feature.
    for (int s = 0; s < 5; ++s) {
      CheckMonotoneOnData("cpu", method, {1, -1, 0, 0}, true, false, false, 100 + s);
    }
    // Missing in both constrained and unconstrained features.
    for (int s = 0; s < 5; ++s) {
      CheckMonotoneOnData("cpu", method, {1, -1, 0, 0}, true, true, false, 200 + s);
    }
    // zero_as_missing=true.
    for (int s = 0; s < 3; ++s) {
      CheckMonotoneOnData("cpu", method, {1, 0}, true, true, true, 300 + s);
    }
  }
}

#ifdef USE_CUDA
TEST(MonotoneConstraintsMissing1497, CUDAIntermediateAndAdvanced) {
  int dev_cnt = 0;
  if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
    GTEST_SKIP() << "No CUDA device available.";
  }
  for (const char* method : {"intermediate", "advanced"}) {
    for (int s = 0; s < 10; ++s) {
      CheckMonotoneOnData("cuda", method, {1, 0}, false, true, false, s);
    }
    for (int s = 0; s < 5; ++s) {
      CheckMonotoneOnData("cuda", method, {1, -1, 0, 0}, true, false, false, 100 + s);
    }
    for (int s = 0; s < 5; ++s) {
      CheckMonotoneOnData("cuda", method, {1, -1, 0, 0}, true, true, false, 200 + s);
    }
    for (int s = 0; s < 3; ++s) {
      CheckMonotoneOnData("cuda", method, {1, 0}, true, true, true, 300 + s);
    }
  }
}
#endif

}  // namespace
}  // namespace Falcata
