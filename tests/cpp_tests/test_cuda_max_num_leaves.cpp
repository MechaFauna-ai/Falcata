/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * CUDA training at the largest num_leaves (131072).
 *
 * A level of the batched (hybrid / selective / device-level) flows launches its kernels with the level's split pairs on
 * grid y, which CUDA caps at 65535. A tree that may reach 131072 leaves can reach a level of 65536 pairs: the
 * fix/subtract launch failed with "[CUDA] invalid argument" (cuda_pdl_launch.hpp). Such budgets now take the per-split
 * loop.
 *
 * Moved from tests/python_package_test/test_cuda_max_num_leaves.py.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "train_harness.hpp"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

#ifdef USE_CUDA

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    cudaGetLastError();
    return false;
  }
  return true;
}

class MaxNumLeavesOnCard : public testing::TestWithParam<std::string> {
 protected:
  void SetUp() override {
    if (!HasCudaDevice()) {
      GTEST_SKIP() << "no CUDA device is visible";
    }
  }
};

TEST_P(MaxNumLeavesOnCard, TrainsWithLargestNumLeaves) {
  constexpr int32_t kRows = 300000;
  constexpr int32_t kCols = 10;
  constexpr int32_t kPredictRows = 1000;

  std::mt19937 rng(0);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  train_harness::Data data{kRows, kCols, std::vector<float>(static_cast<size_t>(kRows) * kCols), {},
                           std::vector<float>(kRows)};
  for (int32_t r = 0; r < kRows; ++r) {
    const size_t base = static_cast<size_t>(r) * kCols;
    for (int32_t c = 0; c < kCols; ++c) {
      data.x[base + c] = normal(rng);
    }
    const float x0 = data.x[base];
    const float x1 = data.x[base + 1];
    data.y[r] = x0 + 0.5f * x1 * x1 + 0.3f * normal(rng);
  }

  const std::string& quant_mode = GetParam();
  const std::string params =
      "objective=regression device_type=cuda num_leaves=131072 max_bin=15 min_data_in_leaf=1 "
      "min_sum_hessian_in_leaf=0.0 quant_mode=" +
      quant_mode + " deterministic=true verbose=-1";

  const train_harness::Dataset dataset(data, params);
  train_harness::Booster booster(dataset, params);
  booster.Update(1);
  ASSERT_EQ(booster.NumTrees(), 1);

  train_harness::Data head{kPredictRows, kCols,
                           std::vector<float>(data.x.begin(),
                                              data.x.begin() + static_cast<size_t>(kPredictRows) * kCols),
                           {}, {}};
  const std::vector<double> preds = booster.Predict(head, C_API_PREDICT_NORMAL);
  ASSERT_EQ(preds.size(), static_cast<size_t>(kPredictRows));
  for (size_t i = 0; i < preds.size(); ++i) {
    ASSERT_TRUE(std::isfinite(preds[i])) << "non-finite prediction at index " << i << " for quant_mode=" << quant_mode;
  }
}

INSTANTIATE_TEST_SUITE_P(QuantModes, MaxNumLeavesOnCard, testing::Values(std::string("fixedpoint"), std::string("none")),
                         [](const testing::TestParamInfo<std::string>& info) { return info.param; });

#endif  // USE_CUDA

}  // namespace
