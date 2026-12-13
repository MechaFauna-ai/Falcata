/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

bool HasCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

TEST(CUDAEnsembleAggregate, ExactParityWithCPUAcrossAllModesAndTies) {
  if (!HasCudaDevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  constexpr int64_t kRows = 257;
  constexpr int32_t kMembers = 5;
  std::mt19937 rng(777);
  std::uniform_real_distribution<double> dist(-3.0, 3.0);
  std::vector<double> raw(static_cast<size_t>(kRows * kMembers));
  for (int64_t i = 0; i < kRows; ++i) {
    for (int32_t k = 0; k < kMembers; ++k) {
      // Inject ties, -0.0/+0.0, and a constant column (k==3)
      if (k == 3) {
        raw[static_cast<size_t>(i * kMembers + k)] = 1.25;
      } else if (i % 7 == 0) {
        raw[static_cast<size_t>(i * kMembers + k)] = (i % 14 == 0) ? -0.0 : 0.0;
      } else if (i % 5 == 0) {
        raw[static_cast<size_t>(i * kMembers + k)] = 0.75;
      } else {
        raw[static_cast<size_t>(i * kMembers + k)] = dist(rng);
      }
    }
  }
  std::vector<double> w = {0.1, 0.2, 0.3, 0.15, 0.25};
  std::vector<double> deltas = {0.2, -0.1, 0.0, 0.3, -0.4};
  std::vector<double> sigs = {1.0, 1.5, 2.0, 0.8, 1.2};

  double* d_raw = nullptr;
  ASSERT_EQ(cudaMalloc(&d_raw, raw.size() * sizeof(double)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_raw, raw.data(), raw.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

  double* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, raw.size() * sizeof(double)), cudaSuccess);

  for (int agg_mode : {0, 1, 2, 3}) {
    const size_t out_n = (agg_mode == 3) ? raw.size() : static_cast<size_t>(kRows);
    std::vector<double> cpu_out(out_n, 0.0);
    std::vector<double> gpu_out(out_n, 0.0);
    ASSERT_EQ(FLC_EnsembleAggregatePredictions(
                  raw.data(), kRows, kMembers, agg_mode, 1, 0, w.data(), deltas.data(), sigs.data(),
                  0, -1, nullptr, 0, cpu_out.data()),
              0);
    ASSERT_EQ(FLC_EnsembleAggregatePredictions(
                  d_raw, kRows, kMembers, agg_mode, 1, 0, w.data(), deltas.data(), sigs.data(),
                  1, -1, nullptr, 0, d_out),
              0);
    ASSERT_EQ(cudaMemcpy(gpu_out.data(), d_out, out_n * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t i = 0; i < out_n; ++i) {
      EXPECT_NEAR(gpu_out[i], cpu_out[i], 1e-12) << "mode=" << agg_mode << " idx=" << i;
    }
  }

  ASSERT_EQ(cudaFree(d_out), cudaSuccess);
  ASSERT_EQ(cudaFree(d_raw), cudaSuccess);
}

}  // namespace

#endif  // USE_CUDA
