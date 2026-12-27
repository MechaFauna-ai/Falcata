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
#include <cstring>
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

TEST(CUDAEnsembleAggregate, NaNCanonicalizationLargeNAndEdgeCases) {
  if (!HasCudaDevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }

  // Test negative qNaN (0xFFF8...) + positive qNaN + -Inf + +Inf + ties + large N (>= 16384 triggers DeviceRadixSort).
  constexpr int64_t kRows = 16500;
  constexpr int32_t kMembers = 3;
  std::mt19937 rng(999);
  std::uniform_real_distribution<double> dist(-5.0, 5.0);
  std::vector<double> raw(static_cast<size_t>(kRows * kMembers));
  double neg_nan = 0.0;
  const uint64_t neg_nan_bits = 0xfff8000000000000ULL;
  std::memcpy(&neg_nan, &neg_nan_bits, sizeof(double));
  for (int64_t i = 0; i < kRows; ++i) {
    for (int32_t k = 0; k < kMembers; ++k) {
      raw[static_cast<size_t>(i * kMembers + k)] = (i % 10 == 0) ? 0.5 : dist(rng);
    }
  }
  raw[0] = neg_nan;
  raw[3] = std::numeric_limits<double>::quiet_NaN();
  raw[6] = -std::numeric_limits<double>::infinity();
  raw[9] = std::numeric_limits<double>::infinity();
  raw[12] = -0.0;
  raw[15] = 0.0;

  double *d_raw = nullptr, *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_raw, raw.size() * sizeof(double)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, static_cast<size_t>(kRows) * sizeof(double)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_raw, raw.data(), raw.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

  std::vector<double> cpu_out(static_cast<size_t>(kRows)), gpu_out(static_cast<size_t>(kRows));
  ASSERT_EQ(FLC_EnsembleAggregatePredictions(
                raw.data(), kRows, kMembers, 2, 0, 1, nullptr, nullptr, nullptr,
                0, -1, nullptr, 0, cpu_out.data()),
            0);
  ASSERT_EQ(FLC_EnsembleAggregatePredictions(
                d_raw, kRows, kMembers, 2, 0, 1, nullptr, nullptr, nullptr,
                1, -1, nullptr, 0, d_out),
            0);
  ASSERT_EQ(cudaMemcpy(gpu_out.data(), d_out, static_cast<size_t>(kRows) * sizeof(double), cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int64_t i = 0; i < kRows; ++i) {
    EXPECT_NEAR(gpu_out[static_cast<size_t>(i)], cpu_out[static_cast<size_t>(i)], 1e-12) << "row=" << i;
  }

  // Edge case: nrow = 1, K = 1
  std::vector<double> one_cpu(1, 99.0), one_gpu(1, 99.0);
  ASSERT_EQ(FLC_EnsembleAggregatePredictions(raw.data(), 1, 1, 2, 0, 1, nullptr, nullptr, nullptr, 0, -1, nullptr, 0, one_cpu.data()), 0);
  ASSERT_EQ(FLC_EnsembleAggregatePredictions(d_raw, 1, 1, 2, 0, 1, nullptr, nullptr, nullptr, 1, -1, nullptr, 0, d_out), 0);
  ASSERT_EQ(cudaMemcpy(one_gpu.data(), d_out, sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_DOUBLE_EQ(one_cpu[0], 0.0);
  EXPECT_DOUBLE_EQ(one_gpu[0], 0.0);

  ASSERT_EQ(cudaFree(d_out), cudaSuccess);
  ASSERT_EQ(cudaFree(d_raw), cudaSuccess);
}

TEST(CUDAEnsembleAggregate, ScaledRankParityNonFMA) {
  if (!HasCudaDevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  // Regression test for non-FMA tie parity: on CPU (-ffp-contract=off),
  // 0.8 * 1.5 + (-1.0) == 0.8000000000000002 * 1.5 + (-1.0), so both tie at rank 0.5.
  std::vector<double> raw = {0.8, 0.8000000000000002};
  std::vector<double> scales = {1.5};
  std::vector<double> deltas = {-1.0};
  std::vector<double> cpu_out(2, 0.0), gpu_out(2, 0.0);
  ASSERT_EQ(FLC_EnsembleAggregatePredictionsEx(
                raw.data(), 2, 1, 2, 0, 1, nullptr, deltas.data(), nullptr, scales.data(),
                0, -1, nullptr, 0, cpu_out.data()),
            0);
  double *d_raw = nullptr, *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_raw, raw.size() * sizeof(double)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, 2 * sizeof(double)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_raw, raw.data(), raw.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(FLC_EnsembleAggregatePredictionsEx(
                d_raw, 2, 1, 2, 0, 1, nullptr, deltas.data(), nullptr, scales.data(),
                1, -1, nullptr, 0, d_out),
            0);
  ASSERT_EQ(cudaMemcpy(gpu_out.data(), d_out, 2 * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_DOUBLE_EQ(cpu_out[0], 0.5);
  EXPECT_DOUBLE_EQ(cpu_out[1], 0.5);
  EXPECT_DOUBLE_EQ(gpu_out[0], cpu_out[0]);
  EXPECT_DOUBLE_EQ(gpu_out[1], cpu_out[1]);
  ASSERT_EQ(cudaFree(d_out), cudaSuccess);
  ASSERT_EQ(cudaFree(d_raw), cudaSuccess);
}

}  // namespace

#endif  // USE_CUDA
