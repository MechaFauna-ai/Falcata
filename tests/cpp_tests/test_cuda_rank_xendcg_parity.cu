/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <Falcata/config.h>
#include <Falcata/cuda/cuda_random.hpp>
#include <Falcata/dataset.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../src/objective/cuda/cuda_rank_objective.hpp"

namespace {

using Falcata::data_size_t;
using Falcata::label_t;
using Falcata::score_t;

__global__ void CompareFastPhiAgainstPowKernel(const label_t* labels, const double* rands,
                                               int n, uint64_t* ref_bits, uint64_t* fast_bits) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) {
    return;
  }
  const label_t l = labels[i];
  const double g = rands[i];
  const double ref = pow(2.0, static_cast<double>(l)) - g;
  double fast = 0.0;
  if (l >= static_cast<label_t>(0) && l <= static_cast<label_t>(10)) {
    const unsigned int k = static_cast<unsigned int>(l);
    if (static_cast<label_t>(k) == l) {
      fast = static_cast<double>(1u << k) - g;
    } else {
      fast = pow(2.0, static_cast<double>(l)) - g;
    }
  } else {
    fast = pow(2.0, static_cast<double>(l)) - g;
  }
  ref_bits[i] = static_cast<uint64_t>(__double_as_longlong(ref));
  fast_bits[i] = static_cast<uint64_t>(__double_as_longlong(fast));
}

uint32_t FloatBits(const float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

void RunCUDARankXENDCGRounds(const std::vector<data_size_t>& query_sizes,
                             const std::vector<label_t>& labels,
                             const std::vector<std::vector<double>>& round_scores,
                             std::vector<std::vector<score_t>>* out_grads,
                             std::vector<std::vector<score_t>>* out_hess) {
  const data_size_t n = static_cast<data_size_t>(labels.size());
  Falcata::Config config;
  std::unordered_map<std::string, std::string> params = {
      {"objective", "rank_xendcg"},
      {"objective_seed", "17"},
  };
  config.Set(params);

  Falcata::Metadata metadata;
  metadata.Init(n, -1, -1);
  metadata.SetLabel(labels.data(), n);
  metadata.SetQuery(query_sizes.data(), static_cast<data_size_t>(query_sizes.size()));
  metadata.CreateCUDAMetadata(0);

  Falcata::CUDARankXENDCG objective(config);
  objective.Init(metadata, n);

  double* d_scores = nullptr;
  score_t* d_g = nullptr;
  score_t* d_h = nullptr;
  ASSERT_EQ(cudaMalloc(&d_scores, static_cast<size_t>(n) * sizeof(double)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_g, static_cast<size_t>(n) * sizeof(score_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_h, static_cast<size_t>(n) * sizeof(score_t)), cudaSuccess);

  out_grads->resize(round_scores.size());
  out_hess->resize(round_scores.size());
  for (size_t r = 0; r < round_scores.size(); ++r) {
    ASSERT_EQ(cudaMemcpy(d_scores, round_scores[r].data(),
                         static_cast<size_t>(n) * sizeof(double), cudaMemcpyHostToDevice),
              cudaSuccess);
    objective.GetGradients(d_scores, d_g, d_h);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    (*out_grads)[r].resize(n);
    (*out_hess)[r].resize(n);
    ASSERT_EQ(cudaMemcpy((*out_grads)[r].data(), d_g,
                         static_cast<size_t>(n) * sizeof(score_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy((*out_hess)[r].data(), d_h,
                         static_cast<size_t>(n) * sizeof(score_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
  }

  cudaFree(d_scores);
  cudaFree(d_g);
  cudaFree(d_h);
}

void RunCPURankXENDCGRounds(const std::vector<data_size_t>& query_sizes,
                            const std::vector<label_t>& labels,
                            const std::vector<std::vector<double>>& round_scores,
                            std::vector<std::vector<score_t>>* out_grads,
                            std::vector<std::vector<score_t>>* out_hess) {
  const data_size_t n = static_cast<data_size_t>(labels.size());
  Falcata::Config config;
  std::unordered_map<std::string, std::string> params = {
      {"objective", "rank_xendcg"},
      {"objective_seed", "17"},
  };
  config.Set(params);

  Falcata::Metadata metadata;
  metadata.Init(n, -1, -1);
  metadata.SetLabel(labels.data(), n);
  metadata.SetQuery(query_sizes.data(), static_cast<data_size_t>(query_sizes.size()));

  Falcata::RankXENDCG cpu_obj(config);
  cpu_obj.Init(metadata, n);

  out_grads->resize(round_scores.size());
  out_hess->resize(round_scores.size());
  for (size_t r = 0; r < round_scores.size(); ++r) {
    (*out_grads)[r].resize(n);
    (*out_hess)[r].resize(n);
    cpu_obj.GetGradients(round_scores[r].data(), (*out_grads)[r].data(), (*out_hess)[r].data());
  }
}

void VerifyMultiRoundParity(const std::vector<data_size_t>& query_sizes, uint32_t seed, int rounds) {
  const data_size_t n = std::accumulate(query_sizes.begin(), query_sizes.end(), data_size_t(0));
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> label_dist(0, 5);
  std::normal_distribution<double> score_dist(0.0, 1.0);

  std::vector<label_t> labels(n);
  for (data_size_t i = 0; i < n; ++i) {
    labels[i] = static_cast<label_t>(label_dist(rng));
  }
  std::vector<std::vector<double>> round_scores(rounds, std::vector<double>(n));
  for (int r = 0; r < rounds; ++r) {
    for (data_size_t i = 0; i < n; ++i) {
      round_scores[r][i] = score_dist(rng);
    }
  }

  std::vector<std::vector<score_t>> cuda_g1, cuda_h1, cuda_g2, cuda_h2, cpu_g, cpu_h;
  RunCUDARankXENDCGRounds(query_sizes, labels, round_scores, &cuda_g1, &cuda_h1);
  RunCUDARankXENDCGRounds(query_sizes, labels, round_scores, &cuda_g2, &cuda_h2);
  RunCPURankXENDCGRounds(query_sizes, labels, round_scores, &cpu_g, &cpu_h);

  for (int r = 0; r < rounds; ++r) {
    for (data_size_t i = 0; i < n; ++i) {
      ASSERT_EQ(FloatBits(cuda_g1[r][i]), FloatBits(cuda_g2[r][i]))
          << "non-deterministic grad at round " << r << " row " << i;
      ASSERT_EQ(FloatBits(cuda_h1[r][i]), FloatBits(cuda_h2[r][i]))
          << "non-deterministic hess at round " << r << " row " << i;
      ASSERT_TRUE(std::isfinite(cuda_g1[r][i]) && std::isfinite(cuda_h1[r][i]));
      ASSERT_NEAR(cuda_g1[r][i], cpu_g[r][i], 1e-5f)
          << "grad mismatch vs CPU at round " << r << " row " << i;
      ASSERT_NEAR(cuda_h1[r][i], cpu_h[r][i], 1e-5f)
          << "hess mismatch vs CPU at round " << r << " row " << i;
    }
  }
}

}  // namespace

TEST(CUDARankXENDCGParity, FastPhiBitIdenticalToDevicePow) {
  std::vector<label_t> labels;
  // Every integer 0..30 plus -0.0, negative, fractional, and >30 fallback values
  for (int k = 0; k <= 30; ++k) {
    labels.push_back(static_cast<label_t>(k));
  }
  const label_t extras[] = {-0.0f, -1.0f, -2.5f, 0.25f, 0.5f, 1.75f, 15.5f, 29.999f, 31.0f, 35.0f, 50.5f};
  for (label_t v : extras) {
    labels.push_back(v);
  }
  const int n = static_cast<int>(labels.size());
  std::vector<double> rands(n);
  uint32_t state = 42u;
  for (int i = 0; i < n; ++i) {
    state = Falcata::CUDARandom::AdvanceState(state, 1u);
    rands[i] = static_cast<double>(Falcata::CUDARandom::FloatFromState(state));
  }

  label_t* d_labels = nullptr;
  double* d_rands = nullptr;
  uint64_t* d_ref = nullptr;
  uint64_t* d_fast = nullptr;
  ASSERT_EQ(cudaMalloc(&d_labels, n * sizeof(label_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_rands, n * sizeof(double)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ref, n * sizeof(uint64_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_fast, n * sizeof(uint64_t)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_labels, labels.data(), n * sizeof(label_t), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_rands, rands.data(), n * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);

  CompareFastPhiAgainstPowKernel<<<1, 128>>>(d_labels, d_rands, n, d_ref, d_fast);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint64_t> ref_bits(n), fast_bits(n);
  ASSERT_EQ(cudaMemcpy(ref_bits.data(), d_ref, n * sizeof(uint64_t), cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(fast_bits.data(), d_fast, n * sizeof(uint64_t), cudaMemcpyDeviceToHost), cudaSuccess);
  cudaFree(d_labels);
  cudaFree(d_rands);
  cudaFree(d_ref);
  cudaFree(d_fast);

  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(fast_bits[i], ref_bits[i]) << "CUDAPhi bit mismatch for label=" << labels[i] << " g=" << rands[i];
  }
}

TEST(CUDARankXENDCGParity, MultiRoundGradientsMatchCPUAcrossAllTiers) {
  VerifyMultiRoundParity({1, 10, 0, 7, 10}, 101u, 20);
  VerifyMultiRoundParity({50, 1, 33, 50}, 102u, 20);
  VerifyMultiRoundParity({100, 65, 1, 100}, 103u, 20);
  VerifyMultiRoundParity({200, 130, 200}, 104u, 20);
  VerifyMultiRoundParity({500, 260, 500}, 105u, 20);
  VerifyMultiRoundParity({1024, 513, 1, 1024}, 106u, 15);
  VerifyMultiRoundParity({1200, 1500, 1, 50}, 107u, 15);
  VerifyMultiRoundParity({2500, 2100, 1, 30}, 108u, 10);
}

TEST(CUDARankXENDCGParity, EdgeLabelsBitIdenticalAcrossAllTiers) {
  const label_t palette[] = {-2.0f, -0.5f, -0.0f, 0.0f, 0.5f, 1.25f, 2.0f, 10.0f, 30.0f, 31.0f, 35.5f};
  const size_t palette_len = sizeof(palette) / sizeof(palette[0]);
  for (const data_size_t max_q : {50, 1200, 2500}) {
    const std::vector<data_size_t> query_sizes = {1, max_q, max_q};
    const data_size_t n = std::accumulate(query_sizes.begin(), query_sizes.end(), data_size_t(0));
    std::mt19937 rng(9000u + static_cast<uint32_t>(max_q));
    std::normal_distribution<double> score_dist(0.0, 1.0);
    std::vector<label_t> labels(n);
    for (data_size_t i = 0; i < n; ++i) {
      labels[i] = palette[static_cast<size_t>(i) % palette_len];
    }
    const int rounds = 10;
    std::vector<std::vector<double>> round_scores(rounds, std::vector<double>(n));
    for (int r = 0; r < rounds; ++r) {
      for (data_size_t i = 0; i < n; ++i) {
        round_scores[r][i] = score_dist(rng);
      }
    }
    std::vector<std::vector<score_t>> g1, h1, g2, h2;
    RunCUDARankXENDCGRounds(query_sizes, labels, round_scores, &g1, &h1);
    RunCUDARankXENDCGRounds(query_sizes, labels, round_scores, &g2, &h2);
    for (int r = 0; r < rounds; ++r) {
      for (data_size_t i = 0; i < n; ++i) {
        ASSERT_EQ(FloatBits(g1[r][i]), FloatBits(g2[r][i]));
        ASSERT_EQ(FloatBits(h1[r][i]), FloatBits(h2[r][i]));
        ASSERT_TRUE(std::isfinite(g1[r][i]) && std::isfinite(h1[r][i]));
      }
      ASSERT_EQ(g1[r][0], 0.0f);
      ASSERT_EQ(h1[r][0], 0.0f);
    }
  }
}

TEST(CUDARankXENDCGParity, AllEmptyQueriesSafe) {
  Falcata::Config config;
  std::unordered_map<std::string, std::string> params = {{"objective", "rank_xendcg"}};
  config.Set(params);
  Falcata::Metadata metadata;
  metadata.Init(0, -1, -1);
  const std::vector<data_size_t> empty_queries = {0, 0, 0};
  metadata.SetQuery(empty_queries.data(), static_cast<data_size_t>(empty_queries.size()));
  metadata.CreateCUDAMetadata(0);
  Falcata::CUDARankXENDCG objective(config);
  objective.Init(metadata, 0);
  objective.GetGradients(nullptr, nullptr, nullptr);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}
