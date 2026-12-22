/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../src/objective/cuda/cuda_rank_objective.hpp"

namespace {

using Falcata::CUDAVector;
using Falcata::data_size_t;
using Falcata::label_t;
using Falcata::score_t;

uint32_t FloatBits(const float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

template <typename CPUObj, typename CUDAObj>
void VerifyRankingParity(
    const std::unordered_map<std::string, std::string>& params,
    const std::vector<data_size_t>& query_sizes,
    const std::vector<label_t>& labels,
    const std::vector<label_t>& weights,
    const std::vector<std::vector<double>>& round_scores,
    const float tol) {
  const data_size_t n = static_cast<data_size_t>(labels.size());
  Falcata::Config config;
  config.Set(params);

  Falcata::Metadata meta_cpu;
  meta_cpu.Init(n, -1, -1);
  meta_cpu.SetLabel(labels.data(), n);
  if (!weights.empty()) {
    meta_cpu.SetWeights(weights.data(), n);
  }
  meta_cpu.SetQuery(query_sizes.data(), static_cast<data_size_t>(query_sizes.size()));

  Falcata::Metadata meta_gpu;
  meta_gpu.Init(n, -1, -1);
  meta_gpu.SetLabel(labels.data(), n);
  if (!weights.empty()) {
    meta_gpu.SetWeights(weights.data(), n);
  }
  meta_gpu.SetQuery(query_sizes.data(), static_cast<data_size_t>(query_sizes.size()));
  meta_gpu.CreateCUDAMetadata(0);

  CPUObj cpu_obj(config);
  cpu_obj.Init(meta_cpu, n);

  CUDAObj gpu_obj1(config);
  gpu_obj1.Init(meta_gpu, n);
  CUDAObj gpu_obj2(config);
  gpu_obj2.Init(meta_gpu, n);

  CUDAVector<double> d_scores(static_cast<size_t>(n));
  CUDAVector<score_t> d_g1(static_cast<size_t>(n));
  CUDAVector<score_t> d_h1(static_cast<size_t>(n));
  CUDAVector<score_t> d_g2(static_cast<size_t>(n));
  CUDAVector<score_t> d_h2(static_cast<size_t>(n));

  std::vector<score_t> cpu_g(static_cast<size_t>(n));
  std::vector<score_t> cpu_h(static_cast<size_t>(n));
  std::vector<score_t> gpu_g1(static_cast<size_t>(n));
  std::vector<score_t> gpu_h1(static_cast<size_t>(n));
  std::vector<score_t> gpu_g2(static_cast<size_t>(n));
  std::vector<score_t> gpu_h2(static_cast<size_t>(n));

  for (size_t r = 0; r < round_scores.size(); ++r) {
    cpu_obj.GetGradients(round_scores[r].data(), cpu_g.data(), cpu_h.data());

    ASSERT_EQ(cudaMemcpy(d_scores.RawData(), round_scores[r].data(),
                         static_cast<size_t>(n) * sizeof(double), cudaMemcpyHostToDevice),
              cudaSuccess);
    gpu_obj1.GetGradients(d_scores.RawData(), d_g1.RawData(), d_h1.RawData());
    gpu_obj2.GetGradients(d_scores.RawData(), d_g2.RawData(), d_h2.RawData());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    ASSERT_EQ(cudaMemcpy(gpu_g1.data(), d_g1.RawData(),
                         static_cast<size_t>(n) * sizeof(score_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(gpu_h1.data(), d_h1.RawData(),
                         static_cast<size_t>(n) * sizeof(score_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(gpu_g2.data(), d_g2.RawData(),
                         static_cast<size_t>(n) * sizeof(score_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(gpu_h2.data(), d_h2.RawData(),
                         static_cast<size_t>(n) * sizeof(score_t), cudaMemcpyDeviceToHost),
              cudaSuccess);

    for (data_size_t i = 0; i < n; ++i) {
      ASSERT_EQ(FloatBits(gpu_g1[static_cast<size_t>(i)]), FloatBits(gpu_g2[static_cast<size_t>(i)]))
          << "non-deterministic grad at round " << r << " row " << i;
      ASSERT_EQ(FloatBits(gpu_h1[static_cast<size_t>(i)]), FloatBits(gpu_h2[static_cast<size_t>(i)]))
          << "non-deterministic hess at round " << r << " row " << i;
      ASSERT_TRUE(std::isfinite(gpu_g1[static_cast<size_t>(i)]));
      ASSERT_TRUE(std::isfinite(gpu_h1[static_cast<size_t>(i)]));
      ASSERT_NEAR(gpu_g1[static_cast<size_t>(i)], cpu_g[static_cast<size_t>(i)], tol)
          << "grad mismatch at round " << r << " row " << i;
      ASSERT_NEAR(gpu_h1[static_cast<size_t>(i)], cpu_h[static_cast<size_t>(i)], tol)
          << "hess mismatch at round " << r << " row " << i;
    }
  }
}

void BuildSyntheticQueries(
    const std::vector<data_size_t>& query_sizes,
    const uint32_t seed,
    const int rounds,
    std::vector<label_t>* labels,
    std::vector<label_t>* weights,
    std::vector<std::vector<double>>* round_scores) {
  const data_size_t n = std::accumulate(query_sizes.begin(), query_sizes.end(), data_size_t(0));
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> label_dist(0, 4);
  std::uniform_real_distribution<float> weight_dist(0.25f, 2.5f);
  std::normal_distribution<double> score_dist(0.0, 1.5);

  labels->resize(static_cast<size_t>(n));
  weights->resize(static_cast<size_t>(n));
  for (data_size_t i = 0; i < n; ++i) {
    (*labels)[static_cast<size_t>(i)] = static_cast<label_t>(label_dist(rng));
    (*weights)[static_cast<size_t>(i)] = weight_dist(rng);
  }
  round_scores->assign(static_cast<size_t>(rounds), std::vector<double>(static_cast<size_t>(n), 0.0));
  for (int r = 0; r < rounds; ++r) {
    for (data_size_t i = 0; i < n; ++i) {
      // Round 0 uses all-zero scores to stress tie-breaking; later rounds use random scores.
      (*round_scores)[static_cast<size_t>(r)][static_cast<size_t>(i)] = (r == 0) ? 0.0 : score_dist(rng);
    }
  }
}

TEST(CUDAQuerySoftMaxParity, AllQueryTiersAndEdgeCases) {
  const std::vector<std::vector<data_size_t>> tiers = {
      {0, 1, 2, 17, 64, 100},
      {0, 1, 512, 1024},
      {1, 1024, 1500, 2048},
      {0, 1, 15, 2600, 3000},
  };
  for (size_t t = 0; t < tiers.size(); ++t) {
    std::vector<label_t> labels, weights;
    std::vector<std::vector<double>> scores;
    BuildSyntheticQueries(tiers[t], static_cast<uint32_t>(100 + t), 3, &labels, &weights, &scores);
    // Force one query to all-zero labels if size >= 2.
    if (tiers[t].size() >= 3 && tiers[t][2] >= 2) {
      const data_size_t off = tiers[t][0] + tiers[t][1];
      for (data_size_t i = 0; i < tiers[t][2]; ++i) {
        labels[static_cast<size_t>(off + i)] = 0.0f;
      }
    }
    const std::unordered_map<std::string, std::string> params = {
        {"objective", "query_softmax"},
        {"query_softmax_beta", "1.7"},
    };
    ASSERT_NO_FATAL_FAILURE((VerifyRankingParity<Falcata::QuerySoftMax, Falcata::CUDAQuerySoftMax>(
        params, tiers[t], labels, {}, scores, 1e-6f)));
    ASSERT_NO_FATAL_FAILURE((VerifyRankingParity<Falcata::QuerySoftMax, Falcata::CUDAQuerySoftMax>(
        params, tiers[t], labels, weights, scores, 1e-6f)));
  }
}

TEST(CUDAYetiRankParity, AllQueryTiersMultiRoundRNG) {
  const std::vector<std::vector<data_size_t>> tiers = {
      {0, 1, 2, 17, 64},
      {0, 1, 65, 128},
      {1, 130, 256},
      {0, 300, 512},
      {1, 600, 1024},
      {0, 1, 32, 1500, 2048},
      {0, 1, 32, 2500, 3000},
  };
  for (size_t t = 0; t < tiers.size(); ++t) {
    std::vector<label_t> labels, weights;
    std::vector<std::vector<double>> scores;
    BuildSyntheticQueries(tiers[t], static_cast<uint32_t>(200 + t), 4, &labels, &weights, &scores);
    const std::unordered_map<std::string, std::string> params = {
        {"objective", "yetirank"},
        {"yetirank_permutations", "6"},
        {"yetirank_decay", "0.85"},
        {"sigmoid", "1.3"},
        {"objective_seed", "29"},
    };
    ASSERT_NO_FATAL_FAILURE((VerifyRankingParity<Falcata::YetiRank, Falcata::CUDAYetiRank>(
        params, tiers[t], labels, {}, scores, 1e-5f)));
    ASSERT_NO_FATAL_FAILURE((VerifyRankingParity<Falcata::YetiRank, Falcata::CUDAYetiRank>(
        params, tiers[t], labels, weights, scores, 1e-5f)));
  }
}

TEST(CUDAQuerySoftMaxParity, NonFiniteScoreGuarded) {
  const std::vector<data_size_t> qsizes = {8, 8};
  const std::vector<label_t> labels(16, 1.0f);
  std::vector<std::vector<double>> scores(1, std::vector<double>(16, 0.25));
  // Multiple simultaneous NaNs exercise block-wide __syncthreads_or (M6).
  scores[0][2] = std::numeric_limits<double>::quiet_NaN();
  scores[0][3] = std::numeric_limits<double>::quiet_NaN();
  scores[0][5] = std::numeric_limits<double>::infinity();
  const std::unordered_map<std::string, std::string> params = {
      {"objective", "query_softmax"},
      {"query_softmax_beta", "1.0"},
  };
  ASSERT_NO_FATAL_FAILURE((VerifyRankingParity<Falcata::QuerySoftMax, Falcata::CUDAQuerySoftMax>(
      params, qsizes, labels, {}, scores, 1e-6f)));
}

TEST(CUDAQuerySoftMaxParity, LargeNegativeScoresTranslationInvariance) {
  // Regression for H1: ShuffleReduceMax previously padded unused warp-0 lanes with 0,
  // causing all-negative scores < -708 to underflow exp() and zero out gradients on CUDA.
  const std::vector<std::vector<data_size_t>> tiers = {
      {2, 20, 64},
      {20, 1500},
      {20, 2600},
  };
  for (size_t t = 0; t < tiers.size(); ++t) {
    std::vector<label_t> labels, weights;
    std::vector<std::vector<double>> scores;
    BuildSyntheticQueries(tiers[t], static_cast<uint32_t>(300 + t), 2, &labels, &weights, &scores);
    for (auto& row : scores) {
      for (double& s : row) {
        s -= 1000.0;
      }
    }
    const std::unordered_map<std::string, std::string> params = {
        {"objective", "query_softmax"},
        {"query_softmax_beta", "1.5"},
    };
    ASSERT_NO_FATAL_FAILURE((VerifyRankingParity<Falcata::QuerySoftMax, Falcata::CUDAQuerySoftMax>(
        params, tiers[t], labels, {}, scores, 1e-6f)));
  }
}

TEST(CUDAYetiRankParity, NonFiniteScoresAndPaddingSafety) {
  // Regression for H2: NaN/Inf scores on non-power-of-two queries (including 6-item terminal query)
  // must zero the affected query cleanly without moving padding indices into real positions.
  const std::vector<std::vector<data_size_t>> tiers = {
      {6},
      {10, 6},
      {1200, 6},
      {2400, 6},
  };
  for (size_t t = 0; t < tiers.size(); ++t) {
    const data_size_t n = std::accumulate(tiers[t].begin(), tiers[t].end(), data_size_t(0));
    std::vector<label_t> labels(static_cast<size_t>(n), 0.0f);
    for (data_size_t i = 0; i < n; ++i) {
      labels[static_cast<size_t>(i)] = static_cast<label_t>(i % 5);
    }
    std::vector<std::vector<double>> scores(2, std::vector<double>(static_cast<size_t>(n), 0.0));
    // Inject NaN at the last element of the terminal 6-item query, plus +/-Inf in round 1.
    scores[0][static_cast<size_t>(n - 1)] = std::numeric_limits<double>::quiet_NaN();
    scores[1][static_cast<size_t>(n - 2)] = std::numeric_limits<double>::infinity();
    scores[1][static_cast<size_t>(n - 1)] = -std::numeric_limits<double>::infinity();

    const std::unordered_map<std::string, std::string> params = {
        {"objective", "yetirank"},
        {"yetirank_permutations", "4"},
        {"yetirank_decay", "0.9"},
        {"sigmoid", "1.0"},
        {"objective_seed", "5"},
    };
    ASSERT_NO_FATAL_FAILURE((VerifyRankingParity<Falcata::YetiRank, Falcata::CUDAYetiRank>(
        params, tiers[t], labels, {}, scores, 1e-5f)));
  }
}

TEST(CUDAYetiRankParity, DecayOneLargeQueryAndSaturatedCurvature) {
  // Verify deep-rank tail accuracy (decay=1.0 on >2048 items) and saturated curvature at x=-40 (M5).
  const std::vector<data_size_t> qsizes = {2, 2500};
  std::vector<label_t> labels, weights;
  std::vector<std::vector<double>> scores;
  BuildSyntheticQueries(qsizes, 409, 2, &labels, &weights, &scores);
  // First 2-item query has extreme score separation (x = -40): curvature must stay strictly positive.
  labels[0] = 0.0f;
  labels[1] = 1.0f;
  scores[0][0] = 40.0;
  scores[0][1] = 0.0;
  const std::unordered_map<std::string, std::string> params = {
      {"objective", "yetirank"},
      {"yetirank_permutations", "3"},
      {"yetirank_decay", "1.0"},
      {"sigmoid", "1.0"},
      {"objective_seed", "7"},
  };
  ASSERT_NO_FATAL_FAILURE((VerifyRankingParity<Falcata::YetiRank, Falcata::CUDAYetiRank>(
      params, qsizes, labels, {}, scores, 1e-5f)));

  // Independently verify saturated curvature on CPU/GPU 2-item query is strictly positive (> 0).
  Falcata::Config cfg;
  cfg.Set(params);
  Falcata::Metadata meta;
  const std::vector<data_size_t> q2 = {2};
  const std::vector<label_t> l2 = {0.0f, 1.0f};
  const std::vector<double> s2 = {40.0, 0.0};
  meta.Init(2, -1, -1);
  meta.SetLabel(l2.data(), 2);
  meta.SetQuery(q2.data(), 1);
  Falcata::YetiRank yr(cfg);
  yr.Init(meta, 2);
  std::vector<score_t> g2(2), h2(2);
  yr.GetGradients(s2.data(), g2.data(), h2.data());
  EXPECT_GT(h2[0], 0.0f);
  EXPECT_GT(h2[1], 0.0f);
  EXPECT_GT(g2[0], 0.0f);
  EXPECT_LT(g2[1], 0.0f);

  // Verify ToString() -> CreateObjectiveFunction(str) round-trip preserves non-default tokens (M2/M4).
  const std::string yr_str = yr.ToString();
  EXPECT_NE(yr_str.find("yetirank"), std::string::npos);
  EXPECT_NE(yr_str.find("permutations:3"), std::string::npos);
  EXPECT_NE(yr_str.find("decay:1"), std::string::npos);
  EXPECT_NE(yr_str.find("seed:7"), std::string::npos);
  std::unique_ptr<Falcata::ObjectiveFunction> yr_rt(Falcata::ObjectiveFunction::CreateObjectiveFunction(yr_str));
  ASSERT_NE(yr_rt, nullptr);
  EXPECT_EQ(yr_rt->ToString(), yr_str);

  Falcata::Config qcfg;
  qcfg.Set({{"objective", "query_softmax"}, {"query_softmax_beta", "2.25"}});
  Falcata::QuerySoftMax qsm(qcfg);
  const std::string qsm_str = qsm.ToString();
  EXPECT_NE(qsm_str.find("query_softmax"), std::string::npos);
  EXPECT_NE(qsm_str.find("beta:2.25"), std::string::npos);
  std::unique_ptr<Falcata::ObjectiveFunction> qsm_rt(Falcata::ObjectiveFunction::CreateObjectiveFunction(qsm_str));
  ASSERT_NE(qsm_rt, nullptr);
  EXPECT_EQ(qsm_rt->ToString(), qsm_str);
}

}  // namespace
