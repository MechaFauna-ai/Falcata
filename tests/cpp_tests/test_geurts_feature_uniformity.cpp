/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "../../src/ranger/geurts_math.hpp"
#include "../../src/ranger/ranger_internal.hpp"

namespace Falcata {
namespace {

TEST(GeurtsFeatureUniformity, BijectionAcrossFeatureCounts) {
  const std::vector<int32_t> sizes = {1, 2, 3, 5, 12, 16, 17, 28, 32, 33, 48, 64, 100};
  for (int32_t n : sizes) {
    const int32_t bits = RFComputeFeistelBits(n);
    for (uint64_t t = 0; t < 32; ++t) {
      const uint64_t key = GeurtsRootKey(7u, static_cast<int32_t>(t));
      std::vector<int32_t> seen(static_cast<size_t>(n), 0);
      for (int32_t k = 0; k < n; ++k) {
        const int32_t f = GeurtsFeature(key, k, n, bits);
        ASSERT_GE(f, 0);
        ASSERT_LT(f, n);
        ++seen[static_cast<size_t>(f)];
      }
      for (int32_t f = 0; f < n; ++f) {
        EXPECT_EQ(seen[static_cast<size_t>(f)], 1) << "n=" << n << " t=" << t << " f=" << f;
      }
    }
  }
}

TEST(GeurtsFeatureUniformity, PairDistributionIsUniform) {
  // Verify ordered first-two-feature pairs (k=0, k=1) are uniform across 17..64 features
  // (issue #1349: 6-round Feistel had ~4% RMS pair bias for 17..32 and z~8.6 at 64 with 8M trials).
  const std::vector<int32_t> sizes = {5, 17, 28, 32, 33, 64};
  for (int32_t n : sizes) {
    const int kTrials = (n >= 64) ? 8000000 : 400000;
    const int32_t bits = RFComputeFeistelBits(n);
    std::vector<uint64_t> pairs(static_cast<size_t>(n) * static_cast<size_t>(n), 0ULL);
    for (int i = 0; i < kTrials; ++i) {
      const uint64_t key = GeurtsMix(static_cast<uint64_t>(i) + 0x12345678ull + static_cast<uint64_t>(n) * 1000003ull);
      const int32_t f0 = GeurtsFeature(key, 0, n, bits);
      const int32_t f1 = GeurtsFeature(key, 1, n, bits);
      ASSERT_NE(f0, f1);
      ++pairs[static_cast<size_t>(f0) * static_cast<size_t>(n) + static_cast<size_t>(f1)];
    }
    const double expected = static_cast<double>(kTrials) / (static_cast<double>(n) * static_cast<double>(n - 1));
    double chi2 = 0.0;
    for (int32_t a = 0; a < n; ++a) {
      for (int32_t b = 0; b < n; ++b) {
        if (a == b) continue;
        const double diff =
            static_cast<double>(pairs[static_cast<size_t>(a) * static_cast<size_t>(n) + static_cast<size_t>(b)]) -
            expected;
        chi2 += (diff * diff) / expected;
      }
    }
    const double dof = static_cast<double>(n * (n - 1) - 1);
    const double z = (chi2 - dof) / std::sqrt(2.0 * dof);
    EXPECT_LT(z, 4.0) << "n=" << n << " chi2/dof=" << (chi2 / dof) << " z=" << z;
  }
}

TEST(GeurtsFeatureUniformity, RangerSampleCandidateFeaturesUniform) {
  // Directly verify ranger_detail::SampleCandidateFeatures with sklearn_rules=0 (issue #1349).
  const std::vector<int32_t> sizes = {3, 5, 12, 16, 17, 28, 33};
  constexpr int kTrees = 500;
  constexpr int kNodesPerTree = 64;
  for (int32_t p : sizes) {
    RangerFitInput input{};
    input.n_features = p;
    RangerParams params{};
    params.seed = 7u;
    params.sklearn_rules = 0;
    std::vector<uint8_t> always_mask(static_cast<size_t>(p), 0u);
    std::vector<int32_t> always_list;
    std::vector<int32_t> pool(static_cast<size_t>(p));
    std::iota(pool.begin(), pool.end(), 0);
    std::vector<int32_t> cands;
    std::vector<uint64_t> counts(static_cast<size_t>(p), 0ULL);
    for (int32_t t = 0; t < kTrees; ++t) {
      for (uint64_t nid = 0; nid < static_cast<uint64_t>(kNodesPerTree); ++nid) {
        ranger_detail::SampleCandidateFeatures(
            input, params, t, nid, /*mtry=*/1, /*air_mode=*/false,
            always_mask, always_list, pool, &cands, /*skip=*/0);
        ASSERT_EQ(cands.size(), 1u);
        ASSERT_GE(cands[0], 0);
        ASSERT_LT(cands[0], p);
        ++counts[static_cast<size_t>(cands[0])];
      }
    }
    const double total = static_cast<double>(kTrees * kNodesPerTree);
    const double expected = total / static_cast<double>(p);
    double chi2 = 0.0;
    for (int32_t f = 0; f < p; ++f) {
      const double diff = static_cast<double>(counts[static_cast<size_t>(f)]) - expected;
      chi2 += (diff * diff) / expected;
    }
    const double dof = static_cast<double>(p - 1);
    const double z = (chi2 - dof) / std::sqrt(2.0 * dof);
    EXPECT_LT(z, 4.0) << "p=" << p << " chi2/dof=" << (chi2 / dof) << " z=" << z;
  }
}

TEST(GeurtsFeatureUniformity, RangerSampleCandidateFeaturesSkipAndModes) {
  // Verify consecutive skip>0 windows form a full duplicate-free permutation,
  // always_split_variables are prepended only at skip==0, and AIR mode covers all 2*pool slots uniformly.
  for (int32_t p : {12, 20, 40}) {
    for (int sklearn_rules : {0, 1}) {
      for (bool air_mode : {false, true}) {
        RangerFitInput input{};
        input.n_features = p;
        RangerParams params{};
        params.seed = 19u;
        params.sklearn_rules = sklearn_rules;

        std::vector<uint8_t> always_mask(static_cast<size_t>(p), 0u);
        std::vector<int32_t> always_list = {1, p - 2};
        for (int32_t f : always_list) always_mask[static_cast<size_t>(f)] = 1u;
        std::vector<int32_t> pool;
        for (int32_t f = 0; f < p; ++f) {
          if (!always_mask[static_cast<size_t>(f)]) pool.push_back(f);
        }
        const int32_t pool_n = static_cast<int32_t>(pool.size());
        const int32_t total_pool = air_mode ? (2 * pool_n) : pool_n;
        const int32_t expected_always = static_cast<int32_t>(always_list.size()) * (air_mode ? 2 : 1);

        // Consecutive skip windows with doubling batch size (as in GrowSingleTreeCPU).
        const uint64_t node_key = sklearn_rules ? GeurtsRootKey(params.seed, 3) : 5ull;
        std::vector<int32_t> seen(static_cast<size_t>(2 * p), 0);
        std::vector<int32_t> cands;
        int32_t skip = 0;
        int32_t batch = 3;
        while (skip < total_pool) {
          ranger_detail::SampleCandidateFeatures(
              input, params, /*tree_id=*/3, node_key, batch, air_mode,
              always_mask, always_list, pool, &cands, skip);
          const int32_t want_pool = std::min(batch, total_pool - skip);
          const int32_t want_always = (skip == 0) ? expected_always : 0;
          ASSERT_EQ(static_cast<int32_t>(cands.size()), want_always + want_pool);
          if (skip == 0) {
            int32_t idx = 0;
            for (int32_t f : always_list) {
              EXPECT_EQ(cands[static_cast<size_t>(idx++)], f);
              if (air_mode) {
                EXPECT_EQ(cands[static_cast<size_t>(idx++)], f + p);
              }
            }
          }
          for (int32_t i = want_always; i < static_cast<int32_t>(cands.size()); ++i) {
            const int32_t fid = cands[static_cast<size_t>(i)];
            ASSERT_GE(fid, 0);
            ASSERT_LT(fid, 2 * p);
            ++seen[static_cast<size_t>(fid)];
          }
          skip += batch;
          batch *= 2;
        }
        // Past the end returns empty.
        ranger_detail::SampleCandidateFeatures(
            input, params, /*tree_id=*/3, node_key, 4, air_mode,
            always_mask, always_list, pool, &cands, total_pool);
        EXPECT_TRUE(cands.empty());

        for (int32_t f : pool) {
          EXPECT_EQ(seen[static_cast<size_t>(f)], 1) << "p=" << p << " f=" << f;
          EXPECT_EQ(seen[static_cast<size_t>(f + p)], air_mode ? 1 : 0) << "p=" << p << " shadow=" << f;
        }
        for (int32_t f : always_list) {
          EXPECT_EQ(seen[static_cast<size_t>(f)], 0);
          EXPECT_EQ(seen[static_cast<size_t>(f + p)], 0);
        }
      }
    }
  }

  // AIR mode uniformity across all 2*pool real + shadow slots with sklearn_rules=0.
  constexpr int32_t kP = 7;
  RangerFitInput input{};
  input.n_features = kP;
  RangerParams params{};
  params.seed = 23u;
  params.sklearn_rules = 0;
  std::vector<uint8_t> always_mask(static_cast<size_t>(kP), 0u);
  std::vector<int32_t> always_list;
  std::vector<int32_t> pool(static_cast<size_t>(kP));
  std::iota(pool.begin(), pool.end(), 0);
  std::vector<int32_t> cands;
  std::vector<uint64_t> counts(static_cast<size_t>(2 * kP), 0ULL);
  constexpr int kDraws = 28000;
  for (int i = 0; i < kDraws; ++i) {
    ranger_detail::SampleCandidateFeatures(
        input, params, /*tree_id=*/i / 64, static_cast<uint64_t>(i % 64), /*mtry=*/1,
        /*air_mode=*/true, always_mask, always_list, pool, &cands, /*skip=*/0);
    ASSERT_EQ(cands.size(), 1u);
    ASSERT_GE(cands[0], 0);
    ASSERT_LT(cands[0], 2 * kP);
    ++counts[static_cast<size_t>(cands[0])];
  }
  const double expected = static_cast<double>(kDraws) / static_cast<double>(2 * kP);
  double chi2 = 0.0;
  for (int32_t s = 0; s < 2 * kP; ++s) {
    const double diff = static_cast<double>(counts[static_cast<size_t>(s)]) - expected;
    chi2 += (diff * diff) / expected;
  }
  const double dof = static_cast<double>(2 * kP - 1);
  const double z = (chi2 - dof) / std::sqrt(2.0 * dof);
  EXPECT_LT(z, 4.0) << "AIR chi2/dof=" << (chi2 / dof) << " z=" << z;
}

}  // namespace
}  // namespace Falcata
