/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <limits>
#include <random>
#include <vector>

#include "../../src/treelearner/small_node_search.hpp"

using Falcata::data_size_t;
using Falcata::score_t;
using Falcata::SmallNodeSearch;

TEST(SmallNodeSearch, SumsAreExactAcceptsOnlyOrderFreeSums) {
  const auto exact = [](const std::vector<score_t>& values) {
    return SmallNodeSearch::SumsAreExact(values.data(), nullptr, static_cast<data_size_t>(values.size()));
  };
  EXPECT_TRUE(exact({}));
  EXPECT_TRUE(exact({0.0f, -0.0f}));
  EXPECT_TRUE(exact({1.0f, -2.5f, 1024.0f, 0.1f}));
  EXPECT_FALSE(exact({1.0f, 1e-20f}));
  EXPECT_FALSE(exact({1.0f, std::numeric_limits<score_t>::infinity()}));
  EXPECT_FALSE(exact({std::numeric_limits<score_t>::quiet_NaN()}));
  // powers of two at the bound: multiples of 2^-51 with a sum of 1 fit 52 bits, those of 2^-52 do not
  EXPECT_TRUE(exact({1.0f, std::ldexp(1.0f, -51)}));
  EXPECT_FALSE(exact({1.0f, std::ldexp(1.0f, -52)}));
  // only the given rows count, also past the first block
  std::vector<score_t> values(5000, 0.5f);
  values[4999] = 1e-20f;
  EXPECT_FALSE(exact(values));
  const std::vector<data_size_t> rows = {0, 17, 4998};
  EXPECT_TRUE(SmallNodeSearch::SumsAreExact(values.data(), rows.data(), 3));
}

TEST(SmallNodeSearch, OccupiedScanMatchesFullScanBitwise) {
  std::mt19937 rng(7);
  const auto uniform = [&rng](int bound) { return static_cast<int>(rng() % static_cast<unsigned>(bound)); };
  int num_split = 0;
  for (int trial = 0; trial < 4000; ++trial) {
    Falcata::Config config;
    config.min_data_in_leaf = 1 + uniform(3);
    config.min_sum_hessian_in_leaf = uniform(2) * 0.5;
    config.lambda_l1 = uniform(2) * 0.3;
    config.lambda_l2 = uniform(2) * 1.0;
    config.max_delta_step = uniform(2) * 0.4;
    config.path_smooth = uniform(2) * 1.5;
    Falcata::FeatureMetainfo meta;
    const int bins[] = {2, 3, 63, 64, 65, 128, 255, 600};
    meta.num_bin = bins[uniform(8)];
    const Falcata::MissingType missing[] = {Falcata::MissingType::None, Falcata::MissingType::Zero,
                                            Falcata::MissingType::NaN};
    meta.missing_type = missing[uniform(3)];
    meta.offset = static_cast<int8_t>(uniform(2));
    meta.default_bin = static_cast<uint32_t>(uniform(meta.num_bin));
    meta.bin_type = Falcata::BinType::NumericalBin;
    meta.config = &config;
    std::vector<Falcata::hist_t> hist(meta.num_bin * 2, 0.0);
    std::vector<uint64_t> occupied((meta.num_bin + 63) / 64, 0);
    const int cnt = 1 + uniform(40);
    double sum_gradient = 0.0;
    for (int i = 0; i < cnt; ++i) {
      const int bin = uniform(meta.num_bin);
      const double gradient = (uniform(2001) - 1000) / 256.0;
      hist[bin * 2] += gradient;
      hist[bin * 2 + 1] += 1.0;
      sum_gradient += gradient;
      occupied[bin >> 6] |= uint64_t{1} << (bin & 63);
    }
    Falcata::FeatureHistogram full, sparse, until;
    Falcata::hist_t* data = hist.data() + 2 * meta.offset;
    full.Init(data, &meta);
    sparse.InitOccupied(data, &meta);
    until.InitOccupied(data, &meta);
    Falcata::SplitInfo expected, actual, ignored;
    full.FindBestThreshold(sum_gradient, cnt, cnt, nullptr, 0.25, &expected);
    sparse.FindBestThresholdOccupied(sum_gradient, cnt, cnt, 0.25, occupied.data(), false, &actual);
    until.FindBestThresholdOccupied(sum_gradient, cnt, cnt, 0.25, occupied.data(), true, &ignored);
    ASSERT_EQ(full.is_splittable(), sparse.is_splittable()) << trial;
    ASSERT_EQ(full.is_splittable(), until.is_splittable()) << trial;
    ASSERT_EQ(expected.gain, actual.gain) << trial;
    if (expected.gain > Falcata::kMinScore) {
      ++num_split;
      ASSERT_EQ(expected.threshold, actual.threshold) << trial;
      ASSERT_EQ(expected.default_left, actual.default_left) << trial;
      ASSERT_EQ(expected.left_count, actual.left_count) << trial;
      ASSERT_EQ(expected.left_output, actual.left_output) << trial;
      ASSERT_EQ(expected.right_output, actual.right_output) << trial;
      ASSERT_EQ(expected.left_sum_gradient, actual.left_sum_gradient) << trial;
      ASSERT_EQ(expected.left_sum_hessian, actual.left_sum_hessian) << trial;
      ASSERT_EQ(expected.right_sum_hessian, actual.right_sum_hessian) << trial;
    }
  }
  EXPECT_GT(num_split, 1000);
}
