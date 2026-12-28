/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "../../src/treelearner/feature_histogram.hpp"

TEST(HistogramPool, MoveOntoCachedDestinationSurvivesEviction) {
  Falcata::Dataset data(1);
  Falcata::Config config;
  Falcata::HistogramPool pool;
  pool.DynamicChangeSize(&data, 0, {}, &config, 2, 4);
  Falcata::FeatureHistogram* out;
  EXPECT_FALSE(pool.Get(0, &out));
  auto* source = out;
  EXPECT_FALSE(pool.Get(1, &out));
  pool.Move(0, 1);
  EXPECT_FALSE(pool.Get(2, &out));
  EXPECT_TRUE(pool.Get(1, &out));
  EXPECT_EQ(out, source);
  pool.Move(1, 1);
  EXPECT_TRUE(pool.Get(1, &out));
  EXPECT_EQ(out, source);
  pool.Move(3, 1);
  EXPECT_TRUE(pool.Get(1, &out));
  EXPECT_EQ(out, source);
}

TEST(HistogramPool, SharedStoreMoveOnDemandAndReLayout) {
  Falcata::Dataset data(1);
  Falcata::Config config;
  auto store = std::make_shared<Falcata::HistogramStore>();

  // Wide member with 4 eager slots and narrow member with 12 on-demand slots.
  Falcata::HistogramPool wide;
  Falcata::HistogramPool narrow;
  wide.ShareStore(store);
  narrow.ShareStore(store);

  wide.DynamicChangeSize(&data, 64, {}, &config, 4, 4, /*on_demand=*/false);
  narrow.DynamicChangeSize(&data, 16, {}, &config, 12, 12, /*on_demand=*/true);

  wide.Acquire();
  ASSERT_EQ(store->buffers.size(), 4u);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(store->buffers[i].size(), 128u);
  }
  const uint64_t gen_after_wide = store->generation;

  // On-demand narrow member acquires the store, allocates slots 0 and 9 lazily, and moves 0 <-> 9.
  narrow.Acquire();
  ASSERT_EQ(store->buffers.size(), 12u);
  EXPECT_EQ(store->generation, gen_after_wide);
  Falcata::FeatureHistogram* h0 = nullptr;
  Falcata::FeatureHistogram* h9 = nullptr;
  EXPECT_TRUE(narrow.Get(0, &h0));
  EXPECT_EQ(store->generation, gen_after_wide);  // slot 0 already >= 32
  EXPECT_TRUE(narrow.Get(9, &h9));
  EXPECT_GT(store->generation, gen_after_wide);  // slot 9 grew from 0 to 32
  EXPECT_EQ(store->buffers[9].size(), 32u);
  const uint64_t gen_steady = store->generation;

  // Logical Move() must not swap physical store buffers or bump store->generation.
  narrow.Move(0, 9);
  EXPECT_EQ(store->generation, gen_steady);
  EXPECT_EQ(store->buffers[0].size(), 128u);
  EXPECT_EQ(store->buffers[9].size(), 32u);

  // Re-acquiring wide must NOT grow slot 9 and must keep slots 0..3 at 128.
  wide.Acquire();
  EXPECT_EQ(store->generation, gen_steady);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(store->buffers[i].size(), 128u);
  }
  EXPECT_EQ(store->buffers[9].size(), 32u);

  // Alternating Move() + Acquire() in steady state must never bump generation again.
  wide.Move(0, 3);
  narrow.Acquire();
  narrow.Move(1, 10);
  wide.Acquire();
  EXPECT_EQ(store->generation, gen_steady);

  // ReLayout() to a wider layout must clear attached_ and grow buffers on next Acquire().
  wide.ReLayout(&data, 96, {}, &config, /*on_demand=*/false);
  wide.Acquire();
  EXPECT_GT(store->generation, gen_steady);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(store->buffers[i].size(), 192u);
  }
  EXPECT_EQ(store->buffers[9].size(), 32u);
}

TEST(FeatureHistogram, SubtractMatchesScalarReferenceBitIdentically) {
  Falcata::Config config;
  for (const int num_bin : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 255, 256}) {
    for (const int8_t offset : {int8_t{0}, int8_t{1}}) {
      for (const int misalign : {0, 1, 2, 3}) {
        const int n = (num_bin - offset) * 2;
        if (n < 0) {
          continue;
        }
        Falcata::FeatureMetainfo meta;
        meta.num_bin = num_bin;
        meta.missing_type = Falcata::MissingType::None;
        meta.offset = offset;
        meta.default_bin = 0;
        meta.bin_type = Falcata::BinType::NumericalBin;
        meta.config = &config;

        std::vector<Falcata::hist_t> a_buf(static_cast<size_t>(n + misalign + 4), 0.0);
        std::vector<Falcata::hist_t> b_buf(static_cast<size_t>(n + misalign + 4), 0.0);
        std::vector<Falcata::hist_t> ref(static_cast<size_t>(n), 0.0);
        for (int i = 0; i < n; ++i) {
          double va = static_cast<double>((i * 19 - 73) % 97) * 0.125;
          double vb = static_cast<double>((i * 11 - 29) % 53) * 0.0625;
          if (i == 0) {
            va = -0.0;
            vb = 0.0;
          } else if (i == 1 && n > 2) {
            va = std::numeric_limits<double>::denorm_min();
            vb = -std::numeric_limits<double>::denorm_min();
          } else if (i == 2 && n > 3) {
            va = std::numeric_limits<double>::infinity();
            vb = 1.0;
          } else if (i == 3 && n > 4) {
            va = std::numeric_limits<double>::quiet_NaN();
            vb = 2.5;
          }
          a_buf[i + misalign] = va;
          b_buf[i + misalign] = vb;
          ref[i] = va - vb;
        }

        Falcata::FeatureHistogram ha;
        Falcata::FeatureHistogram hb;
        ha.Init(a_buf.data() + misalign, &meta);
        hb.Init(b_buf.data() + misalign, &meta);
        ha.Subtract(hb);

        for (int i = 0; i < n; ++i) {
          if (std::isnan(ref[i])) {
            ASSERT_TRUE(std::isnan(a_buf[i + misalign]));
          } else {
            ASSERT_EQ(std::memcmp(&a_buf[i + misalign], &ref[i], sizeof(double)), 0)
                << "num_bin=" << num_bin << " offset=" << static_cast<int>(offset)
                << " misalign=" << misalign << " i=" << i;
          }
        }

        // Self-subtraction path
        ha.Subtract(ha);
        for (int i = 0; i < n; ++i) {
          if (std::isfinite(ref[i])) {
            EXPECT_EQ(a_buf[i + misalign], 0.0);
          } else {
            EXPECT_TRUE(std::isnan(a_buf[i + misalign]));
          }
        }
      }
    }
  }
}

TEST(FeatureHistogram, CategoricalSortTiesAndNaNMatchStableSort) {
  Falcata::Config config;
  config.max_cat_to_onehot = 4;
  config.min_data_in_leaf = 1;
  config.min_sum_hessian_in_leaf = 1e-3;
  config.min_data_per_group = 1;
  config.cat_smooth = 0.0;
  config.cat_l2 = 1.0;
  config.lambda_l2 = 0.0;
  config.min_gain_to_split = 0.0;

  Falcata::FeatureMetainfo meta;
  meta.num_bin = 12;
  meta.missing_type = Falcata::MissingType::None;
  meta.offset = 0;
  meta.default_bin = 0;
  meta.bin_type = Falcata::BinType::CategoricalBin;
  meta.config = &config;

  // Case 1: Tied CTRs across bins 1..11 (exact index tie-breaking)
  {
    std::vector<Falcata::hist_t> data(static_cast<size_t>(meta.num_bin) * 2, 0.0);
    double sum_g = 0.0;
    double sum_h = 0.0;
    for (int b = 1; b < meta.num_bin; ++b) {
      const double g = (b <= 5) ? -10.0 : 10.0;
      const double h = 10.0;
      GET_GRAD(data, b) = g;
      GET_HESS(data, b) = h;
      sum_g += g;
      sum_h += h;
    }
    Falcata::FeatureHistogram hist;
    hist.Init(data.data(), &meta);
    Falcata::SplitInfo split;
    hist.FindBestThreshold(sum_g, sum_h, 110, nullptr, 0.0, &split);
    EXPECT_TRUE(hist.is_splittable());
    EXPECT_GT(split.gain, 0.0);
    ASSERT_EQ(split.num_cat_threshold, 5);
    // Ascending bin indices 1,2,3,4,5 must be selected in stable order
    const std::vector<uint32_t> expected = {1, 2, 3, 4, 5};
    EXPECT_EQ(split.cat_threshold, expected);
  }

  // Case 2: Zero grad and zero hess with cat_smooth == 0 produces 0/0 = NaN CTR.
  // Verify the NaN-guarded fallback preserves the legacy std::stable_sort path
  // and finds a valid split.
  {
    std::vector<Falcata::hist_t> data(static_cast<size_t>(meta.num_bin) * 2, 0.0);
    double sum_g = 0.0;
    double sum_h = 0.0;
    for (int b = 1; b < meta.num_bin; ++b) {
      if (b == 3 || b == 7) {
        GET_GRAD(data, b) = 0.0;
        GET_HESS(data, b) = 0.0;
      } else {
        const double g = (b % 2 == 0) ? -12.0 : 12.0;
        const double h = 10.0;
        GET_GRAD(data, b) = g;
        GET_HESS(data, b) = h;
        sum_g += g;
        sum_h += h;
      }
    }
    Falcata::FeatureHistogram hist;
    hist.Init(data.data(), &meta);
    Falcata::SplitInfo split;
    hist.FindBestThreshold(sum_g, sum_h, 90, nullptr, 0.0, &split);
    EXPECT_TRUE(hist.is_splittable());
    EXPECT_GT(split.gain, 0.0);
    EXPECT_GT(split.num_cat_threshold, 0);
  }
}
