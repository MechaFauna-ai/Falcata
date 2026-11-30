/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/bin.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {

using Falcata::BinMapper;
using Falcata::BinType;

// Build a BinMapper in storage filled with a non-zero byte, so a member that is never set
// shows up as garbage instead of passing as the zero a fresh page happens to hold.
struct DirtyBinMapper {
  alignas(BinMapper) unsigned char storage[sizeof(BinMapper)];
  BinMapper* mapper;
  DirtyBinMapper() {
    std::memset(storage, 0xbe, sizeof(storage));
    mapper = new (storage) BinMapper();
  }
  ~DirtyBinMapper() { mapper->~BinMapper(); }
};

void ExpectRoundTrip(const BinMapper& mapper) {
  std::vector<char> buffer(mapper.SizesInByte());
  mapper.CopyTo(buffer.data());
  BinMapper copy;
  // the sized reader rejects a default or most frequent bin outside [0, num_bin)
  ASSERT_NO_THROW(copy.CopyFrom(buffer.data(), buffer.size()));
  EXPECT_EQ(copy.num_bin(), mapper.num_bin());
  EXPECT_EQ(copy.GetMostFreqBin(), mapper.GetMostFreqBin());
  EXPECT_EQ(copy.GetDefaultBin(), mapper.GetDefaultBin());
}

}  // namespace

// Distributed bin finding serializes every machine's bin mappers and gathers them, trivial
// features included. A feature that FindBin found trivial (constant, or pre-filtered by
// min_data_in_leaf) never set most_freq_bin_, so data-parallel training failed with
// "Serialized bin mapper is corrupt: ... most_freq_bin=<garbage>" on every machine.
TEST(BinMapperSerialize, TrivialFeatureRoundTrips) {
  std::vector<double> values(50, 3.0);  // a constant feature
  DirtyBinMapper dirty;
  dirty.mapper->FindBin(values.data(), static_cast<int>(values.size()), values.size(), 255, 3, 20, true,
                        BinType::NumericalBin, true, false, {});
  ASSERT_TRUE(dirty.mapper->is_trivial());
  ExpectRoundTrip(*dirty.mapper);
}

TEST(BinMapperSerialize, PreFilteredFeatureRoundTrips) {
  // two values, too few rows on one side for min_data_in_leaf=20: pre-filtered to trivial
  std::vector<double> values(30, 1.0);
  values[0] = 2.0;
  DirtyBinMapper dirty;
  dirty.mapper->FindBin(values.data(), static_cast<int>(values.size()), values.size(), 255, 1, 20, true,
                        BinType::NumericalBin, true, false, {});
  ASSERT_TRUE(dirty.mapper->is_trivial());
  ExpectRoundTrip(*dirty.mapper);
}

TEST(BinMapperSerialize, DefaultConstructedRoundTrips) {
  // the distributed loader also serializes a default BinMapper for a feature past the sampled columns
  DirtyBinMapper dirty;
  ExpectRoundTrip(*dirty.mapper);
}

// Verify TryCountSmallIntDistinct and 32-bit float RadixSortNonZero fast paths
// produce exact bit-identical BinMappers across edge cases (neg+pos with zero_cnt==0,
// boundaries -32768/65535, NaNs with use_missing/zero_as_missing, and fallback).
TEST(BinMapperSerialize, FastFindBinPathsEdgeCases) {
  auto serialized = [](const BinMapper& m) {
    std::vector<char> buf(m.SizesInByte());
    m.CopyTo(buf.data());
    return buf;
  };
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  // 1. Small-int counting path: neg+pos with zero_cnt == 0 and boundaries -32768 / 65535
  {
    std::vector<double> vals;
    vals.reserve(1024);
    for (int i = 0; i < 512; ++i) {
      vals.push_back(static_cast<double>(-32768 + (i % 100)));
      vals.push_back(static_cast<double>(65535 - (i % 100)));
    }
    BinMapper fast;
    fast.FindBin(vals.data(), static_cast<int>(vals.size()), vals.size(), 64, 3, 1, false,
                 BinType::NumericalBin, true, false, {});
    EXPECT_FALSE(fast.is_trivial());
    EXPECT_EQ(fast.ValueToBin(-32768.0), 0u);
    EXPECT_EQ(fast.ValueToBin(65535.0), static_cast<uint32_t>(fast.num_bin() - 1));
    ExpectRoundTrip(fast);

    // Trigger abort mid-scan (fallback to radix sort) and verify subsequent small-int call
    // sees a cleanly reset thread-local histogram.
    std::vector<double> mixed = vals;
    mixed.back() = 70000.5;
    BinMapper fallback;
    fallback.FindBin(mixed.data(), static_cast<int>(mixed.size()), mixed.size(), 64, 3, 1, false,
                     BinType::NumericalBin, true, false, {});
    EXPECT_EQ(fallback.ValueToBin(70000.5), static_cast<uint32_t>(fallback.num_bin() - 1));

    BinMapper fast_again;
    fast_again.FindBin(vals.data(), static_cast<int>(vals.size()), vals.size(), 64, 3, 1, false,
                       BinType::NumericalBin, true, false, {});
    EXPECT_EQ(serialized(fast), serialized(fast_again));
  }
  // 2. Small-int counting path with NaNs across missing modes
  {
    std::vector<double> vals(1000);
    for (int i = 0; i < 1000; ++i) {
      vals[i] = (i % 17 == 0) ? qnan : static_cast<double>((i % 9) + 1);
    }
    for (const bool use_missing : {true, false}) {
      for (const bool zero_as_missing : {false, true}) {
        BinMapper m;
        m.FindBin(vals.data(), static_cast<int>(vals.size()), 1200, 32, 3, 1, false,
                  BinType::NumericalBin, use_missing, zero_as_missing, {});
        ExpectRoundTrip(m);
      }
    }
  }
  // 3. Float32 radix path vs float64 radix path (values exceeding float32 precision)
  {
    std::vector<double> f32_vals(1000);
    std::vector<double> f64_vals(1000);
    for (int i = 0; i < 1000; ++i) {
      const float f = static_cast<float>((i - 500) * 0.25f + (i >= 500 ? 0.125f : -0.125f));
      f32_vals[i] = static_cast<double>(f);
      f64_vals[i] = static_cast<double>(f) + 1e-12 * static_cast<double>(i % 7);
    }
    BinMapper m32, m64;
    m32.FindBin(f32_vals.data(), static_cast<int>(f32_vals.size()), 1100, 64, 3, 1, false,
                BinType::NumericalBin, true, false, {});
    m64.FindBin(f64_vals.data(), static_cast<int>(f64_vals.size()), 1100, 64, 3, 1, false,
                BinType::NumericalBin, true, false, {});
    ExpectRoundTrip(m32);
    ExpectRoundTrip(m64);

    // Special values: +-0.0, +-inf, finite double > FLT_MAX, subnormals, all-NaN, neg-only w/ zeros
    std::vector<double> specials(600, 1.0);
    specials[0] = -std::numeric_limits<double>::infinity();
    specials[1] = std::numeric_limits<double>::infinity();
    specials[2] = 1e300;  // exceeds FLT_MAX: must fall back without UB
    specials[3] = -0.0;
    specials[4] = +0.0;
    specials[5] = static_cast<double>(std::numeric_limits<float>::denorm_min());
    specials[6] = -32769.0;
    specials[7] = 65536.0;
    BinMapper mspec;
    mspec.FindBin(specials.data(), static_cast<int>(specials.size()), 700, 64, 1, 1, false,
                  BinType::NumericalBin, true, false, {});
    ExpectRoundTrip(mspec);

    std::vector<double> all_nan(600, qnan);
    BinMapper mnan;
    mnan.FindBin(all_nan.data(), static_cast<int>(all_nan.size()), 600, 64, 1, 1, false,
                 BinType::NumericalBin, true, false, {});
    ExpectRoundTrip(mnan);

    std::vector<double> neg_only(600);
    for (int i = 0; i < 600; ++i) neg_only[i] = static_cast<double>(-(i % 50) - 1);
    BinMapper mneg;
    mneg.FindBin(neg_only.data(), static_cast<int>(neg_only.size()), 700, 64, 1, 1, false,
                 BinType::NumericalBin, true, false, {});
    ExpectRoundTrip(mneg);
    EXPECT_EQ(mneg.ValueToBin(0.0), static_cast<uint32_t>(mneg.num_bin() - 1));
  }
}
