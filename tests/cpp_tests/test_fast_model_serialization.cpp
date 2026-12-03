/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/tree.h>
#include <Falcata/utils/common.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "../../src/boosting/falb.h"

namespace {

template <bool HighPrecision, typename T>
std::string LegacyArrayToString(const std::vector<T>& arr, size_t n) {
  if (arr.empty() || n == 0) {
    return "";
  }
  Falcata::CommonC::__TToStringHelper<T, std::is_floating_point<T>::value, HighPrecision> helper;
  const size_t buf_len = HighPrecision ? 32 : 16;
  std::vector<char> buffer(buf_len);
  std::stringstream str_buf;
  Falcata::Common::C_stringstream(str_buf);
  helper(arr[0], buffer.data(), buf_len);
  str_buf << buffer.data();
  for (size_t i = 1; i < std::min(n, arr.size()); ++i) {
    helper(arr[i], buffer.data(), buf_len);
    str_buf << ' ' << buffer.data();
  }
  return str_buf.str();
}

std::vector<char> ReferenceShuffleBytes(const char* src, size_t count, size_t item_size) {
  std::vector<char> out(count * item_size);
  for (size_t b = 0; b < item_size; ++b) {
    char* dst = out.data() + b * count;
    for (size_t i = 0; i < count; ++i) {
      dst[i] = src[i * item_size + b];
    }
  }
  return out;
}

}  // namespace

TEST(FastModelSerialization, ArrayToStringMatchesLegacyByteForByte) {
  using Falcata::CommonC::ArrayToString;

  // Empty and zero-length edge cases
  EXPECT_EQ(ArrayToString(std::vector<int>{}, 0), "");
  EXPECT_EQ(ArrayToString(std::vector<int>{1, 2, 3}, 0), "");
  EXPECT_EQ(ArrayToString(std::vector<int>{1, 2}, 5), "1 2");
  EXPECT_EQ(ArrayToString<true>(std::vector<double>{}, 10), "");

  // int8_t full range (matches ArrayCast<int8_t, int>)
  std::vector<int8_t> i8_vals;
  std::vector<int> i8_as_int;
  for (int v = -128; v <= 127; ++v) {
    i8_vals.push_back(static_cast<int8_t>(v));
    i8_as_int.push_back(v);
  }
  EXPECT_EQ(ArrayToString(i8_vals, i8_vals.size()),
            LegacyArrayToString<false>(i8_as_int, i8_as_int.size()));

  // Large int array (exceeds 4096-byte stack chunk to exercise chunk flushing)
  std::vector<int> int_vals = {
      std::numeric_limits<int>::min(), -1000000, -1, 0, 1, 42, 999999,
      std::numeric_limits<int>::max()};
  for (uint32_t i = 0; i < 1200; ++i) {
    int_vals.push_back(static_cast<int>((i * 1103515245u + 12345u) ^ (i << 7)));
  }
  EXPECT_EQ(ArrayToString(int_vals, int_vals.size()),
            LegacyArrayToString<false>(int_vals, int_vals.size()));

  // uint32_t array (cat_threshold values)
  std::vector<uint32_t> u32_vals = {0u, 1u, 123456789u, std::numeric_limits<uint32_t>::max()};
  for (uint32_t i = 0; i < 1000; ++i) {
    u32_vals.push_back(i * 2654435761u);
  }
  EXPECT_EQ(ArrayToString(u32_vals, u32_vals.size()),
            LegacyArrayToString<false>(u32_vals, u32_vals.size()));

  // float array (split_gain values): standard and high precision
  std::vector<float> f32_vals = {
      0.0f, -0.0f, 1.0f, -1.0f, 1e-5f, 1e-4f, 1e6f, 1e7f,
      std::numeric_limits<float>::min(),
      std::numeric_limits<float>::denorm_min(),
      std::numeric_limits<float>::max(),
      -std::numeric_limits<float>::max(),
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN()};
  for (int i = 0; i < 600; ++i) {
    f32_vals.push_back(std::sin(static_cast<float>(i) * 0.137f) * std::pow(10.0f, (i % 15) - 7));
  }
  EXPECT_EQ(ArrayToString<false>(f32_vals, f32_vals.size()),
            LegacyArrayToString<false>(f32_vals, f32_vals.size()));
  EXPECT_EQ(ArrayToString<true>(f32_vals, f32_vals.size()),
            LegacyArrayToString<true>(f32_vals, f32_vals.size()));

  // double array (threshold, leaf_value, leaf_weight, internal_value, internal_weight)
  std::vector<double> f64_vals = {
      0.0, -0.0, 1.0, -1.0, 0.1, 0.3, 1e-300, -1e-300, 1e300, -1e300,
      std::numeric_limits<double>::min(),
      std::numeric_limits<double>::denorm_min(),
      std::numeric_limits<double>::max(),
      -std::numeric_limits<double>::max(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::quiet_NaN(),
      -std::numeric_limits<double>::quiet_NaN()};
  for (int i = 0; i < 600; ++i) {
    f64_vals.push_back(std::cos(static_cast<double>(i) * 0.2718281828) * std::pow(10.0, (i % 41) - 20));
  }
  EXPECT_EQ(ArrayToString<false>(f64_vals, f64_vals.size()),
            LegacyArrayToString<false>(f64_vals, f64_vals.size()));
  EXPECT_EQ(ArrayToString<true>(f64_vals, f64_vals.size()),
            LegacyArrayToString<true>(f64_vals, f64_vals.size()));
}

TEST(FastModelSerialization, ShuffleBytesMatchesReferenceAndRoundTrips) {
  for (size_t item_size : {size_t{1}, size_t{2}, size_t{3}, size_t{4}, size_t{5}, size_t{8}, size_t{12}, size_t{48}}) {
    for (size_t count : {size_t{0}, size_t{1}, size_t{7}, size_t{255}, size_t{256}, size_t{257}, size_t{600}}) {
      std::vector<char> src(count * item_size);
      for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<char>((i * 73 + 19) & 0xFF);
      }
      const auto expected = ReferenceShuffleBytes(src.data(), count, item_size);
      const auto actual = Falcata::FALB::ShuffleBytes(src.data(), count, item_size);
      EXPECT_EQ(actual, expected) << "item_size=" << item_size << " count=" << count;

      std::vector<char> roundtrip(src.size());
      Falcata::FALB::UnshuffleBytes(actual.data(), count, item_size, roundtrip.data());
      EXPECT_EQ(roundtrip, src) << "item_size=" << item_size << " count=" << count;
    }
  }
}

TEST(FastModelSerialization, TreeToStringAndAppendToStringMatchAndRoundTrip) {
  Falcata::Tree tree(8, false, false, 1);
  tree.Split(0, 0, 0, 1, -0.0, 1.25, -2.5, 10, 15, 10.5, 15.25, 3.5f,
             Falcata::MissingType::NaN, true);
  tree.Split(1, 1, 1, 2, 1e-300, 0.12345678901234568, 1e300, 5, 10, 5.0, 10.0, 1.25f,
             Falcata::MissingType::Zero, false);
  const uint32_t cat_bits[2] = {0x5u, 0x80000001u};
  tree.SplitCategorical(0, 2, 2, cat_bits, 2, cat_bits, 2, -5e-324,
                        std::numeric_limits<double>::infinity(), 4, 6, 4.0, 6.0, 0.75f,
                        Falcata::MissingType::None);
  tree.Shrinkage(0.1);

  const std::string s1 = tree.ToString();
  std::string s2;
  const std::string shrink_str = "0.1";
  tree.AppendToString(&s2, &shrink_str);
  EXPECT_EQ(s1, s2);

  size_t used_len = 0;
  Falcata::Tree parsed(s1.c_str(), &used_len);
  EXPECT_EQ(parsed.ToString(), s1);
}
