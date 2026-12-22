/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>

#include "../../src/boosting/falb.h"

// A binary model's sections and mixed-width stats arrays need not be aligned for their element type; reading one
// through ByteReader::View must not perform a misaligned typed load.
TEST(FALBByteReader, ViewReadsAndCopiesAnUnalignedArray) {
  alignas(8) char data[16] = {};
  const uint32_t value = 123;
  std::memcpy(data + 1, &value, sizeof(value));
  Falcata::FALB::ByteReader reader(data, sizeof(data));
  const auto view = reader.View<uint32_t>(1, 1, "test");
  EXPECT_EQ(view[0], value);
  uint32_t copied = 0;
  view.CopyTo(&copied);
  EXPECT_EQ(copied, value);
}

TEST(FALBByteReader, CheckedAggregateArithmeticRejectsOverflow) {
  uint64_t value = 0;
  EXPECT_TRUE(Falcata::FALB::CheckedAddU64(4, 5, &value));
  EXPECT_EQ(value, 9u);
  EXPECT_FALSE(Falcata::FALB::CheckedAddU64(UINT64_MAX, 1, &value));
  EXPECT_TRUE(Falcata::FALB::CheckedMulU64(7, 8, &value));
  EXPECT_EQ(value, 56u);
  EXPECT_FALSE(Falcata::FALB::CheckedMulU64(UINT64_MAX / 12 + 1, 12, &value));

  const char data[8] = {};
  const Falcata::FALB::ByteReader reader(data, sizeof(data));
  EXPECT_TRUE(reader.InRange(0, 2, sizeof(uint32_t)));
  EXPECT_FALSE(reader.InRange(1, 2, sizeof(uint32_t)));
  EXPECT_FALSE(reader.InRange(0, UINT64_MAX, sizeof(uint32_t)));
}
