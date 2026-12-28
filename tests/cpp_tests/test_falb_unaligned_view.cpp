/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>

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

  EXPECT_TRUE(Falcata::FALB::CheckedSliceInBounds(0, 4, 4));
  EXPECT_TRUE(Falcata::FALB::CheckedSliceInBounds(4, 0, 4));
  EXPECT_FALSE(Falcata::FALB::CheckedSliceInBounds(5, 0, 4));
  EXPECT_FALSE(Falcata::FALB::CheckedSliceInBounds(3, 2, 4));
  EXPECT_FALSE(Falcata::FALB::CheckedSliceInBounds(UINT64_MAX, 1, UINT64_MAX));

  EXPECT_TRUE(Falcata::FALB::CheckedByteOffset(16, 3, sizeof(double), &value));
  EXPECT_EQ(value, 40u);
  EXPECT_FALSE(Falcata::FALB::CheckedByteOffset(0, UINT64_MAX / sizeof(double) + 1, sizeof(double), &value));
  EXPECT_FALSE(Falcata::FALB::CheckedByteOffset(UINT64_MAX - 7, 1, sizeof(double), &value));

  const char data[8] = {};
  const Falcata::FALB::ByteReader reader(data, sizeof(data));
  EXPECT_TRUE(reader.InRange(0, 2, sizeof(uint32_t)));
  EXPECT_FALSE(reader.InRange(1, 2, sizeof(uint32_t)));
  EXPECT_FALSE(reader.InRange(0, UINT64_MAX, sizeof(uint32_t)));
}

TEST(FALBByteReader, RequireSliceOffsetEnforcesSubArrayBoundsAndOverflow) {
  // Layout mirroring stats: 4 leaves (32B f64 + 16B i32) + 2 nodes (16B f64 + 8B i32) = 72B + 16B trailing.
  const char data[88] = {};
  const Falcata::FALB::ByteReader reader(data, sizeof(data));
  constexpr uint64_t kLwBase = 0;
  constexpr uint64_t kLcntBase = 32;
  constexpr uint64_t kIwBase = 48;
  constexpr uint64_t kIcntBase = 64;

  // Exact-fit slices and empty slice at the end of a sub-array succeed.
  EXPECT_EQ(reader.RequireSliceOffset(kLwBase, 0, 2, 4, sizeof(double), "leaf_weight"), 0u);
  EXPECT_EQ(reader.RequireSliceOffset(kLcntBase, 2, 2, 4, sizeof(int32_t), "leaf_count"), 40u);
  EXPECT_EQ(reader.RequireSliceOffset(kIwBase, 2, 0, 2, sizeof(double), "internal_weight"), 64u);
  EXPECT_EQ(reader.RequireSliceOffset(kIcntBase, 1, 1, 2, sizeof(int32_t), "internal_count"), 68u);

  // Crossing into adjacent sub-arrays must fail even though the full section has room.
  EXPECT_THROW(reader.RequireSliceOffset(kLwBase, 3, 2, 4, sizeof(double), "leaf_weight"), std::runtime_error);
  EXPECT_THROW(reader.RequireSliceOffset(kLcntBase, 3, 2, 4, sizeof(int32_t), "leaf_count"), std::runtime_error);
  EXPECT_THROW(reader.RequireSliceOffset(kIwBase, 2, 1, 2, sizeof(double), "internal_weight"), std::runtime_error);

  // Reading into trailing padding past the logical array end must fail.
  EXPECT_THROW(reader.RequireSliceOffset(kIcntBase, 2, 1, 2, sizeof(int32_t), "internal_count"), std::runtime_error);

  // Empty slice strictly past the sub-array end must fail.
  EXPECT_THROW(reader.RequireSliceOffset(kIwBase, 3, 0, 2, sizeof(double), "internal_weight"), std::runtime_error);

  // Multiplication and base+offset overflow must fail even with huge nominal `total`.
  EXPECT_THROW(reader.RequireSliceOffset(0, 1ULL << 61, 1, UINT64_MAX, sizeof(double), "leaf_weight"),
               std::runtime_error);
  EXPECT_THROW(reader.RequireSliceOffset(UINT64_MAX - 3, 1, 1, 2, sizeof(double), "leaf_weight"),
               std::runtime_error);
  EXPECT_THROW(reader.RequireSliceOffset(0, UINT64_MAX, 1, UINT64_MAX, 1, "decision_type"),
               std::runtime_error);
}
