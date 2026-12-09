/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <Falcata/cuda/pack_codecs.hpp>

namespace {

template <typename T>
struct DeviceBuffer {
  T* ptr = nullptr;
  ~DeviceBuffer() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
  cudaError_t Alloc(size_t count) {
    return cudaMalloc(&ptr, count * sizeof(T));
  }
};

template <class Codec>
__global__ void ExtractRadixCursorKernel(const uint32_t* rows, int num_rows, int words_per_row,
                                         int num_cols, uint32_t* out) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col < num_cols && row < num_rows) {
    const typename Codec::Cursor cursor = Codec::Prepare(static_cast<unsigned int>(col));
    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(rows + static_cast<size_t>(row) * words_per_row);
    out[static_cast<size_t>(row) * num_cols + col] = Codec::ExtractAt(row_ptr, cursor);
  }
}

template <class Codec>
std::vector<uint32_t> BuildEdgeAndRandomWords(uint32_t seed) {
  constexpr uint32_t R = static_cast<uint32_t>(Codec::kMaxBins);
  constexpr int D = Codec::kValuesPerWord;
  constexpr uint64_t kLimit = Codec::Pow(D);
  std::vector<uint32_t> words;
  auto push_valid = [&](uint64_t v) {
    if (v < kLimit) {
      words.push_back(static_cast<uint32_t>(v));
    }
  };
  push_valid(0);
  push_valid(1);
  push_valid(2);
  push_valid(R - 1);
  push_valid(R);
  push_valid(R + 1);
  push_valid(kLimit - 2);
  push_valid(kLimit - 1);
  for (int i = 1; i < D; ++i) {
    const uint64_t p = Codec::Pow(i);
    push_valid(p - 1);
    push_valid(p);
    push_valid(p + 1);
    push_valid(2 * p - 1);
    push_valid(2 * p);
    push_valid((R - 1) * p);
    push_valid(kLimit - p);
    push_valid(kLimit - p - 1);
  }
  std::mt19937 rng(seed);
  std::uniform_int_distribution<uint32_t> dist(0u, static_cast<uint32_t>(kLimit - 1));
  for (int k = 0; k < 2048; ++k) {
    words.push_back(dist(rng));
  }
  return words;
}

template <class Codec>
void VerifyCodecHostAndDevice(uint32_t seed) {
  constexpr uint32_t R = static_cast<uint32_t>(Codec::kMaxBins);
  constexpr int D = Codec::kValuesPerWord;

  // 1. Verify MagicAt(i) matches kMagicsTable and bit-32 invariant for every digit.
  for (int i = 0; i < D; ++i) {
    const Falcata::PackMagic m = Codec::MagicAt(i);
    EXPECT_EQ(m.mul, Codec::kMagicsTable.v[i].mul) << "digit " << i;
    EXPECT_EQ(m.shift, Codec::kMagicsTable.v[i].shift) << "digit " << i;
    EXPECT_EQ(m.mul >> 32, 1ULL) << "digit " << i;
    EXPECT_GE(m.shift, 32u) << "digit " << i;
  }

  // 2. Verify DivMagicCompact matches DivMagic across extreme 32-bit values (no u32 add overflow).
  const uint32_t extreme_words[] = {
      0u, 1u, 0x7fffffffu, 0x80000000u, 0xfffffffdu, 0xfffffffeu, std::numeric_limits<uint32_t>::max(),
  };
  for (uint32_t w : extreme_words) {
    for (int i = 0; i < D; ++i) {
      const Falcata::PackMagic m = Codec::MagicAt(i);
      const uint32_t expected = Codec::DivMagic(w, m.mul, m.shift);
      const uint32_t actual = Codec::DivMagicCompact(w, static_cast<uint32_t>(m.mul), m.shift - 32u);
      EXPECT_EQ(actual, expected) << "w=" << w << " digit=" << i;
    }
  }

  // 3. Exhaustive host verification over edge-case + random words < R^D.
  const std::vector<uint32_t> words = BuildEdgeAndRandomWords<Codec>(seed);
  for (uint32_t w : words) {
    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(&w);
    for (int i = 0; i < D; ++i) {
      const Falcata::PackMagic m = Codec::MagicAt(i);
      const uint32_t compact =
          Codec::DivMagicCompact(w, static_cast<uint32_t>(m.mul), m.shift - 32u) % R;
      const uint32_t ref = Codec::Extract(row_ptr, static_cast<unsigned int>(i));
      const uint32_t exact = static_cast<uint32_t>((static_cast<uint64_t>(w) / Codec::Pow(i)) % R);
      ASSERT_EQ(compact, ref) << "w=" << w << " digit=" << i;
      ASSERT_EQ(compact, exact) << "w=" << w << " digit=" << i;
    }
  }

  // 4. Device verification exercising real Prepare() + ExtractAt() on multi-word rows.
  constexpr int kWordsPerRow = 3;
  const int num_cols = kWordsPerRow * D;
  const int num_rows = static_cast<int>((words.size() + kWordsPerRow - 1) / kWordsPerRow);
  std::vector<uint32_t> packed_rows(static_cast<size_t>(num_rows) * kWordsPerRow, 0u);
  for (size_t idx = 0; idx < words.size(); ++idx) {
    packed_rows[idx] = words[idx];
  }

  DeviceBuffer<uint32_t> d_rows;
  DeviceBuffer<uint32_t> d_out;
  ASSERT_EQ(d_rows.Alloc(packed_rows.size()), cudaSuccess);
  ASSERT_EQ(d_out.Alloc(static_cast<size_t>(num_rows) * num_cols), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_rows.ptr, packed_rows.data(), packed_rows.size() * sizeof(uint32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  const dim3 block(32, 8);
  const dim3 grid((num_cols + block.x - 1) / block.x, (num_rows + block.y - 1) / block.y);
  ExtractRadixCursorKernel<Codec><<<grid, block>>>(d_rows.ptr, num_rows, kWordsPerRow, num_cols, d_out.ptr);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint32_t> host_out(static_cast<size_t>(num_rows) * num_cols);
  ASSERT_EQ(cudaMemcpy(host_out.data(), d_out.ptr, host_out.size() * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);

  for (int row = 0; row < num_rows; ++row) {
    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(
        packed_rows.data() + static_cast<size_t>(row) * kWordsPerRow);
    for (int col = 0; col < num_cols; ++col) {
      const uint32_t ref = Codec::Extract(row_ptr, static_cast<unsigned int>(col));
      ASSERT_EQ(host_out[static_cast<size_t>(row) * num_cols + col], ref)
          << "row=" << row << " col=" << col;
    }
  }
}

}  // namespace

TEST(CUDAPackRadix32, CompactCursorBitIdenticalRadix5) {
  VerifyCodecHostAndDevice<Falcata::PackRadix5x32>(105u);
}

TEST(CUDAPackRadix32, CompactCursorBitIdenticalRadix6) {
  VerifyCodecHostAndDevice<Falcata::PackRadix6x32>(106u);
}

TEST(CUDAPackRadix32, CompactCursorBitIdenticalRadix7) {
  VerifyCodecHostAndDevice<Falcata::PackRadix7x32>(107u);
}
