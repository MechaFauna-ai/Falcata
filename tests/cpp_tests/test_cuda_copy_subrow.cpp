/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>

// CUDAColumnData::CopySubrow of an empty subset launched its copy kernel with an empty grid, an invalid
// configuration whose error stayed pending until an unrelated check read it. It must copy nothing and leave no
// CUDA error behind.
TEST(CUDAColumnData, CopySubrowOfEmptySubsetLeavesNoError) {
  const std::array<uint8_t, 4> bins = {{0, 1, 2, 3}};
  Falcata::CUDAColumnData full(4, 0);
  full.Init(3, {bins.data(), bins.data(), bins.data()}, {nullptr, nullptr, nullptr}, {8, 8, 8}, {3, 3, 3}, {0, 0, 0},
            {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 1, 2});
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  Falcata::CUDAColumnData subset(0, 0);
  const Falcata::data_size_t no_rows[1] = {0};
  EXPECT_NO_THROW(subset.CopySubrow(&full, no_rows, 0));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(CUDAColumnData, DenseBatchesPreserveColumnBytesAndAlignment) {
  // Odd row count exercises the last packed nibble. The columns exceed one
  // batch and mix every supported dense encoding.
  constexpr Falcata::data_size_t rows = 65537;
  constexpr int columns = 160;
  std::vector<std::vector<uint8_t>> bins(columns);
  std::vector<const void*> column_data(columns);
  std::vector<uint8_t> bit_types(columns);
  std::vector<int> feature_to_column(columns);
  constexpr std::array<uint8_t, 4> bits = {{4, 8, 16, 32}};
  for (int c = 0; c < columns; ++c) {
    bit_types[c] = bits[c % bits.size()];
    auto& bytes = bins[c];
    bytes.resize((static_cast<size_t>(rows) * bit_types[c] + 7) / 8);
    for (size_t i = 0; i < bytes.size(); ++i) {
      bytes[i] = static_cast<uint8_t>(i + c);
    }
    column_data[c] = bytes.data();
    feature_to_column[c] = c;
  }
  const std::vector<uint32_t> feature_bins(columns, 0);
  const std::vector<uint8_t> missing(columns, 0);
  Falcata::CUDAColumnData full(rows, 0);
  full.Init(columns, column_data, std::vector<Falcata::BinIterator*>(columns, nullptr),
            bit_types, feature_bins, feature_bins, feature_bins, feature_bins, feature_bins,
            missing, missing, missing, missing, feature_to_column);
  for (int c = 0; c < columns; ++c) {
    const uint8_t* device = full.GetColumnData(c);
    ASSERT_NE(device, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(device) % 256, 0U);
    std::vector<uint8_t> actual(bins[c].size());
    ASSERT_EQ(cudaMemcpy(actual.data(), device, actual.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(actual == bins[c]) << "column " << c;
  }
  // Successive column views share storage. The first two columns fit in the
  // same batch, and the first column occupies ceil(rows/2) bytes rounded up.
  const auto first = reinterpret_cast<uintptr_t>(full.GetColumnData(0));
  const auto second = reinterpret_cast<uintptr_t>(full.GetColumnData(1));
  EXPECT_EQ(second - first, (bins[0].size() + 255) / 256 * 256);
}

namespace {

class StubSparseBinIterator final : public Falcata::BinIterator {
 public:
  explicit StubSparseBinIterator(const std::vector<uint8_t>& values) : values_(values) {}
  uint32_t Get(Falcata::data_size_t idx) override { return values_[static_cast<size_t>(idx)]; }
  uint32_t RawGet(Falcata::data_size_t idx) override { return values_[static_cast<size_t>(idx)]; }
  void Reset(Falcata::data_size_t) override {}

 private:
  const std::vector<uint8_t>& values_;
};

struct ScopedEnvVar {
  std::string name;
  bool had_old = false;
  std::string old_val;
  ScopedEnvVar(const char* k, const char* v) : name(k) {
    if (const char* cur = std::getenv(k); cur != nullptr) {
      had_old = true;
      old_val = cur;
    }
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
  }
  ~ScopedEnvVar() {
#ifdef _WIN32
    _putenv_s(name.c_str(), had_old ? old_val.c_str() : "");
#else
    if (had_old) {
      setenv(name.c_str(), old_val.c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
#endif
  }
};

}  // namespace

// Regression for #630: when the parent's per-column allocation is skipped (>8 GiB),
// dense columns are null and served from compact views, while sparse columns are
// still materialized on the parent. CopySubrow must materialize and copy those
// sparse columns onto the subset too (including across a grow-resize), so
// SetCompactColumnView and SetCompactPackedColumnView never publish nullptr.
TEST(CUDAColumnData, CopySubrowSkippedAllocMaterializesSparseColumns) {
  ScopedEnvVar force_skip("FALCATA_TEST_PER_COLUMN_MAX_BYTES", "1");

  const std::vector<uint8_t> dense_col = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<uint8_t> sparse_col = {0, 7, 0, 3, 0, 0, 5, 2};
  StubSparseBinIterator sparse_iter(sparse_col);

  Falcata::CUDAColumnData full(static_cast<Falcata::data_size_t>(dense_col.size()), 0);
  full.Init(2,
            {dense_col.data(), nullptr},
            {nullptr, &sparse_iter},
            {8, 8},
            {8, 8}, {0, 0}, {0, 0}, {0, 0}, {0, 0},
            {0, 0}, {0, 0}, {0, 0}, {0, 0},
            {0, 1});
  ASSERT_TRUE(full.init_skipped_per_column_alloc_);
  ASSERT_FALSE(full.column_is_sparse(0));
  ASSERT_TRUE(full.column_is_sparse(1));
  ASSERT_EQ(full.OriginalColumnPointer(0), nullptr);
  ASSERT_NE(full.OriginalColumnPointer(1), nullptr);

  Falcata::CUDAColumnData subset(3, 0);
  const std::vector<Falcata::data_size_t> idx1 = {1, 3, 6};
  subset.CopySubrow(&full, idx1.data(), static_cast<Falcata::data_size_t>(idx1.size()));
  EXPECT_TRUE(subset.init_skipped_per_column_alloc_);
  EXPECT_EQ(subset.OriginalColumnPointer(0), nullptr);
  ASSERT_NE(subset.OriginalColumnPointer(1), nullptr);

  std::vector<uint8_t> got1(idx1.size(), 0);
  ASSERT_EQ(cudaMemcpy(got1.data(), subset.OriginalColumnPointer(1), got1.size(), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(got1, (std::vector<uint8_t>{7, 3, 5}));

  // Both compact view setters must publish the non-null sparse pointer.
  Falcata::CUDAVector<uint8_t> dummy_compact(16);
  subset.SetCompactColumnView({0, 1}, dummy_compact.RawData(), 8);
  EXPECT_EQ(subset.GetColumnData(1), subset.OriginalColumnPointer(1));
  subset.SetCompactPackedColumnView({0, 1}, dummy_compact.RawData(), {0, 0}, {1, 1}, {0, 0}, nullptr, 0, true);
  EXPECT_EQ(subset.packed_column_data(1), subset.OriginalColumnPointer(1));

  // Reusing the subset without growing after a packed view was installed
  // (bagging/GOSS steady state) must restore the subset's own output pointers
  // and copy the new sparse rows cleanly.
  const std::vector<Falcata::data_size_t> idx_reuse = {6, 1};
  subset.CopySubrow(&full, idx_reuse.data(), static_cast<Falcata::data_size_t>(idx_reuse.size()));
  EXPECT_EQ(subset.OriginalColumnPointer(0), nullptr);
  ASSERT_NE(subset.OriginalColumnPointer(1), nullptr);
  std::vector<uint8_t> got_reuse(idx_reuse.size(), 0);
  ASSERT_EQ(cudaMemcpy(got_reuse.data(), subset.OriginalColumnPointer(1), got_reuse.size(), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(got_reuse, (std::vector<uint8_t>{5, 7}));
  subset.SetCompactColumnView({0, 1}, dummy_compact.RawData(), 8);
  EXPECT_EQ(subset.GetColumnData(1), subset.OriginalColumnPointer(1));

  // Growing the subset via a subsequent CopySubrow exercises ResizeWhenCopySubrow in
  // the skipped-alloc path: dense column stays null, sparse column grows and copies.
  const std::vector<Falcata::data_size_t> idx2 = {7, 6, 3, 1, 0};
  subset.CopySubrow(&full, idx2.data(), static_cast<Falcata::data_size_t>(idx2.size()));
  EXPECT_EQ(subset.OriginalColumnPointer(0), nullptr);
  ASSERT_NE(subset.OriginalColumnPointer(1), nullptr);
  std::vector<uint8_t> got2(idx2.size(), 0);
  ASSERT_EQ(cudaMemcpy(got2.data(), subset.OriginalColumnPointer(1), got2.size(), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(got2, (std::vector<uint8_t>{2, 5, 3, 7, 0}));

  // An empty subset of a skipped-alloc parent with sparse columns must succeed
  // with null sparse buffers and leave no sticky CUDA error.
  Falcata::CUDAColumnData empty_subset(1, 0);
  empty_subset.CopySubrow(&full, nullptr, 0);
  EXPECT_EQ(empty_subset.OriginalColumnPointer(0), nullptr);
  EXPECT_EQ(empty_subset.OriginalColumnPointer(1), nullptr);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}
