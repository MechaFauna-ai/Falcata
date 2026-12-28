/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/cuda/vector_cudahost.h>
#include <Falcata/dataset.h>
#include <Falcata/dataset_loader.h>
#include <Falcata/falcata_plan.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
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

struct ScopedUnifiedMemory {
  bool prev;
  explicit ScopedUnifiedMemory(bool val) : prev(Falcata::FalcataPlan::Mutable().unified_memory) {
    Falcata::FalcataPlan::Mutable().unified_memory = val;
  }
  ~ScopedUnifiedMemory() { Falcata::FalcataPlan::Mutable().unified_memory = prev; }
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

TEST(CUDAColumnData, CanAliasHostColumnBoundaries) {
  constexpr size_t k2MiB = size_t{2} << 20;
  const void* aligned = reinterpret_cast<const void*>(uintptr_t{4} * k2MiB);
  const void* misalign_1 = reinterpret_cast<const void*>(uintptr_t{4} * k2MiB + 1);
  const void* misalign_4k = reinterpret_cast<const void*>(uintptr_t{4} * k2MiB + 4096);

  // Null, zero huge-page size, non-positive rows, unsupported bit types.
  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(nullptr, 8, static_cast<Falcata::data_size_t>(k2MiB), k2MiB));
  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 8, static_cast<Falcata::data_size_t>(k2MiB), 0));
  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 8, 0, k2MiB));
  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 8, -1, k2MiB));
  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 5, static_cast<Falcata::data_size_t>(k2MiB), k2MiB));
  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 6, static_cast<Falcata::data_size_t>(k2MiB), k2MiB));
  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 64, static_cast<Falcata::data_size_t>(k2MiB), k2MiB));

  // Alignment checks.
  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(misalign_1, 8, static_cast<Falcata::data_size_t>(k2MiB), k2MiB));
  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(misalign_4k, 8, static_cast<Falcata::data_size_t>(k2MiB), k2MiB));

  // 4-bit columns stay device-copied (colmajor_direct hot histogram gathers); 8/16/32-bit check exact byte boundaries.
  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 4, static_cast<Falcata::data_size_t>(2 * k2MiB), k2MiB));

  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 8, static_cast<Falcata::data_size_t>(k2MiB - 1), k2MiB));
  EXPECT_TRUE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 8, static_cast<Falcata::data_size_t>(k2MiB), k2MiB));

  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 16, static_cast<Falcata::data_size_t>(k2MiB / 2 - 1), k2MiB));
  EXPECT_TRUE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 16, static_cast<Falcata::data_size_t>(k2MiB / 2), k2MiB));

  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 32, static_cast<Falcata::data_size_t>(k2MiB / 4 - 1), k2MiB));
  EXPECT_TRUE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned, 32, static_cast<Falcata::data_size_t>(k2MiB / 4), k2MiB));

  // Synthetic 64 KiB-page ARM64 kernel (512 MiB PMD huge pages): no real allocation needed.
  constexpr size_t k512MiB = size_t{512} << 20;
  const void* aligned_512m = reinterpret_cast<const void*>(uintptr_t{1} << 30);  // 1 GiB (multiple of 512 MiB)
  const void* misalign_2m = reinterpret_cast<const void*>((uintptr_t{1} << 30) + k2MiB);
  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(misalign_2m, 8, static_cast<Falcata::data_size_t>(k512MiB), k512MiB));
  EXPECT_FALSE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned_512m, 8, static_cast<Falcata::data_size_t>(k512MiB - 1), k512MiB));
  EXPECT_TRUE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned_512m, 8, static_cast<Falcata::data_size_t>(k512MiB), k512MiB));
  EXPECT_TRUE(Falcata::CUDAColumnData::CanAliasHostColumn(aligned_512m, 16, static_cast<Falcata::data_size_t>(k512MiB / 2), k512MiB));
}

TEST(CUDAColumnData, CopySubrowEmptyReuseSequences) {
  const std::vector<uint8_t> dense_col = {10, 20, 30, 40, 50, 60, 70, 80};
  const std::vector<uint8_t> sparse_col = {0, 7, 0, 3, 0, 0, 5, 2};
  StubSparseBinIterator sparse_iter(sparse_col);
  const Falcata::data_size_t no_rows[1] = {0};
  const std::vector<Falcata::data_size_t> idx1 = {1, 3, 6};
  const std::vector<Falcata::data_size_t> idx2 = {0, 7};

  // Normal path: empty -> empty -> nonempty -> empty -> nonempty.
  {
    Falcata::CUDAColumnData full(static_cast<Falcata::data_size_t>(dense_col.size()), 0);
    full.Init(2, {dense_col.data(), nullptr}, {nullptr, &sparse_iter}, {8, 8},
              {80, 8}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 1});
    Falcata::CUDAColumnData subset(0, 0);
    EXPECT_NO_THROW(subset.CopySubrow(&full, no_rows, 0));
    EXPECT_NO_THROW(subset.CopySubrow(&full, no_rows, 0));
    EXPECT_NO_THROW(subset.CopySubrow(&full, idx1.data(), static_cast<Falcata::data_size_t>(idx1.size())));
    std::vector<uint8_t> got_d(idx1.size(), 0), got_s(idx1.size(), 0);
    ASSERT_EQ(cudaMemcpy(got_d.data(), subset.GetColumnData(0), got_d.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_s.data(), subset.GetColumnData(1), got_s.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(got_d, (std::vector<uint8_t>{20, 40, 70}));
    EXPECT_EQ(got_s, (std::vector<uint8_t>{7, 3, 5}));
    EXPECT_NO_THROW(subset.CopySubrow(&full, no_rows, 0));
    EXPECT_NO_THROW(subset.CopySubrow(&full, idx2.data(), static_cast<Falcata::data_size_t>(idx2.size())));
    std::vector<uint8_t> got_d2(idx2.size(), 0), got_s2(idx2.size(), 0);
    ASSERT_EQ(cudaMemcpy(got_d2.data(), subset.GetColumnData(0), got_d2.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_s2.data(), subset.GetColumnData(1), got_s2.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(got_d2, (std::vector<uint8_t>{10, 80}));
    EXPECT_EQ(got_s2, (std::vector<uint8_t>{0, 2}));
  }

  // Skipped-alloc + sparse path: empty -> empty -> nonempty -> empty -> nonempty.
  {
    ScopedEnvVar force_skip("FALCATA_TEST_PER_COLUMN_MAX_BYTES", "1");
    Falcata::CUDAColumnData full(static_cast<Falcata::data_size_t>(dense_col.size()), 0);
    full.Init(2, {dense_col.data(), nullptr}, {nullptr, &sparse_iter}, {8, 8},
              {80, 8}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 1});
    ASSERT_TRUE(full.init_skipped_per_column_alloc_);
    Falcata::CUDAColumnData subset(0, 0);
    EXPECT_NO_THROW(subset.CopySubrow(&full, no_rows, 0));
    EXPECT_NO_THROW(subset.CopySubrow(&full, no_rows, 0));
    EXPECT_NO_THROW(subset.CopySubrow(&full, idx1.data(), static_cast<Falcata::data_size_t>(idx1.size())));
    EXPECT_TRUE(subset.init_skipped_per_column_alloc_);
    EXPECT_EQ(subset.OriginalColumnPointer(0), nullptr);
    ASSERT_NE(subset.OriginalColumnPointer(1), nullptr);
    std::vector<uint8_t> got_s(idx1.size(), 0);
    ASSERT_EQ(cudaMemcpy(got_s.data(), subset.OriginalColumnPointer(1), got_s.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(got_s, (std::vector<uint8_t>{7, 3, 5}));
    EXPECT_NO_THROW(subset.CopySubrow(&full, no_rows, 0));
    EXPECT_NO_THROW(subset.CopySubrow(&full, idx2.data(), static_cast<Falcata::data_size_t>(idx2.size())));
    std::vector<uint8_t> got_s2(idx2.size(), 0);
    ASSERT_EQ(cudaMemcpy(got_s2.data(), subset.OriginalColumnPointer(1), got_s2.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(got_s2, (std::vector<uint8_t>{0, 2}));
  }
}

TEST(CUDAColumnData, ZeroCopyTHPHostAliasingAndCopySubrow) {
  const size_t hp = Falcata::HostHugePageBytes();
  // Guard against 64 KiB-page ARM kernels with 512 MiB PMD huge pages allocating multi-GiB test buffers.
  if (hp > (size_t{32} << 20)) {
    GTEST_SKIP() << "HostHugePageBytes()=" << hp << " exceeds 32 MiB test buffer budget";
  }
  const size_t align = (hp > 0) ? hp : (size_t{2} << 20);
  // align rows => 8-bit col = align bytes, 16-bit col = 2*align bytes, 32-bit col = 4*align bytes,
  // 4-bit col = align/2 bytes (always device-copied).
  const Falcata::data_size_t rows = static_cast<Falcata::data_size_t>(align);

  struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    AlignedBuf(size_t n, size_t alignment) : bytes(n) {
      ptr = static_cast<uint8_t*>(_mm_malloc(n, alignment));
    }
    ~AlignedBuf() {
      if (ptr != nullptr) _mm_free(ptr);
    }
  };

  // Interleave 3 THP-aligned columns (8/16/32-bit) with 4 non-aliased columns (4-bit + 3 misaligned 8-bit)
  // so TryInitDenseColumnBatches() runs its mixed aliased + batched upload path (dense_cols.size() == 4 >= 4).
  AlignedBuf col8_a(align, align);
  AlignedBuf col16_a(2 * align, align);
  AlignedBuf col32_a(4 * align, align);
  AlignedBuf col4_b(align / 2, align);
  AlignedBuf col8_m0_raw(align + 64, align);
  AlignedBuf col8_m1_raw(align + 64, align);
  AlignedBuf col8_m2_raw(align + 64, align);
  ASSERT_NE(col8_a.ptr, nullptr);
  ASSERT_NE(col16_a.ptr, nullptr);
  ASSERT_NE(col32_a.ptr, nullptr);
  ASSERT_NE(col4_b.ptr, nullptr);
  ASSERT_NE(col8_m0_raw.ptr, nullptr);
  ASSERT_NE(col8_m1_raw.ptr, nullptr);
  ASSERT_NE(col8_m2_raw.ptr, nullptr);
  uint8_t* col8_m0 = col8_m0_raw.ptr + 16;
  uint8_t* col8_m1 = col8_m1_raw.ptr + 16;
  uint8_t* col8_m2 = col8_m2_raw.ptr + 16;

  std::memset(col8_a.ptr, 0, col8_a.bytes);
  std::memset(col16_a.ptr, 0, col16_a.bytes);
  std::memset(col32_a.ptr, 0, col32_a.bytes);
  std::memset(col4_b.ptr, 0, col4_b.bytes);
  std::memset(col8_m0, 0, align);
  std::memset(col8_m1, 0, align);
  std::memset(col8_m2, 0, align);

  const std::vector<Falcata::data_size_t> probe_rows = {0, 1, 17, rows / 2, rows - 2, rows - 1};
  for (size_t i = 0; i < probe_rows.size(); ++i) {
    const Falcata::data_size_t r = probe_rows[i];
    const uint8_t nib = static_cast<uint8_t>((i + 3) & 0xF);
    if ((r & 1) == 0) {
      col4_b.ptr[r >> 1] = static_cast<uint8_t>((col4_b.ptr[r >> 1] & 0xF0) | nib);
    } else {
      col4_b.ptr[r >> 1] = static_cast<uint8_t>((col4_b.ptr[r >> 1] & 0x0F) | (nib << 4));
    }
    col8_a.ptr[r] = static_cast<uint8_t>(100 + i);
    reinterpret_cast<uint16_t*>(col16_a.ptr)[r] = static_cast<uint16_t>(300 + i * 7);
    reinterpret_cast<uint32_t*>(col32_a.ptr)[r] = static_cast<uint32_t>(70000 + i * 13);
    col8_m0[r] = static_cast<uint8_t>(150 + i);
    col8_m1[r] = static_cast<uint8_t>(170 + i);
    col8_m2[r] = static_cast<uint8_t>(190 + i);
  }

  // Interleaved layout: [m0, 8a, 4b, 16a, m1, 32a, m2]
  const std::vector<const void*> col_ptrs = {col8_m0, col8_a.ptr, col4_b.ptr, col16_a.ptr, col8_m1, col32_a.ptr, col8_m2};
  const std::vector<Falcata::BinIterator*> iters(7, nullptr);
  const std::vector<uint8_t> bits = {8, 8, 4, 16, 8, 32, 8};
  const std::vector<uint32_t> zeros(7, 0);
  const std::vector<uint8_t> zflags(7, 0);
  const std::vector<int> f2c = {0, 1, 2, 3, 4, 5, 6};

  const bool expect_alias = Falcata::CUDADeviceSharesHostMemory(0) && (hp > 0);

  // 1. Default allow_zero_copy_host_alias=false must NEVER borrow caller buffers even on UMA.
  {
    Falcata::CUDAColumnData opt_out(rows, 0);
    opt_out.Init(7, col_ptrs, iters, bits, zeros, zeros, zeros, zeros, zeros, zflags, zflags, zflags, zflags, f2c);
    EXPECT_EQ(opt_out.num_aliased_host_columns(), 0);
    EXPECT_NE(opt_out.GetColumnData(1), col8_a.ptr);
    EXPECT_NE(opt_out.GetColumnData(3), col16_a.ptr);
    EXPECT_NE(opt_out.GetColumnData(5), col32_a.ptr);
  }

  // 2. Mixed interleaved aliased + batched upload path (allow_zero_copy_host_alias=true).
  {
    Falcata::CUDAColumnData full(rows, 0);
    full.Init(7, col_ptrs, iters, bits, zeros, zeros, zeros, zeros, zeros, zflags, zflags, zflags, zflags, f2c,
              /*allow_zero_copy_host_alias=*/true);
    if (expect_alias) {
      EXPECT_EQ(full.num_aliased_host_columns(), 3);
      EXPECT_NE(full.GetColumnData(0), col8_m0);
      EXPECT_EQ(full.GetColumnData(1), col8_a.ptr);
      EXPECT_NE(full.GetColumnData(2), col4_b.ptr);
      EXPECT_EQ(full.GetColumnData(3), col16_a.ptr);
      EXPECT_NE(full.GetColumnData(4), col8_m1);
      EXPECT_EQ(full.GetColumnData(5), col32_a.ptr);
      EXPECT_NE(full.GetColumnData(6), col8_m2);
    } else {
      EXPECT_EQ(full.num_aliased_host_columns(), 0);
    }

    // InitViewOf must propagate aliased pointers & count.
    Falcata::CUDAColumnData view(rows, 0);
    view.InitViewOf(&full);
    EXPECT_EQ(view.num_aliased_host_columns(), full.num_aliased_host_columns());
    for (int c = 0; c < 7; ++c) {
      EXPECT_EQ(view.GetColumnData(c), full.GetColumnData(c));
    }

    // SetCompactColumnView + RestoreOriginalColumnView must preserve original aliases and bit types.
    Falcata::CUDAVector<uint8_t> compact_buf(static_cast<size_t>(rows) * 2);
    full.SetCompactColumnView({0, 1, -1, -1, -1, -1, -1}, compact_buf.RawData(), static_cast<size_t>(rows));
    EXPECT_FALSE(full.original_column_view_active());
    full.RestoreOriginalColumnView();
    EXPECT_TRUE(full.original_column_view_active());
    if (expect_alias) {
      EXPECT_EQ(full.GetColumnData(1), col8_a.ptr);
      EXPECT_EQ(full.GetColumnData(3), col16_a.ptr);
      EXPECT_EQ(full.GetColumnData(5), col32_a.ptr);
    }

    // CopySubrow must read all 7 columns (mixed batched + 8/16/32-bit aliased + 4-bit) cleanly from CUDA kernels.
    Falcata::CUDAColumnData subset(static_cast<Falcata::data_size_t>(probe_rows.size()), 0);
    subset.CopySubrow(&full, probe_rows.data(), static_cast<Falcata::data_size_t>(probe_rows.size()));
    std::vector<uint8_t> got_m0(probe_rows.size(), 0), got_8a(probe_rows.size(), 0);
    std::vector<uint8_t> got_4b((probe_rows.size() + 1) / 2, 0);
    std::vector<uint16_t> got_16a(probe_rows.size(), 0);
    std::vector<uint8_t> got_m1(probe_rows.size(), 0), got_m2(probe_rows.size(), 0);
    std::vector<uint32_t> got_32a(probe_rows.size(), 0);
    ASSERT_EQ(cudaMemcpy(got_m0.data(), subset.GetColumnData(0), got_m0.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_8a.data(), subset.GetColumnData(1), got_8a.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_4b.data(), subset.GetColumnData(2), got_4b.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_16a.data(), subset.GetColumnData(3), got_16a.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_m1.data(), subset.GetColumnData(4), got_m1.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_32a.data(), subset.GetColumnData(5), got_32a.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_m2.data(), subset.GetColumnData(6), got_m2.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t i = 0; i < probe_rows.size(); ++i) {
      EXPECT_EQ(got_m0[i], static_cast<uint8_t>(150 + i));
      EXPECT_EQ(got_8a[i], static_cast<uint8_t>(100 + i));
      EXPECT_EQ((got_4b[i >> 1] >> ((i & 1) << 2)) & 0xF, static_cast<uint8_t>((i + 3) & 0xF));
      EXPECT_EQ(got_16a[i], static_cast<uint16_t>(300 + i * 7));
      EXPECT_EQ(got_m1[i], static_cast<uint8_t>(170 + i));
      EXPECT_EQ(got_32a[i], static_cast<uint32_t>(70000 + i * 13));
      EXPECT_EQ(got_m2[i], static_cast<uint8_t>(190 + i));
    }

    // Verify Init() still skips per-column allocation when FALCATA_TEST_PER_COLUMN_MAX_BYTES is set,
    // even when columns would otherwise be alias-eligible (preserves >8 GiB Tier-2 skip contract).
    {
      ScopedEnvVar tiny_cap("FALCATA_TEST_PER_COLUMN_MAX_BYTES", "1");
      Falcata::CUDAColumnData skipped_parent(rows, 0);
      skipped_parent.Init(2, {col8_a.ptr, col8_m0}, {nullptr, nullptr}, {8, 8},
                          {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 1},
                          /*allow_zero_copy_host_alias=*/true);
      EXPECT_TRUE(skipped_parent.init_skipped_per_column_alloc_);
      EXPECT_EQ(skipped_parent.num_aliased_host_columns(), 0);
      EXPECT_EQ(skipped_parent.OriginalColumnPointer(0), nullptr);
      Falcata::CUDAColumnData skipped_sub(static_cast<Falcata::data_size_t>(probe_rows.size()), 0);
      skipped_sub.CopySubrow(&skipped_parent, probe_rows.data(), static_cast<Falcata::data_size_t>(probe_rows.size()));
      EXPECT_TRUE(skipped_sub.init_skipped_per_column_alloc_);
      EXPECT_EQ(skipped_sub.OriginalColumnPointer(0), nullptr);
    }
  }

  // 2c. Mixed sparse + aliased dense fallback path (bypasses TryInitDenseColumnBatches).
  {
    std::vector<uint8_t> sparse_vals(static_cast<size_t>(rows), 0);
    for (size_t i = 0; i < probe_rows.size(); ++i) {
      sparse_vals[static_cast<size_t>(probe_rows[i])] = static_cast<uint8_t>(21 + i);
    }
    StubSparseBinIterator sparse_it(sparse_vals);
    Falcata::CUDAColumnData mixed_sparse(rows, 0);
    mixed_sparse.Init(2, {col8_a.ptr, nullptr}, {nullptr, &sparse_it}, {8, 8},
                      {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 1},
                      /*allow_zero_copy_host_alias=*/true);
    if (expect_alias) {
      EXPECT_EQ(mixed_sparse.num_aliased_host_columns(), 1);
      EXPECT_EQ(mixed_sparse.GetColumnData(0), col8_a.ptr);
    }
    EXPECT_TRUE(mixed_sparse.column_is_sparse(1));
    Falcata::CUDAColumnData sub(static_cast<Falcata::data_size_t>(probe_rows.size()), 0);
    sub.CopySubrow(&mixed_sparse, probe_rows.data(), static_cast<Falcata::data_size_t>(probe_rows.size()));
    std::vector<uint8_t> got_d(probe_rows.size(), 0), got_s(probe_rows.size(), 0);
    ASSERT_EQ(cudaMemcpy(got_d.data(), sub.GetColumnData(0), got_d.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_s.data(), sub.GetColumnData(1), got_s.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t i = 0; i < probe_rows.size(); ++i) {
      EXPECT_EQ(got_d[i], static_cast<uint8_t>(100 + i));
      EXPECT_EQ(got_s[i], static_cast<uint8_t>(21 + i));
    }
  }

  // 3. All-aliased fast path (dense_cols.empty() in TryInitDenseColumnBatches).
  {
    Falcata::CUDAColumnData all_aliased(rows, 0);
    all_aliased.Init(3, {col8_a.ptr, col16_a.ptr, col32_a.ptr}, {nullptr, nullptr, nullptr}, {8, 16, 32},
                     {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
                     {0, 1, 2}, /*allow_zero_copy_host_alias=*/true);
    if (expect_alias) {
      EXPECT_EQ(all_aliased.num_aliased_host_columns(), 3);
      EXPECT_EQ(all_aliased.GetColumnData(0), col8_a.ptr);
      EXPECT_EQ(all_aliased.GetColumnData(1), col16_a.ptr);
      EXPECT_EQ(all_aliased.GetColumnData(2), col32_a.ptr);
    } else {
      EXPECT_EQ(all_aliased.num_aliased_host_columns(), 0);
    }
  }

  // 4. With unified_memory=false, aliasing must be completely disabled even with allow_zero_copy_host_alias=true.
  {
    ScopedUnifiedMemory um_off(false);
    Falcata::CUDAColumnData staged(rows, 0);
    staged.Init(3, {col8_a.ptr, col16_a.ptr, col32_a.ptr}, {nullptr, nullptr, nullptr}, {8, 16, 32},
                {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
                {0, 1, 2}, /*allow_zero_copy_host_alias=*/true);
    EXPECT_EQ(staged.num_aliased_host_columns(), 0);
    EXPECT_NE(staged.GetColumnData(0), col8_a.ptr);
    EXPECT_NE(staged.GetColumnData(1), col16_a.ptr);
    EXPECT_NE(staged.GetColumnData(2), col32_a.ptr);
  }
}

TEST(CUDAColumnData, DatasetAliasedRetirePreservesConsumersAndViews) {
  const size_t hp = Falcata::HostHugePageBytes();
  if (hp > (size_t{32} << 20)) {
    GTEST_SKIP() << "HostHugePageBytes()=" << hp << " exceeds 32 MiB test buffer budget";
  }
  const size_t align = (hp > 0) ? hp : (size_t{2} << 20);
  const Falcata::data_size_t rows = static_cast<Falcata::data_size_t>(align);
  // Restore global FalcataPlan after DatasetLoader::ResolveFromConfig() applies cfg.cuda_plan.
  struct ScopedPlanRestore {
    Falcata::FalcataPlan prev = Falcata::FalcataPlan::Get();
    ~ScopedPlanRestore() { Falcata::FalcataPlan::Mutable() = prev; }
  } plan_restore;

  Falcata::Config cfg;
  cfg.device_type = "cuda";
  cfg.gpu_device_id = 0;
  // Use pageable CHAllocator host bins so allocation alignment explicitly matches runtime HostHugePageBytes()
  // (e.g. on 16 KiB-page ARM64 kernels with 32 MiB huge pages, whereas AllocatePinnedHost aligns to 2 MiB),
  // and explicitly opt into zerocopy_cols:always so this lifecycle test exercises Dataset retirement even
  // on Jetson AGX Thor (where zerocopy_cols:auto disables host aliasing to avoid the ATS bandwidth cliff).
  cfg.cuda_plan = "auto,pin_bins:never,zerocopy_cols:always";
  cfg.max_bin = 255;
  cfg.min_data_in_bin = 1;
  cfg.min_data_in_leaf = 1;
  cfg.enable_bundle = false;

  constexpr int kSampleN = 256;
  std::vector<double> s0(kSampleN), s1(kSampleN);
  std::vector<int> idx(kSampleN);
  for (int i = 0; i < kSampleN; ++i) {
    s0[i] = static_cast<double>(i);
    s1[i] = static_cast<double>(255 - i);
    idx[i] = i;
  }
  double* val_ptrs[2] = {s0.data(), s1.data()};
  int* idx_ptrs[2] = {idx.data(), idx.data()};
  int sizes[2] = {kSampleN, kSampleN};

  Falcata::DatasetLoader loader(cfg, nullptr, 1, nullptr);
  std::unique_ptr<Falcata::Dataset> ds(loader.ConstructFromSampleData(
      val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), rows, rows));
  // Push deterministic sentinel values at probe rows (leaving other rows at default bin).
  const std::vector<Falcata::data_size_t> probe = {0, 17, rows / 2, rows - 1};
  for (size_t i = 0; i < probe.size(); ++i) {
    std::vector<double> r = {static_cast<double>(10 + i * 20), static_cast<double>(200 - i * 30)};
    ds->PushOneRow(0, probe[i], r);
  }
  ds->FinishLoad();

  const Falcata::CUDAColumnData* orig_cols = ds->cuda_column_data();
  ASSERT_NE(orig_cols, nullptr);
  if (Falcata::CUDADeviceSharesHostMemory(0) && hp > 0) {
    EXPECT_EQ(orig_cols->num_aliased_host_columns(), 2);
  }

  // Create a private InitViewOf() consumer whose GPU pointer table independently caches orig_cols's pointers.
  Falcata::CUDAColumnData private_view(rows, 0);
  private_view.InitViewOf(orig_cols);

  // Capture expected bin bytes before mutating Dataset.
  Falcata::CUDAColumnData ref_sub(static_cast<Falcata::data_size_t>(probe.size()), 0);
  ref_sub.CopySubrow(orig_cols, probe.data(), static_cast<Falcata::data_size_t>(probe.size()));
  std::vector<uint8_t> expected0(probe.size(), 0), expected1(probe.size(), 0);
  ASSERT_EQ(cudaMemcpy(expected0.data(), ref_sub.GetColumnData(0), expected0.size(), cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(expected1.data(), ref_sub.GetColumnData(1), expected1.size(), cudaMemcpyDeviceToHost), cudaSuccess);

  // Retire orig_cols via AddFeaturesFrom (exact lifecycle sequence where an older Booster/view
  // keeps holding orig_cols while Dataset continues to be mutated), then rebuild active columns.
  Falcata::DatasetLoader extra_loader(cfg, nullptr, 1, nullptr);
  std::unique_ptr<Falcata::Dataset> extra_ds(extra_loader.ConstructFromSampleData(
      val_ptrs, idx_ptrs, 1, sizes, static_cast<size_t>(kSampleN), rows, rows));
  extra_ds->FinishLoad();
  ds->AddFeaturesFrom(extra_ds.get());
  const Falcata::CUDAColumnData* active_cols = ds->cuda_column_data();
  ASSERT_NE(active_cols, nullptr);
  ASSERT_NE(active_cols, orig_cols);

  // Mutate Dataset host storage via ReSize() and CopyFeatureMapperFrom().
  // Retired host FeatureGroups must keep orig_cols, private_view, and active_cols valid!
  ds->ReSize(rows / 2);
  const size_t retired_after_first_resize = ds->num_retired_feature_groups();
  if (Falcata::CUDADeviceSharesHostMemory(0) && hp > 0) {
    EXPECT_GT(retired_after_first_resize, size_t{0});
  } else {
    EXPECT_EQ(retired_after_first_resize, size_t{0});
  }
  // A second ReSize() without a new aliased upload must NOT retire another unborrowed generation!
  ds->ReSize(rows / 4);
  EXPECT_EQ(ds->num_retired_feature_groups(), retired_after_first_resize);

  Falcata::DatasetLoader other_loader(cfg, nullptr, 1, nullptr);
  std::unique_ptr<Falcata::Dataset> other_ds(other_loader.ConstructFromSampleData(
      val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), 64, 64));
  other_ds->FinishLoad();
  ds->ReSize(64);
  ds->CopyFeatureMapperFrom(other_ds.get());
  EXPECT_EQ(ds->num_retired_feature_groups(), retired_after_first_resize);

  // orig_cols, private_view, and active_cols must ALL still gather exact original values on GPU
  // on both UMA and discrete GPUs.
  Falcata::CUDAColumnData after_orig(static_cast<Falcata::data_size_t>(probe.size()), 0);
  after_orig.CopySubrow(orig_cols, probe.data(), static_cast<Falcata::data_size_t>(probe.size()));
  Falcata::CUDAColumnData after_view(static_cast<Falcata::data_size_t>(probe.size()), 0);
  after_view.CopySubrow(&private_view, probe.data(), static_cast<Falcata::data_size_t>(probe.size()));
  Falcata::CUDAColumnData after_active(static_cast<Falcata::data_size_t>(probe.size()), 0);
  after_active.CopySubrow(active_cols, probe.data(), static_cast<Falcata::data_size_t>(probe.size()));

  for (const auto* sub_ptr : {&after_orig, &after_view, &after_active}) {
    std::vector<uint8_t> got0(probe.size(), 0), got1(probe.size(), 0);
    ASSERT_EQ(cudaMemcpy(got0.data(), sub_ptr->GetColumnData(0), got0.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got1.data(), sub_ptr->GetColumnData(1), got1.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(got0, expected0);
    EXPECT_EQ(got1, expected1);
  }

  // Same-size Dataset::CopySubrow() onto a Dataset whose cuda_column_data_ was populated via Init()
  // must retire the full CUDAColumnData and build a fresh subset target without tripping CHECK(data_by_column_.empty()).
  std::unique_ptr<Falcata::Dataset> target_ds(other_loader.ConstructFromSampleData(
      val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), 64, 64));
  target_ds->FinishLoad();
  ASSERT_NE(target_ds->cuda_column_data(), nullptr);  // Init()-populated, not a CopySubrow target
  other_ds->EnsureCUDAColumnData();
  std::vector<Falcata::data_size_t> all64(64);
  for (int i = 0; i < 64; ++i) all64[i] = i;
  EXPECT_NO_THROW(target_ds->CopySubrow(other_ds.get(), all64.data(), 64, /*need_meta_data=*/false));

  // EnsureCUDAColumnData -> ReleaseCUDAColumnData -> ReSize must NOT retire host feature_groups_
  // when no retired CUDAColumnData borrows the current generation.
  std::unique_ptr<Falcata::Dataset> release_ds(loader.ConstructFromSampleData(
      val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), rows, rows));
  release_ds->FinishLoad();
  ASSERT_NE(release_ds->cuda_column_data(), nullptr);
  release_ds->ReleaseCUDAColumnData();
  release_ds->ReSize(rows / 2);
  EXPECT_EQ(release_ds->num_retired_feature_groups(), size_t{0});

  // Repeated non-aliased CopySubrowToDevice() calls must replace (not accumulate) device buffers
  // when unreferenced, while retiring the old buffer if an InitViewOf() consumer is still active.
  {
    ScopedUnifiedMemory um_off(false);
    std::unique_ptr<Falcata::Dataset> dev_target(other_loader.ConstructFromSampleData(
        val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), 64, 64));
    dev_target->FinishLoad();
    dev_target->CopySubrowToDevice(other_ds.get(), all64.data(), 64, /*need_meta_data=*/false, 0);
    // Internal CopySubrow gather must NOT mark dev_target as externally observed.
    std::unique_ptr<Falcata::Dataset> dev_child(new Falcata::Dataset(32));
    dev_child->CopyFeatureMapperFrom(dev_target.get());
    dev_child->CopySubrow(dev_target.get(), all64.data(), 32, /*need_meta_data=*/false);
    dev_target->CopySubrowToDevice(other_ds.get(), all64.data(), 64, /*need_meta_data=*/false, 0);
    // Repeated unobserved CopyFeatureMapperFrom() + CopySubrowToDevice() must also reclaim cleanly.
    dev_target->CopyFeatureMapperFrom(other_ds.get());
    dev_target->CopySubrowToDevice(other_ds.get(), all64.data(), 64, /*need_meta_data=*/false, 0);
    EXPECT_EQ(dev_target->num_retired_feature_groups(), size_t{0});
    EXPECT_EQ(dev_target->num_retired_cuda_column_data(), size_t{0});
    const Falcata::CUDAColumnData* first_dev_cols = dev_target->cuda_column_data();
    ASSERT_NE(first_dev_cols, nullptr);

    // Once a raw pointer has been handed out via cuda_column_data() (even without an InitViewOf()),
    // the next CopySubrowToDevice() must retire first_dev_cols so the raw pointer stays valid and readable.
    dev_target->CopySubrowToDevice(other_ds.get(), all64.data(), 64, /*need_meta_data=*/false, 0);
    EXPECT_EQ(dev_target->num_retired_cuda_column_data(), size_t{1});
    const Falcata::CUDAColumnData* second_dev_cols = dev_target->cuda_column_data();
    EXPECT_NE(second_dev_cols, first_dev_cols);

    // Verify both the retired raw pointer and an active InitViewOf() stay alive and readable.
    Falcata::CUDAColumnData dev_view(64, 0);
    dev_view.InitViewOf(second_dev_cols);
    dev_target->CopySubrowToDevice(other_ds.get(), all64.data(), 64, /*need_meta_data=*/false, 0);
    EXPECT_EQ(dev_target->num_retired_cuda_column_data(), size_t{2});
    const std::vector<Falcata::data_size_t> dv_probe = {0, 1};
    Falcata::CUDAColumnData raw_gather(2, 0);
    raw_gather.CopySubrow(first_dev_cols, dv_probe.data(), 2);
    Falcata::CUDAColumnData dv_gather(2, 0);
    dv_gather.CopySubrow(&dev_view, dv_probe.data(), 2);
    uint8_t raw_got[2] = {0, 0}, dv_got[2] = {0, 0};
    ASSERT_EQ(cudaMemcpy(raw_got, raw_gather.GetColumnData(0), 2, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dv_got, dv_gather.GetColumnData(0), 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(raw_got[0], dv_got[0]);
    EXPECT_EQ(raw_got[1], dv_got[1]);
  }

  // Repeated unobserved UMA-aliased CopySubrowToDevice() calls (zerocopy_cols:always, huge-page-eligible
  // rows) must reclaim unobserved live aliases instead of accumulating retired host FeatureGroups/columns.
  if (Falcata::CUDADeviceSharesHostMemory(0) && hp > 0 && static_cast<size_t>(rows) >= hp) {
    std::unique_ptr<Falcata::Dataset> uma_src(loader.ConstructFromSampleData(
        val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), rows, rows));
    uma_src->FinishLoad();
    std::unique_ptr<Falcata::Dataset> uma_dst(loader.ConstructFromSampleData(
        val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), rows, rows));
    uma_dst->FinishLoad();
    std::vector<Falcata::data_size_t> all_hp(static_cast<size_t>(rows));
    for (Falcata::data_size_t i = 0; i < rows; ++i) all_hp[static_cast<size_t>(i)] = i;
    std::unique_ptr<Falcata::Dataset> uma_child(new Falcata::Dataset(64));
    uma_child->CopyFeatureMapperFrom(uma_dst.get());
    for (int iter = 0; iter < 3; ++iter) {
      uma_dst->CopySubrowToDevice(uma_src.get(), all_hp.data(), rows, /*need_meta_data=*/false, 0);
      // Internal CopySubrow gather must NOT mark uma_dst as externally observed.
      uma_child->CopySubrow(uma_dst.get(), all_hp.data(), 64, /*need_meta_data=*/false);
    }
    EXPECT_EQ(uma_dst->num_retired_feature_groups(), size_t{0});
    EXPECT_EQ(uma_dst->num_retired_cuda_column_data(), size_t{0});
    const Falcata::CUDAColumnData* uma_cols = uma_dst->cuda_column_data();
    ASSERT_NE(uma_cols, nullptr);
    EXPECT_EQ(uma_cols->num_aliased_host_columns(), 2);
  }

  // Destroying a source CUDAColumnData BEFORE its InitViewOf() view must not touch freed source memory.
  {
    const std::array<uint8_t, 4> bins = {{1, 2, 3, 4}};
    auto src = std::make_unique<Falcata::CUDAColumnData>(4, 0);
    src->Init(1, {bins.data()}, {nullptr}, {8}, {4}, {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0});
    auto view = std::make_unique<Falcata::CUDAColumnData>(4, 0);
    view->InitViewOf(src.get());
    EXPECT_TRUE(src->has_active_views());
    src.reset();
    view.reset();
  }
}

TEST(CUDAColumnData, ThorAtsStageThresholdBoundaries) {
  using Falcata::CUDAColumnData;
  constexpr size_t kMinBytes = CUDAColumnData::kThorAtsStageMinBytes;
  constexpr Falcata::data_size_t kMinRows = CUDAColumnData::kThorAtsStageMinRows;
  // Below row gate: no forced staging even with large byte totals.
  EXPECT_FALSE(CUDAColumnData::ShouldForceThorAtsStage(true, true, kMinRows - 1, size_t{200} << 20));
  // Below byte gate: no forced staging even at/above row gate.
  EXPECT_FALSE(CUDAColumnData::ShouldForceThorAtsStage(true, true, kMinRows, kMinBytes - 1));
  // Exact boundary (4M rows, 24 MiB): forced staging activates.
  EXPECT_TRUE(CUDAColumnData::ShouldForceThorAtsStage(true, true, kMinRows, kMinBytes));
  EXPECT_TRUE(CUDAColumnData::ShouldForceThorAtsStage(true, true, 4194304, size_t{6} * 4194304));
  // Disabled on non-cliff devices and when unified_memory:off disables shares_host_memory.
  EXPECT_FALSE(CUDAColumnData::ShouldForceThorAtsStage(false, true, 10000000, size_t{280} << 20));
  EXPECT_FALSE(CUDAColumnData::ShouldForceThorAtsStage(true, false, 10000000, size_t{280} << 20));
}

TEST(CUDAColumnData, ZeroCopyColsPolicyPropagationAndNonAliasedResize) {
  const size_t hp = Falcata::HostHugePageBytes();
  const Falcata::data_size_t rows =
      (hp > 0 && hp <= (size_t{32} << 20)) ? static_cast<Falcata::data_size_t>(hp) : 2048;

  struct ScopedPlanRestore {
    Falcata::FalcataPlan prev = Falcata::FalcataPlan::Get();
    ~ScopedPlanRestore() { Falcata::FalcataPlan::Mutable() = prev; }
  } plan_restore;

  constexpr int kSampleN = 256;
  std::vector<double> s0(kSampleN), s1(kSampleN);
  std::vector<int> idx(kSampleN);
  for (int i = 0; i < kSampleN; ++i) {
    s0[i] = static_cast<double>(i);
    s1[i] = static_cast<double>(255 - i);
    idx[i] = i;
  }
  double* val_ptrs[2] = {s0.data(), s1.data()};
  int* idx_ptrs[2] = {idx.data(), idx.data()};
  int sizes[2] = {kSampleN, kSampleN};

  auto make_cfg = [](const char* plan) {
    Falcata::Config c;
    c.device_type = "cuda";
    c.gpu_device_id = 0;
    c.cuda_plan = plan;
    c.max_bin = 255;
    c.min_data_in_bin = 1;
    c.min_data_in_leaf = 1;
    c.enable_bundle = false;
    return c;
  };

  // 1. auto disables aliasing on ats_bandwidth_cliff devices (Jetson AGX Thor); never disables everywhere.
  const bool expect_alias =
      Falcata::CUDADeviceSharesHostMemory(0) && hp > 0 && static_cast<size_t>(rows) >= hp;
  {
    Falcata::Config auto_cfg = make_cfg("auto,pin_bins:never");
    Falcata::DatasetLoader auto_loader(auto_cfg, nullptr, 1, nullptr);
    std::unique_ptr<Falcata::Dataset> auto_ds(auto_loader.ConstructFromSampleData(
        val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), rows, rows));
    auto_ds->FinishLoad();
    const Falcata::CUDAColumnData* auto_cols = auto_ds->cuda_column_data();
    ASSERT_NE(auto_cols, nullptr);
    if (Falcata::GetCUDAHardware(0).ats_bandwidth_cliff) {
      EXPECT_EQ(auto_cols->num_aliased_host_columns(), 0);
    } else if (expect_alias) {
      EXPECT_EQ(auto_cols->num_aliased_host_columns(), 2);
    }
  }
  {
    Falcata::Config never_cfg = make_cfg("auto,pin_bins:never,zerocopy_cols:never");
    Falcata::DatasetLoader never_loader(never_cfg, nullptr, 1, nullptr);
    std::unique_ptr<Falcata::Dataset> never_ds(never_loader.ConstructFromSampleData(
        val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), rows, rows));
    never_ds->FinishLoad();
    const Falcata::CUDAColumnData* never_cols = never_ds->cuda_column_data();
    ASSERT_NE(never_cols, nullptr);
    EXPECT_EQ(never_cols->num_aliased_host_columns(), 0);
  }
  // 2. unified_memory:off takes precedence even with zerocopy_cols:always.
  {
    Falcata::Config um_off_cfg = make_cfg("auto,pin_bins:never,unified_memory:off,zerocopy_cols:always");
    Falcata::DatasetLoader um_off_loader(um_off_cfg, nullptr, 1, nullptr);
    std::unique_ptr<Falcata::Dataset> um_off_ds(um_off_loader.ConstructFromSampleData(
        val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), rows, rows));
    um_off_ds->FinishLoad();
    const Falcata::CUDAColumnData* cols = um_off_ds->cuda_column_data();
    ASSERT_NE(cols, nullptr);
    EXPECT_EQ(cols->num_aliased_host_columns(), 0);
  }
  // 3. Sequential Datasets constructed with opposing policies retain their own explicit zerocopy_cols setting.
  {
    Falcata::Config cfg_a = make_cfg("auto,pin_bins:never,zerocopy_cols:always");
    Falcata::DatasetLoader loader_a(cfg_a, nullptr, 1, nullptr);
    std::unique_ptr<Falcata::Dataset> ds_a(loader_a.ConstructFromSampleData(
        val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), rows, rows));
    ds_a->FinishLoad();

    Falcata::Config cfg_b = make_cfg("auto,pin_bins:never,zerocopy_cols:never");
    Falcata::DatasetLoader loader_b(cfg_b, nullptr, 1, nullptr);
    std::unique_ptr<Falcata::Dataset> ds_b(loader_b.ConstructFromSampleData(
        val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), rows, rows));
    ds_b->FinishLoad();

    // Materialize A AFTER B resolved the global plan to never: A must still honor its explicit always policy.
    const Falcata::CUDAColumnData* cols_a = ds_a->cuda_column_data();
    const Falcata::CUDAColumnData* cols_b = ds_b->cuda_column_data();
    ASSERT_NE(cols_a, nullptr);
    ASSERT_NE(cols_b, nullptr);
    EXPECT_EQ(cols_b->num_aliased_host_columns(), 0);
    if (expect_alias) {
      EXPECT_EQ(cols_a->num_aliased_host_columns(), 2);
    } else {
      EXPECT_EQ(cols_a->num_aliased_host_columns(), 0);
    }

    // 3b. Validation datasets honor an explicit zerocopy_cols override and inherit reference otherwise.
    //     a) train=always, valid explicitly never -> valid must have 0 aliased columns.
    std::unique_ptr<Falcata::Dataset> val_never(new Falcata::Dataset(rows));
    val_never->CreateValid(ds_a.get(), /*force_dense=*/true, Falcata::FalcataPlan::kZeroCopyColsNever);
    val_never->FinishLoad();
    ASSERT_NE(val_never->cuda_column_data(), nullptr);
    EXPECT_EQ(val_never->cuda_column_data()->num_aliased_host_columns(), 0);

    //     b) train=never, valid explicitly always -> valid must alias on coherent UMA.
    std::unique_ptr<Falcata::Dataset> val_always(new Falcata::Dataset(rows));
    val_always->CreateValid(ds_b.get(), /*force_dense=*/true, Falcata::FalcataPlan::kZeroCopyColsAlways);
    val_always->FinishLoad();
    ASSERT_NE(val_always->cuda_column_data(), nullptr);
    EXPECT_EQ(val_always->cuda_column_data()->num_aliased_host_columns(), expect_alias ? 2 : 0);

    //     c) train=always, valid with no override (-1) -> inherits train's always policy.
    std::unique_ptr<Falcata::Dataset> val_inherit(new Falcata::Dataset(rows));
    val_inherit->CreateValid(ds_a.get(), /*force_dense=*/true);
    val_inherit->FinishLoad();
    ASSERT_NE(val_inherit->cuda_column_data(), nullptr);
    EXPECT_EQ(val_inherit->cuda_column_data()->num_aliased_host_columns(), expect_alias ? 2 : 0);

    //     d) FLC_DatasetCreateByReferenceEx (used by Python Sequence validation) honors explicit
    //        opposing zerocopy_cols overrides on huge-page-eligible columns, ignores unrelated/conflicting
    //        parameters (including verbosity, strict_params, and training keys), and inherits when omitted.
    {
      DatasetHandle h_never = nullptr;
      ASSERT_EQ(FLC_DatasetCreateByReferenceEx(
                    ds_a.get(), rows,
                    "cuda_plan=auto,pin_bins:never,zerocopy_cols:never objective=multiclass "
                    "verbosity=invalid strict_params=true unknown_ignored_key=1",
                    &h_never),
                0);
      std::unique_ptr<Falcata::Dataset> seq_never(reinterpret_cast<Falcata::Dataset*>(h_never));
      seq_never->FinishLoad();
      ASSERT_NE(seq_never->cuda_column_data(), nullptr);
      EXPECT_EQ(seq_never->cuda_column_data()->num_aliased_host_columns(), 0);

      DatasetHandle h_always = nullptr;
      ASSERT_EQ(FLC_DatasetCreateByReferenceEx(ds_b.get(), rows, "cuda_plan=auto,pin_bins:never,zerocopy_cols:always",
                                               &h_always),
                0);
      std::unique_ptr<Falcata::Dataset> seq_always(reinterpret_cast<Falcata::Dataset*>(h_always));
      seq_always->FinishLoad();
      ASSERT_NE(seq_always->cuda_column_data(), nullptr);
      EXPECT_EQ(seq_always->cuda_column_data()->num_aliased_host_columns(), expect_alias ? 2 : 0);

      DatasetHandle h_inherit = nullptr;
      ASSERT_EQ(FLC_DatasetCreateByReference(ds_a.get(), rows, &h_inherit), 0);
      std::unique_ptr<Falcata::Dataset> seq_inherit(reinterpret_cast<Falcata::Dataset*>(h_inherit));
      seq_inherit->FinishLoad();
      ASSERT_NE(seq_inherit->cuda_column_data(), nullptr);
      EXPECT_EQ(seq_inherit->cuda_column_data()->num_aliased_host_columns(), expect_alias ? 2 : 0);
    }

    //     e) FLC_DatasetGetSubset on a host-only parent honors explicit opposing zerocopy_cols
    //        overrides on huge-page-eligible subsets and inherits when omitted.
    {
      Falcata::DatasetLoader sub_loader_a(cfg_a, nullptr, 1, nullptr);
      std::unique_ptr<Falcata::Dataset> host_a(sub_loader_a.ConstructFromSampleData(
          val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), rows, rows));
      host_a->FinishLoad();
      ASSERT_FALSE(host_a->has_cuda_column_data());

      Falcata::DatasetLoader sub_loader_b(cfg_b, nullptr, 1, nullptr);
      std::unique_ptr<Falcata::Dataset> host_b(sub_loader_b.ConstructFromSampleData(
          val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), rows, rows));
      host_b->FinishLoad();
      ASSERT_FALSE(host_b->has_cuda_column_data());

      std::vector<int32_t> all_rows(static_cast<size_t>(rows));
      for (Falcata::data_size_t i = 0; i < rows; ++i) all_rows[static_cast<size_t>(i)] = i;

      DatasetHandle h_sub_never = nullptr;
      ASSERT_EQ(FLC_DatasetGetSubset(host_a.get(), all_rows.data(), rows,
                                     "cuda_plan=auto,pin_bins:never,zerocopy_cols:never", &h_sub_never),
                0);
      std::unique_ptr<Falcata::Dataset> sub_never(reinterpret_cast<Falcata::Dataset*>(h_sub_never));
      ASSERT_NE(sub_never->cuda_column_data(), nullptr);
      EXPECT_EQ(sub_never->cuda_column_data()->num_aliased_host_columns(), 0);

      DatasetHandle h_sub_always = nullptr;
      ASSERT_EQ(FLC_DatasetGetSubset(host_b.get(), all_rows.data(), rows,
                                     "cuda_plan=auto,pin_bins:never,zerocopy_cols:always", &h_sub_always),
                0);
      std::unique_ptr<Falcata::Dataset> sub_always(reinterpret_cast<Falcata::Dataset*>(h_sub_always));
      ASSERT_NE(sub_always->cuda_column_data(), nullptr);
      EXPECT_EQ(sub_always->cuda_column_data()->num_aliased_host_columns(), expect_alias ? 2 : 0);

      DatasetHandle h_sub_inherit = nullptr;
      ASSERT_EQ(FLC_DatasetGetSubset(host_a.get(), all_rows.data(), rows, "cuda_plan=auto,pin_bins:never",
                                     &h_sub_inherit),
                0);
      std::unique_ptr<Falcata::Dataset> sub_inherit(reinterpret_cast<Falcata::Dataset*>(h_sub_inherit));
      ASSERT_NE(sub_inherit->cuda_column_data(), nullptr);
      EXPECT_EQ(sub_inherit->cuda_column_data()->num_aliased_host_columns(), expect_alias ? 2 : 0);
    }
  }
  // 4. Growing a resident non-aliased Dataset via ReSize() must retire stale device columns and rebuild
  //    fresh columns with the new row count so existing rows and zero-filled grown rows read back exactly.
  {
    Falcata::Config grow_cfg = make_cfg("auto,pin_bins:never,zerocopy_cols:never");
    Falcata::DatasetLoader grow_loader(grow_cfg, nullptr, 1, nullptr);
    const Falcata::data_size_t init_rows = 64;
    const Falcata::data_size_t grown_rows = 128;
    std::unique_ptr<Falcata::Dataset> ds_grow(grow_loader.ConstructFromSampleData(
        val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), init_rows, init_rows));
    ds_grow->PushOneRow(0, 10, std::vector<double>{40.0, 210.0});
    ds_grow->FinishLoad();
    const Falcata::CUDAColumnData* old_cols = ds_grow->cuda_column_data();
    ASSERT_NE(old_cols, nullptr);
    EXPECT_EQ(old_cols->num_data(), init_rows);
    EXPECT_EQ(old_cols->num_aliased_host_columns(), 0);

    // Even with NO InitViewOf() consumer (simulating a raw-pointer consumer on a discrete GPU),
    // ReSize() must retire old_cols rather than freeing it so raw pointers stay valid until ~Dataset().
    ds_grow->ReSize(grown_rows);
    const Falcata::CUDAColumnData* new_cols = ds_grow->cuda_column_data();
    ASSERT_NE(new_cols, nullptr);
    EXPECT_NE(new_cols, old_cols);
    EXPECT_EQ(new_cols->num_data(), grown_rows);
    EXPECT_EQ(ds_grow->num_retired_cuda_column_data(), size_t{1});
    {
      // Verify the retired raw pointer old_cols is still readable on GPU after ReSize()!
      const std::vector<Falcata::data_size_t> old_probe = {10};
      Falcata::CUDAColumnData old_gather(1, 0);
      old_gather.CopySubrow(old_cols, old_probe.data(), 1);
      uint8_t old_got0 = 0;
      ASSERT_EQ(cudaMemcpy(&old_got0, old_gather.GetColumnData(0), 1, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_NE(old_got0, uint8_t{0});
    }

    uint8_t bt0 = 0, bt1 = 0;
    bool sp0 = false, sp1 = false;
    Falcata::BinIterator* it0 = nullptr;
    Falcata::BinIterator* it1 = nullptr;
    const auto* host0 = static_cast<const uint8_t*>(ds_grow->GetColWiseData(0, -1, &bt0, &sp0, &it0));
    const auto* host1 = static_cast<const uint8_t*>(ds_grow->GetColWiseData(1, -1, &bt1, &sp1, &it1));
    ASSERT_NE(host0, nullptr);
    ASSERT_NE(host1, nullptr);

    const std::vector<Falcata::data_size_t> probe = {10, 100};
    Falcata::CUDAColumnData sub(static_cast<Falcata::data_size_t>(probe.size()), 0);
    sub.CopySubrow(new_cols, probe.data(), static_cast<Falcata::data_size_t>(probe.size()));
    std::vector<uint8_t> got0(probe.size(), 0), got1(probe.size(), 0);
    ASSERT_EQ(cudaMemcpy(got0.data(), sub.GetColumnData(0), got0.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got1.data(), sub.GetColumnData(1), got1.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    // Row 10 carries its pushed non-zero bin; row 100 carries zero-fill after ReSize(); both match host bins exactly.
    EXPECT_EQ(got0[0], host0[10]);
    EXPECT_EQ(got1[0], host1[10]);
    EXPECT_EQ(got0[1], uint8_t{0});
    EXPECT_EQ(got1[1], uint8_t{0});
    EXPECT_EQ(got0[1], host0[100]);
    EXPECT_EQ(got1[1], host1[100]);
    EXPECT_NE(got0[0], got0[1]);

    // 4b. Growing a CopySubrow()-populated subset via ReSize() must invalidate stale device columns if read directly,
    //     while keeping reusable allocation when followed immediately by another CopySubrow().
    std::unique_ptr<Falcata::Dataset> subset(new Falcata::Dataset(init_rows));
    subset->CopyFeatureMapperFrom(ds_grow.get());
    std::vector<Falcata::data_size_t> idx64(init_rows);
    for (int i = 0; i < init_rows; ++i) idx64[i] = i;
    subset->CopySubrow(ds_grow.get(), idx64.data(), init_rows, /*need_meta_data=*/false);
    const Falcata::CUDAColumnData* sub_cols1 = subset->cuda_column_data();
    ASSERT_NE(sub_cols1, nullptr);
    EXPECT_TRUE(sub_cols1->is_copy_subrow_target());
    EXPECT_EQ(sub_cols1->num_data(), init_rows);

    // ReSize -> immediate CopySubrow reuses the stashed target in place and updates num_data().
    subset->ReSize(32);
    subset->CopySubrow(ds_grow.get(), idx64.data(), 32, /*need_meta_data=*/false);
    const Falcata::CUDAColumnData* sub_cols2 = subset->cuda_column_data();
    EXPECT_EQ(sub_cols2, sub_cols1);
    EXPECT_EQ(sub_cols2->num_data(), 32);

    // Hold an external InitViewOf consumer across ReSize -> direct cuda_column_data() rebuild.
    Falcata::CUDAColumnData sub_view(32, 0);
    sub_view.InitViewOf(sub_cols2);
    EXPECT_EQ(sub_view.num_data(), 32);

    // ReSize -> direct cuda_column_data() read (without CopySubrow) retires the stashed target
    // and rebuilds fresh columns with the grown row count while keeping sub_view valid.
    subset->ReSize(grown_rows);
    const Falcata::CUDAColumnData* sub_cols3 = subset->cuda_column_data();
    ASSERT_NE(sub_cols3, nullptr);
    EXPECT_EQ(sub_cols3->num_data(), grown_rows);
    EXPECT_FALSE(sub_cols3->is_copy_subrow_target());

    // Gather row 10 from the pre-ReSize view after rebuild: retired target must still be alive and exact.
    const std::vector<Falcata::data_size_t> view_probe = {10};
    Falcata::CUDAColumnData view_gather(1, 0);
    view_gather.CopySubrow(&sub_view, view_probe.data(), 1);
    uint8_t view_got0 = 0, view_got1 = 0;
    ASSERT_EQ(cudaMemcpy(&view_got0, view_gather.GetColumnData(0), 1, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&view_got1, view_gather.GetColumnData(1), 1, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(view_got0, host0[10]);
    EXPECT_EQ(view_got1, host1[10]);

    // 4b-ii. Growing a reused CopySubrow subset beyond its capacity must retire the old target
    //        rather than reallocating in-place so existing InitViewOf consumers stay valid.
    {
      std::unique_ptr<Falcata::Dataset> grow_sub(new Falcata::Dataset(32));
      grow_sub->CopyFeatureMapperFrom(ds_grow.get());
      grow_sub->CopySubrow(ds_grow.get(), idx64.data(), 32, /*need_meta_data=*/false);
      const Falcata::CUDAColumnData* small_target = grow_sub->cuda_column_data();
      ASSERT_NE(small_target, nullptr);
      Falcata::CUDAColumnData grow_view(32, 0);
      grow_view.InitViewOf(small_target);

      std::vector<Falcata::data_size_t> idx128(grown_rows);
      for (int i = 0; i < grown_rows; ++i) idx128[i] = i;
      grow_sub->ReSize(grown_rows);
      grow_sub->CopySubrow(ds_grow.get(), idx128.data(), grown_rows, /*need_meta_data=*/false);
      const Falcata::CUDAColumnData* big_target = grow_sub->cuda_column_data();
      ASSERT_NE(big_target, nullptr);
      EXPECT_NE(big_target, small_target);
      EXPECT_EQ(big_target->num_data(), grown_rows);

      // Old 32-row InitViewOf must still read back row 10 intact after the grow CopySubrow.
      Falcata::CUDAColumnData gv_gather(1, 0);
      gv_gather.CopySubrow(&grow_view, view_probe.data(), 1);
      uint8_t gv0 = 0, gv1 = 0;
      ASSERT_EQ(cudaMemcpy(&gv0, gv_gather.GetColumnData(0), 1, cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(&gv1, gv_gather.GetColumnData(1), 1, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(gv0, host0[10]);
      EXPECT_EQ(gv1, host1[10]);

      // 4b-ii-b. Growing an UNOBSERVED CopySubrow target (no external consumers) must reuse & grow
      //          in-place with zero retired allocations; growing an OBSERVED target (raw pointer / cached
      //          OriginalColumnPointer, even without InitViewOf()) must retire it so cached pointers stay valid.
      std::unique_ptr<Falcata::Dataset> unref_sub(new Falcata::Dataset(32));
      unref_sub->CopyFeatureMapperFrom(ds_grow.get());
      unref_sub->CopySubrow(ds_grow.get(), idx128.data(), 32, /*need_meta_data=*/false);
      unref_sub->ReSize(64);
      unref_sub->CopySubrow(ds_grow.get(), idx128.data(), 64, /*need_meta_data=*/false);
      EXPECT_EQ(unref_sub->num_retired_cuda_column_data(), size_t{0});
      unref_sub->ReSize(grown_rows);
      unref_sub->CopySubrow(ds_grow.get(), idx128.data(), grown_rows, /*need_meta_data=*/false);
      EXPECT_EQ(unref_sub->num_retired_cuda_column_data(), size_t{0});
      const Falcata::CUDAColumnData* unref_final = unref_sub->cuda_column_data();
      ASSERT_NE(unref_final, nullptr);
      EXPECT_EQ(unref_final->num_data(), grown_rows);

      // Observed raw-pointer / cached OriginalColumnPointer case (no InitViewOf()):
      std::unique_ptr<Falcata::Dataset> obs_sub(new Falcata::Dataset(32));
      obs_sub->CopyFeatureMapperFrom(ds_grow.get());
      obs_sub->CopySubrow(ds_grow.get(), idx128.data(), 32, /*need_meta_data=*/false);
      const Falcata::CUDAColumnData* obs_small = obs_sub->cuda_column_data();
      ASSERT_NE(obs_small, nullptr);
      const uint8_t* cached_col0_ptr = obs_small->OriginalColumnPointer(0);
      ASSERT_NE(cached_col0_ptr, nullptr);
      obs_sub->ReSize(grown_rows);
      obs_sub->CopySubrow(ds_grow.get(), idx128.data(), grown_rows, /*need_meta_data=*/false);
      EXPECT_EQ(obs_sub->num_retired_cuda_column_data(), size_t{1});
      EXPECT_NE(obs_sub->cuda_column_data(), obs_small);
      uint8_t cached_got0 = 0;
      ASSERT_EQ(cudaMemcpy(&cached_got0, cached_col0_ptr + 10, 1, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cached_got0, host0[10]);

      // 4b-v. Host-only parent fallback after ReSize() must retire the stashed target rather than
      //       freeing it, keeping an existing InitViewOf consumer valid and readable.
      Falcata::CUDAColumnData big_view(grown_rows, 0);
      big_view.InitViewOf(big_target);
      grow_sub->ReSize(32);
      std::unique_ptr<Falcata::Dataset> host_only_parent(grow_loader.ConstructFromSampleData(
          val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), init_rows, init_rows));
      host_only_parent->PushOneRow(0, 10, std::vector<double>{40.0, 210.0});
      host_only_parent->FinishLoad();
      ASSERT_FALSE(host_only_parent->has_cuda_column_data());
      grow_sub->CopySubrow(host_only_parent.get(), idx64.data(), 32, /*need_meta_data=*/false);
      EXPECT_FALSE(grow_sub->has_cuda_column_data());

      Falcata::CUDAColumnData bv_gather(1, 0);
      bv_gather.CopySubrow(&big_view, view_probe.data(), 1);
      uint8_t bv0 = 0, bv1 = 0;
      ASSERT_EQ(cudaMemcpy(&bv0, bv_gather.GetColumnData(0), 1, cudaMemcpyDeviceToHost), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(&bv1, bv_gather.GetColumnData(1), 1, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(bv0, host0[10]);
      EXPECT_EQ(bv1, host1[10]);

      // 4b-vi. Host-only parent fallback must preserve handed-out raw pointers (without InitViewOf()),
      //        while reclaiming buffers when never observed externally or after ReleaseCUDAColumnData().
      std::unique_ptr<Falcata::Dataset> fb_sub(new Falcata::Dataset(32));
      fb_sub->CopyFeatureMapperFrom(host_only_parent.get());
      fb_sub->CopySubrow(host_only_parent.get(), idx64.data(), 32, /*need_meta_data=*/false);
      const Falcata::CUDAColumnData* raw_fb_ptr = fb_sub->cuda_column_data();
      ASSERT_NE(raw_fb_ptr, nullptr);
      // Same-size host-only CopySubrow fallback must retire raw_fb_ptr so it stays readable on GPU.
      fb_sub->CopySubrow(host_only_parent.get(), idx64.data(), 32, /*need_meta_data=*/false);
      EXPECT_FALSE(fb_sub->has_cuda_column_data());
      EXPECT_EQ(fb_sub->num_retired_cuda_column_data(), size_t{1});
      {
        Falcata::CUDAColumnData rfb_gather(1, 0);
        rfb_gather.CopySubrow(raw_fb_ptr, view_probe.data(), 1);
        uint8_t rfb0 = 0;
        ASSERT_EQ(cudaMemcpy(&rfb0, rfb_gather.GetColumnData(0), 1, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(rfb0, host0[10]);
      }

      // Unobserved EnsureCUDAColumnData() + host-only fallback or explicit ReleaseCUDAColumnData() + ReSize()
      // must reclaim unreferenced allocations with zero additional retirement.
      std::unique_ptr<Falcata::Dataset> fb_reclaim(new Falcata::Dataset(32));
      fb_reclaim->CopyFeatureMapperFrom(host_only_parent.get());
      for (int iter = 0; iter < 3; ++iter) {
        fb_reclaim->CopySubrow(host_only_parent.get(), idx64.data(), 32, /*need_meta_data=*/false);
        fb_reclaim->EnsureCUDAColumnData();
      }
      EXPECT_EQ(fb_reclaim->num_retired_cuda_column_data(), size_t{0});
      for (int iter = 0; iter < 4; ++iter) {
        const Falcata::data_size_t sz = (iter % 2 == 0) ? 32 : 64;
        fb_reclaim->ReleaseCUDAColumnData();
        fb_reclaim->ReSize(sz);
        fb_reclaim->CopySubrow(host_only_parent.get(), idx64.data(), sz, /*need_meta_data=*/false);
        EXPECT_FALSE(fb_reclaim->has_cuda_column_data());
        ASSERT_NE(fb_reclaim->cuda_column_data(), nullptr);
        EXPECT_EQ(fb_reclaim->cuda_column_data()->num_data(), sz);
      }
      EXPECT_EQ(fb_reclaim->num_retired_cuda_column_data(), size_t{0});
    }

    // 4b-iii. Default gpu_device_id (-1) must still match normalized device ID (0) and reuse in-place.
    {
      Falcata::Config def_cfg = make_cfg("auto,pin_bins:never,zerocopy_cols:never");
      def_cfg.gpu_device_id = -1;
      Falcata::DatasetLoader def_loader(def_cfg, nullptr, 1, nullptr);
      std::unique_ptr<Falcata::Dataset> def_parent(def_loader.ConstructFromSampleData(
          val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), init_rows, init_rows));
      def_parent->PushOneRow(0, 10, std::vector<double>{40.0, 210.0});
      def_parent->FinishLoad();
      ASSERT_NE(def_parent->cuda_column_data(), nullptr);

      std::unique_ptr<Falcata::Dataset> def_sub(new Falcata::Dataset(init_rows));
      def_sub->CopyFeatureMapperFrom(def_parent.get());
      def_sub->CopySubrow(def_parent.get(), idx64.data(), init_rows, /*need_meta_data=*/false);
      const Falcata::CUDAColumnData* def_cols1 = def_sub->cuda_column_data();
      ASSERT_NE(def_cols1, nullptr);
      def_sub->ReSize(32);
      def_sub->CopySubrow(def_parent.get(), idx64.data(), 32, /*need_meta_data=*/false);
      const Falcata::CUDAColumnData* def_cols2 = def_sub->cuda_column_data();
      EXPECT_EQ(def_cols2, def_cols1);
      EXPECT_EQ(def_cols2->num_data(), 32);
    }

    // 4b-iv. Allocation-mode transition (skipped-per-column -> allocated) must retire incompatible
    //        stashed subset targets rather than reusing null dense column buffers.
    {
      Falcata::Config mode_cfg = make_cfg("auto,pin_bins:never,zerocopy_cols:never");
      Falcata::DatasetLoader mode_loader(mode_cfg, nullptr, 1, nullptr);
      std::unique_ptr<Falcata::Dataset> mode_parent(mode_loader.ConstructFromSampleData(
          val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), grown_rows, grown_rows));
      mode_parent->PushOneRow(0, 10, std::vector<double>{40.0, 210.0});
      mode_parent->FinishLoad();

      std::unique_ptr<Falcata::Dataset> mode_sub(new Falcata::Dataset(32));
      mode_sub->CopyFeatureMapperFrom(mode_parent.get());
      const Falcata::CUDAColumnData* skipped_sub_cols = nullptr;
      {
        ScopedEnvVar force_skip("FALCATA_TEST_PER_COLUMN_MAX_BYTES", "1");
        ASSERT_NE(mode_parent->cuda_column_data(), nullptr);
        EXPECT_FALSE(mode_parent->cuda_column_data()->has_original_column_view());
        mode_sub->CopySubrow(mode_parent.get(), idx64.data(), 32, /*need_meta_data=*/false);
        skipped_sub_cols = mode_sub->cuda_column_data();
        ASSERT_NE(skipped_sub_cols, nullptr);
        EXPECT_FALSE(skipped_sub_cols->has_original_column_view());
        EXPECT_EQ(skipped_sub_cols->OriginalColumnPointer(0), nullptr);
      }
      // Cap unset: shrink parent so it rematerializes with full dense per-column buffers.
      mode_parent->ReSize(init_rows);
      ASSERT_NE(mode_parent->cuda_column_data(), nullptr);
      EXPECT_TRUE(mode_parent->cuda_column_data()->has_original_column_view());

      mode_sub->ReSize(16);
      mode_sub->CopySubrow(mode_parent.get(), idx64.data(), 16, /*need_meta_data=*/false);
      const Falcata::CUDAColumnData* alloc_sub_cols = mode_sub->cuda_column_data();
      ASSERT_NE(alloc_sub_cols, nullptr);
      EXPECT_NE(alloc_sub_cols, skipped_sub_cols);
      EXPECT_TRUE(alloc_sub_cols->has_original_column_view());
      ASSERT_NE(alloc_sub_cols->OriginalColumnPointer(0), nullptr);
      uint8_t got_m0 = 0;
      ASSERT_EQ(cudaMemcpy(&got_m0, alloc_sub_cols->GetColumnData(0) + 10, 1, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(got_m0, host0[10]);
    }

    // 4c. CopySubrow -> ReSize -> AddFeaturesFrom -> CopySubrow from a wider parent must retire the
    //     old stashed CopySubrow target rather than reviving it with a stale column count.
    std::unique_ptr<Falcata::Dataset> extra_parent(grow_loader.ConstructFromSampleData(
        val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), grown_rows, grown_rows));
    extra_parent->PushOneRow(0, 10, std::vector<double>{55.0, 195.0});
    extra_parent->FinishLoad();
    ASSERT_NE(extra_parent->cuda_column_data(), nullptr);
    ds_grow->AddFeaturesFrom(extra_parent.get());
    ASSERT_NE(ds_grow->cuda_column_data(), nullptr);

    std::unique_ptr<Falcata::Dataset> sub_wide(new Falcata::Dataset(32));
    sub_wide->CopyFeatureMapperFrom(extra_parent.get());
    sub_wide->CopySubrow(extra_parent.get(), idx64.data(), 32, /*need_meta_data=*/false);
    const Falcata::CUDAColumnData* narrow_cols = sub_wide->cuda_column_data();
    ASSERT_NE(narrow_cols, nullptr);
    EXPECT_TRUE(narrow_cols->is_copy_subrow_target());
    EXPECT_EQ(narrow_cols->num_columns(), 2);
    sub_wide->ReSize(16);
    std::unique_ptr<Falcata::Dataset> extra_sub(grow_loader.ConstructFromSampleData(
        val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), 16, 16));
    extra_sub->FinishLoad();
    sub_wide->AddFeaturesFrom(extra_sub.get());
    sub_wide->CopySubrow(ds_grow.get(), idx64.data(), 16, /*need_meta_data=*/false);
    const Falcata::CUDAColumnData* wide_cols = sub_wide->cuda_column_data();
    ASSERT_NE(wide_cols, nullptr);
    EXPECT_NE(wide_cols, narrow_cols);
    EXPECT_EQ(wide_cols->num_columns(), 4);
    EXPECT_EQ(wide_cols->num_data(), 16);
  }
  // 4d. Shrinking a sparse validation CUDA Dataset with cuda_compressed_sparse_columns=true
  //     and rematerializing must truncate discarded sparse rows so dense expansion never writes out of bounds.
  {
    // Sample 20 distinct non-zero values out of 256 total samples (92% zeros, >16 bins -> 8-bit SparseBin).
    constexpr int kSpTotalSamples = 256;
    constexpr int kSpNnz = 20;
    std::vector<double> sp_vals(kSpNnz);
    std::vector<int> sp_idx(kSpNnz);
    for (int i = 0; i < kSpNnz; ++i) {
      sp_vals[i] = static_cast<double>((i + 1) * 10);
      sp_idx[i] = i + 1;
    }
    double* sp_vptrs[1] = {sp_vals.data()};
    int* sp_iptrs[1] = {sp_idx.data()};
    int sp_sizes[1] = {kSpNnz};

    Falcata::Config sp_cfg = make_cfg("auto,pin_bins:never,zerocopy_cols:never");
    sp_cfg.cuda_compressed_sparse_columns = true;
    sp_cfg.is_enable_sparse = true;
    Falcata::DatasetLoader sp_loader(sp_cfg, nullptr, 1, nullptr);
    std::unique_ptr<Falcata::Dataset> sp_parent(sp_loader.ConstructFromSampleData(
        sp_vptrs, sp_iptrs, 1, sp_sizes, static_cast<size_t>(kSpTotalSamples), 128, 128));
    sp_parent->FinishLoad();

    std::unique_ptr<Falcata::Dataset> sp_ds(new Falcata::Dataset(128));
    sp_ds->CreateValid(sp_parent.get(), /*force_dense=*/false);
    sp_ds->PushOneRow(0, 3, std::vector<double>{20.0});
    sp_ds->PushOneRow(0, 100, std::vector<double>{30.0});
    sp_ds->FinishLoad();

    uint8_t sp_bt = 0;
    bool is_sp = false;
    Falcata::BinIterator* sp_it_raw = nullptr;
    (void)sp_ds->GetColWiseData(0, -1, &sp_bt, &is_sp, &sp_it_raw);
    std::unique_ptr<Falcata::BinIterator> sp_it_before(sp_it_raw);
    ASSERT_TRUE(is_sp);
    ASSERT_NE(sp_ds->cuda_column_data(), nullptr);
    EXPECT_EQ(sp_ds->cuda_column_data()->num_data(), 128);

    // Shrink to 8 rows: row 100 must be truncated and dense 8-byte expansion must succeed cleanly.
    sp_ds->ReSize(8);
    const Falcata::CUDAColumnData* shrunk_cols = sp_ds->cuda_column_data();
    ASSERT_NE(shrunk_cols, nullptr);
    EXPECT_EQ(shrunk_cols->num_data(), 8);

    std::vector<uint8_t> got_sp(8, 0xFF);
    ASSERT_EQ(cudaMemcpy(got_sp.data(), shrunk_cols->GetColumnData(0), 8, cudaMemcpyDeviceToHost), cudaSuccess);
    sp_it_raw = nullptr;
    (void)sp_ds->GetColWiseData(0, -1, &sp_bt, &is_sp, &sp_it_raw);
    std::unique_ptr<Falcata::BinIterator> sp_it_after(sp_it_raw);
    ASSERT_NE(sp_it_after, nullptr);
    for (int r = 0; r < 8; ++r) {
      EXPECT_EQ(got_sp[r], static_cast<uint8_t>(sp_it_after->RawGet(r))) << "row=" << r;
    }
    EXPECT_NE(got_sp[3], uint8_t{0});
    EXPECT_EQ(got_sp[0], uint8_t{0});
  }
  // 5. Invalid zerocopy_cols value must be rejected.
  {
    Falcata::Config bad_cfg = make_cfg("auto,zerocopy_cols:bogus");
    EXPECT_THROW(Falcata::FalcataPlan::FromConfig(bad_cfg), std::runtime_error);
  }
}

TEST(CUDAColumnData, ThorForcedStagingMultiBatchReadback) {
  if (!Falcata::GetCUDAHardware(0).ats_bandwidth_cliff || !Falcata::CUDADeviceSharesHostMemory(0)) {
    GTEST_SKIP() << "Requires Jetson AGX Thor (ats_bandwidth_cliff) with unified_memory enabled";
  }
  // 4,194,304 rows x 17 uint8 columns = 68 MiB: crosses kThorAtsStageMinRows (4M), kThorAtsStageMinBytes (24 MiB),
  // and kBatchBytes (64 MiB), exercising single-buffer cudaHostAllocDefault staging reuse across 2 batches (64 + 4 MiB).
  constexpr Falcata::data_size_t kRows = 4194304;
  constexpr int kCols = 17;
  std::vector<std::vector<uint8_t>> host_cols(kCols, std::vector<uint8_t>(kRows, 0));
  const std::vector<Falcata::data_size_t> probe = {0, 12345, kRows / 2, kRows - 1};
  std::vector<const void*> ptrs(kCols);
  std::vector<Falcata::BinIterator*> iters(kCols, nullptr);
  std::vector<uint8_t> bit_types(kCols, 8);
  std::vector<uint32_t> max_bins(kCols, 255), zeros32(kCols, 0);
  std::vector<uint8_t> zeros8(kCols, 0);
  std::vector<int> f2c(kCols);
  for (int c = 0; c < kCols; ++c) {
    for (size_t i = 0; i < probe.size(); ++i) {
      host_cols[c][probe[i]] = static_cast<uint8_t>((c * 13 + i * 37 + 5) & 0xFF);
    }
    ptrs[c] = host_cols[c].data();
    f2c[c] = c;
  }

  Falcata::CUDAColumnData col_data(kRows, 0);
  col_data.Init(kCols, ptrs, iters, bit_types, max_bins, zeros32, zeros32, zeros32, zeros32,
                zeros8, zeros8, zeros8, zeros8, f2c, /*allow_zero_copy_host_alias=*/false);
  EXPECT_EQ(col_data.num_aliased_host_columns(), 0);

  Falcata::CUDAColumnData sub(static_cast<Falcata::data_size_t>(probe.size()), 0);
  sub.CopySubrow(&col_data, probe.data(), static_cast<Falcata::data_size_t>(probe.size()));
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  // Verify columns from BOTH batch 0 (cols 0..15) and batch 1 (col 16) read back exact bytes.
  for (int c : {0, 7, 15, 16}) {
    std::vector<uint8_t> got(probe.size(), 0);
    ASSERT_EQ(cudaMemcpy(got.data(), sub.GetColumnData(c), got.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t i = 0; i < probe.size(); ++i) {
      EXPECT_EQ(got[i], host_cols[c][probe[i]]) << "col=" << c << " probe=" << i;
    }
  }
}
