/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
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
  // (e.g. on 16 KiB-page ARM64 kernels with 32 MiB huge pages, whereas AllocatePinnedHost aligns to 2 MiB).
  cfg.cuda_plan = "auto,pin_bins:never";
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

  // Repeated non-aliased CopySubrowToDevice() calls must replace (not accumulate) device buffers.
  {
    ScopedUnifiedMemory um_off(false);
    std::unique_ptr<Falcata::Dataset> dev_target(other_loader.ConstructFromSampleData(
        val_ptrs, idx_ptrs, 2, sizes, static_cast<size_t>(kSampleN), 64, 64));
    dev_target->FinishLoad();
    dev_target->CopySubrowToDevice(other_ds.get(), all64.data(), 64, /*need_meta_data=*/false, 0);
    dev_target->CopySubrowToDevice(other_ds.get(), all64.data(), 64, /*need_meta_data=*/false, 0);
    EXPECT_EQ(dev_target->num_retired_feature_groups(), size_t{0});
    EXPECT_EQ(dev_target->num_retired_cuda_column_data(), size_t{0});
    EXPECT_NE(dev_target->cuda_column_data(), nullptr);
  }
}
