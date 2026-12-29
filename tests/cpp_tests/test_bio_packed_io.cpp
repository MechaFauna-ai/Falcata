/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>

#include <Falcata/dataset.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::atomic<uint64_t> g_tmp_seq{0};

struct TempFile {
  std::string path;
  explicit TempFile(const std::string& name) {
    std::string dir = ::testing::TempDir();
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') {
      dir.push_back('/');
    }
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    path = dir + "falcata_" + std::to_string(seq) + "_" + name;
  }
  ~TempFile() {
    std::remove(path.c_str());
  }
  void Write(const std::vector<uint8_t>& bytes) const {
    std::ofstream fout(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(fout.is_open());
    fout.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(fout.good());
  }
};

void AppendLE32(std::vector<uint8_t>* out, uint32_t v) {
  out->push_back(static_cast<uint8_t>(v & 0xffu));
  out->push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
  out->push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
  out->push_back(static_cast<uint8_t>((v >> 24) & 0xffu));
}

void AppendLE64(std::vector<uint8_t>* out, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    out->push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
  }
}

std::vector<uint8_t> BuildMode10SingleVariant(uint32_t n_samples,
                                              uint8_t vtype,
                                              const std::vector<uint8_t>& rec,
                                              uint8_t ctrl = 0x06u) {
  std::vector<uint8_t> buf = {0x6cu, 0x1bu, 0x10u};
  AppendLE32(&buf, 1u);
  AppendLE32(&buf, n_samples);
  buf.push_back(ctrl);
  const bool vtype_8bit = (ctrl & 0x0fu) >= 5u;
  const int len_bytes = vtype_8bit ? static_cast<int>((ctrl & 0x0fu) - 4u) : static_cast<int>(ctrl & 0x0fu);
  const size_t nonref_bytes = ((ctrl & 0xc0u) == 0xc0u) ? 1u : 0u;
  AppendLE64(&buf, 12u + 8u + 1u + static_cast<size_t>(len_bytes) + nonref_bytes);
  buf.push_back(vtype);
  for (int i = 0; i < len_bytes; ++i) {
    buf.push_back(static_cast<uint8_t>((rec.size() >> (8 * i)) & 0xffu));
  }
  if (nonref_bytes > 0u) {
    buf.push_back(0x00u);
  }
  buf.insert(buf.end(), rec.begin(), rec.end());
  return buf;
}

template <typename Fn>
void ExpectRuntimeErrorContains(Fn&& fn, const std::string& substr) {
  try {
    fn();
    FAIL() << "Expected std::runtime_error containing: " << substr;
  } catch (const std::runtime_error& err) {
    EXPECT_NE(std::string(err.what()).find(substr), std::string::npos)
        << "Actual message: " << err.what();
  }
}

}  // namespace

TEST(BioPackedIO, PgenMode10TruncatedHeaderRejectsFastWithoutHugeAlloc) {
  const std::vector<std::pair<uint32_t, uint32_t>> cases = {
      {0x7fffffffu, 100u},
      {100u, 0x7fffffffu},
      {1u << 30, 1u << 30},
      {0xffffffffu, 100u},
      {100u, 0xffffffffu},
  };
  for (size_t i = 0; i < cases.size(); ++i) {
    TempFile tf("pgen_trunc_" + std::to_string(i) + ".pgen");
    std::vector<uint8_t> hdr = {0x6cu, 0x1bu, 0x10u};
    AppendLE32(&hdr, cases[i].first);
    AppendLE32(&hdr, cases[i].second);
    hdr.push_back(0x06u);
    tf.Write(hdr);

    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_THROW(
        Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"),
        std::runtime_error);
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(elapsed_ms, 500);
  }
}

TEST(BioPackedIO, PgenMode10Fmt0Mode02Mode03AndBedTruncatedRejectFast) {
  // Mode 0x10 with fmt == 0 (fixed 2-bit payload).
  {
    TempFile tf("pgen_fmt0.pgen");
    std::vector<uint8_t> hdr = {0x6cu, 0x1bu, 0x10u};
    AppendLE32(&hdr, 0x7fffffffu);
    AppendLE32(&hdr, 100u);
    hdr.push_back(0x00u);
    tf.Write(hdr);
    const auto t0 = std::chrono::steady_clock::now();
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "truncated mode-0x10 payload");
    EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count(),
              500);
  }
  // Mode 0x02 truncated 3-byte file with huge caller dimensions.
  {
    TempFile tf("pgen_mode02.pgen");
    tf.Write({0x6cu, 0x1bu, 0x02u});
    ExpectRuntimeErrorContains(
        [&]() {
          Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 1000000, 1000000, "verbose=-1");
        },
        "truncated mode-0x02 payload");
  }
  // Mode 0x03 with huge header counts in 11-byte file.
  {
    TempFile tf("pgen_mode03.pgen");
    std::vector<uint8_t> hdr = {0x6cu, 0x1bu, 0x03u};
    AppendLE32(&hdr, 0x7fffffffu);
    AppendLE32(&hdr, 100u);
    tf.Write(hdr);
    const auto t0 = std::chrono::steady_clock::now();
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "truncated mode-0x03 payload");
    EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count(),
              500);
  }
  // Mode 0x10 with valid metadata header but vtype=0 and rlen=0 < col_bytes2.
  {
    TempFile tf("pgen_short_v0.pgen");
    tf.Write(BuildMode10SingleVariant(1000000000u, 0u, {}));
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "truncated 2-bit record");
  }
  // Mode 0x10 tiny 23/24-byte files with N=INT32_MAX, vt=4, and malformed/empty difflist:
  // must reject during pre-validation BEFORE allocating a 512 MiB column buffer or 8 GiB Metadata!
  for (const std::vector<uint8_t>& bad_rec : std::vector<std::vector<uint8_t>>{{}, {0x80u}}) {
    TempFile tf("pgen_huge_n_bad_difflist_" + std::to_string(bad_rec.size()) + ".pgen");
    tf.Write(BuildMode10SingleVariant(0x7fffffffu, 4u, bad_rec));
    const auto t0 = std::chrono::steady_clock::now();
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "truncated varint");
    EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count(),
              500);
  }
  // SNP-major and individual-major .bed with 3-byte file and huge counts.
  {
    TempFile tf("bed_snp_trunc.bed");
    tf.Write({0x6cu, 0x1bu, 0x01u});
    ExpectRuntimeErrorContains(
        [&]() {
          Falcata::Dataset::CreateFromPlinkBed(tf.path.c_str(), nullptr, nullptr, 1000000, 1000000, 0, 0, "verbose=-1");
        },
        "truncated bed file");
  }
  {
    TempFile tf("bed_ind_trunc.bed");
    tf.Write({0x6cu, 0x1bu, 0x00u});
    ExpectRuntimeErrorContains(
        [&]() {
          Falcata::Dataset::CreateFromPlinkBed(tf.path.c_str(), nullptr, nullptr, 1000000, 1000000, 0, 0, "verbose=-1");
        },
        "truncated individual-major bed");
  }
}

TEST(BioPackedIO, PgenDifflistMalformedVarintAndOverflowRejectedCleanly) {
  // 1. 6 continuation bytes -> would shift uint32 by 35 without 5-byte bound.
  {
    TempFile tf("pgen_varint_6b.pgen");
    tf.Write(BuildMode10SingleVariant(32u, 4u, {0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x00u}));
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "malformed varint");
  }
  // 2. 5th byte overflowing 32-bit unsigned range (upper nibble non-zero).
  {
    TempFile tf("pgen_varint_5b_ovf.pgen");
    tf.Write(BuildMode10SingleVariant(32u, 4u, {0x80u, 0x80u, 0x80u, 0x80u, 0x10u}));
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "malformed varint");
  }
  // 3. Truncated varint (continuation bit set on final byte).
  {
    TempFile tf("pgen_varint_trunc.pgen");
    tf.Write(BuildMode10SingleVariant(32u, 4u, {0x81u, 0x82u}));
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "truncated varint");
  }
  // 4. diff_cnt exceeding n_samples (with enough trailing bytes so only diff_cnt check triggers).
  {
    TempFile tf("pgen_diff_gt_n.pgen");
    std::vector<uint8_t> rec(64, 0x00u);
    rec[0] = 0x14u;  // diff_cnt = 20 > n_samples = 10
    tf.Write(BuildMode10SingleVariant(10u, 4u, rec));
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "exceeds n_samples");
  }
  // 5. Truncated group-lengths array (diff_cnt = 65 -> 2 groups, 2 sample-id bytes present, missing length byte).
  {
    TempFile tf("pgen_trunc_glen.pgen");
    tf.Write(BuildMode10SingleVariant(100u, 4u, {65u, 0u, 64u}));
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "truncated difflist group lengths");
  }
  // 6. Out-of-range sample index (sid >= n_samples).
  {
    TempFile tf("pgen_sid_oob.pgen");
    tf.Write(BuildMode10SingleVariant(10u, 4u, {1u, 15u, 0x01u}));
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "out of range");
  }
  // 7. Delta varint malformed inside sample-id delta loop.
  {
    TempFile tf("pgen_delta_varint_6b.pgen");
    tf.Write(BuildMode10SingleVariant(
        32u, 4u, {0x02u, 0x00u, 0x05u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x01u}));
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "malformed varint");
  }
}

TEST(BioPackedIO, PgenValidFormatsAndEmptyDifflistRoundTrip) {
  // 1. Mode 0x02 valid 1-variant, 8-sample file.
  {
    TempFile tf("pgen_valid_02.pgen");
    tf.Write({0x6cu, 0x1bu, 0x02u, 0x24u, 0x49u});
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 8, 1, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->num_data(), 8);
    EXPECT_EQ(ds->num_total_features(), 1);
    EXPECT_EQ(ds->num_features(), 1);
  }
  // 2. Mode 0x03 valid 1-variant, 8-sample file.
  {
    TempFile tf("pgen_valid_03.pgen");
    std::vector<uint8_t> buf = {0x6cu, 0x1bu, 0x03u};
    AppendLE32(&buf, 1u);
    AppendLE32(&buf, 8u);
    buf.push_back(0x24u);
    buf.push_back(0x49u);
    tf.Write(buf);
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->num_data(), 8);
    EXPECT_EQ(ds->num_features(), 1);
  }
  // 3. Mode 0x10 fmt == 0 (fixed 2-bit payload).
  {
    TempFile tf("pgen_valid_fmt0.pgen");
    std::vector<uint8_t> buf = {0x6cu, 0x1bu, 0x10u};
    AppendLE32(&buf, 1u);
    AppendLE32(&buf, 8u);
    buf.push_back(0x00u);
    buf.push_back(0x24u);
    buf.push_back(0x49u);
    tf.Write(buf);
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->num_data(), 8);
    EXPECT_EQ(ds->num_features(), 1);
  }
  // 4. Mode 0x10 fmt == 1 (4-bit vtype + 1-byte vlen) + nonref flags (0xC0) + vt=5 (majority 1) with 1 diff.
  {
    TempFile tf("pgen_valid_fmt1_nonref.pgen");
    // diff_cnt=1, sid=2, val=0
    tf.Write(BuildMode10SingleVariant(8u, 5u, {1u, 2u, 0x00u}, 0xc1u));
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->num_data(), 8);
    EXPECT_EQ(ds->num_features(), 1);
  }
  // 5. Valid 0-diff difflist record ({0x00}) produces a trivial constant column without retaining a bin buffer.
  {
    TempFile tf("pgen_zero_diff_difflist.pgen");
    tf.Write(BuildMode10SingleVariant(64u, 4u, {0x00u}));
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->num_data(), 64);
    EXPECT_EQ(ds->num_total_features(), 1);
    EXPECT_EQ(ds->num_features(), 0);
  }
}
