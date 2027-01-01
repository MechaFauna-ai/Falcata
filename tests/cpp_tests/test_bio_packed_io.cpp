/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>

#include <Falcata/bin.h>
#include <Falcata/dataset.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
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
                                              uint8_t ctrl = 0x45u) {
  std::vector<uint8_t> buf = {0x6cu, 0x1bu, 0x10u};
  AppendLE32(&buf, 1u);
  AppendLE32(&buf, n_samples);
  buf.push_back(ctrl);
  const uint8_t fmt = ctrl & 0x0fu;
  const bool vtype_8bit = (fmt >= 4u);
  const int len_bytes = static_cast<int>((fmt & 3u) + 1u);
  const size_t ac_bytes = static_cast<size_t>((ctrl >> 4) & 3u);
  const size_t nonref_bytes = ((ctrl & 0xc0u) == 0xc0u) ? 1u : 0u;
  const size_t vt_bytes = 1u;
  AppendLE64(&buf, 12u + 8u + vt_bytes + static_cast<size_t>(len_bytes) + ac_bytes + nonref_bytes);
  buf.push_back(vtype_8bit ? vtype : static_cast<uint8_t>(vtype & 0x0fu));
  for (int i = 0; i < len_bytes; ++i) {
    buf.push_back(static_cast<uint8_t>((rec.size() >> (8 * i)) & 0xffu));
  }
  for (size_t i = 0; i < ac_bytes; ++i) {
    buf.push_back(0x02u);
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

std::vector<uint32_t> ReadDecodedBins(const Falcata::Dataset& ds, int inner_feat) {
  std::unique_ptr<Falcata::BinIterator> it(ds.FeatureIterator(inner_feat));
  std::vector<uint32_t> out(static_cast<size_t>(ds.num_data()));
  for (int i = 0; i < ds.num_data(); ++i) {
    out[static_cast<size_t>(i)] = it->Get(i);
  }
  return out;
}

void AppendVarint(std::vector<uint8_t>* out, uint32_t val) {
  while (true) {
    uint8_t b = static_cast<uint8_t>(val & 0x7fu);
    val >>= 7;
    if (val != 0u) {
      out->push_back(static_cast<uint8_t>(b | 0x80u));
    } else {
      out->push_back(b);
      break;
    }
  }
}

std::vector<uint8_t> BuildDifflist(uint32_t n_samples,
                                   const std::vector<uint32_t>& rows,
                                   const std::vector<uint8_t>& vals) {
  std::vector<uint8_t> out;
  const uint32_t L = static_cast<uint32_t>(rows.size());
  AppendVarint(&out, L);
  if (L == 0u) return out;
  const int sid_bytes = (n_samples < 256u) ? 1 : ((n_samples < 65536u) ? 2 : ((n_samples < 16777216u) ? 3 : 4));
  const uint32_t group_ct = (L + 63u) / 64u;
  for (uint32_t g = 0; g < group_ct; ++g) {
    const uint32_t first_sid = rows[static_cast<size_t>(g) * 64u];
    for (int b = 0; b < sid_bytes; ++b) {
      out.push_back(static_cast<uint8_t>((first_sid >> (8 * b)) & 0xffu));
    }
  }
  std::vector<std::vector<uint8_t>> deltas(group_ct);
  for (uint32_t g = 0; g < group_ct; ++g) {
    const uint32_t start = g * 64u;
    const uint32_t end = std::min<uint32_t>(L, start + 64u);
    uint32_t prev = rows[start];
    for (uint32_t k = start + 1u; k < end; ++k) {
      AppendVarint(&deltas[g], rows[k] - prev);
      prev = rows[k];
    }
  }
  for (uint32_t g = 0; g + 1u < group_ct; ++g) {
    out.push_back(static_cast<uint8_t>(deltas[g].size() - 63u));
  }
  std::vector<uint8_t> vbytes((L + 3u) / 4u, 0u);
  for (uint32_t i = 0; i < L; ++i) {
    vbytes[i >> 2] |= static_cast<uint8_t>((vals[i] & 3u) << ((i & 3u) << 1));
  }
  out.insert(out.end(), vbytes.begin(), vbytes.end());
  for (const auto& db : deltas) {
    out.insert(out.end(), db.begin(), db.end());
  }
  return out;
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
    hdr.push_back(0x45u);  // 8-bit vtype, 2-byte vlen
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
  // Mode 0x10 with fmt == 0 (4-bit vtypes, 1-byte vlens) and huge M in 12-byte file.
  {
    TempFile tf("pgen_fmt0.pgen");
    std::vector<uint8_t> hdr = {0x6cu, 0x1bu, 0x10u};
    AppendLE32(&hdr, 0x7fffffffu);
    AppendLE32(&hdr, 100u);
    hdr.push_back(0x40u);
    tf.Write(hdr);
    const auto t0 = std::chrono::steady_clock::now();
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "truncated mode-0x10 metadata");
    EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count(),
              500);
  }
  // Mode 0x02 truncated 12-byte header with huge M/N.
  {
    TempFile tf("pgen_mode02.pgen");
    std::vector<uint8_t> hdr = {0x6cu, 0x1bu, 0x02u};
    AppendLE32(&hdr, 1000000u);
    AppendLE32(&hdr, 1000000u);
    hdr.push_back(0x40u);
    tf.Write(hdr);
    ExpectRuntimeErrorContains(
        [&]() {
          Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
        },
        "truncated mode-0x02 payload");
  }
  // Mode 0x03 (fixed-width unphased dosages) is cleanly rejected as unsupported dosage mode.
  {
    TempFile tf("pgen_mode03.pgen");
    std::vector<uint8_t> hdr = {0x6cu, 0x1bu, 0x03u};
    AppendLE32(&hdr, 1u);
    AppendLE32(&hdr, 8u);
    hdr.push_back(0x40u);
    tf.Write(hdr);
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "fixed-width dosage PGEN mode 0x03 is not supported");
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
  // 5. Truncated group-lengths array (N=600 -> uint16 sample IDs, diff_cnt=65 <= 600/8=75 -> 2 groups,
  //    4 bytes for 2 uint16 first-sample-IDs present, missing 1-byte group length).
  {
    TempFile tf("pgen_trunc_glen.pgen");
    tf.Write(BuildMode10SingleVariant(600u, 4u, {65u, 0u, 0u, 64u, 0u}));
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
  // 8. Unsupported auxiliary tracks (multiallelic, phased, dosage) cleanly rejected.
  for (uint8_t bad_vt : std::vector<uint8_t>{0x08u, 0x10u, 0x40u, 0xc0u}) {
    TempFile tf("pgen_aux_vt_" + std::to_string(bad_vt) + ".pgen");
    tf.Write(BuildMode10SingleVariant(8u, bad_vt, {0x24u, 0x49u}, 0x45u));
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "unsupported auxiliary track");
  }
  // 9. Explicit caller dimension mismatch rejected instead of silently overwritten.
  {
    TempFile tf("pgen_dim_mismatch.pgen");
    std::vector<uint8_t> buf = {0x6cu, 0x1bu, 0x02u};
    AppendLE32(&buf, 1u);
    AppendLE32(&buf, 8u);
    buf.push_back(0x40u);
    buf.insert(buf.end(), {0x24u, 0x19u});
    tf.Write(buf);
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 16, 0, "verbose=-1"); },
        "sample count mismatch");
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 2, "verbose=-1"); },
        "variant count mismatch");
  }
  // 10. Trailing unconsumed bytes in mode-0x10 (including fused fmt=8) rejected.
  {
    TempFile tf("pgen_fused8_trailing.pgen");
    std::vector<uint8_t> buf = {0x6cu, 0x1bu, 0x10u};
    AppendLE32(&buf, 2u);
    AppendLE32(&buf, 8u);
    buf.push_back(0x48u);
    AppendLE64(&buf, 21ULL);
    buf.push_back(0x02u);  // only variant 1 is vt=0 (2 bytes), but 4 bytes of data follow
    buf.insert(buf.end(), {0x44u, 0x44u, 0x88u, 0x88u});
    tf.Write(buf);
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "unexpected trailing bytes");
  }
  // 11. Type-1 difflist constraints: L >= floor(N/16) rejected; common-category replacement rejected.
  {
    TempFile tf("pgen_vt1_limit.pgen");
    // N=64 -> floor(64/16)=4, nonempty difflist must have L < 4 (so L=4 must fail).
    std::vector<uint8_t> rec = {1u};  // pair {0, 1}
    rec.insert(rec.end(), 8u, 0x00u);  // ceil(64/8) = 8 bytes
    auto dl = BuildDifflist(64u, {0u, 1u, 2u, 3u}, {2u, 2u, 3u, 3u});
    rec.insert(rec.end(), dl.begin(), dl.end());
    tf.Write(BuildMode10SingleVariant(64u, 1u, rec, 0x45u));
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "exceeds PLINK 2 limit");
  }
  {
    TempFile tf("pgen_vt1_common_cat.pgen");
    // Pair {0, 1}, difflist attempts to store category 1 (forbidden!).
    std::vector<uint8_t> rec = {1u};
    rec.insert(rec.end(), 8u, 0x00u);
    auto dl = BuildDifflist(64u, {5u}, {1u});
    rec.insert(rec.end(), dl.begin(), dl.end());
    tf.Write(BuildMode10SingleVariant(64u, 1u, rec, 0x45u));
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "forbidden genotype category");
  }
  // 12. Mode-0x11 bad footer offset (< data_start, or at EOF with missing footer length varint).
  {
    TempFile tf("pgen_mode11_bad_foff_low.pgen");
    std::vector<uint8_t> buf = {0x6cu, 0x1bu, 0x11u};
    AppendLE32(&buf, 1u);
    AppendLE32(&buf, 8u);
    buf.push_back(0x40u);
    AppendLE64(&buf, 32ULL);
    buf.push_back(0x00u);  // vtype=0
    buf.push_back(0x02u);  // vlen=2
    buf.push_back(0x00u);  // hdr ext flags = 0
    buf.push_back(0x01u);  // ftr ext flags = 1
    AppendLE64(&buf, 4ULL);  // footer offset < data_start!
    buf.insert(buf.end(), {0x24u, 0x19u, 0x00u});
    tf.Write(buf);
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "invalid mode-0x11 footer offset");
  }
  {
    TempFile tf("pgen_mode11_missing_ftr_len.pgen");
    std::vector<uint8_t> buf = {0x6cu, 0x1bu, 0x11u};
    AppendLE32(&buf, 1u);
    AppendLE32(&buf, 8u);
    buf.push_back(0x40u);
    AppendLE64(&buf, 32ULL);
    buf.push_back(0x00u);  // vtype=0
    buf.push_back(0x02u);  // vlen=2
    buf.push_back(0x00u);  // hdr ext flags = 0
    buf.push_back(0x01u);  // ftr ext flags = 1
    AppendLE64(&buf, 34ULL);  // points right at EOF with 0 footer bytes!
    buf.insert(buf.end(), {0x24u, 0x19u});
    tf.Write(buf);
    ExpectRuntimeErrorContains(
        [&]() { Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1"); },
        "truncated mode-0x11 footer extension length");
  }
}

TEST(BioPackedIO, PgenValidFormatsAndSpecConformanceRoundTrip) {
  // 1. Mode 0x02 valid 1-variant, 8-sample file with full 12-byte header (and optional 0xc0 nonref byte).
  for (uint8_t ctrl : std::vector<uint8_t>{0x40u, 0xc0u}) {
    TempFile tf("pgen_valid_02_" + std::to_string(ctrl) + ".pgen");
    std::vector<uint8_t> buf = {0x6cu, 0x1bu, 0x02u};
    AppendLE32(&buf, 1u);
    AppendLE32(&buf, 8u);
    buf.push_back(ctrl);
    if ((ctrl & 0xc0u) == 0xc0u) {
      buf.push_back(0x01u);  // provisional-REF bitarray (ceil(1/8) = 1 byte)
    }
    // 8 samples: [0, 1, 2, 0, 1, 2, 1, 0] -> 0x24, 0x19
    buf.push_back(0x24u);
    buf.push_back(0x19u);
    tf.Write(buf);
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->num_data(), 8);
    EXPECT_EQ(ds->num_total_features(), 1);
    EXPECT_EQ(ds->num_features(), 1);
    EXPECT_EQ(ReadDecodedBins(*ds, 0), (std::vector<uint32_t>{0, 1, 2, 0, 1, 2, 1, 0}));
  }
  // 2. Mode 0x10 across ALL 8 standard storage formats (fmt 0..3: 4-bit vtype + 1..4B vlen;
  //    fmt 4..7: 8-bit vtype + 1..4B vlen), plus allele-count bytes (bits 4..5) and nonref flags (0xc0).
  for (uint8_t fmt = 0; fmt < 8u; ++fmt) {
    const uint8_t ctrl = static_cast<uint8_t>(0xc0u | 0x10u | fmt);  // 1B allele count + nonref + fmt
    TempFile tf("pgen_valid_fmt_" + std::to_string(fmt) + ".pgen");
    tf.Write(BuildMode10SingleVariant(8u, 0u, {0x24u, 0x19u}, ctrl));
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->num_data(), 8);
    EXPECT_EQ(ds->num_features(), 1);
  }
  // 3. Mode 0x10 fmt == 0 (4-bit vtype + 1-byte vlen) + nonref flags (0xc0) + vt=6 (majority 2) with 1 diff.
  {
    TempFile tf("pgen_valid_fmt0_nonref.pgen");
    // diff_cnt=1, sid=2 (1B since N=8<256), val=0
    tf.Write(BuildMode10SingleVariant(8u, 6u, {1u, 2u, 0x00u}, 0xc0u));
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->num_data(), 8);
    EXPECT_EQ(ds->num_features(), 1);
  }
  // 4. Mode 0x10 vt=5 (all-zero, 0-byte record) and vt=4 with 0-diff difflist ({0x00}).
  {
    TempFile tf("pgen_all_zero_vt5.pgen");
    tf.Write(BuildMode10SingleVariant(64u, 5u, {}));
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->num_data(), 64);
    EXPECT_EQ(ds->num_total_features(), 1);
    EXPECT_EQ(ds->num_features(), 0);
  }
  {
    TempFile tf("pgen_zero_diff_difflist.pgen");
    tf.Write(BuildMode10SingleVariant(64u, 4u, {0x00u}));
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->num_data(), 64);
    EXPECT_EQ(ds->num_total_features(), 1);
    EXPECT_EQ(ds->num_features(), 0);
  }
  // 5. Mode 0x10 multi-block (65538 variants across 2 interleaved 65536-variant metadata blocks, fused fmt=8).
  {
    TempFile tf("pgen_multiblock_fused8.pgen");
    const uint32_t M = 65538u;
    const uint32_t N = 8u;
    // Block 0: 65536 variants, all vt=5 (0 bytes) except variant 0 = vt=0 (2 bytes).
    // Block 1: 2 variants, both vt=0 (2 bytes each).
    std::vector<uint8_t> buf = {0x6cu, 0x1bu, 0x10u};
    AppendLE32(&buf, M);
    AppendLE32(&buf, N);
    buf.push_back(0x48u);  // fmt=8 (fused 1-bit)
    // Header size: 12 + 2*8 (block offsets) + 8192 (blk0 fused) + 1 (blk1 fused) = 8221.
    const uint64_t blk0_off = 12ULL + 16ULL + 8192ULL + 1ULL;
    const uint64_t blk1_off = blk0_off + 2ULL;
    AppendLE64(&buf, blk0_off);
    AppendLE64(&buf, blk1_off);
    // Block 0 fused bitarray: bit 0 set (variant 0 is vt=0), rest 0 (vt=5).
    std::vector<uint8_t> blk0_vt(8192, 0u);
    blk0_vt[0] = 0x01u;
    buf.insert(buf.end(), blk0_vt.begin(), blk0_vt.end());
    // Block 1 fused bitarray: bits 0 and 1 set (variants 65536 and 65537 are vt=0).
    buf.push_back(0x03u);
    // Records: 3 non-empty 2-byte records with distinct genotypes.
    // v0: [0,1,2,0,1,2,1,0], v65536: [2,0,1,2,0,1,0,2], v65537: [1,2,0,1,2,0,2,1]
    buf.insert(buf.end(), {0x24u, 0x19u, 0x92u, 0x84u, 0x49u, 0x62u});
    tf.Write(buf);
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->num_data(), 8);
    EXPECT_EQ(ds->num_total_features(), 65538);
    EXPECT_EQ(ds->num_features(), 3);
    EXPECT_EQ(ReadDecodedBins(*ds, 0), (std::vector<uint32_t>{0, 1, 2, 0, 1, 2, 1, 0}));
    EXPECT_EQ(ReadDecodedBins(*ds, 1), (std::vector<uint32_t>{2, 0, 1, 2, 0, 1, 0, 2}));
    EXPECT_EQ(ReadDecodedBins(*ds, 2), (std::vector<uint32_t>{1, 2, 0, 1, 2, 0, 2, 1}));
  }
  // 6. Mode 0x11 with ignorable header extension (writer ID) and footer extension, verifying decoded bins.
  {
    TempFile tf("pgen_mode11_ext.pgen");
    const std::vector<uint8_t> rec = {0x24u, 0x19u};
    const std::string ext_id = "falcata-test";
    const std::vector<uint8_t> footer = {0x02u, 0xABu, 0xCDu};
    // 12B hdr + 8B block_off + 1B vtype + 1B vlen + 1B hdr_ext_flag(0x02) + 1B ftr_ext_flag(0x01)
    // + 8B footer_off + 1B hdr_ext_len + ext_id.size()
    const uint64_t data_off = 12ULL + 8ULL + 1ULL + 1ULL + 1ULL + 1ULL + 8ULL + 1ULL + ext_id.size();
    const uint64_t footer_off = data_off + rec.size();
    std::vector<uint8_t> buf = {0x6cu, 0x1bu, 0x11u};
    AppendLE32(&buf, 1u);
    AppendLE32(&buf, 8u);
    buf.push_back(0x40u);  // 4-bit vtype, 1-byte vlen
    AppendLE64(&buf, data_off);
    buf.push_back(0x00u);  // vtype=0
    buf.push_back(static_cast<uint8_t>(rec.size()));
    buf.push_back(0x02u);  // header ext flag: writer ID
    buf.push_back(0x01u);  // footer ext flag: developer ext 0x01
    AppendLE64(&buf, footer_off);
    buf.push_back(static_cast<uint8_t>(ext_id.size()));
    buf.insert(buf.end(), ext_id.begin(), ext_id.end());
    buf.insert(buf.end(), rec.begin(), rec.end());
    buf.insert(buf.end(), footer.begin(), footer.end());
    tf.Write(buf);
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->num_data(), 8);
    EXPECT_EQ(ds->num_features(), 1);
    EXPECT_EQ(ReadDecodedBins(*ds, 0), (std::vector<uint32_t>{0, 1, 2, 0, 1, 2, 1, 0}));
  }
  // 7. Difflist sample-ID byte width boundary (N=255 -> 1B, N=256 -> 2B) and multi-group difflist (N=600, L=70).
  for (uint32_t n_samp : std::vector<uint32_t>{255u, 256u}) {
    TempFile tf("pgen_difflist_boundary_" + std::to_string(n_samp) + ".pgen");
    std::vector<uint32_t> rows = {0u, 17u, 128u, n_samp - 1u};
    std::vector<uint8_t> vals = {1u, 2u, 3u, 1u};
    auto rec = BuildDifflist(n_samp, rows, vals);
    tf.Write(BuildMode10SingleVariant(n_samp, 4u, rec, 0x44u));
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    auto bins = ReadDecodedBins(*ds, 0);
    std::vector<uint32_t> expected(n_samp, 0u);
    for (size_t i = 0; i < rows.size(); ++i) expected[rows[i]] = vals[i];
    EXPECT_EQ(bins, expected);
  }
  {
    // Multi-group difflist: N=600, L=70 (2 groups: 64 + 6, exercises (delta_bytes - 63) with >127 delta varints!).
    TempFile tf("pgen_difflist_multigroup.pgen");
    std::vector<uint32_t> rows;
    std::vector<uint8_t> vals;
    for (uint32_t i = 0; i < 70u; ++i) {
      rows.push_back(i * 8u + (i % 3u));
      vals.push_back(static_cast<uint8_t>((i % 3u) + 1u));  // in {1, 2, 3}, all != maj 0
    }
    auto rec = BuildDifflist(600u, rows, vals);
    tf.Write(BuildMode10SingleVariant(600u, 4u, rec, 0x45u));
    auto ds = Falcata::Dataset::CreateFromPlinkPgen(tf.path.c_str(), nullptr, nullptr, 0, 0, "verbose=-1");
    ASSERT_NE(ds, nullptr);
    auto bins = ReadDecodedBins(*ds, 0);
    std::vector<uint32_t> expected(600u, 0u);
    for (size_t i = 0; i < rows.size(); ++i) expected[rows[i]] = vals[i];
    EXPECT_EQ(bins, expected);
  }
}
