/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <Falcata/utils/zlib_codec.hpp>

namespace Falcata {
namespace ZlibCodec {
namespace {

std::vector<uint8_t> CompressVec(const std::vector<uint8_t>& input, int level) {
  size_t cap = CompressBound(input.size());
  EXPECT_GT(cap, 0u);
  std::vector<uint8_t> out(cap);
  size_t out_len = cap;
  const Status st = Compress(out.data(), &out_len, input.data(), input.size(), level);
  EXPECT_EQ(st, Status::kOk) << "level=" << level << " status=" << StatusString(st);
  EXPECT_LE(out_len, cap);
  out.resize(out_len);
  return out;
}

std::vector<uint8_t> DecompressVec(const std::vector<uint8_t>& compressed, size_t expected_len) {
  std::vector<uint8_t> out(expected_len);
  size_t out_len = expected_len;
  const Status st = Decompress(out.empty() ? nullptr : out.data(), &out_len,
                               compressed.data(), compressed.size());
  EXPECT_EQ(st, Status::kOk) << "status=" << StatusString(st);
  EXPECT_EQ(out_len, expected_len);
  out.resize(out_len);
  return out;
}

// Helper to build raw LSB-first RFC-1950 bitstreams for edge-case testing.
class TestBitStream {
 public:
  void PushByteAligned(uint8_t b) {
    FlushToByte();
    bytes_.push_back(b);
  }

  void PushBits(uint32_t v, int n) {
    bit_buf_ |= static_cast<uint64_t>(v) << bit_count_;
    bit_count_ += n;
    while (bit_count_ >= 8) {
      bytes_.push_back(static_cast<uint8_t>(bit_buf_ & 0xFFu));
      bit_buf_ >>= 8;
      bit_count_ -= 8;
    }
  }

  void FlushToByte() {
    if (bit_count_ > 0) {
      bytes_.push_back(static_cast<uint8_t>(bit_buf_ & 0xFFu));
      bit_buf_ = 0;
      bit_count_ = 0;
    }
  }

  void PushZlibHeader(uint8_t cmf = 0x78u, uint8_t flg = 0x9Cu) {
    PushByteAligned(cmf);
    PushByteAligned(flg);
  }

  void PushAdler32(uint32_t adler) {
    FlushToByte();
    bytes_.push_back(static_cast<uint8_t>((adler >> 24) & 0xFFu));
    bytes_.push_back(static_cast<uint8_t>((adler >> 16) & 0xFFu));
    bytes_.push_back(static_cast<uint8_t>((adler >> 8) & 0xFFu));
    bytes_.push_back(static_cast<uint8_t>(adler & 0xFFu));
  }

  std::vector<uint8_t> Finish() {
    FlushToByte();
    return bytes_;
  }

 private:
  std::vector<uint8_t> bytes_;
  uint64_t bit_buf_ = 0;
  int bit_count_ = 0;
};

TEST(ZlibCodec, Adler32Vectors) {
  EXPECT_EQ(Adler32(nullptr, 0), 1u);
  const std::string a = "a";
  EXPECT_EQ(Adler32(reinterpret_cast<const uint8_t*>(a.data()), a.size()), 0x00620062u);
  const std::string abc = "abc";
  EXPECT_EQ(Adler32(reinterpret_cast<const uint8_t*>(abc.data()), abc.size()), 0x024D0127u);
  const std::string wiki = "Wikipedia";
  EXPECT_EQ(Adler32(reinterpret_cast<const uint8_t*>(wiki.data()), wiki.size()), 0x11E60398u);

  // Exercise multi-chunk Adler-32 (> 5552 bytes NMAX boundary).
  std::vector<uint8_t> long_buf(20000, 0xFFu);
  uint32_t s1 = 1u;
  uint32_t s2 = 0u;
  for (uint8_t b : long_buf) {
    s1 = (s1 + b) % 65521u;
    s2 = (s2 + s1) % 65521u;
  }
  EXPECT_EQ(Adler32(long_buf.data(), long_buf.size()), (s2 << 16) | s1);
}

TEST(ZlibCodec, ReferenceVectorsFromStandardZlib) {
  // 1. Empty stored block (level 0)
  {
    const std::vector<uint8_t> z = {
        0x78, 0x01, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01};
    size_t out_len = 0;
    EXPECT_EQ(Decompress(nullptr, &out_len, z.data(), z.size()), Status::kOk);
    EXPECT_EQ(out_len, 0u);
  }
  // 2. Empty fixed Huffman block (level 6)
  {
    const std::vector<uint8_t> z = {0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01};
    size_t out_len = 0;
    EXPECT_EQ(Decompress(nullptr, &out_len, z.data(), z.size()), Status::kOk);
    EXPECT_EQ(out_len, 0u);
  }
  // 3. Stored block "Hello, Falcata!"
  {
    const std::vector<uint8_t> z = {
        0x78, 0x01, 0x01, 0x0F, 0x00, 0xF0, 0xFF, 0x48, 0x65, 0x6C, 0x6C, 0x6F, 0x2C,
        0x20, 0x46, 0x61, 0x6C, 0x63, 0x61, 0x74, 0x61, 0x21, 0x29, 0x07, 0x05, 0x0E};
    const auto out = DecompressVec(z, 15);
    EXPECT_EQ(std::string(out.begin(), out.end()), "Hello, Falcata!");
  }
  // 4. Fixed Huffman block "Hello, Falcata!"
  {
    const std::vector<uint8_t> z = {
        0x78, 0x9C, 0xF3, 0x48, 0xCD, 0xC9, 0xC9, 0xD7, 0x51, 0x70, 0x4B, 0xCC,
        0x49, 0x4E, 0x2C, 0x49, 0x54, 0x04, 0x00, 0x29, 0x07, 0x05, 0x0E};
    const auto out = DecompressVec(z, 15);
    EXPECT_EQ(std::string(out.begin(), out.end()), "Hello, Falcata!");
  }
  // 5. Dynamic Huffman block (level 9)
  {
    std::string expected;
    for (int i = 0; i < 8; ++i) {
      expected += "Falcata tree node split threshold leaf_value categorical bitset ";
    }
    expected += "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()";
    const std::vector<uint8_t> z = {
        0x78, 0xDA, 0xED, 0xCB, 0x47, 0x12, 0x82, 0x30, 0x14, 0x00, 0xD0, 0xAB, 0x7C, 0xC7, 0x32,
        0xEA, 0xCA, 0x5E, 0x76, 0x56, 0xEC, 0xBD, 0xBB, 0xD0, 0x09, 0xF0, 0x81, 0x68, 0x24, 0x98,
        0x7C, 0xB0, 0x9C, 0x5E, 0xAF, 0xE1, 0x8C, 0xFB, 0xF7, 0x0C, 0x26, 0x2C, 0x46, 0x0C, 0x48,
        0x21, 0x82, 0x2F, 0x6D, 0x04, 0x1D, 0x08, 0x4E, 0x40, 0x9E, 0x42, 0xED, 0x49, 0x61, 0x83,
        0x40, 0xE6, 0x9C, 0x23, 0x26, 0x42, 0x84, 0xAF, 0x44, 0x57, 0x2A, 0x6E, 0x31, 0x01, 0x26,
        0x27, 0x8D, 0x04, 0xC6, 0xFF, 0xFF, 0xF4, 0xCF, 0xE5, 0x0B, 0xC5, 0x52, 0xB9, 0x52, 0xAD,
        0xD5, 0x99, 0x69, 0xD9, 0xE8, 0xB8, 0x1E, 0xBF, 0x5C, 0xC5, 0xCD, 0x97, 0xC1, 0x5D, 0x69,
        0x0A, 0xA3, 0xC7, 0xF3, 0xF5, 0x6E, 0xB6, 0xDA, 0x9D, 0xAE, 0xD1, 0xEB, 0x0F, 0x86, 0xA3,
        0xF1, 0x64, 0x3A, 0x9B, 0x2F, 0x96, 0xAB, 0xF5, 0x66, 0xBB, 0xDB, 0x1F, 0x8E, 0xB1, 0x46,
        0x3C, 0x91, 0x3C, 0xA5, 0xB2, 0xE9, 0xCC, 0x07, 0xAE, 0xBC, 0xD7, 0x98};
    const auto out = DecompressVec(z, expected.size());
    EXPECT_EQ(std::string(out.begin(), out.end()), expected);
  }
  // 6. Smaller CINFO (wbits=9 -> CINFO=1 -> CMF=0x18, FLG=0x95)
  {
    std::string expected;
    for (int i = 0; i < 20; ++i) expected += "abcdefghij";
    const std::vector<uint8_t> z = {
        0x18, 0x95, 0x4B, 0x4C, 0x4A, 0x4E, 0x49, 0x4D, 0x4B, 0xCF, 0xC8,
        0xCC, 0x4A, 0x1C, 0xD2, 0x2C, 0x00, 0x1D, 0x7D, 0x4F, 0x4D};
    const auto out = DecompressVec(z, expected.size());
    EXPECT_EQ(std::string(out.begin(), out.end()), expected);
  }
  // 7. RLE max match length (300 x 'X' with length 258 match)
  {
    const std::vector<uint8_t> z = {
        0x78, 0xDA, 0x8B, 0x88, 0x18, 0x05, 0xC4, 0x02, 0x00, 0xA5, 0x00, 0x67, 0x21};
    const auto out = DecompressVec(z, 300);
    EXPECT_EQ(std::string(out.begin(), out.end()), std::string(300, 'X'));
  }
}

TEST(ZlibCodec, RoundTripAllLevelsAndShapes) {
  std::mt19937 rng(12345);
  std::vector<std::vector<uint8_t>> cases;

  // Empty
  cases.emplace_back();
  // 1-byte and tiny
  cases.push_back({0x42});
  cases.push_back({0x00, 0xFF});
  cases.push_back({0xAA, 0xAA, 0xAA});
  // Repeated / RLE (exercises max match length 258 & overlapping copy dist=1)
  cases.emplace_back(5000, 0x5Au);
  // Overlapping small-period pattern (dist=3, dist=7)
  {
    std::vector<uint8_t> pat;
    for (int i = 0; i < 3000; ++i) pat.push_back(static_cast<uint8_t>(i % 7));
    cases.push_back(std::move(pat));
  }
  // Random incompressible (both small and multi-block > 64 KiB)
  {
    std::vector<uint8_t> rnd_small(1024);
    for (auto& b : rnd_small) b = static_cast<uint8_t>(rng() & 0xFFu);
    cases.push_back(std::move(rnd_small));

    std::vector<uint8_t> rnd_large(140000);
    for (auto& b : rnd_large) b = static_cast<uint8_t>(rng() & 0xFFu);
    cases.push_back(std::move(rnd_large));
  }
  // Model-like byte-plane shuffled doubles (multi-block > 128 KiB)
  {
    constexpr size_t kDoubles = 20000;
    std::vector<double> vals(kDoubles);
    std::normal_distribution<double> dist_norm(0.0, 0.05);
    for (size_t i = 0; i < kDoubles; ++i) {
      vals[i] = dist_norm(rng);
    }
    std::vector<uint8_t> shuffled(kDoubles * sizeof(double));
    const auto* raw = reinterpret_cast<const uint8_t*>(vals.data());
    for (size_t i = 0; i < kDoubles; ++i) {
      for (size_t b = 0; b < sizeof(double); ++b) {
        shuffled[b * kDoubles + i] = raw[i * sizeof(double) + b];
      }
    }
    cases.push_back(std::move(shuffled));
  }

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& src = cases[ci];
    for (int level = 0; level <= 9; ++level) {
      const auto compressed = CompressVec(src, level);
      const auto decoded = DecompressVec(compressed, src.size());
      ASSERT_EQ(decoded, src) << "case=" << ci << " level=" << level;
    }
  }

  // Verify strong compression on structured/repeated payloads at level 6 & 9.
  const auto rle_z = CompressVec(cases[4], 6);
  EXPECT_LT(rle_z.size(), 60u);
  const auto model_z = CompressVec(cases.back(), 6);
  EXPECT_LT(model_z.size(), cases.back().size() * 9 / 10);
}

TEST(ZlibCodec, TrueMaxWindowDistance32768EncoderAndDecoder) {
  // Use random bytes for the first 32 KiB so the 256-byte tail ONLY matches at
  // exact distance 32768, proving the encoder finds and encodes dist=32768.
  std::mt19937 rng(77777);
  std::vector<uint8_t> data(32768 + 256);
  for (size_t i = 0; i < 32768; ++i) {
    data[i] = static_cast<uint8_t>(rng() & 0xFFu);
  }
  std::memcpy(data.data() + 32768, data.data(), 256);

  const auto z_prefix = CompressVec(std::vector<uint8_t>(data.begin(), data.begin() + 32768), 6);
  const auto z_full = CompressVec(data, 6);
  // A stored fallback would grow by 256 bytes; matching at exact dist=32768
  // keeps total growth well under 100 bytes even with the dynamic block header.
  EXPECT_LT(z_full.size(), z_prefix.size() + 100u);
  EXPECT_EQ(DecompressVec(z_full, data.size()), data);
}

TEST(ZlibCodec, FibonacciFrequenciesForce15BitLimitAndSlowDecodePath) {
  // Construct an input whose symbol frequencies follow a Fibonacci sequence
  // (1, 1, 2, 3, 5, ..., F_19 = 4181) across 20 symbols, which forces an
  // unconstrained Huffman tree to depth 19 (> 15), exercising both the
  // Package-Merge length-limiter and the decoder's > 9-bit slow path.
  std::vector<size_t> fib = {1, 1};
  while (fib.size() < 20) {
    fib.push_back(fib[fib.size() - 1] + fib[fib.size() - 2]);
  }
  std::vector<uint8_t> data;
  for (size_t sym = 0; sym < fib.size(); ++sym) {
    data.insert(data.end(), fib[sym], static_cast<uint8_t>(sym));
  }
  std::mt19937 rng(314159);
  std::shuffle(data.begin(), data.end(), rng);

  for (int level : {1, 4, 6, 9}) {
    const auto z = CompressVec(data, level);
    // Must compress well below raw byte length (entropy is ~1.9 bits/byte).
    EXPECT_LT(z.size(), data.size() / 2);
    EXPECT_EQ(DecompressVec(z, data.size()), data);
  }
}

TEST(ZlibCodec, CompressBoundAtExactBlockBoundaries) {
  std::mt19937 rng(999);
  const size_t sizes[] = {0, 1, 32767, 32768, 32769, 65534, 65535, 65536, 65537};
  for (size_t n : sizes) {
    std::vector<uint8_t> random_data(n);
    for (auto& b : random_data) b = static_cast<uint8_t>(rng() & 0xFFu);
    const size_t bound = CompressBound(n);
    ASSERT_GT(bound, 0u);
    for (int level : {0, 1, 6, 9}) {
      std::vector<uint8_t> out(bound);
      size_t out_len = bound;
      ASSERT_EQ(Compress(out.data(), &out_len, random_data.data(), random_data.size(), level),
                Status::kOk)
          << "n=" << n << " level=" << level;
      EXPECT_LE(out_len, bound);
      out.resize(out_len);
      EXPECT_EQ(DecompressVec(out, n), random_data);
    }
  }
}

TEST(ZlibCodec, ExactMaxDistance32768AndMaxLength258) {
  // Craft a valid fixed-Huffman stream explicitly using distance=32768 (code 29 + 8191)
  // and match length=258 (code 285).
  std::vector<uint8_t> expected(32768 + 258);
  for (size_t i = 0; i < 32768; ++i) {
    expected[i] = static_cast<uint8_t>((i * 251u + 7u) & 0xFFu);
  }
  std::memcpy(expected.data() + 32768, expected.data(), 258);

  TestBitStream bs;
  bs.PushZlibHeader(0x78u, 0x9Cu);
  // Block 1 (not final): stored 32768 bytes
  bs.PushBits(0u, 1);  // BFINAL=0
  bs.PushBits(0u, 2);  // BTYPE=00
  bs.FlushToByte();
  bs.PushByteAligned(0x00u);  // LEN = 32768 (0x8000)
  bs.PushByteAligned(0x80u);
  bs.PushByteAligned(0xFFu);  // NLEN = ~32768 (0x7FFF)
  bs.PushByteAligned(0x7Fu);
  for (size_t i = 0; i < 32768; ++i) bs.PushByteAligned(expected[i]);

  // Block 2 (final): fixed Huffman emitting length=258 (sym 285 -> 8-bit code 11000101 -> rev 10100011 = 0xA3)
  // followed by dist=32768 (sym 29 -> 5-bit code 11101 -> rev 10111 = 0x17, extra 13 bits = 8191 = 0x1FFF)
  // followed by EOB (sym 256 -> 7-bit code 0000000).
  bs.PushBits(1u, 1);        // BFINAL=1
  bs.PushBits(1u, 2);        // BTYPE=01 (fixed)
  bs.PushBits(0xA3u, 8);     // sym 285 (len 258)
  bs.PushBits(0x17u, 5);     // dist sym 29 (base 24577)
  bs.PushBits(0x1FFFu, 13);  // extra 8191 -> dist 32768
  bs.PushBits(0u, 7);        // EOB (sym 256)
  bs.PushAdler32(Adler32(expected.data(), expected.size()));

  const auto stream = bs.Finish();
  const auto decoded = DecompressVec(stream, expected.size());
  EXPECT_EQ(decoded, expected);
}

TEST(ZlibCodec, DynamicHuffmanSpecialValidAndSingleCodeDistTrees) {
  // 1. Single litlen symbol (EOB=256, len 1) + empty distance tree (hdist=1, dist_lens[0]=0).
  // CL canonical codes: sym 0 -> "0" (1b), sym 1 -> "10" (2b), sym 18 -> "11" (2b).
  {
    TestBitStream bs;
    bs.PushZlibHeader(0x78u, 0x9Cu);
    bs.PushBits(1u, 1);   // BFINAL = 1
    bs.PushBits(2u, 2);   // BTYPE = 10 (dynamic)
    bs.PushBits(0u, 5);   // HLIT = 257 (0..256)
    bs.PushBits(0u, 5);   // HDIST = 1 (0)
    bs.PushBits(14u, 4);  // HCLEN = 18 (up to kCodeLenOrder[17] == sym 1)
    for (int i = 0; i < 18; ++i) {
      uint32_t cl = 0;
      if (i == 2) cl = 2;        // sym 18
      else if (i == 3) cl = 1;   // sym 0
      else if (i == 17) cl = 2;  // sym 1
      bs.PushBits(cl, 3);
    }
    bs.PushBits(3u, 2);    // sym 18: 138 zeros
    bs.PushBits(127u, 7);
    bs.PushBits(3u, 2);    // sym 18: 118 zeros
    bs.PushBits(107u, 7);
    bs.PushBits(1u, 2);    // sym 1: EOB len=1
    bs.PushBits(0u, 1);    // sym 0: dist[0]=0
    bs.PushBits(0u, 1);    // EOB code "0"
    bs.PushAdler32(Adler32(nullptr, 0));

    const auto stream = bs.Finish();
    size_t out_len = 0;
    EXPECT_EQ(Decompress(nullptr, &out_len, stream.data(), stream.size()), Status::kOk);
    EXPECT_EQ(out_len, 0u);
  }

  // 2. Single-code distance tree (hdist=1, dist[0]=1 -> code "0" is dist=1, code "1" is invalid).
  // Litlen: sym 'A'(65) len=2, sym 256(EOB) len=2, sym 257(len=3) len=1 -> complete litlen tree!
  // Litlen canonical: sym 257 -> "0"(1b), sym 65 -> "10"(2b, rev=01), sym 256 -> "11"(2b, rev=11).
  // CL tree: sym 0 (len 2), sym 1 (len 2), sym 2 (len 2), sym 18 (len 2) -> complete 4-sym tree:
  //   sym 0 -> "00"(rev=00), sym 1 -> "01"(rev=10), sym 2 -> "10"(rev=01), sym 18 -> "11"(rev=11).
  auto build_single_dist_stream = [](uint32_t dist_bit) {
    TestBitStream bs;
    bs.PushZlibHeader(0x78u, 0x9Cu);
    bs.PushBits(1u, 1);   // BFINAL = 1
    bs.PushBits(2u, 2);   // BTYPE = 10
    bs.PushBits(1u, 5);   // HLIT = 258 (0..257)
    bs.PushBits(0u, 5);   // HDIST = 1 (0)
    bs.PushBits(14u, 4);  // HCLEN = 18
    // kCodeLenOrder: 16(0),17(1),18(2),0(3),...,2(15),14(16),1(17)
    for (int i = 0; i < 18; ++i) {
      uint32_t cl = 0;
      if (i == 2 || i == 3 || i == 15 || i == 17) cl = 2;
      bs.PushBits(cl, 3);
    }
    // 65 zeros: sym 18 ("11"=3), extra 65-11=54
    bs.PushBits(3u, 2);
    bs.PushBits(54u, 7);
    // sym 65 ('A'): len=2 -> sym 2 (rev=01=1)
    bs.PushBits(1u, 2);
    // 190 zeros (66..255): 138 + 52
    bs.PushBits(3u, 2);
    bs.PushBits(127u, 7);
    bs.PushBits(3u, 2);
    bs.PushBits(41u, 7);
    // sym 256 (EOB): len=2 -> sym 2 (rev=1)
    bs.PushBits(1u, 2);
    // sym 257 (len=3): len=1 -> sym 1 (rev=2)
    bs.PushBits(2u, 2);
    // dist[0]: len=1 -> sym 1 (rev=2)
    bs.PushBits(2u, 2);
    // Data: literal 'A' (rev=1, 2b), match len=3 (code 0, 1b), dist_bit (1b), EOB (rev=3, 2b)
    bs.PushBits(1u, 2);
    bs.PushBits(0u, 1);
    bs.PushBits(dist_bit, 1);
    bs.PushBits(3u, 2);
    const std::string want = "AAAA";
    bs.PushAdler32(Adler32(reinterpret_cast<const uint8_t*>(want.data()), want.size()));
    return bs.Finish();
  };

  {
    const auto valid_stream = build_single_dist_stream(0u);
    const auto out = DecompressVec(valid_stream, 4);
    EXPECT_EQ(std::string(out.begin(), out.end()), "AAAA");
  }
  {
    const auto invalid_stream = build_single_dist_stream(1u);
    std::vector<uint8_t> out(16);
    size_t out_len = out.size();
    EXPECT_EQ(Decompress(out.data(), &out_len, invalid_stream.data(), invalid_stream.size()),
              Status::kCorruptStream);
  }
}

TEST(ZlibCodec, RejectsCorruptHeadersAndFraming) {
  std::vector<uint8_t> buf(64);
  size_t out_len = buf.size();

  // Empty & 1-byte inputs
  EXPECT_EQ(Decompress(buf.data(), &out_len, nullptr, 0), Status::kUnexpectedEof);
  const uint8_t one_byte[1] = {0x78};
  EXPECT_EQ(Decompress(buf.data(), &out_len, one_byte, 1), Status::kUnexpectedEof);

  // Bad CM (CM != 8)
  const uint8_t bad_cm[8] = {0x77, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01};
  EXPECT_EQ(Decompress(buf.data(), &out_len, bad_cm, sizeof(bad_cm)), Status::kInvalidHeader);

  // Bad CINFO (CINFO = 8 > 7, FCHECK valid)
  uint8_t bad_cinfo[8] = {0x88, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01};
  bad_cinfo[1] = static_cast<uint8_t>(31u - ((0x88u * 256u) % 31u));
  EXPECT_EQ(Decompress(buf.data(), &out_len, bad_cinfo, sizeof(bad_cinfo)), Status::kInvalidHeader);

  // Bad FCHECK
  const uint8_t bad_fcheck[8] = {0x78, 0x9D, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01};
  EXPECT_EQ(Decompress(buf.data(), &out_len, bad_fcheck, sizeof(bad_fcheck)), Status::kInvalidHeader);

  // FDICT set (0x78 0xBB -> (0x78*256 + 0xBB) % 31 == 0, bit 5 set)
  const uint8_t fdict[12] = {0x78, 0xBB, 0x00, 0x00, 0x00, 0x01, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01};
  EXPECT_EQ(Decompress(buf.data(), &out_len, fdict, sizeof(fdict)), Status::kUnsupportedPresetDict);

  // Reserved BTYPE = 3 (binary 11)
  const uint8_t bad_btype[8] = {0x78, 0x9C, 0x07, 0x00, 0x00, 0x00, 0x00, 0x01};
  EXPECT_EQ(Decompress(buf.data(), &out_len, bad_btype, sizeof(bad_btype)), Status::kCorruptStream);

  // Stored block with bad NLEN
  const uint8_t bad_nlen[11] = {0x78, 0x01, 0x01, 0x00, 0x00, 0xFE, 0xFF, 0x00, 0x00, 0x00, 0x01};
  EXPECT_EQ(Decompress(buf.data(), &out_len, bad_nlen, sizeof(bad_nlen)), Status::kCorruptStream);

  // Bad Adler-32 checksum
  const uint8_t bad_adler[8] = {0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x02};
  EXPECT_EQ(Decompress(buf.data(), &out_len, bad_adler, sizeof(bad_adler)), Status::kChecksumMismatch);

  // Trailing garbage after valid trailer
  const uint8_t trailing[9] = {0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00};
  EXPECT_EQ(Decompress(buf.data(), &out_len, trailing, sizeof(trailing)), Status::kTrailingData);
}

TEST(ZlibCodec, RejectsTruncatedStreamsAndSmallOutputBuffers) {
  std::vector<uint8_t> payload(4096);
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<uint8_t>((i * 7u + (i / 31u)) & 0xFFu);
  }

  for (int level : {0, 1, 6, 9}) {
    const auto z = CompressVec(payload, level);
    std::vector<uint8_t> out(payload.size());
    for (size_t trunc = 0; trunc < z.size(); ++trunc) {
      size_t out_len = out.size();
      const Status st = Decompress(out.data(), &out_len, z.data(), trunc);
      EXPECT_NE(st, Status::kOk) << "level=" << level << " trunc=" << trunc;
    }

    std::vector<uint8_t> small_out(payload.size() - 1);
    size_t small_len = small_out.size();
    EXPECT_EQ(Decompress(small_out.data(), &small_len, z.data(), z.size()), Status::kBufferTooSmall);

    std::vector<uint8_t> tiny_dst(z.size() - 1);
    size_t tiny_len = tiny_dst.size();
    EXPECT_EQ(Compress(tiny_dst.data(), &tiny_len, payload.data(), payload.size(), level),
              Status::kBufferTooSmall);
  }
}

TEST(ZlibCodec, RejectsCorruptHuffmanAndDistanceStreams) {
  std::vector<uint8_t> out(1024);

  // 1. Over-subscribed code-length Huffman tree (3 symbols of length 1).
  {
    TestBitStream bs;
    bs.PushZlibHeader();
    bs.PushBits(1u, 1);  // BFINAL
    bs.PushBits(2u, 2);  // dynamic
    bs.PushBits(0u, 5);  // HLIT=257
    bs.PushBits(0u, 5);  // HDIST=1
    bs.PushBits(0u, 4);  // HCLEN=4
    bs.PushBits(1u, 3);  // len 1
    bs.PushBits(1u, 3);  // len 1
    bs.PushBits(1u, 3);  // len 1 -> over-subscribed!
    bs.PushBits(0u, 3);
    bs.PushAdler32(1u);
    const auto z = bs.Finish();
    size_t out_len = out.size();
    EXPECT_EQ(Decompress(out.data(), &out_len, z.data(), z.size()), Status::kCorruptStream);
  }

  // 2. Incomplete code-length Huffman tree (only 1 symbol of length 1).
  {
    TestBitStream bs;
    bs.PushZlibHeader();
    bs.PushBits(1u, 1);
    bs.PushBits(2u, 2);
    bs.PushBits(0u, 5);
    bs.PushBits(0u, 5);
    bs.PushBits(0u, 4);
    bs.PushBits(1u, 3);  // only 1 symbol of length 1 -> incomplete!
    bs.PushBits(0u, 3);
    bs.PushBits(0u, 3);
    bs.PushBits(0u, 3);
    bs.PushAdler32(1u);
    const auto z = bs.Finish();
    size_t out_len = out.size();
    EXPECT_EQ(Decompress(out.data(), &out_len, z.data(), z.size()), Status::kCorruptStream);
  }

  // 3. Invalid HLIT > 286 (raw_hlit = 30 -> hlit = 287).
  {
    TestBitStream bs;
    bs.PushZlibHeader();
    bs.PushBits(1u, 1);
    bs.PushBits(2u, 2);
    bs.PushBits(30u, 5);  // HLIT = 287 > 286
    bs.PushBits(0u, 5);
    bs.PushBits(0u, 4);
    bs.PushAdler32(1u);
    const auto z = bs.Finish();
    size_t out_len = out.size();
    EXPECT_EQ(Decompress(out.data(), &out_len, z.data(), z.size()), Status::kCorruptStream);
  }

  // 4. RLE symbol 16 at index 0 (no previous code length).
  {
    TestBitStream bs;
    bs.PushZlibHeader();
    bs.PushBits(1u, 1);
    bs.PushBits(2u, 2);
    bs.PushBits(0u, 5);
    bs.PushBits(0u, 5);
    bs.PushBits(0u, 4);  // HCLEN=4 -> syms 16, 17, 18, 0
    bs.PushBits(1u, 3);  // sym 16 len=1 (canonical code "1")
    bs.PushBits(0u, 3);
    bs.PushBits(0u, 3);
    bs.PushBits(1u, 3);  // sym 0 len=1 (canonical code "0") -> complete CL tree
    bs.PushBits(1u, 1);  // emit sym 16 at idx=0!
    bs.PushBits(0u, 2);
    bs.PushAdler32(1u);
    const auto z = bs.Finish();
    size_t out_len = out.size();
    EXPECT_EQ(Decompress(out.data(), &out_len, z.data(), z.size()), Status::kCorruptStream);
  }

  // 5. RLE repeat overflowing hlit + hdist (total=258, emit 138 + 138 = 276 zeros).
  {
    TestBitStream bs;
    bs.PushZlibHeader();
    bs.PushBits(1u, 1);
    bs.PushBits(2u, 2);
    bs.PushBits(0u, 5);  // HLIT=257
    bs.PushBits(0u, 5);  // HDIST=1 -> total=258
    bs.PushBits(0u, 4);  // HCLEN=4 -> syms 16, 17, 18, 0
    bs.PushBits(0u, 3);
    bs.PushBits(0u, 3);
    bs.PushBits(1u, 3);  // sym 18 len=1 (canonical code "1")
    bs.PushBits(1u, 3);  // sym 0 len=1 (canonical code "0")
    bs.PushBits(1u, 1);  // sym 18: 138 zeros
    bs.PushBits(127u, 7);
    bs.PushBits(1u, 1);  // sym 18: 138 more zeros -> 276 > 258!
    bs.PushBits(127u, 7);
    bs.PushAdler32(1u);
    const auto z = bs.Finish();
    size_t out_len = out.size();
    EXPECT_EQ(Decompress(out.data(), &out_len, z.data(), z.size()), Status::kCorruptStream);
  }

  // 6. Over-subscribed litlen tree (3 litlen symbols of length 1).
  {
    TestBitStream bs;
    bs.PushZlibHeader();
    bs.PushBits(1u, 1);
    bs.PushBits(2u, 2);
    bs.PushBits(0u, 5);   // HLIT=257
    bs.PushBits(0u, 5);   // HDIST=1
    bs.PushBits(14u, 4);  // HCLEN=18
    // CL tree: sym 0 (len 1), sym 1 (len 2), sym 18 (len 2)
    for (int i = 0; i < 18; ++i) {
      uint32_t cl = 0;
      if (i == 2) cl = 2;        // sym 18 -> "11"
      else if (i == 3) cl = 1;   // sym 0 -> "0"
      else if (i == 17) cl = 2;  // sym 1 -> "10" (rev=01=1)
      bs.PushBits(cl, 3);
    }
    // 254 zeros (138 + 116), then 3 litlen symbols of length 1 (syms 254, 255, 256 -> over-subscribed!), then dist[0]=0
    bs.PushBits(3u, 2);
    bs.PushBits(127u, 7);
    bs.PushBits(3u, 2);
    bs.PushBits(105u, 7);
    bs.PushBits(1u, 2);  // sym 254 len=1
    bs.PushBits(1u, 2);  // sym 255 len=1
    bs.PushBits(1u, 2);  // sym 256 len=1 (3 symbols of len 1!)
    bs.PushBits(0u, 1);  // dist[0] = 0
    bs.PushAdler32(1u);
    const auto z = bs.Finish();
    size_t out_len = out.size();
    EXPECT_EQ(Decompress(out.data(), &out_len, z.data(), z.size()), Status::kCorruptStream);
  }

  // 7. Over-subscribed distance tree (3 distance symbols of length 1).
  {
    TestBitStream bs;
    bs.PushZlibHeader();
    bs.PushBits(1u, 1);
    bs.PushBits(2u, 2);
    bs.PushBits(0u, 5);   // HLIT=257
    bs.PushBits(2u, 5);   // HDIST=3
    bs.PushBits(14u, 4);  // HCLEN=18
    for (int i = 0; i < 18; ++i) {
      uint32_t cl = 0;
      if (i == 2) cl = 2;        // sym 18 -> "11"
      else if (i == 3) cl = 1;   // sym 0 -> "0"
      else if (i == 17) cl = 2;  // sym 1 -> "10" (rev=1)
      bs.PushBits(cl, 3);
    }
    // Valid litlen (256 zeros + EOB len=1), then 3 dist symbols of len=1 -> over-subscribed!
    bs.PushBits(3u, 2);
    bs.PushBits(127u, 7);
    bs.PushBits(3u, 2);
    bs.PushBits(107u, 7);
    bs.PushBits(1u, 2);  // EOB len=1
    bs.PushBits(1u, 2);  // dist[0] len=1
    bs.PushBits(1u, 2);  // dist[1] len=1
    bs.PushBits(1u, 2);  // dist[2] len=1 (over-subscribed!)
    bs.PushAdler32(1u);
    const auto z = bs.Finish();
    size_t out_len = out.size();
    EXPECT_EQ(Decompress(out.data(), &out_len, z.data(), z.size()), Status::kCorruptStream);
  }

  // 8. Invalid litlen symbol 286 in fixed Huffman block (8-bit code 11000110 -> rev 01100011 = 0x63).
  {
    TestBitStream bs;
    bs.PushZlibHeader();
    bs.PushBits(1u, 1);
    bs.PushBits(1u, 2);     // fixed Huffman
    bs.PushBits(0x63u, 8);  // sym 286 (forbidden!)
    bs.PushBits(0u, 7);     // EOB
    bs.PushAdler32(1u);
    const auto z = bs.Finish();
    size_t out_len = out.size();
    EXPECT_EQ(Decompress(out.data(), &out_len, z.data(), z.size()), Status::kCorruptStream);
  }

  // 9. Invalid distance symbol 30 in fixed Huffman block (5-bit code 11110 -> rev 01111 = 0x0F).
  {
    TestBitStream bs;
    bs.PushZlibHeader();
    bs.PushBits(1u, 1);
    bs.PushBits(1u, 2);     // fixed Huffman
    bs.PushBits(0x8Eu, 8);  // literal 'A' (65)
    bs.PushBits(0x40u, 7);  // match len 3 (sym 257)
    bs.PushBits(0x0Fu, 5);  // dist sym 30 (forbidden!)
    bs.PushBits(0u, 7);
    bs.PushAdler32(1u);
    const auto z = bs.Finish();
    size_t out_len = out.size();
    EXPECT_EQ(Decompress(out.data(), &out_len, z.data(), z.size()), Status::kCorruptStream);
  }

  // 10. Distance > current output size (lookback before start of output).
  {
    TestBitStream bs;
    bs.PushZlibHeader();
    bs.PushBits(1u, 1);
    bs.PushBits(1u, 2);     // fixed Huffman
    bs.PushBits(0x40u, 7);  // len 3 (sym 257) at output pos 0!
    bs.PushBits(0u, 5);     // dist 1 (> pos 0!)
    bs.PushBits(0u, 7);
    bs.PushAdler32(1u);
    const auto z = bs.Finish();
    size_t out_len = out.size();
    EXPECT_EQ(Decompress(out.data(), &out_len, z.data(), z.size()), Status::kCorruptStream);
  }

  // 11. Distance > CINFO window size (CINFO=0 -> 256-byte window, match dist=257).
  {
    TestBitStream bs;
    // CMF = 0x08 (CM=8, CINFO=0 -> window=256), FLG = 0x1D ((0x08*256 + 0x1D) = 2077 = 67*31)
    bs.PushZlibHeader(0x08u, 0x1Du);
    bs.PushBits(0u, 1);
    bs.PushBits(0u, 2);
    bs.FlushToByte();
    bs.PushByteAligned(0x2Cu);  // LEN = 300
    bs.PushByteAligned(0x01u);
    bs.PushByteAligned(0xD3u);  // NLEN = ~300
    bs.PushByteAligned(0xFEu);
    for (int i = 0; i < 300; ++i) bs.PushByteAligned('A');
    bs.PushBits(1u, 1);
    bs.PushBits(1u, 2);
    bs.PushBits(0x40u, 7);  // len 3
    bs.PushBits(1u, 5);     // dist sym 16 (base 257)
    bs.PushBits(0u, 7);     // extra 0 -> dist 257 > 256
    bs.PushBits(0u, 7);     // EOB
    bs.PushAdler32(1u);
    const auto z = bs.Finish();
    size_t out_len = out.size();
    EXPECT_EQ(Decompress(out.data(), &out_len, z.data(), z.size()), Status::kCorruptStream);
  }
}

TEST(ZlibCodec, RandomizedCorruptStreamsNeverCrashOrExceedCap) {
  std::mt19937 rng(20261142);
  std::vector<uint8_t> seed_raw(2048);
  for (size_t i = 0; i < seed_raw.size(); ++i) {
    seed_raw[i] = static_cast<uint8_t>((i / 7u) ^ (i & 0x1Fu));
  }
  const auto seed_dyn = CompressVec(seed_raw, 6);
  const auto seed_stored = CompressVec(seed_raw, 0);

  std::vector<uint8_t> out(4096);
  for (int iter = 0; iter < 500; ++iter) {
    std::vector<uint8_t> mut = (iter % 3 == 0) ? seed_stored : seed_dyn;
    const int kind = iter % 4;
    if (kind == 0) {
      // Bit flips
      const int flips = 1 + static_cast<int>(rng() % 6u);
      for (int f = 0; f < flips; ++f) {
        mut[rng() % mut.size()] ^= static_cast<uint8_t>(1u << (rng() % 8u));
      }
    } else if (kind == 1) {
      // Random pure payload with valid zlib header
      const size_t n = rng() % 256u;
      mut.resize(2 + n);
      mut[0] = 0x78u;
      mut[1] = 0x9Cu;
      for (size_t i = 0; i < n; ++i) mut[2 + i] = static_cast<uint8_t>(rng() & 0xFFu);
    } else if (kind == 2) {
      // Random truncation
      mut.resize(rng() % mut.size());
    } else {
      // Random splice
      const size_t n = 4 + (rng() % 32u);
      if (mut.size() > n) {
        const size_t s = rng() % (mut.size() - n);
        const size_t d = rng() % (mut.size() - n);
        std::memmove(mut.data() + d, mut.data() + s, n);
      }
    }
    const size_t cap = rng() % out.size();
    size_t out_len = cap;
    const Status st = Decompress(cap > 0 ? out.data() : nullptr, &out_len, mut.data(), mut.size());
    if (st == Status::kOk) {
      EXPECT_LE(out_len, cap);
    }
  }
}

TEST(ZlibCodec, InvalidArgumentsAndCompressBoundOverflow) {
  uint8_t dummy[16] = {};
  size_t len = sizeof(dummy);
  EXPECT_EQ(Compress(dummy, nullptr, dummy, 4, 6), Status::kInvalidArgument);
  EXPECT_EQ(Compress(dummy, &len, dummy, 4, -1), Status::kInvalidArgument);
  EXPECT_EQ(Compress(dummy, &len, dummy, 4, 10), Status::kInvalidArgument);
  EXPECT_EQ(Compress(dummy, &len, nullptr, 4, 6), Status::kInvalidArgument);
  EXPECT_EQ(Compress(nullptr, &len, dummy, 4, 6), Status::kInvalidArgument);

  EXPECT_EQ(Decompress(dummy, nullptr, dummy, 8), Status::kInvalidArgument);
  EXPECT_EQ(Decompress(dummy, &len, nullptr, 8), Status::kInvalidArgument);
  EXPECT_EQ(Decompress(nullptr, &len, dummy, 8), Status::kInvalidArgument);

  EXPECT_EQ(CompressBound(std::numeric_limits<size_t>::max()), 0u);
  EXPECT_GT(CompressBound(0u), 0u);
  EXPECT_STREQ(StatusString(Status::kOk), "ok");
}

}  // namespace
}  // namespace ZlibCodec
}  // namespace Falcata
