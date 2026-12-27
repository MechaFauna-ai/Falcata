/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Self-contained RFC-1950 (ZLIB) + RFC-1951 (DEFLATE / INFLATE) codec.
 */
#include <Falcata/utils/zlib_codec.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace Falcata {
namespace ZlibCodec {

namespace {

constexpr uint32_t kAdlerMod = 65521u;
constexpr size_t kAdlerNMax = 5552u;

constexpr size_t kWindowSize = 32768u;
constexpr size_t kWindowMask = kWindowSize - 1u;
constexpr size_t kMinMatch = 3u;
constexpr size_t kMaxMatch = 258u;
constexpr size_t kTooFar = 4096u;
constexpr size_t kMaxStoredBlock = 65535u;
constexpr size_t kHashBits = 15u;
constexpr size_t kHashSize = 1u << kHashBits;
constexpr size_t kHashMask = kHashSize - 1u;

constexpr size_t kSmallInputLimit = 4096u;
constexpr size_t kSmallHashBits = 10u;
constexpr size_t kSmallHashSize = 1u << kSmallHashBits;
constexpr size_t kSmallHashMask = kSmallHashSize - 1u;

constexpr int kMaxLitLenSyms = 288;
constexpr int kMaxDynLitLenSyms = 286;
constexpr int kMaxDistSyms = 32;
constexpr int kMaxValidDistSyms = 30;
constexpr int kNumCodeLenSyms = 19;
constexpr int kMaxCodeBits = 15;
constexpr int kMaxCodeLenBits = 7;

constexpr uint16_t kLenBase[29] = {
  3, 4, 5, 6, 7, 8, 9, 10,
  11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115,
  131, 163, 195, 227, 258
};

constexpr uint8_t kLenExtra[29] = {
  0, 0, 0, 0, 0, 0, 0, 0,
  1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4,
  5, 5, 5, 5, 0
};

constexpr uint16_t kDistBase[30] = {
  1, 2, 3, 4, 5, 7, 9, 13,
  17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073,
  4097, 6145, 8193, 12289, 16385, 24577
};

constexpr uint8_t kDistExtra[30] = {
  0, 0, 0, 0, 1, 1, 2, 2,
  3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10,
  11, 11, 12, 12, 13, 13
};

constexpr uint8_t kCodeLenOrder[kNumCodeLenSyms] = {
  16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
};

constexpr uint8_t kRev8[256] = {
  0x00, 0x80, 0x40, 0xC0, 0x20, 0xA0, 0x60, 0xE0, 0x10, 0x90, 0x50, 0xD0, 0x30, 0xB0, 0x70, 0xF0,
  0x08, 0x88, 0x48, 0xC8, 0x28, 0xA8, 0x68, 0xE8, 0x18, 0x98, 0x58, 0xD8, 0x38, 0xB8, 0x78, 0xF8,
  0x04, 0x84, 0x44, 0xC4, 0x24, 0xA4, 0x64, 0xE4, 0x14, 0x94, 0x54, 0xD4, 0x34, 0xB4, 0x74, 0xF4,
  0x0C, 0x8C, 0x4C, 0xCC, 0x2C, 0xAC, 0x6C, 0xEC, 0x1C, 0x9C, 0x5C, 0xDC, 0x3C, 0xBC, 0x7C, 0xFC,
  0x02, 0x82, 0x42, 0xC2, 0x22, 0xA2, 0x62, 0xE2, 0x12, 0x92, 0x52, 0xD2, 0x32, 0xB2, 0x72, 0xF2,
  0x0A, 0x8A, 0x4A, 0xCA, 0x2A, 0xAA, 0x6A, 0xEA, 0x1A, 0x9A, 0x5A, 0xDA, 0x3A, 0xBA, 0x7A, 0xFA,
  0x06, 0x86, 0x46, 0xC6, 0x26, 0xA6, 0x66, 0xE6, 0x16, 0x96, 0x56, 0xD6, 0x36, 0xB6, 0x76, 0xF6,
  0x0E, 0x8E, 0x4E, 0xCE, 0x2E, 0xAE, 0x6E, 0xEE, 0x1E, 0x9E, 0x5E, 0xDE, 0x3E, 0xBE, 0x7E, 0xFE,
  0x01, 0x81, 0x41, 0xC1, 0x21, 0xA1, 0x61, 0xE1, 0x11, 0x91, 0x51, 0xD1, 0x31, 0xB1, 0x71, 0xF1,
  0x09, 0x89, 0x49, 0xC9, 0x29, 0xA9, 0x69, 0xE9, 0x19, 0x99, 0x59, 0xD9, 0x39, 0xB9, 0x79, 0xF9,
  0x05, 0x85, 0x45, 0xC5, 0x25, 0xA5, 0x65, 0xE5, 0x15, 0x95, 0x55, 0xD5, 0x35, 0xB5, 0x75, 0xF5,
  0x0D, 0x8D, 0x4D, 0xCD, 0x2D, 0xAD, 0x6D, 0xED, 0x1D, 0x9D, 0x5D, 0xDD, 0x3D, 0xBD, 0x7D, 0xFD,
  0x03, 0x83, 0x43, 0xC3, 0x23, 0xA3, 0x63, 0xE3, 0x13, 0x93, 0x53, 0xD3, 0x33, 0xB3, 0x73, 0xF3,
  0x0B, 0x8B, 0x4B, 0xCB, 0x2B, 0xAB, 0x6B, 0xEB, 0x1B, 0x9B, 0x5B, 0xDB, 0x3B, 0xBB, 0x7B, 0xFB,
  0x07, 0x87, 0x47, 0xC7, 0x27, 0xA7, 0x67, 0xE7, 0x17, 0x97, 0x57, 0xD7, 0x37, 0xB7, 0x77, 0xF7,
  0x0F, 0x8F, 0x4F, 0xCF, 0x2F, 0xAF, 0x6F, 0xEF, 0x1F, 0x9F, 0x5F, 0xDF, 0x3F, 0xBF, 0x7F, 0xFF
};

inline uint16_t ReverseBits(uint16_t code, int bits) noexcept {
  const uint16_t rev = static_cast<uint16_t>(
      (static_cast<uint16_t>(kRev8[code & 0xFFu]) << 8) |
      static_cast<uint16_t>(kRev8[(code >> 8) & 0xFFu]));
  return static_cast<uint16_t>(rev >> (16 - bits));
}

// ============================================================================
// INFLATE (RFC-1951 decoder)
// ============================================================================

class BitReader {
 public:
  BitReader(const uint8_t* data, size_t len, size_t start_pos) noexcept
      : data_(data), len_(len), pos_(start_pos) {}

  inline void Refill() noexcept {
    while (bit_count_ <= 56 && pos_ < len_) {
      bit_buf_ |= static_cast<uint64_t>(data_[pos_++]) << bit_count_;
      bit_count_ += 8;
    }
  }

  inline uint64_t PeekRaw() const noexcept { return bit_buf_; }
  inline int BitCount() const noexcept { return bit_count_; }

  inline void DropBits(int n) noexcept {
    bit_buf_ >>= n;
    bit_count_ -= n;
  }

  inline bool ReadBits(int n, uint32_t* out) noexcept {
    if (n == 0) {
      *out = 0;
      return true;
    }
    if (bit_count_ < n) {
      Refill();
      if (bit_count_ < n) {
        return false;
      }
    }
    *out = static_cast<uint32_t>(bit_buf_ & ((uint64_t{1} << n) - 1u));
    bit_buf_ >>= n;
    bit_count_ -= n;
    return true;
  }

  // Discard remaining bits in the partially-consumed current byte and return
  // any whole prefetched bytes back to the byte stream.
  inline void AlignToByte() noexcept {
    pos_ -= static_cast<size_t>(bit_count_ >> 3);
    bit_buf_ = 0;
    bit_count_ = 0;
  }

  inline size_t RemainingBytes() const noexcept { return len_ - pos_; }

  inline bool ReadU16LE(uint16_t* out) noexcept {
    if (len_ - pos_ < 2) return false;
    *out = static_cast<uint16_t>(data_[pos_]) |
           static_cast<uint16_t>(static_cast<uint16_t>(data_[pos_ + 1]) << 8);
    pos_ += 2;
    return true;
  }

  inline bool ReadU32BE(uint32_t* out) noexcept {
    if (len_ - pos_ < 4) return false;
    *out = (static_cast<uint32_t>(data_[pos_]) << 24) |
           (static_cast<uint32_t>(data_[pos_ + 1]) << 16) |
           (static_cast<uint32_t>(data_[pos_ + 2]) << 8) |
           static_cast<uint32_t>(data_[pos_ + 3]);
    pos_ += 4;
    return true;
  }

  inline bool ReadBytes(uint8_t* dst, size_t n) noexcept {
    if (len_ - pos_ < n) return false;
    if (n > 0) {
      std::memcpy(dst, data_ + pos_, n);
      pos_ += n;
    }
    return true;
  }

 private:
  const uint8_t* data_;
  size_t len_;
  size_t pos_;
  uint64_t bit_buf_ = 0;
  int bit_count_ = 0;
};

struct HuffDecoder {
  static constexpr int kLutBits = 9;
  static constexpr int kLutSize = 1 << kLutBits;
  static constexpr uint32_t kLutMask = kLutSize - 1u;

  uint16_t lut[kLutSize];
  uint16_t count[kMaxCodeBits + 1];
  uint16_t first_code[kMaxCodeBits + 1];
  uint16_t first_sym[kMaxCodeBits + 1];
  uint16_t symbols[kMaxLitLenSyms];
  int max_bits = 0;
  bool empty = true;

  bool Build(const uint8_t* lengths, int num_syms, int max_allowed_bits,
             bool allow_empty, bool allow_single) noexcept {
    std::memset(lut, 0, sizeof(lut));
    std::memset(count, 0, sizeof(count));
    std::memset(first_code, 0, sizeof(first_code));
    std::memset(first_sym, 0, sizeof(first_sym));
    max_bits = 0;
    empty = true;

    int total_syms = 0;
    for (int s = 0; s < num_syms; ++s) {
      const int len = lengths[s];
      if (len > max_allowed_bits) return false;
      if (len > 0) {
        ++count[len];
        ++total_syms;
        if (len > max_bits) max_bits = len;
      }
    }

    if (total_syms == 0) {
      return allow_empty;
    }

    int left = 1;
    for (int b = 1; b <= max_allowed_bits; ++b) {
      left <<= 1;
      left -= static_cast<int>(count[b]);
      if (left < 0) return false;  // Over-subscribed Huffman tree.
    }
    if (left > 0) {
      // RFC-1951 permits an incomplete tree ONLY for a single symbol of length 1.
      if (!(allow_single && max_bits == 1 && count[1] == 1)) {
        return false;
      }
    }

    uint32_t code = 0;
    uint16_t sym_off = 0;
    uint16_t next_code[kMaxCodeBits + 1] = {};
    uint16_t next_sym[kMaxCodeBits + 1] = {};
    for (int b = 1; b <= max_bits; ++b) {
      first_code[b] = static_cast<uint16_t>(code);
      first_sym[b] = sym_off;
      next_code[b] = static_cast<uint16_t>(code);
      next_sym[b] = sym_off;
      code = (code + count[b]) << 1;
      sym_off = static_cast<uint16_t>(sym_off + count[b]);
    }

    for (int s = 0; s < num_syms; ++s) {
      const int len = lengths[s];
      if (len == 0) continue;
      symbols[next_sym[len]++] = static_cast<uint16_t>(s);
      const uint16_t c = next_code[len]++;
      if (len <= kLutBits) {
        const uint16_t rev = ReverseBits(c, len);
        const uint16_t entry = static_cast<uint16_t>((len << 12) | s);
        const int step = 1 << len;
        for (int idx = rev; idx < kLutSize; idx += step) {
          lut[idx] = entry;
        }
      }
    }

    empty = false;
    return true;
  }

  inline Status Decode(BitReader* br, uint16_t* out_sym) const noexcept {
    if (empty) return Status::kCorruptStream;
    br->Refill();
    const uint16_t entry = lut[br->PeekRaw() & kLutMask];
    if (entry != 0) {
      const int len = entry >> 12;
      if (br->BitCount() < len) {
        return Status::kUnexpectedEof;
      }
      br->DropBits(len);
      *out_sym = static_cast<uint16_t>(entry & 0x0FFFu);
      return Status::kOk;
    }

    // Slow path for codes > kLutBits or invalid code in single-symbol trees.
    uint32_t code = 0;
    for (int len = 1; len <= max_bits; ++len) {
      if (br->BitCount() == 0) {
        br->Refill();
        if (br->BitCount() == 0) {
          return Status::kUnexpectedEof;
        }
      }
      code = (code << 1) | static_cast<uint32_t>(br->PeekRaw() & 1u);
      br->DropBits(1);
      const uint32_t fc = first_code[len];
      const uint32_t cnt = count[len];
      if (code >= fc && (code - fc) < cnt) {
        *out_sym = symbols[first_sym[len] + (code - fc)];
        return Status::kOk;
      }
    }
    return Status::kCorruptStream;
  }
};

void BuildFixedTables(HuffDecoder* litlen_dec, HuffDecoder* dist_dec) noexcept {
  uint8_t litlen_lens[kMaxLitLenSyms];
  for (int i = 0; i <= 143; ++i) litlen_lens[i] = 8;
  for (int i = 144; i <= 255; ++i) litlen_lens[i] = 9;
  for (int i = 256; i <= 279; ++i) litlen_lens[i] = 7;
  for (int i = 280; i <= 287; ++i) litlen_lens[i] = 8;

  uint8_t dist_lens[kMaxDistSyms];
  std::memset(dist_lens, 5, sizeof(dist_lens));

  litlen_dec->Build(litlen_lens, kMaxLitLenSyms, kMaxCodeBits, false, false);
  dist_dec->Build(dist_lens, kMaxDistSyms, kMaxCodeBits, false, false);
}

Status ReadDynamicTables(BitReader* br, HuffDecoder* litlen_dec, HuffDecoder* dist_dec) noexcept {
  uint32_t raw_hlit = 0;
  uint32_t raw_hdist = 0;
  uint32_t raw_hclen = 0;
  if (!br->ReadBits(5, &raw_hlit) ||
      !br->ReadBits(5, &raw_hdist) ||
      !br->ReadBits(4, &raw_hclen)) {
    return Status::kUnexpectedEof;
  }

  const int hlit = static_cast<int>(raw_hlit) + 257;
  const int hdist = static_cast<int>(raw_hdist) + 1;
  const int hclen = static_cast<int>(raw_hclen) + 4;
  if (hlit > kMaxDynLitLenSyms || hdist > kMaxDistSyms) {
    return Status::kCorruptStream;
  }

  uint8_t cl_lens[kNumCodeLenSyms] = {};
  for (int i = 0; i < hclen; ++i) {
    uint32_t v = 0;
    if (!br->ReadBits(3, &v)) return Status::kUnexpectedEof;
    cl_lens[kCodeLenOrder[i]] = static_cast<uint8_t>(v);
  }

  HuffDecoder cl_dec;
  if (!cl_dec.Build(cl_lens, kNumCodeLenSyms, kMaxCodeLenBits, false, false)) {
    return Status::kCorruptStream;
  }

  const int total_codes = hlit + hdist;
  uint8_t combined[kMaxDynLitLenSyms + kMaxDistSyms] = {};
  int idx = 0;
  while (idx < total_codes) {
    uint16_t sym = 0;
    const Status st = cl_dec.Decode(br, &sym);
    if (st != Status::kOk) return st;

    if (sym < 16u) {
      combined[idx++] = static_cast<uint8_t>(sym);
    } else if (sym == 16u) {
      if (idx == 0) return Status::kCorruptStream;
      uint32_t extra = 0;
      if (!br->ReadBits(2, &extra)) return Status::kUnexpectedEof;
      const int repeat = static_cast<int>(extra) + 3;
      if (idx + repeat > total_codes) return Status::kCorruptStream;
      const uint8_t prev = combined[idx - 1];
      std::memset(combined + idx, prev, static_cast<size_t>(repeat));
      idx += repeat;
    } else if (sym == 17u) {
      uint32_t extra = 0;
      if (!br->ReadBits(3, &extra)) return Status::kUnexpectedEof;
      const int repeat = static_cast<int>(extra) + 3;
      if (idx + repeat > total_codes) return Status::kCorruptStream;
      std::memset(combined + idx, 0, static_cast<size_t>(repeat));
      idx += repeat;
    } else if (sym == 18u) {
      uint32_t extra = 0;
      if (!br->ReadBits(7, &extra)) return Status::kUnexpectedEof;
      const int repeat = static_cast<int>(extra) + 11;
      if (idx + repeat > total_codes) return Status::kCorruptStream;
      std::memset(combined + idx, 0, static_cast<size_t>(repeat));
      idx += repeat;
    } else {
      return Status::kCorruptStream;
    }
  }

  // End-of-block symbol (256) must be present in every dynamic literal/length table.
  if (combined[256] == 0) {
    return Status::kCorruptStream;
  }

  if (!litlen_dec->Build(combined, hlit, kMaxCodeBits, false, true)) {
    return Status::kCorruptStream;
  }
  if (!dist_dec->Build(combined + hlit, hdist, kMaxCodeBits, true, true)) {
    return Status::kCorruptStream;
  }
  return Status::kOk;
}

Status DecodeHuffmanBlock(BitReader* br,
                          const HuffDecoder& litlen_dec,
                          const HuffDecoder& dist_dec,
                          size_t max_window,
                          uint8_t* dst,
                          size_t dst_cap,
                          size_t* out_pos) noexcept {
  size_t pos = *out_pos;
  for (;;) {
    uint16_t sym = 0;
    Status st = litlen_dec.Decode(br, &sym);
    if (st != Status::kOk) return st;

    if (sym < 256u) {
      if (pos >= dst_cap) return Status::kBufferTooSmall;
      dst[pos++] = static_cast<uint8_t>(sym);
    } else if (sym == 256u) {
      *out_pos = pos;
      return Status::kOk;
    } else if (sym <= 285u) {
      const int len_idx = static_cast<int>(sym) - 257;
      uint32_t len_extra = 0;
      if (!br->ReadBits(kLenExtra[len_idx], &len_extra)) {
        return Status::kUnexpectedEof;
      }
      const size_t match_len = static_cast<size_t>(kLenBase[len_idx]) + len_extra;

      uint16_t dist_sym = 0;
      st = dist_dec.Decode(br, &dist_sym);
      if (st != Status::kOk) return st;
      if (dist_sym >= kMaxValidDistSyms) {
        return Status::kCorruptStream;
      }

      uint32_t dist_extra = 0;
      if (!br->ReadBits(kDistExtra[dist_sym], &dist_extra)) {
        return Status::kUnexpectedEof;
      }
      const size_t dist = static_cast<size_t>(kDistBase[dist_sym]) + dist_extra;
      if (dist == 0 || dist > pos || dist > max_window) {
        return Status::kCorruptStream;
      }
      if (match_len > dst_cap - pos) {
        return Status::kBufferTooSmall;
      }

      if (dist >= match_len) {
        std::memcpy(dst + pos, dst + pos - dist, match_len);
      } else if (dist == 1) {
        std::memset(dst + pos, dst[pos - 1], match_len);
      } else {
        for (size_t i = 0; i < match_len; ++i) {
          dst[pos + i] = dst[pos + i - dist];
        }
      }
      pos += match_len;
    } else {
      // Symbols 286 and 287 are forbidden in compressed data.
      return Status::kCorruptStream;
    }
  }
}

// ============================================================================
// DEFLATE (RFC-1951 encoder)
// ============================================================================

class BitWriter {
 public:
  BitWriter(uint8_t* dst, size_t cap) noexcept : dst_(dst), cap_(cap) {}

  inline void WriteBits(uint32_t bits, int count) noexcept {
    bit_buf_ |= static_cast<uint64_t>(bits) << bit_count_;
    bit_count_ += count;
    while (bit_count_ >= 8) {
      if (pos_ >= cap_) {
        overflow_ = true;
        bit_buf_ = 0;
        bit_count_ = 0;
        return;
      }
      dst_[pos_++] = static_cast<uint8_t>(bit_buf_ & 0xFFu);
      bit_buf_ >>= 8;
      bit_count_ -= 8;
    }
  }

  inline void FlushToByte() noexcept {
    if (bit_count_ > 0) {
      if (pos_ >= cap_) {
        overflow_ = true;
      } else {
        dst_[pos_++] = static_cast<uint8_t>(bit_buf_ & 0xFFu);
      }
      bit_buf_ = 0;
      bit_count_ = 0;
    }
  }

  inline void WriteByteAligned(uint8_t b) noexcept {
    if (pos_ >= cap_) {
      overflow_ = true;
      return;
    }
    dst_[pos_++] = b;
  }

  inline void WriteU16LEAligned(uint16_t v) noexcept {
    if (cap_ - pos_ < 2) {
      overflow_ = true;
      return;
    }
    dst_[pos_++] = static_cast<uint8_t>(v & 0xFFu);
    dst_[pos_++] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  }

  inline void WriteU32BEAligned(uint32_t v) noexcept {
    if (cap_ - pos_ < 4) {
      overflow_ = true;
      return;
    }
    dst_[pos_++] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    dst_[pos_++] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst_[pos_++] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst_[pos_++] = static_cast<uint8_t>(v & 0xFFu);
  }

  inline void WriteBytesAligned(const uint8_t* p, size_t n) noexcept {
    if (cap_ - pos_ < n) {
      overflow_ = true;
      return;
    }
    if (n > 0) {
      std::memcpy(dst_ + pos_, p, n);
      pos_ += n;
    }
  }

  inline int BitOffset() const noexcept { return bit_count_; }
  inline size_t BytesWritten() const noexcept { return pos_; }
  inline bool Overflow() const noexcept { return overflow_; }

 private:
  uint8_t* dst_;
  size_t cap_;
  size_t pos_ = 0;
  uint64_t bit_buf_ = 0;
  int bit_count_ = 0;
  bool overflow_ = false;
};

struct HuffEncoder {
  uint16_t code[kMaxLitLenSyms] = {};  // Bit-reversed for direct LSB-first writing.
  uint8_t len[kMaxLitLenSyms] = {};

  void BuildFromLengths(const uint8_t* lengths, int num_syms, int max_bits) noexcept {
    std::memset(code, 0, sizeof(code));
    std::memset(len, 0, sizeof(len));
    uint16_t bl_count[kMaxCodeBits + 1] = {};
    for (int s = 0; s < num_syms; ++s) {
      len[s] = lengths[s];
      if (lengths[s] > 0) ++bl_count[lengths[s]];
    }
    uint16_t next_code[kMaxCodeBits + 1] = {};
    uint32_t c = 0;
    for (int b = 1; b <= max_bits; ++b) {
      c = (c + bl_count[b - 1]) << 1;
      next_code[b] = static_cast<uint16_t>(c);
    }
    for (int s = 0; s < num_syms; ++s) {
      if (len[s] > 0) {
        code[s] = ReverseBits(next_code[len[s]]++, len[s]);
      }
    }
  }
};

struct SymFreq {
  uint32_t freq;
  int16_t sym;
};

// Exact length-limited Huffman code lengths via Package-Merge (Larmore &
// Hirschberg 1990). Invoked only when ordinary Huffman exceeds max_bits.
void BuildCodeLengthsPackageMerge(const SymFreq* active, int m,
                                  int max_bits, uint8_t* out_lens) {
  struct PMNode {
    uint64_t weight;
    int32_t left;
    int32_t right;
    int16_t sym;  // >= 0 for leaf, -1 for package
  };

  std::vector<PMNode> nodes;
  nodes.reserve(static_cast<size_t>(max_bits) * static_cast<size_t>(2 * m));
  std::vector<int32_t> prev_level;
  std::vector<int32_t> cur_level;
  prev_level.reserve(static_cast<size_t>(2 * m));
  cur_level.reserve(static_cast<size_t>(2 * m));

  for (int i = 0; i < m; ++i) {
    prev_level.push_back(static_cast<int32_t>(nodes.size()));
    nodes.push_back(PMNode{static_cast<uint64_t>(active[i].freq), -1, -1, active[i].sym});
  }

  for (int level = 1; level < max_bits; ++level) {
    cur_level.clear();
    const size_t num_pkgs = prev_level.size() / 2;
    int leaf_i = 0;
    size_t pkg_i = 0;
    while (leaf_i < m || pkg_i < num_pkgs) {
      bool take_leaf = false;
      if (pkg_i >= num_pkgs) {
        take_leaf = true;
      } else if (leaf_i < m) {
        const uint64_t pkg_w =
            nodes[static_cast<size_t>(prev_level[2 * pkg_i])].weight +
            nodes[static_cast<size_t>(prev_level[2 * pkg_i + 1])].weight;
        take_leaf = (static_cast<uint64_t>(active[leaf_i].freq) <= pkg_w);
      }

      if (take_leaf) {
        cur_level.push_back(static_cast<int32_t>(nodes.size()));
        nodes.push_back(PMNode{static_cast<uint64_t>(active[leaf_i].freq), -1, -1, active[leaf_i].sym});
        ++leaf_i;
      } else {
        const int32_t l = prev_level[2 * pkg_i];
        const int32_t r = prev_level[2 * pkg_i + 1];
        const uint64_t pkg_w =
            nodes[static_cast<size_t>(l)].weight + nodes[static_cast<size_t>(r)].weight;
        cur_level.push_back(static_cast<int32_t>(nodes.size()));
        nodes.push_back(PMNode{pkg_w, l, r, -1});
        ++pkg_i;
      }
    }
    prev_level.swap(cur_level);
  }

  const size_t take = static_cast<size_t>(2 * m - 2);
  std::vector<uint8_t> active_node(nodes.size(), 0);
  for (size_t i = 0; i < take; ++i) {
    active_node[static_cast<size_t>(prev_level[i])] = 1;
  }
  for (size_t i = nodes.size(); i-- > 0;) {
    if (active_node[i] == 0) continue;
    const PMNode& node = nodes[i];
    if (node.sym >= 0) {
      ++out_lens[node.sym];
    } else {
      active_node[static_cast<size_t>(node.left)] = 1;
      active_node[static_cast<size_t>(node.right)] = 1;
    }
  }
}

// Fast zero-allocation two-queue Huffman tree construction; falls back to
// Package-Merge only when an unconstrained tree exceeds max_bits.
void BuildLengthLimitedCodeLengths(const uint32_t* freqs, int num_syms,
                                   int max_bits, uint8_t* out_lens) {
  std::memset(out_lens, 0, static_cast<size_t>(num_syms));

  SymFreq active[kMaxLitLenSyms];
  int m = 0;
  for (int s = 0; s < num_syms; ++s) {
    if (freqs[s] > 0) {
      active[m++] = SymFreq{freqs[s], static_cast<int16_t>(s)};
    }
  }
  if (m == 0) return;
  if (m == 1) {
    out_lens[active[0].sym] = 1;
    return;
  }

  std::sort(active, active + m, [](const SymFreq& a, const SymFreq& b) {
    return (a.freq != b.freq) ? (a.freq < b.freq) : (a.sym < b.sym);
  });

  // Two-queue linear-time Huffman tree over sorted active[0..m).
  uint64_t weight[2 * kMaxLitLenSyms];
  int16_t parent[2 * kMaxLitLenSyms];
  for (int i = 0; i < m; ++i) {
    weight[i] = active[i].freq;
    parent[i] = -1;
  }

  int q1 = 0;
  int q2_head = m;
  int q2_tail = m;
  auto pop_min = [&]() noexcept -> int {
    if (q1 < m && (q2_head >= q2_tail || weight[q1] <= weight[q2_head])) {
      return q1++;
    }
    return q2_head++;
  };

  for (int step = 0; step < m - 1; ++step) {
    const int a = pop_min();
    const int b = pop_min();
    const int cur = q2_tail++;
    weight[cur] = weight[a] + weight[b];
    parent[a] = static_cast<int16_t>(cur);
    parent[b] = static_cast<int16_t>(cur);
    parent[cur] = -1;
  }

  uint16_t depth[2 * kMaxLitLenSyms];
  const int root = 2 * m - 2;
  depth[root] = 0;
  uint16_t max_depth = 0;
  for (int i = root - 1; i >= 0; --i) {
    const uint16_t d = static_cast<uint16_t>(depth[parent[i]] + 1u);
    depth[i] = d;
    if (i < m && d > max_depth) {
      max_depth = d;
    }
  }

  if (max_depth <= static_cast<uint16_t>(max_bits)) {
    for (int i = 0; i < m; ++i) {
      out_lens[active[i].sym] = static_cast<uint8_t>(depth[i]);
    }
    return;
  }

  BuildCodeLengthsPackageMerge(active, m, max_bits, out_lens);
}

inline int LengthToCode(size_t len, uint32_t* extra_val, int* extra_bits) noexcept {
  if (len == 258u) {
    *extra_val = 0;
    *extra_bits = 0;
    return 285;
  }
  for (int i = 0; i < 28; ++i) {
    const size_t next_base = kLenBase[i + 1];
    if (len < next_base) {
      *extra_val = static_cast<uint32_t>(len - kLenBase[i]);
      *extra_bits = kLenExtra[i];
      return 257 + i;
    }
  }
  *extra_val = 0;
  *extra_bits = 0;
  return 285;
}

inline int DistToCode(size_t dist, uint32_t* extra_val, int* extra_bits) noexcept {
  // Binary search across 30 entries (5 comparisons max).
  int lo = 0;
  int hi = kMaxValidDistSyms - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (dist >= kDistBase[mid]) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  *extra_val = static_cast<uint32_t>(dist - kDistBase[lo]);
  *extra_bits = kDistExtra[lo];
  return lo;
}

void EmitStoredChunks(BitWriter* bw, const uint8_t* data, size_t len, bool is_final) noexcept {
  if (len == 0) {
    bw->WriteBits(is_final ? 1u : 0u, 1);
    bw->WriteBits(0u, 2);  // BTYPE = 00 (stored)
    bw->FlushToByte();
    bw->WriteU16LEAligned(0u);
    bw->WriteU16LEAligned(0xFFFFu);
    return;
  }
  size_t off = 0;
  while (off < len) {
    const size_t chunk = std::min(len - off, kMaxStoredBlock);
    const bool last_chunk = (off + chunk == len);
    bw->WriteBits((is_final && last_chunk) ? 1u : 0u, 1);
    bw->WriteBits(0u, 2);  // BTYPE = 00 (stored)
    bw->FlushToByte();
    const uint16_t ulen = static_cast<uint16_t>(chunk);
    bw->WriteU16LEAligned(ulen);
    bw->WriteU16LEAligned(static_cast<uint16_t>(~ulen));
    bw->WriteBytesAligned(data + off, chunk);
    off += chunk;
  }
}

struct Token {
  // If dist == 0: literal byte in `lit_or_len` (0..255).
  // If dist > 0: match of length `lit_or_len` (3..258) at distance `dist` (1..32768).
  uint16_t lit_or_len;
  uint16_t dist;
};

struct RleCode {
  uint8_t sym;
  uint8_t extra_bits;
  uint8_t extra_val;
};

void EmitOptimalBlock(BitWriter* bw,
                      const uint8_t* raw_data,
                      size_t raw_len,
                      const Token* tokens,
                      size_t num_tokens,
                      bool is_final) {
  // 1. Gather symbol frequencies and extra-bit cost.
  uint32_t litlen_freq[kMaxDynLitLenSyms] = {};
  uint32_t dist_freq[kMaxValidDistSyms] = {};
  uint64_t total_extra_bits = 0;

  for (size_t ti = 0; ti < num_tokens; ++ti) {
    const Token& tok = tokens[ti];
    if (tok.dist == 0) {
      ++litlen_freq[tok.lit_or_len];
    } else {
      uint32_t le_val = 0;
      int le_bits = 0;
      const int lcode = LengthToCode(tok.lit_or_len, &le_val, &le_bits);
      ++litlen_freq[lcode];
      total_extra_bits += static_cast<uint64_t>(le_bits);

      uint32_t de_val = 0;
      int de_bits = 0;
      const int dcode = DistToCode(tok.dist, &de_val, &de_bits);
      ++dist_freq[dcode];
      total_extra_bits += static_cast<uint64_t>(de_bits);
    }
  }
  ++litlen_freq[256];  // End-of-block symbol.

  // 2. Compute exact stored block bit cost.
  const size_t num_stored_chunks =
      (raw_len == 0) ? 1u : ((raw_len + kMaxStoredBlock - 1u) / kMaxStoredBlock);
  const int bits_after_hdr = (bw->BitOffset() + 3) & 7;
  const int first_pad = (8 - bits_after_hdr) & 7;
  const uint64_t stored_bits =
      3ULL + static_cast<uint64_t>(first_pad) + 32ULL +
      static_cast<uint64_t>(num_stored_chunks - 1u) * 40ULL +
      static_cast<uint64_t>(raw_len) * 8ULL;

  // 3. Compute exact fixed Huffman bit cost.
  uint8_t fixed_ll_lens[kMaxLitLenSyms];
  for (int i = 0; i <= 143; ++i) fixed_ll_lens[i] = 8;
  for (int i = 144; i <= 255; ++i) fixed_ll_lens[i] = 9;
  for (int i = 256; i <= 279; ++i) fixed_ll_lens[i] = 7;
  for (int i = 280; i <= 287; ++i) fixed_ll_lens[i] = 8;

  uint64_t fixed_bits = 3ULL + total_extra_bits;
  for (int s = 0; s < kMaxDynLitLenSyms; ++s) {
    fixed_bits += static_cast<uint64_t>(litlen_freq[s]) * fixed_ll_lens[s];
  }
  for (int s = 0; s < kMaxValidDistSyms; ++s) {
    fixed_bits += static_cast<uint64_t>(dist_freq[s]) * 5ULL;
  }

  // 4. Build optimal dynamic Huffman tables and compute exact dynamic bit cost.
  uint8_t dyn_ll_lens[kMaxDynLitLenSyms] = {};
  uint8_t dyn_dist_lens[kMaxValidDistSyms] = {};
  BuildLengthLimitedCodeLengths(litlen_freq, kMaxDynLitLenSyms, kMaxCodeBits, dyn_ll_lens);
  BuildLengthLimitedCodeLengths(dist_freq, kMaxValidDistSyms, kMaxCodeBits, dyn_dist_lens);

  int hlit = kMaxDynLitLenSyms;
  while (hlit > 257 && dyn_ll_lens[hlit - 1] == 0) --hlit;
  int hdist = kMaxValidDistSyms;
  while (hdist > 1 && dyn_dist_lens[hdist - 1] == 0) --hdist;

  // Combine and RLE-encode litlen + dist code lengths.
  uint8_t combined[kMaxDynLitLenSyms + kMaxValidDistSyms];
  std::memcpy(combined, dyn_ll_lens, static_cast<size_t>(hlit));
  std::memcpy(combined + hlit, dyn_dist_lens, static_cast<size_t>(hdist));
  const int total_codes = hlit + hdist;

  RleCode rle[kMaxDynLitLenSyms + kMaxValidDistSyms];
  int rle_count = 0;
  uint32_t cl_freq[kNumCodeLenSyms] = {};
  uint64_t cl_extra_bits = 0;

  int ci = 0;
  while (ci < total_codes) {
    const uint8_t cur = combined[ci];
    int run = 1;
    while (ci + run < total_codes && combined[ci + run] == cur) {
      ++run;
    }
    if (cur == 0) {
      while (run >= 11) {
        const int take = std::min(run, 138);
        rle[rle_count++] = RleCode{18, 7, static_cast<uint8_t>(take - 11)};
        ++cl_freq[18];
        cl_extra_bits += 7;
        run -= take;
        ci += take;
      }
      if (run >= 3) {
        rle[rle_count++] = RleCode{17, 3, static_cast<uint8_t>(run - 3)};
        ++cl_freq[17];
        cl_extra_bits += 3;
        ci += run;
        run = 0;
      }
      while (run > 0) {
        rle[rle_count++] = RleCode{0, 0, 0};
        ++cl_freq[0];
        --run;
        ++ci;
      }
    } else {
      rle[rle_count++] = RleCode{cur, 0, 0};
      ++cl_freq[cur];
      --run;
      ++ci;
      while (run >= 3) {
        const int take = std::min(run, 6);
        rle[rle_count++] = RleCode{16, 2, static_cast<uint8_t>(take - 3)};
        ++cl_freq[16];
        cl_extra_bits += 2;
        run -= take;
        ci += take;
      }
      while (run > 0) {
        rle[rle_count++] = RleCode{cur, 0, 0};
        ++cl_freq[cur];
        --run;
        ++ci;
      }
    }
  }

  // Code-length Huffman tree MUST be complete (RFC-1951 / zlib inftrees.c).
  // If only 1 code-length symbol occurred, add a second dummy symbol so Kraft sum == 1.
  int cl_active = 0;
  int cl_only = -1;
  for (int i = 0; i < kNumCodeLenSyms; ++i) {
    if (cl_freq[i] > 0) {
      ++cl_active;
      cl_only = i;
    }
  }
  uint32_t cl_freq_for_tree[kNumCodeLenSyms];
  std::memcpy(cl_freq_for_tree, cl_freq, sizeof(cl_freq));
  if (cl_active == 1) {
    const int dummy = (cl_only == 0) ? 1 : 0;
    cl_freq_for_tree[dummy] = 1;
  }

  uint8_t cl_lens[kNumCodeLenSyms] = {};
  BuildLengthLimitedCodeLengths(cl_freq_for_tree, kNumCodeLenSyms, kMaxCodeLenBits, cl_lens);

  int hclen = kNumCodeLenSyms;
  while (hclen > 4 && cl_lens[kCodeLenOrder[hclen - 1]] == 0) --hclen;

  uint64_t dyn_bits = 3ULL + 5ULL + 5ULL + 4ULL +
                      static_cast<uint64_t>(hclen) * 3ULL +
                      cl_extra_bits + total_extra_bits;
  for (int i = 0; i < kNumCodeLenSyms; ++i) {
    dyn_bits += static_cast<uint64_t>(cl_freq[i]) * cl_lens[i];
  }
  for (int s = 0; s < kMaxDynLitLenSyms; ++s) {
    dyn_bits += static_cast<uint64_t>(litlen_freq[s]) * dyn_ll_lens[s];
  }
  for (int s = 0; s < kMaxValidDistSyms; ++s) {
    dyn_bits += static_cast<uint64_t>(dist_freq[s]) * dyn_dist_lens[s];
  }

  // 5. Emit the strictly smallest representation.
  if (stored_bits <= fixed_bits && stored_bits <= dyn_bits) {
    EmitStoredChunks(bw, raw_data, raw_len, is_final);
    return;
  }

  HuffEncoder ll_enc;
  HuffEncoder dist_enc;
  if (fixed_bits <= dyn_bits) {
    bw->WriteBits(is_final ? 1u : 0u, 1);
    bw->WriteBits(1u, 2);  // BTYPE = 01 (fixed Huffman)
    ll_enc.BuildFromLengths(fixed_ll_lens, kMaxLitLenSyms, kMaxCodeBits);
    uint8_t fixed_dist_lens[kMaxDistSyms];
    std::memset(fixed_dist_lens, 5, sizeof(fixed_dist_lens));
    dist_enc.BuildFromLengths(fixed_dist_lens, kMaxDistSyms, kMaxCodeBits);
  } else {
    bw->WriteBits(is_final ? 1u : 0u, 1);
    bw->WriteBits(2u, 2);  // BTYPE = 10 (dynamic Huffman)
    bw->WriteBits(static_cast<uint32_t>(hlit - 257), 5);
    bw->WriteBits(static_cast<uint32_t>(hdist - 1), 5);
    bw->WriteBits(static_cast<uint32_t>(hclen - 4), 4);
    for (int i = 0; i < hclen; ++i) {
      bw->WriteBits(cl_lens[kCodeLenOrder[i]], 3);
    }
    HuffEncoder cl_enc;
    cl_enc.BuildFromLengths(cl_lens, kNumCodeLenSyms, kMaxCodeLenBits);
    for (int i = 0; i < rle_count; ++i) {
      const RleCode& rc = rle[i];
      bw->WriteBits(cl_enc.code[rc.sym], cl_enc.len[rc.sym]);
      if (rc.extra_bits > 0) {
        bw->WriteBits(rc.extra_val, rc.extra_bits);
      }
    }
    ll_enc.BuildFromLengths(dyn_ll_lens, hlit, kMaxCodeBits);
    dist_enc.BuildFromLengths(dyn_dist_lens, hdist, kMaxCodeBits);
  }

  for (size_t ti = 0; ti < num_tokens; ++ti) {
    const Token& tok = tokens[ti];
    if (tok.dist == 0) {
      bw->WriteBits(ll_enc.code[tok.lit_or_len], ll_enc.len[tok.lit_or_len]);
    } else {
      uint32_t le_val = 0;
      int le_bits = 0;
      const int lcode = LengthToCode(tok.lit_or_len, &le_val, &le_bits);
      bw->WriteBits(ll_enc.code[lcode], ll_enc.len[lcode]);
      if (le_bits > 0) bw->WriteBits(le_val, le_bits);

      uint32_t de_val = 0;
      int de_bits = 0;
      const int dcode = DistToCode(tok.dist, &de_val, &de_bits);
      bw->WriteBits(dist_enc.code[dcode], dist_enc.len[dcode]);
      if (de_bits > 0) bw->WriteBits(de_val, de_bits);
    }
  }
  bw->WriteBits(ll_enc.code[256], ll_enc.len[256]);
}

struct LevelConfig {
  int max_chain;
  int good_len;
  int nice_len;
  int max_lazy;
  int max_insert_len;
};

constexpr LevelConfig kLevelConfigs[10] = {
  {0, 0, 0, 0, 0},           // 0: stored
  {4, 4, 8, 0, 16},          // 1: fastest greedy
  {8, 4, 16, 0, 32},         // 2: fast greedy
  {16, 4, 32, 0, 64},        // 3: greedy
  {16, 4, 32, 4, 258},       // 4: lazy
  {32, 8, 64, 16, 258},      // 5: lazy
  {64, 8, 128, 32, 258},     // 6: default
  {128, 8, 128, 64, 258},    // 7: high
  {256, 32, 258, 128, 258},  // 8: higher
  {512, 32, 258, 258, 258}   // 9: best
};

template <size_t kHBits, size_t kHMask>
inline uint32_t Hash3(const uint8_t* p) noexcept {
  const uint32_t v = (static_cast<uint32_t>(p[0]) << 16) |
                     (static_cast<uint32_t>(p[1]) << 8) |
                     static_cast<uint32_t>(p[2]);
  return ((v * 0x1E35A7BDu) >> (32u - kHBits)) & kHMask;
}

// Stack-allocated fast path for small inputs (<= 4096 bytes): avoids allocating
// or zeroing the 32 KiB window hash tables for small FALB / FENC sections.
void CompressSmallInput(BitWriter* bw,
                        const uint8_t* src,
                        size_t src_len,
                        int level) {
  const LevelConfig& cfg = kLevelConfigs[level];
  uint16_t head[kSmallHashSize] = {};  // 1-based position (0 = empty)
  uint16_t prev_dist[kSmallInputLimit];
  Token tokens[kSmallInputLimit];
  size_t num_tokens = 0;

  auto insert_hash = [&](size_t pos) noexcept {
    const uint32_t h = Hash3<kSmallHashBits, kSmallHashMask>(src + pos);
    const uint16_t old = head[h];
    head[h] = static_cast<uint16_t>(pos + 1u);
    prev_dist[pos] = (old != 0u) ? static_cast<uint16_t>(pos + 1u - old) : 0u;
  };

  auto find_match = [&](size_t pos, size_t prev_len, size_t* out_len, size_t* out_dist) noexcept {
    *out_len = 0;
    *out_dist = 0;
    if (pos + kMinMatch > src_len) return;
    const size_t max_len = std::min(kMaxMatch, src_len - pos);
    size_t best_len = std::max(prev_len, kMinMatch - 1u);
    if (best_len >= max_len) return;

    int chain_limit = cfg.max_chain;
    if (prev_len >= static_cast<size_t>(cfg.good_len)) {
      chain_limit >>= 2;
      if (chain_limit < 1) chain_limit = 1;
    }
    const size_t nice_len = std::min(max_len, static_cast<size_t>(cfg.nice_len));

    const uint32_t h = Hash3<kSmallHashBits, kSmallHashMask>(src + pos);
    uint16_t cand_plus1 = head[h];
    const uint8_t* cur = src + pos;
    const uint8_t b0 = cur[0];
    const uint8_t b1 = cur[1];

    while (cand_plus1 != 0u && chain_limit-- > 0) {
      const size_t cand = static_cast<size_t>(cand_plus1) - 1u;
      if (cand >= pos) break;
      const size_t dist = pos - cand;
      const uint8_t* match = src + cand;
      if (match[best_len] == cur[best_len] && match[0] == b0 && match[1] == b1) {
        size_t len = 2;
        while (len < max_len && match[len] == cur[len]) {
          ++len;
        }
        if (len > best_len) {
          best_len = len;
          *out_len = len;
          *out_dist = dist;
          if (best_len >= nice_len) break;
        }
      }
      const uint16_t step = prev_dist[cand];
      if (step == 0u || cand < step) break;
      cand_plus1 = static_cast<uint16_t>(cand_plus1 - step);
    }
  };

  size_t pos = 0;
  while (pos < src_len) {
    size_t match_len = 0;
    size_t match_dist = 0;
    if (pos + kMinMatch <= src_len) {
      find_match(pos, 0, &match_len, &match_dist);
      insert_hash(pos);
    }

    if (match_len >= kMinMatch &&
        match_len < static_cast<size_t>(cfg.max_lazy) &&
        pos + 1u + kMinMatch <= src_len) {
      size_t next_len = 0;
      size_t next_dist = 0;
      find_match(pos + 1u, match_len, &next_len, &next_dist);
      if (next_len > match_len) {
        tokens[num_tokens++] = Token{static_cast<uint16_t>(src[pos]), 0u};
        ++pos;
        continue;
      }
    }

    if (match_len >= kMinMatch) {
      tokens[num_tokens++] = Token{static_cast<uint16_t>(match_len),
                                   static_cast<uint16_t>(match_dist)};
      const size_t end_pos = pos + match_len;
      if (match_len <= static_cast<size_t>(cfg.max_insert_len)) {
        for (size_t p = pos + 1u; p < end_pos && p + kMinMatch <= src_len; ++p) {
          insert_hash(p);
        }
      }
      pos = end_pos;
    } else {
      tokens[num_tokens++] = Token{static_cast<uint16_t>(src[pos]), 0u};
      ++pos;
    }
  }

  EmitOptimalBlock(bw, src, src_len, tokens, num_tokens, true);
}

struct DeflateState {
  // Only `head` needs zero-initialization; `prev_dist[pos & kWindowMask]` is
  // always written by InsertHash before `pos` can appear in any chain.
  size_t head[kHashSize];
  uint16_t prev_dist[kWindowSize];
  std::vector<Token> tokens;

  DeflateState() { std::memset(head, 0, sizeof(head)); }
};

inline void InsertHash(DeflateState* st, const uint8_t* src, size_t pos) noexcept {
  const uint32_t h = Hash3<kHashBits, kHashMask>(src + pos);
  const size_t old = st->head[h];
  st->head[h] = pos + 1u;
  if (old != 0 && (pos + 1u - old) <= kWindowSize) {
    st->prev_dist[pos & kWindowMask] = static_cast<uint16_t>(pos + 1u - old);
  } else {
    st->prev_dist[pos & kWindowMask] = 0u;
  }
}

inline void FindBestMatch(const DeflateState& st,
                          const uint8_t* src,
                          size_t src_len,
                          size_t pos,
                          size_t prev_len,
                          const LevelConfig& cfg,
                          size_t* out_len,
                          size_t* out_dist) noexcept {
  *out_len = 0;
  *out_dist = 0;
  if (pos + kMinMatch > src_len) return;

  const size_t max_len = std::min(kMaxMatch, src_len - pos);
  size_t best_len = std::max(prev_len, kMinMatch - 1u);
  if (best_len >= max_len) return;

  int chain_limit = cfg.max_chain;
  if (prev_len >= static_cast<size_t>(cfg.good_len)) {
    chain_limit >>= 2;
    if (chain_limit < 1) chain_limit = 1;
  }
  const size_t nice_len = std::min(max_len, static_cast<size_t>(cfg.nice_len));

  const uint32_t h = Hash3<kHashBits, kHashMask>(src + pos);
  size_t cand_plus1 = st.head[h];
  const uint8_t* cur = src + pos;
  const uint8_t b0 = cur[0];
  const uint8_t b1 = cur[1];

  while (cand_plus1 != 0 && chain_limit-- > 0) {
    const size_t cand = cand_plus1 - 1u;
    if (cand >= pos) break;
    const size_t dist = pos - cand;
    if (dist > kWindowSize) break;

    const uint8_t* match = src + cand;
    if (match[best_len] == cur[best_len] && match[0] == b0 && match[1] == b1) {
      size_t len = 2;
      while (len < max_len && match[len] == cur[len]) {
        ++len;
      }
      if (len > best_len) {
        best_len = len;
        *out_len = len;
        *out_dist = dist;
        if (best_len >= nice_len) break;
      }
    }

    if (dist == kWindowSize) break;
    const uint16_t step = st.prev_dist[cand & kWindowMask];
    if (step == 0 || cand < step) break;
    cand_plus1 -= step;
  }
}

void WriteZlibHeader(BitWriter* bw, int level) noexcept {
  // CM = 8 (deflate), CINFO = 7 (32 KiB window) -> CMF = 0x78.
  const uint8_t cmf = 0x78u;
  uint8_t flevel = 2u;
  if (level <= 1) {
    flevel = 0u;
  } else if (level <= 5) {
    flevel = 1u;
  } else if (level == 6) {
    flevel = 2u;
  } else {
    flevel = 3u;
  }
  uint8_t flg = static_cast<uint8_t>(flevel << 6);
  const uint16_t hdr = static_cast<uint16_t>((static_cast<uint16_t>(cmf) << 8) | flg);
  const uint16_t rem = hdr % 31u;
  if (rem != 0) {
    flg = static_cast<uint8_t>(flg + (31u - rem));
  }
  bw->WriteByteAligned(cmf);
  bw->WriteByteAligned(flg);
}

}  // namespace

const char* StatusString(Status status) noexcept {
  switch (status) {
    case Status::kOk:
      return "ok";
    case Status::kInvalidArgument:
      return "invalid argument";
    case Status::kBufferTooSmall:
      return "output buffer too small";
    case Status::kInvalidHeader:
      return "invalid zlib header";
    case Status::kUnsupportedPresetDict:
      return "unsupported preset dictionary (FDICT)";
    case Status::kCorruptStream:
      return "corrupt deflate stream";
    case Status::kUnexpectedEof:
      return "unexpected end of input";
    case Status::kChecksumMismatch:
      return "adler-32 checksum mismatch";
    case Status::kTrailingData:
      return "trailing data after zlib trailer";
    case Status::kOutOfMemory:
      return "out of memory";
    default:
      return "unknown error";
  }
}

uint32_t Adler32(const uint8_t* data, size_t len) noexcept {
  uint32_t s1 = 1u;
  uint32_t s2 = 0u;
  size_t pos = 0;
  while (pos < len) {
    const size_t chunk = std::min(len - pos, kAdlerNMax);
    const size_t end = pos + chunk;
    for (; pos < end; ++pos) {
      s1 += data[pos];
      s2 += s1;
    }
    s1 %= kAdlerMod;
    s2 %= kAdlerMod;
  }
  return (s2 << 16) | s1;
}

size_t CompressBound(size_t src_len) noexcept {
  // Worst case: stored blocks (each non-final LZ77 block covers >= 32768 raw
  // bytes and can emit at most ceil(raw/65535)*5 + 1 overhead bytes, plus 16
  // bytes for zlib header, Adler-32 trailer, and final block overhead).
  const size_t blocks = (src_len / 32768u) + 1u;
  constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
  if (blocks > (kMaxSize - 16u) / 6u) return 0u;
  const size_t overhead = blocks * 6u + 16u;
  if (src_len > kMaxSize - overhead) return 0u;
  return src_len + overhead;
}

Status Compress(uint8_t* dst, size_t* dst_len,
                const uint8_t* src, size_t src_len,
                int level) noexcept {
  if (dst_len == nullptr) return Status::kInvalidArgument;
  if (level < 0 || level > 9) return Status::kInvalidArgument;
  if (src == nullptr && src_len > 0) return Status::kInvalidArgument;
  if (dst == nullptr && *dst_len > 0) return Status::kInvalidArgument;

  BitWriter bw(dst, *dst_len);
  WriteZlibHeader(&bw, level);
  const uint32_t adler = Adler32(src, src_len);

  if (level == 0 || src_len == 0) {
    EmitStoredChunks(&bw, src, src_len, true);
    bw.FlushToByte();
    bw.WriteU32BEAligned(adler);
    if (bw.Overflow()) return Status::kBufferTooSmall;
    *dst_len = bw.BytesWritten();
    return Status::kOk;
  }

  try {
    if (src_len <= kSmallInputLimit) {
      CompressSmallInput(&bw, src, src_len, level);
      bw.FlushToByte();
      bw.WriteU32BEAligned(adler);
      if (bw.Overflow()) return Status::kBufferTooSmall;
      *dst_len = bw.BytesWritten();
      return Status::kOk;
    }

    constexpr size_t kBlockTokenLimit = 32768u;
    const LevelConfig& cfg = kLevelConfigs[level];
    const bool drop_too_far = (level >= 4);
    auto st = std::make_unique<DeflateState>();
    st->tokens.reserve(kBlockTokenLimit);

    size_t pos = 0;
    size_t block_start = 0;
    while (pos < src_len) {
      size_t match_len = 0;
      size_t match_dist = 0;
      if (pos + kMinMatch <= src_len) {
        FindBestMatch(*st, src, src_len, pos, 0, cfg, &match_len, &match_dist);
        InsertHash(st.get(), src, pos);
        if (drop_too_far && match_len == kMinMatch && match_dist > kTooFar) {
          match_len = 0;
          match_dist = 0;
        }
      }

      // Lazy matching (levels 4..9): check if pos + 1 yields a better match.
      if (match_len >= kMinMatch &&
          match_len < static_cast<size_t>(cfg.max_lazy) &&
          pos + 1u + kMinMatch <= src_len) {
        size_t next_len = 0;
        size_t next_dist = 0;
        FindBestMatch(*st, src, src_len, pos + 1u, match_len, cfg, &next_len, &next_dist);
        if (next_len > match_len) {
          st->tokens.push_back(Token{static_cast<uint16_t>(src[pos]), 0u});
          ++pos;
          if (st->tokens.size() >= kBlockTokenLimit) {
            const bool is_final = (pos == src_len);
            EmitOptimalBlock(&bw, src + block_start, pos - block_start,
                             st->tokens.data(), st->tokens.size(), is_final);
            st->tokens.clear();
            block_start = pos;
            if (bw.Overflow()) return Status::kBufferTooSmall;
          }
          continue;
        }
      }

      if (match_len >= kMinMatch) {
        st->tokens.push_back(Token{static_cast<uint16_t>(match_len),
                                   static_cast<uint16_t>(match_dist)});
        const size_t end_pos = pos + match_len;
        if (match_len <= static_cast<size_t>(cfg.max_insert_len)) {
          for (size_t p = pos + 1u; p < end_pos && p + kMinMatch <= src_len; ++p) {
            InsertHash(st.get(), src, p);
          }
        }
        pos = end_pos;
      } else {
        st->tokens.push_back(Token{static_cast<uint16_t>(src[pos]), 0u});
        ++pos;
      }

      if (st->tokens.size() >= kBlockTokenLimit) {
        const bool is_final = (pos == src_len);
        EmitOptimalBlock(&bw, src + block_start, pos - block_start,
                         st->tokens.data(), st->tokens.size(), is_final);
        st->tokens.clear();
        block_start = pos;
        if (bw.Overflow()) return Status::kBufferTooSmall;
      }
    }

    if (!st->tokens.empty()) {
      EmitOptimalBlock(&bw, src + block_start, src_len - block_start,
                       st->tokens.data(), st->tokens.size(), true);
      st->tokens.clear();
    }

    bw.FlushToByte();
    bw.WriteU32BEAligned(adler);
    if (bw.Overflow()) return Status::kBufferTooSmall;
    *dst_len = bw.BytesWritten();
    return Status::kOk;
  } catch (const std::bad_alloc&) {
    return Status::kOutOfMemory;
  }
}

Status Decompress(uint8_t* dst, size_t* dst_len,
                  const uint8_t* src, size_t src_len) noexcept {
  if (dst_len == nullptr) return Status::kInvalidArgument;
  if (src == nullptr && src_len > 0) return Status::kInvalidArgument;
  if (dst == nullptr && *dst_len > 0) return Status::kInvalidArgument;

  if (src_len < 2u) return Status::kUnexpectedEof;

  // Validate RFC-1950 2-byte header.
  const uint8_t cmf = src[0];
  const uint8_t flg = src[1];
  const uint8_t cm = cmf & 0x0Fu;
  const uint8_t cinfo = static_cast<uint8_t>(cmf >> 4);
  if (cm != 8u || cinfo > 7u) {
    return Status::kInvalidHeader;
  }
  const uint16_t hdr_val = static_cast<uint16_t>((static_cast<uint16_t>(cmf) << 8) | flg);
  if ((hdr_val % 31u) != 0u) {
    return Status::kInvalidHeader;
  }
  if ((flg & 0x20u) != 0u) {
    return Status::kUnsupportedPresetDict;
  }

  const size_t max_window = size_t{1} << (static_cast<unsigned>(cinfo) + 8u);
  const size_t dst_cap = *dst_len;
  size_t out_pos = 0;

  BitReader br(src, src_len, 2u);
  HuffDecoder litlen_dec;
  HuffDecoder dist_dec;
  bool fixed_built = false;

  bool is_final = false;
  while (!is_final) {
    uint32_t bfinal = 0;
    uint32_t btype = 0;
    if (!br.ReadBits(1, &bfinal) || !br.ReadBits(2, &btype)) {
      return Status::kUnexpectedEof;
    }
    is_final = (bfinal != 0u);

    if (btype == 0u) {
      // Stored (uncompressed) block.
      br.AlignToByte();
      uint16_t len = 0;
      uint16_t nlen = 0;
      if (!br.ReadU16LE(&len) || !br.ReadU16LE(&nlen)) {
        return Status::kUnexpectedEof;
      }
      if (static_cast<uint16_t>(len ^ nlen) != 0xFFFFu) {
        return Status::kCorruptStream;
      }
      if (br.RemainingBytes() < len) {
        return Status::kUnexpectedEof;
      }
      if (len > dst_cap - out_pos) {
        return Status::kBufferTooSmall;
      }
      if (!br.ReadBytes(dst + out_pos, len)) {
        return Status::kUnexpectedEof;
      }
      out_pos += len;
    } else if (btype == 1u) {
      // Fixed Huffman block.
      if (!fixed_built) {
        BuildFixedTables(&litlen_dec, &dist_dec);
        fixed_built = true;
      }
      const Status st = DecodeHuffmanBlock(&br, litlen_dec, dist_dec, max_window,
                                           dst, dst_cap, &out_pos);
      if (st != Status::kOk) return st;
    } else if (btype == 2u) {
      // Dynamic Huffman block.
      fixed_built = false;
      Status st = ReadDynamicTables(&br, &litlen_dec, &dist_dec);
      if (st != Status::kOk) return st;
      st = DecodeHuffmanBlock(&br, litlen_dec, dist_dec, max_window,
                              dst, dst_cap, &out_pos);
      if (st != Status::kOk) return st;
    } else {
      // Reserved BTYPE = 3.
      return Status::kCorruptStream;
    }
  }

  // Align to byte boundary and validate RFC-1950 Adler-32 trailer.
  br.AlignToByte();
  uint32_t expected_adler = 0;
  if (!br.ReadU32BE(&expected_adler)) {
    return Status::kUnexpectedEof;
  }
  const uint32_t actual_adler = Adler32(dst, out_pos);
  if (actual_adler != expected_adler) {
    return Status::kChecksumMismatch;
  }
  if (br.RemainingBytes() != 0u) {
    return Status::kTrailingData;
  }

  *dst_len = out_pos;
  return Status::kOk;
}

}  // namespace ZlibCodec
}  // namespace Falcata
