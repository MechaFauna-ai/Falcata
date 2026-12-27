/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_ZLIB_CODEC_HPP_
#define FALCATA_INCLUDE_FALCATA_UTILS_ZLIB_CODEC_HPP_

#include <cstddef>
#include <cstdint>

namespace Falcata {
namespace ZlibCodec {

enum class Status : int {
  kOk = 0,
  kInvalidArgument = -1,
  kBufferTooSmall = -2,
  kInvalidHeader = -3,
  kUnsupportedPresetDict = -4,
  kCorruptStream = -5,
  kUnexpectedEof = -6,
  kChecksumMismatch = -7,
  kTrailingData = -8,
  kOutOfMemory = -9,
};

/*! \brief Return a human-readable description of a ZlibCodec status code. */
const char* StatusString(Status status) noexcept;

/*! \brief Compute the RFC-1950 Adler-32 checksum over \p data[0..len). */
uint32_t Adler32(const uint8_t* data, size_t len) noexcept;

/*! \brief Return an upper bound on the RFC-1950 compressed byte length for
 *  \p src_len input bytes across all levels 0..9. Returns 0 on size_t overflow. */
size_t CompressBound(size_t src_len) noexcept;

/*! \brief Compress \p src[0..src_len) into \p dst[0..*dst_len) as a standards-
 *  compliant RFC-1950 (zlib) + RFC-1951 (DEFLATE) stream.
 *
 *  \param dst      Output buffer (may be null only if *dst_len == 0).
 *  \param dst_len  In: capacity of \p dst. Out (on kOk): compressed byte count.
 *  \param src      Input buffer (may be null only if src_len == 0).
 *  \param src_len  Input byte count.
 *  \param level    Compression level in [0, 9] (0 = stored blocks, 1..9 = LZ77 + Huffman).
 */
Status Compress(uint8_t* dst, size_t* dst_len,
                const uint8_t* src, size_t src_len,
                int level = 6) noexcept;

/*! \brief Decompress an RFC-1950 (zlib) + RFC-1951 (DEFLATE) stream from
 *  \p src[0..src_len) into \p dst[0..*dst_len).
 *
 *  Enforces strict RFC-1950 header validation (CM=8, CINFO<=7, FCHECK, FDICT=0),
 *  all RFC-1951 block types (stored, fixed Huffman, dynamic Huffman), exact
 *  output capacity bounding (preventing zip-bomb expansion), Adler-32 checksum
 *  verification, and rejection of trailing bytes after the trailer.
 *
 *  \param dst      Output buffer (may be null only if *dst_len == 0).
 *  \param dst_len  In: capacity of \p dst. Out (on kOk): decompressed byte count.
 *  \param src      Compressed RFC-1950 stream.
 *  \param src_len  Compressed stream byte count.
 */
Status Decompress(uint8_t* dst, size_t* dst_len,
                  const uint8_t* src, size_t src_len) noexcept;

}  // namespace ZlibCodec
}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_ZLIB_CODEC_HPP_
