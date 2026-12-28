/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * FALB -- the Falcata binary model format. Container, dtype tags and the
 * bounds-checked cursors every read goes through.
 *
 * Design notes live in docs/design/binary-model-format-plan.md. Two properties
 * this header exists to enforce:
 *
 *   1. READS ARE BOUNDS-CHECKED. A model file is untrusted input -- it arrives
 *      by download or email like any other artifact -- so ByteReader validates
 *      every offset and length against the real buffer size BEFORE reading.
 *      There is no unchecked accessor; malformed input yields a clean
 *      Log::Fatal, never UB.
 *   2. ARRAYS CARRY DTYPE TAGS, not boolean flags. Widening an array later
 *      (u16 -> u32 features, f64 -> f16 leaves) is additive: an old reader
 *      meets an unknown dtype and fails loudly instead of misreading bytes.
 */
#ifndef FALCATA_BOOSTING_FALB_H_
#define FALCATA_BOOSTING_FALB_H_

#include <Falcata/utils/log.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace Falcata {
namespace FALB {

constexpr char kMagic[4] = {'F', 'A', 'L', 'B'};
constexpr uint32_t kVersion = 1;

inline bool CheckedAddU64(uint64_t a, uint64_t b, uint64_t *out) {
  if (b > UINT64_MAX - a)
    return false;
  *out = a + b;
  return true;
}

inline bool CheckedMulU64(uint64_t a, uint64_t b, uint64_t *out) {
  if (a != 0 && b > UINT64_MAX / a)
    return false;
  *out = a * b;
  return true;
}

inline bool CheckedSliceInBounds(uint64_t offset, uint64_t count,
                                 uint64_t total) {
  return offset <= total && count <= total - offset;
}

inline bool CheckedByteOffset(uint64_t base, uint64_t index, size_t elem_size,
                              uint64_t *out) {
  uint64_t bytes = 0;
  return CheckedMulU64(index, static_cast<uint64_t>(elem_size), &bytes) &&
         CheckedAddU64(base, bytes, out);
}

inline size_t ThresholdFeatureIndex(int feature, size_t num_features) {
  if (feature < 0 || static_cast<size_t>(feature) >= num_features) {
    Log::Fatal("FALB: threshold feature %d outside dictionary range", feature);
  }
  return static_cast<size_t>(feature);
}

/*! \brief required-capability bits: a reader MUST fail on any bit it does not
 *  know, so a future writer can never be silently misparsed. */
enum Flags : uint64_t {
  kFlagNone = 0,
  kFlagHasStats = 1ULL << 0,        // structural stats section present
  kFlagHasDiagnostics = 1ULL << 1,  // training diagnostics section present
  kFlagHasCategorical = 1ULL << 2,
  kFlagHasLinearTrees = 1ULL << 3,  // piecewise-linear leaf sections present
  kFlagHasOblique = 1ULL << 4,      // sparse oblique split sections present
  kFlagHasLeafVar = 1ULL << 5,      // PGBM per-leaf variance section present
  // every bit this build understands; anything else is "required unknown"
  kFlagKnownMask = kFlagHasStats | kFlagHasDiagnostics | kFlagHasCategorical | kFlagHasLinearTrees | kFlagHasOblique | kFlagHasLeafVar,
};

enum SectionId : uint32_t {
  kSecMeta = 1,          // model metadata block (text form, verbatim)
  kSecTreeIndex = 2,     // fixed-width per-tree record -> O(1) tree access
  kSecSplitFeature = 3,
  kSecThresholdIdx = 4,  // index into the per-feature threshold dictionary
  kSecThresholdDictOffsets = 5,
  kSecThresholdDictValues = 6,
  kSecDecisionType = 7,
  kSecLeftChild = 8,
  kSecRightChild = 9,
  kSecLeafValue = 10,
  kSecCatBoundaries = 11,
  kSecCatThreshold = 12,
  kSecStats = 13,
  kSecDiagnostics = 14,
  kSecObliqueTreeCounts = 15,
  kSecObliqueBoundaries = 16,
  kSecObliqueFeatures = 17,
  kSecObliqueWeights = 18,
  kSecObliqueImputes = 19,
  kSecLinearTreeFlags = 20,
  kSecLinearLeafConsts = 21,
  kSecLinearLeafNumFeats = 22,
  kSecLinearFeatures = 23,
  kSecLinearCoeffs = 24,
  kSecLeafVar = 25,
};

enum DType : uint32_t {
  kDTypeBytes = 0,
  kDTypeU8 = 1,
  kDTypeU16 = 2,
  kDTypeU32 = 3,
  kDTypeI8 = 4,
  kDTypeI16 = 5,
  kDTypeI32 = 6,
  kDTypeF32 = 7,
  kDTypeF64 = 8,
  kDTypeU64 = 9,
};

enum Codec : uint32_t {
  kCodecRaw = 0,   // mmap-able, O(1) tree access
  kCodecZstd = 1,  // RESERVED: never written, readers reject it
  kCodecZlib = 2,  // default: space is the point for an archived model
};

struct SectionEntry {
  uint32_t id;
  uint32_t dtype;
  uint32_t codec;
  /*! \brief byte-plane shuffle item size (0/1 = none). Splitting an array of
   *  N-byte items into N planes of like-significance bytes makes the
   *  high-order bytes near-constant, which is what the entropy coder can
   *  actually exploit: measured on a real 45k-tree model it takes the whole
   *  core file from 49.5 MB to 45.6 MB. */
  uint32_t shuffle;
  uint64_t offset;      // from file start
  uint64_t stored_len;  // bytes in file
  uint64_t raw_len;     // bytes after decode (== stored_len for kCodecRaw)
};

/*! \brief per-tree fixed-width record; keeping it fixed width is what makes
 *  start_iteration/num_iteration slicing and mmap access O(1). */
struct TreeIndexRecord {
  uint32_t num_leaves;
  uint32_t num_cat;
  int32_t max_depth;
  uint32_t leaf_dim;     // outputs per leaf; 1 for legacy scalar trees
  uint64_t node_offset;  // into the per-node arrays
  uint64_t leaf_offset;  // into the per-leaf arrays
  uint64_t cat_boundary_offset;
  uint64_t cat_threshold_offset;
  double shrinkage;
};

/*! \brief append-only little-endian writer. */
class ByteWriter {
 public:
  void Reserve(size_t bytes) { buf_.reserve(bytes); }

  char* Allocate(size_t bytes) {
    const size_t old_size = buf_.size();
    buf_.resize(old_size + bytes);
    return buf_.data() + old_size;
  }

  void Align(size_t alignment) {
    if (alignment == 0) {
      Log::Fatal("FALB: alignment must be positive");
    }
    const size_t rem = buf_.size() % alignment;
    if (rem != 0) {
      buf_.resize(buf_.size() + (alignment - rem), 0);
    }
  }
  size_t size() const { return buf_.size(); }
  const std::vector<char>& buffer() const { return buf_; }
  std::vector<char>&& release() { return std::move(buf_); }

  template <typename T>
  void Write(const T& v) {
    char* dst = Allocate(sizeof(T));
    std::memcpy(dst, &v, sizeof(T));
  }

  template <typename T>
  void WriteArray(const T* data, size_t count) {
    if (count == 0) return;
    const size_t bytes = sizeof(T) * count;
    char* dst = Allocate(bytes);
    std::memcpy(dst, data, bytes);
  }

  void WriteBytes(const void* data, size_t len) {
    if (len == 0) return;
    char* dst = Allocate(len);
    std::memcpy(dst, data, len);
  }

  /*! \brief patch a previously written fixed-width field (section table). */
  template <typename T>
  void PatchAt(size_t offset, const T& v) {
    CHECK_LE(offset + sizeof(T), buf_.size());
    std::memcpy(buf_.data() + offset, &v, sizeof(T));
  }

 private:
  std::vector<char> buf_;
};

/*! \brief bounds-checked reader over an untrusted buffer.
 *
 *  Every accessor validates against the real buffer length first. `where` is
 *  carried purely so a malformed file names the field it died on. */
class ByteReader {
 public:
  ByteReader(const char* data, size_t len) : data_(data), len_(len) {}

  bool InRange(uint64_t offset, uint64_t count, size_t elem_size) const {
    uint64_t bytes = 0;
    if (!CheckedMulU64(count, static_cast<uint64_t>(elem_size), &bytes))
      return false;
    if (offset > len_) return false;
    return bytes <= static_cast<uint64_t>(len_) - offset;
  }

  void Require(uint64_t offset, uint64_t count, size_t elem_size,
               const char* where) const {
    if (!InRange(offset, count, elem_size)) {
      Log::Fatal(
          "FALB: corrupt model -- %s claims %llu elements of %llu bytes at "
          "offset %llu, past the end of a %llu-byte buffer",
          where, static_cast<unsigned long long>(count),  // NOLINT(runtime/int): %llu format
          static_cast<unsigned long long>(elem_size),  // NOLINT(runtime/int): %llu format
          static_cast<unsigned long long>(offset),  // NOLINT(runtime/int): %llu format
          static_cast<unsigned long long>(len_));  // NOLINT(runtime/int): %llu format
    }
  }

  /*! \brief Validate slice [offset, offset + count) inside a logical sub-array
   *  of `total` elements starting at byte `base`, returning its byte offset. */
  uint64_t RequireSliceOffset(uint64_t base, uint64_t offset, uint64_t count,
                              uint64_t total, size_t elem_size,
                              const char* where) const {
    uint64_t byte_offset = 0;
    if (!CheckedSliceInBounds(offset, count, total) ||
        !CheckedByteOffset(base, offset, elem_size, &byte_offset)) {
      Log::Fatal(
          "FALB: corrupt model -- %s slice [%llu, +%llu) overflows or lies "
          "outside its %llu-element array",
          where, static_cast<unsigned long long>(offset),  // NOLINT(runtime/int): %llu format
          static_cast<unsigned long long>(count),  // NOLINT(runtime/int): %llu format
          static_cast<unsigned long long>(total));  // NOLINT(runtime/int): %llu format
    }
    Require(byte_offset, count, elem_size, where);
    return byte_offset;
  }

  template <typename T>
  T Read(uint64_t offset, const char* where) const {
    Require(offset, 1, sizeof(T), where);
    T v;
    std::memcpy(&v, data_ + offset, sizeof(T));
    return v;
  }

  // Array elements are loaded with memcpy: section payloads and mixed-width
  // stats arrays need not have the alignment of T. Keep views allocation-free.
  template <typename T>
  class ArrayView {
   public:
    ArrayView(const char* data, size_t count) : data_(data), count_(count) {}
    T operator[](size_t index) const {
      T value;
      std::memcpy(&value, data_ + index * sizeof(T), sizeof(T));
      return value;
    }
    void CopyTo(T* output) const {
      if (count_ > 0) std::memcpy(output, data_, count_ * sizeof(T));
    }

   private:
    const char* data_;
    size_t count_;
  };

  /*! \brief Non-owning typed view, safe even for unaligned input. */
  template <typename T>
  ArrayView<T> View(uint64_t offset, uint64_t count, const char* where) const {
    Require(offset, count, sizeof(T), where);
    return ArrayView<T>(data_ + offset, static_cast<size_t>(count));
  }

  const char* Bytes(uint64_t offset, uint64_t count, const char* where) const {
    Require(offset, count, 1, where);
    return data_ + offset;
  }

  const char* data() const { return data_; }
  size_t size() const { return len_; }

 private:
  const char* data_;
  size_t len_;
};

inline const char* DTypeName(uint32_t dtype) {
  switch (dtype) {
    case kDTypeBytes: return "bytes";
    case kDTypeU8: return "u8";
    case kDTypeU16: return "u16";
    case kDTypeU32: return "u32";
    case kDTypeI8: return "i8";
    case kDTypeI16: return "i16";
    case kDTypeI32: return "i32";
    case kDTypeF32: return "f32";
    case kDTypeF64: return "f64";
    case kDTypeU64: return "u64";
    default: return "<unknown>";
  }
}

/*! \brief widest-fitting unsigned dtype for a value range (dictionary indices,
 *  child pointers, feature ids). */
inline uint32_t NarrowestUnsigned(uint64_t max_value) {
  if (max_value <= UINT8_MAX) return kDTypeU8;
  if (max_value <= UINT16_MAX) return kDTypeU16;
  if (max_value <= UINT32_MAX) return kDTypeU32;
  return kDTypeU64;
}

/*! \brief split `count` items of `item_size` bytes into byte planes. */
inline std::vector<char> ShuffleBytes(const char* src, size_t count, size_t item_size) {
  std::vector<char> out(count * item_size);
  if (count == 0 || item_size == 0) return out;
  if (item_size == 1) {
    std::memcpy(out.data(), src, count);
    return out;
  }
  if (item_size == 2) {
    char* p0 = out.data();
    char* p1 = out.data() + count;
    for (size_t i = 0; i < count; ++i) {
      p0[i] = src[i * 2 + 0];
      p1[i] = src[i * 2 + 1];
    }
    return out;
  }
  if (item_size == 4) {
    char* p0 = out.data();
    char* p1 = out.data() + count;
    char* p2 = out.data() + 2 * count;
    char* p3 = out.data() + 3 * count;
    for (size_t i = 0; i < count; ++i) {
      const char* in = src + i * 4;
      p0[i] = in[0];
      p1[i] = in[1];
      p2[i] = in[2];
      p3[i] = in[3];
    }
    return out;
  }
  if (item_size == 8) {
    char* p0 = out.data();
    char* p1 = out.data() + count;
    char* p2 = out.data() + 2 * count;
    char* p3 = out.data() + 3 * count;
    char* p4 = out.data() + 4 * count;
    char* p5 = out.data() + 5 * count;
    char* p6 = out.data() + 6 * count;
    char* p7 = out.data() + 7 * count;
    for (size_t i = 0; i < count; ++i) {
      const char* in = src + i * 8;
      p0[i] = in[0];
      p1[i] = in[1];
      p2[i] = in[2];
      p3[i] = in[3];
      p4[i] = in[4];
      p5[i] = in[5];
      p6[i] = in[6];
      p7[i] = in[7];
    }
    return out;
  }
  constexpr size_t kTile = 256;
  for (size_t base = 0; base < count; base += kTile) {
    const size_t end = std::min(base + kTile, count);
    for (size_t i = base; i < end; ++i) {
      const char* in = src + i * item_size;
      for (size_t b = 0; b < item_size; ++b) {
        out[b * count + i] = in[b];
      }
    }
  }
  return out;
}

/*! \brief inverse of ShuffleBytes. */
inline void UnshuffleBytes(const char* src, size_t count, size_t item_size, char* dst) {
  if (count == 0) return;
  if (item_size == 1) {
    std::memcpy(dst, src, count);
    return;
  }
  if (item_size == 2) {
    const char* p0 = src;
    const char* p1 = src + count;
    for (size_t i = 0; i < count; ++i) {
      dst[i * 2 + 0] = p0[i];
      dst[i * 2 + 1] = p1[i];
    }
    return;
  }
  if (item_size == 4) {
    const char* p0 = src;
    const char* p1 = src + count;
    const char* p2 = src + 2 * count;
    const char* p3 = src + 3 * count;
    for (size_t i = 0; i < count; ++i) {
      char* out = dst + i * 4;
      out[0] = p0[i];
      out[1] = p1[i];
      out[2] = p2[i];
      out[3] = p3[i];
    }
    return;
  }
  if (item_size == 8) {
    const char* p0 = src;
    const char* p1 = src + count;
    const char* p2 = src + 2 * count;
    const char* p3 = src + 3 * count;
    const char* p4 = src + 4 * count;
    const char* p5 = src + 5 * count;
    const char* p6 = src + 6 * count;
    const char* p7 = src + 7 * count;
    for (size_t i = 0; i < count; ++i) {
      char* out = dst + i * 8;
      out[0] = p0[i];
      out[1] = p1[i];
      out[2] = p2[i];
      out[3] = p3[i];
      out[4] = p4[i];
      out[5] = p5[i];
      out[6] = p6[i];
      out[7] = p7[i];
    }
    return;
  }
  constexpr size_t kTile = 256;
  for (size_t base = 0; base < count; base += kTile) {
    const size_t end = std::min(base + kTile, count);
    for (size_t i = base; i < end; ++i) {
      char* out = dst + i * item_size;
      for (size_t b = 0; b < item_size; ++b) {
        out[b] = src[b * count + i];
      }
    }
  }
}

struct TreeIO;  // friend of Tree; defined in gbdt_model_binary.cpp

}  // namespace FALB
}  // namespace Falcata

#endif  // FALCATA_BOOSTING_FALB_H_
