/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/utils/common.h>

#include <cerrno>
#include <cstdint>
#include <cstdlib>

#define FMT_HEADER_ONLY
#if __has_include("fast_double_parser.h")
#include "fast_double_parser.h"
#else
#include <Falcata/utils/fast_double_parser.h>
#endif
#if __has_include("fmt/format.h")
#include "fmt/format.h"
#else
#include <Falcata/utils/fmt/format.h>
#endif

namespace Falcata {

namespace Common {

const char* AtofPrecise(const char* p, double* out) {
  const char* end = fast_double_parser::parse_number(p, out);

  if (end != nullptr) {
    return end;
  }

  // Rare path: Not in RFC 7159 format. Possible "inf", "nan", etc. Fallback to standard library:
  char* end2;
  errno = 0;  // This is Required before calling strtod.
  *out = std::strtod(p, &end2);  // strtod is locale aware.
  if (end2 == p) {
    Log::Fatal("no conversion to double for: %s", p);
  }
  if (errno == ERANGE) {
    Log::Warning("convert to double got underflow or overflow: %s", p);
  }
  return end2;
}

}  // namespace Common

namespace CommonC {

namespace {

template <typename T>
inline void FormatToBufImpl(char* buffer, const size_t buf_len, const char* format, const T value) {
  auto result = fmt::format_to_n(buffer, buf_len, format, value);
  if (result.size >= buf_len) {
    Log::Fatal("Numerical conversion failed. Buffer is too small.");
  }
  buffer[result.size] = '\0';
}

}  // namespace

void FormatSignedToBuf(char* buffer, const size_t buf_len, const char* format, const int64_t value) {
  FormatToBufImpl(buffer, buf_len, format, value);
}

void FormatUnsignedToBuf(char* buffer, const size_t buf_len, const char* format, const uint64_t value) {
  FormatToBufImpl(buffer, buf_len, format, value);
}

void FormatFloatToBuf(char* buffer, const size_t buf_len, const char* format, const float value) {
  FormatToBufImpl(buffer, buf_len, format, value);
}

void FormatDoubleToBuf(char* buffer, const size_t buf_len, const char* format, const double value) {
  FormatToBufImpl(buffer, buf_len, format, value);
}

}  // namespace CommonC

}  // namespace Falcata
