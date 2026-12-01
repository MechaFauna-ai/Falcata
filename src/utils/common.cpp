/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/utils/common.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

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
#if __has_include("fmt/compile.h")
#include "fmt/compile.h"
#define FALCATA_FMT_SPEC(s) FMT_COMPILE(s)
#elif __has_include(<Falcata/utils/fmt/compile.h>)
#include <Falcata/utils/fmt/compile.h>
#define FALCATA_FMT_SPEC(s) FMT_COMPILE(s)
#else
#define FALCATA_FMT_SPEC(s) FMT_STRING(s)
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

const char* ParseDoubleToken(const char* start, double* out) {
  return fast_double_parser::parse_number(start, out);
}

namespace {

inline double ParseDoubleTokenFastOrFallback(const char* start, const char* end, char delimiter) {
  const bool safe_delim = (*end == '\0') ||
      (delimiter != '-' && delimiter != '+' && delimiter != '.' &&
       delimiter != 'e' && delimiter != 'E' &&
       (delimiter < '0' || delimiter > '9'));
  if (safe_delim) {
    double tmp = 0.0;
    const char* parsed = fast_double_parser::parse_number(start, &tmp);
    if (parsed != nullptr && parsed == end) {
      return tmp;
    }
  }
  std::string tok(start, static_cast<size_t>(end - start));
  return __StringToTHelper<double, true>()(tok);
}

}  // namespace

std::vector<double> StringToDoubleArray(const std::string& str, int n) {
  if (n == 0) {
    return std::vector<double>();
  }
  std::vector<double> ret;
  if (n > 0) {
    ret.reserve(std::min(static_cast<size_t>(n), (str.size() + 1) / 2));
  }
  const char* p = str.c_str();
  while (*p != '\0') {
    while (*p == ' ') {
      ++p;
    }
    if (*p == '\0') {
      break;
    }
    const char* tok_start = p;
    while (*p != '\0' && *p != ' ') {
      ++p;
    }
    ret.push_back(ParseDoubleTokenFastOrFallback(tok_start, p, ' '));
  }
  CHECK_EQ(ret.size(), static_cast<size_t>(n));
  return ret;
}

std::vector<double> StringToDoubleArray(const std::string& str, char delimiter) {
  std::vector<double> ret;
  const char* p = str.c_str();
  while (*p != '\0') {
    while (*p == delimiter) {
      ++p;
    }
    if (*p == '\0') {
      break;
    }
    const char* tok_start = p;
    while (*p != '\0' && *p != delimiter) {
      ++p;
    }
    ret.push_back(ParseDoubleTokenFastOrFallback(tok_start, p, delimiter));
  }
  return ret;
}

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

namespace {

template <typename T, bool HighPrecision>
inline void AppendFloatingArrayImpl(const T* data, size_t count, std::string* out) {
  if (count == 0) {
    return;
  }
  constexpr size_t kElemBufLen = HighPrecision ? 32 : 16;
  char chunk[4096];
  char* cur = chunk;
  // Max formatted length of "{:.17g}" double is 24 chars and "{:g}" is 13 chars;
  // leave 64 bytes of headroom so direct fmt::format_to never overruns chunk.
  char* const chunk_limit = chunk + sizeof(chunk) - 64;
  for (size_t i = 0; i < count; ++i) {
    if (i > 0) {
      *cur++ = ' ';
    }
    char* const elem_start = cur;
    if constexpr (HighPrecision) {
      cur = fmt::format_to(cur, FALCATA_FMT_SPEC("{:.17g}"), data[i]);
    } else {
      cur = fmt::format_to(cur, FALCATA_FMT_SPEC("{:g}"), data[i]);
    }
    if (static_cast<size_t>(cur - elem_start) >= kElemBufLen) {
      Log::Fatal("Numerical conversion failed. Buffer is too small.");
    }
    if (cur >= chunk_limit) {
      out->append(chunk, static_cast<size_t>(cur - chunk));
      cur = chunk;
    }
  }
  if (cur != chunk) {
    out->append(chunk, static_cast<size_t>(cur - chunk));
  }
}

}  // namespace

void AppendFloatArrayToString(const float* data, const size_t count, const bool high_precision, std::string* out) {
  if (high_precision) {
    AppendFloatingArrayImpl<float, true>(data, count, out);
  } else {
    AppendFloatingArrayImpl<float, false>(data, count, out);
  }
}

void AppendDoubleArrayToString(const double* data, const size_t count, const bool high_precision, std::string* out) {
  if (high_precision) {
    AppendFloatingArrayImpl<double, true>(data, count, out);
  } else {
    AppendFloatingArrayImpl<double, false>(data, count, out);
  }
}

}  // namespace CommonC

}  // namespace Falcata
