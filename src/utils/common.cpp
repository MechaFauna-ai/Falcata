/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/utils/common.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

// Floating-point std::to_chars / std::from_chars arrived late in the standard libraries. libstdc++ (11+) and MSVC
// (19.24+) announce both with __cpp_lib_to_chars. libc++ never defines that macro (its long double overloads are
// missing), so ask it per function: to_chars since LLVM 14, from_chars since LLVM 20, and on Apple platforms only for
// deployment targets whose system libc++ has them (to_chars: macOS 13.3, from_chars: macOS 26). Without them the
// conversions below go through snprintf / strtod, which is slower but gives the same results.
#if defined(FALCATA_NO_FP_CHARCONV)
#define FALCATA_HAS_FP_TO_CHARS 0
#define FALCATA_HAS_FP_FROM_CHARS 0
#elif defined(_LIBCPP_VERSION)
#if defined(_LIBCPP_AVAILABILITY_HAS_TO_CHARS_FLOATING_POINT) && _LIBCPP_AVAILABILITY_HAS_TO_CHARS_FLOATING_POINT
#define FALCATA_HAS_FP_TO_CHARS 1
#else
#define FALCATA_HAS_FP_TO_CHARS 0
#endif
#if defined(_LIBCPP_AVAILABILITY_HAS_FROM_CHARS_FLOATING_POINT) && _LIBCPP_AVAILABILITY_HAS_FROM_CHARS_FLOATING_POINT
#define FALCATA_HAS_FP_FROM_CHARS 1
#else
#define FALCATA_HAS_FP_FROM_CHARS 0
#endif
#elif defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
#define FALCATA_HAS_FP_TO_CHARS 1
#define FALCATA_HAS_FP_FROM_CHARS 1
#else
#define FALCATA_HAS_FP_TO_CHARS 0
#define FALCATA_HAS_FP_FROM_CHARS 0
#endif

#if !FALCATA_HAS_FP_TO_CHARS || !FALCATA_HAS_FP_FROM_CHARS
#include <clocale>
#endif

namespace Falcata {

namespace {

inline bool IsDigit(char c) { return c >= '0' && c <= '9'; }

#if !FALCATA_HAS_FP_TO_CHARS || !FALCATA_HAS_FP_FROM_CHARS
/*!
 * \brief The decimal point strtod and printf use in the current locale ("." unless LC_NUMERIC was changed). It can be
 *        more than one byte, e.g. U+066B in ps_AF.UTF-8.
 */
inline std::string LocaleDecimalPoint() {
  const std::lconv* lc = std::localeconv();
  return (lc != nullptr && lc->decimal_point != nullptr && lc->decimal_point[0] != '\0') ? lc->decimal_point : ".";
}
#endif

#if !FALCATA_HAS_FP_FROM_CHARS
/*! \brief strtod over [first, last), a number in the grammar of ParseNumber, whatever the locale's decimal point. */
inline bool StrtodToken(const char* first, const char* last, double* out) {
  const std::string point = LocaleDecimalPoint();
  if (point == ".") {
    // read the token in place; strtod can read further than the grammar ("0x1p3" is 0 here, 8 to strtod), and then
    // only the copy below gives the right value
    char* end = nullptr;
    *out = std::strtod(first, &end);
    if (end == last) {
      return true;
    }
  }
  std::string tok(first, last);
  const size_t dot = tok.find('.');  // the grammar allows at most one
  if (dot != std::string::npos) {
    tok.replace(dot, 1, point);
  }
  char* tok_end = nullptr;
  *out = std::strtod(tok.c_str(), &tok_end);
  return tok_end == tok.c_str() + tok.size();
}
#endif  // !FALCATA_HAS_FP_FROM_CHARS

#if FALCATA_HAS_FP_FROM_CHARS
// Only called on std::errc::result_out_of_range, where the standard leaves the output value unspecified:
// decide underflow (signed zero) vs overflow (nullptr) from the decimal magnitude and exponent.
bool IsOutOfRangeUnderflow(const char* p, const char* end) {
  if (p < end && *p == '-') {
    ++p;
  }
  int64_t magnitude = 0;
  bool seen_nonzero = false;
  if (p < end && *p == '0') {
    ++p;
  } else {
    const char* const int_start = p;
    while (p < end && IsDigit(*p)) {
      ++p;
    }
    magnitude = (p - int_start) - 1;
    seen_nonzero = true;
  }
  if (p < end && *p == '.') {
    ++p;
    const char* const frac_start = p;
    while (p < end && IsDigit(*p)) {
      if (!seen_nonzero && *p != '0') {
        magnitude = -((p - frac_start) + 1);
        seen_nonzero = true;
      }
      ++p;
    }
  }
  int64_t exponent = 0;
  if (p < end && (*p == 'e' || *p == 'E')) {
    ++p;
    const bool negative_exponent = (p < end && *p == '-');
    if (p < end && (*p == '-' || *p == '+')) {
      ++p;
    }
    while (p < end && IsDigit(*p)) {
      if (exponent < 100000000000000000LL) {  // > 2^56: larger than any in-memory significand length, never overflows int64
        exponent = exponent * 10 + (*p - '0');
      }
      ++p;
    }
    if (negative_exponent) {
      exponent = -exponent;
    }
  }
  return !seen_nonzero || magnitude + exponent < 0;
}
#endif

/*!
 * \brief Reads the number at the start of a null-terminated string, whatever the locale.
 *
 * Takes "-"? ("0" | [1-9][0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)? and nothing else: no leading spaces, "+", extra
 * leading zeros, "inf" or "nan", and no "1." or ".5". The value is the nearest double (ties to even).
 *
 * \return The first character after the number, or nullptr if there is no such number at p or it is too large for a
 *         double. A number too small for a double reads as (signed) zero.
 */
const char* ParseNumber(const char* p, double* out) {
  const char* const start = p;
  const bool negative = (*p == '-');
  if (negative) {
    ++p;
  }
  if (!IsDigit(*p)) {
    return nullptr;
  }
  if (*p == '0') {
    ++p;
    if (IsDigit(*p)) {
      return nullptr;
    }
  } else {
    while (IsDigit(*p)) {
      ++p;
    }
  }
  if (*p == '.') {
    ++p;
    if (!IsDigit(*p)) {
      return nullptr;
    }
    while (IsDigit(*p)) {
      ++p;
    }
  }
  if (*p == 'e' || *p == 'E') {
    ++p;
    if (*p == '-' || *p == '+') {
      ++p;
    }
    if (!IsDigit(*p)) {
      return nullptr;
    }
    while (IsDigit(*p)) {
      ++p;
    }
  }
#if FALCATA_HAS_FP_FROM_CHARS
  double value = 0.0;
  const std::from_chars_result result = std::from_chars(start, p, value);
  if (result.ec == std::errc() && result.ptr == p) {
    *out = value;
    return p;
  }
  if (result.ec != std::errc::result_out_of_range) {
    return nullptr;
  }
  if (IsOutOfRangeUnderflow(start, p)) {
    *out = negative ? -0.0 : 0.0;
    return p;
  }
  return nullptr;
#else
  static_cast<void>(negative);
  double value = 0.0;
  if (!StrtodToken(start, p, &value) || !std::isfinite(value)) {
    return nullptr;
  }
  *out = value;
  return p;
#endif
}

}  // namespace

namespace Common {

const char* AtofPrecise(const char* p, double* out) {
  const char* end = ParseNumber(p, out);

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

[[noreturn]] void BufferTooSmall() {
  Log::Fatal("Numerical conversion failed. Buffer is too small.");
  std::abort();  // not reached: Log::Fatal throws
}

/*! \brief Writes an integer in decimal, for the format "{}". */
template <typename T>
inline void FormatIntegerToBuf(char* buffer, const size_t buf_len, const char* format, const T value) {
  if (std::strcmp(format, "{}") != 0) {
    Log::Fatal("Unsupported integer format '%s'", format);
  }
  if (buf_len == 0) {
    BufferTooSmall();
  }
  const std::to_chars_result result = std::to_chars(buffer, buffer + buf_len - 1, value);
  if (result.ec != std::errc()) {
    BufferTooSmall();
  }
  *result.ptr = '\0';
}

/*!
 * \brief Writes a float or double into [first, last) as printf's "%.<precision>g" does in the C locale, whatever the
 *        current locale, without a terminating '\0'. Infinities and NaNs are spelled inf, -inf, nan and -nan on every
 *        platform.
 * \return The end of the text, or nullptr if it does not fit.
 */
template <typename T>
inline char* FormatFloating(char* first, char* last, const int precision, const T value) {
  const size_t room = static_cast<size_t>(last - first);
  if (!std::isfinite(value)) {
    const char* text = std::isnan(value) ? (std::signbit(value) ? "-nan" : "nan") : (value < 0 ? "-inf" : "inf");
    const size_t len = std::strlen(text);
    if (len > room) {
      return nullptr;
    }
    std::memcpy(first, text, len);
    return first + len;
  }
  // Exact small-integer fast path: %.6g prints integers in [-999999, 999999] in fixed form, and %.17g prints exact
  // integers in [-1e15, 1e15] (< 2^53) in fixed form. Skip -0.0 so its sign is preserved as "-0".
  if (precision == 6 || precision == 17) {
    const double max_int = (precision == 17) ? 1e15 : 999999.0;
    const double d = static_cast<double>(value);
    if (d >= -max_int && d <= max_int) {
      const int64_t iv = static_cast<int64_t>(d);
      if (static_cast<double>(iv) == d && (iv != 0 || !std::signbit(d))) {
        const std::to_chars_result result = std::to_chars(first, last, iv);
        return result.ec == std::errc() ? result.ptr : nullptr;
      }
    }
  }
#if FALCATA_HAS_FP_TO_CHARS
  const std::to_chars_result result = std::to_chars(first, last, value, std::chars_format::general, precision);
  return result.ec == std::errc() ? result.ptr : nullptr;
#else
  // format into a scratch buffer, since a multibyte locale decimal point makes printf's output longer than the result
  char tmp[64];
  const int len = std::snprintf(tmp, sizeof(tmp), "%.*g", precision, static_cast<double>(value));
  if (len < 0 || static_cast<size_t>(len) >= sizeof(tmp)) {
    return nullptr;
  }
  std::string text(tmp, static_cast<size_t>(len));
  const std::string point = LocaleDecimalPoint();
  if (point != ".") {
    const size_t pos = text.find(point);
    if (pos != std::string::npos) {
      text.replace(pos, point.size(), ".");
    }
  }
  if (text.size() > room) {
    return nullptr;
  }
  std::memcpy(first, text.data(), text.size());
  return first + text.size();
#endif
}

/*! \brief Writes a float or double with the format "{:g}" (%g) or "{:.17g}" (%.17g), and a terminating '\0'. */
template <typename T>
inline void FormatFloatingToBuf(char* buffer, const size_t buf_len, const char* format, const T value) {
  int precision = 0;
  if (std::strcmp(format, "{:g}") == 0) {
    precision = 6;
  } else if (std::strcmp(format, "{:.17g}") == 0) {
    precision = 17;
  } else {
    Log::Fatal("Unsupported floating-point format '%s'", format);
  }
  if (buf_len == 0) {
    BufferTooSmall();
  }
  char* const end = FormatFloating(buffer, buffer + buf_len - 1, precision, value);
  if (end == nullptr) {
    BufferTooSmall();
  }
  *end = '\0';
}

}  // namespace

const char* ParseDoubleToken(const char* start, double* out) {
  return ParseNumber(start, out);
}

std::string DoubleToRoundTripString(const double value) {
  char buffer[64];
  char* end = nullptr;
  for (int precision = 6; precision <= std::numeric_limits<double>::max_digits10; ++precision) {
    end = FormatFloating(buffer, buffer + sizeof(buffer) - 1, precision, value);
    if (end == nullptr) {
      BufferTooSmall();
    }
    *end = '\0';
    double parsed = 0.0;
    if (ParseDoubleToken(buffer, &parsed) != nullptr && parsed == value) {
      break;
    }
  }
  return std::string(buffer, end);
}

namespace {

#if FALCATA_HAS_FP_FROM_CHARS
template <bool SpaceDelim>
inline void ParseDoubleArrayImpl(const std::string& str, char delimiter, std::vector<double>* ret) {
  const bool safe_delim = SpaceDelim ||
      (delimiter != '-' && delimiter != '+' && delimiter != '.' &&
       delimiter != 'e' && delimiter != 'E' &&
       (delimiter < '0' || delimiter > '9'));
  const char* p = str.c_str();
  const char* const str_end = p + str.size();
  while (p < str_end && *p != '\0') {
    while (p < str_end && *p == delimiter) {
      ++p;
    }
    if (p >= str_end || *p == '\0') {
      break;
    }
    // Single-pass parse via std::from_chars for RFC 7159 decimal tokens; leading zeros ("01"), dots without a
    // following digit ("1.", "1.e2"), inf/nan, leading '+' or '.', hex floats, out-of-range values, and malformed
    // tokens fall through to __StringToTHelper (matching master's fast_double_parser -> strtod fallback boundary).
    const char* const num_start = (*p == '-') ? (p + 1) : p;
    if (safe_delim && num_start < str_end && IsDigit(*num_start) &&
        !(*num_start == '0' && num_start + 1 < str_end && IsDigit(num_start[1]))) {
      double tmp = 0.0;
      const std::from_chars_result res = std::from_chars(p, str_end, tmp);
      if (res.ec == std::errc() && res.ptr > p &&
          (res.ptr == str_end || *res.ptr == delimiter || *res.ptr == '\0')) {
        const char* const dot = static_cast<const char*>(
            std::memchr(num_start, '.', static_cast<size_t>(res.ptr - num_start)));
        if (dot == nullptr || (dot + 1 < res.ptr && IsDigit(dot[1]))) {
          ret->push_back(tmp);
          p = res.ptr;
          continue;
        }
      }
    }
    const char* const tok_start = p;
    while (p < str_end && *p != '\0' && *p != delimiter) {
      ++p;
    }
    std::string tok(tok_start, static_cast<size_t>(p - tok_start));
    ret->push_back(__StringToTHelper<double, true>()(tok));
  }
}
#else
inline double ParseDoubleTokenFastOrFallback(const char* start, const char* end, char delimiter) {
  const bool safe_delim = (*end == '\0') ||
      (delimiter != '-' && delimiter != '+' && delimiter != '.' &&
       delimiter != 'e' && delimiter != 'E' &&
       (delimiter < '0' || delimiter > '9'));
  if (safe_delim) {
    double tmp = 0.0;
    const char* parsed = ParseNumber(start, &tmp);
    if (parsed != nullptr && parsed == end) {
      return tmp;
    }
  }
  std::string tok(start, static_cast<size_t>(end - start));
  return __StringToTHelper<double, true>()(tok);
}
#endif

}  // namespace

std::vector<double> StringToDoubleArray(const std::string& str, int n) {
  if (n == 0) {
    return std::vector<double>();
  }
  std::vector<double> ret;
  if (n > 0) {
    ret.reserve(std::min(static_cast<size_t>(n), (str.size() + 1) / 2));
  }
#if FALCATA_HAS_FP_FROM_CHARS
  ParseDoubleArrayImpl<true>(str, ' ', &ret);
#else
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
#endif
  CHECK_EQ(ret.size(), static_cast<size_t>(n));
  return ret;
}

std::vector<double> StringToDoubleArray(const std::string& str, char delimiter) {
  std::vector<double> ret;
#if FALCATA_HAS_FP_FROM_CHARS
  ParseDoubleArrayImpl<false>(str, delimiter, &ret);
#else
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
#endif
  return ret;
}

void FormatSignedToBuf(char* buffer, const size_t buf_len, const char* format, const int64_t value) {
  FormatIntegerToBuf(buffer, buf_len, format, value);
}

void FormatUnsignedToBuf(char* buffer, const size_t buf_len, const char* format, const uint64_t value) {
  FormatIntegerToBuf(buffer, buf_len, format, value);
}

void FormatFloatToBuf(char* buffer, const size_t buf_len, const char* format, const float value) {
  FormatFloatingToBuf(buffer, buf_len, format, value);
}

void FormatDoubleToBuf(char* buffer, const size_t buf_len, const char* format, const double value) {
  FormatFloatingToBuf(buffer, buf_len, format, value);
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
  // leave 64 bytes of headroom so formatting in place never overruns chunk.
  char* const chunk_limit = chunk + sizeof(chunk) - 64;
  for (size_t i = 0; i < count; ++i) {
    if (i > 0) {
      *cur++ = ' ';
    }
    // at most kElemBufLen - 1 characters, or fail as the legacy ArrayToString did
    cur = FormatFloating(cur, cur + (kElemBufLen - 1), HighPrecision ? 17 : 6, data[i]);
    if (cur == nullptr) {
      BufferTooSmall();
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
