/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Direct C++ importers for XGBoost and CatBoost JSON models.
 *
 * Parses the source JSON with a zero-DOM streaming scanner, constructs Tree
 * objects directly in memory (in parallel across OpenMP threads for large
 * ensembles), and populates GBDT without serializing or re-parsing LightGBM
 * text models.
 */
#include <Falcata/config.h>
#include <Falcata/objective_function.h>
#include <Falcata/tree.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "gbdt.h"

#if defined(FALCATA_NO_FP_CHARCONV)
#define FALCATA_IMPORT_HAS_FP_FROM_CHARS 0
#elif defined(_LIBCPP_VERSION)
#if defined(_LIBCPP_AVAILABILITY_HAS_FROM_CHARS_FLOATING_POINT) && _LIBCPP_AVAILABILITY_HAS_FROM_CHARS_FLOATING_POINT
#define FALCATA_IMPORT_HAS_FP_FROM_CHARS 1
#else
#define FALCATA_IMPORT_HAS_FP_FROM_CHARS 0
#endif
#elif defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
#define FALCATA_IMPORT_HAS_FP_FROM_CHARS 1
#else
#define FALCATA_IMPORT_HAS_FP_FROM_CHARS 0
#endif

#if !FALCATA_IMPORT_HAS_FP_FROM_CHARS
#include <clocale>
#endif

namespace Falcata {

namespace ModelImport {

struct TreeBuilder {
  static std::unique_ptr<Tree> MakeConstantTree(double value) {
    auto tree = std::unique_ptr<Tree>(
        new Tree(2, false, false, 1, Tree::DeferredHostStorageTag{}, 0));
    tree->num_leaves_ = 1;
    tree->num_cat_ = 0;
    tree->leaf_value_dim_ = 1;
    tree->leaf_value_.assign(1, value);
    tree->leaf_weight_.assign(1, 0.0);
    tree->leaf_count_.assign(1, 0);
    tree->shrinkage_ = 1.0;
    // Match text/FALB loaders: leave leaf_depth_/leaf_parent_ empty and
    // max_depth_ = -1 so RecomputeMaxDepth() populates them lazily for TreeSHAP.
    tree->leaf_depth_.clear();
    tree->leaf_parent_.clear();
    tree->max_depth_ = -1;
    return tree;
  }

  static std::unique_ptr<Tree> MakeTree(
      int num_leaves,
      std::vector<int>&& split_feature,
      std::vector<double>&& threshold,
      std::vector<int8_t>&& decision_type,
      std::vector<int>&& left_child,
      std::vector<int>&& right_child,
      std::vector<double>&& leaf_value,
      std::vector<int>&& leaf_count,
      std::vector<float>&& split_gain,
      std::vector<int>&& internal_count) {
    const int n_internal = std::max(0, num_leaves - 1);
    auto tree = std::unique_ptr<Tree>(
        new Tree(std::max(num_leaves, 2), false, false, 1,
                 Tree::DeferredHostStorageTag{}, 0));
    tree->num_leaves_ = num_leaves;
    tree->num_cat_ = 0;
    tree->leaf_value_dim_ = 1;
    tree->split_feature_ = std::move(split_feature);
    tree->threshold_ = std::move(threshold);
    tree->decision_type_ = std::move(decision_type);
    tree->left_child_ = std::move(left_child);
    tree->right_child_ = std::move(right_child);
    tree->leaf_value_ = std::move(leaf_value);
    tree->leaf_weight_.assign(static_cast<size_t>(num_leaves), 0.0);
    tree->leaf_count_ = std::move(leaf_count);
    tree->split_gain_ = std::move(split_gain);
    tree->internal_value_.assign(static_cast<size_t>(n_internal), 0.0);
    tree->internal_weight_.assign(static_cast<size_t>(n_internal), 0.0);
    tree->internal_count_ = std::move(internal_count);
    tree->shrinkage_ = 1.0;
    tree->leaf_depth_.clear();
    tree->leaf_parent_.clear();
    tree->max_depth_ = -1;
    return tree;
  }
};

}  // namespace ModelImport

namespace {

constexpr int kMaxJsonDepth = 256;

struct Span {
  const char* begin = nullptr;
  const char* end = nullptr;
  bool valid() const { return begin != nullptr && end != nullptr && begin <= end; }
};

[[noreturn]] void ThrowImportError(const std::string& msg) {
  throw std::invalid_argument(msg);
}

inline bool IsAsciiSpace(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline bool IsAnyWhitespace(unsigned char c) {
  return std::isspace(c) != 0;
}

inline bool IsDigit(char c) {
  return c >= '0' && c <= '9';
}

inline int HexDigit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

inline void AppendUtf8(uint32_t cp, std::string* out) {
  if (cp <= 0x7Fu) {
    out->push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0x10FFFFu) {
    out->push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    ThrowImportError("invalid unicode code point in JSON string");
  }
}

#if FALCATA_IMPORT_HAS_FP_FROM_CHARS
bool IsDecimalUnderflow(const char* p, const char* end) {
  if (p < end && (*p == '-' || *p == '+')) {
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
    if (p > int_start) {
      magnitude = (p - int_start) - 1;
      seen_nonzero = true;
    }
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
  if (!seen_nonzero) {
    return true;
  }
  int64_t exp = 0;
  if (p < end && (*p == 'e' || *p == 'E')) {
    ++p;
    bool neg_exp = false;
    if (p < end && (*p == '-' || *p == '+')) {
      neg_exp = (*p == '-');
      ++p;
    }
    while (p < end && IsDigit(*p)) {
      if (exp < 1000000000LL) {
        exp = exp * 10 + (*p - '0');
      }
      ++p;
    }
    if (neg_exp) {
      exp = -exp;
    }
  }
  return (magnitude + exp) < 0;
}
#endif

double ParseDoubleRange(const char* first, const char* last) {
  if (first >= last) {
    ThrowImportError("empty number in JSON");
  }
  const size_t n = static_cast<size_t>(last - first);
  if (n == 3 && std::memcmp(first, "NaN", 3) == 0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (n == 8 && std::memcmp(first, "Infinity", 8) == 0) {
    return std::numeric_limits<double>::infinity();
  }
  if (n == 9 && std::memcmp(first, "-Infinity", 9) == 0) {
    return -std::numeric_limits<double>::infinity();
  }
  if (n == 9 && std::memcmp(first, "+Infinity", 9) == 0) {
    return std::numeric_limits<double>::infinity();
  }
#if FALCATA_IMPORT_HAS_FP_FROM_CHARS
  const char* num_start = (*first == '+') ? (first + 1) : first;
  double val = 0.0;
  const std::from_chars_result res = std::from_chars(num_start, last, val);
  if (res.ec == std::errc() && res.ptr == last) {
    return val;
  }
  if (res.ec == std::errc::result_out_of_range && res.ptr == last) {
    const bool neg = (*first == '-');
    if (IsDecimalUnderflow(num_start, last)) {
      return neg ? -0.0 : 0.0;
    }
    return neg ? -std::numeric_limits<double>::infinity()
               : std::numeric_limits<double>::infinity();
  }
  ThrowImportError("invalid number '" + std::string(first, last) + "' in JSON");
#else
  std::string tok(first, last);
  const std::lconv* lc = std::localeconv();
  if (lc != nullptr && lc->decimal_point != nullptr &&
      lc->decimal_point[0] != '\0' && std::strcmp(lc->decimal_point, ".") != 0) {
    const size_t dot = tok.find('.');
    if (dot != std::string::npos) {
      tok.replace(dot, 1, lc->decimal_point);
    }
  }
  char* end_ptr = nullptr;
  errno = 0;
  const double val = std::strtod(tok.c_str(), &end_ptr);
  if (end_ptr != tok.c_str() + tok.size()) {
    ThrowImportError("invalid number '" + std::string(first, last) + "' in JSON");
  }
  return val;
#endif
}

inline float NarrowDoubleToFloat(double d) {
  if (std::isnan(d)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  // IEEE-754 round-to-nearest-even overflow threshold for binary32:
  // midpoint between FLT_MAX ((2^24 - 1) * 2^104) and 2^128 is (2^24 - 0.5) * 2^104,
  // which is exact in binary64 (0x1.ffffffp+127 ~= 3.4028235677973366e+38).
  // Because FLT_MAX has an odd significand, ties at this boundary round to +/-inf;
  // values strictly between FLT_MAX and this boundary (e.g. 3.4028235E38) round to +/-FLT_MAX.
  constexpr double kFloatOverflowBoundary = 0x1.ffffffp+127;
  constexpr double kMaxFloat = static_cast<double>(std::numeric_limits<float>::max());
  if (d >= kFloatOverflowBoundary) {
    return std::numeric_limits<float>::infinity();
  }
  if (d <= -kFloatOverflowBoundary) {
    return -std::numeric_limits<float>::infinity();
  }
  if (d > kMaxFloat) {
    return std::numeric_limits<float>::max();
  }
  if (d < -kMaxFloat) {
    return -std::numeric_limits<float>::max();
  }
  return static_cast<float>(d);
}

inline int DoubleToIntChecked(double d) {
  constexpr double kMinInt = static_cast<double>(std::numeric_limits<int>::min());
  constexpr double kMaxInt = static_cast<double>(std::numeric_limits<int>::max());
  if (!std::isfinite(d) || d < kMinInt || d > kMaxInt) {
    ThrowImportError("integer value out of range or non-finite in JSON");
  }
  return static_cast<int>(d);
}

inline int DoubleToIntSaturating(double d) {
  if (!std::isfinite(d)) {
    ThrowImportError("non-finite numeric value in JSON count array");
  }
  constexpr double kMinInt = static_cast<double>(std::numeric_limits<int>::min());
  constexpr double kMaxInt = static_cast<double>(std::numeric_limits<int>::max());
  if (d >= kMaxInt) {
    return std::numeric_limits<int>::max();
  }
  if (d <= kMinInt) {
    return std::numeric_limits<int>::min();
  }
  return static_cast<int>(d);
}

class JsonCursor {
 public:
  JsonCursor(const char* begin, const char* end) : p_(begin), end_(end) {}
  explicit JsonCursor(Span span) : p_(span.begin), end_(span.end) {}

  inline void SkipWs() {
    while (p_ < end_ && IsAsciiSpace(*p_)) {
      ++p_;
    }
  }

  inline bool Eof() const { return p_ >= end_; }
  inline char Peek() const { return p_ < end_ ? *p_ : '\0'; }
  inline const char* ptr() const { return p_; }
  inline const char* end() const { return end_; }

  inline void Expect(char ch) {
    SkipWs();
    if (p_ >= end_ || *p_ != ch) {
      ThrowImportError(std::string("malformed JSON: expected '") + ch + "'");
    }
    ++p_;
  }

  bool ConsumeNull() {
    SkipWs();
    if (end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
      p_ += 4;
      return true;
    }
    return false;
  }

  // Zero-copy key read when the key has no escape sequences.
  std::string_view ParseKeyView(std::string* scratch) {
    SkipWs();
    if (p_ >= end_ || *p_ != '"') {
      ThrowImportError("malformed JSON: expected string key");
    }
    ++p_;
    const char* start = p_;
    while (p_ < end_) {
      const char c = *p_;
      if (c == '"') {
        const size_t len = static_cast<size_t>(p_ - start);
        ++p_;
        return std::string_view(start, len);
      }
      if (c == '\\') {
        p_ = start - 1;
        ParseString(scratch);
        return std::string_view(*scratch);
      }
      ++p_;
    }
    ThrowImportError("malformed JSON: unterminated string");
  }

  void ParseString(std::string* out) {
    SkipWs();
    if (p_ >= end_ || *p_ != '"') {
      ThrowImportError("malformed JSON: expected string");
    }
    ++p_;
    out->clear();
    const char* seg_start = p_;
    while (p_ < end_) {
      const char c = *p_;
      if (c == '"') {
        out->append(seg_start, static_cast<size_t>(p_ - seg_start));
        ++p_;
        return;
      }
      if (c == '\\') {
        out->append(seg_start, static_cast<size_t>(p_ - seg_start));
        ++p_;
        if (p_ >= end_) {
          ThrowImportError("malformed JSON: truncated escape sequence");
        }
        const char esc = *p_++;
        switch (esc) {
          case '"': out->push_back('"'); break;
          case '\\': out->push_back('\\'); break;
          case '/': out->push_back('/'); break;
          case 'b': out->push_back('\b'); break;
          case 'f': out->push_back('\f'); break;
          case 'n': out->push_back('\n'); break;
          case 'r': out->push_back('\r'); break;
          case 't': out->push_back('\t'); break;
          case 'u': {
            uint32_t cp = ParseHex4();
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                p_ += 2;
                const uint32_t low = ParseHex4();
                if (low >= 0xDC00u && low <= 0xDFFFu) {
                  cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                } else {
                  ThrowImportError("malformed JSON: invalid UTF-16 low surrogate");
                }
              } else {
                ThrowImportError("malformed JSON: unpaired UTF-16 high surrogate");
              }
            }
            AppendUtf8(cp, out);
            break;
          }
          default:
            ThrowImportError("malformed JSON: invalid string escape");
        }
        seg_start = p_;
      } else {
        ++p_;
      }
    }
    ThrowImportError("malformed JSON: unterminated string");
  }

  std::string ParseString() {
    std::string out;
    ParseString(&out);
    return out;
  }

  double ParseDouble() {
    SkipWs();
    if (p_ >= end_) {
      ThrowImportError("malformed JSON: unexpected end of input while reading number");
    }
    const char* start = p_;
#if FALCATA_IMPORT_HAS_FP_FROM_CHARS
    if (*p_ == '-' || IsDigit(*p_)) {
      if (*p_ == '-' && end_ - p_ >= 9 && std::memcmp(p_, "-Infinity", 9) == 0) {
        p_ += 9;
        return -std::numeric_limits<double>::infinity();
      }
      double val = 0.0;
      const std::from_chars_result res = std::from_chars(p_, end_, val);
      if (res.ec == std::errc()) {
        p_ = res.ptr;
        return val;
      }
      if (res.ec == std::errc::result_out_of_range) {
        const bool neg = (*start == '-');
        p_ = res.ptr;
        if (IsDecimalUnderflow(start, res.ptr)) {
          return neg ? -0.0 : 0.0;
        }
        return neg ? -std::numeric_limits<double>::infinity()
                   : std::numeric_limits<double>::infinity();
      }
      ThrowImportError("malformed JSON: invalid number");
    }
    if (*p_ == 'N' && end_ - p_ >= 3 && std::memcmp(p_, "NaN", 3) == 0) {
      p_ += 3;
      return std::numeric_limits<double>::quiet_NaN();
    }
    if (*p_ == 'I' && end_ - p_ >= 8 && std::memcmp(p_, "Infinity", 8) == 0) {
      p_ += 8;
      return std::numeric_limits<double>::infinity();
    }
    ThrowImportError("malformed JSON: invalid number");
#else
    // Non-standard JSON tokens emitted by Python json.dumps(allow_nan=True)
    if (end_ - p_ >= 3 && std::memcmp(p_, "NaN", 3) == 0) {
      p_ += 3;
      return std::numeric_limits<double>::quiet_NaN();
    }
    if (end_ - p_ >= 8 && std::memcmp(p_, "Infinity", 8) == 0) {
      p_ += 8;
      return std::numeric_limits<double>::infinity();
    }
    if (end_ - p_ >= 9 && std::memcmp(p_, "-Infinity", 9) == 0) {
      p_ += 9;
      return -std::numeric_limits<double>::infinity();
    }
    if (*p_ == '-') {
      ++p_;
    }
    if (p_ >= end_ || !IsDigit(*p_)) {
      ThrowImportError("malformed JSON: invalid number");
    }
    while (p_ < end_ && IsDigit(*p_)) {
      ++p_;
    }
    if (p_ < end_ && *p_ == '.') {
      ++p_;
      if (p_ >= end_ || !IsDigit(*p_)) {
        ThrowImportError("malformed JSON: invalid fractional number");
      }
      while (p_ < end_ && IsDigit(*p_)) {
        ++p_;
      }
    }
    if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
      ++p_;
      if (p_ < end_ && (*p_ == '+' || *p_ == '-')) {
        ++p_;
      }
      if (p_ >= end_ || !IsDigit(*p_)) {
        ThrowImportError("malformed JSON: invalid exponent");
      }
      while (p_ < end_ && IsDigit(*p_)) {
        ++p_;
      }
    }
    return ParseDoubleRange(start, p_);
#endif
  }

  int ParseInt() {
    SkipWs();
    if (p_ >= end_) {
      ThrowImportError("malformed JSON: unexpected end of input while reading integer");
    }
    const char* start = p_;
    bool neg = false;
    if (*p_ == '-') {
      neg = true;
      ++p_;
    }
    if (p_ >= end_ || !IsDigit(*p_)) {
      p_ = start;
      return DoubleToIntChecked(ParseDouble());
    }
    uint64_t acc = 0;
    const uint64_t limit = neg
        ? (static_cast<uint64_t>(std::numeric_limits<int>::max()) + 1ULL)
        : static_cast<uint64_t>(std::numeric_limits<int>::max());
    bool overflow = false;
    while (p_ < end_ && IsDigit(*p_)) {
      const uint64_t d = static_cast<uint64_t>(*p_ - '0');
      if (acc > (limit - d) / 10ULL) {
        overflow = true;
      } else {
        acc = acc * 10ULL + d;
      }
      ++p_;
    }
    if (p_ < end_ && (*p_ == '.' || *p_ == 'e' || *p_ == 'E')) {
      p_ = start;
      return DoubleToIntChecked(ParseDouble());
    }
    if (overflow) {
      ThrowImportError("integer overflow in JSON: " + std::string(start, p_));
    }
    if (neg) {
      if (acc == static_cast<uint64_t>(std::numeric_limits<int>::max()) + 1ULL) {
        return std::numeric_limits<int>::min();
      }
      return -static_cast<int>(acc);
    }
    return static_cast<int>(acc);
  }

  int ParseBoolOrInt() {
    SkipWs();
    if (p_ < end_) {
      if (*p_ == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
        p_ += 4;
        return 1;
      }
      if (*p_ == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
        p_ += 5;
        return 0;
      }
    }
    return ParseInt();
  }

  int ParseIntOrString(int default_val) {
    SkipWs();
    if (ConsumeNull()) {
      return default_val;
    }
    if (Peek() == '"') {
      const std::string s = ParseString();
      const char* b = s.data();
      const char* e = b + s.size();
      while (b < e && IsAsciiSpace(*b)) ++b;
      while (e > b && IsAsciiSpace(*(e - 1))) --e;
      if (b == e) {
        return default_val;
      }
      JsonCursor inner(b, e);
      const int v = inner.ParseInt();
      inner.SkipWs();
      if (!inner.Eof()) {
        ThrowImportError("invalid integer string '" + s + "' in JSON");
      }
      return v;
    }
    return ParseInt();
  }

  void ParseIntArray(std::vector<int>* out) {
    out->clear();
    Expect('[');
    SkipWs();
    if (Peek() == ']') {
      ++p_;
      return;
    }
    for (;;) {
      out->push_back(ParseInt());
      SkipWs();
      if (p_ >= end_) {
        ThrowImportError("malformed JSON: unterminated array");
      }
      if (*p_ == ',') {
        ++p_;
      } else if (*p_ == ']') {
        ++p_;
        return;
      } else {
        ThrowImportError("malformed JSON: expected ',' or ']' in int array");
      }
    }
  }

  void ParseBoolOrIntArray(std::vector<int8_t>* out) {
    out->clear();
    Expect('[');
    SkipWs();
    if (Peek() == ']') {
      ++p_;
      return;
    }
    for (;;) {
      out->push_back(static_cast<int8_t>(ParseBoolOrInt() != 0 ? 1 : 0));
      SkipWs();
      if (p_ >= end_) {
        ThrowImportError("malformed JSON: unterminated array");
      }
      if (*p_ == ',') {
        ++p_;
      } else if (*p_ == ']') {
        ++p_;
        return;
      } else {
        ThrowImportError("malformed JSON: expected ',' or ']' in default_left array");
      }
    }
  }

  void ParseFloatArray(std::vector<float>* out) {
    out->clear();
    Expect('[');
    SkipWs();
    if (Peek() == ']') {
      ++p_;
      return;
    }
    for (;;) {
      // Match Python np.asarray(json_list, dtype=np.float32): parse JSON
      // number as IEEE-754 double then narrow to float32 without UB.
      out->push_back(NarrowDoubleToFloat(ParseDouble()));
      SkipWs();
      if (p_ >= end_) {
        ThrowImportError("malformed JSON: unterminated array");
      }
      if (*p_ == ',') {
        ++p_;
      } else if (*p_ == ']') {
        ++p_;
        return;
      } else {
        ThrowImportError("malformed JSON: expected ',' or ']' in float array");
      }
    }
  }

  void ParseDoubleArray(std::vector<double>* out) {
    out->clear();
    Expect('[');
    SkipWs();
    if (Peek() == ']') {
      ++p_;
      return;
    }
    for (;;) {
      out->push_back(ParseDouble());
      SkipWs();
      if (p_ >= end_) {
        ThrowImportError("malformed JSON: unterminated array");
      }
      if (*p_ == ',') {
        ++p_;
      } else if (*p_ == ']') {
        ++p_;
        return;
      } else {
        ThrowImportError("malformed JSON: expected ',' or ']' in double array");
      }
    }
  }

  void ParseDoubleAsIntArray(std::vector<int>* out) {
    out->clear();
    Expect('[');
    SkipWs();
    if (Peek() == ']') {
      ++p_;
      return;
    }
    for (;;) {
      out->push_back(DoubleToIntSaturating(ParseDouble()));
      SkipWs();
      if (p_ >= end_) {
        ThrowImportError("malformed JSON: unterminated array");
      }
      if (*p_ == ',') {
        ++p_;
      } else if (*p_ == ']') {
        ++p_;
        return;
      } else {
        ThrowImportError("malformed JSON: expected ',' or ']' in numeric array");
      }
    }
  }

  void ParseStringArray(std::vector<std::string>* out) {
    out->clear();
    Expect('[');
    SkipWs();
    if (Peek() == ']') {
      ++p_;
      return;
    }
    for (;;) {
      out->emplace_back();
      ParseString(&out->back());
      SkipWs();
      if (p_ >= end_) {
        ThrowImportError("malformed JSON: unterminated array");
      }
      if (*p_ == ',') {
        ++p_;
      } else if (*p_ == ']') {
        ++p_;
        return;
      } else {
        ThrowImportError("malformed JSON: expected ',' or ']' in string array");
      }
    }
  }

  // Fast-skip a JSON string literal (starting at opening '"').
  void SkipString() {
    ++p_;
    while (p_ < end_) {
      const char c = *p_++;
      if (c == '"') {
        return;
      }
      if (c == '\\') {
        if (p_ >= end_) {
          ThrowImportError("malformed JSON: truncated escape sequence");
        }
        ++p_;
      }
    }
    ThrowImportError("malformed JSON: unterminated string");
  }

  // Skip any JSON value and return its exact byte span [begin, end).
  Span CaptureValueSpan() {
    SkipWs();
    if (p_ >= end_) {
      ThrowImportError("malformed JSON: unexpected end of input");
    }
    const char* start = p_;
    const char c = *p_;
    if (c == '{' || c == '[') {
      // Lookup table flagging only container delimiters and quotes so the hot
      // scan skips digits, commas, whitespace, and keys with one branch per byte.
      static constexpr uint8_t kScanLut[256] = {
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  // 0x00
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  // 0x10
          0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  // 0x20: '"' = 0x22
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  // 0x30
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  // 0x40
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 3, 0, 0,  // 0x50: '['=0x5B, ']'=0x5D
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  // 0x60
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 3, 0, 0,  // 0x70: '{'=0x7B, '}'=0x7D
      };
      int depth = 1;
      const char* p = p_ + 1;
      const char* const end = end_;
      while (p < end) {
        while (p + 4 <= end &&
               (kScanLut[static_cast<unsigned char>(p[0])] |
                kScanLut[static_cast<unsigned char>(p[1])] |
                kScanLut[static_cast<unsigned char>(p[2])] |
                kScanLut[static_cast<unsigned char>(p[3])]) == 0) {
          p += 4;
        }
        while (p < end && kScanLut[static_cast<unsigned char>(*p)] == 0) {
          ++p;
        }
        if (p >= end) {
          break;
        }
        const uint8_t kind = kScanLut[static_cast<unsigned char>(*p++)];
        if (kind == 1) {  // '"'
          while (p < end) {
            const char sc = *p++;
            if (sc == '"') {
              break;
            }
            if (sc == '\\') {
              if (p >= end) {
                p_ = p;
                ThrowImportError("malformed JSON: truncated escape sequence");
              }
              ++p;
            }
          }
        } else if (kind == 2) {  // '{' or '['
          ++depth;
          if (depth > kMaxJsonDepth) {
            p_ = p;
            ThrowImportError("malformed JSON: maximum nesting depth exceeded");
          }
        } else {  // '}' or ']'
          if (--depth == 0) {
            p_ = p;
            return Span{start, p};
          }
        }
      }
      p_ = p;
      ThrowImportError("malformed JSON: unterminated container");
    }
    if (c == '"') {
      SkipString();
      return Span{start, p_};
    }
    if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
      p_ += 4;
      return Span{start, p_};
    }
    if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
      p_ += 5;
      return Span{start, p_};
    }
    if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
      p_ += 4;
      return Span{start, p_};
    }
    if (c == 'N' && end_ - p_ >= 3 && std::memcmp(p_, "NaN", 3) == 0) {
      p_ += 3;
      return Span{start, p_};
    }
    if (c == 'I' && end_ - p_ >= 8 && std::memcmp(p_, "Infinity", 8) == 0) {
      p_ += 8;
      return Span{start, p_};
    }
    if (c == '-' && end_ - p_ >= 9 && std::memcmp(p_, "-Infinity", 9) == 0) {
      p_ += 9;
      return Span{start, p_};
    }
    if (c == '-' || IsDigit(c)) {
      while (p_ < end_) {
        const char ch = *p_;
        if (IsDigit(ch) || ch == '-' || ch == '+' || ch == '.' || ch == 'e' || ch == 'E') {
          ++p_;
        } else {
          break;
        }
      }
      return Span{start, p_};
    }
    ThrowImportError("malformed JSON: unexpected character");
  }

  void SkipValue() {
    (void)CaptureValueSpan();
  }

  // Scan an array and collect the exact byte span of every element without
  // parsing their contents (enables OpenMP parallel parsing of trees).
  void ScanArrayElementSpans(std::vector<Span>* out) {
    out->clear();
    Expect('[');
    SkipWs();
    if (Peek() == ']') {
      ++p_;
      return;
    }
    for (;;) {
      out->push_back(CaptureValueSpan());
      SkipWs();
      if (p_ >= end_) {
        ThrowImportError("malformed JSON: unterminated array");
      }
      if (*p_ == ',') {
        ++p_;
      } else if (*p_ == ']') {
        ++p_;
        return;
      } else {
        ThrowImportError("malformed JSON: expected ',' or ']' in array");
      }
    }
  }

  // Helper to check Python-style truthiness of a JSON value (for CatBoost
  // unsupported feature sections such as categorical_features: [] vs [...]).
  bool ConsumeAndCheckTruthy() {
    const Span s = CaptureValueSpan();
    JsonCursor c(s);
    c.SkipWs();
    const char ch = c.Peek();
    if (ch == 'n') return false;  // null
    if (ch == 'f') return false;  // false
    if (ch == 't') return true;   // true
    if (ch == '[') {
      ++c.p_;
      c.SkipWs();
      return c.Peek() != ']';
    }
    if (ch == '{') {
      ++c.p_;
      c.SkipWs();
      return c.Peek() != '}';
    }
    if (ch == '"') {
      return (s.end - s.begin) > 2;
    }
    const double v = c.ParseDouble();
    return v != 0.0;
  }

 private:
  uint32_t ParseHex4() {
    if (end_ - p_ < 4) {
      ThrowImportError("malformed JSON: truncated \\u escape");
    }
    uint32_t val = 0;
    for (int i = 0; i < 4; ++i) {
      const int d = HexDigit(*p_++);
      if (d < 0) {
        ThrowImportError("malformed JSON: invalid hex digit in \\u escape");
      }
      val = (val << 4) | static_cast<uint32_t>(d);
    }
    return val;
  }

  const char* p_;
  const char* end_;
};

// Iterate over key/value pairs in a JSON object, calling fn(key_view, cursor).
// fn must consume the value from cursor.
template <typename Fn>
void ForEachObjectField(JsonCursor* cur, Fn&& fn) {
  cur->Expect('{');
  cur->SkipWs();
  if (cur->Peek() == '}') {
    cur->Expect('}');
    return;
  }
  std::string key_scratch;
  for (;;) {
    const std::string_view key = cur->ParseKeyView(&key_scratch);
    cur->Expect(':');
    fn(key, cur);
    cur->SkipWs();
    if (cur->Eof()) {
      ThrowImportError("malformed JSON: unterminated object");
    }
    if (cur->Peek() == ',') {
      cur->Expect(',');
    } else if (cur->Peek() == '}') {
      cur->Expect('}');
      return;
    } else {
      ThrowImportError("malformed JSON: expected ',' or '}' in object");
    }
  }
}

std::vector<std::string> ResolveAndValidateFeatureNames(
    int num_feature,
    const std::vector<std::string>* override_names,
    const std::vector<std::string>& model_names,
    bool require_all_nonempty_model_names) {
  if (num_feature <= 0) {
    ThrowImportError("converted model must have at least one feature");
  }
  std::vector<std::string> resolved;
  if (override_names != nullptr) {
    if (override_names->size() != static_cast<size_t>(num_feature)) {
      ThrowImportError("expected " + std::to_string(num_feature) +
                       " feature names, got " + std::to_string(override_names->size()));
    }
    resolved = *override_names;
  } else {
    bool use_model_names = (model_names.size() == static_cast<size_t>(num_feature));
    if (use_model_names && require_all_nonempty_model_names) {
      for (const auto& name : model_names) {
        if (name.empty()) {
          use_model_names = false;
          break;
        }
      }
    }
    if (use_model_names) {
      resolved = model_names;
    } else {
      resolved.reserve(static_cast<size_t>(num_feature));
      for (int i = 0; i < num_feature; ++i) {
        resolved.push_back("Column_" + std::to_string(i));
      }
    }
  }
  for (auto& name : resolved) {
    for (char& ch : name) {
      if (ch == ' ') {
        ch = '_';
      }
    }
    if (name.empty()) {
      ThrowImportError("feature names must be non-empty and contain no whitespace");
    }
    for (unsigned char ch : name) {
      if (IsAnyWhitespace(ch)) {
        ThrowImportError("feature names must be non-empty and contain no whitespace");
      }
    }
  }
  return resolved;
}

template <typename Scratch, typename Fn>
void ParallelForTreesWithScratch(size_t count, Fn&& fn) {
  const int n_threads = (count >= 16) ? std::max(1, OMP_NUM_THREADS()) : 1;
  if (n_threads <= 1) {
    Scratch scratch;
    for (size_t i = 0; i < count; ++i) {
      fn(i, &scratch);
    }
    return;
  }
  std::exception_ptr first_ex;
  std::mutex ex_mutex;
  #pragma omp parallel num_threads(n_threads)
  {
    Scratch scratch;
    #pragma omp for schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(count); ++i) {
      try {
        fn(static_cast<size_t>(i), &scratch);
      } catch (...) {
        std::lock_guard<std::mutex> lock(ex_mutex);
        if (first_ex == nullptr) {
          first_ex = std::current_exception();
        }
      }
    }
  }
  if (first_ex != nullptr) {
    std::rethrow_exception(first_ex);
  }
}

// ---------------------------------------------------------------------------
// XGBoost JSON import helpers
// ---------------------------------------------------------------------------

enum class XgbInverseLink {
  kIdentity = 0,
  kLogisticClamped = 1,
  kLogisticUnclamped = 2,
  kPoisson = 3,
};

struct XgbObjectiveInfo {
  std::string falcata_objective;
  int num_class = 1;
  int trees_per_iter = 1;
  XgbInverseLink inv_link = XgbInverseLink::kIdentity;
};

XgbObjectiveInfo MapXgbObjective(const std::string& xgb_obj,
                                 int num_class_raw,
                                 bool has_version,
                                 int ver_major,
                                 int ver_minor,
                                 size_t ver_len) {
  XgbObjectiveInfo out;
  if (xgb_obj == "reg:squarederror" || xgb_obj == "reg:linear") {
    out.falcata_objective = "regression";
    out.num_class = 1;
    out.trees_per_iter = 1;
    out.inv_link = XgbInverseLink::kIdentity;
    return out;
  }
  if (xgb_obj == "reg:squaredlogerror") {
    ThrowImportError("reg:squaredlogerror is not representable in Falcata");
  }
  if (xgb_obj == "binary:logistic" || xgb_obj == "reg:logistic") {
    const bool clamp_inner =
        !has_version || (ver_major > 3) || (ver_major == 3 && ver_len >= 2 && ver_minor >= 2);
    out.falcata_objective = "binary sigmoid:1";
    out.num_class = 1;
    out.trees_per_iter = 1;
    out.inv_link = clamp_inner ? XgbInverseLink::kLogisticClamped
                               : XgbInverseLink::kLogisticUnclamped;
    return out;
  }
  if (xgb_obj == "binary:logitraw") {
    out.falcata_objective = "regression";
    out.num_class = 1;
    out.trees_per_iter = 1;
    out.inv_link = XgbInverseLink::kIdentity;
    return out;
  }
  if (xgb_obj == "multi:softprob" || xgb_obj == "multi:softmax") {
    if (num_class_raw < 2) {
      ThrowImportError(xgb_obj + " needs num_class >= 2, got " + std::to_string(num_class_raw));
    }
    out.falcata_objective = "multiclass num_class:" + std::to_string(num_class_raw);
    out.num_class = num_class_raw;
    out.trees_per_iter = num_class_raw;
    out.inv_link = XgbInverseLink::kIdentity;
    return out;
  }
  if (xgb_obj == "count:poisson") {
    out.falcata_objective = "poisson";
    out.num_class = 1;
    out.trees_per_iter = 1;
    out.inv_link = XgbInverseLink::kPoisson;
    return out;
  }
  ThrowImportError(
      "XGBoost objective '" + xgb_obj + "' is not supported by from_xgboost(); "
      "supported: reg:squarederror, binary:logistic, reg:logistic, "
      "binary:logitraw, multi:softprob, multi:softmax, count:poisson");
}

double ApplyXgbInverseLink(XgbInverseLink link, double p) {
  switch (link) {
    case XgbInverseLink::kIdentity:
      return p;
    case XgbInverseLink::kLogisticClamped:
    case XgbInverseLink::kLogisticUnclamped: {
      const float eps = 1e-6f;
      float p32 = NarrowDoubleToFloat(p);
      const bool clamp_inner = (link == XgbInverseLink::kLogisticClamped);
      if (clamp_inner || !(0.0f < p32 && p32 < 1.0f)) {
        p32 = std::min(std::max(p32, eps), 1.0f - eps);
      }
      return static_cast<double>(-std::log(1.0f / p32 - 1.0f));
    }
    case XgbInverseLink::kPoisson:
      return std::log(std::max(p, 1e-12));
  }
  return p;
}

void ParseXgbBaseScore(JsonCursor* cur, std::vector<double>* out) {
  out->clear();
  cur->SkipWs();
  if (cur->ConsumeNull()) {
    out->push_back(0.0);
    return;
  }
  const char ch = cur->Peek();
  if (ch == '"') {
    const std::string s = cur->ParseString();
    size_t b = 0;
    size_t e = s.size();
    while (b < e && IsAsciiSpace(s[b])) ++b;
    while (e > b && IsAsciiSpace(s[e - 1])) --e;
    while (b < e && s[b] == '[') ++b;
    while (e > b && s[e - 1] == ']') --e;
    size_t pos = b;
    while (pos < e) {
      size_t comma = s.find(',', pos);
      if (comma == std::string::npos || comma > e) {
        comma = e;
      }
      size_t tb = pos;
      size_t te = comma;
      while (tb < te && IsAsciiSpace(s[tb])) ++tb;
      while (te > tb && IsAsciiSpace(s[te - 1])) --te;
      if (tb < te) {
        out->push_back(ParseDoubleRange(s.data() + tb, s.data() + te));
      }
      pos = (comma < e) ? (comma + 1) : e;
    }
    return;
  }
  if (ch == '[') {
    cur->Expect('[');
    cur->SkipWs();
    if (cur->Peek() == ']') {
      cur->Expect(']');
      return;
    }
    for (;;) {
      cur->SkipWs();
      if (cur->Peek() == '"') {
        const std::string s = cur->ParseString();
        size_t tb = 0;
        size_t te = s.size();
        while (tb < te && IsAsciiSpace(s[tb])) ++tb;
        while (te > tb && IsAsciiSpace(s[te - 1])) --te;
        out->push_back(ParseDoubleRange(s.data() + tb, s.data() + te));
      } else {
        out->push_back(cur->ParseDouble());
      }
      cur->SkipWs();
      if (cur->Peek() == ',') {
        cur->Expect(',');
      } else if (cur->Peek() == ']') {
        cur->Expect(']');
        return;
      } else {
        ThrowImportError("malformed JSON in base_score array");
      }
    }
  }
  out->push_back(cur->ParseDouble());
}

std::vector<size_t> ComputeXgbTreeOrder(
    bool has_indptr,
    const std::vector<int>& raw_indptr,
    const std::vector<int>& tree_info,
    int num_class,
    int num_parallel) {
  const size_t count = tree_info.size();
  std::vector<int> indptr;
  if (!has_indptr) {
    const int64_t trees_per_round =
        static_cast<int64_t>(num_class) * static_cast<int64_t>(num_parallel);
    if (trees_per_round <= 0 ||
        (count % static_cast<size_t>(trees_per_round)) != 0) {
      ThrowImportError("XGBoost tree count is inconsistent with class/parallel-tree metadata");
    }
    indptr.reserve(count / static_cast<size_t>(trees_per_round) + 1);
    for (size_t pos = 0; pos <= count; pos += static_cast<size_t>(trees_per_round)) {
      indptr.push_back(static_cast<int>(pos));
    }
  } else {
    indptr = raw_indptr;
  }
  if (indptr.empty() || indptr.front() != 0 ||
      static_cast<size_t>(indptr.back()) != count) {
    ThrowImportError("XGBoost iteration_indptr is malformed");
  }
  for (size_t k = 1; k < indptr.size(); ++k) {
    if (indptr[k - 1] >= indptr[k]) {
      ThrowImportError("XGBoost iteration_indptr is malformed");
    }
  }
  std::vector<size_t> ordered;
  ordered.reserve(count);
  std::vector<std::vector<size_t>> by_class(static_cast<size_t>(num_class));
  for (size_t r = 0; r + 1 < indptr.size(); ++r) {
    const int start = indptr[r];
    const int end = indptr[r + 1];
    for (auto& g : by_class) {
      g.clear();
    }
    for (int i = start; i < end; ++i) {
      const int cls = tree_info[static_cast<size_t>(i)];
      if (cls < 0 || cls >= num_class) {
        ThrowImportError("XGBoost tree_info class id " + std::to_string(cls) +
                         " is outside [0, " + std::to_string(num_class) + ")");
      }
      by_class[static_cast<size_t>(cls)].push_back(static_cast<size_t>(i));
    }
    for (int cls = 0; cls < num_class; ++cls) {
      if (static_cast<int>(by_class[static_cast<size_t>(cls)].size()) != num_parallel) {
        ThrowImportError("XGBoost iteration has unsupported or inconsistent parallel-tree metadata");
      }
    }
    for (int p = 0; p < num_parallel; ++p) {
      for (int cls = 0; cls < num_class; ++cls) {
        ordered.push_back(by_class[static_cast<size_t>(cls)][static_cast<size_t>(p)]);
      }
    }
  }
  return ordered;
}

struct XgbTreeScratch {
  struct Frame {
    int xgb_node;
    int lgb_idx;
    int stage;
  };
  std::vector<int> left;
  std::vector<int> right;
  std::vector<float> cond;
  std::vector<int> feat;
  std::vector<int8_t> default_left;
  std::vector<float> gain;
  std::vector<int> hess;
  std::vector<uint8_t> visited;
  std::vector<Frame> stack;
};

std::unique_ptr<Tree> ParseAndConvertXgbTree(Span tree_span,
                                             bool has_weight_drop,
                                             float weight_drop_f32,
                                             XgbTreeScratch* s) {
  auto& left = s->left;
  auto& right = s->right;
  auto& cond = s->cond;
  auto& feat = s->feat;
  auto& default_left = s->default_left;
  auto& gain = s->gain;
  auto& hess = s->hess;
  left.clear();
  right.clear();
  cond.clear();
  feat.clear();
  default_left.clear();
  gain.clear();
  hess.clear();
  bool has_left = false;
  bool has_right = false;
  bool has_cond = false;
  bool has_feat = false;
  bool has_default_left = false;
  bool has_gain = false;
  bool has_hess = false;

  JsonCursor cur(tree_span);
  ForEachObjectField(&cur, [&](std::string_view key, JsonCursor* c) {
    if (key == "left_children") {
      c->ParseIntArray(&left);
      has_left = true;
    } else if (key == "right_children") {
      c->ParseIntArray(&right);
      has_right = true;
    } else if (key == "split_conditions") {
      c->ParseFloatArray(&cond);
      has_cond = true;
    } else if (key == "split_indices") {
      c->ParseIntArray(&feat);
      has_feat = true;
    } else if (key == "default_left") {
      c->ParseBoolOrIntArray(&default_left);
      has_default_left = true;
    } else if (key == "loss_changes") {
      if (!c->ConsumeNull()) {
        c->ParseFloatArray(&gain);
        has_gain = !gain.empty();
      }
    } else if (key == "sum_hessian") {
      if (!c->ConsumeNull()) {
        c->ParseDoubleAsIntArray(&hess);
        has_hess = !hess.empty();
      }
    } else if (key == "split_type") {
      if (!c->ConsumeNull()) {
        c->Expect('[');
        c->SkipWs();
        if (c->Peek() == ']') {
          c->Expect(']');
        } else {
          for (;;) {
            if (c->ParseInt() != 0) {
              ThrowImportError(
                  "categorical splits are not supported by from_xgboost() yet "
                  "(the model uses XGBoost's native categorical features)");
            }
            c->SkipWs();
            if (c->Peek() == ',') {
              c->Expect(',');
            } else if (c->Peek() == ']') {
              c->Expect(']');
              break;
            } else {
              ThrowImportError("malformed JSON in split_type array");
            }
          }
        }
      }
    } else {
      c->SkipValue();
    }
  });

  if (!has_left || !has_right || !has_cond || !has_feat || !has_default_left) {
    ThrowImportError("XGBoost tree JSON is missing required node arrays");
  }
  const size_t n_nodes = left.size();
  if (n_nodes == 0 || right.size() != n_nodes || cond.size() != n_nodes ||
      feat.size() != n_nodes || default_left.size() != n_nodes) {
    ThrowImportError("XGBoost tree JSON node arrays have inconsistent lengths");
  }
  if (has_gain && gain.size() != n_nodes) {
    ThrowImportError("XGBoost tree JSON loss_changes length does not match node count");
  }
  if (has_hess && hess.size() != n_nodes) {
    ThrowImportError("XGBoost tree JSON sum_hessian length does not match node count");
  }

  // Single-leaf stump tree.
  if (left[0] == -1) {
    const float lv_f32 = has_weight_drop ? (cond[0] * weight_drop_f32) : cond[0];
    return ModelImport::TreeBuilder::MakeConstantTree(static_cast<double>(lv_f32));
  }

  const size_t est_internal = n_nodes / 2;
  const size_t est_leaves = est_internal + 1;
  std::vector<int> split_feature;
  std::vector<double> threshold;
  std::vector<int8_t> decision_type;
  std::vector<int> left_child;
  std::vector<int> right_child;
  std::vector<float> split_gain;
  std::vector<int> internal_count;
  std::vector<double> leaf_value;
  std::vector<int> leaf_count;

  split_feature.reserve(est_internal);
  threshold.reserve(est_internal);
  decision_type.reserve(est_internal);
  left_child.reserve(est_internal);
  right_child.reserve(est_internal);
  split_gain.reserve(est_internal);
  internal_count.reserve(est_internal);
  leaf_value.reserve(est_leaves);
  leaf_count.reserve(est_leaves);

  auto& visited = s->visited;
  visited.assign(n_nodes, 0);

  auto emit_internal_node = [&](int xgb_node) -> int {
    if (xgb_node < 0 || static_cast<size_t>(xgb_node) >= n_nodes) {
      ThrowImportError("XGBoost tree child index out of bounds");
    }
    if (visited[static_cast<size_t>(xgb_node)]) {
      ThrowImportError("XGBoost tree contains a cycle or shared node");
    }
    visited[static_cast<size_t>(xgb_node)] = 1;
    const int idx = static_cast<int>(split_feature.size());
    const size_t u = static_cast<size_t>(xgb_node);
    split_feature.push_back(feat[u]);
    const float thr_f32 = std::nextafterf(cond[u], -std::numeric_limits<float>::infinity());
    threshold.push_back(static_cast<double>(thr_f32));
    int8_t dt = static_cast<int8_t>(MissingType::NaN << 2);
    if (default_left[u] != 0) {
      dt |= kDefaultLeftMask;
    }
    decision_type.push_back(dt);
    split_gain.push_back(has_gain ? gain[u] : 0.0f);
    internal_count.push_back(has_hess ? hess[u] : 0);
    left_child.push_back(0);
    right_child.push_back(0);
    return idx;
  };

  auto emit_leaf_node = [&](int xgb_node) -> int {
    if (visited[static_cast<size_t>(xgb_node)]) {
      ThrowImportError("XGBoost tree contains a cycle or shared leaf");
    }
    visited[static_cast<size_t>(xgb_node)] = 1;
    const int leaf_idx = static_cast<int>(leaf_value.size());
    const size_t u = static_cast<size_t>(xgb_node);
    const float lv_f32 = has_weight_drop ? (cond[u] * weight_drop_f32) : cond[u];
    leaf_value.push_back(static_cast<double>(lv_f32));
    leaf_count.push_back(has_hess ? hess[u] : 0);
    return ~leaf_idx;
  };

  // Iterative pre-order DFS matching _TreeConverter._emit(0) node & leaf IDs.
  auto& stack = s->stack;
  stack.clear();
  const int root_idx = emit_internal_node(0);
  stack.push_back(XgbTreeScratch::Frame{0, root_idx, 0});

  while (!stack.empty()) {
    XgbTreeScratch::Frame& top = stack.back();
    const int child = (top.stage == 0)
        ? left[static_cast<size_t>(top.xgb_node)]
        : right[static_cast<size_t>(top.xgb_node)];
    const int cur_lgb_idx = top.lgb_idx;
    const bool is_left_side = (top.stage == 0);
    if (is_left_side) {
      top.stage = 1;
    } else {
      stack.pop_back();
    }

    if (child < 0 || static_cast<size_t>(child) >= n_nodes) {
      ThrowImportError("XGBoost tree child index out of bounds");
    }
    int ref = 0;
    if (left[static_cast<size_t>(child)] == -1) {
      ref = emit_leaf_node(child);
    } else {
      ref = emit_internal_node(child);
      stack.push_back(XgbTreeScratch::Frame{child, ref, 0});
    }
    if (is_left_side) {
      left_child[static_cast<size_t>(cur_lgb_idx)] = ref;
    } else {
      right_child[static_cast<size_t>(cur_lgb_idx)] = ref;
    }
  }

  return ModelImport::TreeBuilder::MakeTree(
      static_cast<int>(leaf_value.size()),
      std::move(split_feature),
      std::move(threshold),
      std::move(decision_type),
      std::move(left_child),
      std::move(right_child),
      std::move(leaf_value),
      std::move(leaf_count),
      std::move(split_gain),
      std::move(internal_count));
}

// ---------------------------------------------------------------------------
// CatBoost JSON import helpers
// ---------------------------------------------------------------------------

struct CatBoostSplit {
  int float_feature_index = 0;
  double border = 0.0;
};

std::string ParseCatBoostLossFromParamsSpan(Span params_span) {
  std::string loss;
  JsonCursor cur(params_span);
  cur.SkipWs();
  if (cur.Peek() != '{') {
    return loss;
  }
  ForEachObjectField(&cur, [&](std::string_view key, JsonCursor* c) {
    if (key == "loss_function") {
      c->SkipWs();
      if (c->ConsumeNull()) {
        return;
      }
      if (c->Peek() == '{') {
        ForEachObjectField(c, [&](std::string_view lk, JsonCursor* lc) {
          if (lk == "type") {
            lc->SkipWs();
            if (lc->ConsumeNull()) {
              return;
            }
            if (lc->Peek() == '"') {
              loss = lc->ParseString();
            } else {
              lc->SkipValue();
            }
          } else {
            lc->SkipValue();
          }
        });
      } else if (c->Peek() == '"') {
        loss = c->ParseString();
      } else {
        c->SkipValue();
      }
    } else {
      c->SkipValue();
    }
  });
  return loss;
}

std::string MapCatBoostObjective(const std::string& loss) {
  if (loss == "RMSE" || loss == "Quantile" || loss == "MAE" || loss == "LossFunctionChange") {
    return "regression";
  }
  if (loss == "Logloss") {
    return "binary sigmoid:1";
  }
  if (loss == "Poisson") {
    return "poisson";
  }
  ThrowImportError(
      "CatBoost loss_function '" + loss + "' is not supported by from_catboost(); "
      "supported: RMSE, MAE, Quantile, Logloss, Poisson");
}

struct CatBoostTreeScratch {
  std::vector<CatBoostSplit> splits;
};

std::unique_ptr<Tree> ParseAndConvertCatBoostTree(
    Span tree_span,
    const std::vector<uint8_t>& nan_left,
    double scale,
    CatBoostTreeScratch* s) {
  auto& splits = s->splits;
  splits.clear();
  std::vector<double> leaf_values;
  std::vector<int> leaf_weights;
  bool has_leaf_values = false;
  bool has_leaf_weights = false;

  JsonCursor cur(tree_span);
  ForEachObjectField(&cur, [&](std::string_view key, JsonCursor* c) {
    if (key == "splits") {
      if (!c->ConsumeNull()) {
        c->Expect('[');
        c->SkipWs();
        if (c->Peek() == ']') {
          c->Expect(']');
        } else {
          for (;;) {
            CatBoostSplit sp;
            std::string split_type = "FloatFeature";
            ForEachObjectField(c, [&](std::string_view sk, JsonCursor* sc) {
              if (sk == "split_type") {
                if (!sc->ConsumeNull()) {
                  split_type = sc->ParseString();
                }
              } else if (sk == "float_feature_index") {
                sp.float_feature_index = sc->ParseInt();
              } else if (sk == "border") {
                sp.border = sc->ParseDouble();
              } else {
                sc->SkipValue();
              }
            });
            if (split_type != "FloatFeature") {
              ThrowImportError(
                  "CatBoost split_type '" + split_type +
                  "' is not supported (numeric FloatFeature splits only)");
            }
            splits.push_back(sp);
            c->SkipWs();
            if (c->Peek() == ',') {
              c->Expect(',');
            } else if (c->Peek() == ']') {
              c->Expect(']');
              break;
            } else {
              ThrowImportError("malformed JSON in CatBoost splits array");
            }
          }
        }
      }
    } else if (key == "leaf_values") {
      c->ParseDoubleArray(&leaf_values);
      has_leaf_values = true;
    } else if (key == "leaf_weights") {
      if (!c->ConsumeNull()) {
        c->ParseDoubleAsIntArray(&leaf_weights);
        has_leaf_weights = !leaf_weights.empty();
      }
    } else {
      c->SkipValue();
    }
  });

  if (!has_leaf_values || leaf_values.empty()) {
    ThrowImportError("CatBoost oblivious tree is missing leaf_values");
  }
  if (splits.empty()) {
    return ModelImport::TreeBuilder::MakeConstantTree(leaf_values[0] * scale);
  }

  const int depth = static_cast<int>(splits.size());
  if (depth > 24) {
    ThrowImportError("CatBoost oblivious tree depth " + std::to_string(depth) +
                     " exceeds supported limit (24)");
  }
  const int n_leaf = 1 << depth;
  const int n_internal = n_leaf - 1;
  if (leaf_values.size() != static_cast<size_t>(n_leaf)) {
    ThrowImportError(
        "expected " + std::to_string(n_leaf) + " leaves for a depth-" +
        std::to_string(depth) + " oblivious tree, got " +
        std::to_string(leaf_values.size()) +
        " -- multiclass CatBoost models are not supported yet");
  }

  std::vector<int> split_feature(static_cast<size_t>(n_internal));
  std::vector<double> threshold(static_cast<size_t>(n_internal));
  std::vector<int8_t> decision_type(static_cast<size_t>(n_internal));
  std::vector<int> left_child(static_cast<size_t>(n_internal));
  std::vector<int> right_child(static_cast<size_t>(n_internal));
  std::vector<float> split_gain(static_cast<size_t>(n_internal), 0.0f);
  std::vector<int> internal_count(static_cast<size_t>(n_internal), 0);

  // Level-order (BFS) unrolling: root tests splits[depth - 1], level L tests
  // splits[depth - 1 - L], matching CatBoost's bit-indexed leaf order exactly.
  const int num_nan_entries = static_cast<int>(nan_left.size());
  for (int level = 0; level < depth; ++level) {
    const CatBoostSplit& sp = splits[static_cast<size_t>(depth - 1 - level)];
    const int feat = sp.float_feature_index;
    const double thr = sp.border;
    const bool nl = (feat >= 0 && feat < num_nan_entries)
        ? (nan_left[static_cast<size_t>(feat)] != 0)
        : true;
    const int8_t dt = static_cast<int8_t>(
        (MissingType::NaN << 2) | (nl ? kDefaultLeftMask : 0));
    const int level_start = (1 << level) - 1;
    const int level_end = (1 << (level + 1)) - 1;
    for (int node = level_start; node < level_end; ++node) {
      const size_t u = static_cast<size_t>(node);
      split_feature[u] = feat;
      threshold[u] = thr;
      decision_type[u] = dt;
      const int lc = 2 * node + 1;
      const int rc = 2 * node + 2;
      left_child[u] = (lc < n_internal) ? lc : ~(lc - n_internal);
      right_child[u] = (rc < n_internal) ? rc : ~(rc - n_internal);
    }
  }

  for (double& lv : leaf_values) {
    lv *= scale;
  }
  if (!has_leaf_weights) {
    leaf_weights.assign(static_cast<size_t>(n_leaf), 0);
  } else if (leaf_weights.size() != static_cast<size_t>(n_leaf)) {
    leaf_weights.resize(static_cast<size_t>(n_leaf), 0);
  }

  return ModelImport::TreeBuilder::MakeTree(
      n_leaf,
      std::move(split_feature),
      std::move(threshold),
      std::move(decision_type),
      std::move(left_child),
      std::move(right_child),
      std::move(leaf_values),
      std::move(leaf_weights),
      std::move(split_gain),
      std::move(internal_count));
}

}  // namespace

bool GBDT::LoadModelFromXGBoostJson(
    const char* buffer,
    size_t len,
    const std::vector<std::string>* feature_names) {
  if (buffer == nullptr || len == 0) {
    ThrowImportError("XGBoost JSON buffer is empty");
  }

  // 1. Parse top-level object: extract version and learner span.
  bool has_version = false;
  int ver_major = 0;
  int ver_minor = 0;
  size_t ver_len = 0;
  Span learner_span;

  JsonCursor root(buffer, buffer + len);
  root.SkipWs();
  const Span root_span{root.ptr(), buffer + len};
  ForEachObjectField(&root, [&](std::string_view key, JsonCursor* c) {
    if (key == "version") {
      if (c->ConsumeNull()) {
        return;
      }
      if (c->Peek() == '[') {
        std::vector<int> ver;
        c->ParseIntArray(&ver);
        if (!ver.empty()) {
          has_version = true;
          ver_len = ver.size();
          ver_major = ver[0];
          ver_minor = ver.size() >= 2 ? ver[1] : 0;
        }
      } else {
        c->SkipValue();
      }
    } else if (key == "learner") {
      learner_span = c->CaptureValueSpan();
    } else {
      c->SkipValue();
    }
  });
  root.SkipWs();
  if (!root.Eof()) {
    ThrowImportError("malformed JSON: unexpected trailing characters after root object");
  }
  if (!learner_span.valid()) {
    learner_span = root_span;
  }

  // 2. Parse learner section.
  Span gb_span;
  Span mp_span;
  Span obj_span;
  std::vector<std::string> model_feature_names;

  JsonCursor learner_cur(learner_span);
  ForEachObjectField(&learner_cur, [&](std::string_view key, JsonCursor* c) {
    if (key == "gradient_booster") {
      gb_span = c->CaptureValueSpan();
    } else if (key == "learner_model_param") {
      mp_span = c->CaptureValueSpan();
    } else if (key == "objective") {
      obj_span = c->CaptureValueSpan();
    } else if (key == "feature_names") {
      if (!c->ConsumeNull()) {
        c->ParseStringArray(&model_feature_names);
      }
    } else {
      c->SkipValue();
    }
  });

  if (!gb_span.valid()) {
    ThrowImportError("XGBoost JSON is missing 'gradient_booster'");
  }
  if (!mp_span.valid()) {
    ThrowImportError("XGBoost JSON is missing 'learner_model_param'");
  }
  if (!obj_span.valid()) {
    ThrowImportError("XGBoost JSON is missing 'objective'");
  }

  // 3. Parse gradient_booster (handling pre-3.4 and >=3.4 DART layouts).
  std::string gb_name;
  Span gbtree_span;
  Span model_span;
  bool has_weight_drop = false;
  std::vector<double> weight_drop;

  auto parse_gb = [&](Span span, bool allow_dart_unwrap) {
    gb_name.clear();
    gbtree_span = Span{};
    model_span = Span{};
    JsonCursor c(span);
    ForEachObjectField(&c, [&](std::string_view key, JsonCursor* f) {
      if (key == "name") {
        if (!f->ConsumeNull()) {
          gb_name = f->ParseString();
        }
      } else if (key == "gbtree" && allow_dart_unwrap) {
        if (!f->ConsumeNull()) {
          f->SkipWs();
          if (f->Peek() == '{') {
            gbtree_span = f->CaptureValueSpan();
          } else {
            f->SkipValue();
          }
        }
      } else if (key == "weight_drop" && allow_dart_unwrap) {
        if (!f->ConsumeNull()) {
          f->ParseDoubleArray(&weight_drop);
          has_weight_drop = true;
        }
      } else if (key == "model") {
        model_span = f->CaptureValueSpan();
      } else {
        f->SkipValue();
      }
    });
  };

  parse_gb(gb_span, true);
  if (gb_name == "dart" && gbtree_span.valid()) {
    parse_gb(gbtree_span, false);
  }
  if (gb_name != "gbtree") {
    ThrowImportError("only XGBoost 'gbtree' and 'dart' models can be converted, got '" +
                     gb_name + "'");
  }
  if (!model_span.valid()) {
    ThrowImportError("XGBoost JSON is missing 'gradient_booster.model'");
  }

  // 4. Parse learner_model_param.
  bool has_num_feature = false;
  int num_feature = 0;
  int num_class_raw = 0;
  int num_target = 1;
  bool has_base_score = false;
  std::vector<double> base_scores;

  JsonCursor mp_cur(mp_span);
  ForEachObjectField(&mp_cur, [&](std::string_view key, JsonCursor* c) {
    if (key == "num_feature") {
      num_feature = c->ParseIntOrString(0);
      has_num_feature = true;
    } else if (key == "num_class") {
      num_class_raw = c->ParseIntOrString(0);
    } else if (key == "num_target") {
      num_target = c->ParseIntOrString(1);
    } else if (key == "base_score") {
      ParseXgbBaseScore(c, &base_scores);
      has_base_score = true;
    } else {
      c->SkipValue();
    }
  });
  if (!has_num_feature) {
    ThrowImportError("XGBoost JSON is missing 'num_feature'");
  }
  if (num_target != 1) {
    ThrowImportError("multi-target XGBoost trees are not supported");
  }
  if (!has_base_score) {
    base_scores.assign(1, 0.0);
  }

  // 5. Parse objective name and map objective + base_score.
  std::string xgb_obj;
  JsonCursor obj_cur(obj_span);
  ForEachObjectField(&obj_cur, [&](std::string_view key, JsonCursor* c) {
    if (key == "name") {
      if (!c->ConsumeNull()) {
        xgb_obj = c->ParseString();
      }
    } else {
      c->SkipValue();
    }
  });

  const XgbObjectiveInfo obj_info = MapXgbObjective(
      xgb_obj, num_class_raw, has_version, ver_major, ver_minor, ver_len);

  std::vector<double> base_margins;
  base_margins.reserve(base_scores.size());
  for (double bs : base_scores) {
    base_margins.push_back(ApplyXgbInverseLink(obj_info.inv_link, bs));
  }
  if (base_margins.size() == 1) {
    const double margin = base_margins[0];
    base_margins.assign(static_cast<size_t>(obj_info.trees_per_iter), margin);
  } else if (base_margins.size() != static_cast<size_t>(obj_info.trees_per_iter)) {
    ThrowImportError(
        "base_score has " + std::to_string(base_margins.size()) + " entries for " +
        std::to_string(obj_info.trees_per_iter) + " outputs; cannot map it");
  }

  // 6. Scan gradient_booster.model (collecting tree spans without parsing tree internals yet).
  bool has_trees = false;
  std::vector<Span> tree_spans;
  bool has_tree_info = false;
  std::vector<int> tree_info;
  bool has_indptr = false;
  std::vector<int> iteration_indptr;
  int num_parallel = 1;

  JsonCursor model_cur(model_span);
  ForEachObjectField(&model_cur, [&](std::string_view key, JsonCursor* c) {
    if (key == "trees") {
      c->ScanArrayElementSpans(&tree_spans);
      has_trees = true;
    } else if (key == "tree_info") {
      if (!c->ConsumeNull()) {
        c->ParseIntArray(&tree_info);
        has_tree_info = true;
      }
    } else if (key == "iteration_indptr") {
      if (!c->ConsumeNull()) {
        c->ParseIntArray(&iteration_indptr);
        has_indptr = true;
      }
    } else if (key == "weight_drop") {
      if (has_weight_drop) {
        c->SkipValue();
      } else if (!c->ConsumeNull()) {
        c->ParseDoubleArray(&weight_drop);
        has_weight_drop = true;
      }
    } else if (key == "gbtree_model_param") {
      if (!c->ConsumeNull()) {
        ForEachObjectField(c, [&](std::string_view pk, JsonCursor* pc) {
          if (pk == "num_parallel_tree") {
            num_parallel = pc->ParseIntOrString(1);
          } else {
            pc->SkipValue();
          }
        });
      }
    } else {
      c->SkipValue();
    }
  });

  if (!has_trees) {
    ThrowImportError("XGBoost JSON is missing 'gradient_booster.model.trees'");
  }
  const size_t num_trees = tree_spans.size();
  if (!has_tree_info) {
    tree_info.assign(num_trees, 0);
  }
  if (tree_info.size() != num_trees) {
    ThrowImportError("XGBoost tree_info length does not match the number of trees");
  }
  if (num_parallel < 1) {
    ThrowImportError("XGBoost num_parallel_tree must be positive");
  }
  const std::vector<size_t> order = ComputeXgbTreeOrder(
      has_indptr, iteration_indptr, tree_info, obj_info.trees_per_iter, num_parallel);

  if (has_weight_drop && weight_drop.size() != num_trees) {
    ThrowImportError("XGBoost weight_drop has " + std::to_string(weight_drop.size()) +
                     " entries for " + std::to_string(num_trees) + " trees");
  }

  // 7. Build constant base-score trees + parse & convert XGBoost trees in parallel.
  const bool emit_base_trees = std::any_of(
      base_margins.begin(), base_margins.end(), [](double v) { return v != 0.0; });
  const size_t base_offset = emit_base_trees ? base_margins.size() : 0;
  std::vector<std::unique_ptr<Tree>> parsed_trees(base_offset + order.size());
  if (emit_base_trees) {
    for (size_t i = 0; i < base_margins.size(); ++i) {
      parsed_trees[i] = ModelImport::TreeBuilder::MakeConstantTree(base_margins[i]);
    }
  }

  ParallelForTreesWithScratch<XgbTreeScratch>(
      order.size(), [&](size_t idx, XgbTreeScratch* scratch) {
        const size_t src_idx = order[idx];
        const float w_f32 = has_weight_drop ? NarrowDoubleToFloat(weight_drop[src_idx]) : 1.0f;
        parsed_trees[base_offset + idx] =
            ParseAndConvertXgbTree(tree_spans[src_idx], has_weight_drop, w_f32, scratch);
      });

  // 8. Validate feature names and populate GBDT state directly.
  std::vector<std::string> resolved_names = ResolveAndValidateFeatureNames(
      num_feature, feature_names, model_feature_names, false);

  std::unique_ptr<ObjectiveFunction> new_obj(
      ObjectiveFunction::CreateObjectiveFunction(ParseObjectiveAlias(obj_info.falcata_objective)));
  if (new_obj != nullptr && new_obj->NumPredictOneRow() != obj_info.num_class) {
    ThrowImportError("Model metadata is inconsistent: objective '" + obj_info.falcata_objective +
                     "' predicts " + std::to_string(new_obj->NumPredictOneRow()) +
                     " outputs but num_class=" + std::to_string(obj_info.num_class));
  }

  models_.clear();
  InvalidateFlatForest();
  falb_without_stats_ = false;
  falb_without_diagnostics_ = false;
  num_class_ = obj_info.num_class;
  num_tree_per_iteration_ = obj_info.trees_per_iter;
  label_idx_ = 0;
  max_feature_idx_ = num_feature - 1;
  average_output_ = false;
  feature_names_ = std::move(resolved_names);
  monotone_constraints_.clear();
  feature_infos_.assign(static_cast<size_t>(num_feature), "none");
  loaded_objective_ = std::move(new_obj);
  objective_function_ = loaded_objective_.get();
  models_ = std::move(parsed_trees);

  ValidateLeafValueDimensions();
  ResetLazyShrinkage();
  InvalidateFlatForest();
  num_iteration_for_pred_ = static_cast<int>(models_.size()) / num_tree_per_iteration_;
  num_init_iteration_ = num_iteration_for_pred_;
  boost_from_average_bias_.clear();
  shrink_factors_.clear();
  start_iteration_for_pred_ = 0;
  iter_ = 0;
  models_initialized_ = false;
  linear_tree_ = false;
  loaded_parameter_.clear();
  parser_config_str_.clear();
  return true;
}

bool GBDT::LoadModelFromCatBoostJson(
    const char* buffer,
    size_t len,
    const std::vector<std::string>* feature_names) {
  if (buffer == nullptr || len == 0) {
    ThrowImportError("CatBoost JSON buffer is empty");
  }

  bool has_oblivious_trees = false;
  std::vector<Span> tree_spans;
  Span features_info_span;
  Span model_info_span;
  bool has_scale_and_bias = false;
  double scale = 1.0;
  std::vector<double> bias_list{0.0};

  JsonCursor root(buffer, buffer + len);
  ForEachObjectField(&root, [&](std::string_view key, JsonCursor* c) {
    if (key == "oblivious_trees") {
      if (!c->ConsumeNull()) {
        c->ScanArrayElementSpans(&tree_spans);
        has_oblivious_trees = true;
      }
    } else if (key == "features_info") {
      if (!c->ConsumeNull()) {
        features_info_span = c->CaptureValueSpan();
      }
    } else if (key == "model_info") {
      if (!c->ConsumeNull()) {
        model_info_span = c->CaptureValueSpan();
      }
    } else if (key == "scale_and_bias") {
      if (!c->ConsumeNull()) {
        c->Expect('[');
        c->SkipWs();
        if (c->Peek() == ']') {
          c->Expect(']');
        } else {
          has_scale_and_bias = true;
          scale = c->ParseDouble();
          c->Expect(',');
          c->SkipWs();
          bias_list.clear();
          if (c->Peek() == '[') {
            c->ParseDoubleArray(&bias_list);
          } else {
            bias_list.push_back(c->ParseDouble());
          }
          c->Expect(']');
        }
      }
    } else {
      c->SkipValue();
    }
  });
  root.SkipWs();
  if (!root.Eof()) {
    ThrowImportError("malformed JSON: unexpected trailing characters after root object");
  }

  if (!has_oblivious_trees) {
    ThrowImportError(
        "only CatBoost models with oblivious (symmetric) trees can be "
        "converted; this model has no 'oblivious_trees' section");
  }

  // 2. Parse features_info.
  // Preserve exact check priority from importers.py.
  static constexpr const char* kUnsupportedKeys[5] = {
      "categorical_features",
      "ctr_features",
      "ctrs",
      "text_features",
      "embedding_features",
  };
  bool unsupported_present[5] = {false, false, false, false, false};

  struct FloatFeatureMeta {
    int flat_feature_index = -1;
    bool nan_left = true;
    std::string feature_id;
  };
  std::vector<FloatFeatureMeta> float_features;

  if (features_info_span.valid()) {
    JsonCursor fi_cur(features_info_span);
    ForEachObjectField(&fi_cur, [&](std::string_view key, JsonCursor* c) {
      for (int k = 0; k < 5; ++k) {
        if (key == kUnsupportedKeys[k]) {
          if (c->ConsumeAndCheckTruthy()) {
            unsupported_present[k] = true;
          }
          return;
        }
      }
      if (key == "float_features") {
        if (!c->ConsumeNull()) {
          c->Expect('[');
          c->SkipWs();
          if (c->Peek() == ']') {
            c->Expect(']');
          } else {
            for (;;) {
              FloatFeatureMeta meta;
              std::string treatment = "AsIs";
              ForEachObjectField(c, [&](std::string_view fk, JsonCursor* fc) {
                if (fk == "flat_feature_index") {
                  meta.flat_feature_index = fc->ParseInt();
                } else if (fk == "nan_value_treatment") {
                  if (!fc->ConsumeNull()) {
                    treatment = fc->ParseString();
                  }
                } else if (fk == "feature_id") {
                  if (!fc->ConsumeNull()) {
                    meta.feature_id = fc->ParseString();
                  }
                } else {
                  fc->SkipValue();
                }
              });
              meta.nan_left = (treatment != "AsTrue");
              float_features.push_back(std::move(meta));
              c->SkipWs();
              if (c->Peek() == ',') {
                c->Expect(',');
              } else if (c->Peek() == ']') {
                c->Expect(']');
                break;
              } else {
                ThrowImportError("malformed JSON in CatBoost float_features");
              }
            }
          }
        }
      } else {
        c->SkipValue();
      }
    });
  }

  for (int k = 0; k < 5; ++k) {
    if (unsupported_present[k]) {
      ThrowImportError(
          std::string("CatBoost models using ") + kUnsupportedKeys[k] +
          " are not supported by from_catboost() (numeric features only)");
    }
  }

  int max_flat_idx = -1;
  for (const auto& f : float_features) {
    if (f.flat_feature_index > max_flat_idx) {
      max_flat_idx = f.flat_feature_index;
    }
  }
  const int num_feature = 1 + max_flat_idx;
  std::vector<uint8_t> nan_left(static_cast<size_t>(std::max(0, num_feature)), 1);
  std::vector<std::string> model_feature_names;
  model_feature_names.reserve(float_features.size());
  for (const auto& f : float_features) {
    if (f.flat_feature_index >= 0 && f.flat_feature_index < num_feature) {
      nan_left[static_cast<size_t>(f.flat_feature_index)] = f.nan_left ? 1 : 0;
    }
    model_feature_names.push_back(f.feature_id);
  }

  // 3. Parse model_info -> params -> loss_function.
  std::string loss;
  if (model_info_span.valid()) {
    JsonCursor mi_cur(model_info_span);
    ForEachObjectField(&mi_cur, [&](std::string_view key, JsonCursor* c) {
      if (key == "params") {
        c->SkipWs();
        if (c->ConsumeNull()) {
          return;
        }
        if (c->Peek() == '"') {
          const std::string params_str = c->ParseString();
          try {
            loss = ParseCatBoostLossFromParamsSpan(
                Span{params_str.data(), params_str.data() + params_str.size()});
          } catch (const std::invalid_argument&) {
            loss.clear();
          }
        } else if (c->Peek() == '{') {
          const Span ps = c->CaptureValueSpan();
          loss = ParseCatBoostLossFromParamsSpan(ps);
        } else {
          c->SkipValue();
        }
      } else {
        c->SkipValue();
      }
    });
  }
  const std::string objective = MapCatBoostObjective(loss);

  // 4. Validate scale_and_bias.
  if (!has_scale_and_bias) {
    scale = 1.0;
    bias_list.assign(1, 0.0);
  }
  if (bias_list.size() != 1) {
    ThrowImportError("multiclass CatBoost models are not supported yet");
  }
  const double bias = bias_list[0];

  // 5. Convert oblivious trees in parallel.
  const size_t base_offset = (bias != 0.0) ? 1 : 0;
  std::vector<std::unique_ptr<Tree>> parsed_trees(base_offset + tree_spans.size());
  if (bias != 0.0) {
    parsed_trees[0] = ModelImport::TreeBuilder::MakeConstantTree(bias);
  }

  ParallelForTreesWithScratch<CatBoostTreeScratch>(
      tree_spans.size(), [&](size_t idx, CatBoostTreeScratch* scratch) {
        parsed_trees[base_offset + idx] =
            ParseAndConvertCatBoostTree(tree_spans[idx], nan_left, scale, scratch);
      });

  // 6. Validate feature names and populate GBDT state directly.
  std::vector<std::string> resolved_names = ResolveAndValidateFeatureNames(
      num_feature, feature_names, model_feature_names, true);

  std::unique_ptr<ObjectiveFunction> new_obj(
      ObjectiveFunction::CreateObjectiveFunction(ParseObjectiveAlias(objective)));
  if (new_obj != nullptr && new_obj->NumPredictOneRow() != 1) {
    ThrowImportError("Model metadata is inconsistent for CatBoost objective '" + objective + "'");
  }

  models_.clear();
  InvalidateFlatForest();
  falb_without_stats_ = false;
  falb_without_diagnostics_ = false;
  num_class_ = 1;
  num_tree_per_iteration_ = 1;
  label_idx_ = 0;
  max_feature_idx_ = num_feature - 1;
  average_output_ = false;
  feature_names_ = std::move(resolved_names);
  monotone_constraints_.clear();
  feature_infos_.assign(static_cast<size_t>(num_feature), "none");
  loaded_objective_ = std::move(new_obj);
  objective_function_ = loaded_objective_.get();
  models_ = std::move(parsed_trees);

  ValidateLeafValueDimensions();
  ResetLazyShrinkage();
  InvalidateFlatForest();
  num_iteration_for_pred_ = static_cast<int>(models_.size()) / num_tree_per_iteration_;
  num_init_iteration_ = num_iteration_for_pred_;
  boost_from_average_bias_.clear();
  shrink_factors_.clear();
  start_iteration_for_pred_ = 0;
  iter_ = 0;
  models_initialized_ = false;
  linear_tree_ = false;
  loaded_parameter_.clear();
  parser_config_str_.clear();
  return true;
}

}  // namespace Falcata
