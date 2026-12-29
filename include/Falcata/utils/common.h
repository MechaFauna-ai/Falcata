/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_COMMON_H_
#define FALCATA_INCLUDE_FALCATA_UTILS_COMMON_H_

#include <Falcata/export.h>
#include <Falcata/utils/json11.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <limits>
#include <string>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iterator>
#include <map>
#include <memory>
#include <new>
#include <sstream>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#pragma intrinsic(_BitScanReverse)
#endif

// The build defines MM_MALLOC when <mm_malloc.h> works, but code compiled against these headers without the
// build's definitions has to find it too: with the fallback macros below, an <mm_malloc.h> that a system
// header pulls in later (GCC 15's <random> does whenever SSE3 is enabled) has its _mm_malloc expanded into a
// second, static definition of malloc that does not compile ("declared 'extern' and later 'static'").
#if defined(__has_include)
#if __has_include(<mm_malloc.h>)
#define FALCATA_HAS_MM_MALLOC_H
#endif
#endif

#if defined(_MSC_VER)
#include <malloc.h>
#elif MM_MALLOC || defined(FALCATA_HAS_MM_MALLOC_H)
#include <mm_malloc.h>
// https://gcc.gnu.org/onlinedocs/cpp/Common-Predefined-Macros.html
// https://www.oreilly.com/library/view/mac-os-x/0596003560/ch05s01s02.html
#elif defined(__GNUC__) && defined(HAVE_MALLOC_H)
  #include <malloc.h>
  #define _mm_malloc(a, b) memalign(b, a)
  #define _mm_free(a) free(a)
#elif defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <stdlib.h>
static inline void* falcata_posix_mm_malloc(size_t size, size_t align) {
  if (align == 0 || (align & (align - 1)) != 0) {
    return nullptr;
  }
  if (align < sizeof(void*)) {
    align = sizeof(void*);
  }
  void* ptr = nullptr;
  return (posix_memalign(&ptr, align, size) == 0) ? ptr : nullptr;
}
#define _mm_malloc(a, b) falcata_posix_mm_malloc((a), (b))
#define _mm_free(a) free(a)
#else
#include <stdlib.h>
#define _mm_malloc(a, b) malloc(a)
#define _mm_free(a) free(a)
#endif

namespace Falcata {

namespace Common {

using json11_internal_lightgbm::Json;

/*!
* Imbues the stream with the C locale.
*/
static void C_stringstream(std::stringstream &ss) {
  ss.imbue(std::locale::classic());
  // An insertion that fails to allocate only sets badbit by default, and the
  // stream then drops everything after it: a model serialized under memory
  // pressure came back truncated with no error. With badbit in the mask the
  // original exception (std::bad_alloc) propagates instead.
  ss.exceptions(std::ios::badbit);
}

inline static std::string Trim(std::string str) {
  if (str.empty()) {
    return str;
  }
  str.erase(str.find_last_not_of(" \f\n\r\t\v") + 1);
  str.erase(0, str.find_first_not_of(" \f\n\r\t\v"));
  return str;
}

inline static std::string RemoveQuotationSymbol(std::string str) {
  if (str.empty()) {
    return str;
  }
  str.erase(str.find_last_not_of("'\"") + 1);
  str.erase(0, str.find_first_not_of("'\""));
  return str;
}

inline static bool StartsWith(const std::string& str, const std::string prefix) {
  if (str.substr(0, prefix.size()) == prefix) {
    return true;
  } else {
    return false;
  }
}

inline static std::vector<std::string> Split(const char* c_str, char delimiter) {
  std::vector<std::string> ret;
  std::string str(c_str);
  size_t i = 0;
  size_t pos = 0;
  while (pos < str.length()) {
    if (str[pos] == delimiter) {
      if (i < pos) {
        ret.push_back(str.substr(i, pos - i));
      }
      ++pos;
      i = pos;
    } else {
      ++pos;
    }
  }
  if (i < pos) {
    ret.push_back(str.substr(i));
  }
  return ret;
}

inline static std::vector<std::string> SplitBrackets(const char* c_str, char left_delimiter, char right_delimiter) {
  std::vector<std::string> ret;
  std::string str(c_str);
  size_t i = 0;
  size_t pos = 0;
  bool open = false;
  while (pos < str.length()) {
    if (str[pos] == left_delimiter) {
      open = true;
      ++pos;
      i = pos;
    } else if (str[pos] == right_delimiter && open) {
      if (i < pos) {
        ret.push_back(str.substr(i, pos - i));
      }
      open = false;
      ++pos;
    } else {
      ++pos;
    }
  }
  return ret;
}

inline static std::vector<std::string> Split(const char* c_str, const char* delimiters) {
  std::vector<std::string> ret;
  std::string str(c_str);
  size_t i = 0;
  size_t pos = 0;
  while (pos < str.length()) {
    bool met_delimiters = false;
    for (int j = 0; delimiters[j] != '\0'; ++j) {
      if (str[pos] == delimiters[j]) {
        met_delimiters = true;
        break;
      }
    }
    if (met_delimiters) {
      if (i < pos) {
        ret.push_back(str.substr(i, pos - i));
      }
      ++pos;
      i = pos;
    } else {
      ++pos;
    }
  }
  if (i < pos) {
    ret.push_back(str.substr(i));
  }
  return ret;
}

inline static std::string GetFromParserConfig(std::string config_str, std::string key) {
  // parser config should follow json format.
  std::string err;
  Json config_json = Json::parse(config_str, &err);
  if (!err.empty()) {
    Log::Fatal("Invalid parser config: %s. Please check if follow json format.", err.c_str());
  }
  return config_json[key].string_value();
}

inline static std::string SaveToParserConfig(std::string config_str, std::string key, std::string value) {
  std::string err;
  Json config_json = Json::parse(config_str, &err);
  if (!err.empty()) {
    Log::Fatal("Invalid parser config: %s. Please check if follow json format.", err.c_str());
  }
  CHECK(config_json.is_object());
  std::map<std::string, Json> config_map = config_json.object_items();
  config_map.insert(std::pair<std::string, Json>(key, Json(value)));
  return Json(config_map).dump();
}

template<typename T>
inline static const char* Atoi(const char* p, T* out) {
  static_assert(std::is_integral<T>::value, "Atoi parses integers");
  bool negative = false;
  while (*p == ' ') {
    ++p;
  }
  if (*p == '-') {
    negative = true;
    ++p;
  } else if (*p == '+') {
    ++p;
  }
  // Accumulate the magnitude unsigned and saturate at T's range: a long
  // digit string in a model or config file used to overflow T, which is
  // undefined behaviour, and silently wrapped to an arbitrary value.
  using U = unsigned long long;  // NOLINT(runtime/int): widest standard unsigned
  const U max_magnitude =
      (negative && std::is_signed<T>::value)
          ? static_cast<U>(std::numeric_limits<T>::max()) + 1
          : static_cast<U>(std::numeric_limits<T>::max());
  U value = 0;
  for (; *p >= '0' && *p <= '9'; ++p) {
    const U digit = static_cast<U>(*p - '0');
    value = value > (max_magnitude - digit) / 10 ? max_magnitude : value * 10 + digit;
  }
  if (!negative) {
    *out = static_cast<T>(value);
  } else if (std::is_signed<T>::value) {
    *out = value == max_magnitude ? std::numeric_limits<T>::min()
                                  : static_cast<T>(-static_cast<long long>(value));  // NOLINT(runtime/int)
  } else {
    *out = static_cast<T>(U(0) - value);  // modular, as the old sign * value was
  }
  while (*p == ' ') {
    ++p;
  }
  return p;
}

template<typename T>
inline static double Pow(T base, int power) {
  if (power < 0) {
    return 1.0 / Pow(base, -power);
  } else if (power == 0) {
    return 1;
  } else if (power % 2 == 0) {
    return Pow(base*base, power / 2);
  } else if (power % 3 == 0) {
    return Pow(base*base*base, power / 3);
  } else {
    return base * Pow(base, power - 1);
  }
}

inline static const char* Atof(const char* p, double* out) {
  int frac;
  double sign, value, scale;
  *out = NAN;
  // Skip leading white space, if any.
  while (*p == ' ') {
    ++p;
  }
  // Get sign, if any.
  sign = 1.0;
  if (*p == '-') {
    sign = -1.0;
    ++p;
  } else if (*p == '+') {
    ++p;
  }

  // is a number
  if ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E') {
    // Get digits before decimal point or exponent, if any.
    for (value = 0.0; *p >= '0' && *p <= '9'; ++p) {
      value = value * 10.0 + (*p - '0');
    }

    // Get digits after decimal point, if any.
    if (*p == '.') {
      double right = 0.0;
      int nn = 0;
      ++p;
      // Past 308 fraction digits both right and 10^nn overflow to inf and
      // their quotient was NaN, so a long but finite literal read as a missing
      // value. Such digits are worth < 1e-308: consume them without adding.
      while (*p >= '0' && *p <= '9') {
        if (nn < 308) {
          right = (*p - '0') + right * 10.0;
          ++nn;
        }
        ++p;
      }
      value += right / Pow(10.0, nn);
    }

    // Handle exponent, if any.
    frac = 0;
    scale = 1.0;
    if ((*p == 'e') || (*p == 'E')) {
      uint32_t expon;
      // Get sign of exponent, if any.
      ++p;
      if (*p == '-') {
        frac = 1;
        ++p;
      } else if (*p == '+') {
        ++p;
      }
      // Get digits of exponent, if any.
      // saturate: in uint32 a long exponent wrapped back below the 308 clamp,
      // so 1e4294967296 parsed as 1
      for (expon = 0; *p >= '0' && *p <= '9'; ++p) {
        if (expon <= 308) {
          expon = expon * 10 + (*p - '0');
        }
      }
      if (expon > 308) expon = 308;
      // Calculate scaling factor.
      while (expon >= 50) {
        scale *= 1E50;
        expon -= 50;
      }
      while (expon >= 8) {
        scale *= 1E8;
        expon -= 8;
      }
      while (expon > 0) {
        scale *= 10.0;
        expon -= 1;
      }
    }
    // Return signed and scaled floating point result.
    *out = sign * (frac ? (value / scale) : (value * scale));
  } else {
    size_t cnt = 0;
    while (*(p + cnt) != '\0' && *(p + cnt) != ' '
           && *(p + cnt) != '\t' && *(p + cnt) != ','
           && *(p + cnt) != '\n' && *(p + cnt) != '\r'
           && *(p + cnt) != ':') {
      ++cnt;
    }
    if (cnt > 0) {
      std::string tmp_str(p, cnt);
      std::transform(tmp_str.begin(), tmp_str.end(), tmp_str.begin(), [](unsigned char c){ return std::tolower(c); });
      if (tmp_str == std::string("na") || tmp_str == std::string("nan") ||
          tmp_str == std::string("null")) {
        *out = NAN;
      } else if (tmp_str == std::string("inf") || tmp_str == std::string("infinity")) {
        *out = sign * 1e308;
      } else {
        Log::Fatal("Unknown token %s in data file", tmp_str.c_str());
      }
      p += cnt;
    }
  }

  while (*p == ' ') {
    ++p;
  }

  return p;
}

// Parse a double with std::from_chars, and with strtod for what that does not take ("inf", "nan", ...).
// Defined out-of-line in src/utils/common.cpp so callers do not pull in <charconv>.
FALCATA_EXPORT const char* AtofPrecise(const char* p, double* out);

inline static bool AtoiAndCheck(const char* p, int* out) {
  // range first: Atoi accumulates in int, so a value beyond it (e.g. num_class=1e30
  // written out as digits) overflowed (undefined behaviour) and parsed as garbage
  errno = 0;
  char* end = nullptr;
  const long long wide = std::strtoll(p, &end, 10);  // NOLINT(runtime/int)
  // no digits at all ("", "-", "+") is not an integer: Atoi consumed the sign and returned 0
  if (end == p || errno == ERANGE || wide < std::numeric_limits<int>::min() ||
      wide > std::numeric_limits<int>::max()) {
    return false;
  }
  const char* after = Atoi(p, out);
  if (*after != '\0') {
    return false;
  }
  return true;
}

inline static bool AtofAndCheck(const char* p, double* out) {
  // a token Atof cannot read makes it fail with "Unknown token ... in data file", which misleads for a parameter: report
  // it as not a number instead. Checked lexically (strtod depends on LC_NUMERIC; Atof does not): after an optional sign
  // a number starts with a digit or '.', anything else must be one of Atof's words.
  const char* q = p;
  while (*q == ' ') {
    ++q;
  }
  if (*q == '-' || *q == '+') {
    ++q;
  }
  if ((*q < '0' || *q > '9') && *q != '.') {
    std::string word;
    for (; *q != '\0' && *q != ' '; ++q) {
      word.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*q))));
    }
    if (word != "na" && word != "nan" && word != "null" && word != "inf" && word != "infinity") {
      return false;
    }
  }
  const char* after = Atof(p, out);
  if (*after != '\0') {
    return false;
  }
  return true;
}

inline static const char* SkipSpaceAndTab(const char* p) {
  while (*p == ' ' || *p == '\t') {
    ++p;
  }
  return p;
}

template<typename T, typename T2>
inline static std::vector<T2> ArrayCast(const std::vector<T>& arr) {
  std::vector<T2> ret(arr.size());
  for (size_t i = 0; i < arr.size(); ++i) {
    ret[i] = static_cast<T2>(arr[i]);
  }
  return ret;
}

// Element parsers of StringToArray (list-valued parameters such as monotone_constraints, max_bin_by_feature,
// feature_contri, label_gain; linear-tree model fields). A token must be a whole number: Atoi alone read "x" as 0 and
// "20x" as 20 (monotone_constraints=1,x silently meant "no constraint"), and std::stod failed with the bare message
// "stod", also for subnormal values, which are valid.
template<typename T, bool is_float>
struct __StringToTHelper {
  T operator()(const std::string& str) const {
    const char* p = str.c_str();
    while (*p == ' ') {
      ++p;
    }
    if (*p == '-' || *p == '+') {
      ++p;
    }
    T ret = 0;
    if (*p < '0' || *p > '9' || *Atoi(str.c_str(), &ret) != '\0') {
      Log::Fatal("Cannot parse \"%s\" as an integer", str.c_str());
    }
    return ret;
  }
};

template<typename T>
struct __StringToTHelper<T, true> {
  T operator()(const std::string& str) const {
    const char* begin = str.c_str();
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(begin, &end);
    const bool converted = end != begin;  // before skipping trailing spaces: "  " converts nothing
    const bool overflow = errno == ERANGE && std::fabs(value) > 1.0;  // ERANGE on underflow still yields the value
    while (*end == ' ') {
      ++end;
    }
    if (!converted || *end != '\0' || overflow) {
      Log::Fatal("Cannot parse \"%s\" as a number", str.c_str());
    }
    return static_cast<T>(value);
  }
};

template<typename T>
inline static std::vector<T> StringToArray(const std::string& str, char delimiter) {
  std::vector<std::string> strs = Split(str.c_str(), delimiter);
  std::vector<T> ret;
  ret.reserve(strs.size());
  __StringToTHelper<T, std::is_floating_point<T>::value> helper;
  for (const auto& s : strs) {
    ret.push_back(helper(s));
  }
  return ret;
}

template<typename T>
inline static std::vector<std::vector<T>> StringToArrayofArrays(
    const std::string& str, char left_bracket, char right_bracket, char delimiter) {
  std::vector<std::string> strs = SplitBrackets(str.c_str(), left_bracket, right_bracket);
  std::vector<std::vector<T>> ret;
  for (const auto& s : strs) {
    ret.push_back(StringToArray<T>(s, delimiter));
  }
  return ret;
}

template<typename T>
inline static std::vector<T> StringToArray(const std::string& str, int n) {
  if (n == 0) {
    return std::vector<T>();
  }
  std::vector<std::string> strs = Split(str.c_str(), ' ');
  CHECK_EQ(strs.size(), static_cast<size_t>(n));
  std::vector<T> ret;
  ret.reserve(strs.size());
  __StringToTHelper<T, std::is_floating_point<T>::value> helper;
  for (const auto& s : strs) {
    ret.push_back(helper(s));
  }
  return ret;
}

template<typename T, bool is_float>
struct __StringToTHelperFast {
  const char* operator()(const char*p, T* out) const {
    return Atoi(p, out);
  }
};

template<typename T>
struct __StringToTHelperFast<T, true> {
  const char* operator()(const char*p, T* out) const {
    double tmp = 0.0f;
    auto ret = Atof(p, &tmp);
    *out = static_cast<T>(tmp);
    return ret;
  }
};

template<typename T>
inline static std::vector<T> StringToArrayFast(const std::string& str, int n) {
  if (n == 0) {
    return std::vector<T>();
  }
  // values are separated, so a string of length L holds at most (L + 1) / 2:
  // check before sizing the array, since n comes from the (untrusted) model
  if (n < 0 || static_cast<size_t>(n) > (str.size() + 1) / 2) {
    Log::Fatal("Malformed model file: not enough values in string for array of size %d", n);
  }
  auto p_str = str.c_str();
  auto p_end = p_str + str.size();
  __StringToTHelperFast<T, std::is_floating_point<T>::value> helper;
  std::vector<T> ret(n);
  for (int i = 0; i < n; ++i) {
    p_str = Common::SkipSpaceAndTab(p_str);
    if (p_str >= p_end) {
      Log::Fatal("Malformed model file: not enough values in string for array of size %d", n);
    }
    p_str = helper(p_str, &ret[i]);
  }
  return ret;
}

template<typename T>
inline static std::string Join(const std::vector<T>& strs, const char* delimiter, const bool force_C_locale = false) {
  if (strs.empty()) {
    return std::string("");
  }
  std::stringstream str_buf;
  if (force_C_locale) {
    C_stringstream(str_buf);
  }
  str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2);
  str_buf << strs[0];
  for (size_t i = 1; i < strs.size(); ++i) {
    str_buf << delimiter;
    str_buf << strs[i];
  }
  return str_buf.str();
}

template<>
inline std::string Join<int8_t>(const std::vector<int8_t>& strs, const char* delimiter, const bool force_C_locale) {
  if (strs.empty()) {
    return std::string("");
  }
  std::stringstream str_buf;
  if (force_C_locale) {
    C_stringstream(str_buf);
  }
  str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2);
  str_buf << static_cast<int16_t>(strs[0]);
  for (size_t i = 1; i < strs.size(); ++i) {
    str_buf << delimiter;
    str_buf << static_cast<int16_t>(strs[i]);
  }
  return str_buf.str();
}

template<typename T>
inline static std::string Join(const std::vector<T>& strs, size_t start, size_t end, const char* delimiter, const bool force_C_locale = false) {
  // size_t: end - start would wrap for end < start, so compare directly
  if (end <= start || strs.empty()) {
    return std::string("");
  }
  start = std::min(start, static_cast<size_t>(strs.size()) - 1);
  end = std::min(end, static_cast<size_t>(strs.size()));
  std::stringstream str_buf;
  if (force_C_locale) {
    C_stringstream(str_buf);
  }
  str_buf << std::setprecision(std::numeric_limits<double>::digits10 + 2);
  str_buf << strs[start];
  for (size_t i = start + 1; i < end; ++i) {
    str_buf << delimiter;
    str_buf << strs[i];
  }
  return str_buf.str();
}

/*!
 * \brief Do inplace softmax transformation on p_rec
 * \param p_rec The input/output vector of the values.
 */
inline static void Softmax(std::vector<double>* p_rec) {
  std::vector<double> &rec = *p_rec;
  if (rec.empty()) {
    return;
  }
  double wmax = rec[0];
  for (size_t i = 1; i < rec.size(); ++i) {
    wmax = std::max(rec[i], wmax);
  }
  double wsum = 0.0f;
  for (size_t i = 0; i < rec.size(); ++i) {
    rec[i] = std::exp(rec[i] - wmax);
    wsum += rec[i];
  }
  for (size_t i = 0; i < rec.size(); ++i) {
    rec[i] /= static_cast<double>(wsum);
  }
}

inline static void Softmax(const double* input, double* output, int len) {
  if (len <= 0) {
    return;
  }
  double wmax = input[0];
  for (int i = 1; i < len; ++i) {
    wmax = std::max(input[i], wmax);
  }
  double wsum = 0.0f;
  for (int i = 0; i < len; ++i) {
    output[i] = std::exp(input[i] - wmax);
    wsum += output[i];
  }
  for (int i = 0; i < len; ++i) {
    output[i] /= static_cast<double>(wsum);
  }
}

template<typename T>
std::vector<const T*> ConstPtrInVectorWrapper(const std::vector<std::unique_ptr<T>>& input) {
  std::vector<const T*> ret;
  for (auto t = input.begin(); t !=input.end(); ++t) {
    ret.push_back(t->get());
  }
  return ret;
}

template<typename T1, typename T2>
inline static void SortForPair(std::vector<T1>* keys, std::vector<T2>* values, size_t start, bool is_reverse = false) {
  std::vector<std::pair<T1, T2>> arr;
  auto& ref_key = *keys;
  auto& ref_value = *values;
  for (size_t i = start; i < keys->size(); ++i) {
    arr.emplace_back(ref_key[i], ref_value[i]);
  }
  if (!is_reverse) {
    std::stable_sort(arr.begin(), arr.end(), [](const std::pair<T1, T2>& a, const std::pair<T1, T2>& b) {
      return a.first < b.first;
    });
  } else {
    std::stable_sort(arr.begin(), arr.end(), [](const std::pair<T1, T2>& a, const std::pair<T1, T2>& b) {
      return a.first > b.first;
    });
  }
  for (size_t i = 0; i < arr.size(); ++i) {
    ref_key[start + i] = arr[i].first;
    ref_value[start + i] = arr[i].second;
  }
}

template <typename T>
inline static std::vector<T*> Vector2Ptr(std::vector<std::vector<T>>* data) {
  std::vector<T*> ptr(data->size());
  auto& ref_data = *data;
  for (size_t i = 0; i < data->size(); ++i) {
    ptr[i] = ref_data[i].data();
  }
  return ptr;
}

template <typename T>
inline static std::vector<int> VectorSize(const std::vector<std::vector<T>>& data) {
  std::vector<int> ret(data.size());
  for (size_t i = 0; i < data.size(); ++i) {
    ret[i] = static_cast<int>(data[i].size());
  }
  return ret;
}

inline static double AvoidInf(double x) {
  if (std::isnan(x)) {
    return 0.0;
  } else if (x >= 1e300) {
    return 1e300;
  } else if (x <= -1e300) {
    return -1e300;
  } else {
    return x;
  }
}

inline static float AvoidInf(float x) {
  if (std::isnan(x)) {
    return 0.0f;
  } else if (x >= 1e38) {
    return 1e38f;
  } else if (x <= -1e38) {
    return -1e38f;
  } else {
    return x;
  }
}

/*! \brief Convert an IEEE 754 half-precision bit pattern to the float it represents. */
inline static float HalfBitsToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
  uint32_t exponent = (h >> 10) & 0x1F;
  uint32_t mantissa = h & 0x3FF;
  uint32_t bits;
  if (exponent == 0x1F) {  // inf / NaN
    bits = sign | 0x7F800000 | (mantissa << 13);
  } else if (exponent == 0) {
    if (mantissa == 0) {  // +-0
      bits = sign;
    } else {  // subnormal: normalize into the float exponent range
      exponent = 127 - 15 + 1;
      while ((mantissa & 0x400) == 0) {
        mantissa <<= 1;
        --exponent;
      }
      mantissa &= 0x3FF;
      bits = sign | (exponent << 23) | (mantissa << 13);
    }
  } else {
    bits = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
  }
  float ret;
  std::memcpy(&ret, &bits, sizeof(ret));
  return ret;
}

template<typename _Iter> inline
static typename std::iterator_traits<_Iter>::value_type* IteratorValType(_Iter) {
  return (0);
}

template<typename _RanIt, typename _Pr, typename _VTRanIt> inline
static void ParallelSort(_RanIt _First, _RanIt _Last, _Pr _Pred, _VTRanIt*) {
  size_t len = _Last - _First;
  const size_t kMinInnerLen = 1024;
  int max_threads = OMP_NUM_THREADS();
  if (len <= kMinInnerLen || max_threads <= 1) {
    std::sort(_First, _Last, _Pred);
    return;
  }
  size_t inner_size = (len + max_threads - 1) / max_threads;
  inner_size = std::max(inner_size, kMinInnerLen);
  int num_chunks = static_cast<int>((len + inner_size - 1) / inner_size);
  // Only enter OpenMP when every thread in the full OMP_NUM_THREADS() team has
  // at least kMinInnerLen elements. Shrinking num_threads(...) causes libgomp to
  // tear down and re-create pool threads (#752), while waking the full team for
  // underfilled small sorts (e.g. pairwise AucMuMetric::Eval) adds wakeup
  // overhead. Executing the same chunk-and-merge serially preserves exact tie
  // ordering with the parallel path.
  const bool run_parallel = (len >= static_cast<size_t>(max_threads) * kMinInnerLen);
  if (run_parallel) {
#pragma omp parallel for num_threads(max_threads) schedule(static, 1)
    for (int i = 0; i < num_chunks; ++i) {
      size_t left = inner_size * i;
      size_t right = std::min(left + inner_size, len);
      if (right > left) {
        std::sort(_First + left, _First + right, _Pred);
      }
    }
  } else {
    for (int i = 0; i < num_chunks; ++i) {
      size_t left = inner_size * i;
      size_t right = std::min(left + inner_size, len);
      if (right > left) {
        std::sort(_First + left, _First + right, _Pred);
      }
    }
  }
  // Buffer for merge.
  std::vector<_VTRanIt> temp_buf(len);
  _RanIt buf = temp_buf.begin();
  size_t s = inner_size;
  // Recursive merge
  while (s < len) {
    int loop_size = static_cast<int>((len + s * 2 - 1) / (s * 2));
    if (!run_parallel || loop_size <= 1) {
      for (int i = 0; i < loop_size; ++i) {
        size_t left = i * 2 * s;
        size_t mid = left + s;
        size_t right = std::min(len, mid + s);
        if (mid >= right) {
          continue;
        }
        std::copy(_First + left, _First + mid, buf + left);
        std::merge(buf + left, buf + mid, _First + mid, _First + right, _First + left, _Pred);
      }
    } else {
      #pragma omp parallel for num_threads(max_threads) schedule(static, 1)
      for (int i = 0; i < loop_size; ++i) {
        size_t left = i * 2 * s;
        size_t mid = left + s;
        size_t right = std::min(len, mid + s);
        if (mid >= right) {
          continue;
        }
        std::copy(_First + left, _First + mid, buf + left);
        std::merge(buf + left, buf + mid, _First + mid, _First + right, _First + left, _Pred);
      }
    }
    s *= 2;
  }
}

template<typename _RanIt, typename _Pr> inline
static void ParallelSort(_RanIt _First, _RanIt _Last, _Pr _Pred) {
  return ParallelSort(_First, _Last, _Pred, IteratorValType(_First));
}

// Check that all y[] are in interval [ymin, ymax] (end points included); throws error if not
template <typename T>
inline static void CheckElementsIntervalClosed(const T *y, T ymin, T ymax, int ny, const char *callername) {
  auto fatal_msg = [&y, &ymin, &ymax, &callername](int i) {
    std::ostringstream os;
    os << "[%s]: does not tolerate element [#%i = " << y[i] << "] outside [" << ymin << ", " << ymax << "]";
    Log::Fatal(os.str().c_str(), callername, i);
  };
  for (int i = 1; i < ny; i += 2) {
    if (y[i - 1] < y[i]) {
      if (y[i - 1] < ymin) {
        fatal_msg(i - 1);
      } else if (y[i] > ymax) {
        fatal_msg(i);
      }
    } else {
      if (y[i - 1] > ymax) {
        fatal_msg(i - 1);
      } else if (y[i] < ymin) {
        fatal_msg(i);
      }
    }
  }
  if (ny & 1) {  // odd
    if (y[ny - 1] < ymin || y[ny - 1] > ymax) {
      fatal_msg(ny - 1);
    }
  }
}

// One-pass scan over array w with nw elements: find min, max and sum of elements;
// this is useful for checking weight requirements. With no elements min, max
// and sum are all 0 (every output is written, so callers never read an
// uninitialized value).
template <typename T1, typename T2>
inline static void ObtainMinMaxSum(const T1 *w, int nw, T1 *mi, T1 *ma, T2 *su) {
  if (nw <= 0) {
    if (mi != nullptr) {
      *mi = static_cast<T1>(0);
    }
    if (ma != nullptr) {
      *ma = static_cast<T1>(0);
    }
    if (su != nullptr) {
      *su = static_cast<T2>(0);
    }
    return;
  }
  T1 minw;
  T1 maxw;
  T1 sumw;
  int i;
  if (nw & 1) {  // odd
    minw = w[0];
    maxw = w[0];
    sumw = w[0];
    i = 2;
  } else {  // even
    if (w[0] < w[1]) {
      minw = w[0];
      maxw = w[1];
    } else {
      minw = w[1];
      maxw = w[0];
    }
    sumw = w[0] + w[1];
    i = 3;
  }
  for (; i < nw; i += 2) {
    if (w[i - 1] < w[i]) {
      minw = std::min(minw, w[i - 1]);
      maxw = std::max(maxw, w[i]);
    } else {
      minw = std::min(minw, w[i]);
      maxw = std::max(maxw, w[i - 1]);
    }
    sumw += w[i - 1] + w[i];
  }
  if (mi != nullptr) {
    *mi = minw;
  }
  if (ma != nullptr) {
    *ma = maxw;
  }
  if (su != nullptr) {
    *su = static_cast<T2>(sumw);
  }
}

// Bit counts and positions are size_t-capable: the CEGB lazy-feature bitset
// holds num_features * num_data bits, which can exceed INT_MAX.
inline static std::vector<uint32_t> EmptyBitset(size_t n) {
  return std::vector<uint32_t>(n / 32 + (n % 32 != 0 ? 1 : 0));
}

template<typename T>
inline static void InsertBitset(std::vector<uint32_t>* vec, const T val) {
  if constexpr (std::is_signed<T>::value) {
    if (val < 0) {
      return;
    }
  }
  auto& ref_v = *vec;
  const size_t i1 = static_cast<size_t>(val / 32);
  const int i2 = static_cast<int>(val % 32);
  if (vec->size() < i1 + 1) {
    vec->resize(i1 + 1, 0);
  }
  ref_v[i1] |= (1u << i2);
}

template<typename T>
inline static std::vector<uint32_t> ConstructBitset(const T* vals, int n) {
  std::vector<uint32_t> ret;
  for (int i = 0; i < n; ++i) {
    if constexpr (std::is_signed<T>::value) {
      if (vals[i] < 0) {
        continue;
      }
    }
    const size_t i1 = static_cast<size_t>(vals[i] / 32);
    const int i2 = static_cast<int>(vals[i] % 32);
    if (ret.size() < i1 + 1) {
      ret.resize(i1 + 1, 0);
    }
    ret[i1] |= (1u << i2);
  }
  return ret;
}

// n is the number of 32-bit words in bits; a negative pos is absent.
template<typename T>
inline static bool FindInBitset(const uint32_t* bits, size_t n, T pos) {
  if constexpr (std::is_signed<T>::value) {
    // -k / 32 is 0 for small k and -k % 32 a negative shift: test first
    if (pos < 0) {
      return false;
    }
  }
  const size_t i1 = static_cast<size_t>(pos / 32);
  if (i1 >= n) {
    return false;
  }
  const int i2 = static_cast<int>(pos % 32);
  return (bits[i1] >> i2) & 1;
}

inline static bool CheckDoubleEqualOrdered(double a, double b) {
  double upper = std::nextafter(a, INFINITY);
  return b <= upper;
}

inline static double GetDoubleUpperBound(double a) {
  return std::nextafter(a, INFINITY);
}

inline static size_t GetLine(const char* str) {
  auto start = str;
  while (*str != '\0' && *str != '\n' && *str != '\r') {
    ++str;
  }
  return str - start;
}

inline static const char* SkipNewLine(const char* str) {
  if (*str == '\r') {
    ++str;
  }
  if (*str == '\n') {
    ++str;
  }
  return str;
}

template <typename T>
static int Sign(T x) {
  return (x > T(0)) - (x < T(0));
}

template <typename T>
static T SafeLog(T x) {
  if (x > 0) {
    return std::log(x);
  } else {
    return -INFINITY;
  }
}

inline bool CheckAllowedJSON(const std::string& s) {
  unsigned char char_code;
  for (auto c : s) {
    char_code = static_cast<unsigned char>(c);
    if (char_code == 34      // "
        || char_code == 44   // ,
        || char_code == 58   // :
        || char_code == 91   // [
        || char_code == 93   // ]
        || char_code == 123  // {
        || char_code == 125  // }
        ) {
      return false;
    }
  }
  return true;
}

// Rounds to the nearest int, halves away from zero. Values beyond the int
// range saturate and NaN gives 0 (like the device conversion), instead of the
// undefined out-of-range cast.
inline int RoundInt(double x) {
  const double r = x >= 0.0 ? x + 0.5f : x - 0.5f;
  if (r >= 2147483648.0) {  // 2^31
    return std::numeric_limits<int>::max();
  }
  if (r <= -2147483649.0) {  // -2^31 - 1
    return std::numeric_limits<int>::min();
  }
  if (r != r) {  // NaN
    return 0;
  }
  return static_cast<int>(r);
}

template <typename T, std::size_t N = 32>
class AlignmentAllocator {
 public:
  typedef T value_type;
  typedef std::size_t size_type;
  typedef std::ptrdiff_t difference_type;

  typedef T* pointer;
  typedef const T* const_pointer;

  typedef T& reference;
  typedef const T& const_reference;

  inline AlignmentAllocator() throw() {}

  template <typename T2>
  inline AlignmentAllocator(const AlignmentAllocator<T2, N>&) throw() {}

  inline ~AlignmentAllocator() throw() {}

  inline pointer address(reference r) {
    return &r;
  }

  inline const_pointer address(const_reference r) const {
    return &r;
  }

  inline pointer allocate(size_type n) {
    if (n == 0) {
      return nullptr;
    }
    if (n > max_size()) {
      throw std::bad_alloc();
    }
    void* ptr = _mm_malloc(n * sizeof(value_type), N);
    if (ptr == nullptr) {
      throw std::bad_alloc();
    }
    return static_cast<pointer>(ptr);
  }

  inline void deallocate(pointer p, size_type) {
    _mm_free(p);
  }

  inline void construct(pointer p, const value_type& wert) {
    new (p) value_type(wert);
  }

  inline void destroy(pointer p) {
    p->~value_type();
  }

  inline size_type max_size() const throw() {
    return size_type(-1) / sizeof(value_type);
  }

  template <typename T2>
  struct rebind {
    typedef AlignmentAllocator<T2, N> other;
  };

  bool operator!=(const AlignmentAllocator<T, N>& other) const {
    return !(*this == other);
  }

  // Returns true if and only if storage allocated from *this
  // can be deallocated from other, and vice versa.
  // Always returns true for stateless allocators.
  bool operator==(const AlignmentAllocator<T, N>&) const {
    return true;
  }
};

class Timer {
 public:
  Timer() {
#ifdef TIMETAG
    int num_threads = OMP_NUM_THREADS();
    start_time_.resize(num_threads);
    stats_.resize(num_threads);
#endif  // TIMETAG
  }

  ~Timer() { Print(); }

#ifdef TIMETAG
  void Start(const std::string& name) {
    auto tid = omp_get_thread_num();
    start_time_[tid][name] = std::chrono::steady_clock::now();
  }

  void Stop(const std::string& name) {
    auto cur_time = std::chrono::steady_clock::now();
    auto tid = omp_get_thread_num();
    if (stats_[tid].find(name) == stats_[tid].end()) {
      stats_[tid][name] = std::chrono::duration<double, std::milli>(0);
    }
    stats_[tid][name] += cur_time - start_time_[tid][name];
  }

#else
  void Start(const std::string&) {}

  void Stop(const std::string&) {}
#endif  // TIMETAG

  void Print() const {
#ifdef TIMETAG
    std::unordered_map<std::string, std::chrono::duration<double, std::milli>>
        stats(stats_[0].begin(), stats_[0].end());
    for (size_t i = 1; i < stats_.size(); ++i) {
      for (auto it = stats_[i].begin(); it != stats_[i].end(); ++it) {
        if (stats.find(it->first) == stats.end()) {
          stats[it->first] = it->second;
        } else {
          stats[it->first] += it->second;
        }
      }
    }
    std::map<std::string, std::chrono::duration<double, std::milli>> ordered(
        stats.begin(), stats.end());
    for (auto it = ordered.begin(); it != ordered.end(); ++it) {
      Log::Info("%s costs:\t %f", it->first.c_str(), it->second * 1e-3);
    }
#endif  // TIMETAG
  }
#ifdef TIMETAG
  std::vector<
      std::unordered_map<std::string, std::chrono::steady_clock::time_point>>
      start_time_;
  std::vector<std::unordered_map<std::string,
                                 std::chrono::duration<double, std::milli>>>
      stats_;
#endif  // TIMETAG
};

// Note: this class is not thread-safe, don't use it inside omp blocks
class FunctionTimer {
 public:
#ifdef TIMETAG
  FunctionTimer(const std::string& name, Timer& timer) : timer_(timer) {
    timer.Start(name);
    name_ = name;
  }

  ~FunctionTimer() { timer_.Stop(name_); }

 private:
  std::string name_;
  Timer& timer_;
#else
  FunctionTimer(const std::string&, Timer&) {}
#endif  // TIMETAG
};

}  // namespace Common

extern Common::Timer global_timer;


/*!
* Provides locale-independent alternatives to Common's methods.
* Essential to make models robust to locale settings.
*/
namespace CommonC {

template<typename T>
inline static std::string Join(const std::vector<T>& strs, const char* delimiter) {
  return Falcata::Common::Join(strs, delimiter, true);
}

template<typename T>
inline static std::string Join(const std::vector<T>& strs, size_t start, size_t end, const char* delimiter) {
  return Falcata::Common::Join(strs, start, end, delimiter, true);
}

inline static const char* Atof(const char* p, double* out) {
  return Falcata::Common::Atof(p, out);
}

template<typename T, bool is_float>
struct __StringToTHelperFast {
  const char* operator()(const char*p, T* out) const {
    return Falcata::Common::Atoi(p, out);
  }
};

/*!
* \warning Beware that ``Common::Atof`` in ``__StringToTHelperFast``,
*          has **less** floating point precision than ``__StringToTHelper``.
*          Both versions are kept to maintain bit-for-bit the "legacy" Falcata behaviour in terms of precision.
*          Check ``StringToArrayFast`` and ``StringToArray`` for more details on this.
*/
template<typename T>
struct __StringToTHelperFast<T, true> {
  const char* operator()(const char*p, T* out) const {
    double tmp = 0.0f;
    auto ret = Atof(p, &tmp);
    *out = static_cast<T>(tmp);
    return ret;
  }
};

template<typename T, bool is_float>
struct __StringToTHelper {
  T operator()(const std::string& str) const {
    T ret = 0;
    Falcata::Common::Atoi(str.c_str(), &ret);
    return ret;
  }
};

/*!
* \warning Beware that ``Common::Atof`` in ``__StringToTHelperFast``,
*          has **less** floating point precision than ``__StringToTHelper``.
*          Both versions are kept to maintain bit-for-bit the "legacy" Falcata behaviour in terms of precision.
*          Check ``StringToArrayFast`` and ``StringToArray`` for more details on this.
* \note It is possible that ``Common::AtofPrecise`` is faster than ``Common::Atof``.
*/
template<typename T>
struct __StringToTHelper<T, true> {
  T operator()(const std::string& str) const {
    double tmp;

    const char* end = Common::AtofPrecise(str.c_str(), &tmp);
    if (end == str.c_str()) {
        Log::Fatal("Failed to parse double: %s", str.c_str());
    }

    return static_cast<T>(tmp);
  }
};


/*!
* \warning Beware that due to internal use of ``Common::Atof`` in ``__StringToTHelperFast``,
*          this method has less precision for floating point numbers than ``StringToArray``,
*          which calls ``__StringToTHelper``.
*          As such, ``StringToArrayFast`` and ``StringToArray`` are not equivalent!
*          Both versions were kept to maintain bit-for-bit the "legacy" Falcata behaviour in terms of precision.
*/
template<typename T>
inline static std::vector<T> StringToArrayFast(const std::string& str, int n) {
  if (n == 0) {
    return std::vector<T>();
  }
  // values are separated, so a string of length L holds at most (L + 1) / 2:
  // check before sizing the array, since n comes from the (untrusted) model
  if (n < 0 || static_cast<size_t>(n) > (str.size() + 1) / 2) {
    Log::Fatal("Malformed model file: not enough values in string for array of size %d", n);
  }
  auto p_str = str.c_str();
  auto p_end = p_str + str.size();
  __StringToTHelperFast<T, std::is_floating_point<T>::value> helper;
  std::vector<T> ret(n);
  for (int i = 0; i < n; ++i) {
    // like Common::StringToArrayFast: a short string must not silently
    // yield 0 (integers) or NaN (floats) for the missing values
    p_str = Common::SkipSpaceAndTab(p_str);
    if (p_str >= p_end) {
      Log::Fatal("Malformed model file: not enough values in string for array of size %d", n);
    }
    p_str = helper(p_str, &ret[i]);
  }
  return ret;
}

FALCATA_EXPORT const char* ParseDoubleToken(const char* start, double* out);
FALCATA_EXPORT std::vector<double> StringToDoubleArray(const std::string& str, int n);
FALCATA_EXPORT std::vector<double> StringToDoubleArray(const std::string& str, char delimiter);

template<typename T, bool is_float>
struct __StringToTokenHelper {
  T operator()(const char* start, const char* end, char delimiter) const {
    if (*end == '\0' || (delimiter != '-' && delimiter != '+' &&
                         (delimiter < '0' || delimiter > '9'))) {
      T ret = 0;
      Falcata::Common::Atoi(start, &ret);
      return ret;
    }
    std::string tmp(start, static_cast<size_t>(end - start));
    return __StringToTHelper<T, false>()(tmp);
  }
};

template<typename T>
struct __StringToTokenHelper<T, true> {
  T operator()(const char* start, const char* end, char delimiter) const {
    const bool safe_delim = (*end == '\0') ||
        (delimiter != '-' && delimiter != '+' && delimiter != '.' &&
         delimiter != 'e' && delimiter != 'E' &&
         (delimiter < '0' || delimiter > '9'));
    if (safe_delim) {
      double tmp = 0.0;
      const char* parsed = ParseDoubleToken(start, &tmp);
      if (parsed != nullptr && parsed == end) {
        return static_cast<T>(tmp);
      }
    }
    std::string tok(start, static_cast<size_t>(end - start));
    return __StringToTHelper<T, true>()(tok);
  }
};

/*!
* \warning Do not replace calls to this method by ``StringToArrayFast``.
*          This method is more precise for floating point numbers.
*          Check ``StringToArrayFast`` for more details.
*/
template<typename T>
inline static std::vector<T> StringToArray(const std::string& str, int n) {
  if constexpr (std::is_same_v<T, double>) {
    return StringToDoubleArray(str, n);
  } else {
    if (n == 0) {
      return std::vector<T>();
    }
    std::vector<T> ret;
    if (n > 0) {
      ret.reserve(std::min(static_cast<size_t>(n), (str.size() + 1) / 2));
    }
    __StringToTokenHelper<T, std::is_floating_point<T>::value> helper;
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
      ret.push_back(helper(tok_start, p, ' '));
    }
    CHECK_EQ(ret.size(), static_cast<size_t>(n));
    return ret;
  }
}

/*!
* \warning Do not replace calls to this method by ``StringToArrayFast``.
*          This method is more precise for floating point numbers.
*          Check ``StringToArrayFast`` for more details.
*/
template<typename T>
inline static std::vector<T> StringToArray(const std::string& str, char delimiter) {
  if constexpr (std::is_same_v<T, double>) {
    return StringToDoubleArray(str, delimiter);
  } else {
    std::vector<T> ret;
    __StringToTokenHelper<T, std::is_floating_point<T>::value> helper;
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
      ret.push_back(helper(tok_start, p, delimiter));
    }
    return ret;
  }
}

/*!
* Safely formats a value onto a buffer according to a format string and null-terminates it.
*
* \note It checks that the full value was written or forcefully aborts.
*       This safety check serves to prevent incorrect internal API usage.
*       Correct usage will never incur in this problem:
*         - The received buffer size shall be sufficient at all times for the input format string and value.
*/
FALCATA_EXPORT void FormatSignedToBuf(char* buffer, size_t buf_len, const char* format, int64_t value);
FALCATA_EXPORT void FormatUnsignedToBuf(char* buffer, size_t buf_len, const char* format, uint64_t value);
FALCATA_EXPORT void FormatFloatToBuf(char* buffer, size_t buf_len, const char* format, float value);
FALCATA_EXPORT void FormatDoubleToBuf(char* buffer, size_t buf_len, const char* format, double value);
/*!
* \brief The shortest decimal text of at least 6 significant digits that Common::AtofPrecise reads back as exactly `value`:
*        0.3 stays "0.3", where a fixed 17 digits give "0.29999999999999999". A value that 6 digits represent exactly
*        gets the text a default std::ostream writes.
*/
FALCATA_EXPORT std::string DoubleToRoundTripString(double value);
FALCATA_EXPORT void AppendFloatArrayToString(const float* data, size_t count, bool high_precision, std::string* out);
FALCATA_EXPORT void AppendDoubleArrayToString(const double* data, size_t count, bool high_precision, std::string* out);

template <typename T>
inline static void AppendIntToString(T value, std::string* out) {
  static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>,
                "AppendIntToString requires an integer type");
  char buf[32];
  std::to_chars_result res;
  if constexpr (std::is_signed_v<T> && sizeof(T) < sizeof(int)) {
    res = std::to_chars(buf, buf + sizeof(buf), static_cast<int>(value));
  } else if constexpr (std::is_unsigned_v<T> && sizeof(T) < sizeof(unsigned int)) {
    res = std::to_chars(buf, buf + sizeof(buf), static_cast<unsigned int>(value));
  } else {
    res = std::to_chars(buf, buf + sizeof(buf), value);
  }
  out->append(buf, static_cast<size_t>(res.ptr - buf));
}

template <typename T>
inline static void format_to_buf(char* buffer, const size_t buf_len, const char* format, const T value) {
  static_assert(
      std::is_arithmetic_v<T> && !std::is_same_v<T, bool> && !std::is_same_v<T, char> &&
          !std::is_same_v<T, long double> && sizeof(T) <= sizeof(uint64_t),
      "format_to_buf supports fixed-width numeric types (int/uint up to 64-bit, float, double)");
  if constexpr (std::is_same_v<T, float>) {
    FormatFloatToBuf(buffer, buf_len, format, value);
  } else if constexpr (std::is_floating_point_v<T>) {
    FormatDoubleToBuf(buffer, buf_len, format, static_cast<double>(value));
  } else if constexpr (std::is_signed_v<T>) {
    FormatSignedToBuf(buffer, buf_len, format, static_cast<int64_t>(value));
  } else {
    FormatUnsignedToBuf(buffer, buf_len, format, static_cast<uint64_t>(value));
  }
}

template<typename T, bool is_float, bool high_precision>
struct __TToStringHelper {
  void operator()(T value, char* buffer, size_t buf_len) const {
    format_to_buf(buffer, buf_len, "{}", value);
  }
};

template<typename T>
struct __TToStringHelper<T, true, false> {
  void operator()(T value, char* buffer, size_t buf_len) const {
    format_to_buf(buffer, buf_len, "{:g}", value);
  }
};

template<typename T>
struct __TToStringHelper<T, true, true> {
  void operator()(T value, char* buffer, size_t buf_len) const {
    format_to_buf(buffer, buf_len, "{:.17g}", value);
  }
};

/*!
* Appends `count` values from `data`, separated by spaces, to `*out`.
* Locale-independent and byte-identical to the legacy `ArrayToString`.
*/
template<bool high_precision_output = false, typename T>
inline static void AppendArrayToString(const T* data, size_t count, std::string* out) {
  if (count == 0) {
    return;
  }
  if constexpr (std::is_same_v<T, float>) {
    AppendFloatArrayToString(data, count, high_precision_output, out);
  } else if constexpr (std::is_same_v<T, double>) {
    AppendDoubleArrayToString(data, count, high_precision_output, out);
  } else if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
    char chunk[4096];
    char* cur = chunk;
    char* const chunk_end = chunk + sizeof(chunk);
    // Max decimal length of any 64-bit integer is 20 chars + 1 leading space = 21 (< 32).
    char* const chunk_limit = chunk_end - 32;
    for (size_t i = 0; i < count; ++i) {
      if (i > 0) {
        *cur++ = ' ';
      }
      std::to_chars_result res;
      if constexpr (std::is_signed_v<T> && sizeof(T) < sizeof(int)) {
        res = std::to_chars(cur, chunk_end, static_cast<int>(data[i]));
      } else if constexpr (std::is_unsigned_v<T> && sizeof(T) < sizeof(unsigned int)) {
        res = std::to_chars(cur, chunk_end, static_cast<unsigned int>(data[i]));
      } else {
        res = std::to_chars(cur, chunk_end, data[i]);
      }
      cur = res.ptr;
      if (cur >= chunk_limit) {
        out->append(chunk, static_cast<size_t>(cur - chunk));
        cur = chunk;
      }
    }
    if (cur != chunk) {
      out->append(chunk, static_cast<size_t>(cur - chunk));
    }
  } else {
    __TToStringHelper<T, std::is_floating_point<T>::value, high_precision_output> helper;
    const size_t buf_len = high_precision_output ? 32 : 16;
    char buffer[32];
    for (size_t i = 0; i < count; ++i) {
      if (i > 0) {
        out->push_back(' ');
      }
      helper(data[i], buffer, buf_len);
      out->append(buffer);
    }
  }
}

template<bool high_precision_output = false, typename T>
inline static void AppendArrayToString(const std::vector<T>& arr, size_t n, std::string* out) {
  const size_t count = std::min(n, arr.size());
  AppendArrayToString<high_precision_output>(arr.data(), count, out);
}

/*!
* Converts an array to a string with values separated by the space character.
* This method replaces Common's ``ArrayToString`` and ``ArrayToStringFast`` functionality
* and is locale-independent.
*
* \note If ``high_precision_output`` is set to true,
*       floating point values are output with more digits of precision.
*/
template<bool high_precision_output = false, typename T>
inline static std::string ArrayToString(const std::vector<T>& arr, size_t n) {
  const size_t count = std::min(n, arr.size());
  if (count == 0) {
    return std::string("");
  }
  std::string out;
  const size_t est_per_elem = std::is_floating_point_v<T> ? (high_precision_output ? 22 : 10) : 4;
  if (count <= out.max_size() / est_per_elem) {
    out.reserve(count * est_per_elem);
  }
  AppendArrayToString<high_precision_output>(arr.data(), count, &out);
  return out;
}


}  // namespace CommonC


}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_COMMON_H_
