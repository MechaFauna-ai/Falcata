/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "datetime_parser.hpp"

#include <Falcata/utils/log.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace Falcata {

namespace {

inline bool IsSpaceAscii(char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline bool IsDigitAscii(char c) {
  return c >= '0' && c <= '9';
}

inline bool IsLeapYear(int32_t y) {
  return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
}

inline int32_t DaysInMonth(int32_t y, int32_t m) {
  static constexpr int32_t kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  if (m < 1 || m > 12) return 0;
  if (m == 2 && IsLeapYear(y)) return 29;
  return kDays[m - 1];
}

inline int32_t DayOfYear(int32_t y, int32_t m, int32_t d) {
  static constexpr int32_t kCum[12] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
  int32_t doy = kCum[m - 1] + d;
  if (m > 2 && IsLeapYear(y)) ++doy;
  return doy;
}

// Howard Hinnant's exact civil-from-days formula: days since 1970-01-01 (Thursday).
inline int64_t DaysFromCivil(int32_t y, int32_t m, int32_t d) {
  const int64_t yr = static_cast<int64_t>(y) - (m <= 2 ? 1 : 0);
  const int64_t era = (yr >= 0 ? yr : yr - 399) / 400;
  const uint64_t yoe = static_cast<uint64_t>(yr - era * 400);
  const uint64_t mp = static_cast<uint64_t>(m + (m > 2 ? -3 : 9));
  const uint64_t doy = (153u * mp + 2u) / 5u + static_cast<uint64_t>(d) - 1u;
  const uint64_t doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
  return era * 146097 + static_cast<int64_t>(doe) - 719468;
}

// 0 = Monday .. 6 = Sunday (1970-01-01 was Thursday = 3).
inline int32_t WeekdayFromDays(int64_t z) {
  const int64_t r = (z + 3) % 7;
  return static_cast<int32_t>(r < 0 ? (r + 7) : r);
}

struct ParsedDate {
  int32_t a = 0;
  int32_t b = 0;
  int32_t c = 0;
  int32_t a_digits = 0;
  int32_t c_digits = 0;
  double frac_day = 0.0;
};

inline bool ParseUint(const char*& p, int32_t min_d, int32_t max_d, int32_t* out_val, int32_t* out_digits) {
  int32_t val = 0;
  int32_t digits = 0;
  while (IsDigitAscii(*p) && digits < max_d) {
    val = val * 10 + (*p - '0');
    ++p;
    ++digits;
  }
  if (digits < min_d || IsDigitAscii(*p)) return false;
  *out_val = val;
  if (out_digits != nullptr) *out_digits = digits;
  return true;
}

bool TokenizeDateString(const char* s, ParsedDate* out) {
  if (s == nullptr) return false;
  const char* p = s;
  while (*p != '\0' && IsSpaceAscii(*p)) ++p;
  if (*p == '\0') return false;

  int32_t a = 0, b = 0, c = 0, ad = 0, bd = 0, cd = 0;
  if (!ParseUint(p, 1, 4, &a, &ad)) return false;
  const char sep = *p;
  if (sep != '-' && sep != '/') return false;
  ++p;
  if (!ParseUint(p, 1, 2, &b, &bd)) return false;
  if (*p != sep) return false;
  ++p;
  if (!ParseUint(p, 1, 4, &c, &cd)) return false;

  double frac_day = 0.0;
  if (*p == ' ' || *p == 'T' || *p == 't') {
    const bool is_t_sep = (*p == 'T' || *p == 't');
    const char* after_sep = p + 1;
    if (!is_t_sep) {
      while (*after_sep == ' ') ++after_sep;
    }
    if (is_t_sep && *after_sep == '\0') return false;  // reject trailing 'T' without time
    if (*after_sep != '\0') {
      int32_t hh = 0, mm = 0, ss = 0;
      const char* tp = after_sep;
      if (!ParseUint(tp, 1, 2, &hh, nullptr) || *tp != ':') return false;
      ++tp;
      if (!ParseUint(tp, 2, 2, &mm, nullptr)) return false;
      if (*tp == ':') {
        ++tp;
        if (!ParseUint(tp, 2, 2, &ss, nullptr)) return false;
        if (*tp == '.') {
          ++tp;
          int32_t fdigits = 0;
          while (IsDigitAscii(*tp) && fdigits < 9) {
            ++tp;
            ++fdigits;
          }
          if (fdigits == 0) return false;
        }
      }
      int32_t tz_offset_sec = 0;
      if (*tp == 'Z' || *tp == 'z') {
        ++tp;
      } else if (*tp == '+' || *tp == '-') {
        // Accept +HH:MM, +HHMM, or +HH timezone suffix and convert to UTC.
        const int32_t tz_sign = (*tp == '+') ? 1 : -1;
        ++tp;
        if (!IsDigitAscii(tp[0]) || !IsDigitAscii(tp[1])) return false;
        const int32_t tzh = (tp[0] - '0') * 10 + (tp[1] - '0');
        tp += 2;
        int32_t tzm = 0;
        if (*tp == ':') {
          ++tp;
          if (!IsDigitAscii(tp[0]) || !IsDigitAscii(tp[1])) return false;
          tzm = (tp[0] - '0') * 10 + (tp[1] - '0');
          tp += 2;
          if (IsDigitAscii(*tp)) return false;
        } else if (IsDigitAscii(*tp)) {
          if (!IsDigitAscii(tp[0]) || !IsDigitAscii(tp[1])) return false;
          tzm = (tp[0] - '0') * 10 + (tp[1] - '0');
          tp += 2;
          if (IsDigitAscii(*tp)) return false;
        }
        if (tzh > 23 || tzm > 59) return false;
        tz_offset_sec = tz_sign * (tzh * 3600 + tzm * 60);
      }
      if (hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 59) return false;
      frac_day = static_cast<double>(hh * 3600 + mm * 60 + ss - tz_offset_sec) / 86400.0;
      p = tp;
    } else {
      p = after_sep;
    }
  }
  while (*p != '\0' && IsSpaceAscii(*p)) ++p;
  if (*p != '\0') return false;

  out->a = a;
  out->b = b;
  out->c = c;
  out->a_digits = ad;
  out->c_digits = cd;
  out->frac_day = frac_day;
  return true;
}

inline bool ExtractYMD(const ParsedDate& pd, int32_t fmt, int32_t* y, int32_t* m, int32_t* d) {
  if (fmt == kDatetimeFormatYMD) {
    if (pd.a_digits != 4 || pd.c_digits > 2) return false;
    *y = pd.a;
    *m = pd.b;
    *d = pd.c;
  } else if (fmt == kDatetimeFormatDMY) {
    if (pd.c_digits != 4 || pd.a_digits > 2) return false;
    *d = pd.a;
    *m = pd.b;
    *y = pd.c;
  } else if (fmt == kDatetimeFormatMDY) {
    if (pd.c_digits != 4 || pd.a_digits > 2) return false;
    *m = pd.a;
    *d = pd.b;
    *y = pd.c;
  } else {
    return false;
  }
  if (*y < 1900 || *y > 2150) return false;
  const int32_t dim = DaysInMonth(*y, *m);
  if (dim <= 0 || *d < 1 || *d > dim) return false;
  return true;
}

}  // namespace

void ParseDatetimeStringsColumn(const char* const* strings,
                                int64_t n_rows,
                                int32_t format_hint,
                                int32_t* out_detected_format,
                                double* out_features,
                                int64_t out_len) {
  CHECK_NOTNULL(out_detected_format);
  if (n_rows < 0) {
    Log::Fatal("FLC_ParseDatetimeStrings: n_rows (%" PRId64 ") must be >= 0", n_rows);
  }
  if (format_hint < kDatetimeFormatNone || format_hint > kDatetimeFormatMDY) {
    Log::Fatal("FLC_ParseDatetimeStrings: invalid format_hint %d (expected 0..3)", format_hint);
  }
  if (n_rows > 0) {
    CHECK_NOTNULL(strings);
  }
  if (n_rows == 0) {
    *out_detected_format = format_hint;
    return;
  }

  int32_t eff_fmt = format_hint;
  if (eff_fmt == kDatetimeFormatNone) {
    constexpr int64_t kMaxSample = 2048;
    const int64_t step = (n_rows > kMaxSample) ? (n_rows / kMaxSample) : 1;
    int64_t non_empty = 0;
    int64_t ok_ymd = 0, ok_dmy = 0, ok_mdy = 0;
    int64_t min_ymd = std::numeric_limits<int64_t>::max(), max_ymd = std::numeric_limits<int64_t>::min();
    int64_t min_dmy = std::numeric_limits<int64_t>::max(), max_dmy = std::numeric_limits<int64_t>::min();
    int64_t min_mdy = std::numeric_limits<int64_t>::max(), max_mdy = std::numeric_limits<int64_t>::min();
    for (int64_t i = 0; i < n_rows; i += step) {
      const char* s = strings[i];
      if (s == nullptr) continue;
      while (*s != '\0' && IsSpaceAscii(*s)) ++s;
      if (*s == '\0') continue;
      ++non_empty;
      ParsedDate pd;
      if (!TokenizeDateString(s, &pd)) continue;
      int32_t y = 0, m = 0, d = 0;
      if (ExtractYMD(pd, kDatetimeFormatYMD, &y, &m, &d)) {
        ++ok_ymd;
        const int64_t dv = DaysFromCivil(y, m, d);
        if (dv < min_ymd) min_ymd = dv;
        if (dv > max_ymd) max_ymd = dv;
      }
      if (ExtractYMD(pd, kDatetimeFormatDMY, &y, &m, &d)) {
        ++ok_dmy;
        const int64_t dv = DaysFromCivil(y, m, d);
        if (dv < min_dmy) min_dmy = dv;
        if (dv > max_dmy) max_dmy = dv;
      }
      if (ExtractYMD(pd, kDatetimeFormatMDY, &y, &m, &d)) {
        ++ok_mdy;
        const int64_t dv = DaysFromCivil(y, m, d);
        if (dv < min_mdy) min_mdy = dv;
        if (dv > max_mdy) max_mdy = dv;
      }
    }
    const int64_t min_ok = std::max<int64_t>(4, (non_empty * 85 + 99) / 100);
    if (non_empty >= 4) {
      if (ok_ymd >= min_ok && max_ymd > min_ymd) {
        eff_fmt = kDatetimeFormatYMD;
      } else {
        const bool dmy_ok = (ok_dmy >= min_ok && max_dmy > min_dmy);
        const bool mdy_ok = (ok_mdy >= min_ok && max_mdy > min_mdy);
        if (dmy_ok && mdy_ok) {
          eff_fmt = (ok_mdy > ok_dmy) ? kDatetimeFormatMDY : kDatetimeFormatDMY;
        } else if (dmy_ok) {
          eff_fmt = kDatetimeFormatDMY;
        } else if (mdy_ok) {
          eff_fmt = kDatetimeFormatMDY;
        }
      }
    }
    *out_detected_format = eff_fmt;
    if (eff_fmt == kDatetimeFormatNone) {
      return;
    }
  } else {
    *out_detected_format = eff_fmt;
  }

  if (out_features == nullptr) {
    return;
  }
  if (n_rows > std::numeric_limits<int64_t>::max() / kDatetimeNumFeatures) {
    Log::Fatal("FLC_ParseDatetimeStrings: output length overflows int64");
  }
  const int64_t req = n_rows * kDatetimeNumFeatures;
  if (out_len < req) {
    Log::Fatal("FLC_ParseDatetimeStrings: out_len (%" PRId64 ") < required (%" PRId64 ")", out_len, req);
  }
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  for (int64_t i = 0; i < n_rows; ++i) {
    double* row = out_features + i * kDatetimeNumFeatures;
    ParsedDate pd;
    int32_t y = 0, m = 0, d = 0;
    if (TokenizeDateString(strings[i], &pd) && ExtractYMD(pd, eff_fmt, &y, &m, &d)) {
      const int64_t z = DaysFromCivil(y, m, d);
      row[0] = static_cast<double>(z) + pd.frac_day;
      row[1] = static_cast<double>(y);
      row[2] = static_cast<double>(m);
      row[3] = static_cast<double>(d);
      row[4] = static_cast<double>(WeekdayFromDays(z));
      row[5] = static_cast<double>(DayOfYear(y, m, d));
    } else {
      for (int32_t k = 0; k < kDatetimeNumFeatures; ++k) row[k] = qnan;
    }
  }
}

}  // namespace Falcata
