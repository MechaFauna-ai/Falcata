/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_LEAN_FP64_CUH_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_LEAN_FP64_CUH_

// Device helpers of the objectives' lean FP64 gradient paths (cuda_plan key gradient_fp64_lean): conversions and range
// checks by bit manipulation on the integer pipe, the certificate that a double approximation rounds to the same float
// as the exact expression, and exp(x) with few FP64 operations.

#ifdef USE_CUDA

#include <Falcata/meta.h>

#include <type_traits>

namespace Falcata {

// The lean paths store floats that provably equal static_cast<score_t> of the original double expression, which holds
// only when score_t is float; with SCORE_T_USE_DOUBLE (meta.h) the original stores the unrounded double, so the lean
// paths are compiled out there.
constexpr bool kLeanScoreIsFloat = std::is_same<score_t, float>::value;

// double -> float truncating the mantissa (relative error < 2^-23; zero below float's normal range, infinite from
// 2^128 up).
__device__ __forceinline__ float LeanTruncateToFloat(const double v) {
  const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));  // NOLINT(runtime/int)
  const int biased = static_cast<int>((bits >> 52) & 0x7ffu);
  if (biased <= 1023 - 127) {
    return 0.0f;
  }
  if (biased >= 1023 + 128) {
    return (bits >> 63) ? -INFINITY : INFINITY;
  }
  const unsigned int sign = static_cast<unsigned int>(bits >> 63) << 31;
  const unsigned int fbits = sign | (static_cast<unsigned int>(biased - 1023 + 127) << 23) |
                             static_cast<unsigned int>((bits >> 29) & 0x7fffffu);
  return __int_as_float(static_cast<int>(fbits));
}

// double -> float rounding half away from zero (relative error <= 2^-24; zero below float's normal range, infinite from
// 2^127 up).
__device__ __forceinline__ float LeanRoundToFloat(const double v) {
  const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));  // NOLINT(runtime/int)
  const int biased = static_cast<int>((bits >> 52) & 0x7ffu);
  if (biased <= 1023 - 127) {
    return 0.0f;
  }
  if (biased >= 1023 + 127) {
    return (bits >> 63) ? -INFINITY : INFINITY;
  }
  const unsigned long long magnitude = (bits & 0x7fffffffffffffffull) + (1ull << 28);  // NOLINT(runtime/int)
  const unsigned int fbits = (static_cast<unsigned int>(bits >> 63) << 31) |
                             (static_cast<unsigned int>(magnitude >> 29) - (static_cast<unsigned int>(1023 - 127) << 23));
  return __int_as_float(static_cast<int>(fbits));
}

// Exact float -> double for normal floats and +-0.0f only (not subnormals, NaN, or Inf).
__device__ __forceinline__ double LeanFloatToDouble(const float f) {
  const unsigned int fbits = static_cast<unsigned int>(__float_as_int(f));
  const unsigned long long sign = static_cast<unsigned long long>(fbits >> 31) << 63;  // NOLINT(runtime/int)
  if ((fbits & 0x7fffffffu) == 0) {
    return __longlong_as_double(static_cast<long long>(sign));  // NOLINT(runtime/int)
  }
  const unsigned long long biased = ((fbits >> 23) & 0xffu) - 127 + 1023;  // NOLINT(runtime/int)
  return __longlong_as_double(static_cast<long long>(sign | (biased << 52) |  // NOLINT(runtime/int)
                                                     (static_cast<unsigned long long>(fbits & 0x7fffffu) << 29)));  // NOLINT(runtime/int)
}

// Exact float -> double, returning false for subnormals, Inf, or NaN so the caller falls back.
__device__ __forceinline__ bool LeanFloatToDoubleChecked(const float f, double* out) {
  const unsigned int fbits = static_cast<unsigned int>(__float_as_int(f));
  const unsigned int exp = (fbits >> 23) & 0xffu;
  const unsigned long long sign = static_cast<unsigned long long>(fbits >> 31) << 63;  // NOLINT(runtime/int)
  if (exp == 0) {
    if ((fbits & 0x7fffffu) != 0) {
      return false;
    }
    *out = __longlong_as_double(static_cast<long long>(sign));  // NOLINT(runtime/int)
    return true;
  }
  if (exp == 0xffu) {
    return false;
  }
  const unsigned long long biased = static_cast<unsigned long long>(exp) + (1023 - 127);  // NOLINT(runtime/int)
  *out = __longlong_as_double(static_cast<long long>(  // NOLINT(runtime/int)
      sign | (biased << 52) | (static_cast<unsigned long long>(fbits & 0x7fffffu) << 29)));  // NOLINT(runtime/int)
  return true;
}

// v is far enough inside double's normal range that a product with it stays rounded relatively.
__device__ __forceinline__ bool LeanWideNormal(const double v) {
  const int biased = static_cast<int>((static_cast<unsigned long long>(__double_as_longlong(v)) >> 52) & 0x7ffu);  // NOLINT(runtime/int)
  return biased >= 64 && biased <= 2047 - 64;
}

// v's float rounding when every double within margin_ulps of v's double ulps rounds to it: v's distance to the
// nearest float rounding midpoint (|low 29 mantissa bits - 2^28| ulps) exceeds the margin, and v and its rounding lie
// in float's normal range (2^-125 <= |v| < 2^127). Then round-to-nearest is add half an ulp and truncate.
__device__ __forceinline__ bool LeanSettledFloat(const double v, const float margin_ulps, float* out) {
  const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));  // NOLINT(runtime/int)
  const int biased = static_cast<int>((bits >> 52) & 0x7ffu);
  const int low = static_cast<int>(bits & ((1ull << 29) - 1));
  const int dist = low >= (1 << 28) ? low - (1 << 28) : (1 << 28) - low;
  if (biased < 1023 - 125 || biased > 1023 + 126 || !(margin_ulps < static_cast<float>(1 << 27)) ||
      dist <= static_cast<int>(margin_ulps) + 1) {
    return false;
  }
  const unsigned long long magnitude = (bits & 0x7fffffffffffffffull) + (1ull << 28);  // NOLINT(runtime/int)
  const unsigned int fbits = static_cast<unsigned int>(bits >> 63) << 31 |
                             (static_cast<unsigned int>(magnitude >> 29) - (static_cast<unsigned int>(1023 - 127) << 23));
  *out = __int_as_float(static_cast<int>(fbits));
  return true;
}

// LeanSettledFloat for a value that cannot be negative: false for a set sign bit, and +0.0f for every v < 2^-151,
// which rounds to zero.
__device__ __forceinline__ bool LeanSettledNonNegFloat(const double v, const float margin_ulps, float* out) {
  const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));  // NOLINT(runtime/int)
  if ((bits >> 63) != 0 || !(margin_ulps < static_cast<float>(1 << 27))) {
    return false;
  }
  const int biased = static_cast<int>((bits >> 52) & 0x7ffu);
  if (biased < 1023 - 151) {
    *out = 0.0f;
    return true;
  }
  const int low = static_cast<int>(bits & ((1ull << 29) - 1));
  const int dist = low >= (1 << 28) ? low - (1 << 28) : (1 << 28) - low;
  if (biased < 1023 - 125 || biased > 1023 + 126 || dist <= static_cast<int>(margin_ulps) + 1) {
    return false;
  }
  const unsigned long long magnitude = bits + (1ull << 28);  // NOLINT(runtime/int)
  const unsigned int fbits =
    static_cast<unsigned int>(magnitude >> 29) - (static_cast<unsigned int>(1023 - 127) << 23);
  *out = __int_as_float(static_cast<int>(fbits));
  return true;
}

// Internal linkage per TU so no cross-TU device linkage is required with CUDA_SEPARABLE_COMPILATION OFF.
static __device__ const double kLeanExp2Table[64] = {  // 2^(j/64), j = 0..63, rounded to nearest double
  0x1.0000000000000p+0, 0x1.02c9a3e778061p+0, 0x1.059b0d3158574p+0, 0x1.0874518759bc8p+0,
  0x1.0b5586cf9890fp+0, 0x1.0e3ec32d3d1a2p+0, 0x1.11301d0125b51p+0, 0x1.1429aaea92de0p+0,
  0x1.172b83c7d517bp+0, 0x1.1a35beb6fcb75p+0, 0x1.1d4873168b9aap+0, 0x1.2063b88628cd6p+0,
  0x1.2387a6e756238p+0, 0x1.26b4565e27cddp+0, 0x1.29e9df51fdee1p+0, 0x1.2d285a6e4030bp+0,
  0x1.306fe0a31b715p+0, 0x1.33c08b26416ffp+0, 0x1.371a7373aa9cbp+0, 0x1.3a7db34e59ff7p+0,
  0x1.3dea64c123422p+0, 0x1.4160a21f72e2ap+0, 0x1.44e086061892dp+0, 0x1.486a2b5c13cd0p+0,
  0x1.4bfdad5362a27p+0, 0x1.4f9b2769d2ca7p+0, 0x1.5342b569d4f82p+0, 0x1.56f4736b527dap+0,
  0x1.5ab07dd485429p+0, 0x1.5e76f15ad2148p+0, 0x1.6247eb03a5585p+0, 0x1.6623882552225p+0,
  0x1.6a09e667f3bcdp+0, 0x1.6dfb23c651a2fp+0, 0x1.71f75e8ec5f74p+0, 0x1.75feb564267c9p+0,
  0x1.7a11473eb0187p+0, 0x1.7e2f336cf4e62p+0, 0x1.82589994cce13p+0, 0x1.868d99b4492edp+0,
  0x1.8ace5422aa0dbp+0, 0x1.8f1ae99157736p+0, 0x1.93737b0cdc5e5p+0, 0x1.97d829fde4e50p+0,
  0x1.9c49182a3f090p+0, 0x1.a0c667b5de565p+0, 0x1.a5503b23e255dp+0, 0x1.a9e6b5579fdbfp+0,
  0x1.ae89f995ad3adp+0, 0x1.b33a2b84f15fbp+0, 0x1.b7f76f2fb5e47p+0, 0x1.bcc1e904bc1d2p+0,
  0x1.c199bdd85529cp+0, 0x1.c67f12e57d14bp+0, 0x1.cb720dcef9069p+0, 0x1.d072d4a07897cp+0,
  0x1.d5818dcfba487p+0, 0x1.da9e603db3285p+0, 0x1.dfc97337b9b5fp+0, 0x1.e502ee78b3ff6p+0,
  0x1.ea4afa2a490dap+0, 0x1.efa1bee615a27p+0, 0x1.f50765b6e4540p+0, 0x1.fa7c1819e90d8p+0
};

// exp(x) for |x| <= 80 (the caller checks the range) to < 2^-46.5 relative: e^x = 2^m 2^(j/64) e^r with
// k = 64 m + j = rint(x 64 / ln2) (from x's truncated float: |k| <= 7400) and r = x - k ln2/64 by two FMAs with ln2/64's
// double split (|r| <= 0.00543, error < 2^-60 absolute); e^r = 1 + r (1 + r (1/2 + r t)), t = 1/3! + r/4! + r^2/5! +
// r^3/6! in fp32 (|r^3 t| < 2.7e-8; t's error incl. the truncated r about 2^-23 relative: about 2^-48 of e^r, < 2^-46.2
// with a loose 2^-21 on t; the series truncated after r^6: < 2^-60), the head in double Horner; the table's 2^(j/64)
// (rounded, 2^-53) and the exact power of two.
__device__ __forceinline__ double LeanExp(const double x) {
  const float kf = rintf(LeanTruncateToFloat(x) * 92.3324826168936f);  // 64 / ln2
  const int k = static_cast<int>(kf);
  const double kd = LeanFloatToDouble(kf);
  double r = fma(-kd, 0x1.62e42fefa39efp-7, x);  // ln2/64, high and low parts
  r = fma(-kd, 0x1.abc9e3b39803fp-62, r);
  const float rf = LeanTruncateToFloat(r);
  float t = 1.38888888888888889e-03f;  // 1/6!
  t = fmaf(t, rf, 8.33333333333333333e-03f);  // 1/5!
  t = fmaf(t, rf, 4.16666666666666667e-02f);  // 1/4!
  t = fmaf(t, rf, 1.66666666666666667e-01f);  // 1/3!
  double p = fma(LeanFloatToDouble(t), r, 0.5);
  p = fma(p, r, 1.0);
  p = fma(p, r, 1.0);
  const double scaled = p * kLeanExp2Table[k & 63];  // in [0.99, 2.01): 2^m keeps it normal for |m| <= 116
  return __longlong_as_double(__double_as_longlong(scaled) + (static_cast<long long>(k >> 6) << 52));  // NOLINT(runtime/int)
}

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_LEAN_FP64_CUH_
