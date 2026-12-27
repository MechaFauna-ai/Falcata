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

// Zero-FP64 double-float (hi + lo, ~48 bits of significand using strict round-to-nearest FP32 arithmetic) helpers.
// Eliminates FP64 pipe bottlenecks on 1/32- and 1/64-rate FP64 GPUs (sm_75/86/89/120) while certifying exact
// IEEE-754 float rounding against the original double expression.
struct LeanDF {
  float hi;
  float lo;
};

__device__ __forceinline__ LeanDF LeanQuickTwoSum(const float a, const float b) {
  const float s = __fadd_rn(a, b);
  const float e = __fsub_rn(b, __fsub_rn(s, a));
  return {s, e};
}

__device__ __forceinline__ LeanDF LeanTwoSum(const float a, const float b) {
  const float s = __fadd_rn(a, b);
  const float bb = __fsub_rn(s, a);
  const float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
  return {s, e};
}

__device__ __forceinline__ LeanDF LeanTwoProd(const float a, const float b) {
  const float p = __fmul_rn(a, b);
  const float e = __fmaf_rn(a, b, -p);
  return {p, e};
}

__device__ __forceinline__ LeanDF LeanDFAdd(const LeanDF a, const LeanDF b) {
  const LeanDF s = LeanTwoSum(a.hi, b.hi);
  const float t = __fadd_rn(a.lo, b.lo);
  return LeanTwoSum(s.hi, __fadd_rn(s.lo, t));
}

__device__ __forceinline__ LeanDF LeanDFSub(const LeanDF a, const LeanDF b) {
  return LeanDFAdd(a, {-b.hi, -b.lo});
}

__device__ __forceinline__ LeanDF LeanDFMul(const LeanDF a, const LeanDF b) {
  const LeanDF p = LeanTwoProd(a.hi, b.hi);
  const float e = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo));
  return LeanQuickTwoSum(p.hi, e);
}

__device__ __forceinline__ LeanDF LeanDFMulF(const LeanDF a, const float b) {
  const LeanDF p = LeanTwoProd(a.hi, b);
  const float e = __fmaf_rn(a.lo, b, p.lo);
  return LeanQuickTwoSum(p.hi, e);
}

// True iff |v| in [2^-60, 2^97) (biased exponent in [67, 223]). Even under --ftz=true, both hi and every
// intermediate product/residual/error term down to ~2^-48 * |v| (>= 2^-108) stay strictly normal (>> 2^-126).
__device__ __forceinline__ bool LeanDFInSafeRange(const float v) {
  const unsigned int exp_bits = static_cast<unsigned int>(__float_as_int(v)) & 0x7f800000u;
  return exp_bits >= (67u << 23) && exp_bits <= (223u << 23);
}

// Zero-FP64 double -> LeanDF via integer bit extraction: exact for +-0.0, relative error <= 2^-48 for |v| in
// [2^-60, 2^97) (strictly normal hi and lo, |lo| <= ulp(hi)). Returns false outside that range (subnormals, Inf, NaN).
__device__ __forceinline__ bool LeanDoubleToDF(const double v, LeanDF* out) {
  const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));  // NOLINT(runtime/int)
  const unsigned int sign = static_cast<unsigned int>(bits >> 63) << 31;
  const unsigned long long abs_bits = bits & 0x7fffffffffffffffull;  // NOLINT(runtime/int)
  if (abs_bits == 0ull) {
    out->hi = __int_as_float(static_cast<int>(sign));
    out->lo = 0.0f;
    return true;
  }
  const int biased = static_cast<int>(abs_bits >> 52);
  if (biased < 1023 - 60 || biased > 1023 + 96) {
    return false;
  }
  const unsigned int hi_bits = sign | (static_cast<unsigned int>(biased - (1023 - 127)) << 23) |
                               static_cast<unsigned int>((abs_bits >> 29) & 0x7fffffu);
  const float hi = __int_as_float(static_cast<int>(hi_bits));
  const unsigned int rem = static_cast<unsigned int>(abs_bits & 0x1fffffffu);
  float lo = 0.0f;
  if (rem != 0u) {
    const int lz = __clz(static_cast<int>(rem));  // in [3, 31]
    const int lo_exp = biased - 917 - lz;         // >= 963 - 917 - 31 = 15 (strictly normal)
    const unsigned int rem_norm = rem << lz;
    const unsigned int lo_mant_round = (rem_norm >> 8) + ((rem_norm >> 7) & 1u);
    const unsigned int lo_bits = sign | ((static_cast<unsigned int>(lo_exp - 1) << 23) + lo_mant_round);
    lo = __int_as_float(static_cast<int>(lo_bits));
  }
  out->hi = hi;
  out->lo = lo;
  return true;
}

// 2^(j/512), j = 0..511, split into exact round-to-nearest (hi, lo) float pairs (relative error < 2^-49.0).
static __device__ const LeanDF kLeanExp2Table512DF[512] = {
  {0x1.0p+0f, 0x0.0p+0f}, {0x1.0058C8p+0f, 0x1.B68702p-26f},
  {0x1.00B1Bp+0f, -0x1.6950Dp-26f}, {0x1.010AB6p+0f, -0x1.34D0BCp-26f},
  {0x1.0163DAp+0f, 0x1.3F6666p-25f}, {0x1.01BD1Ep+0f, 0x1.DC5C2Ep-26f},
  {0x1.021682p+0f, -0x1.789FBp-25f}, {0x1.027004p+0f, -0x1.DF89DEp-25f},
  {0x1.02C9A4p+0f, -0x1.887FAp-28f}, {0x1.032364p+0f, -0x1.5EA7ECp-27f},
  {0x1.037D42p+0f, 0x1.C2377Ap-25f}, {0x1.03D742p+0f, -0x1.CDD4AEp-25f},
  {0x1.04315Ep+0f, 0x1.0DCFFp-25f}, {0x1.048B9Cp+0f, -0x1.9534C4p-25f},
  {0x1.04E5F8p+0f, -0x1.A1356Ap-25f}, {0x1.054072p+0f, 0x1.FF05D8p-26f},
  {0x1.059B0Ep+0f, -0x1.9D4F52p-25f}, {0x1.05F5C8p+0f, -0x1.61E828p-25f},
  {0x1.0650Ap+0f, 0x1.C783F2p-25f}, {0x1.06AB9Ap+0f, -0x1.66FE1p-30f},
  {0x1.0706B2p+0f, 0x1.3BBEDCp-25f}, {0x1.0761EAp+0f, 0x1.B24A92p-25f},
  {0x1.07BD42p+0f, 0x1.6E5506p-25f}, {0x1.0818BAp+0f, 0x1.0B9F4Cp-26f},
  {0x1.087452p+0f, -0x1.E2990Ep-26f}, {0x1.08D008p+0f, 0x1.1F0128p-25f},
  {0x1.092BEp+0f, -0x1.333F04p-25f}, {0x1.0987D6p+0f, 0x1.701716p-28f},
  {0x1.09E3ECp+0f, 0x1.58DE7p-25f}, {0x1.0A4024p+0f, -0x1.9C8D1Ep-25f},
  {0x1.0A9C7Ap+0f, -0x1.3831BAp-26f}, {0x1.0AF8Fp+0f, 0x1.C1A72Ap-27f},
  {0x1.0B5586p+0f, 0x1.9F3122p-25f}, {0x1.0BB23Ep+0f, -0x1.F309Bp-26f},
  {0x1.0C0F14p+0f, 0x1.791B22p-26f}, {0x1.0C6C0Cp+0f, -0x1.284A36p-25f},
  {0x1.0CC922p+0f, 0x1.6E48FEp-25f}, {0x1.0D265Ap+0f, 0x1.2D482Ep-26f},
  {0x1.0D83B2p+0f, 0x1.9CAEF6p-27f}, {0x1.0DE12Ap+0f, 0x1.EC98Cp-26f},
  {0x1.0E3EC4p+0f, -0x1.A585CCp-25f}, {0x1.0E9C7Cp+0f, 0x1.546272p-26f},
  {0x1.0EFA56p+0f, -0x1.02B1DAp-31f}, {0x1.0F585p+0f, 0x1.994736p-27f},
  {0x1.0FB66Ap+0f, 0x1.FFDA64p-25f}, {0x1.1014A6p+0f, 0x1.BE5474p-26f},
  {0x1.107302p+0f, 0x1.1AE468p-25f}, {0x1.10D18p+0f, -0x1.364C22p-25f},
  {0x1.11301Ep+0f, -0x1.FDB496p-25f}, {0x1.118EDCp+0f, -0x1.249A48p-25f},
  {0x1.11EDBAp+0f, 0x1.6BC556p-25f}, {0x1.124CBAp+0f, 0x1.CA34B8p-25f},
  {0x1.12ABDCp+0f, 0x1.B0C73p-30f}, {0x1.130B1Ep+0f, 0x1.325074p-27f},
  {0x1.136A82p+0f, -0x1.61BF6Ap-25f}, {0x1.13CA06p+0f, -0x1.CD1478p-26f},
  {0x1.1429AAp+0f, 0x1.D525BCp-25f}, {0x1.148972p+0f, -0x1.17B57Ap-25f},
  {0x1.14E95Ap+0f, -0x1.9619DAp-25f}, {0x1.154962p+0f, 0x1.C40A5p-27f},
  {0x1.15A98Cp+0f, 0x1.14B1CAp-25f}, {0x1.1609D8p+0f, 0x1.B03708p-27f},
  {0x1.166A46p+0f, -0x1.71C788p-25f}, {0x1.16CAD4p+0f, -0x1.B69046p-27f},
  {0x1.172B84p+0f, -0x1.C15742p-27f}, {0x1.178C56p+0f, -0x1.62A2AEp-25f},
  {0x1.17ED48p+0f, 0x1.A56EFp-26f}, {0x1.184E5Ep+0f, -0x1.B8FD26p-25f},
  {0x1.18AF94p+0f, -0x1.DCDC86p-26f}, {0x1.1910ECp+0f, -0x1.6C82F8p-26f},
  {0x1.197266p+0f, -0x1.F228B4p-26f}, {0x1.19D402p+0f, -0x1.9F7C48p-25f},
  {0x1.1A35BEp+0f, 0x1.6DF96Ep-25f}, {0x1.1A979Ep+0f, 0x1.1B1E7Cp-27f},
  {0x1.1AF9Ap+0f, -0x1.FB1D78p-26f}, {0x1.1B5BC2p+0f, 0x1.B8817Ep-25f},
  {0x1.1BBE08p+0f, 0x1.011734p-26f}, {0x1.1C207p+0f, -0x1.1BA9DCp-26f},
  {0x1.1C82FAp+0f, -0x1.5AFC72p-25f}, {0x1.1CE5A6p+0f, -0x1.CF3F18p-25f},
  {0x1.1D4874p+0f, -0x1.D2E8CAp-25f}, {0x1.1DAB64p+0f, -0x1.4E3D44p-25f},
  {0x1.1E0E76p+0f, -0x1.4BBFDAp-28f}, {0x1.1E71AAp+0f, 0x1.B333Dp-25f},
  {0x1.1ED502p+0f, 0x1.7E6C8Ep-27f}, {0x1.1F387Cp+0f, -0x1.8C971Ep-30f},
  {0x1.1F9C18p+0f, 0x1.0E3394p-26f}, {0x1.1FFFD8p+0f, -0x1.CDFB7Cp-25f},
  {0x1.2063B8p+0f, 0x1.0C519Ap-25f}, {0x1.20C7BCp+0f, 0x1.2DFF82p-25f},
  {0x1.212BE4p+0f, -0x1.50EAFCp-25f}, {0x1.21902Cp+0f, 0x1.A7A138p-25f},
  {0x1.21F49Ap+0f, -0x1.D0446Ep-25f}, {0x1.225928p+0f, 0x1.7E0F94p-27f},
  {0x1.22BDDAp+0f, 0x1.3C8968p-27f}, {0x1.2322Bp+0f, -0x1.E9388p-25f},
  {0x1.2387A6p+0f, 0x1.CEAC48p-25f}, {0x1.23ECC2p+0f, -0x1.C3B7E4p-27f},
  {0x1.2452p+0f, -0x1.1F7AFEp-26f}, {0x1.24B76p+0f, 0x1.8A8FE2p-25f},
  {0x1.251CE4p+0f, 0x1.F654C8p-25f}, {0x1.25828Cp+0f, 0x1.97E88p-26f},
  {0x1.25E858p+0f, -0x1.DC2632p-25f}, {0x1.264E46p+0f, -0x1.E9869p-25f},
  {0x1.26B456p+0f, 0x1.789F38p-26f}, {0x1.271A8Cp+0f, -0x1.D21EBAp-25f},
  {0x1.2780E4p+0f, -0x1.7C441Ap-25f}, {0x1.27E75Ep+0f, 0x1.D67574p-25f},
  {0x1.284DFEp+0f, 0x1.F5638p-28f}, {0x1.28B4Cp+0f, 0x1.D507E6p-25f},
  {0x1.291BA8p+0f, -0x1.4DC892p-25f}, {0x1.2982B2p+0f, -0x1.110CD4p-25f},
  {0x1.29E9Ep+0f, -0x1.5C0424p-25f}, {0x1.2A513p+0f, 0x1.EA1ACCp-25f},
  {0x1.2AB8A6p+0f, 0x1.B443C4p-26f}, {0x1.2B204p+0f, -0x1.CC517p-27f},
  {0x1.2B87FEp+0f, -0x1.E4A4CEp-25f}, {0x1.2BEFDEp+0f, 0x1.3CB8Ap-26f},
  {0x1.2C57E4p+0f, -0x1.A23934p-26f}, {0x1.2CC00Cp+0f, 0x1.E5ED82p-25f},
  {0x1.2D285Ap+0f, 0x1.B900C2p-26f}, {0x1.2D90CCp+0f, 0x1.5D5346p-28f},
  {0x1.2DF962p+0f, -0x1.37D4EEp-29f}, {0x1.2E621Cp+0f, 0x1.C14834p-28f},
  {0x1.2ECAFAp+0f, 0x1.27C5EAp-25f}, {0x1.2F33FEp+0f, -0x1.2B7566p-25f},
  {0x1.2F9D24p+0f, 0x1.57B10Ep-25f}, {0x1.30067p+0f, 0x1.94F7FAp-26f},
  {0x1.306FEp+0f, 0x1.4636E2p-25f}, {0x1.30D976p+0f, -0x1.1BCAp-25f},
  {0x1.31432Ep+0f, 0x1.BDD66p-25f}, {0x1.31AD0Cp+0f, 0x1.EC7DD6p-25f},
  {0x1.32171p+0f, -0x1.D993E8p-27f}, {0x1.328138p+0f, -0x1.515A98p-25f},
  {0x1.32EB84p+0f, -0x1.15C574p-26f}, {0x1.3355F4p+0f, 0x1.F68BC4p-25f},
  {0x1.33C08Cp+0f, -0x1.B37D2p-25f}, {0x1.342B46p+0f, 0x1.213AECp-26f},
  {0x1.349626p+0f, 0x1.B8FE8Cp-26f}, {0x1.35012Cp+0f, -0x1.6C562p-26f},
  {0x1.356C56p+0f, -0x1.B5803Cp-30f}, {0x1.35D7A6p+0f, -0x1.10451Ap-25f},
  {0x1.36431Ap+0f, 0x1.6F441Ep-27f}, {0x1.36AEB4p+0f, 0x1.419ADAp-27f},
  {0x1.371A74p+0f, -0x1.18AAC6p-25f}, {0x1.378658p+0f, 0x1.D3F668p-28f},
  {0x1.37F262p+0f, 0x1.8F3AA4p-27f}, {0x1.385E92p+0f, -0x1.058DFCp-26f},
  {0x1.38CAE6p+0f, 0x1.A0BB0Cp-25f}, {0x1.393762p+0f, -0x1.17A4FEp-25f},
  {0x1.39A402p+0f, -0x1.23AFC4p-26f}, {0x1.3A10C8p+0f, -0x1.678AAAp-26f},
  {0x1.3A7DB4p+0f, -0x1.634C02p-25f}, {0x1.3AEAC4p+0f, 0x1.79BE7Ep-25f},
  {0x1.3B57FCp+0f, -0x1.3930BAp-32f}, {0x1.3BC55Ap+0f, -0x1.BDA20Ep-25f},
  {0x1.3C32DCp+0f, 0x1.89D472p-27f}, {0x1.3CA086p+0f, -0x1.87DE1Ap-25f},
  {0x1.3D0E54p+0f, 0x1.3B785Cp-26f}, {0x1.3D7C4Ap+0f, -0x1.125Bp-25f},
  {0x1.3DEA64p+0f, 0x1.824684p-25f}, {0x1.3E58A6p+0f, 0x1.D8504Ep-27f},
  {0x1.3EC70Ep+0f, -0x1.C75D16p-29f}, {0x1.3F359Cp+0f, -0x1.AD1782p-29f},
  {0x1.3FA45p+0f, 0x1.2B2006p-26f}, {0x1.40132Cp+0f, -0x1.F0B944p-25f},
  {0x1.40822Cp+0f, 0x1.B3D012p-27f}, {0x1.40F154p+0f, -0x1.B5EC96p-28f},
  {0x1.4160A2p+0f, 0x1.F72E2Ap-28f}, {0x1.41D016p+0f, 0x1.E89B1Ep-25f},
  {0x1.423FB2p+0f, 0x1.C251A2p-26f}, {0x1.42AF74p+0f, 0x1.435E7Ep-25f},
  {0x1.431F5Ep+0f, -0x1.ABD5DAp-26f}, {0x1.438F6Ep+0f, -0x1.4FD134p-25f},
  {0x1.43FFA4p+0f, -0x1.ED18Bp-30f}, {0x1.447002p+0f, -0x1.F3797Ap-26f},
  {0x1.44E086p+0f, 0x1.8624B4p-30f}, {0x1.455132p+0f, -0x1.C52F06p-26f},
  {0x1.45C204p+0f, 0x1.53E918p-27f}, {0x1.4632FEp+0f, -0x1.8FF90Cp-28f},
  {0x1.46A41Ep+0f, 0x1.A3A00Ap-25f}, {0x1.471566p+0f, 0x1.F104FAp-25f},
  {0x1.4786D6p+0f, 0x1.A2CC8Ep-26f}, {0x1.47F86Ep+0f, -0x1.9FFC04p-25f},
  {0x1.486A2Cp+0f, -0x1.47D866p-25f}, {0x1.48DC1p+0f, 0x1.F52414p-25f},
  {0x1.494E1Ep+0f, 0x1.92AED2p-28f}, {0x1.49C052p+0f, 0x1.8B22D8p-25f},
  {0x1.4A32Bp+0f, -0x1.E50584p-25f}, {0x1.4AA532p+0f, 0x1.FD55B4p-25f},
  {0x1.4B17DEp+0f, 0x1.4DB6FAp-25f}, {0x1.4B8AB2p+0f, 0x1.3D5282p-28f},
  {0x1.4BFDAEp+0f, -0x1.593ABCp-25f}, {0x1.4C70Dp+0f, 0x1.CD4DF2p-26f},
  {0x1.4CE41Cp+0f, -0x1.FA0FBAp-26f}, {0x1.4D578Ep+0f, 0x1.176B0Ep-25f},
  {0x1.4DCB2Ap+0f, -0x1.8088BCp-26f}, {0x1.4E3EECp+0f, 0x1.97AF66p-25f},
  {0x1.4EB2D8p+0f, 0x1.D8ABFEp-28f}, {0x1.4F26ECp+0f, -0x1.747284p-26f},
  {0x1.4F9B28p+0f, -0x1.2C5A6Cp-25f}, {0x1.500F8Cp+0f, -0x1.FEC3B6p-26f},
  {0x1.508418p+0f, -0x1.759C24p-29f}, {0x1.50F8CCp+0f, 0x1.A7BD62p-25f},
  {0x1.516DAAp+0f, 0x1.67B32p-27f}, {0x1.51E2Bp+0f, 0x1.B47628p-29f},
  {0x1.5257DEp+0f, 0x1.07E9DEp-25f}, {0x1.52CD36p+0f, -0x1.880ABp-26f},
  {0x1.5342B6p+0f, -0x1.2C561p-25f}, {0x1.53B85Ep+0f, -0x1.4CE51p-29f},
  {0x1.542E3p+0f, -0x1.612A5Cp-25f}, {0x1.54A42Ap+0f, -0x1.EA393Ep-26f},
  {0x1.551A4Cp+0f, 0x1.4BB242p-25f}, {0x1.559098p+0f, 0x1.7DA37Cp-25f},
  {0x1.56070Ep+0f, -0x1.0B7798p-27f}, {0x1.567DACp+0f, 0x1.351818p-28f},
  {0x1.56F474p+0f, -0x1.295B04p-25f}, {0x1.576B64p+0f, -0x1.64F568p-29f},
  {0x1.57E27Ep+0f, -0x1.074ECCp-26f}, {0x1.5859Cp+0f, 0x1.AB394p-25f},
  {0x1.58D12Ep+0f, -0x1.6D07p-25f}, {0x1.5948C4p+0f, -0x1.AFB7DAp-25f},
  {0x1.59C082p+0f, 0x1.FFC1F2p-26f}, {0x1.5A386Cp+0f, -0x1.41784Ep-25f},
  {0x1.5AB07Ep+0f, -0x1.5BD5ECp-27f}, {0x1.5B28BAp+0f, -0x1.1DF2E2p-28f},
  {0x1.5BA12p+0f, -0x1.15E18p-26f}, {0x1.5C19Bp+0f, -0x1.6FA06Ep-25f},
  {0x1.5C9268p+0f, 0x1.4B28D6p-25f}, {0x1.5D0B4Cp+0f, -0x1.ECA534p-28f},
  {0x1.5D845Ap+0f, -0x1.ECCE8Ep-25f}, {0x1.5DFD9p+0f, 0x1.6A3E32p-27f},
  {0x1.5E76F2p+0f, -0x1.4A5BD6p-25f}, {0x1.5EF07Cp+0f, 0x1.4197E2p-25f},
  {0x1.5F6A32p+0f, 0x1.B9D6E2p-29f}, {0x1.5FE412p+0f, -0x1.3E1CB6p-26f},
  {0x1.605E1Cp+0f, -0x1.A248FEp-26f}, {0x1.60D85p+0f, -0x1.754F6Ap-27f},
  {0x1.6152AEp+0f, 0x1.B37DBEp-26f}, {0x1.61CD38p+0f, -0x1.0E86D8p-25f},
  {0x1.6247ECp+0f, -0x1.F8B55p-25f}, {0x1.62C2CAp+0f, -0x1.C752A6p-25f},
  {0x1.633DD2p+0f, -0x1.736B02p-27f}, {0x1.63B906p+0f, -0x1.9BBF46p-25f},
  {0x1.643464p+0f, -0x1.66679Cp-25f}, {0x1.64AFECp+0f, 0x1.833C5Cp-27f},
  {0x1.652BAp+0f, -0x1.43704Ap-28f}, {0x1.65A77Ep+0f, 0x1.1B9872p-25f},
  {0x1.662388p+0f, 0x1.2A9112p-27f}, {0x1.669FBCp+0f, 0x1.82817Cp-25f},
  {0x1.671C1Cp+0f, 0x1.C20CFEp-26f}, {0x1.6798A8p+0f, -0x1.7BEBFAp-25f},
  {0x1.68155Ep+0f, -0x1.766AD2p-25f}, {0x1.68923Ep+0f, 0x1.0F7F7p-25f},
  {0x1.690F4Cp+0f, -0x1.CC2D58p-25f}, {0x1.698C84p+0f, -0x1.EB66E6p-25f},
  {0x1.6A09E6p+0f, 0x1.9FCEF4p-26f}, {0x1.6A8776p+0f, -0x1.7C231Cp-25f},
  {0x1.6B053p+0f, -0x1.62BA3p-26f}, {0x1.6B8316p+0f, -0x1.6324E2p-26f},
  {0x1.6C0128p+0f, -0x1.5E84A8p-25f}, {0x1.6C7F64p+0f, 0x1.661542p-25f},
  {0x1.6CFDCEp+0f, -0x1.15C4DEp-27f}, {0x1.6D7C62p+0f, 0x1.BD45F2p-25f},
  {0x1.6DFB24p+0f, -0x1.CD72E8p-27f}, {0x1.6E7A1p+0f, 0x1.4719DCp-25f},
  {0x1.6EF92Ap+0f, -0x1.E9B146p-26f}, {0x1.6F786Ep+0f, 0x1.EEA7FCp-26f},
  {0x1.6FF7Ep+0f, -0x1.AB9AEp-26f}, {0x1.70777Cp+0f, 0x1.C2607Ep-25f},
  {0x1.70F746p+0f, 0x1.BD0BA2p-26f}, {0x1.71773Cp+0f, 0x1.3AAA62p-26f},
  {0x1.71F75Ep+0f, 0x1.1D8BEEp-25f}, {0x1.7277AEp+0f, -0x1.820DFEp-25f},
  {0x1.72F828p+0f, 0x1.BAB422p-26f}, {0x1.7378Dp+0f, 0x1.6A85C8p-27f},
  {0x1.73F9A4p+0f, 0x1.14B02Ep-25f}, {0x1.747AA6p+0f, -0x1.AB0DEEp-26f},
  {0x1.74FBD4p+0f, -0x1.45068p-25f}, {0x1.757D2Ep+0f, -0x1.AC6308p-29f},
  {0x1.75FEB6p+0f, -0x1.37B306p-25f}, {0x1.76806Ap+0f, -0x1.F2BCF2p-27f},
  {0x1.77024Cp+0f, -0x1.CA923Ep-25f}, {0x1.77845Ap+0f, -0x1.0228AEp-25f},
  {0x1.780694p+0f, 0x1.FBCBA8p-25f}, {0x1.7888FEp+0f, -0x1.62D868p-26f},
  {0x1.790B94p+0f, -0x1.D4F8C2p-26f}, {0x1.798E56p+0f, 0x1.6FF9Ep-25f},
  {0x1.7A1148p+0f, -0x1.829FDp-25f}, {0x1.7A9466p+0f, -0x1.A2D4EAp-25f},
  {0x1.7B17Bp+0f, 0x1.2ED9FCp-25f}, {0x1.7B9B2Ap+0f, -0x1.DC1184p-26f},
  {0x1.7C1EDp+0f, 0x1.30C132p-28f}, {0x1.7CA2A4p+0f, 0x1.15B9E8p-26f},
  {0x1.7D26A6p+0f, 0x1.7FC378p-27f}, {0x1.7DAAD6p+0f, -0x1.D7AF54p-28f},
  {0x1.7E2F34p+0f, -0x1.261634p-25f}, {0x1.7EB3BEp+0f, 0x1.BE5C38p-25f},
  {0x1.7F3878p+0f, 0x1.247124p-26f}, {0x1.7FBD6p+0f, -0x1.153DB8p-26f},
  {0x1.804276p+0f, -0x1.783CBEp-25f}, {0x1.80C7B8p+0f, 0x1.E95756p-25f},
  {0x1.814D2Ap+0f, 0x1.BA20DCp-25f}, {0x1.81D2CCp+0f, -0x1.E5D192p-25f},
  {0x1.82589Ap+0f, -0x1.ACCC7Cp-26f}, {0x1.82DE96p+0f, 0x1.0887B4p-25f},
  {0x1.8364C2p+0f, -0x1.46BE08p-28f}, {0x1.83EB1Cp+0f, -0x1.2925CAp-27f},
  {0x1.8471A4p+0f, 0x1.88F1ECp-26f}, {0x1.84F85Cp+0f, -0x1.B87E04p-26f},
  {0x1.857F42p+0f, -0x1.0C149Cp-25f}, {0x1.860656p+0f, 0x1.558076p-27f},
  {0x1.868D9Ap+0f, -0x1.2EDB44p-26f}, {0x1.87150Cp+0f, 0x1.380262p-27f},
  {0x1.879CAEp+0f, -0x1.B396F2p-26f}, {0x1.88247Ep+0f, 0x1.1C32AEp-29f},
  {0x1.88AC7Ep+0f, -0x1.9D665Ap-26f}, {0x1.8934ACp+0f, 0x1.4AFA3Ep-26f},
  {0x1.89BD0Ap+0f, 0x1.1E1604p-26f}, {0x1.8A4598p+0f, -0x1.E28E6Ep-26f},
  {0x1.8ACE54p+0f, 0x1.15506Ep-27f}, {0x1.8B574p+0f, 0x1.4ED81p-27f},
  {0x1.8BE05Cp+0f, -0x1.4A7A22p-26f}, {0x1.8C69A6p+0f, 0x1.7B6AB2p-25f},
  {0x1.8CF322p+0f, -0x1.29576Ep-25f}, {0x1.8D7CCCp+0f, -0x1.C9F30Cp-27f},
  {0x1.8E06A6p+0f, -0x1.F79928p-28f}, {0x1.8E90Bp+0f, -0x1.B673D4p-27f},
  {0x1.8F1AEAp+0f, -0x1.BAA232p-26f}, {0x1.8FA554p+0f, -0x1.6CDAF6p-25f},
  {0x1.902FEEp+0f, -0x1.FAFA6Ep-25f}, {0x1.90BAB6p+0f, 0x1.999C26p-25f},
  {0x1.9145Bp+0f, 0x1.723FF8p-25f}, {0x1.91D0DAp+0f, 0x1.B053CEp-25f},
  {0x1.925C36p+0f, -0x1.8ABA04p-25f}, {0x1.92E7Cp+0f, -0x1.D6F8D4p-29f},
  {0x1.93737Cp+0f, -0x1.E64744p-25f}, {0x1.93FF66p+0f, 0x1.3C5006p-25f},
  {0x1.948B82p+0f, 0x1.6BF31Cp-25f}, {0x1.9517Dp+0f, -0x1.35B586p-25f},
  {0x1.95A44Cp+0f, 0x1.790A42p-25f}, {0x1.9630FAp+0f, 0x1.99F248p-25f},
  {0x1.96BDDAp+0f, -0x1.6263D4p-26f}, {0x1.974AEAp+0f, -0x1.468B12p-25f},
  {0x1.97D82Ap+0f, -0x1.0D8D84p-31f}, {0x1.98659Cp+0f, -0x1.90892Ap-26f},
  {0x1.98F33Ep+0f, 0x1.1E88A8p-26f}, {0x1.998112p+0f, 0x1.23568p-28f},
  {0x1.9A0F18p+0f, -0x1.E6BF08p-25f}, {0x1.9A9D4Ep+0f, -0x1.701B4Ep-25f},
  {0x1.9B2BB4p+0f, 0x1.AA7FC2p-25f}, {0x1.9BBA4Ep+0f, -0x1.D2E116p-27f},
  {0x1.9C4918p+0f, 0x1.51F848p-27f}, {0x1.9CD814p+0f, 0x1.4380F2p-28f},
  {0x1.9D6742p+0f, -0x1.AD11CAp-26f}, {0x1.9DF6Ap+0f, 0x1.79F82Cp-25f},
  {0x1.9E8632p+0f, -0x1.873738p-26f}, {0x1.9F15F4p+0f, 0x1.267192p-26f},
  {0x1.9FA5E8p+0f, 0x1.A0FE54p-25f}, {0x1.A0361p+0f, -0x1.77B606p-25f},
  {0x1.A0C668p+0f, -0x1.2886A6p-26f}, {0x1.A156F2p+0f, 0x1.B80D8Ap-27f},
  {0x1.A1E7AEp+0f, 0x1.B1D718p-25f}, {0x1.A2789Ep+0f, -0x1.4C065Ep-26f},
  {0x1.A309BEp+0f, 0x1.8945A6p-25f}, {0x1.A39B12p+0f, 0x1.8A3AFCp-27f},
  {0x1.A42C98p+0f, 0x1.182B5Ep-30f}, {0x1.A4BE5p+0f, 0x1.3DA5ACp-26f},
  {0x1.A5503Cp+0f, -0x1.B83B54p-25f}, {0x1.A5E258p+0f, 0x1.26A47Ap-25f},
  {0x1.A674A8p+0f, 0x1.5E8C0Ap-25f}, {0x1.A7072Cp+0f, -0x1.DABD64p-26f},
  {0x1.A799E2p+0f, -0x1.99E994p-25f}, {0x1.A82CCAp+0f, -0x1.07AC8Ep-26f},
  {0x1.A8BFE6p+0f, -0x1.87DA34p-25f}, {0x1.A95334p+0f, -0x1.053D2p-26f},
  {0x1.A9E6B6p+0f, -0x1.50C048p-25f}, {0x1.AA7A6Ap+0f, 0x1.897FD2p-28f},
  {0x1.AB0E52p+0f, 0x1.356EBAp-28f}, {0x1.ABA26Ep+0f, -0x1.4CBEC2p-25f},
  {0x1.AC36BCp+0f, -0x1.606432p-31f}, {0x1.ACCB3Ep+0f, 0x1.00301Ep-28f},
  {0x1.AD5FF4p+0f, -0x1.70F622p-26f}, {0x1.ADF4DCp+0f, 0x1.94B482p-25f},
  {0x1.AE89FAp+0f, -0x1.A94B14p-26f}, {0x1.AF1F4Ap+0f, 0x1.7A4734p-28f},
  {0x1.AFB4CEp+0f, 0x1.88BCCp-26f}, {0x1.B04A86p+0f, 0x1.0E85DCp-25f},
  {0x1.B0E072p+0f, 0x1.31B6CCp-25f}, {0x1.B17692p+0f, 0x1.51F51Ap-25f},
  {0x1.B20CE6p+0f, 0x1.93512Ap-25f}, {0x1.B2A37p+0f, -0x1.E61818p-25f},
  {0x1.B33A2Cp+0f, -0x1.EC3A82p-26f}, {0x1.B3D11Cp+0f, 0x1.0EEF58p-26f},
  {0x1.B46842p+0f, -0x1.4916CAp-25f}, {0x1.B4FF9Ap+0f, 0x1.BC8678p-25f},
  {0x1.B59728p+0f, 0x1.BCAB28p-25f}, {0x1.B62EECp+0f, -0x1.24407p-25f},
  {0x1.B6C6E2p+0f, 0x1.3E38A6p-25f}, {0x1.B75F0Ep+0f, 0x1.0897F8p-25f},
  {0x1.B7F77p+0f, -0x1.A09438p-25f}, {0x1.B89004p+0f, 0x1.674Fp-25f},
  {0x1.B928Dp+0f, -0x1.BB16C4p-25f}, {0x1.B9C1CEp+0f, 0x1.1CEEDp-25f},
  {0x1.BA5B04p+0f, -0x1.EBDF36p-25f}, {0x1.BAF46Cp+0f, 0x1.4F4CF4p-25f},
  {0x1.BB8E0Cp+0f, -0x1.0CB21Cp-25f}, {0x1.BC27Ep+0f, -0x1.B5EA22p-26f},
  {0x1.BCC1EAp+0f, -0x1.F687C6p-25f}, {0x1.BD5C28p+0f, -0x1.D34A1Cp-28f},
  {0x1.BDF69Cp+0f, 0x1.F9D104p-27f}, {0x1.BE9146p+0f, 0x1.64ADBp-27f},
  {0x1.BF2C26p+0f, -0x1.0A387Ep-26f}, {0x1.BFC73Cp+0f, -0x1.F72E5Ap-25f},
  {0x1.C06286p+0f, 0x1.41B33Cp-28f}, {0x1.C0FE06p+0f, 0x1.FE603Ep-25f},
  {0x1.C199BEp+0f, -0x1.3D56B2p-27f}, {0x1.C235AAp+0f, 0x1.647CC4p-25f},
  {0x1.C2D1CEp+0f, -0x1.8166B6p-26f}, {0x1.C36E26p+0f, 0x1.669C0Cp-25f},
  {0x1.C40AB6p+0f, -0x1.7C2C98p-39f}, {0x1.C4A77Cp+0f, -0x1.9DFA6Cp-26f},
  {0x1.C54478p+0f, -0x1.C14138p-26f}, {0x1.C5E1AAp+0f, -0x1.E73D4Cp-30f},
  {0x1.C67F12p+0f, 0x1.CAFA2Ap-25f}, {0x1.C71CB2p+0f, 0x1.A79808p-26f},
  {0x1.C7BA88p+0f, 0x1.311926p-25f}, {0x1.C85896p+0f, -0x1.EE6798p-26f},
  {0x1.C8F6DAp+0f, -0x1.7F230Ap-25f}, {0x1.C99554p+0f, -0x1.02BE76p-27f},
  {0x1.CA3406p+0f, -0x1.15C764p-25f}, {0x1.CAD2EEp+0f, 0x1.3DA7CCp-28f},
  {0x1.CB720Ep+0f, -0x1.8837CCp-27f}, {0x1.CC1164p+0f, 0x1.7329A4p-25f},
  {0x1.CCB0F2p+0f, 0x1.CDA2CEp-25f}, {0x1.CD50B8p+0f, 0x1.A763C4p-26f},
  {0x1.CDF0B6p+0f, -0x1.54478p-25f}, {0x1.CE90EAp+0f, -0x1.07B4D2p-26f},
  {0x1.CF3156p+0f, -0x1.291524p-26f}, {0x1.CFD1FAp+0f, -0x1.5FCE5Ep-25f},
  {0x1.D072D4p+0f, 0x1.40F13p-25f}, {0x1.D113E8p+0f, -0x1.174F1Cp-26f},
  {0x1.D1B532p+0f, 0x1.61192Ep-25f}, {0x1.D256B6p+0f, -0x1.A41ADEp-26f},
  {0x1.D2F87p+0f, 0x1.01B13Ep-25f}, {0x1.D39A64p+0f, -0x1.F9A172p-26f},
  {0x1.D43C8Ep+0f, 0x1.59543Ap-25f}, {0x1.D4DEF2p+0f, 0x1.58A91Ep-28f},
  {0x1.D5818Ep+0f, -0x1.822DBCp-27f}, {0x1.D62462p+0f, -0x1.13EB42p-28f},
  {0x1.D6C76Ep+0f, 0x1.0C5CDAp-25f}, {0x1.D76AB4p+0f, -0x1.59A2EAp-26f},
  {0x1.D80E32p+0f, -0x1.26CF8Ep-25f}, {0x1.D8B1E8p+0f, -0x1.D2B864p-28f},
  {0x1.D955D8p+0f, -0x1.C013F2p-25f}, {0x1.D9FAp+0f, -0x1.90A496p-25f},
  {0x1.DA9E6p+0f, 0x1.ED9942p-27f}, {0x1.DB42FAp+0f, 0x1.17138p-26f},
  {0x1.DBE7CEp+0f, -0x1.38AF9Ep-25f}, {0x1.DC8CDAp+0f, -0x1.535AC6p-26f},
  {0x1.DD322p+0f, -0x1.9FC974p-25f}, {0x1.DDD79Ep+0f, 0x1.9601F6p-30f},
  {0x1.DE7D56p+0f, 0x1.070196p-26f}, {0x1.DF2348p+0f, -0x1.387D4Ep-29f},
  {0x1.DFC974p+0f, -0x1.908C94p-25f}, {0x1.E06FD8p+0f, 0x1.A2ECEp-28f},
  {0x1.E11676p+0f, 0x1.632FA2p-25f}, {0x1.E1BD5p+0f, -0x1.DC0FBCp-25f},
  {0x1.E26462p+0f, -0x1.614BDAp-25f}, {0x1.E30BAEp+0f, -0x1.04622Ep-25f},
  {0x1.E3B334p+0f, -0x1.3A447Cp-26f}, {0x1.E45AF4p+0f, -0x1.A6D182p-32f},
  {0x1.E502EEp+0f, 0x1.E2CFFEp-26f}, {0x1.E5AB24p+0f, -0x1.96A702p-25f},
  {0x1.E65392p+0f, 0x1.19DB5Ep-26f}, {0x1.E6FC3Cp+0f, -0x1.ED8E58p-27f},
  {0x1.E7A52p+0f, -0x1.0E2CEp-26f}, {0x1.E84E3Ep+0f, 0x1.24CF2p-26f},
  {0x1.E8F798p+0f, -0x1.064918p-25f}, {0x1.E9A12Cp+0f, -0x1.2879Dp-25f},
  {0x1.EA4AFAp+0f, 0x1.52486Cp-27f}, {0x1.EAF504p+0f, -0x1.996A0Ep-27f},
  {0x1.EB9F48p+0f, 0x1.9F329Cp-26f}, {0x1.EC49C8p+0f, 0x1.F54B28p-29f},
  {0x1.ECF482p+0f, 0x1.B1CCFEp-25f}, {0x1.ED9F78p+0f, 0x1.B005B8p-25f},
  {0x1.EE4AAAp+0f, 0x1.0C4288p-27f}, {0x1.EEF616p+0f, 0x1.940DBAp-25f},
  {0x1.EFA1BEp+0f, 0x1.CC2B44p-25f}, {0x1.F04DA2p+0f, 0x1.14A5CCp-25f},
  {0x1.F0F9C2p+0f, -0x1.A4DF6Cp-27f}, {0x1.F1A61Cp+0f, 0x1.7BEB7Cp-25f},
  {0x1.F252B4p+0f, -0x1.1288AEp-25f}, {0x1.F2FF86p+0f, 0x1.4E1844p-29f},
  {0x1.F3AC94p+0f, 0x1.1BAE4Ep-25f}, {0x1.F459Ep+0f, -0x1.D48FAAp-25f},
  {0x1.F50766p+0f, -0x1.246EBp-26f}, {0x1.F5B528p+0f, 0x1.0C66C4p-25f},
  {0x1.F66328p+0f, -0x1.9DEEC2p-26f}, {0x1.F71164p+0f, -0x1.FA855Cp-25f},
  {0x1.F7BFDAp+0f, 0x1.B397C2p-25f}, {0x1.F86E9p+0f, -0x1.9AB698p-25f},
  {0x1.F91D8p+0f, 0x1.121E44p-27f}, {0x1.F9CCAEp+0f, -0x1.094E78p-26f},
  {0x1.FA7C18p+0f, 0x1.9E90D8p-28f}, {0x1.FB2BCp+0f, -0x1.67E8B6p-25f},
  {0x1.FBDBA4p+0f, -0x1.2DA55Ep-25f}, {0x1.FC8BC4p+0f, 0x1.0CDD16p-25f},
  {0x1.FD3C22p+0f, 0x1.71EE3Ep-25f}, {0x1.FDECBEp+0f, 0x1.5F6314p-28f},
  {0x1.FE9D96p+0f, 0x1.65447Cp-25f}, {0x1.FF4EACp+0f, 0x1.487236p-25f}
};

// Zero-FP64 exp(x) in double-float for |x| <= 60 (caller checks range so 2^(k>>9) keeps both hi and lo normal).
// 512-entry float2 table shrinks |r| <= ln(2)/1024 (< 0.000678), so r^2*(0.5 + r/6) stays in plain fp32 (< 2^-46
// error) with a 3-part Cody-Waite split of ln(2)/512; total relative error < 2^-43.3 + 2^-44.5 * |x|.
__device__ __forceinline__ LeanDF LeanExpDF(const LeanDF x) {
  const float kf = rintf(__fmul_rn(x.hi, 0x1.715476p+9f));  // 512 / ln2
  const int k = static_cast<int>(kf);
  const LeanDF p0 = LeanTwoProd(-kf, 0x1.62E43p-10f);
  const LeanDF s0 = LeanTwoSum(x.hi, p0.hi);
  const float lo_sum = __fmaf_rn(-kf, -0x1.05C61p-38f, __fadd_rn(x.lo, p0.lo));
  const float lo_tot = __fmaf_rn(-kf, -0x1.950D88p-63f, __fadd_rn(s0.lo, lo_sum));
  const LeanDF r = LeanTwoSum(s0.hi, lo_tot);
  const float tail = __fmul_rn(__fmul_rn(r.hi, r.hi), __fmaf_rn(r.hi, 1.66666666666666667e-01f, 0.5f));
  const float dr_lo = __fadd_rn(r.lo, tail);
  const LeanDF tbl = kLeanExp2Table512DF[k & 511];
  const LeanDF p = LeanTwoProd(tbl.hi, r.hi);
  const float e_lo = __fmaf_rn(tbl.hi, dr_lo, __fmaf_rn(tbl.lo, r.hi, __fadd_rn(tbl.lo, p.lo)));
  const LeanDF s1 = LeanQuickTwoSum(tbl.hi, p.hi);
  const LeanDF scaled = LeanQuickTwoSum(s1.hi, __fadd_rn(s1.lo, e_lo));
  const int m = k >> 9;
  const float scale = __int_as_float((m + 127) << 23);
  return {__fmul_rn(scaled.hi, scale), __fmul_rn(scaled.lo, scale)};
}

// Certifies that every real value within rel_err * |v.hi| of a normalized LeanDF (|v.lo| <= 0.5 * ulp(v.hi))
// rounds to the exact same IEEE-754 float (v.hi) under round-to-nearest-even. Handles power-of-2 asymmetric
// midpoints (0.25 * ulp toward zero) and guards [2^-60, 2^97) so abs_err >= 2^-102 stays strictly normal even under FTZ.
__device__ __forceinline__ bool LeanSettledDF(const LeanDF v, const float rel_err, float* out) {
  const unsigned int hbits = static_cast<unsigned int>(__float_as_int(v.hi)) & 0x7fffffffu;
  const unsigned int exp_bits = hbits & 0x7f800000u;
  if (exp_bits < (67u << 23) || exp_bits > (223u << 23)) {
    return false;
  }
  const float half_ulp_up = __int_as_float(static_cast<int>(exp_bits - (24u << 23)));
  const float abs_err = __fmul_rn(rel_err, fabsf(v.hi));
  if (!(abs_err < __fmul_rn(0.25f, half_ulp_up))) {
    return false;
  }
  const bool same_sign = ((__float_as_int(v.hi) ^ __float_as_int(v.lo)) >= 0);
  const bool is_pow2 = ((hbits & 0x007fffffu) == 0u);
  const float mid = (!same_sign && is_pow2) ? __fmul_rn(0.5f, half_ulp_up) : half_ulp_up;
  // 1 - 2^-16 gives >128 fp32 ulps of slack on the addition rounding while keeping near-midpoint fallbacks < 0.003%.
  if (!(__fadd_rn(fabsf(v.lo), abs_err) < __fmul_rn(0x1.FFFEp-1f, mid))) {
    return false;
  }
  *out = v.hi;
  return true;
}
}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_LEAN_FP64_CUH_
