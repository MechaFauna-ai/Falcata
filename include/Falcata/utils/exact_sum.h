/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_EXACT_SUM_H_
#define FALCATA_INCLUDE_FALCATA_UTILS_EXACT_SUM_H_

#include <Falcata/meta.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace Falcata {

#ifdef __CUDACC__
#define FALCATA_EXACT_SUM_HD __host__ __device__ __forceinline__
#else
#define FALCATA_EXACT_SUM_HD inline
#endif

// Exact, order-independent superaccumulator for IEEE-754 double values.
//
// Every finite IEEE-754 double lies on the binary grid 2^-1074 .. 2^1023.
// Representing the sum as 67 signed 64-bit limbs in radix 2^32 (covering
// exponents [-1074, 1070)) holds the exact sum of up to 2^31 - 1 arbitrary
// finite doubles without limb overflow, regardless of addition order, thread
// scheduling, block layout, or row-subset filtering. Non-finite inputs are
// tracked in an order-independent bitmask.
using ExactDoubleDigit = long long;  // NOLINT(runtime/int)
static_assert(sizeof(ExactDoubleDigit) == 8, "ExactDoubleDigit must be 64-bit");

constexpr int kExactDoubleMinExponent = -1074;
constexpr int kExactDoubleDigits = 67;

constexpr uint32_t kExactNonFinitePosInf = 1u;
constexpr uint32_t kExactNonFiniteNegInf = 2u;
constexpr uint32_t kExactNonFiniteNaN = 4u;

struct alignas(8) ExactDoubleAccum {
  ExactDoubleDigit digits[kExactDoubleDigits];
  uint32_t flags;
  uint32_t pad;
};

FALCATA_EXACT_SUM_HD void ExactDoubleZero(ExactDoubleAccum* acc) {
  for (int i = 0; i < kExactDoubleDigits; ++i) {
    acc->digits[i] = 0LL;
  }
  acc->flags = 0u;
  acc->pad = 0u;
}

FALCATA_EXACT_SUM_HD uint64_t ExactDoubleToBits(double value) {
#ifdef __CUDA_ARCH__
  return static_cast<uint64_t>(__double_as_longlong(value));
#else
  uint64_t bits = 0ULL;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
#endif
}

FALCATA_EXACT_SUM_HD double ExactBitsToDouble(uint64_t bits) {
#ifdef __CUDA_ARCH__
  return __longlong_as_double(static_cast<long long>(bits));  // NOLINT(runtime/int)
#else
  double value = 0.0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
#endif
}

FALCATA_EXACT_SUM_HD bool ExactDecomposeFinite(
    double value, int* out_limb, uint64_t out_parts[3], bool* out_neg, uint32_t* out_flag) {
  const uint64_t bits = ExactDoubleToBits(value);
  const bool neg = (bits >> 63) != 0ULL;
  const int raw_exp = static_cast<int>((bits >> 52) & 0x7FFULL);
  uint64_t mantissa = bits & 0x000FFFFFFFFFFFFFULL;
  if (raw_exp == 0x7FF) {
    if (mantissa != 0ULL) {
      *out_flag = kExactNonFiniteNaN;
    } else {
      *out_flag = neg ? kExactNonFiniteNegInf : kExactNonFinitePosInf;
    }
    return false;
  }
  *out_flag = 0u;
  if (raw_exp == 0 && mantissa == 0ULL) {
    out_parts[0] = 0ULL;
    out_parts[1] = 0ULL;
    out_parts[2] = 0ULL;
    *out_limb = 0;
    *out_neg = false;
    return true;
  }
  int exp2;
  if (raw_exp == 0) {
    exp2 = kExactDoubleMinExponent;
  } else {
    mantissa |= (1ULL << 52);
    exp2 = raw_exp - 1075;
  }
  const int pos = exp2 - kExactDoubleMinExponent;
  const int shift = pos & 31;
  const uint64_t low = (mantissa & 0xFFFFFFFFULL) << shift;
  const uint64_t high = (mantissa >> 32) << shift;
  const uint64_t middle = (low >> 32) + (high & 0xFFFFFFFFULL);
  *out_limb = pos >> 5;
  out_parts[0] = low & 0xFFFFFFFFULL;
  out_parts[1] = middle & 0xFFFFFFFFULL;
  out_parts[2] = (high >> 32) + (middle >> 32);
  *out_neg = neg;
  return true;
}

FALCATA_EXACT_SUM_HD void ExactDoubleAdd(ExactDoubleAccum* acc, double value) {
  int limb = 0;
  uint64_t parts[3] = {0ULL, 0ULL, 0ULL};
  bool neg = false;
  uint32_t flag = 0u;
  if (!ExactDecomposeFinite(value, &limb, parts, &neg, &flag)) {
    acc->flags |= flag;
    return;
  }
  for (int i = 0; i < 3; ++i) {
    if (parts[i] != 0ULL) {
      const ExactDoubleDigit delta = neg ? -static_cast<ExactDoubleDigit>(parts[i])
                                         : static_cast<ExactDoubleDigit>(parts[i]);
      acc->digits[limb + i] += delta;
    }
  }
}

#ifdef __CUDACC__
__device__ __forceinline__ void ExactDoubleAtomicAdd(ExactDoubleAccum* acc, double value) {
  int limb = 0;
  uint64_t parts[3] = {0ULL, 0ULL, 0ULL};
  bool neg = false;
  uint32_t flag = 0u;
  if (!ExactDecomposeFinite(value, &limb, parts, &neg, &flag)) {
    atomicOr(&acc->flags, flag);
    return;
  }
  unsigned long long* raw =  // NOLINT(runtime/int)
      reinterpret_cast<unsigned long long*>(acc->digits + limb);  // NOLINT(runtime/int)
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    if (parts[i] != 0ULL) {
      const unsigned long long p = static_cast<unsigned long long>(parts[i]);  // NOLINT(runtime/int)
      atomicAdd(raw + i, neg ? (0ULL - p) : p);
    }
  }
}
#endif

FALCATA_EXACT_SUM_HD void ExactDoubleMerge(ExactDoubleAccum* dst, const ExactDoubleAccum& src) {
  for (int i = 0; i < kExactDoubleDigits; ++i) {
    dst->digits[i] += src.digits[i];
  }
  dst->flags |= src.flags;
}

FALCATA_EXACT_SUM_HD void ExactDoubleCarry(ExactDoubleDigit* digits) {
  for (int i = 0; i + 1 < kExactDoubleDigits; ++i) {
    const uint64_t u = static_cast<uint64_t>(digits[i]);
    const ExactDoubleDigit carry = static_cast<ExactDoubleDigit>(
        digits[i] < 0 ? ~((~u) >> 32) : (u >> 32));
    digits[i] = static_cast<ExactDoubleDigit>(u & 0xFFFFFFFFULL);
    digits[i + 1] += carry;
  }
}

FALCATA_EXACT_SUM_HD int ExactHighestBit32(uint32_t v) {
#ifdef __CUDA_ARCH__
  return 31 - __clz(static_cast<int>(v));
#else
  int msb = 0;
  if (v >= (1u << 16)) {
    v >>= 16;
    msb += 16;
  }
  if (v >= (1u << 8)) {
    v >>= 8;
    msb += 8;
  }
  if (v >= (1u << 4)) {
    v >>= 4;
    msb += 4;
  }
  if (v >= (1u << 2)) {
    v >>= 2;
    msb += 2;
  }
  if (v >= (1u << 1)) {
    msb += 1;
  }
  return msb;
#endif
}

// Convert carried superaccumulator to the exact IEEE-754 round-to-nearest-even double.
FALCATA_EXACT_SUM_HD double ExactDoubleToDouble(const ExactDoubleAccum& acc) {
  if (acc.flags != 0u) {
    const bool has_nan = (acc.flags & kExactNonFiniteNaN) != 0u;
    const bool has_pos = (acc.flags & kExactNonFinitePosInf) != 0u;
    const bool has_neg = (acc.flags & kExactNonFiniteNegInf) != 0u;
    if (has_nan || (has_pos && has_neg)) {
      return ExactBitsToDouble(0x7FF8000000000000ULL);  // quiet NaN
    }
    return ExactBitsToDouble(has_neg ? 0xFFF0000000000000ULL : 0x7FF0000000000000ULL);
  }

  ExactDoubleDigit digits[kExactDoubleDigits];
  for (int i = 0; i < kExactDoubleDigits; ++i) {
    digits[i] = acc.digits[i];
  }
  ExactDoubleCarry(digits);

  const bool negative = digits[kExactDoubleDigits - 1] < 0;
  if (negative) {
    for (int i = 0; i < kExactDoubleDigits; ++i) {
      digits[i] = -digits[i];
    }
    ExactDoubleCarry(digits);
  }

  int top = kExactDoubleDigits - 1;
  while (top >= 0 && digits[top] == 0LL) {
    --top;
  }
  if (top < 0) {
    return 0.0;
  }

  const uint64_t sign_bit = negative ? (1ULL << 63) : 0ULL;
  // Limb kExactDoubleDigits - 1 can exceed 32 bits only if the sum overflowed 2^1070 >> DBL_MAX.
  if (static_cast<uint64_t>(digits[top]) > 0xFFFFFFFFULL) {
    return ExactBitsToDouble(sign_bit | 0x7FF0000000000000ULL);
  }
  const int top_msb = ExactHighestBit32(static_cast<uint32_t>(digits[top]));
  const int msb_pos = 32 * top + top_msb;
  int exp2 = msb_pos + kExactDoubleMinExponent;
  if (exp2 >= 1024) {
    return ExactBitsToDouble(sign_bit | 0x7FF0000000000000ULL);
  }

  if (exp2 < -1022) {
    // Subnormal: exact bits lie in [0, msb_pos] with msb_pos < 52, no rounding needed.
    const uint64_t frac = static_cast<uint64_t>(digits[0]) |
                          (static_cast<uint64_t>(digits[1]) << 32);
    return ExactBitsToDouble(sign_bit | frac);
  }

  // Normal: extract 53-bit significand at [lsb_pos, msb_pos] and apply round-to-nearest-even.
  const int lsb_pos = msb_pos - 52;
  const int l0 = lsb_pos >> 5;
  const int s0 = lsb_pos & 31;
  uint64_t mantissa = static_cast<uint64_t>(digits[l0]) >> s0;
  int filled = 32 - s0;
  if (l0 + 1 < kExactDoubleDigits) {
    mantissa |= static_cast<uint64_t>(digits[l0 + 1]) << filled;
  }
  filled += 32;
  if (filled < 53 && l0 + 2 < kExactDoubleDigits) {
    mantissa |= static_cast<uint64_t>(digits[l0 + 2]) << filled;
  }
  mantissa &= 0x001FFFFFFFFFFFFFULL;

  if (lsb_pos > 0) {
    const int rb_pos = lsb_pos - 1;
    const uint64_t round_bit = (static_cast<uint64_t>(digits[rb_pos >> 5]) >> (rb_pos & 31)) & 1ULL;
    bool sticky = false;
    if (rb_pos > 0) {
      const int st_limb = (rb_pos - 1) >> 5;
      const int st_bits = ((rb_pos - 1) & 31) + 1;
      const uint64_t st_mask = (st_bits == 32) ? 0xFFFFFFFFULL : ((1ULL << st_bits) - 1ULL);
      if ((static_cast<uint64_t>(digits[st_limb]) & st_mask) != 0ULL) {
        sticky = true;
      } else {
        for (int j = 0; j < st_limb; ++j) {
          if (digits[j] != 0LL) {
            sticky = true;
            break;
          }
        }
      }
    }
    if (round_bit != 0ULL && (sticky || ((mantissa & 1ULL) != 0ULL))) {
      ++mantissa;
      if (mantissa == (1ULL << 53)) {
        mantissa >>= 1;
        ++exp2;
        if (exp2 >= 1024) {
          return ExactBitsToDouble(sign_bit | 0x7FF0000000000000ULL);
        }
      }
    }
  }

  const uint64_t raw_exp = static_cast<uint64_t>(exp2 + 1023);
  return ExactBitsToDouble(sign_bit | (raw_exp << 52) | (mantissa & 0x000FFFFFFFFFFFFFULL));
}

// Host parallel exact sum helpers: order-independent regardless of OpenMP thread count.
template <typename INDEX_T, typename FUNC>
inline double ParallelExactDoubleSum(INDEX_T n, FUNC&& fn) {
  if (n <= 0) {
    return 0.0;
  }
  if (n < 4096) {
    ExactDoubleAccum acc;
    ExactDoubleZero(&acc);
    for (INDEX_T i = 0; i < n; ++i) {
      ExactDoubleAdd(&acc, fn(i));
    }
    return ExactDoubleToDouble(acc);
  }
  const int num_threads = std::max(1, OMP_NUM_THREADS());
  std::vector<ExactDoubleAccum> partials(static_cast<size_t>(num_threads));
  for (int t = 0; t < num_threads; ++t) {
    ExactDoubleZero(&partials[static_cast<size_t>(t)]);
  }
  #pragma omp parallel num_threads(num_threads)
  {
    const int tid = omp_get_thread_num();
    ExactDoubleAccum local;
    ExactDoubleZero(&local);
    #pragma omp for schedule(static)
    for (INDEX_T i = 0; i < n; ++i) {
      ExactDoubleAdd(&local, fn(i));
    }
    partials[static_cast<size_t>(tid)] = local;
  }
  ExactDoubleAccum total;
  ExactDoubleZero(&total);
  for (int t = 0; t < num_threads; ++t) {
    ExactDoubleMerge(&total, partials[static_cast<size_t>(t)]);
  }
  return ExactDoubleToDouble(total);
}

template <typename INDEX_T, typename FUNC>
inline std::pair<double, double> ParallelExactDoubleSum2(INDEX_T n, FUNC&& fn) {
  if (n <= 0) {
    return {0.0, 0.0};
  }
  if (n < 4096) {
    ExactDoubleAccum acc1, acc2;
    ExactDoubleZero(&acc1);
    ExactDoubleZero(&acc2);
    for (INDEX_T i = 0; i < n; ++i) {
      double v1 = 0.0;
      double v2 = 0.0;
      fn(i, &v1, &v2);
      if (v1 != 0.0) ExactDoubleAdd(&acc1, v1);
      if (v2 != 0.0) ExactDoubleAdd(&acc2, v2);
    }
    return {ExactDoubleToDouble(acc1), ExactDoubleToDouble(acc2)};
  }
  const int num_threads = std::max(1, OMP_NUM_THREADS());
  std::vector<ExactDoubleAccum> partials1(static_cast<size_t>(num_threads));
  std::vector<ExactDoubleAccum> partials2(static_cast<size_t>(num_threads));
  for (int t = 0; t < num_threads; ++t) {
    ExactDoubleZero(&partials1[static_cast<size_t>(t)]);
    ExactDoubleZero(&partials2[static_cast<size_t>(t)]);
  }
  #pragma omp parallel num_threads(num_threads)
  {
    const int tid = omp_get_thread_num();
    ExactDoubleAccum local1, local2;
    ExactDoubleZero(&local1);
    ExactDoubleZero(&local2);
    #pragma omp for schedule(static)
    for (INDEX_T i = 0; i < n; ++i) {
      double v1 = 0.0;
      double v2 = 0.0;
      fn(i, &v1, &v2);
      if (v1 != 0.0) ExactDoubleAdd(&local1, v1);
      if (v2 != 0.0) ExactDoubleAdd(&local2, v2);
    }
    partials1[static_cast<size_t>(tid)] = local1;
    partials2[static_cast<size_t>(tid)] = local2;
  }
  ExactDoubleAccum total1, total2;
  ExactDoubleZero(&total1);
  ExactDoubleZero(&total2);
  for (int t = 0; t < num_threads; ++t) {
    ExactDoubleMerge(&total1, partials1[static_cast<size_t>(t)]);
    ExactDoubleMerge(&total2, partials2[static_cast<size_t>(t)]);
  }
  return {ExactDoubleToDouble(total1), ExactDoubleToDouble(total2)};
}

#undef FALCATA_EXACT_SUM_HD

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_EXACT_SUM_H_
