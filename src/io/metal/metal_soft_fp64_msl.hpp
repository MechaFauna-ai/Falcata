/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_METAL_METAL_SOFT_FP64_MSL_HPP_
#define FALCATA_SRC_IO_METAL_METAL_SOFT_FP64_MSL_HPP_

#ifdef USE_METAL

namespace Falcata {
namespace metal {

// Reusable IEEE-754 binary64 software arithmetic helpers for Metal Shading Language.
// Provides 0-ULP round-to-nearest-even add/sub/mul/div, 53-bit sqrt/log1p, exact f32<->f64
// conversions, and bit-exact EmbeddedCatCTRPool::EncodeCatCode on raw uint64 FP64 bits.
static const char* const kMetalSoftFP64MSLHeader = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant ulong kF64SignMask = 0x8000000000000000UL;
constant ulong kF64AbsMask  = 0x7FFFFFFFFFFFFFFFUL;
constant ulong kF64FracMask = 0x000FFFFFFFFFFFFFUL;
constant ulong kF64PosInf   = 0x7FF0000000000000UL;
constant ulong kF64NaN      = 0x7FF8000000000000UL;
constant ulong kF64Half     = 0x3FE0000000000000UL;
constant ulong kF64One      = 0x3FF0000000000000UL;
constant ulong kF64Sqrt2    = 0x3FF6A09E667F3BCDUL;
constant ulong kF64Ln2Hi    = 0x3FE62E42FEE00000UL;
constant ulong kF64Ln2Lo    = 0x3DEA39EF35793C76UL;

inline bool f64_is_nan(ulong u) {
  return (u & kF64AbsMask) > kF64PosInf;
}

inline bool f64_is_finite(ulong u) {
  return (u & kF64AbsMask) < kF64PosInf;
}

inline ulong f64_abs(ulong u) {
  return u & kF64AbsMask;
}

inline ulong f64_neg(ulong u) {
  return u ^ kF64SignMask;
}

inline long f64_ordered(ulong u) {
  return (u >> 63) != 0UL ? -long(u & kF64AbsMask) : long(u);
}

inline bool f64_lt(ulong a, ulong b) {
  if (f64_is_nan(a) || f64_is_nan(b)) return false;
  if (((a | b) & kF64AbsMask) == 0UL) return false;
  return f64_ordered(a) < f64_ordered(b);
}

inline bool f64_le(ulong a, ulong b) {
  if (f64_is_nan(a) || f64_is_nan(b)) return false;
  if (((a | b) & kF64AbsMask) == 0UL) return true;
  return f64_ordered(a) <= f64_ordered(b);
}

inline bool f64_gt(ulong a, ulong b) { return f64_lt(b, a); }
inline bool f64_ge(ulong a, ulong b) { return f64_le(b, a); }

inline ulong f64_pack_rne(ulong sign, int exp, ulong sig, bool sticky) {
  if (exp >= 2047) return sign | kF64PosInf;
  if (exp <= 0) {
    int shift = 1 - exp;
    if (shift >= 57) {
      sticky = sticky || (sig != 0UL);
      sig = 0UL;
    } else {
      ulong mask = (1UL << shift) - 1UL;
      sticky = sticky || ((sig & mask) != 0UL);
      sig >>= shift;
    }
    exp = 0;
  }
  uint grs = uint(sig & 7UL) | (sticky ? 1u : 0u);
  ulong mant = sig >> 3;
  if (grs > 4u || (grs == 4u && (mant & 1UL) != 0UL)) {
    mant += 1UL;
  }
  if (exp == 0) {
    if (mant >= (1UL << 52)) return sign | (1UL << 52);
    return sign | mant;
  }
  if (mant >= (1UL << 53)) {
    mant >>= 1;
    exp += 1;
    if (exp >= 2047) return sign | kF64PosInf;
  }
  return sign | (ulong(exp) << 52) | (mant & kF64FracMask);
}

inline ulong f64_from_f32(float x) {
  uint u = as_type<uint>(x);
  ulong sign = ulong(u >> 31) << 63;
  uint exp = (u >> 23) & 0xFFu;
  uint frac = u & 0x7FFFFFu;
  if (exp == 0xFFu) {
    if (frac == 0u) return sign | kF64PosInf;
    return kF64NaN | (ulong(frac) << 29);
  }
  if (exp == 0u) {
    if (frac == 0u) return sign;
    uint lz = clz(frac) - 8u;
    ulong norm_frac = (ulong(frac) << lz) & 0x7FFFFFUL;
    ulong d_exp = ulong(1023 - 126 - int(lz));
    return sign | (d_exp << 52) | (norm_frac << 29);
  }
  ulong d_exp = ulong(int(exp) - 127 + 1023);
  return sign | (d_exp << 52) | (ulong(frac) << 29);
}

inline float f64_to_f32(ulong u) {
  uint sign = uint(u >> 63) << 31;
  uint exp_d = uint((u >> 52) & 0x7FFUL);
  ulong frac = u & kF64FracMask;
  if (exp_d == 0x7FFu) {
    if (frac == 0UL) return as_type<float>(sign | 0x7F800000u);
    uint qnan_payload = uint(frac >> 29);
    return as_type<float>(sign | 0x7FC00000u | qnan_payload);
  }
  if (exp_d == 0u) {
    return as_type<float>(sign);
  }
  int e = int(exp_d) - 1023;
  if (e > 127) {
    return as_type<float>(sign | 0x7F800000u);
  }
  if (e >= -126) {
    uint m23 = uint(frac >> 29);
    ulong rem = frac & ((1UL << 29) - 1UL);
    ulong half_bit = 1UL << 28;
    if (rem > half_bit || (rem == half_bit && (m23 & 1u) != 0u)) {
      m23 += 1u;
      if (m23 >= (1u << 23)) {
        m23 = 0u;
        e += 1;
        if (e > 127) return as_type<float>(sign | 0x7F800000u);
      }
    }
    return as_type<float>(sign | (uint(e + 127) << 23) | m23);
  }
  if (e < -150) {
    return as_type<float>(sign);
  }
  ulong sig53 = (1UL << 52) | frac;
  uint shift = uint(-126 - e) + 29u;
  ulong m23_u = sig53 >> shift;
  ulong mask = (1UL << shift) - 1UL;
  ulong rem = sig53 & mask;
  ulong half_bit = 1UL << (shift - 1u);
  if (rem > half_bit || (rem == half_bit && (m23_u & 1UL) != 0UL)) {
    m23_u += 1UL;
  }
  if (m23_u >= (1UL << 23)) {
    return as_type<float>(sign | (1u << 23));
  }
  return as_type<float>(sign | uint(m23_u));
}

inline ulong f64_from_u64(ulong x) {
  if (x == 0UL) return 0UL;
  int msb = 63 - int(clz(x));
  ulong exp = ulong(1023 + msb);
  if (msb <= 52) {
    ulong frac = (x << (52 - msb)) & kF64FracMask;
    return (exp << 52) | frac;
  }
  int shift = msb - 52;
  ulong sig = x >> shift;
  ulong rem = x & ((1UL << shift) - 1UL);
  ulong half_bit = 1UL << (shift - 1);
  if (rem > half_bit || (rem == half_bit && (sig & 1UL) != 0UL)) {
    sig += 1UL;
    if (sig == (1UL << 53)) {
      sig >>= 1;
      exp += 1UL;
    }
  }
  return (exp << 52) | (sig & kF64FracMask);
}

inline void f64_unpack_norm53(ulong u, thread int& exp, thread ulong& mant) {
  int e = int((u >> 52) & 0x7FFUL);
  ulong f = u & kF64FracMask;
  if (e == 0) {
    int lz = int(clz(f)) - 11;
    mant = f << lz;
    exp = 1 - lz;
  } else {
    mant = (1UL << 52) | f;
    exp = e;
  }
}

inline ulong f64_add(ulong a, ulong b) {
  ulong abs_a = a & kF64AbsMask;
  ulong abs_b = b & kF64AbsMask;
  if (abs_a > kF64PosInf || abs_b > kF64PosInf) return kF64NaN;
  if (abs_a == kF64PosInf || abs_b == kF64PosInf) {
    if (abs_a == kF64PosInf && abs_b == kF64PosInf && (a ^ b) == kF64SignMask) return kF64NaN;
    return (abs_a == kF64PosInf) ? a : b;
  }
  if (abs_a == 0UL && abs_b == 0UL) return a & b;
  if (abs_a == 0UL) return b;
  if (abs_b == 0UL) return a;
  if (abs_a < abs_b) {
    ulong tmp = a;
    a = b;
    b = tmp;
  }
  ulong sa = a & kF64SignMask;
  ulong sb = b & kF64SignMask;
  int ea, eb;
  ulong ma, mb;
  f64_unpack_norm53(a, ea, ma);
  f64_unpack_norm53(b, eb, mb);
  ulong sig_a = ma << 3;
  ulong sig_b = mb << 3;
  int diff = ea - eb;
  bool sticky = false;
  if (diff >= 57) {
    sticky = (sig_b != 0UL);
    sig_b = 0UL;
  } else if (diff > 0) {
    ulong mask = (1UL << diff) - 1UL;
    sticky = (sig_b & mask) != 0UL;
    sig_b >>= diff;
  }
  if (sa == sb) {
    ulong res = sig_a + sig_b;
    if (res >= (1UL << 56)) {
      sticky = sticky || ((res & 1UL) != 0UL);
      res >>= 1;
      ea += 1;
    }
    return f64_pack_rne(sa, ea, res, sticky);
  }
  ulong res = sig_a - sig_b;
  if (sticky) res -= 1UL;
  if (res == 0UL && !sticky) return 0UL;
  int lz = int(clz(res)) - 8;
  if (lz > 0) {
    res <<= lz;
    ea -= lz;
    if (sticky) res += (1UL << lz) - 1UL;
  }
  return f64_pack_rne(sa, ea, res, sticky);
}

inline ulong f64_sub(ulong a, ulong b) {
  return f64_add(a, b ^ kF64SignMask);
}

inline ulong f64_mul(ulong a, ulong b) {
  ulong sign = (a ^ b) & kF64SignMask;
  ulong abs_a = a & kF64AbsMask;
  ulong abs_b = b & kF64AbsMask;
  if (abs_a > kF64PosInf || abs_b > kF64PosInf) return kF64NaN;
  if (abs_a == kF64PosInf || abs_b == kF64PosInf) {
    if (abs_a == 0UL || abs_b == 0UL) return kF64NaN;
    return sign | kF64PosInf;
  }
  if (abs_a == 0UL || abs_b == 0UL) return sign;
  int ea, eb;
  ulong ma, mb;
  f64_unpack_norm53(a, ea, ma);
  f64_unpack_norm53(b, eb, mb);
  ulong ma_sh = ma << 11;
  ulong hi = mulhi(ma_sh, mb);
  ulong lo = ma_sh * mb;
  int exp = ea + eb - 1023;
  ulong sig;
  bool sticky;
  if (hi >= (1UL << 52)) {
    exp += 1;
    sig = (hi << 3) | (lo >> 61);
    sticky = (lo & ((1UL << 61) - 1UL)) != 0UL;
  } else {
    sig = (hi << 4) | (lo >> 60);
    sticky = (lo & ((1UL << 60) - 1UL)) != 0UL;
  }
  return f64_pack_rne(sign, exp, sig, sticky);
}

inline ulong f64_div(ulong a, ulong b) {
  ulong sign = (a ^ b) & kF64SignMask;
  ulong abs_a = a & kF64AbsMask;
  ulong abs_b = b & kF64AbsMask;
  if (abs_a > kF64PosInf || abs_b > kF64PosInf) return kF64NaN;
  if (abs_a == kF64PosInf) {
    if (abs_b == kF64PosInf) return kF64NaN;
    return sign | kF64PosInf;
  }
  if (abs_b == kF64PosInf) return sign;
  if (abs_b == 0UL) {
    if (abs_a == 0UL) return kF64NaN;
    return sign | kF64PosInf;
  }
  if (abs_a == 0UL) return sign;
  int ea, eb;
  ulong ma, mb;
  f64_unpack_norm53(a, ea, ma);
  f64_unpack_norm53(b, eb, mb);
  int exp = ea - eb + 1023;
  if (ma < mb) {
    ma <<= 1;
    exp -= 1;
  }
  ulong rem = ma;
  ulong q = 0UL;
  for (int i = 0; i < 55; ++i) {
    q <<= 1;
    if (rem >= mb) {
      rem -= mb;
      q |= 1UL;
    }
    rem <<= 1;
  }
  ulong sig = (q << 1) | (rem != 0UL ? 1UL : 0UL);
  return f64_pack_rne(sign, exp, sig, false);
}

inline ulong f64_sqrt(ulong a) {
  if (f64_is_nan(a)) return kF64NaN;
  if ((a & kF64AbsMask) == 0UL) return a;
  if ((a & kF64SignMask) != 0UL) return kF64NaN;
  if (a == kF64PosInf) return kF64PosInf;
  int ea;
  ulong ma;
  f64_unpack_norm53(a, ea, ma);
  int e = ea - 1023;
  int is_odd = e & 1;
  if (is_odd != 0) e -= 1;
  ulong m_d = (ulong(1023 + is_odd) << 52) | (ma & kF64FracMask);
  float mf = f64_to_f32(m_d);
  ulong y = f64_from_f32(sqrt(mf));
  y = f64_mul(kF64Half, f64_add(y, f64_div(m_d, y)));
  y = f64_mul(kF64Half, f64_add(y, f64_div(m_d, y)));
  int ey = int((y >> 52) & 0x7FFUL) + (e >> 1);
  return (ulong(ey) << 52) | (y & kF64FracMask);
}

// 53-bit log1p(a) for non-negative finite a (returns a for Inf/NaN).
inline ulong f64_log1p_nonneg(ulong a) {
  if (!f64_is_finite(a)) return a;
  ulong abs_a = a & kF64AbsMask;
  if (abs_a == 0UL) return 0UL;
  int exp_raw = int((abs_a >> 52) & 0x7FFUL);
  if (exp_raw < 1008) {
    // 0 < a < 2^-15: alternating Taylor series exact to >53 bits.
    const ulong c2 = 0xBFE0000000000000UL;  // -1/2
    const ulong c3 = 0x3FD5555555555555UL;  // +1/3
    const ulong c4 = 0xBFD0000000000000UL;  // -1/4
    ulong p = f64_add(c3, f64_mul(abs_a, c4));
    p = f64_add(c2, f64_mul(abs_a, p));
    p = f64_add(kF64One, f64_mul(abs_a, p));
    return f64_mul(abs_a, p);
  }
  ulong u = f64_add(kF64One, abs_a);
  ulong c = f64_sub(abs_a, f64_sub(u, kF64One));
  int eu;
  ulong mu;
  f64_unpack_norm53(u, eu, mu);
  int k = eu - 1023;
  ulong m = (1023UL << 52) | (mu & kF64FracMask);
  if (f64_ge(m, kF64Sqrt2)) {
    m = (1022UL << 52) | (mu & kF64FracMask);
    k += 1;
  }
  ulong t = f64_div(f64_sub(m, kF64One), f64_add(m, kF64One));
  ulong t2 = f64_mul(t, t);
  ulong p = 0x3FAE1E1E1E1E1E1EUL;                             // 1/17
  p = f64_add(0x3FB1111111111111UL, f64_mul(t2, p));         // 1/15
  p = f64_add(0x3FB3B13B13B13B14UL, f64_mul(t2, p));         // 1/13
  p = f64_add(0x3FB745D1745D1746UL, f64_mul(t2, p));         // 1/11
  p = f64_add(0x3FBC71C71C71C71CUL, f64_mul(t2, p));         // 1/9
  p = f64_add(0x3FC2492492492492UL, f64_mul(t2, p));         // 1/7
  p = f64_add(0x3FC999999999999AUL, f64_mul(t2, p));         // 1/5
  p = f64_add(0x3FD5555555555555UL, f64_mul(t2, p));         // 1/3
  p = f64_add(kF64One, f64_mul(t2, p));                      // 1
  ulong ln_m = f64_mul(f64_add(t, t), p);
  ulong corr = ((c & kF64AbsMask) != 0UL) ? f64_div(c, u) : 0UL;
  if (k == 0) return f64_add(ln_m, corr);
  ulong kf = f64_from_u64(ulong(k));
  return f64_add(f64_mul(kf, kF64Ln2Hi), f64_add(f64_mul(kf, kF64Ln2Lo), f64_add(ln_m, corr)));
}

inline ulong f64_signed_log1p(ulong u) {
  if (!f64_is_finite(u)) return u;
  ulong sign = u & kF64SignMask;
  return sign | f64_log1p_nonneg(u & kF64AbsMask);
}

// Bit-exact match to EmbeddedCatCTRPool::EncodeCatCode(double).
inline uint encode_cat_code_f64_bits(ulong bits) {
  ulong abs_bits = bits & kF64AbsMask;
  if (abs_bits >= kF64PosInf) return 0u;  // Inf or NaN
  if (abs_bits == 0UL) return 1u;         // +0.0 or -0.0 -> floor(0.5) + 1 = 1
  if ((bits & kF64SignMask) != 0UL) return 0u;  // strictly negative
  if (bits == 0x3FDFFFFFFFFFFFFFUL) return 2u;  // nextafter(0.5, 0) + 0.5 rounds to 1.0 in binary64
  uint exp_raw = uint((abs_bits >> 52) & 0x7FFUL);
  if (exp_raw == 0u) return 1u;  // positive subnormal < 0.5
  int exp = int(exp_raw) - 1023;
  if (exp < -1) return 1u;
  if (exp == -1) return 2u;
  if (exp >= 31) return 0u;
  ulong sig = (1UL << 52) | (abs_bits & kF64FracMask);
  ulong half_bit = 1UL << (51 - exp);
  ulong r = (sig + half_bit) >> (52 - exp);
  if (r > 2147483646UL) return 0u;
  return uint(r) + 1u;
}
)MSL";

}  // namespace metal
}  // namespace Falcata

#endif  // USE_METAL
#endif  // FALCATA_SRC_IO_METAL_METAL_SOFT_FP64_MSL_HPP_
