/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "metal_vector_predictor.hpp"

#ifdef USE_METAL

#include <Falcata/meta.h>
#include <Falcata/tree.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#include <unistd.h>

#include "../../metal/metal_context.hpp"
#include "../gbdt.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace Falcata {

// Identical ODR-compatible friend accessor (matches metal_predictor.mm).
struct TreeDevicePacker {
  static int NumLeaves(const Tree& t) { return t.num_leaves_; }
  static int NumCat(const Tree& t) { return t.num_cat_; }
  static int NumOblique(const Tree& t) { return t.num_oblique_; }
  static int LeafDim(const Tree& t) { return t.leaf_value_dim_; }
  static bool IsLinear(const Tree& t) { return t.is_linear_; }
  static const std::vector<int>& SplitFeature(const Tree& t) { return t.split_feature_; }
  static const std::vector<double>& Threshold(const Tree& t) { return t.threshold_; }
  static const std::vector<int8_t>& DecisionType(const Tree& t) { return t.decision_type_; }
  static const std::vector<int>& LeftChild(const Tree& t) { return t.left_child_; }
  static const std::vector<int>& RightChild(const Tree& t) { return t.right_child_; }
  static const std::vector<int>& CatBoundaries(const Tree& t) { return t.cat_boundaries_; }
  static const std::vector<uint32_t>& CatThreshold(const Tree& t) { return t.cat_threshold_; }
  static double LeafValue(const Tree& t, int leaf, int k) {
    return t.leaf_value_dim_ > 1 ? t.leaf_values_vec_[static_cast<size_t>(leaf) * t.leaf_value_dim_ + k]
                                 : t.leaf_value_[leaf];
  }
};

namespace {

constexpr const char* kMetalVecPredLibKey = "falcata_vector_predictor_v2";

struct alignas(8) VecTreeNode8 {
  uint16_t left;
  uint16_t feat_flag;
  float val;
};
static_assert(sizeof(VecTreeNode8) == 8, "VecTreeNode8 must be 8 bytes");
static_assert(std::is_trivially_copyable<VecTreeNode8>::value, "VecTreeNode8 must be trivially copyable");

struct alignas(16) VecTreeNode16 {
  uint32_t left;
  uint32_t feat_flags;
  uint32_t val_lo;
  uint32_t val_hi;
};
static_assert(sizeof(VecTreeNode16) == 16, "VecTreeNode16 must be 16 bytes");
static_assert(std::is_trivially_copyable<VecTreeNode16>::value, "VecTreeNode16 must be trivially copyable");

struct alignas(8) VecFloat2 {
  float x;
  float y;
};
static_assert(sizeof(VecFloat2) == 8, "VecFloat2 must be 8 bytes");

struct alignas(16) VecInferParams {
  uint32_t N;
  uint32_t D;  // leaf_value_dim
  uint32_t ncol;
  uint32_t start_iter;
  uint32_t num_iter;
  uint32_t d_tiles;
  uint32_t zero_lo;
  uint32_t zero_hi;
  uint32_t conv_kind;
  uint32_t use_avg;
  float avg_inv_hi;
  float avg_inv_lo;
  float param_hi;
  float param_lo;
  uint32_t group_sz;
  uint32_t super_tiles;
};
static_assert(sizeof(VecInferParams) == 64, "VecInferParams must be 64 bytes");

constexpr uint32_t kVN16FlagLeaf = 1u << 31;
constexpr uint32_t kVN16FlagCat = 1u << 30;
constexpr uint32_t kVN16FlagDefaultLeft = 1u << 29;
constexpr int kVN16MissingShift = 27;
constexpr uint32_t kVN16FlagThrNaN = 1u << 26;
constexpr uint32_t kVN16FeatMask = (1u << 26) - 1u;

inline float FloatThresholdBelow(double t) {
  constexpr double kMaxF32 = static_cast<double>(std::numeric_limits<float>::max());
  if (t == std::numeric_limits<double>::infinity()) {
    return std::numeric_limits<float>::infinity();
  }
  if (t >= kMaxF32) {
    return std::numeric_limits<float>::max();
  }
  if (t < -kMaxF32) {
    return -std::numeric_limits<float>::infinity();
  }
  float f = static_cast<float>(t);
  if (static_cast<double>(f) > t) {
    f = std::nextafter(f, -std::numeric_limits<float>::infinity());
  }
  return f;
}

inline uint64_t DoubleToOrderedInt(double d) {
  if (d == 0.0) {
    d = 0.0;
  }
  uint64_t bits = 0;
  std::memcpy(&bits, &d, sizeof(bits));
  return (bits & (1ULL << 63)) ? ~bits : (bits | (1ULL << 63));
}

inline uint32_t FloatToBits(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  return bits;
}

inline float BitsToFloat(uint32_t bits) {
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline VecFloat2 SplitDouble(double d) {
  const float hi = static_cast<float>(d);
  const float lo = static_cast<float>(d - static_cast<double>(hi));
  return VecFloat2{hi, lo};
}

inline void FoldNumericalThresholdF32(double thr, int8_t mtype, bool raw_def_left,
                                      float* out_thr_f32, uint32_t* out_mtype,
                                      bool* out_def_left) {
  static constexpr float kZeroThrF32 = static_cast<float>(kZeroThreshold);
  static const float kNegBelowZeroF32 =
      std::nextafter(-kZeroThrF32, -std::numeric_limits<float>::infinity());
  if (std::fabs(thr) <= kZeroThreshold) {
    const bool zero_left = (mtype == MissingType::Zero) ? raw_def_left : (0.0 <= thr);
    const bool nan_left = (mtype == MissingType::None) ? (0.0 <= thr) : raw_def_left;
    *out_thr_f32 = zero_left ? kZeroThrF32 : kNegBelowZeroF32;
    *out_mtype = static_cast<uint32_t>(MissingType::NaN);
    *out_def_left = nan_left;
  } else {
    *out_thr_f32 = FloatThresholdBelow(thr);
    *out_mtype = static_cast<uint32_t>(mtype);
    *out_def_left = raw_def_left;
  }
}

inline void FoldNumericalThresholdF64(double thr, int8_t mtype, bool raw_def_left,
                                      double* out_thr_f64, uint32_t* out_mtype,
                                      bool* out_def_left) {
  static const double kNegBelowZeroF64 =
      std::nextafter(-kZeroThreshold, -std::numeric_limits<double>::infinity());
  if (std::fabs(thr) <= kZeroThreshold) {
    const bool zero_left = (mtype == MissingType::Zero) ? raw_def_left : (0.0 <= thr);
    const bool nan_left = (mtype == MissingType::None) ? (0.0 <= thr) : raw_def_left;
    *out_thr_f64 = zero_left ? kZeroThreshold : kNegBelowZeroF64;
    *out_mtype = static_cast<uint32_t>(MissingType::NaN);
    *out_def_left = nan_left;
  } else {
    *out_thr_f64 = thr;
    *out_mtype = static_cast<uint32_t>(mtype);
    *out_def_left = raw_def_left;
  }
}

inline void FastParallelMemcpy(void* dst, const void* src, size_t bytes) {
  if (bytes == 0) {
    return;
  }
#ifdef _OPENMP
  const int n_threads = OMP_NUM_THREADS();
  if (n_threads <= 1 || bytes < (size_t(2) << 20)) {
    std::memcpy(dst, src, bytes);
    return;
  }
  uint8_t* d = static_cast<uint8_t*>(dst);
  const uint8_t* s = static_cast<const uint8_t*>(src);
  const int workers = std::min(n_threads, 8);
#pragma omp parallel num_threads(workers)
  {
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
    const size_t begin = (bytes * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
    const size_t end = (bytes * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
    if (end > begin) {
      std::memcpy(d + begin, s + begin, end - begin);
    }
  }
#else
  std::memcpy(dst, src, bytes);
#endif
}

const char* const kMetalVecPredictShaders = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct VecTreeNode8 {
  ushort left;
  ushort feat_flag;
  float val;
};

struct VecTreeNode16 {
  uint left;
  uint feat_flags;
  uint val_lo;
  uint val_hi;
};

struct VecInferParams {
  uint N;
  uint D;
  uint ncol;
  uint start_iter;
  uint num_iter;
  uint d_tiles;
  uint zero_lo;
  uint zero_hi;
  uint conv_kind;
  uint use_avg;
  float avg_inv_hi;
  float avg_inv_lo;
  float param_hi;
  float param_lo;
  uint group_sz;
  uint super_tiles;
};

constant uint kVN16FlagLeaf        = (1u << 31);
constant uint kVN16FlagCat         = (1u << 30);
constant uint kVN16FlagDefaultLeft = (1u << 29);
constant uint kVN16FlagThrNaN      = (1u << 26);
constant uint kVN16FeatMask        = (1u << 26) - 1u;

inline float2 dd_quick_two_sum(float a, float b) {
  float s = a + b;
  float e = b - (s - a);
  return float2(s, e);
}

inline float2 dd_add(float2 a, float2 b) {
  float s = a.x + b.x;
  float v = s - a.x;
  float e = (a.x - (s - v)) + (b.x - v);
  float c = e + a.y + b.y;
  float hi = s + c;
  float lo = c - (hi - s);
  return float2(hi, lo);
}

inline float2 dd_two_prod(float a, float b) {
  float p = a * b;
  float e = fma(a, b, -p);
  return float2(p, e);
}

inline float2 dd_mul(float2 a, float2 b) {
  float2 p = dd_two_prod(a.x, b.x);
  p.y += a.x * b.y + a.y * b.x;
  return dd_quick_two_sum(p.x, p.y);
}

inline float2 dd_mul_f(float2 a, float b) {
  float2 p = dd_two_prod(a.x, b);
  p.y += a.y * b;
  return dd_quick_two_sum(p.x, p.y);
}

inline float2 dd_div(float2 a, float2 b) {
  float q1 = a.x / b.x;
  float2 r = dd_add(a, -dd_mul_f(b, q1));
  float q2 = r.x / b.x;
  r = dd_add(r, -dd_mul_f(b, q2));
  float q3 = r.x / b.x;
  float2 out = dd_quick_two_sum(q1, q2);
  return dd_add(out, float2(q3, 0.0f));
}

inline float2 dd_exp_core(float2 x, thread int& out_k) {
  const float kInvLn2 = 1.4426950408889634f;
  const float kLn2Hi = 0.6931471824645996f;
  const float kLn2Lo = -1.904654299957768e-09f;
  float kf = rint(x.x * kInvLn2);
  out_k = (int)kf;
  float2 kln2 = dd_add(dd_two_prod(kf, kLn2Hi), dd_two_prod(kf, kLn2Lo));
  float2 r = dd_add(x, -kln2);

  const float2 c6 = float2(0.001388888888888889f, -3.3631093e-11f);
  const float2 c5 = float2(0.008333333767950535f, -4.3461720e-10f);
  const float2 c4 = float2(0.0416666679084301f,   -1.2417634e-09f);
  const float2 c3 = float2(0.1666666716337204f,   -4.9670538e-09f);
  const float2 c2 = float2(0.5f, 0.0f);

  float tail = fma(1.0f / 39916800.0f, r.x, 1.0f / 3628800.0f);
  tail = fma(tail, r.x, 1.0f / 362880.0f);
  tail = fma(tail, r.x, 1.0f / 40320.0f);
  tail = fma(tail, r.x, 1.0f / 5040.0f);
  float2 s = dd_add(c6, dd_mul_f(r, tail));
  s = dd_add(c5, dd_mul(r, s));
  s = dd_add(c4, dd_mul(r, s));
  s = dd_add(c3, dd_mul(r, s));
  s = dd_add(c2, dd_mul(r, s));
  s = dd_add(float2(1.0f, 0.0f), dd_mul(r, s));
  return dd_add(float2(1.0f, 0.0f), dd_mul(r, s));
}

inline float2 dd_sigmoid(float2 x, float2 param) {
  float2 px = dd_mul(x, float2(-param.x, -param.y));
  if (isnan(px.x)) return float2(NAN, 0.0f);
  if (px.x > 87.0f) return float2(0.0f, 0.0f);
  if (px.x < -87.0f) return float2(1.0f, 0.0f);
  int k = 0;
  float2 res = dd_exp_core(px, k);
  float2 e = float2(ldexp(res.x, k), ldexp(res.y, k));
  return dd_div(float2(1.0f, 0.0f), dd_add(float2(1.0f, 0.0f), e));
}

inline uint2 dd_to_fp64_bits(float2 dd) {
  float hi = dd.x + dd.y;
  float lo = dd.y - (hi - dd.x);
  if (hi == 0.0f) {
    return uint2(0u, 0u);
  }
  if (!isfinite(hi)) {
    if (isnan(hi)) return uint2(0u, 0x7FF80000u);
    return uint2(0u, (as_type<uint>(hi) & 0x80000000u) | 0x7FF00000u);
  }
  uint u_hi = as_type<uint>(hi);
  uint sign = u_hi & 0x80000000u;
  int exp_adj = 0;
  if (((u_hi >> 23) & 0xFFu) == 0u) {
    hi *= 16777216.0f;
    lo *= 16777216.0f;
    u_hi = as_type<uint>(hi);
    exp_adj = -24;
  }
  int exp32 = (int)((u_hi >> 23) & 0xFFu);
  uint mant32 = u_hi & 0x7FFFFFu;
  int exp64 = exp32 + 896 + exp_adj;
  ulong sig64 = ((1ULL << 23) | (ulong)mant32) << 29;
  if (lo != 0.0f && isfinite(lo)) {
    uint u_lo = as_type<uint>(lo);
    int exp_lo_adj = 0;
    if (((u_lo >> 23) & 0xFFu) == 0u) {
      lo *= 16777216.0f;
      u_lo = as_type<uint>(lo);
      exp_lo_adj = -24;
    }
    int exp_lo = (int)((u_lo >> 23) & 0xFFu) + exp_lo_adj;
    ulong mant_lo = (ulong)((u_lo & 0x7FFFFFu) | 0x800000u);
    int shift = 29 + exp_lo - (exp32 + exp_adj);
    ulong delta = 0ULL;
    if (shift >= 0 && shift < 40) {
      delta = mant_lo << (uint)shift;
    } else if (shift < 0 && shift > -24) {
      uint rshift = (uint)(-shift);
      delta = mant_lo >> rshift;
      uint rbit = (uint)((mant_lo >> (rshift - 1u)) & 1ULL);
      delta += rbit;
    }
    bool same_sign = ((u_lo & 0x80000000u) == sign);
    if (same_sign) {
      sig64 += delta;
      if (sig64 >= (1ULL << 53)) {
        sig64 >>= 1;
        exp64 += 1;
      }
    } else {
      if (sig64 > delta) {
        sig64 -= delta;
        if (sig64 < (1ULL << 52)) {
          sig64 <<= 1;
          exp64 -= 1;
        }
      }
    }
  }
  ulong bits = ((ulong)sign << 32) | ((ulong)(uint)exp64 << 52) | (sig64 & 0x000FFFFFFFFFFFFFULL);
  return uint2((uint)(bits & 0xFFFFFFFFULL), (uint)(bits >> 32));
}

inline uint2 dd_exp_to_fp64_bits(float2 x) {
  if (isnan(x.x)) return uint2(0u, 0x7FF80000u);
  if (x.x > 709.78f) return uint2(0u, 0x7FF00000u);
  if (x.x < -745.0f) return uint2(0u, 0u);
  int k = 0;
  float2 res = dd_exp_core(x, k);
  uint2 bits_u = dd_to_fp64_bits(res);
  ulong bits = ((ulong)bits_u.y << 32) | (ulong)bits_u.x;
  int exp64 = (int)((bits >> 52) & 0x7FFu) + k;
  if (exp64 >= 2047) return uint2(0u, 0x7FF00000u);
  if (exp64 <= 0) return uint2(0u, 0u);
  bits = (bits & 0x800FFFFFFFFFFFFFULL) | ((ulong)(uint)exp64 << 52);
  return uint2((uint)(bits & 0xFFFFFFFFULL), (uint)(bits >> 32));
}

inline uint2 finalize_output(float2 acc, constant VecInferParams& p) {
  if (p.use_avg != 0u) {
    acc = dd_mul(acc, float2(p.avg_inv_hi, p.avg_inv_lo));
  }
  if (p.conv_kind == 1u) {
    acc = dd_sigmoid(acc, float2(p.param_hi, p.param_lo));
  } else if (p.conv_kind == 3u) {
    return dd_exp_to_fp64_bits(acc);
  } else if (p.conv_kind == 4u) {
    float s = (acc.x > 0.0f || (acc.x == 0.0f && acc.y > 0.0f)) ? 1.0f
              : ((acc.x < 0.0f || acc.y < 0.0f) ? -1.0f : 0.0f);
    acc = dd_mul_f(dd_mul(acc, acc), s);
  }
  return dd_to_fp64_bits(acc);
}

inline uint2 uint_to_fp64_bits(uint val) {
  if (val == 0u) {
    return uint2(0u, 0u);
  }
  uint lz = clz(val);
  uint bit_pos = 31u - lz;
  uint mant_raw = val ^ (1u << bit_pos);
  ulong mant64 = (ulong)mant_raw << (52u - bit_pos);
  uint hi = ((1023u + bit_pos) << 20) | (uint)(mant64 >> 32);
  uint lo = (uint)(mant64 & 0xFFFFFFFFULL);
  return uint2(lo, hi);
}

// Exact IEEE-754 binary64 round-to-nearest-even addition on 64-bit bit patterns.
inline ulong f64_add_bits(ulong a, ulong b) {
  ulong sa = a >> 63;
  ulong sb = b >> 63;
  ulong ea = (a >> 52) & 0x7FFUL;
  ulong eb = (b >> 52) & 0x7FFUL;
  ulong ma = a & 0xFFFFFFFFFFFFFUL;
  ulong mb = b & 0xFFFFFFFFFFFFFUL;

  if (ea == 0x7FFUL || eb == 0x7FFUL) {
    if ((ea == 0x7FFUL && ma != 0ul) || (eb == 0x7FFUL && mb != 0ul)) {
      return 0x7FF8000000000000UL;
    }
    if (ea == 0x7FFUL && eb == 0x7FFUL && sa != sb) {
      return 0x7FF8000000000000UL;
    }
    return (ea == 0x7FFUL) ? a : b;
  }
  if ((a & 0x7FFFFFFFFFFFFFFFUL) == 0ul) {
    if ((b & 0x7FFFFFFFFFFFFFFFUL) == 0ul) {
      return (sa & sb) << 63;
    }
    return b;
  }
  if ((b & 0x7FFFFFFFFFFFFFFFUL) == 0ul) {
    return a;
  }

  ulong sig_a = (ea == 0ul) ? (ma << 3) : ((ma | (1ul << 52)) << 3);
  ulong sig_b = (eb == 0ul) ? (mb << 3) : ((mb | (1ul << 52)) << 3);
  if (ea == 0ul) ea = 1ul;
  if (eb == 0ul) eb = 1ul;

  if (ea < eb || (ea == eb && sig_a < sig_b)) {
    ulong ts = sa; sa = sb; sb = ts;
    ulong te = ea; ea = eb; eb = te;
    ulong tm = sig_a; sig_a = sig_b; sig_b = tm;
  }

  ulong s_res = sa;
  ulong e_res = ea;
  ulong diff = ea - eb;
  if (diff >= 57ul) {
    sig_b = 1ul;
  } else if (diff > 0ul) {
    ulong mask = (1ul << diff) - 1ul;
    ulong sticky = ((sig_b & mask) != 0ul) ? 1ul : 0ul;
    sig_b = (sig_b >> diff) | sticky;
  }

  ulong sig;
  if (sa == sb) {
    sig = sig_a + sig_b;
    if (sig >= (1ul << 56)) {
      ulong sticky = sig & 1ul;
      sig = (sig >> 1) | sticky;
      e_res += 1ul;
    }
  } else {
    sig = sig_a - sig_b;
    if (sig == 0ul) {
      return 0ul;
    }
    if (sig < (1ul << 55) && e_res > 1ul) {
      ulong lz = clz(sig);
      ulong need = (lz > 8ul) ? (lz - 8ul) : 0ul;
      ulong max_shift = e_res - 1ul;
      ulong sh = (need < max_shift) ? need : max_shift;
      sig <<= sh;
      e_res -= sh;
    }
  }

  ulong grs = sig & 7ul;
  ulong m = sig >> 3;
  if (e_res == 1ul && sig < (1ul << 55)) {
    if (grs > 4ul || (grs == 4ul && (m & 1ul) != 0ul)) {
      m += 1ul;
    }
    if (m >= (1ul << 52)) {
      return (s_res << 63) | (1ul << 52);
    }
    return (s_res << 63) | m;
  }

  if (grs > 4ul || (grs == 4ul && (m & 1ul) != 0ul)) {
    m += 1ul;
    if (m >= (1ul << 53)) {
      m >>= 1;
      e_res += 1ul;
    }
  }
  if (e_res >= 0x7FFUL) {
    return (s_res << 63) | (0x7FFUL << 52);
  }
  return (s_res << 63) | (e_res << 52) | (m & 0xFFFFFFFFFFFFFUL);
}

inline bool f32_le_exact(float v, float thr) {
  uint vb = as_type<uint>(v);
  uint tb = as_type<uint>(thr);
  if ((vb & 0x7FFFFFFFu) == 0u) vb = 0u;
  if ((tb & 0x7FFFFFFFu) == 0u) tb = 0u;
  uint vo = (vb & 0x80000000u) ? ~vb : (vb | 0x80000000u);
  uint to = (tb & 0x80000000u) ? ~tb : (tb | 0x80000000u);
  return vo <= to;
}

inline uint f32_go_right_exact(float v, float thr, bool def_left) {
  uint vb = as_type<uint>(v);
  if ((vb & 0x7FFFFFFFu) > 0x7F800000u) {
    return def_left ? 0u : 1u;
  }
  uint tb = as_type<uint>(thr);
  if ((tb & 0x7FFFFFFFu) > 0x7F800000u) {
    return 1u;
  }
  return f32_le_exact(v, thr) ? 0u : 1u;
}

inline uint eval_vec_tree_n8(
    device const VecTreeNode8* tree,
    device const float* row,
    thread uint& out_local_leaf)
{
  uint idx = 0u;
  for (;;) {
    VecTreeNode8 node = tree[idx];
    if (node.feat_flag & 0x8000u) {
      out_local_leaf = (uint)node.left;
      return as_type<uint>(node.val);
    }
    float v = row[node.feat_flag & 0x3FFFu];
    bool def_left = (node.feat_flag & 0x4000u) != 0u;
    uint go_right = f32_go_right_exact(v, node.val, def_left);
    idx = (uint)node.left + go_right;
  }
}

inline uint eval_vec_tree_n16_f32(
    device const VecTreeNode16* tree,
    device const uint* cat_words,
    device const float* row,
    thread uint& out_local_leaf)
{
  uint idx = 0u;
  for (;;) {
    VecTreeNode16 node = tree[idx];
    uint ff = node.feat_flags;
    if (ff & kVN16FlagLeaf) {
      out_local_leaf = node.left;
      return node.val_lo;
    }
    float v = row[ff & kVN16FeatMask];
    bool go_left;
    if (ff & kVN16FlagCat) {
      go_left = false;
      if (v > -1.0f && v < 2147483648.0f) {
        uint c = (uint)(int)v;
        uint w = c >> 5;
        if (w < node.val_hi) {
          go_left = ((cat_words[node.val_lo + w] >> (c & 31u)) & 1u) != 0u;
        }
      }
    } else {
      uint mtype = (ff >> 27) & 3u;
      bool def_left = (ff & kVN16FlagDefaultLeft) != 0u;
      bool v_nan = isnan(v);
      if (mtype == 2u) {
        if (v_nan) {
          go_left = def_left;
        } else if (ff & kVN16FlagThrNaN) {
          go_left = false;
        } else {
          go_left = f32_le_exact(v, as_type<float>(node.val_lo));
        }
      } else if (mtype == 1u) {
        if (v_nan || fabs(v) <= 1e-35f) {
          go_left = def_left;
        } else if (ff & kVN16FlagThrNaN) {
          go_left = false;
        } else {
          go_left = f32_le_exact(v, as_type<float>(node.val_lo));
        }
      } else {
        float fv = v_nan ? 0.0f : v;
        if (ff & kVN16FlagThrNaN) {
          go_left = false;
        } else {
          go_left = f32_le_exact(fv, as_type<float>(node.val_lo));
        }
      }
    }
    idx = node.left + (go_left ? 0u : 1u);
  }
}

inline bool f64_le(uint2 xv, uint2 thr_ord) {
  if (((xv.y & 0x7FFFFFFFu) == 0u) && (xv.x == 0u)) {
    xv.y = 0u;
  }
  uint2 x_ord = (xv.y & 0x80000000u) ? uint2(~xv.x, ~xv.y) : uint2(xv.x, xv.y | 0x80000000u);
  return (x_ord.y < thr_ord.y) || (x_ord.y == thr_ord.y && x_ord.x <= thr_ord.x);
}

inline uint eval_vec_tree_n16_f64(
    device const VecTreeNode16* tree,
    device const uint* cat_words,
    device const uint2* row,
    uint zero_lo,
    uint zero_hi,
    thread uint& out_local_leaf)
{
  uint idx = 0u;
  for (;;) {
    VecTreeNode16 node = tree[idx];
    uint ff = node.feat_flags;
    if (ff & kVN16FlagLeaf) {
      out_local_leaf = node.left;
      return node.val_lo;
    }
    uint2 xv = row[ff & kVN16FeatMask];
    bool v_nan = ((xv.y & 0x7FFFFFFFu) > 0x7FF00000u) ||
                 (((xv.y & 0x7FFFFFFFu) == 0x7FF00000u) && (xv.x != 0u));
    bool go_left;
    if (ff & kVN16FlagCat) {
      go_left = false;
      if (!v_nan) {
        if (xv.y & 0x80000000u) {
          if ((xv.y & 0x7FF00000u) < 0x3FF00000u) {
            if (node.val_hi > 0u) {
              go_left = (cat_words[node.val_lo] & 1u) != 0u;
            }
          }
        } else {
          uint exp64 = (xv.y >> 20) & 0x7FFu;
          if (exp64 < 1023u) {
            if (node.val_hi > 0u) {
              go_left = (cat_words[node.val_lo] & 1u) != 0u;
            }
          } else if (exp64 < 1053u ||
                     (exp64 == 1053u &&
                      ((xv.y < 0x41DFFFFFu) || (xv.y == 0x41DFFFFFu && xv.x <= 0xFFC00000u)))) {
            uint k = exp64 - 1023u;
            uint hi20 = (1u << 20) | (xv.y & 0xFFFFFu);
            uint top32 = (hi20 << 11) | (xv.x >> 21);
            uint c = top32 >> (31u - k);
            uint w = c >> 5;
            if (w < node.val_hi) {
              go_left = ((cat_words[node.val_lo + w] >> (c & 31u)) & 1u) != 0u;
            }
          }
        }
      }
    } else {
      uint mtype = (ff >> 27) & 3u;
      bool def_left = (ff & kVN16FlagDefaultLeft) != 0u;
      if (mtype == 2u) {
        if (v_nan) {
          go_left = def_left;
        } else if (ff & kVN16FlagThrNaN) {
          go_left = false;
        } else {
          go_left = f64_le(xv, uint2(node.val_lo, node.val_hi));
        }
      } else if (mtype == 1u) {
        uint abs_hi = xv.y & 0x7FFFFFFFu;
        bool v_zero = (abs_hi < zero_hi) || (abs_hi == zero_hi && xv.x <= zero_lo);
        if (v_nan || v_zero) {
          go_left = def_left;
        } else if (ff & kVN16FlagThrNaN) {
          go_left = false;
        } else {
          go_left = f64_le(xv, uint2(node.val_lo, node.val_hi));
        }
      } else {
        if (v_nan) {
          xv = uint2(0u, 0u);
        }
        if (ff & kVN16FlagThrNaN) {
          go_left = false;
        } else {
          go_left = f64_le(xv, uint2(node.val_lo, node.val_hi));
        }
      }
    }
    idx = node.left + (go_left ? 0u : 1u);
  }
}

// ============================================================================
// FAST DOUBLE-DOUBLE VECTOR-LEAF INFERENCE KERNELS (tiled 8 outputs/thread)
// ============================================================================

kernel void vec_infer_n8_fast(
    device const float* X [[buffer(0)]],
    device const VecTreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant VecInferParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  const ulong total = (ulong)p.N * (ulong)p.d_tiles;
  if ((ulong)gid >= total) return;
  const uint row_idx = gid / p.d_tiles;
  const uint d_tile = gid % p.d_tiles;
  const uint d_base = d_tile * 8u;
  const uint d_cnt = min(8u, p.D - d_base);
  device const float* row = X + (ulong)row_idx * (ulong)p.ncol;

  float2 acc[8];
  for (uint j = 0u; j < d_cnt; ++j) acc[j] = float2(0.0f, 0.0f);

  const uint end_iter = p.start_iter + p.num_iter;
  for (uint t = p.start_iter; t < end_iter; ++t) {
    uint local_leaf = 0u;
    const uint g_leaf = eval_vec_tree_n8(nodes + tree_offsets[t], row, local_leaf);
    device const float2* lv = leaf_dd + (ulong)g_leaf * (ulong)p.D + d_base;
    for (uint j = 0u; j < d_cnt; ++j) {
      acc[j] = dd_add(acc[j], lv[j]);
    }
  }

  device uint2* dst = out + (ulong)row_idx * (ulong)p.D + d_base;
  for (uint j = 0u; j < d_cnt; ++j) {
    dst[j] = finalize_output(acc[j], p);
  }
}

kernel void vec_infer_n16_f32_fast(
    device const float* X [[buffer(0)]],
    device const VecTreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant VecInferParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
  const ulong total = (ulong)p.N * (ulong)p.d_tiles;
  if ((ulong)gid >= total) return;
  const uint row_idx = gid / p.d_tiles;
  const uint d_tile = gid % p.d_tiles;
  const uint d_base = d_tile * 8u;
  const uint d_cnt = min(8u, p.D - d_base);
  device const float* row = X + (ulong)row_idx * (ulong)p.ncol;

  float2 acc[8];
  for (uint j = 0u; j < d_cnt; ++j) acc[j] = float2(0.0f, 0.0f);

  const uint end_iter = p.start_iter + p.num_iter;
  for (uint t = p.start_iter; t < end_iter; ++t) {
    uint local_leaf = 0u;
    const uint g_leaf = eval_vec_tree_n16_f32(nodes + tree_offsets[t], cat_words, row, local_leaf);
    device const float2* lv = leaf_dd + (ulong)g_leaf * (ulong)p.D + d_base;
    for (uint j = 0u; j < d_cnt; ++j) {
      acc[j] = dd_add(acc[j], lv[j]);
    }
  }

  device uint2* dst = out + (ulong)row_idx * (ulong)p.D + d_base;
  for (uint j = 0u; j < d_cnt; ++j) {
    dst[j] = finalize_output(acc[j], p);
  }
}

kernel void vec_infer_n16_f64_fast(
    device const uint2* X [[buffer(0)]],
    device const VecTreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant VecInferParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
  const ulong total = (ulong)p.N * (ulong)p.d_tiles;
  if ((ulong)gid >= total) return;
  const uint row_idx = gid / p.d_tiles;
  const uint d_tile = gid % p.d_tiles;
  const uint d_base = d_tile * 8u;
  const uint d_cnt = min(8u, p.D - d_base);
  device const uint2* row = X + (ulong)row_idx * (ulong)p.ncol;

  float2 acc[8];
  for (uint j = 0u; j < d_cnt; ++j) acc[j] = float2(0.0f, 0.0f);

  const uint end_iter = p.start_iter + p.num_iter;
  for (uint t = p.start_iter; t < end_iter; ++t) {
    uint local_leaf = 0u;
    const uint g_leaf = eval_vec_tree_n16_f64(nodes + tree_offsets[t], cat_words, row, p.zero_lo, p.zero_hi, local_leaf);
    device const float2* lv = leaf_dd + (ulong)g_leaf * (ulong)p.D + d_base;
    for (uint j = 0u; j < d_cnt; ++j) {
      acc[j] = dd_add(acc[j], lv[j]);
    }
  }

  device uint2* dst = out + (ulong)row_idx * (ulong)p.D + d_base;
  for (uint j = 0u; j < d_cnt; ++j) {
    dst[j] = finalize_output(acc[j], p);
  }
}

// ============================================================================
// BIT-EXACT DETERMINISTIC IEEE-754 BINARY64 VECTOR-LEAF INFERENCE KERNELS
// ============================================================================

kernel void vec_infer_n8_det(
    device const float* X [[buffer(0)]],
    device const VecTreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device ulong* out [[buffer(4)]],
    constant VecInferParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  const ulong total = (ulong)p.N * (ulong)p.d_tiles;
  if ((ulong)gid >= total) return;
  const uint row_idx = gid / p.d_tiles;
  const uint d_tile = gid % p.d_tiles;
  const uint d_base = d_tile * 8u;
  const uint d_cnt = min(8u, p.D - d_base);
  device const float* row = X + (ulong)row_idx * (ulong)p.ncol;

  ulong acc[8];
  for (uint j = 0u; j < d_cnt; ++j) acc[j] = 0ul;

  const uint end_iter = p.start_iter + p.num_iter;
  for (uint t = p.start_iter; t < end_iter; ++t) {
    uint local_leaf = 0u;
    const uint g_leaf = eval_vec_tree_n8(nodes + tree_offsets[t], row, local_leaf);
    device const ulong* lv = leaf_f64 + (ulong)g_leaf * (ulong)p.D + d_base;
    for (uint j = 0u; j < d_cnt; ++j) {
      acc[j] = f64_add_bits(acc[j], lv[j]);
    }
  }

  device ulong* dst = out + (ulong)row_idx * (ulong)p.D + d_base;
  for (uint j = 0u; j < d_cnt; ++j) {
    dst[j] = acc[j];
  }
}

kernel void vec_infer_n16_f32_det(
    device const float* X [[buffer(0)]],
    device const VecTreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device ulong* out [[buffer(5)]],
    constant VecInferParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
  const ulong total = (ulong)p.N * (ulong)p.d_tiles;
  if ((ulong)gid >= total) return;
  const uint row_idx = gid / p.d_tiles;
  const uint d_tile = gid % p.d_tiles;
  const uint d_base = d_tile * 8u;
  const uint d_cnt = min(8u, p.D - d_base);
  device const float* row = X + (ulong)row_idx * (ulong)p.ncol;

  ulong acc[8];
  for (uint j = 0u; j < d_cnt; ++j) acc[j] = 0ul;

  const uint end_iter = p.start_iter + p.num_iter;
  for (uint t = p.start_iter; t < end_iter; ++t) {
    uint local_leaf = 0u;
    const uint g_leaf = eval_vec_tree_n16_f32(nodes + tree_offsets[t], cat_words, row, local_leaf);
    device const ulong* lv = leaf_f64 + (ulong)g_leaf * (ulong)p.D + d_base;
    for (uint j = 0u; j < d_cnt; ++j) {
      acc[j] = f64_add_bits(acc[j], lv[j]);
    }
  }

  device ulong* dst = out + (ulong)row_idx * (ulong)p.D + d_base;
  for (uint j = 0u; j < d_cnt; ++j) {
    dst[j] = acc[j];
  }
}

kernel void vec_infer_n16_f64_det(
    device const uint2* X [[buffer(0)]],
    device const VecTreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device ulong* out [[buffer(5)]],
    constant VecInferParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
  const ulong total = (ulong)p.N * (ulong)p.d_tiles;
  if ((ulong)gid >= total) return;
  const uint row_idx = gid / p.d_tiles;
  const uint d_tile = gid % p.d_tiles;
  const uint d_base = d_tile * 8u;
  const uint d_cnt = min(8u, p.D - d_base);
  device const uint2* row = X + (ulong)row_idx * (ulong)p.ncol;

  ulong acc[8];
  for (uint j = 0u; j < d_cnt; ++j) acc[j] = 0ul;

  const uint end_iter = p.start_iter + p.num_iter;
  for (uint t = p.start_iter; t < end_iter; ++t) {
    uint local_leaf = 0u;
    const uint g_leaf = eval_vec_tree_n16_f64(nodes + tree_offsets[t], cat_words, row, p.zero_lo, p.zero_hi, local_leaf);
    device const ulong* lv = leaf_f64 + (ulong)g_leaf * (ulong)p.D + d_base;
    for (uint j = 0u; j < d_cnt; ++j) {
      acc[j] = f64_add_bits(acc[j], lv[j]);
    }
  }

  device ulong* dst = out + (ulong)row_idx * (ulong)p.D + d_base;
  for (uint j = 0u; j < d_cnt; ++j) {
    dst[j] = acc[j];
  }
}

// ============================================================================
// SHARED-TRAVERSAL SIMD-SHUFFLE KERNELS (d_tiles > 1: D > 8 outputs)
// Groups of group_sz in {2, 4, 8, 16, 32} lanes share tree walks via
// simd_shuffle in exact ascending tree order (zero wasted traversal lanes).
// ============================================================================

kernel void vec_infer_n8_fast_shared(
    device const float* X [[buffer(0)]],
    device const VecTreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant VecInferParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const uint lane = tid & 31u;
  const uint sub_lane = lane & (p.group_sz - 1u);
  const uint row_base = lane - sub_lane;
  const uint group_id = gid / p.group_sz;
  const ulong total_groups = (ulong)p.N * (ulong)p.super_tiles;
  if ((ulong)group_id >= total_groups) return;

  const uint row_idx = group_id / p.super_tiles;
  const uint super_tile = group_id % p.super_tiles;
  const uint d_tile = super_tile * p.group_sz + sub_lane;
  const bool active_tile = (d_tile < p.d_tiles);
  const uint d_base = d_tile * 8u;
  const uint d_cnt = active_tile ? min(8u, p.D - d_base) : 0u;
  device const float* row = X + (ulong)row_idx * (ulong)p.ncol;

  float2 acc[8];
  for (uint j = 0u; j < d_cnt; ++j) acc[j] = float2(0.0f, 0.0f);

  const uint end_iter = p.start_iter + p.num_iter;
  for (uint t_base = p.start_iter; t_base < end_iter; t_base += p.group_sz) {
    const uint t_my = t_base + sub_lane;
    uint my_g_leaf = 0u;
    if (t_my < end_iter) {
      uint local_leaf = 0u;
      my_g_leaf = eval_vec_tree_n8(nodes + tree_offsets[t_my], row, local_leaf);
    }
    const uint batch_cnt = min(p.group_sz, end_iter - t_base);
    for (uint k = 0u; k < batch_cnt; ++k) {
      const uint g_leaf = simd_shuffle(my_g_leaf, (ushort)(row_base + k));
      if (active_tile) {
        device const float2* lv = leaf_dd + (ulong)g_leaf * (ulong)p.D + d_base;
        for (uint j = 0u; j < d_cnt; ++j) {
          acc[j] = dd_add(acc[j], lv[j]);
        }
      }
    }
  }

  if (active_tile) {
    device uint2* dst = out + (ulong)row_idx * (ulong)p.D + d_base;
    for (uint j = 0u; j < d_cnt; ++j) {
      dst[j] = finalize_output(acc[j], p);
    }
  }
}

kernel void vec_infer_n16_f32_fast_shared(
    device const float* X [[buffer(0)]],
    device const VecTreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant VecInferParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const uint lane = tid & 31u;
  const uint sub_lane = lane & (p.group_sz - 1u);
  const uint row_base = lane - sub_lane;
  const uint group_id = gid / p.group_sz;
  const ulong total_groups = (ulong)p.N * (ulong)p.super_tiles;
  if ((ulong)group_id >= total_groups) return;

  const uint row_idx = group_id / p.super_tiles;
  const uint super_tile = group_id % p.super_tiles;
  const uint d_tile = super_tile * p.group_sz + sub_lane;
  const bool active_tile = (d_tile < p.d_tiles);
  const uint d_base = d_tile * 8u;
  const uint d_cnt = active_tile ? min(8u, p.D - d_base) : 0u;
  device const float* row = X + (ulong)row_idx * (ulong)p.ncol;

  float2 acc[8];
  for (uint j = 0u; j < d_cnt; ++j) acc[j] = float2(0.0f, 0.0f);

  const uint end_iter = p.start_iter + p.num_iter;
  for (uint t_base = p.start_iter; t_base < end_iter; t_base += p.group_sz) {
    const uint t_my = t_base + sub_lane;
    uint my_g_leaf = 0u;
    if (t_my < end_iter) {
      uint local_leaf = 0u;
      my_g_leaf = eval_vec_tree_n16_f32(nodes + tree_offsets[t_my], cat_words, row, local_leaf);
    }
    const uint batch_cnt = min(p.group_sz, end_iter - t_base);
    for (uint k = 0u; k < batch_cnt; ++k) {
      const uint g_leaf = simd_shuffle(my_g_leaf, (ushort)(row_base + k));
      if (active_tile) {
        device const float2* lv = leaf_dd + (ulong)g_leaf * (ulong)p.D + d_base;
        for (uint j = 0u; j < d_cnt; ++j) {
          acc[j] = dd_add(acc[j], lv[j]);
        }
      }
    }
  }

  if (active_tile) {
    device uint2* dst = out + (ulong)row_idx * (ulong)p.D + d_base;
    for (uint j = 0u; j < d_cnt; ++j) {
      dst[j] = finalize_output(acc[j], p);
    }
  }
}

kernel void vec_infer_n16_f64_fast_shared(
    device const uint2* X [[buffer(0)]],
    device const VecTreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant VecInferParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const uint lane = tid & 31u;
  const uint sub_lane = lane & (p.group_sz - 1u);
  const uint row_base = lane - sub_lane;
  const uint group_id = gid / p.group_sz;
  const ulong total_groups = (ulong)p.N * (ulong)p.super_tiles;
  if ((ulong)group_id >= total_groups) return;

  const uint row_idx = group_id / p.super_tiles;
  const uint super_tile = group_id % p.super_tiles;
  const uint d_tile = super_tile * p.group_sz + sub_lane;
  const bool active_tile = (d_tile < p.d_tiles);
  const uint d_base = d_tile * 8u;
  const uint d_cnt = active_tile ? min(8u, p.D - d_base) : 0u;
  device const uint2* row = X + (ulong)row_idx * (ulong)p.ncol;

  float2 acc[8];
  for (uint j = 0u; j < d_cnt; ++j) acc[j] = float2(0.0f, 0.0f);

  const uint end_iter = p.start_iter + p.num_iter;
  for (uint t_base = p.start_iter; t_base < end_iter; t_base += p.group_sz) {
    const uint t_my = t_base + sub_lane;
    uint my_g_leaf = 0u;
    if (t_my < end_iter) {
      uint local_leaf = 0u;
      my_g_leaf = eval_vec_tree_n16_f64(nodes + tree_offsets[t_my], cat_words, row, p.zero_lo, p.zero_hi, local_leaf);
    }
    const uint batch_cnt = min(p.group_sz, end_iter - t_base);
    for (uint k = 0u; k < batch_cnt; ++k) {
      const uint g_leaf = simd_shuffle(my_g_leaf, (ushort)(row_base + k));
      if (active_tile) {
        device const float2* lv = leaf_dd + (ulong)g_leaf * (ulong)p.D + d_base;
        for (uint j = 0u; j < d_cnt; ++j) {
          acc[j] = dd_add(acc[j], lv[j]);
        }
      }
    }
  }

  if (active_tile) {
    device uint2* dst = out + (ulong)row_idx * (ulong)p.D + d_base;
    for (uint j = 0u; j < d_cnt; ++j) {
      dst[j] = finalize_output(acc[j], p);
    }
  }
}

kernel void vec_infer_n8_det_shared(
    device const float* X [[buffer(0)]],
    device const VecTreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device ulong* out [[buffer(4)]],
    constant VecInferParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const uint lane = tid & 31u;
  const uint sub_lane = lane & (p.group_sz - 1u);
  const uint row_base = lane - sub_lane;
  const uint group_id = gid / p.group_sz;
  const ulong total_groups = (ulong)p.N * (ulong)p.super_tiles;
  if ((ulong)group_id >= total_groups) return;

  const uint row_idx = group_id / p.super_tiles;
  const uint super_tile = group_id % p.super_tiles;
  const uint d_tile = super_tile * p.group_sz + sub_lane;
  const bool active_tile = (d_tile < p.d_tiles);
  const uint d_base = d_tile * 8u;
  const uint d_cnt = active_tile ? min(8u, p.D - d_base) : 0u;
  device const float* row = X + (ulong)row_idx * (ulong)p.ncol;

  ulong acc[8];
  for (uint j = 0u; j < d_cnt; ++j) acc[j] = 0ul;

  const uint end_iter = p.start_iter + p.num_iter;
  for (uint t_base = p.start_iter; t_base < end_iter; t_base += p.group_sz) {
    const uint t_my = t_base + sub_lane;
    uint my_g_leaf = 0u;
    if (t_my < end_iter) {
      uint local_leaf = 0u;
      my_g_leaf = eval_vec_tree_n8(nodes + tree_offsets[t_my], row, local_leaf);
    }
    const uint batch_cnt = min(p.group_sz, end_iter - t_base);
    for (uint k = 0u; k < batch_cnt; ++k) {
      const uint g_leaf = simd_shuffle(my_g_leaf, (ushort)(row_base + k));
      if (active_tile) {
        device const ulong* lv = leaf_f64 + (ulong)g_leaf * (ulong)p.D + d_base;
        for (uint j = 0u; j < d_cnt; ++j) {
          acc[j] = f64_add_bits(acc[j], lv[j]);
        }
      }
    }
  }

  if (active_tile) {
    device ulong* dst = out + (ulong)row_idx * (ulong)p.D + d_base;
    for (uint j = 0u; j < d_cnt; ++j) {
      dst[j] = acc[j];
    }
  }
}

kernel void vec_infer_n16_f32_det_shared(
    device const float* X [[buffer(0)]],
    device const VecTreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device ulong* out [[buffer(5)]],
    constant VecInferParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const uint lane = tid & 31u;
  const uint sub_lane = lane & (p.group_sz - 1u);
  const uint row_base = lane - sub_lane;
  const uint group_id = gid / p.group_sz;
  const ulong total_groups = (ulong)p.N * (ulong)p.super_tiles;
  if ((ulong)group_id >= total_groups) return;

  const uint row_idx = group_id / p.super_tiles;
  const uint super_tile = group_id % p.super_tiles;
  const uint d_tile = super_tile * p.group_sz + sub_lane;
  const bool active_tile = (d_tile < p.d_tiles);
  const uint d_base = d_tile * 8u;
  const uint d_cnt = active_tile ? min(8u, p.D - d_base) : 0u;
  device const float* row = X + (ulong)row_idx * (ulong)p.ncol;

  ulong acc[8];
  for (uint j = 0u; j < d_cnt; ++j) acc[j] = 0ul;

  const uint end_iter = p.start_iter + p.num_iter;
  for (uint t_base = p.start_iter; t_base < end_iter; t_base += p.group_sz) {
    const uint t_my = t_base + sub_lane;
    uint my_g_leaf = 0u;
    if (t_my < end_iter) {
      uint local_leaf = 0u;
      my_g_leaf = eval_vec_tree_n16_f32(nodes + tree_offsets[t_my], cat_words, row, local_leaf);
    }
    const uint batch_cnt = min(p.group_sz, end_iter - t_base);
    for (uint k = 0u; k < batch_cnt; ++k) {
      const uint g_leaf = simd_shuffle(my_g_leaf, (ushort)(row_base + k));
      if (active_tile) {
        device const ulong* lv = leaf_f64 + (ulong)g_leaf * (ulong)p.D + d_base;
        for (uint j = 0u; j < d_cnt; ++j) {
          acc[j] = f64_add_bits(acc[j], lv[j]);
        }
      }
    }
  }

  if (active_tile) {
    device ulong* dst = out + (ulong)row_idx * (ulong)p.D + d_base;
    for (uint j = 0u; j < d_cnt; ++j) {
      dst[j] = acc[j];
    }
  }
}

kernel void vec_infer_n16_f64_det_shared(
    device const uint2* X [[buffer(0)]],
    device const VecTreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device ulong* out [[buffer(5)]],
    constant VecInferParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const uint lane = tid & 31u;
  const uint sub_lane = lane & (p.group_sz - 1u);
  const uint row_base = lane - sub_lane;
  const uint group_id = gid / p.group_sz;
  const ulong total_groups = (ulong)p.N * (ulong)p.super_tiles;
  if ((ulong)group_id >= total_groups) return;

  const uint row_idx = group_id / p.super_tiles;
  const uint super_tile = group_id % p.super_tiles;
  const uint d_tile = super_tile * p.group_sz + sub_lane;
  const bool active_tile = (d_tile < p.d_tiles);
  const uint d_base = d_tile * 8u;
  const uint d_cnt = active_tile ? min(8u, p.D - d_base) : 0u;
  device const uint2* row = X + (ulong)row_idx * (ulong)p.ncol;

  ulong acc[8];
  for (uint j = 0u; j < d_cnt; ++j) acc[j] = 0ul;

  const uint end_iter = p.start_iter + p.num_iter;
  for (uint t_base = p.start_iter; t_base < end_iter; t_base += p.group_sz) {
    const uint t_my = t_base + sub_lane;
    uint my_g_leaf = 0u;
    if (t_my < end_iter) {
      uint local_leaf = 0u;
      my_g_leaf = eval_vec_tree_n16_f64(nodes + tree_offsets[t_my], cat_words, row, p.zero_lo, p.zero_hi, local_leaf);
    }
    const uint batch_cnt = min(p.group_sz, end_iter - t_base);
    for (uint k = 0u; k < batch_cnt; ++k) {
      const uint g_leaf = simd_shuffle(my_g_leaf, (ushort)(row_base + k));
      if (active_tile) {
        device const ulong* lv = leaf_f64 + (ulong)g_leaf * (ulong)p.D + d_base;
        for (uint j = 0u; j < d_cnt; ++j) {
          acc[j] = f64_add_bits(acc[j], lv[j]);
        }
      }
    }
  }

  if (active_tile) {
    device ulong* dst = out + (ulong)row_idx * (ulong)p.D + d_base;
    for (uint j = 0u; j < d_cnt; ++j) {
      dst[j] = acc[j];
    }
  }
}

// ============================================================================
// LEAF INDEX KERNELS (1 tree per iteration -> [N, num_iter] fp64 leaf IDs)
// ============================================================================

kernel void vec_infer_leaf_n8(
    device const float* X [[buffer(0)]],
    device const VecTreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device uint2* out [[buffer(3)]],
    constant VecInferParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const uint t_rel = gid.x;
  const uint row_idx = gid.y;
  if (t_rel >= p.num_iter || row_idx >= p.N) return;
  const uint t = p.start_iter + t_rel;
  uint local_leaf = 0u;
  (void)eval_vec_tree_n8(nodes + tree_offsets[t], X + (ulong)row_idx * (ulong)p.ncol, local_leaf);
  out[(ulong)row_idx * (ulong)p.num_iter + (ulong)t_rel] = uint_to_fp64_bits(local_leaf);
}

kernel void vec_infer_leaf_n16_f32(
    device const float* X [[buffer(0)]],
    device const VecTreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const uint* cat_words [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant VecInferParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  const uint t_rel = gid.x;
  const uint row_idx = gid.y;
  if (t_rel >= p.num_iter || row_idx >= p.N) return;
  const uint t = p.start_iter + t_rel;
  uint local_leaf = 0u;
  (void)eval_vec_tree_n16_f32(nodes + tree_offsets[t], cat_words, X + (ulong)row_idx * (ulong)p.ncol, local_leaf);
  out[(ulong)row_idx * (ulong)p.num_iter + (ulong)t_rel] = uint_to_fp64_bits(local_leaf);
}

kernel void vec_infer_leaf_n16_f64(
    device const uint2* X [[buffer(0)]],
    device const VecTreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const uint* cat_words [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant VecInferParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  const uint t_rel = gid.x;
  const uint row_idx = gid.y;
  if (t_rel >= p.num_iter || row_idx >= p.N) return;
  const uint t = p.start_iter + t_rel;
  uint local_leaf = 0u;
  (void)eval_vec_tree_n16_f64(nodes + tree_offsets[t], cat_words, X + (ulong)row_idx * (ulong)p.ncol, p.zero_lo, p.zero_hi, local_leaf);
  out[(ulong)row_idx * (ulong)p.num_iter + (ulong)t_rel] = uint_to_fp64_bits(local_leaf);
}
)MSL";

class MetalVecPredRuntime {
 public:
  static MetalVecPredRuntime& Instance() {
    static MetalVecPredRuntime inst;
    return inst;
  }

  bool available() const { return available_; }
  id<MTLDevice> device() const { return device_; }
  id<MTLCommandQueue> queue() const { return queue_; }
  size_t page_size() const { return page_size_; }

  id<MTLComputePipelineState> pso_n8_fast() const { return GetPSO(kN8Fast, "vec_infer_n8_fast"); }
  id<MTLComputePipelineState> pso_n16_f32_fast() const { return GetPSO(kN16F32Fast, "vec_infer_n16_f32_fast"); }
  id<MTLComputePipelineState> pso_n16_f64_fast() const { return GetPSO(kN16F64Fast, "vec_infer_n16_f64_fast"); }
  id<MTLComputePipelineState> pso_n8_det() const { return GetPSO(kN8Det, "vec_infer_n8_det"); }
  id<MTLComputePipelineState> pso_n16_f32_det() const { return GetPSO(kN16F32Det, "vec_infer_n16_f32_det"); }
  id<MTLComputePipelineState> pso_n16_f64_det() const { return GetPSO(kN16F64Det, "vec_infer_n16_f64_det"); }
  id<MTLComputePipelineState> pso_n8_fast_shared() const {
    return GetPSO(kN8FastShared, "vec_infer_n8_fast_shared");
  }
  id<MTLComputePipelineState> pso_n16_f32_fast_shared() const {
    return GetPSO(kN16F32FastShared, "vec_infer_n16_f32_fast_shared");
  }
  id<MTLComputePipelineState> pso_n16_f64_fast_shared() const {
    return GetPSO(kN16F64FastShared, "vec_infer_n16_f64_fast_shared");
  }
  id<MTLComputePipelineState> pso_n8_det_shared() const {
    return GetPSO(kN8DetShared, "vec_infer_n8_det_shared");
  }
  id<MTLComputePipelineState> pso_n16_f32_det_shared() const {
    return GetPSO(kN16F32DetShared, "vec_infer_n16_f32_det_shared");
  }
  id<MTLComputePipelineState> pso_n16_f64_det_shared() const {
    return GetPSO(kN16F64DetShared, "vec_infer_n16_f64_det_shared");
  }
  id<MTLComputePipelineState> pso_leaf_n8() const { return GetPSO(kLeafN8, "vec_infer_leaf_n8"); }
  id<MTLComputePipelineState> pso_leaf_n16_f32() const { return GetPSO(kLeafN16F32, "vec_infer_leaf_n16_f32"); }
  id<MTLComputePipelineState> pso_leaf_n16_f64() const { return GetPSO(kLeafN16F64, "vec_infer_leaf_n16_f64"); }

  bool ValidateAllPipelines() const {
    return pso_n8_fast() != nil && pso_n16_f32_fast() != nil && pso_n16_f64_fast() != nil &&
           pso_n8_det() != nil && pso_n16_f32_det() != nil && pso_n16_f64_det() != nil &&
           pso_n8_fast_shared() != nil && pso_n16_f32_fast_shared() != nil &&
           pso_n16_f64_fast_shared() != nil && pso_n8_det_shared() != nil &&
           pso_n16_f32_det_shared() != nil && pso_n16_f64_det_shared() != nil &&
           pso_leaf_n8() != nil && pso_leaf_n16_f32() != nil && pso_leaf_n16_f64() != nil;
  }

 private:
  enum PSOSlot : int {
    kN8Fast = 0,
    kN16F32Fast,
    kN16F64Fast,
    kN8Det,
    kN16F32Det,
    kN16F64Det,
    kN8FastShared,
    kN16F32FastShared,
    kN16F64FastShared,
    kN8DetShared,
    kN16F32DetShared,
    kN16F64DetShared,
    kLeafN8,
    kLeafN16F32,
    kLeafN16F64,
    kNumPSOSlots,
  };

  id<MTLComputePipelineState> GetPSO(int slot, const char* name) const {
    void* const kFailed = reinterpret_cast<void*>(static_cast<uintptr_t>(1));
    void* cached = pso_cache_[slot].load(std::memory_order_acquire);
    if (cached == kFailed) {
      return nil;
    }
    if (cached != nullptr) {
      return (__bridge id<MTLComputePipelineState>)cached;
    }
    try {
      auto& ctx = metal::MetalContext::Instance();
      void* ptr = ctx.GetOrCreatePipeline(kMetalVecPredLibKey, kMetalVecPredictShaders, name);
      pso_cache_[slot].store(ptr, std::memory_order_release);
      return (__bridge id<MTLComputePipelineState>)ptr;
    } catch (const std::exception& ex) {
      Log::Warning("MetalVectorPredictor: pipeline '%s' failed: %s", name, ex.what());
      pso_cache_[slot].store(kFailed, std::memory_order_release);
      return nil;
    }
  }

  MetalVecPredRuntime() {
    for (auto& slot : pso_cache_) {
      slot.store(nullptr, std::memory_order_relaxed);
    }
    const long ps = sysconf(_SC_PAGESIZE);
    page_size_ = (ps > 0) ? static_cast<size_t>(ps) : 16384u;
    @autoreleasepool {
      auto& ctx = metal::MetalContext::Instance();
      if (!ctx.IsAvailable()) {
        return;
      }
      device_ = (__bridge id<MTLDevice>)ctx.device();
      queue_ = (__bridge id<MTLCommandQueue>)ctx.command_queue();
      available_ = (device_ != nil && queue_ != nil);
    }
  }

  bool available_ = false;
  size_t page_size_ = 16384u;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  mutable std::atomic<void*> pso_cache_[kNumPSOSlots];
};

void ConvertOnHost(const GBDT* gbdt, const Boosting::PredictRange& range, double* out,
                   int32_t nrow, int num_output) {
  const int n_threads = OMP_NUM_THREADS();
  if (n_threads > 1 && nrow >= 4096) {
    OMP_INIT_EX();
#pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int32_t r = 0; r < nrow; ++r) {
      OMP_LOOP_EX_BEGIN();
      gbdt->ConvertRawToPrediction(out + static_cast<size_t>(r) * num_output, range);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  } else {
    for (int32_t r = 0; r < nrow; ++r) {
      gbdt->ConvertRawToPrediction(out + static_cast<size_t>(r) * num_output, range);
    }
  }
}

void PredictOnCPU(const GBDT* gbdt, const void* data, int data_type, int32_t nrow, int32_t ncol,
                  int predict_type, const Boosting::PredictRange& range,
                  const Boosting::TreeRangeView& view, double* out_result,
                  bool allow_omp = true) {
  const int num_feature = std::max(0, view.num_feature);
  const int total_trees = range.num_iteration;
  const int num_out = (predict_type == C_API_PREDICT_LEAF_INDEX) ? total_trees : view.num_output;
  const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
  const bool is_raw = (predict_type == C_API_PREDICT_RAW_SCORE);
  const bool need_sanitize = !is_leaf && gbdt->NeedsZeroThresholdSanitize();
  const bool direct_f64 = (data_type == C_API_DTYPE_FLOAT64 && ncol >= num_feature && !need_sanitize);
  const int copy_cols = std::min(ncol, num_feature);

  constexpr int32_t kBlock = 64;
  const int64_t nblocks = (static_cast<int64_t>(nrow) + kBlock - 1) / kBlock;
  const int n_threads = (allow_omp && OMP_NUM_THREADS() > 1 &&
                         static_cast<int64_t>(nrow) * std::max(1, total_trees) >= 4096)
                            ? OMP_NUM_THREADS()
                            : 1;

  auto run_blk = [&](int64_t b, std::vector<double>* stage) {
    const int32_t r0 = static_cast<int32_t>(b * kBlock);
    const int32_t nr = std::min<int32_t>(kBlock, nrow - r0);
    const double* row_ptrs[kBlock];
    if (direct_f64) {
      const double* base = reinterpret_cast<const double*>(data);
      for (int32_t r = 0; r < nr; ++r) {
        row_ptrs[r] = base + static_cast<size_t>(r0 + r) * ncol;
      }
    } else {
      const size_t stride = static_cast<size_t>(std::max(1, num_feature));
      if (stage->size() < static_cast<size_t>(nr) * stride) {
        stage->assign(static_cast<size_t>(nr) * stride, 0.0);
      }
      for (int32_t r = 0; r < nr; ++r) {
        double* dst = stage->data() + static_cast<size_t>(r) * stride;
        if (data_type == C_API_DTYPE_FLOAT32) {
          const float* src = reinterpret_cast<const float*>(data) + static_cast<size_t>(r0 + r) * ncol;
          for (int c = 0; c < copy_cols; ++c) {
            double v = static_cast<double>(src[c]);
            if (need_sanitize && !(std::fabs(v) > kZeroThreshold || std::isnan(v))) {
              v = 0.0;
            }
            dst[c] = v;
          }
        } else {
          const double* src = reinterpret_cast<const double*>(data) + static_cast<size_t>(r0 + r) * ncol;
          for (int c = 0; c < copy_cols; ++c) {
            double v = src[c];
            if (need_sanitize && !(std::fabs(v) > kZeroThreshold || std::isnan(v))) {
              v = 0.0;
            }
            dst[c] = v;
          }
        }
        for (int c = copy_cols; c < num_feature; ++c) {
          dst[c] = 0.0;
        }
        row_ptrs[r] = dst;
      }
    }
    double* out_blk = out_result + static_cast<size_t>(r0) * num_out;
    if (is_leaf) {
      gbdt->PredictLeafIndexBatchInRange(row_ptrs, nr, out_blk, range);
    } else {
      gbdt->PredictDenseBatchInRange(row_ptrs, nr, out_blk, is_raw, nullptr, range);
    }
  };

  if (n_threads <= 1 || nblocks <= 1) {
    std::vector<double> stage;
    for (int64_t b = 0; b < nblocks; ++b) {
      run_blk(b, &stage);
    }
  } else {
    OMP_INIT_EX();
#pragma omp parallel num_threads(n_threads)
    {
      std::vector<double> stage;
#pragma omp for schedule(static)
      for (int64_t b = 0; b < nblocks; ++b) {
        OMP_LOOP_EX_BEGIN();
        run_blk(b, &stage);
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  }
}

}  // namespace

struct MetalVectorPredictor::Impl {
  explicit Impl(const GBDT* gbdt) : gbdt_(gbdt) {}

  bool EnsureForestCommon() {
    if (gbdt_ == nullptr || gbdt_->IsLinear() || gbdt_->LeafValueDim() <= 1) {
      return false;
    }
    const int total_iters = gbdt_->GetCurrentIteration();
    if (total_iters <= 0) {
      return false;
    }
    Boosting::PredictRange all_range;
    all_range.start_iteration = 0;
    all_range.num_iteration = total_iters;
    const Boosting::TreeRangeView view = gbdt_->TreesInRange(all_range);
    if (!view.vector_leaf || view.num_tree_per_iteration != 1) {
      return false;
    }
    if (packed_common_valid_ && view.trees == packed_trees_) {
      return topology_safe_;
    }

    buf_nodes8_ = nil;
    buf_nodes16_f32_ = nil;
    buf_nodes16_f64_ = nil;
    buf_tree_offsets_ = nil;
    buf_leaf_dd_ = nil;
    buf_leaf_f64_ = nil;
    buf_cat_words_ = nil;
    leaf_dd_checked_ = false;
    leaf_dd_safe_ = false;
    leaf_f64_checked_ = false;
    leaf_f64_safe_ = false;

    packed_trees_ = view.trees;
    leaf_dim_ = gbdt_->LeafValueDim();
    num_feature_ = view.num_feature;
    can_use_n8_ = (num_feature_ <= 16384);
    topology_safe_ = true;
    total_slots_ = 0;
    total_leaves_ = 0;

    using P = TreeDevicePacker;
    std::vector<uint32_t> tree_offsets;
    tree_offsets.reserve(view.trees.size());

    int64_t leaf_total = 0;
    for (const Tree* tree : view.trees) {
      if (tree == nullptr || P::IsLinear(*tree) || P::LeafDim(*tree) != leaf_dim_ || P::NumOblique(*tree) > 0) {
        topology_safe_ = false;
        packed_common_valid_ = true;
        return false;
      }
      const int n_leaves = P::NumLeaves(*tree);
      if (n_leaves <= 0 || leaf_total + n_leaves > std::numeric_limits<int32_t>::max()) {
        topology_safe_ = false;
        packed_common_valid_ = true;
        return false;
      }
      const uint32_t tree_slots = (n_leaves == 1) ? 1u : static_cast<uint32_t>(2 * n_leaves - 1);
      if (total_slots_ + tree_slots > std::numeric_limits<uint32_t>::max()) {
        topology_safe_ = false;
        packed_common_valid_ = true;
        return false;
      }
      tree_offsets.push_back(total_slots_);
      total_slots_ += tree_slots;
      leaf_total += n_leaves;

      if (can_use_n8_) {
        if (P::NumCat(*tree) > 0 || n_leaves > 32768) {
          can_use_n8_ = false;
        } else if (n_leaves > 1) {
          const auto& feat = P::SplitFeature(*tree);
          const auto& thr = P::Threshold(*tree);
          const auto& dec = P::DecisionType(*tree);
          for (int i = 0; i < n_leaves - 1; ++i) {
            if (feat[i] < 0 || feat[i] >= 16384 || std::isnan(thr[i])) {
              can_use_n8_ = false;
              break;
            }
            const int8_t mtype = Tree::GetMissingType(dec[i]);
            if (mtype == MissingType::Zero && std::fabs(thr[i]) > kZeroThreshold) {
              const bool def_left = Tree::GetDecisionType(dec[i], kDefaultLeftMask);
              if (!((def_left && thr[i] >= kZeroThreshold) || (!def_left && thr[i] < -kZeroThreshold))) {
                can_use_n8_ = false;
                break;
              }
            }
          }
        }
      }
    }

    total_leaves_ = leaf_total;
    id<MTLDevice> dev = MetalVecPredRuntime::Instance().device();
    buf_tree_offsets_ = [dev newBufferWithBytes:tree_offsets.data()
                                         length:tree_offsets.size() * sizeof(uint32_t)
                                        options:MTLResourceStorageModeShared];
    if (buf_tree_offsets_ == nil) {
      topology_safe_ = false;
      packed_common_valid_ = true;
      return false;
    }
    packed_common_valid_ = true;
    return true;
  }

  bool EnsureLeafDD() {
    if (leaf_dd_checked_) {
      return leaf_dd_safe_ && buf_leaf_dd_ != nil;
    }
    leaf_dd_checked_ = true;
    leaf_dd_safe_ = false;
    using P = TreeDevicePacker;
    std::vector<VecFloat2> leaf_dd;
    leaf_dd.reserve(static_cast<size_t>(total_leaves_) * static_cast<size_t>(leaf_dim_));
    for (const Tree* tree : packed_trees_) {
      const int n_leaves = P::NumLeaves(*tree);
      for (int l = 0; l < n_leaves; ++l) {
        for (int d = 0; d < leaf_dim_; ++d) {
          const double lv = P::LeafValue(*tree, l, d);
          if (!std::isfinite(lv) || std::fabs(lv) > 1e34) {
            return false;
          }
          leaf_dd.push_back(SplitDouble(lv));
        }
      }
    }
    id<MTLDevice> dev = MetalVecPredRuntime::Instance().device();
    buf_leaf_dd_ = [dev newBufferWithBytes:leaf_dd.data()
                                    length:leaf_dd.size() * sizeof(VecFloat2)
                                   options:MTLResourceStorageModeShared];
    leaf_dd_safe_ = (buf_leaf_dd_ != nil);
    return leaf_dd_safe_;
  }

  bool EnsureLeafF64() {
    if (leaf_f64_checked_) {
      return leaf_f64_safe_ && buf_leaf_f64_ != nil;
    }
    leaf_f64_checked_ = true;
    leaf_f64_safe_ = false;
    using P = TreeDevicePacker;
    std::vector<uint64_t> leaf_f64;
    leaf_f64.reserve(static_cast<size_t>(total_leaves_) * static_cast<size_t>(leaf_dim_));
    for (const Tree* tree : packed_trees_) {
      const int n_leaves = P::NumLeaves(*tree);
      for (int l = 0; l < n_leaves; ++l) {
        for (int d = 0; d < leaf_dim_; ++d) {
          const double lv = P::LeafValue(*tree, l, d);
          if (!std::isfinite(lv)) {
            return false;
          }
          uint64_t lv_bits = 0;
          std::memcpy(&lv_bits, &lv, sizeof(lv_bits));
          leaf_f64.push_back(lv_bits);
        }
      }
    }
    id<MTLDevice> dev = MetalVecPredRuntime::Instance().device();
    buf_leaf_f64_ = [dev newBufferWithBytes:leaf_f64.data()
                                     length:leaf_f64.size() * sizeof(uint64_t)
                                    options:MTLResourceStorageModeShared];
    leaf_f64_safe_ = (buf_leaf_f64_ != nil);
    return leaf_f64_safe_;
  }

  bool EnsureNodes8() {
    if (buf_nodes8_ != nil) {
      return true;
    }
    using P = TreeDevicePacker;
    std::vector<VecTreeNode8> nodes(static_cast<size_t>(total_slots_));
    std::vector<int> queue;
    size_t slot_cursor = 0;
    uint32_t leaf_base = 0;

    for (const Tree* tree : packed_trees_) {
      const Tree& t = *tree;
      const int n_leaves = P::NumLeaves(t);
      if (n_leaves == 1) {
        VecTreeNode8& node = nodes[slot_cursor++];
        node.left = 0;
        node.feat_flag = 0x8000u;
        node.val = BitsToFloat(leaf_base);
        leaf_base += 1u;
        continue;
      }
      const auto& feature = P::SplitFeature(t);
      const auto& threshold = P::Threshold(t);
      const auto& decision = P::DecisionType(t);
      const auto& left = P::LeftChild(t);
      const auto& right = P::RightChild(t);

      queue.assign(1, 0);
      for (size_t head = 0; head < queue.size(); ++head) {
        const int cur = queue[head];
        VecTreeNode8& dst = nodes[slot_cursor + head];
        if (cur < 0) {
          const uint32_t local_leaf = static_cast<uint32_t>(~cur);
          dst.left = static_cast<uint16_t>(local_leaf);
          dst.feat_flag = 0x8000u;
          dst.val = BitsToFloat(leaf_base + local_leaf);
        } else {
          const uint32_t child_left = static_cast<uint32_t>(queue.size());
          queue.push_back(left[cur]);
          queue.push_back(right[cur]);

          const int8_t mtype = Tree::GetMissingType(decision[cur]);
          const bool raw_def_left = Tree::GetDecisionType(decision[cur], kDefaultLeftMask);
          const double thr = threshold[cur];
          float folded_thr = 0.0f;
          uint32_t folded_mtype = 0u;
          bool folded_def_left = false;
          FoldNumericalThresholdF32(thr, mtype, raw_def_left, &folded_thr, &folded_mtype, &folded_def_left);
          const bool nan_goes_left =
              (folded_mtype == static_cast<uint32_t>(MissingType::None)) ? (0.0 <= thr) : folded_def_left;

          dst.left = static_cast<uint16_t>(child_left);
          dst.feat_flag = static_cast<uint16_t>(feature[cur]) | (nan_goes_left ? 0x4000u : 0u);
          dst.val = folded_thr;
        }
      }
      slot_cursor += queue.size();
      leaf_base += static_cast<uint32_t>(n_leaves);
    }

    id<MTLDevice> dev = MetalVecPredRuntime::Instance().device();
    buf_nodes8_ = [dev newBufferWithBytes:nodes.data()
                                   length:nodes.size() * sizeof(VecTreeNode8)
                                  options:MTLResourceStorageModeShared];
    return buf_nodes8_ != nil;
  }

  bool EnsureNodes16(bool is_f64) {
    __strong id<MTLBuffer>& target = is_f64 ? buf_nodes16_f64_ : buf_nodes16_f32_;
    if (target != nil) {
      return true;
    }
    using P = TreeDevicePacker;
    std::vector<VecTreeNode16> nodes(static_cast<size_t>(total_slots_));
    std::vector<uint32_t> cat_words;
    const bool build_cat = (buf_cat_words_ == nil);
    std::vector<int> queue;
    size_t slot_cursor = 0;
    uint32_t leaf_base = 0;

    for (const Tree* tree : packed_trees_) {
      const Tree& t = *tree;
      const int n_leaves = P::NumLeaves(t);
      if (n_leaves == 1) {
        VecTreeNode16& node = nodes[slot_cursor++];
        node.left = 0u;
        node.feat_flags = kVN16FlagLeaf;
        node.val_lo = leaf_base;
        node.val_hi = 0u;
        leaf_base += 1u;
        continue;
      }
      const auto& feature = P::SplitFeature(t);
      const auto& threshold = P::Threshold(t);
      const auto& decision = P::DecisionType(t);
      const auto& left = P::LeftChild(t);
      const auto& right = P::RightChild(t);
      const bool tree_has_cat = P::NumCat(t) > 0;
      const auto& boundaries = P::CatBoundaries(t);
      const auto& bits = P::CatThreshold(t);

      queue.assign(1, 0);
      for (size_t head = 0; head < queue.size(); ++head) {
        const int cur = queue[head];
        VecTreeNode16& dst = nodes[slot_cursor + head];
        if (cur < 0) {
          const uint32_t local_leaf = static_cast<uint32_t>(~cur);
          dst.left = local_leaf;
          dst.feat_flags = kVN16FlagLeaf;
          dst.val_lo = leaf_base + local_leaf;
          dst.val_hi = 0u;
        } else {
          const uint32_t child_left = static_cast<uint32_t>(queue.size());
          queue.push_back(left[cur]);
          queue.push_back(right[cur]);

          if (feature[cur] < 0 || static_cast<uint32_t>(feature[cur]) > kVN16FeatMask) {
            return false;
          }
          dst.left = child_left;
          uint32_t ff = static_cast<uint32_t>(feature[cur]);

          if (tree_has_cat && (decision[cur] & kCategoricalMask)) {
            ff |= kVN16FlagCat;
            const int cat_idx = static_cast<int>(threshold[cur]);
            const uint32_t w_begin_raw = static_cast<uint32_t>(boundaries[cat_idx]);
            const uint32_t w_end_raw = static_cast<uint32_t>(boundaries[cat_idx + 1]);
            uint32_t w_count = w_end_raw - w_begin_raw;
            while (w_count > 0 && bits[w_begin_raw + w_count - 1u] == 0u) {
              --w_count;
            }
            const uint32_t w_begin = static_cast<uint32_t>(cat_words.size());
            if (w_count > 0) {
              cat_words.insert(cat_words.end(), bits.data() + w_begin_raw, bits.data() + w_begin_raw + w_count);
            }
            dst.val_lo = w_begin;
            dst.val_hi = w_count;
          } else {
            const int8_t raw_mtype = Tree::GetMissingType(decision[cur]);
            const bool raw_def_left = Tree::GetDecisionType(decision[cur], kDefaultLeftMask);
            const double thr = threshold[cur];
            if (std::isnan(thr)) {
              ff |= (static_cast<uint32_t>(raw_mtype) << kVN16MissingShift);
              if (raw_def_left) {
                ff |= kVN16FlagDefaultLeft;
              }
              ff |= kVN16FlagThrNaN;
              dst.val_lo = 0u;
              dst.val_hi = 0u;
            } else if (is_f64) {
              double folded_thr = thr;
              uint32_t folded_mtype = static_cast<uint32_t>(raw_mtype);
              bool folded_def_left = raw_def_left;
              FoldNumericalThresholdF64(thr, raw_mtype, raw_def_left, &folded_thr, &folded_mtype, &folded_def_left);
              ff |= (folded_mtype << kVN16MissingShift);
              if (folded_def_left) {
                ff |= kVN16FlagDefaultLeft;
              }
              const uint64_t ord = DoubleToOrderedInt(folded_thr);
              dst.val_lo = static_cast<uint32_t>(ord & 0xFFFFFFFFULL);
              dst.val_hi = static_cast<uint32_t>(ord >> 32);
            } else {
              float folded_thr = 0.0f;
              uint32_t folded_mtype = static_cast<uint32_t>(raw_mtype);
              bool folded_def_left = raw_def_left;
              FoldNumericalThresholdF32(thr, raw_mtype, raw_def_left, &folded_thr, &folded_mtype, &folded_def_left);
              ff |= (folded_mtype << kVN16MissingShift);
              if (folded_def_left) {
                ff |= kVN16FlagDefaultLeft;
              }
              dst.val_lo = FloatToBits(folded_thr);
              dst.val_hi = 0u;
            }
          }
          dst.feat_flags = ff;
        }
      }
      slot_cursor += queue.size();
      leaf_base += static_cast<uint32_t>(n_leaves);
    }

    id<MTLDevice> dev = MetalVecPredRuntime::Instance().device();
    target = [dev newBufferWithBytes:nodes.data()
                              length:nodes.size() * sizeof(VecTreeNode16)
                             options:MTLResourceStorageModeShared];
    if (build_cat) {
      if (cat_words.empty()) {
        uint32_t dummy = 0u;
        buf_cat_words_ = [dev newBufferWithBytes:&dummy
                                          length:sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
      } else {
        buf_cat_words_ = [dev newBufferWithBytes:cat_words.data()
                                          length:cat_words.size() * sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
      }
    }
    if (target == nil || buf_cat_words_ == nil) {
      target = nil;
      return false;
    }
    return true;
  }

  id<MTLBuffer> EnsureStaging(__strong id<MTLBuffer>& buf, size_t& cap, size_t need_bytes) {
    if (buf == nil || cap < need_bytes) {
      id<MTLDevice> dev = MetalVecPredRuntime::Instance().device();
      size_t alloc_bytes = std::max(need_bytes, static_cast<size_t>(4096));
      buf = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
      cap = (buf != nil) ? alloc_bytes : 0u;
    }
    return buf;
  }

  bool CanPredict(int predict_type, int num_iteration) const {
    (void)num_iteration;
    if (!MetalVecPredRuntime::Instance().available()) {
      return false;
    }
    if (gbdt_ == nullptr || gbdt_->IsLinear() || gbdt_->LeafValueDim() <= 1) {
      return false;
    }
    return predict_type == C_API_PREDICT_NORMAL ||
           predict_type == C_API_PREDICT_RAW_SCORE ||
           predict_type == C_API_PREDICT_LEAF_INDEX;
  }

  void Predict(const void* data, int data_type, int32_t nrow, int32_t ncol,
               int predict_type, int start_iteration, int num_iteration,
               bool deterministic, double* out_result,
               MetalPredictStats* out_stats = nullptr) {
    auto record_fallback = [&](int64_t rows, const char* reason) {
      if (out_stats != nullptr) {
        out_stats->cpu_rows += rows;
        if (out_stats->fallback_reason.empty() && reason != nullptr) {
          out_stats->fallback_reason = reason;
        }
      }
    };
    if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
      Log::Fatal("MetalVectorPredictor: data_type must be float32 or float64 (got %d)", data_type);
    }
    if (predict_type != C_API_PREDICT_NORMAL &&
        predict_type != C_API_PREDICT_RAW_SCORE &&
        predict_type != C_API_PREDICT_LEAF_INDEX) {
      Log::Fatal("MetalVectorPredictor: unsupported predict_type %d", predict_type);
    }
    if (nrow <= 0) {
      return;
    }
    if (ncol < 0) {
      Log::Fatal("MetalVectorPredictor: negative ncol (%d)", ncol);
    }
    if (gbdt_ == nullptr) {
      Log::Fatal("MetalVectorPredictor: null GBDT");
    }

    const Boosting::PredictRange range = gbdt_->ResolvePredictRange(start_iteration, num_iteration, false);
    const Boosting::TreeRangeView view = gbdt_->RangeShape(range);
    const int D = gbdt_->LeafValueDim();
    const int total_range_trees = range.num_iteration;
    const int num_out = (predict_type == C_API_PREDICT_LEAF_INDEX) ? total_range_trees : view.num_output;

    if (num_out > 0 && out_result == nullptr) {
      Log::Fatal("MetalVectorPredictor: out_result cannot be null");
    }
    if (ncol > 0 && data == nullptr) {
      Log::Fatal("MetalVectorPredictor: data cannot be null");
    }
    if (range.num_iteration <= 0) {
      if (predict_type != C_API_PREDICT_LEAF_INDEX && num_out > 0) {
        std::memset(out_result, 0, static_cast<size_t>(nrow) * num_out * sizeof(double));
        if (predict_type == C_API_PREDICT_NORMAL && gbdt_->HasOutputConversion()) {
          ConvertOnHost(gbdt_, range, out_result, nrow, num_out);
        }
      }
      record_fallback(nrow, "zero_iterations");
      return;
    }

    if (!MetalVecPredRuntime::Instance().available() ||
        !view.vector_leaf || gbdt_->IsLinear() || D <= 1 ||
        ncol < view.num_feature) {
      const char* reason = !MetalVecPredRuntime::Instance().available()
                               ? "metal_unavailable"
                               : (ncol < view.num_feature ? "ncol_less_than_num_feature" : "unsupported_vector_model");
      Log::Warning("MetalVectorPredictor: falling back to CPU (%s).", reason);
      PredictOnCPU(gbdt_, data, data_type, nrow, ncol, predict_type, range, view, out_result);
      record_fallback(nrow, reason);
      return;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!EnsureForestCommon()) {
      Log::Warning("MetalVectorPredictor: falling back to CPU (topology_pack_failed).");
      PredictOnCPU(gbdt_, data, data_type, nrow, ncol, predict_type, range, view, out_result);
      record_fallback(nrow, "topology_pack_failed");
      return;
    }

    const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
    const bool is_f64 = (data_type == C_API_DTYPE_FLOAT64);
    const bool use_n8 = (!is_f64 && can_use_n8_);
    if (!is_leaf) {
      const bool leaf_ok = deterministic ? EnsureLeafF64() : EnsureLeafDD();
      if (!leaf_ok) {
        const char* reason = deterministic ? "leaf_f64_pack_failed" : "leaf_dd_pack_failed";
        Log::Warning("MetalVectorPredictor: falling back to CPU (%s).", reason);
        PredictOnCPU(gbdt_, data, data_type, nrow, ncol, predict_type, range, view, out_result);
        record_fallback(nrow, reason);
        return;
      }
    }
    if (use_n8) {
      if (!EnsureNodes8()) {
        Log::Warning("MetalVectorPredictor: falling back to CPU (nodes8_pack_failed).");
        PredictOnCPU(gbdt_, data, data_type, nrow, ncol, predict_type, range, view, out_result);
        record_fallback(nrow, "nodes8_pack_failed");
        return;
      }
    } else {
      if (!EnsureNodes16(is_f64)) {
        Log::Warning("MetalVectorPredictor: falling back to CPU (nodes16_pack_failed).");
        PredictOnCPU(gbdt_, data, data_type, nrow, ncol, predict_type, range, view, out_result);
        record_fallback(nrow, "nodes16_pack_failed");
        return;
      }
    }

    uint32_t gpu_conv_kind = 0u;
    uint32_t gpu_use_avg = 0u;
    VecFloat2 avg_inv_dd{1.0f, 0.0f};
    VecFloat2 param_dd{1.0f, 0.0f};
    bool need_host_convert = false;
    if (predict_type == C_API_PREDICT_NORMAL) {
      const Boosting::OutputConversion conv = gbdt_->DescribeOutputConversion(range);
      if (!conv.is_noop()) {
        const bool can_fuse_gpu =
            !deterministic &&
            (conv.kind == Boosting::OutputConversion::kNone ||
             conv.kind == Boosting::OutputConversion::kSigmoid ||
             conv.kind == Boosting::OutputConversion::kExp ||
             conv.kind == Boosting::OutputConversion::kRegSqrt);
        if (can_fuse_gpu) {
          gpu_conv_kind = static_cast<uint32_t>(conv.kind);
          if (conv.average_divisor > 1) {
            gpu_use_avg = 1u;
            avg_inv_dd = SplitDouble(1.0 / static_cast<double>(conv.average_divisor));
          }
          param_dd = SplitDouble(conv.param);
        } else {
          need_host_convert = true;
        }
      }
    }

    int32_t gpu_rows = nrow;
    @autoreleasepool {
      MetalVecPredRuntime& rt = MetalVecPredRuntime::Instance();
      id<MTLDevice> dev = rt.device();
      id<MTLCommandQueue> queue = rt.queue();
      const size_t page_size = rt.page_size();
      const size_t elem_in = is_f64 ? sizeof(double) : sizeof(float);
      const size_t row_in_bytes = static_cast<size_t>(ncol) * elem_in;
      const size_t row_out_bytes = static_cast<size_t>(num_out) * sizeof(double);
      const size_t total_in_bytes = static_cast<size_t>(nrow) * row_in_bytes;
      const size_t total_out_bytes = static_cast<size_t>(nrow) * row_out_bytes;

      id<MTLBuffer> nocopy_in = nil;
      if (total_in_bytes >= page_size &&
          ((total_in_bytes >= (size_t(4) << 20)) || ((total_in_bytes % page_size) == 0)) &&
          (reinterpret_cast<uintptr_t>(data) % page_size) == 0) {
        const size_t aligned_in_bytes = (total_in_bytes / page_size) * page_size;
        const int32_t prefix_rows = static_cast<int32_t>(aligned_in_bytes / row_in_bytes);
        if (aligned_in_bytes == total_in_bytes || prefix_rows >= 4096) {
          nocopy_in = [dev newBufferWithBytesNoCopy:const_cast<void*>(data)
                                             length:aligned_in_bytes
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
          if (nocopy_in != nil) {
            gpu_rows = prefix_rows;
          }
        }
      }

      id<MTLBuffer> nocopy_out = nil;
      if (total_out_bytes >= page_size &&
          ((total_out_bytes >= (size_t(4) << 20)) || ((total_out_bytes % page_size) == 0)) &&
          (reinterpret_cast<uintptr_t>(out_result) % page_size) == 0) {
        const size_t gpu_out_bytes = static_cast<size_t>(gpu_rows) * row_out_bytes;
        const size_t aligned_out_bytes = (gpu_out_bytes / page_size) * page_size;
        const int32_t prefix_out_rows = static_cast<int32_t>(aligned_out_bytes / row_out_bytes);
        if (aligned_out_bytes >= page_size && prefix_out_rows >= 4096) {
          nocopy_out = [dev newBufferWithBytesNoCopy:out_result
                                              length:aligned_out_bytes
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
          if (nocopy_out != nil) {
            gpu_rows = std::min(gpu_rows, prefix_out_rows);
          }
        }
      }

      const size_t max_chunk_bytes = size_t(128) << 20;
      int32_t chunk_rows = gpu_rows;
      if (nocopy_in == nil || nocopy_out == nil) {
        const size_t staged_row_bytes =
            (nocopy_in == nil ? row_in_bytes : 0u) + (nocopy_out == nil ? row_out_bytes : 0u);
        if (staged_row_bytes > 0 && static_cast<size_t>(gpu_rows) * staged_row_bytes > max_chunk_bytes) {
          chunk_rows = std::max<int32_t>(1, static_cast<int32_t>(max_chunk_bytes / staged_row_bytes));
        }
      }

      uint64_t zero_bits = 0;
      std::memcpy(&zero_bits, &kZeroThreshold, sizeof(zero_bits));
      const uint32_t zero_lo = static_cast<uint32_t>(zero_bits & 0xFFFFFFFFULL);
      const uint32_t zero_hi = static_cast<uint32_t>(zero_bits >> 32);
      const uint32_t d_tiles = static_cast<uint32_t>((D + 7) / 8);
      const bool use_shared_tiles =
          !is_leaf && d_tiles > 1u &&
          (!deterministic || (d_tiles & (d_tiles - 1u)) == 0u || d_tiles >= 8u);
      uint32_t group_sz = 1u;
      if (use_shared_tiles) {
        group_sz = 2u;
        while (group_sz < d_tiles && group_sz < 32u) {
          group_sz <<= 1;
        }
      }
      const uint32_t super_tiles = use_shared_tiles ? ((d_tiles + group_sz - 1u) / group_sz) : 1u;
      const int32_t tail_rows = nrow - gpu_rows;
      bool tail_computed = false;

      for (int32_t r0 = 0; r0 < gpu_rows; r0 += chunk_rows) {
        const int32_t nr = std::min(chunk_rows, gpu_rows - r0);
        const size_t chunk_in_bytes = static_cast<size_t>(nr) * row_in_bytes;
        const size_t chunk_out_bytes = static_cast<size_t>(nr) * row_out_bytes;

        id<MTLBuffer> buf_in = nocopy_in;
        size_t in_offset = static_cast<size_t>(r0) * row_in_bytes;
        if (buf_in == nil) {
          if (chunk_in_bytes == 0) {
            buf_in = EnsureStaging(in_staging_, in_staging_bytes_, 64u);
          } else {
            buf_in = EnsureStaging(in_staging_, in_staging_bytes_, chunk_in_bytes);
            if (buf_in == nil) {
              Log::Fatal("MetalVectorPredictor: failed to allocate %zu-byte input staging buffer", chunk_in_bytes);
            }
            FastParallelMemcpy([buf_in contents],
                               static_cast<const uint8_t*>(data) + static_cast<size_t>(r0) * row_in_bytes,
                               chunk_in_bytes);
          }
          in_offset = 0u;
        }

        id<MTLBuffer> buf_out = nocopy_out;
        size_t out_offset = static_cast<size_t>(r0) * row_out_bytes;
        if (buf_out == nil) {
          buf_out = EnsureStaging(out_staging_, out_staging_bytes_, chunk_out_bytes);
          if (buf_out == nil) {
            Log::Fatal("MetalVectorPredictor: failed to allocate %zu-byte output staging buffer", chunk_out_bytes);
          }
          out_offset = 0u;
        }

        VecInferParams params{};
        params.N = static_cast<uint32_t>(nr);
        params.D = static_cast<uint32_t>(D);
        params.ncol = static_cast<uint32_t>(ncol);
        params.start_iter = static_cast<uint32_t>(range.start_iteration);
        params.num_iter = static_cast<uint32_t>(range.num_iteration);
        params.d_tiles = d_tiles;
        params.zero_lo = zero_lo;
        params.zero_hi = zero_hi;
        params.conv_kind = gpu_conv_kind;
        params.use_avg = gpu_use_avg;
        params.avg_inv_hi = avg_inv_dd.x;
        params.avg_inv_lo = avg_inv_dd.y;
        params.param_hi = param_dd.x;
        params.param_lo = param_dd.y;
        params.group_sz = group_sz;
        params.super_tiles = super_tiles;

        id<MTLComputePipelineState> pso = nil;
        if (is_leaf) {
          pso = use_n8 ? rt.pso_leaf_n8() : (is_f64 ? rt.pso_leaf_n16_f64() : rt.pso_leaf_n16_f32());
        } else if (use_shared_tiles) {
          if (deterministic) {
            pso = use_n8 ? rt.pso_n8_det_shared()
                         : (is_f64 ? rt.pso_n16_f64_det_shared() : rt.pso_n16_f32_det_shared());
          } else {
            pso = use_n8 ? rt.pso_n8_fast_shared()
                         : (is_f64 ? rt.pso_n16_f64_fast_shared() : rt.pso_n16_f32_fast_shared());
          }
        } else if (deterministic) {
          pso = use_n8 ? rt.pso_n8_det() : (is_f64 ? rt.pso_n16_f64_det() : rt.pso_n16_f32_det());
        } else {
          pso = use_n8 ? rt.pso_n8_fast() : (is_f64 ? rt.pso_n16_f64_fast() : rt.pso_n16_f32_fast());
        }

        id<MTLCommandBuffer> cb = (pso != nil) ? [queue commandBuffer] : nil;
        id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
        if (pso == nil || cb == nil || enc == nil) {
          PredictOnCPU(gbdt_,
                       static_cast<const uint8_t*>(data) + static_cast<size_t>(r0) * row_in_bytes,
                       data_type, nr, ncol,
                       need_host_convert ? C_API_PREDICT_RAW_SCORE : predict_type, range, view,
                       out_result + static_cast<size_t>(r0) * num_out);
          record_fallback(nr, "metal_pipeline_unavailable");
          continue;
        }
        struct ScopedComputeEncoder {
          id<MTLComputeCommandEncoder> e;
          ~ScopedComputeEncoder() {
            if (e != nil) {
              [e endEncoding];
            }
          }
          void end() {
            if (e != nil) {
              [e endEncoding];
              e = nil;
            }
          }
        } enc_guard{enc};

        if (is_leaf) {
          [enc setComputePipelineState:pso];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          if (use_n8) {
            [enc setBuffer:buf_nodes8_ offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_out offset:out_offset atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
          } else {
            [enc setBuffer:(is_f64 ? buf_nodes16_f64_ : buf_nodes16_f32_) offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_cat_words_ offset:0 atIndex:3];
            [enc setBuffer:buf_out offset:out_offset atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
          }
          uint32_t tx = 1u;
          while (tx < 32u && tx < static_cast<uint32_t>(total_range_trees)) {
            tx <<= 1;
          }
          const uint32_t ty = 256u / tx;
          const uint32_t gx = (static_cast<uint32_t>(total_range_trees) + tx - 1u) / tx;
          const uint32_t gy = (static_cast<uint32_t>(nr) + ty - 1u) / ty;
          [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
              threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
        } else {
          [enc setComputePipelineState:pso];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          if (use_n8) {
            [enc setBuffer:buf_nodes8_ offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:(deterministic ? buf_leaf_f64_ : buf_leaf_dd_) offset:0 atIndex:3];
            [enc setBuffer:buf_out offset:out_offset atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
          } else {
            [enc setBuffer:(is_f64 ? buf_nodes16_f64_ : buf_nodes16_f32_) offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:(deterministic ? buf_leaf_f64_ : buf_leaf_dd_) offset:0 atIndex:3];
            [enc setBuffer:buf_cat_words_ offset:0 atIndex:4];
            [enc setBuffer:buf_out offset:out_offset atIndex:5];
            [enc setBytes:&params length:sizeof(params) atIndex:6];
          }
          const uint64_t total_threads =
              use_shared_tiles
                  ? (static_cast<uint64_t>(nr) * static_cast<uint64_t>(super_tiles) *
                     static_cast<uint64_t>(group_sz))
                  : (static_cast<uint64_t>(nr) * static_cast<uint64_t>(d_tiles));
          const NSUInteger ntg = static_cast<NSUInteger>((total_threads + 255ull) / 256ull);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        enc_guard.end();
        [cb commit];

        if (!tail_computed && tail_rows > 0) {
          tail_computed = true;
          PredictOnCPU(gbdt_,
                       static_cast<const uint8_t*>(data) + static_cast<size_t>(gpu_rows) * row_in_bytes,
                       data_type, tail_rows, ncol, predict_type, range, view,
                       out_result + static_cast<size_t>(gpu_rows) * num_out,
                       /*allow_omp=*/false);
          record_fallback(tail_rows, "nocopy_page_tail");
        }

        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
          NSError* cberr = [cb error];
          Log::Fatal("MetalVectorPredictor: GPU command buffer failed: %s",
                     cberr ? [[cberr localizedDescription] UTF8String] : "unknown error");
        }
        if (out_stats != nullptr) {
          out_stats->metal_rows += nr;
        }

        if (nocopy_out == nil) {
          FastParallelMemcpy(out_result + static_cast<size_t>(r0) * num_out,
                             [buf_out contents],
                             chunk_out_bytes);
        }
      }
      if (!tail_computed && tail_rows > 0) {
        tail_computed = true;
        PredictOnCPU(gbdt_,
                     static_cast<const uint8_t*>(data) + static_cast<size_t>(gpu_rows) * row_in_bytes,
                     data_type, tail_rows, ncol, predict_type, range, view,
                     out_result + static_cast<size_t>(gpu_rows) * num_out);
        record_fallback(tail_rows, "nocopy_page_tail");
      }
    }

    if (need_host_convert && gpu_rows > 0) {
      ConvertOnHost(gbdt_, range, out_result, gpu_rows, num_out);
    }
  }

  const GBDT* gbdt_;
  std::mutex mutex_;

  bool packed_common_valid_ = false;
  bool can_use_n8_ = false;
  bool topology_safe_ = true;
  bool leaf_dd_checked_ = false;
  bool leaf_dd_safe_ = false;
  bool leaf_f64_checked_ = false;
  bool leaf_f64_safe_ = false;
  uint32_t total_slots_ = 0;
  int64_t total_leaves_ = 0;
  int leaf_dim_ = 0;
  int num_feature_ = 0;
  std::vector<const Tree*> packed_trees_;

  id<MTLBuffer> buf_nodes8_ = nil;
  id<MTLBuffer> buf_nodes16_f32_ = nil;
  id<MTLBuffer> buf_nodes16_f64_ = nil;
  id<MTLBuffer> buf_tree_offsets_ = nil;
  id<MTLBuffer> buf_leaf_dd_ = nil;
  id<MTLBuffer> buf_leaf_f64_ = nil;
  id<MTLBuffer> buf_cat_words_ = nil;

  id<MTLBuffer> in_staging_ = nil;
  size_t in_staging_bytes_ = 0;
  id<MTLBuffer> out_staging_ = nil;
  size_t out_staging_bytes_ = 0;
};

MetalVectorPredictor::MetalVectorPredictor(const GBDT* gbdt)
    : impl_(std::make_unique<Impl>(gbdt)) {}

MetalVectorPredictor::~MetalVectorPredictor() = default;

bool MetalVectorPredictor::IsAvailable() {
  return metal::HasMetalDevice();
}

bool MetalVectorPredictor::ValidateAllPipelines() {
  return MetalVecPredRuntime::Instance().ValidateAllPipelines();
}

bool MetalVectorPredictor::CanPredict(int predict_type, int num_iteration) const {
  return impl_->CanPredict(predict_type, num_iteration);
}

void MetalVectorPredictor::Predict(const void* data, int data_type, int32_t nrow, int32_t ncol,
                                   int predict_type, int start_iteration, int num_iteration,
                                   bool deterministic, double* out_result,
                                   MetalPredictStats* out_stats) {
  impl_->Predict(data, data_type, nrow, ncol, predict_type, start_iteration, num_iteration,
                 deterministic, out_result, out_stats);
}

}  // namespace Falcata

#endif  // USE_METAL
