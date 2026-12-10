/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "metal_predictor.hpp"

#ifdef USE_METAL

#include <Falcata/meta.h>
#include <Falcata/tree.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <type_traits>
#include <vector>

#include <unistd.h>

#include "../gbdt.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace Falcata {

struct TreeDevicePacker {
  static int NumLeaves(const Tree& t) { return t.num_leaves_; }
  static int NumCat(const Tree& t) { return t.num_cat_; }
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

struct alignas(8) TreeNode8 {
  uint16_t left;
  uint16_t feat_flag;
  float val;
};
static_assert(sizeof(TreeNode8) == 8, "TreeNode8 must be 8 bytes");
static_assert(std::is_trivially_copyable<TreeNode8>::value, "TreeNode8 must be trivially copyable");

struct alignas(16) TreeNode16 {
  uint32_t left;
  uint32_t feat_flags;
  uint32_t val_lo;
  uint32_t val_hi;
};
static_assert(sizeof(TreeNode16) == 16, "TreeNode16 must be 16 bytes");
static_assert(std::is_trivially_copyable<TreeNode16>::value, "TreeNode16 must be trivially copyable");

struct alignas(8) Float2 {
  float x;
  float y;
};
static_assert(sizeof(Float2) == 8, "Float2 must be 8 bytes");

struct alignas(16) InferParams {
  uint32_t N;
  uint32_t K;
  uint32_t ncol;
  uint32_t start_iter;
  uint32_t num_iter;
  uint32_t total_trees;
  uint32_t zero_lo;
  uint32_t zero_hi;
  uint32_t conv_kind;
  uint32_t use_avg;
  float avg_inv_hi;
  float avg_inv_lo;
  float param_hi;
  float param_lo;
  uint32_t num_feat;
  uint32_t tg_stride;
  uint32_t tile_sz;
  uint32_t n_tiles;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(InferParams) == 80, "InferParams must be 80 bytes");

constexpr uint32_t kN16FlagLeaf = 1u << 31;
constexpr uint32_t kN16FlagCat = 1u << 30;
constexpr uint32_t kN16FlagDefaultLeft = 1u << 29;
constexpr int kN16MissingShift = 27;
constexpr uint32_t kN16FlagThrNaN = 1u << 26;
constexpr uint32_t kN16FeatMask = (1u << 26) - 1u;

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
    d = 0.0;  // Canonicalize -0.0 to +0.0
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

inline Float2 SplitDouble(double d) {
  const float hi = static_cast<float>(d);
  const float lo = static_cast<float>(d - static_cast<double>(hi));
  return Float2{hi, lo};
}

inline double NowMs() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

inline void FastParallelMemcpy(void* dst, const void* src, size_t bytes) {
  if (bytes == 0) {
    return;
  }
#ifdef USE_OPENMP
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

const char* const kMetalPredictShaders = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct TreeNode8 {
  ushort left;
  ushort feat_flag;
  float val;
};

struct TreeNode16 {
  uint left;
  uint feat_flags;
  uint val_lo;
  uint val_hi;
};

struct InferParams {
  uint N;
  uint K;
  uint ncol;
  uint start_iter;
  uint num_iter;
  uint total_trees;
  uint zero_lo;
  uint zero_hi;
  uint conv_kind;
  uint use_avg;
  float avg_inv_hi;
  float avg_inv_lo;
  float param_hi;
  float param_lo;
  uint num_feat;
  uint tg_stride;
  uint tile_sz;
  uint n_tiles;
  uint pad0;
  uint pad1;
};

constant uint kN16FlagLeaf        = (1u << 31);
constant uint kN16FlagCat         = (1u << 30);
constant uint kN16FlagDefaultLeft = (1u << 29);
constant uint kN16FlagThrNaN      = (1u << 26);
constant uint kN16FeatMask        = (1u << 26) - 1u;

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

  const float2 c6 = float2(0.001388888888888889f, -5.1180071e-11f);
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

inline uint2 finalize_output(float2 acc, constant InferParams& p) {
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

inline uint eval_tree_n8_leaf_idx(
    device const TreeNode8* tree,
    device const float* row,
    thread uint& out_local_leaf)
{
  uint idx = 0u;
  for (;;) {
    TreeNode8 nd = tree[idx];
    if (nd.feat_flag & 0x8000u) {
      out_local_leaf = (uint)nd.left;
      return as_type<uint>(nd.val);
    }
    float v = row[nd.feat_flag & 0x3FFFu];
    bool def_left = (nd.feat_flag & 0x4000u) != 0u;
    uint go_right = def_left ? (uint)(v > nd.val) : (uint)(!(v <= nd.val));
    idx = (uint)nd.left + go_right;
  }
}

inline float eval_tree_n8_fast(
    device const TreeNode8* tree,
    device const float* row)
{
  uint idx = 0u;
  for (;;) {
    TreeNode8 nd = tree[idx];
    if (nd.feat_flag & 0x8000u) {
      return nd.val;
    }
    float v = row[nd.feat_flag & 0x3FFFu];
    bool def_left = (nd.feat_flag & 0x4000u) != 0u;
    uint go_right = def_left ? (uint)(v > nd.val) : (uint)(!(v <= nd.val));
    idx = (uint)nd.left + go_right;
  }
}

inline uint eval_tree_n16_f32(
    device const TreeNode16* tree,
    device const uint* cat_words,
    device const float* row,
    thread uint& out_local_leaf)
{
  uint idx = 0u;
  for (;;) {
    TreeNode16 nd = tree[idx];
    uint ff = nd.feat_flags;
    if (ff & kN16FlagLeaf) {
      out_local_leaf = nd.left;
      return nd.val_lo;
    }
    float v = row[ff & kN16FeatMask];
    bool go_left;
    if (ff & kN16FlagCat) {
      go_left = false;
      if (v > -1.0f && v < 2147483648.0f) {
        uint c = (uint)(int)v;
        uint w = c >> 5;
        if (w < nd.val_hi) {
          go_left = ((cat_words[nd.val_lo + w] >> (c & 31u)) & 1u) != 0u;
        }
      }
    } else {
      uint mtype = (ff >> 27) & 3u;
      bool def_left = (ff & kN16FlagDefaultLeft) != 0u;
      bool v_nan = isnan(v);
      if (mtype == 2u) {
        if (v_nan) {
          go_left = def_left;
        } else if (ff & kN16FlagThrNaN) {
          go_left = false;
        } else {
          go_left = (v <= as_type<float>(nd.val_lo));
        }
      } else if (mtype == 1u) {
        if (v_nan || fabs(v) <= 1e-35f) {
          go_left = def_left;
        } else if (ff & kN16FlagThrNaN) {
          go_left = false;
        } else {
          go_left = (v <= as_type<float>(nd.val_lo));
        }
      } else {
        float fv = v_nan ? 0.0f : v;
        if (ff & kN16FlagThrNaN) {
          go_left = false;
        } else {
          go_left = (fv <= as_type<float>(nd.val_lo));
        }
      }
    }
    idx = nd.left + (go_left ? 0u : 1u);
  }
}

inline bool f64_le(uint2 xv, uint2 thr_ord) {
  if (((xv.y & 0x7FFFFFFFu) == 0u) && (xv.x == 0u)) {
    xv.y = 0u;
  }
  uint2 x_ord = (xv.y & 0x80000000u) ? uint2(~xv.x, ~xv.y) : uint2(xv.x, xv.y | 0x80000000u);
  return (x_ord.y < thr_ord.y) || (x_ord.y == thr_ord.y && x_ord.x <= thr_ord.x);
}

inline uint eval_tree_n16_f64(
    device const TreeNode16* tree,
    device const uint* cat_words,
    device const uint2* row,
    uint zero_lo,
    uint zero_hi,
    thread uint& out_local_leaf)
{
  uint idx = 0u;
  for (;;) {
    TreeNode16 nd = tree[idx];
    uint ff = nd.feat_flags;
    if (ff & kN16FlagLeaf) {
      out_local_leaf = nd.left;
      return nd.val_lo;
    }
    uint2 xv = row[ff & kN16FeatMask];
    bool v_nan = ((xv.y & 0x7FFFFFFFu) > 0x7FF00000u) ||
                 (((xv.y & 0x7FFFFFFFu) == 0x7FF00000u) && (xv.x != 0u));
    bool go_left;
    if (ff & kN16FlagCat) {
      go_left = false;
      if (!v_nan) {
        if (xv.y & 0x80000000u) {
          if ((xv.y & 0x7FF00000u) < 0x3FF00000u) {
            if (nd.val_hi > 0u) {
              go_left = (cat_words[nd.val_lo] & 1u) != 0u;
            }
          }
        } else {
          uint exp64 = (xv.y >> 20) & 0x7FFu;
          if (exp64 < 1023u) {
            if (nd.val_hi > 0u) {
              go_left = (cat_words[nd.val_lo] & 1u) != 0u;
            }
          } else if (exp64 < 1053u ||
                     (exp64 == 1053u &&
                      ((xv.y < 0x41DFFFFFu) || (xv.y == 0x41DFFFFFu && xv.x <= 0xFFC00000u)))) {
            uint k = exp64 - 1023u;
            uint hi20 = (1u << 20) | (xv.y & 0xFFFFFu);
            uint top32 = (hi20 << 11) | (xv.x >> 21);
            uint c = top32 >> (31u - k);
            uint w = c >> 5;
            if (w < nd.val_hi) {
              go_left = ((cat_words[nd.val_lo + w] >> (c & 31u)) & 1u) != 0u;
            }
          }
        }
      }
    } else {
      uint mtype = (ff >> 27) & 3u;
      bool def_left = (ff & kN16FlagDefaultLeft) != 0u;
      if (mtype == 2u) {
        if (v_nan) {
          go_left = def_left;
        } else if (ff & kN16FlagThrNaN) {
          go_left = false;
        } else {
          go_left = f64_le(xv, uint2(nd.val_lo, nd.val_hi));
        }
      } else if (mtype == 1u) {
        uint abs_hi = xv.y & 0x7FFFFFFFu;
        bool v_zero = (abs_hi < zero_hi) || (abs_hi == zero_hi && xv.x <= zero_lo);
        if (v_nan || v_zero) {
          go_left = def_left;
        } else if (ff & kN16FlagThrNaN) {
          go_left = false;
        } else {
          go_left = f64_le(xv, uint2(nd.val_lo, nd.val_hi));
        }
      } else {
        if (v_nan) {
          xv = uint2(0u, 0u);
        }
        if (ff & kN16FlagThrNaN) {
          go_left = false;
        } else {
          go_left = f64_le(xv, uint2(nd.val_lo, nd.val_hi));
        }
      }
    }
    idx = nd.left + (go_left ? 0u : 1u);
  }
}

// ---- TreeNode8 Kernels (float32) ----

kernel void infer_n8_1t(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  ulong total_tasks = (ulong)p.N * p.K;
  if ((ulong)gid >= total_tasks) return;
  uint row_id = gid / p.K;
  uint k = gid - row_id * p.K;
  device const float* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter; it < end_iter; ++it) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n8_leaf_idx(nodes + tree_offsets[t], row, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  out[gid] = finalize_output(acc, p);
}

kernel void infer_n8_2t(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 1;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 1);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 1u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const float* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 2u) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n8_leaf_idx(nodes + tree_offsets[t], row, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  float2 other = float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1));
  acc = dd_add(acc, other);
  if (sub == 0u) {
    out[task_id] = finalize_output(acc, p);
  }
}

kernel void infer_n8_4t_ilp2(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 2;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 2);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 3u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const float* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  uint it = p.start_iter + sub;
  for (; it + 4u < end_iter; it += 8u) {
    device const TreeNode8* ta = nodes + tree_offsets[it * p.K + k];
    device const TreeNode8* tb = nodes + tree_offsets[(it + 4u) * p.K + k];
    uint ia = 0u;
    uint ib = 0u;
    for (;;) {
      bool da = (ia & 0x80000000u) != 0u;
      bool db = (ib & 0x80000000u) != 0u;
      if (da && db) break;
      TreeNode8 na = ta[da ? 0u : ia];
      TreeNode8 nb = tb[db ? 0u : ib];
      if (!da) {
        if (na.feat_flag & 0x8000u) {
          ia = as_type<uint>(na.val) | 0x80000000u;
        } else {
          float v = row[na.feat_flag & 0x3FFFu];
          ia = (uint)na.left + ((na.feat_flag & 0x4000u) ? (uint)(v > na.val) : (uint)(!(v <= na.val)));
        }
      }
      if (!db) {
        if (nb.feat_flag & 0x8000u) {
          ib = as_type<uint>(nb.val) | 0x80000000u;
        } else {
          float v = row[nb.feat_flag & 0x3FFFu];
          ib = (uint)nb.left + ((nb.feat_flag & 0x4000u) ? (uint)(v > nb.val) : (uint)(!(v <= nb.val)));
        }
      }
    }
    acc = dd_add(acc, leaf_dd[ia & 0x7FFFFFFFu]);
    acc = dd_add(acc, leaf_dd[ib & 0x7FFFFFFFu]);
  }
  for (; it < end_iter; it += 4u) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n8_leaf_idx(nodes + tree_offsets[t], row, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 2), simd_shuffle_xor(acc.y, 2)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u) {
    out[task_id] = finalize_output(acc, p);
  }
}

// 4T per row, 16 KB TG-staged rows + ILP=4 lockstep traversal (K==1)
kernel void infer_n8_4t_ilp4_tgx16k(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup float tg_x[4096];
  uint rows_per_tg = tg_size >> 2;
  uint base_row = tgid * rows_per_tg;
  uint nrows = (base_row < p.N) ? min(rows_per_tg, p.N - base_row) : 0u;
  uint ncopy = nrows * p.num_feat;
  device const float* src = X + (ulong)base_row * p.ncol;
  for (uint i = tid; i < ncopy; i += tg_size) {
    uint r = i / p.num_feat;
    uint c = i - r * p.num_feat;
    tg_x[r * p.tg_stride + c] = src[(ulong)r * p.ncol + c];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint local_r = tid >> 2;
  uint row_id = base_row + local_r;
  if (row_id >= p.N) return;
  uint sub = tid & 3u;
  threadgroup const float* row = tg_x + local_r * p.tg_stride;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  uint t = p.start_iter + sub;
  for (; t + 12u < end_iter; t += 16u) {
    device const TreeNode8* ta = nodes + tree_offsets[t];
    device const TreeNode8* tb = nodes + tree_offsets[t + 4u];
    device const TreeNode8* tc = nodes + tree_offsets[t + 8u];
    device const TreeNode8* td = nodes + tree_offsets[t + 12u];
    uint ia = 0u, ib = 0u, ic = 0u, id = 0u;
    for (;;) {
      bool da = (ia & 0x80000000u) != 0u;
      bool db = (ib & 0x80000000u) != 0u;
      bool dc = (ic & 0x80000000u) != 0u;
      bool dd = (id & 0x80000000u) != 0u;
      if (da && db && dc && dd) break;
      TreeNode8 na = ta[da ? 0u : ia];
      TreeNode8 nb = tb[db ? 0u : ib];
      TreeNode8 nc = tc[dc ? 0u : ic];
      TreeNode8 nd = td[dd ? 0u : id];
      if (!da) {
        if (na.feat_flag & 0x8000u) {
          ia = as_type<uint>(na.val) | 0x80000000u;
        } else {
          float v = row[na.feat_flag & 0x3FFFu];
          ia = (uint)na.left + ((na.feat_flag & 0x4000u) ? (uint)(v > na.val) : (uint)(!(v <= na.val)));
        }
      }
      if (!db) {
        if (nb.feat_flag & 0x8000u) {
          ib = as_type<uint>(nb.val) | 0x80000000u;
        } else {
          float v = row[nb.feat_flag & 0x3FFFu];
          ib = (uint)nb.left + ((nb.feat_flag & 0x4000u) ? (uint)(v > nb.val) : (uint)(!(v <= nb.val)));
        }
      }
      if (!dc) {
        if (nc.feat_flag & 0x8000u) {
          ic = as_type<uint>(nc.val) | 0x80000000u;
        } else {
          float v = row[nc.feat_flag & 0x3FFFu];
          ic = (uint)nc.left + ((nc.feat_flag & 0x4000u) ? (uint)(v > nc.val) : (uint)(!(v <= nc.val)));
        }
      }
      if (!dd) {
        if (nd.feat_flag & 0x8000u) {
          id = as_type<uint>(nd.val) | 0x80000000u;
        } else {
          float v = row[nd.feat_flag & 0x3FFFu];
          id = (uint)nd.left + ((nd.feat_flag & 0x4000u) ? (uint)(v > nd.val) : (uint)(!(v <= nd.val)));
        }
      }
    }
    acc = dd_add(acc, leaf_dd[ia & 0x7FFFFFFFu]);
    acc = dd_add(acc, leaf_dd[ib & 0x7FFFFFFFu]);
    acc = dd_add(acc, leaf_dd[ic & 0x7FFFFFFFu]);
    acc = dd_add(acc, leaf_dd[id & 0x7FFFFFFFu]);
  }
  for (; t < end_iter; t += 4u) {
    device const TreeNode8* tree = nodes + tree_offsets[t];
    uint idx = 0u;
    for (;;) {
      TreeNode8 nd = tree[idx];
      if (nd.feat_flag & 0x8000u) {
        acc = dd_add(acc, leaf_dd[as_type<uint>(nd.val)]);
        break;
      }
      float v = row[nd.feat_flag & 0x3FFFu];
      idx = (uint)nd.left + ((nd.feat_flag & 0x4000u) ? (uint)(v > nd.val) : (uint)(!(v <= nd.val)));
    }
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 2), simd_shuffle_xor(acc.y, 2)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u) {
    out[row_id] = finalize_output(acc, p);
  }
}

kernel void infer_n8_8t(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 3;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 3);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 7u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const float* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 8u) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n8_leaf_idx(nodes + tree_offsets[t], row, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 4), simd_shuffle_xor(acc.y, 4)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 2), simd_shuffle_xor(acc.y, 2)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u) {
    out[task_id] = finalize_output(acc, p);
  }
}

kernel void infer_n8_16t(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 4;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 4);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 15u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const float* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 16u) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n8_leaf_idx(nodes + tree_offsets[t], row, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 8), simd_shuffle_xor(acc.y, 8)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 4), simd_shuffle_xor(acc.y, 4)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 2), simd_shuffle_xor(acc.y, 2)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u) {
    out[task_id] = finalize_output(acc, p);
  }
}

kernel void infer_leaf_n8(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  if (gid.x >= p.total_trees || gid.y >= p.N) return;
  uint t = p.start_iter * p.K + gid.x;
  device const float* row = X + (ulong)gid.y * p.ncol;
  uint local_leaf = 0u;
  eval_tree_n8_leaf_idx(nodes + tree_offsets[t], row, local_leaf);
  out[(ulong)gid.y * p.total_trees + gid.x] = uint_to_fp64_bits(local_leaf);
}

// ---- Fast direct-float TreeNode8 Kernels (zero leaf_dd indirection, !deterministic) ----

kernel void infer_n8_fast_1t(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
  ulong total_tasks = (ulong)p.N * p.K;
  if ((ulong)gid >= total_tasks) return;
  uint row_id = gid / p.K;
  uint k = gid - row_id * p.K;
  device const float* row = X + (ulong)row_id * p.ncol;
  float acc = 0.0f;
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter; it < end_iter; ++it) {
    acc += eval_tree_n8_fast(nodes + tree_offsets[it * p.K + k], row);
  }
  out[gid] = finalize_output(float2(acc, 0.0f), p);
}

kernel void infer_n8_fast_2t(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 1;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 1);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 1u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const float* row = X + (ulong)row_id * p.ncol;
  float acc = 0.0f;
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 2u) {
    acc += eval_tree_n8_fast(nodes + tree_offsets[it * p.K + k], row);
  }
  acc += simd_shuffle_xor(acc, 1);
  if (sub == 0u) {
    out[task_id] = finalize_output(float2(acc, 0.0f), p);
  }
}

kernel void infer_n8_fast_4t_ilp2(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 2;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 2);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 3u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const float* row = X + (ulong)row_id * p.ncol;
  float acc = 0.0f;
  uint end_iter = p.start_iter + p.num_iter;
  uint it = p.start_iter + sub;
  for (; it + 4u < end_iter; it += 8u) {
    device const TreeNode8* ta = nodes + tree_offsets[it * p.K + k];
    device const TreeNode8* tb = nodes + tree_offsets[(it + 4u) * p.K + k];
    uint ia = 0u;
    uint ib = 0u;
    for (;;) {
      bool da = (ia & 0x80000000u) != 0u;
      bool db = (ib & 0x80000000u) != 0u;
      if (da && db) break;
      TreeNode8 na = ta[da ? 0u : ia];
      TreeNode8 nb = tb[db ? 0u : ib];
      if (!da) {
        if (na.feat_flag & 0x8000u) {
          acc += na.val;
          ia = 0x80000000u;
        } else {
          float v = row[na.feat_flag & 0x3FFFu];
          ia = (uint)na.left + ((na.feat_flag & 0x4000u) ? (uint)(v > na.val) : (uint)(!(v <= na.val)));
        }
      }
      if (!db) {
        if (nb.feat_flag & 0x8000u) {
          acc += nb.val;
          ib = 0x80000000u;
        } else {
          float v = row[nb.feat_flag & 0x3FFFu];
          ib = (uint)nb.left + ((nb.feat_flag & 0x4000u) ? (uint)(v > nb.val) : (uint)(!(v <= nb.val)));
        }
      }
    }
  }
  for (; it < end_iter; it += 4u) {
    acc += eval_tree_n8_fast(nodes + tree_offsets[it * p.K + k], row);
  }
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 1);
  if (sub == 0u) {
    out[task_id] = finalize_output(float2(acc, 0.0f), p);
  }
}

kernel void infer_n8_fast_8t(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 3;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 3);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 7u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const float* row = X + (ulong)row_id * p.ncol;
  float acc = 0.0f;
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 8u) {
    acc += eval_tree_n8_fast(nodes + tree_offsets[it * p.K + k], row);
  }
  acc += simd_shuffle_xor(acc, 4);
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 1);
  if (sub == 0u) {
    out[task_id] = finalize_output(float2(acc, 0.0f), p);
  }
}

kernel void infer_n8_fast_16t(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 4;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 4);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 15u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const float* row = X + (ulong)row_id * p.ncol;
  float acc = 0.0f;
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 16u) {
    acc += eval_tree_n8_fast(nodes + tree_offsets[it * p.K + k], row);
  }
  acc += simd_shuffle_xor(acc, 8);
  acc += simd_shuffle_xor(acc, 4);
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 1);
  if (sub == 0u) {
    out[task_id] = finalize_output(float2(acc, 0.0f), p);
  }
}

inline void load_tg_rows(
    device const float* X,
    threadgroup float* tg_x,
    uint base_row,
    uint nrows,
    uint tid,
    uint tg_size,
    constant InferParams& p)
{
  device const float* src = X + (ulong)base_row * p.ncol;
  if (p.num_feat <= 64u) {
    uint r_step = tg_size >> 6;
    uint r0 = tid >> 6;
    uint c0 = tid & 63u;
    if (c0 < p.num_feat) {
      for (uint r = r0; r < nrows; r += r_step) {
        tg_x[r * p.tg_stride + c0] = src[(ulong)r * p.ncol + c0];
      }
    }
  } else {
    uint r_step = tg_size >> 7;
    uint r0 = tid >> 7;
    uint c0 = tid & 127u;
    if (c0 < p.num_feat) {
      for (uint r = r0; r < nrows; r += r_step) {
        tg_x[r * p.tg_stride + c0] = src[(ulong)r * p.ncol + c0];
      }
    }
  }
}

inline float eval_tg_range_4t_ilp4_fast(
    threadgroup const float* row,
    device const TreeNode8* nodes,
    device const uint* tree_offsets,
    uint t_begin,
    uint t_end,
    uint sub)
{
  float acc = 0.0f;
  uint t = t_begin + sub;
  for (; t + 12u < t_end; t += 16u) {
    device const TreeNode8* ta = nodes + tree_offsets[t];
    device const TreeNode8* tb = nodes + tree_offsets[t + 4u];
    device const TreeNode8* tc = nodes + tree_offsets[t + 8u];
    device const TreeNode8* td = nodes + tree_offsets[t + 12u];
    uint ia = 0u, ib = 0u, ic = 0u, id = 0u;
    for (;;) {
      bool da = (ia & 0x80000000u) != 0u;
      bool db = (ib & 0x80000000u) != 0u;
      bool dc = (ic & 0x80000000u) != 0u;
      bool dd = (id & 0x80000000u) != 0u;
      if (da && db && dc && dd) break;
      TreeNode8 na = ta[da ? 0u : ia];
      TreeNode8 nb = tb[db ? 0u : ib];
      TreeNode8 nc = tc[dc ? 0u : ic];
      TreeNode8 nd = td[dd ? 0u : id];
      if (!da) {
        if (na.feat_flag & 0x8000u) { acc += na.val; ia = 0x80000000u; }
        else { float v = row[na.feat_flag & 0x3FFFu]; ia = (uint)na.left + ((na.feat_flag & 0x4000u) ? (uint)(v > na.val) : (uint)(!(v <= na.val))); }
      }
      if (!db) {
        if (nb.feat_flag & 0x8000u) { acc += nb.val; ib = 0x80000000u; }
        else { float v = row[nb.feat_flag & 0x3FFFu]; ib = (uint)nb.left + ((nb.feat_flag & 0x4000u) ? (uint)(v > nb.val) : (uint)(!(v <= nb.val))); }
      }
      if (!dc) {
        if (nc.feat_flag & 0x8000u) { acc += nc.val; ic = 0x80000000u; }
        else { float v = row[nc.feat_flag & 0x3FFFu]; ic = (uint)nc.left + ((nc.feat_flag & 0x4000u) ? (uint)(v > nc.val) : (uint)(!(v <= nc.val))); }
      }
      if (!dd) {
        if (nd.feat_flag & 0x8000u) { acc += nd.val; id = 0x80000000u; }
        else { float v = row[nd.feat_flag & 0x3FFFu]; id = (uint)nd.left + ((nd.feat_flag & 0x4000u) ? (uint)(v > nd.val) : (uint)(!(v <= nd.val))); }
      }
    }
  }
  for (; t < t_end; t += 4u) {
    device const TreeNode8* tree = nodes + tree_offsets[t];
    uint idx = 0u;
    for (;;) {
      TreeNode8 nd = tree[idx];
      if (nd.feat_flag & 0x8000u) { acc += nd.val; break; }
      float v = row[nd.feat_flag & 0x3FFFu];
      idx = (uint)nd.left + ((nd.feat_flag & 0x4000u) ? (uint)(v > nd.val) : (uint)(!(v <= nd.val)));
    }
  }
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 1);
  return acc;
}

kernel void infer_n8_fast_4t_ilp4_tgx16k(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup float tg_x[4096];
  uint rows_per_tg = tg_size >> 2;
  uint base_row = tgid * rows_per_tg;
  uint nrows = (base_row < p.N) ? min(rows_per_tg, p.N - base_row) : 0u;
  load_tg_rows(X, tg_x, base_row, nrows, tid, tg_size, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint local_r = tid >> 2;
  uint row_id = base_row + local_r;
  if (row_id >= p.N) return;
  uint sub = tid & 3u;
  float acc = eval_tg_range_4t_ilp4_fast(
      tg_x + local_r * p.tg_stride, nodes, tree_offsets,
      p.start_iter, p.start_iter + p.num_iter, sub);
  if (sub == 0u) {
    out[row_id] = finalize_output(float2(acc, 0.0f), p);
  }
}

kernel void infer_n8_fast_4t_ilp4_tgx16k_tile(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device float* partial [[buffer(3)]],
    constant InferParams& p [[buffer(4)]],
    uint2 tgid2 [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
  uint tid = tid2.x;
  uint tg_size = tg_size2.x;
  threadgroup float tg_x[4096];
  uint rows_per_tg = tg_size >> 2;
  uint base_row = tgid2.x * rows_per_tg;
  uint nrows = (base_row < p.N) ? min(rows_per_tg, p.N - base_row) : 0u;
  load_tg_rows(X, tg_x, base_row, nrows, tid, tg_size, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint local_r = tid >> 2;
  uint row_id = base_row + local_r;
  if (row_id >= p.N) return;
  uint sub = tid & 3u;
  uint tile_id = tgid2.y;
  uint t_begin = p.start_iter + tile_id * p.tile_sz;
  uint t_end = min(p.start_iter + p.num_iter, t_begin + p.tile_sz);
  float acc = eval_tg_range_4t_ilp4_fast(
      tg_x + local_r * p.tg_stride, nodes, tree_offsets,
      t_begin, t_end, sub);
  if (sub == 0u) {
    partial[(ulong)tile_id * p.N + row_id] = acc;
  }
}

kernel void infer_reduce_tiles(
    device const float* partial [[buffer(0)]],
    device uint2* out [[buffer(1)]],
    constant InferParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= p.N) return;
  float2 acc = float2(0.0f, 0.0f);
  for (uint k = 0; k < p.n_tiles; ++k) {
    acc = dd_add(acc, float2(partial[(ulong)k * p.N + gid], 0.0f));
  }
  out[gid] = finalize_output(acc, p);
}

// ---- TreeNode16 Kernels (float32) ----

kernel void infer_n16_f32_1t(
    device const float* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
  ulong total_tasks = (ulong)p.N * p.K;
  if ((ulong)gid >= total_tasks) return;
  uint row_id = gid / p.K;
  uint k = gid - row_id * p.K;
  device const float* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter; it < end_iter; ++it) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n16_f32(nodes + tree_offsets[t], cat_words, row, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  out[gid] = finalize_output(acc, p);
}

kernel void infer_n16_f32_2t(
    device const float* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 1;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 1);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 1u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const float* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 2u) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n16_f32(nodes + tree_offsets[t], cat_words, row, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u) {
    out[task_id] = finalize_output(acc, p);
  }
}

kernel void infer_n16_f32_4t(
    device const float* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 2;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 2);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 3u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const float* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 4u) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n16_f32(nodes + tree_offsets[t], cat_words, row, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 2), simd_shuffle_xor(acc.y, 2)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u) {
    out[task_id] = finalize_output(acc, p);
  }
}

kernel void infer_n16_f32_8t(
    device const float* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 3;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 3);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 7u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const float* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 8u) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n16_f32(nodes + tree_offsets[t], cat_words, row, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 4), simd_shuffle_xor(acc.y, 4)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 2), simd_shuffle_xor(acc.y, 2)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u) {
    out[task_id] = finalize_output(acc, p);
  }
}

kernel void infer_n16_f32_16t(
    device const float* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 4;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 4);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 15u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const float* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 16u) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n16_f32(nodes + tree_offsets[t], cat_words, row, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 8), simd_shuffle_xor(acc.y, 8)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 4), simd_shuffle_xor(acc.y, 4)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 2), simd_shuffle_xor(acc.y, 2)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u) {
    out[task_id] = finalize_output(acc, p);
  }
}

kernel void infer_leaf_n16_f32(
    device const float* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const uint* cat_words [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  if (gid.x >= p.total_trees || gid.y >= p.N) return;
  uint t = p.start_iter * p.K + gid.x;
  device const float* row = X + (ulong)gid.y * p.ncol;
  uint local_leaf = 0u;
  eval_tree_n16_f32(nodes + tree_offsets[t], cat_words, row, local_leaf);
  out[(ulong)gid.y * p.total_trees + gid.x] = uint_to_fp64_bits(local_leaf);
}

// ---- TreeNode16 Kernels (float64) ----

kernel void infer_n16_f64_1t(
    device const uint2* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
  ulong total_tasks = (ulong)p.N * p.K;
  if ((ulong)gid >= total_tasks) return;
  uint row_id = gid / p.K;
  uint k = gid - row_id * p.K;
  device const uint2* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter; it < end_iter; ++it) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n16_f64(nodes + tree_offsets[t], cat_words, row, p.zero_lo, p.zero_hi, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  out[gid] = finalize_output(acc, p);
}

kernel void infer_n16_f64_2t(
    device const uint2* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 1;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 1);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 1u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const uint2* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 2u) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n16_f64(nodes + tree_offsets[t], cat_words, row, p.zero_lo, p.zero_hi, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u) {
    out[task_id] = finalize_output(acc, p);
  }
}

kernel void infer_n16_f64_4t(
    device const uint2* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 2;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 2);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 3u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const uint2* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 4u) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n16_f64(nodes + tree_offsets[t], cat_words, row, p.zero_lo, p.zero_hi, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 2), simd_shuffle_xor(acc.y, 2)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u) {
    out[task_id] = finalize_output(acc, p);
  }
}

kernel void infer_n16_f64_8t(
    device const uint2* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 3;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 3);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 7u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const uint2* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 8u) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n16_f64(nodes + tree_offsets[t], cat_words, row, p.zero_lo, p.zero_hi, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 4), simd_shuffle_xor(acc.y, 4)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 2), simd_shuffle_xor(acc.y, 2)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u) {
    out[task_id] = finalize_output(acc, p);
  }
}

kernel void infer_n16_f64_16t(
    device const uint2* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const float2* leaf_dd [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device uint2* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  uint tasks_per_tg = tg_size >> 4;
  ulong task_id = (ulong)tgid * tasks_per_tg + (tid >> 4);
  ulong total_tasks = (ulong)p.N * p.K;
  if (task_id >= total_tasks) return;
  uint sub = tid & 15u;
  uint row_id = (uint)(task_id / p.K);
  uint k = (uint)(task_id - (ulong)row_id * p.K);
  device const uint2* row = X + (ulong)row_id * p.ncol;
  float2 acc = float2(0.0f, 0.0f);
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter + sub; it < end_iter; it += 16u) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n16_f64(nodes + tree_offsets[t], cat_words, row, p.zero_lo, p.zero_hi, dummy_leaf);
    acc = dd_add(acc, leaf_dd[gleaf]);
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 8), simd_shuffle_xor(acc.y, 8)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 4), simd_shuffle_xor(acc.y, 4)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 2), simd_shuffle_xor(acc.y, 2)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u) {
    out[task_id] = finalize_output(acc, p);
  }
}

kernel void infer_leaf_n16_f64(
    device const uint2* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const uint* cat_words [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
  if (gid.x >= p.total_trees || gid.y >= p.N) return;
  uint t = p.start_iter * p.K + gid.x;
  device const uint2* row = X + (ulong)gid.y * p.ncol;
  uint local_leaf = 0u;
  eval_tree_n16_f64(nodes + tree_offsets[t], cat_words, row, p.zero_lo, p.zero_hi, local_leaf);
  out[(ulong)gid.y * p.total_trees + gid.x] = uint_to_fp64_bits(local_leaf);
}
)MSL";

class MetalPredRuntime {
 public:
  static MetalPredRuntime& Instance() {
    static MetalPredRuntime instance;
    return instance;
  }

  bool available() const { return available_; }
  bool profile_enabled() const { return profile_enabled_; }
  id<MTLDevice> device() const { return device_; }
  id<MTLCommandQueue> queue() const { return queue_; }
  size_t page_size() const { return page_size_; }

  id<MTLComputePipelineState> pso_n8_1t() const { return pso_n8_1t_; }
  id<MTLComputePipelineState> pso_n8_2t() const { return pso_n8_2t_; }
  id<MTLComputePipelineState> pso_n8_4t_ilp2() const { return pso_n8_4t_ilp2_; }
  id<MTLComputePipelineState> pso_n8_4t_ilp4_tgx16k() const { return pso_n8_4t_ilp4_tgx16k_; }
  id<MTLComputePipelineState> pso_n8_8t() const { return pso_n8_8t_; }
  id<MTLComputePipelineState> pso_n8_16t() const { return pso_n8_16t_; }
  id<MTLComputePipelineState> pso_leaf_n8() const { return pso_leaf_n8_; }

  id<MTLComputePipelineState> pso_n8_fast_1t() const { return pso_n8_fast_1t_; }
  id<MTLComputePipelineState> pso_n8_fast_2t() const { return pso_n8_fast_2t_; }
  id<MTLComputePipelineState> pso_n8_fast_4t_ilp2() const { return pso_n8_fast_4t_ilp2_; }
  id<MTLComputePipelineState> pso_n8_fast_4t_ilp4_tgx16k() const { return pso_n8_fast_4t_ilp4_tgx16k_; }
  id<MTLComputePipelineState> pso_n8_fast_4t_ilp4_tgx16k_tile() const {
    return pso_n8_fast_4t_ilp4_tgx16k_tile_;
  }
  id<MTLComputePipelineState> pso_reduce_tiles() const { return pso_reduce_tiles_; }
  id<MTLComputePipelineState> pso_n8_fast_8t() const { return pso_n8_fast_8t_; }
  id<MTLComputePipelineState> pso_n8_fast_16t() const { return pso_n8_fast_16t_; }

  id<MTLComputePipelineState> pso_n16_f32_1t() const { return pso_n16_f32_1t_; }
  id<MTLComputePipelineState> pso_n16_f32_2t() const { return pso_n16_f32_2t_; }
  id<MTLComputePipelineState> pso_n16_f32_4t() const { return pso_n16_f32_4t_; }
  id<MTLComputePipelineState> pso_n16_f32_8t() const { return pso_n16_f32_8t_; }
  id<MTLComputePipelineState> pso_n16_f32_16t() const { return pso_n16_f32_16t_; }
  id<MTLComputePipelineState> pso_leaf_n16_f32() const { return pso_leaf_n16_f32_; }

  id<MTLComputePipelineState> pso_n16_f64_1t() const { return pso_n16_f64_1t_; }
  id<MTLComputePipelineState> pso_n16_f64_2t() const { return pso_n16_f64_2t_; }
  id<MTLComputePipelineState> pso_n16_f64_4t() const { return pso_n16_f64_4t_; }
  id<MTLComputePipelineState> pso_n16_f64_8t() const { return pso_n16_f64_8t_; }
  id<MTLComputePipelineState> pso_n16_f64_16t() const { return pso_n16_f64_16t_; }
  id<MTLComputePipelineState> pso_leaf_n16_f64() const { return pso_leaf_n16_f64_; }

 private:
  MetalPredRuntime() {
    @autoreleasepool {
      const char* prof_env = std::getenv("FALCATA_METAL_PREDICT_PROFILE");
      profile_enabled_ = (prof_env != nullptr && prof_env[0] == '1');

      long ps = sysconf(_SC_PAGESIZE);
      page_size_ = (ps > 0) ? static_cast<size_t>(ps) : 16384u;

      device_ = MTLCreateSystemDefaultDevice();
      if (device_ == nil) {
        return;
      }
      queue_ = [device_ newCommandQueue];
      if (queue_ == nil) {
        device_ = nil;
        return;
      }

      MTLCompileOptions* opts = [MTLCompileOptions new];
      if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
      } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
      }
      NSString* src = [NSString stringWithUTF8String:kMetalPredictShaders];
      NSError* err = nil;
      id<MTLLibrary> lib = [device_ newLibraryWithSource:src options:opts error:&err];
      if (lib == nil) {
        Log::Warning("MetalPredictor: shader compilation failed: %s",
                     err ? [[err localizedDescription] UTF8String] : "unknown error");
        device_ = nil;
        queue_ = nil;
        return;
      }

      auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (fn == nil) {
          Log::Warning("MetalPredictor: missing kernel '%s'", name);
          return nil;
        }
        NSError* perr = nil;
        id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&perr];
        if (pso == nil) {
          Log::Warning("MetalPredictor: pipeline '%s' failed: %s", name,
                       perr ? [[perr localizedDescription] UTF8String] : "unknown error");
        }
        return pso;
      };

      pso_n8_1t_ = make_pso("infer_n8_1t");
      pso_n8_2t_ = make_pso("infer_n8_2t");
      pso_n8_4t_ilp2_ = make_pso("infer_n8_4t_ilp2");
      pso_n8_4t_ilp4_tgx16k_ = make_pso("infer_n8_4t_ilp4_tgx16k");
      pso_n8_8t_ = make_pso("infer_n8_8t");
      pso_n8_16t_ = make_pso("infer_n8_16t");
      pso_leaf_n8_ = make_pso("infer_leaf_n8");

      pso_n8_fast_1t_ = make_pso("infer_n8_fast_1t");
      pso_n8_fast_2t_ = make_pso("infer_n8_fast_2t");
      pso_n8_fast_4t_ilp2_ = make_pso("infer_n8_fast_4t_ilp2");
      pso_n8_fast_4t_ilp4_tgx16k_ = make_pso("infer_n8_fast_4t_ilp4_tgx16k");
      pso_n8_fast_4t_ilp4_tgx16k_tile_ = make_pso("infer_n8_fast_4t_ilp4_tgx16k_tile");
      pso_reduce_tiles_ = make_pso("infer_reduce_tiles");
      pso_n8_fast_8t_ = make_pso("infer_n8_fast_8t");
      pso_n8_fast_16t_ = make_pso("infer_n8_fast_16t");

      pso_n16_f32_1t_ = make_pso("infer_n16_f32_1t");
      pso_n16_f32_2t_ = make_pso("infer_n16_f32_2t");
      pso_n16_f32_4t_ = make_pso("infer_n16_f32_4t");
      pso_n16_f32_8t_ = make_pso("infer_n16_f32_8t");
      pso_n16_f32_16t_ = make_pso("infer_n16_f32_16t");
      pso_leaf_n16_f32_ = make_pso("infer_leaf_n16_f32");

      pso_n16_f64_1t_ = make_pso("infer_n16_f64_1t");
      pso_n16_f64_2t_ = make_pso("infer_n16_f64_2t");
      pso_n16_f64_4t_ = make_pso("infer_n16_f64_4t");
      pso_n16_f64_8t_ = make_pso("infer_n16_f64_8t");
      pso_n16_f64_16t_ = make_pso("infer_n16_f64_16t");
      pso_leaf_n16_f64_ = make_pso("infer_leaf_n16_f64");

      available_ = (pso_n8_1t_ != nil && pso_n8_2t_ != nil && pso_n8_4t_ilp2_ != nil &&
                    pso_n8_4t_ilp4_tgx16k_ != nil && pso_n8_8t_ != nil && pso_n8_16t_ != nil &&
                    pso_leaf_n8_ != nil &&
                    pso_n8_fast_1t_ != nil && pso_n8_fast_2t_ != nil && pso_n8_fast_4t_ilp2_ != nil &&
                    pso_n8_fast_4t_ilp4_tgx16k_ != nil && pso_n8_fast_4t_ilp4_tgx16k_tile_ != nil &&
                    pso_reduce_tiles_ != nil && pso_n8_fast_8t_ != nil && pso_n8_fast_16t_ != nil &&
                    pso_n16_f32_1t_ != nil && pso_n16_f32_2t_ != nil && pso_n16_f32_4t_ != nil &&
                    pso_n16_f32_8t_ != nil && pso_n16_f32_16t_ != nil && pso_leaf_n16_f32_ != nil &&
                    pso_n16_f64_1t_ != nil && pso_n16_f64_2t_ != nil && pso_n16_f64_4t_ != nil &&
                    pso_n16_f64_8t_ != nil && pso_n16_f64_16t_ != nil && pso_leaf_n16_f64_ != nil);
    }
  }

  bool available_ = false;
  bool profile_enabled_ = false;
  size_t page_size_ = 16384u;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;

  id<MTLComputePipelineState> pso_n8_1t_ = nil;
  id<MTLComputePipelineState> pso_n8_2t_ = nil;
  id<MTLComputePipelineState> pso_n8_4t_ilp2_ = nil;
  id<MTLComputePipelineState> pso_n8_4t_ilp4_tgx16k_ = nil;
  id<MTLComputePipelineState> pso_n8_8t_ = nil;
  id<MTLComputePipelineState> pso_n8_16t_ = nil;
  id<MTLComputePipelineState> pso_leaf_n8_ = nil;

  id<MTLComputePipelineState> pso_n8_fast_1t_ = nil;
  id<MTLComputePipelineState> pso_n8_fast_2t_ = nil;
  id<MTLComputePipelineState> pso_n8_fast_4t_ilp2_ = nil;
  id<MTLComputePipelineState> pso_n8_fast_4t_ilp4_tgx16k_ = nil;
  id<MTLComputePipelineState> pso_n8_fast_4t_ilp4_tgx16k_tile_ = nil;
  id<MTLComputePipelineState> pso_reduce_tiles_ = nil;
  id<MTLComputePipelineState> pso_n8_fast_8t_ = nil;
  id<MTLComputePipelineState> pso_n8_fast_16t_ = nil;

  id<MTLComputePipelineState> pso_n16_f32_1t_ = nil;
  id<MTLComputePipelineState> pso_n16_f32_2t_ = nil;
  id<MTLComputePipelineState> pso_n16_f32_4t_ = nil;
  id<MTLComputePipelineState> pso_n16_f32_8t_ = nil;
  id<MTLComputePipelineState> pso_n16_f32_16t_ = nil;
  id<MTLComputePipelineState> pso_leaf_n16_f32_ = nil;

  id<MTLComputePipelineState> pso_n16_f64_1t_ = nil;
  id<MTLComputePipelineState> pso_n16_f64_2t_ = nil;
  id<MTLComputePipelineState> pso_n16_f64_4t_ = nil;
  id<MTLComputePipelineState> pso_n16_f64_8t_ = nil;
  id<MTLComputePipelineState> pso_n16_f64_16t_ = nil;
  id<MTLComputePipelineState> pso_leaf_n16_f64_ = nil;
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
  const int K = view.num_tree_per_iteration;
  const int total_trees = range.num_iteration * K;
  const int num_out = (predict_type == C_API_PREDICT_LEAF_INDEX) ? total_trees : view.num_output;

  if (predict_type != C_API_PREDICT_LEAF_INDEX && data_type == C_API_DTYPE_FLOAT32 &&
      ncol >= num_feature && gbdt->SupportsDenseFloatPredict()) {
    const bool is_raw = (predict_type == C_API_PREDICT_RAW_SCORE);
    const float* base = reinterpret_cast<const float*>(data);
    constexpr int32_t kBlock = 64;
    const int64_t nblocks = (static_cast<int64_t>(nrow) + kBlock - 1) / kBlock;
    const int n_threads = (allow_omp && OMP_NUM_THREADS() > 1 &&
                           static_cast<int64_t>(nrow) * total_trees >= 8192)
                              ? OMP_NUM_THREADS()
                              : 1;
    auto run_blk = [&](int64_t b) {
      const int32_t r0 = static_cast<int32_t>(b * kBlock);
      const int32_t nr = std::min<int32_t>(kBlock, nrow - r0);
      const float* row_ptrs[kBlock];
      for (int32_t r = 0; r < nr; ++r) {
        row_ptrs[r] = base + static_cast<size_t>(r0 + r) * ncol;
      }
      gbdt->PredictDenseBatchFloatInRange(row_ptrs, nr, out_result + static_cast<size_t>(r0) * num_out, is_raw, range);
    };
    if (n_threads <= 1 || nblocks <= 1) {
      for (int64_t b = 0; b < nblocks; ++b) {
        run_blk(b);
      }
    } else {
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(n_threads) schedule(static)
      for (int64_t b = 0; b < nblocks; ++b) {
        OMP_LOOP_EX_BEGIN();
        run_blk(b);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
    return;
  }

  const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
  const bool is_raw = (predict_type == C_API_PREDICT_RAW_SCORE);
  const bool need_sanitize = !is_leaf && gbdt->NeedsZeroThresholdSanitize();
  const bool direct_f64 = (data_type == C_API_DTYPE_FLOAT64 && ncol >= num_feature && !need_sanitize);
  const int copy_cols = std::min(ncol, num_feature);
  constexpr int32_t kBlock = 64;
  const int64_t nblocks = (static_cast<int64_t>(nrow) + kBlock - 1) / kBlock;
  const int n_threads = (allow_omp && OMP_NUM_THREADS() > 1 &&
                         static_cast<int64_t>(nrow) * std::max(1, total_trees) >= 8192)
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

struct MetalPredictor::Impl {
  explicit Impl(const GBDT* gbdt) : gbdt_(gbdt) {}

  bool EnsureForestCommon() {
    if (gbdt_ == nullptr || gbdt_->IsLinear() || gbdt_->LeafValueDim() != 1) {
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
    if (view.vector_leaf) {
      return false;
    }
    if (packed_common_valid_ && view.trees == packed_trees_) {
      return all_leaves_dd_safe_;
    }

    buf_nodes8_ = nil;
    buf_nodes8_fast_ = nil;
    buf_nodes16_f32_ = nil;
    buf_nodes16_f64_ = nil;
    buf_tree_offsets_ = nil;
    buf_leaf_dd_ = nil;
    buf_cat_words_ = nil;
    packed_trees_ = view.trees;
    num_tree_per_iteration_ = view.num_tree_per_iteration;
    num_feature_ = view.num_feature;
    can_use_n8_ = (num_feature_ <= 16384);
    all_leaves_dd_safe_ = true;
    total_slots_ = 0;

    using P = TreeDevicePacker;
    std::vector<uint32_t> tree_offsets;
    tree_offsets.reserve(view.trees.size());
    std::vector<Float2> leaf_dd;

    int64_t leaf_total = 0;
    for (const Tree* tree : view.trees) {
      if (tree == nullptr || P::IsLinear(*tree) || P::LeafDim(*tree) != 1) {
        all_leaves_dd_safe_ = false;
        packed_common_valid_ = true;
        return false;
      }
      const int n_leaves = P::NumLeaves(*tree);
      if (n_leaves <= 0) {
        all_leaves_dd_safe_ = false;
        packed_common_valid_ = true;
        return false;
      }
      if (leaf_total + n_leaves > std::numeric_limits<int32_t>::max()) {
        all_leaves_dd_safe_ = false;
        packed_common_valid_ = true;
        return false;
      }
      const uint32_t tree_slots = (n_leaves == 1) ? 1u : static_cast<uint32_t>(2 * n_leaves - 1);
      if (total_slots_ + tree_slots > std::numeric_limits<uint32_t>::max()) {
        all_leaves_dd_safe_ = false;
        packed_common_valid_ = true;
        return false;
      }
      tree_offsets.push_back(static_cast<uint32_t>(total_slots_));
      total_slots_ += tree_slots;

      for (int l = 0; l < n_leaves; ++l) {
        const double lv = P::LeafValue(*tree, l, 0);
        if (!std::isfinite(lv) || std::fabs(lv) > 1e34) {
          all_leaves_dd_safe_ = false;
          packed_common_valid_ = true;
          return false;
        }
        leaf_dd.push_back(SplitDouble(lv));
      }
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
            if (mtype == MissingType::Zero) {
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

    id<MTLDevice> dev = MetalPredRuntime::Instance().device();
    buf_tree_offsets_ = [dev newBufferWithBytes:tree_offsets.data()
                                         length:tree_offsets.size() * sizeof(uint32_t)
                                        options:MTLResourceStorageModeShared];
    buf_leaf_dd_ = [dev newBufferWithBytes:leaf_dd.data()
                                    length:leaf_dd.size() * sizeof(Float2)
                                   options:MTLResourceStorageModeShared];
    if (buf_tree_offsets_ == nil || buf_leaf_dd_ == nil) {
      all_leaves_dd_safe_ = false;
      packed_common_valid_ = true;
      return false;
    }
    packed_common_valid_ = true;
    return true;
  }

  bool BuildNodes8(__strong id<MTLBuffer>& target, bool direct_leaf_float) {
    if (target != nil) {
      return true;
    }
    using P = TreeDevicePacker;
    std::vector<TreeNode8> nodes(static_cast<size_t>(total_slots_));
    std::vector<int> queue;
    size_t slot_cursor = 0;
    uint32_t leaf_base = 0;

    for (const Tree* tree : packed_trees_) {
      const Tree& t = *tree;
      const int n_leaves = P::NumLeaves(t);
      if (n_leaves == 1) {
        TreeNode8& nd = nodes[slot_cursor++];
        nd.left = 0;
        nd.feat_flag = 0x8000u;
        nd.val = direct_leaf_float ? static_cast<float>(P::LeafValue(t, 0, 0))
                                   : BitsToFloat(leaf_base);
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
        TreeNode8& dst = nodes[slot_cursor + head];
        if (cur < 0) {
          const uint32_t local_leaf = static_cast<uint32_t>(~cur);
          dst.left = static_cast<uint16_t>(local_leaf);
          dst.feat_flag = 0x8000u;
          dst.val = direct_leaf_float
                        ? static_cast<float>(P::LeafValue(t, static_cast<int>(local_leaf), 0))
                        : BitsToFloat(leaf_base + local_leaf);
        } else {
          const uint32_t child_left = static_cast<uint32_t>(queue.size());
          queue.push_back(left[cur]);
          queue.push_back(right[cur]);

          const int8_t mtype = Tree::GetMissingType(decision[cur]);
          const bool raw_def_left = Tree::GetDecisionType(decision[cur], kDefaultLeftMask);
          const double thr = threshold[cur];
          const bool nan_goes_left = (mtype == MissingType::None) ? (0.0 <= thr) : raw_def_left;

          dst.left = static_cast<uint16_t>(child_left);
          dst.feat_flag = static_cast<uint16_t>(feature[cur]) | (nan_goes_left ? 0x4000u : 0u);
          dst.val = FloatThresholdBelow(thr);
        }
      }
      slot_cursor += queue.size();
      leaf_base += static_cast<uint32_t>(n_leaves);
    }

    id<MTLDevice> dev = MetalPredRuntime::Instance().device();
    target = [dev newBufferWithBytes:nodes.data()
                              length:nodes.size() * sizeof(TreeNode8)
                             options:MTLResourceStorageModeShared];
    return target != nil;
  }

  bool EnsureNodes8() { return BuildNodes8(buf_nodes8_, /*direct_leaf_float=*/false); }

  bool EnsureNodes8Fast() { return BuildNodes8(buf_nodes8_fast_, /*direct_leaf_float=*/true); }

  bool EnsureNodes16(bool is_f64) {
    __strong id<MTLBuffer>& target = is_f64 ? buf_nodes16_f64_ : buf_nodes16_f32_;
    if (target != nil) {
      return true;
    }
    using P = TreeDevicePacker;
    std::vector<TreeNode16> nodes(static_cast<size_t>(total_slots_));
    std::vector<uint32_t> cat_words;
    const bool build_cat = (buf_cat_words_ == nil);
    std::vector<int> queue;
    size_t slot_cursor = 0;
    uint32_t leaf_base = 0;

    for (const Tree* tree : packed_trees_) {
      const Tree& t = *tree;
      const int n_leaves = P::NumLeaves(t);
      if (n_leaves == 1) {
        TreeNode16& nd = nodes[slot_cursor++];
        nd.left = 0u;
        nd.feat_flags = kN16FlagLeaf;
        nd.val_lo = leaf_base;
        nd.val_hi = 0u;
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
        TreeNode16& dst = nodes[slot_cursor + head];
        if (cur < 0) {
          const uint32_t local_leaf = static_cast<uint32_t>(~cur);
          dst.left = local_leaf;
          dst.feat_flags = kN16FlagLeaf;
          dst.val_lo = leaf_base + local_leaf;
          dst.val_hi = 0u;
        } else {
          const uint32_t child_left = static_cast<uint32_t>(queue.size());
          queue.push_back(left[cur]);
          queue.push_back(right[cur]);

          if (feature[cur] < 0 || static_cast<uint32_t>(feature[cur]) > kN16FeatMask) {
            return false;
          }
          dst.left = child_left;
          uint32_t ff = static_cast<uint32_t>(feature[cur]);

          if (tree_has_cat && (decision[cur] & kCategoricalMask)) {
            ff |= kN16FlagCat;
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
            const uint32_t mtype = static_cast<uint32_t>(Tree::GetMissingType(decision[cur]));
            ff |= (mtype << kN16MissingShift);
            if (Tree::GetDecisionType(decision[cur], kDefaultLeftMask)) {
              ff |= kN16FlagDefaultLeft;
            }
            const double thr = threshold[cur];
            if (std::isnan(thr)) {
              ff |= kN16FlagThrNaN;
              dst.val_lo = 0u;
              dst.val_hi = 0u;
            } else if (is_f64) {
              const uint64_t ord = DoubleToOrderedInt(thr);
              dst.val_lo = static_cast<uint32_t>(ord & 0xFFFFFFFFULL);
              dst.val_hi = static_cast<uint32_t>(ord >> 32);
            } else {
              dst.val_lo = FloatToBits(FloatThresholdBelow(thr));
              dst.val_hi = 0u;
            }
          }
          dst.feat_flags = ff;
        }
      }
      slot_cursor += queue.size();
      leaf_base += static_cast<uint32_t>(n_leaves);
    }

    id<MTLDevice> dev = MetalPredRuntime::Instance().device();
    target = [dev newBufferWithBytes:nodes.data()
                              length:nodes.size() * sizeof(TreeNode16)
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
    return target != nil && buf_cat_words_ != nil;
  }

  id<MTLBuffer> EnsureStaging(__strong id<MTLBuffer>& buf, size_t& cap, size_t need_bytes) {
    if (buf == nil || cap < need_bytes) {
      id<MTLDevice> dev = MetalPredRuntime::Instance().device();
      size_t alloc_bytes = std::max(need_bytes, static_cast<size_t>(4096));
      buf = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
      cap = (buf != nil) ? alloc_bytes : 0u;
    }
    return buf;
  }

  void Predict(const void* data, int data_type, int32_t nrow, int32_t ncol,
               int predict_type, int start_iteration, int num_iteration,
               bool deterministic, double* out_result) {
    if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
      Log::Fatal("MetalPredictor: data_type must be float32 or float64 (got %d)", data_type);
    }
    if (predict_type != C_API_PREDICT_NORMAL &&
        predict_type != C_API_PREDICT_RAW_SCORE &&
        predict_type != C_API_PREDICT_LEAF_INDEX) {
      Log::Fatal("MetalPredictor: unsupported predict_type %d", predict_type);
    }
    if (nrow <= 0) {
      return;
    }
    if (ncol < 0) {
      Log::Fatal("MetalPredictor: negative ncol (%d)", ncol);
    }
    if (gbdt_ == nullptr) {
      Log::Fatal("MetalPredictor: null GBDT");
    }

    const Boosting::PredictRange range = gbdt_->ResolvePredictRange(start_iteration, num_iteration, false);
    const Boosting::TreeRangeView view = gbdt_->RangeShape(range);
    const int K = view.num_tree_per_iteration;
    const int total_range_trees = range.num_iteration * K;
    const int num_out = (predict_type == C_API_PREDICT_LEAF_INDEX) ? total_range_trees : view.num_output;

    if (num_out > 0 && out_result == nullptr) {
      Log::Fatal("MetalPredictor: out_result cannot be null");
    }
    if (ncol > 0 && data == nullptr) {
      Log::Fatal("MetalPredictor: data cannot be null");
    }
    if (range.num_iteration <= 0) {
      if (predict_type != C_API_PREDICT_LEAF_INDEX && num_out > 0) {
        std::memset(out_result, 0, static_cast<size_t>(nrow) * num_out * sizeof(double));
        if (predict_type == C_API_PREDICT_NORMAL && gbdt_->HasOutputConversion()) {
          ConvertOnHost(gbdt_, range, out_result, nrow, num_out);
        }
      }
      return;
    }

    const int64_t work = static_cast<int64_t>(nrow) * std::max(1, total_range_trees);
    if (!MetalPredRuntime::Instance().available() ||
        view.vector_leaf || gbdt_->IsLinear() || gbdt_->LeafValueDim() != 1 ||
        ncol < view.num_feature || work < 4096) {
      PredictOnCPU(gbdt_, data, data_type, nrow, ncol, predict_type, range, view, out_result);
      return;
    }

    const bool prof = MetalPredRuntime::Instance().profile_enabled();
    const double t_start = prof ? NowMs() : 0.0;

    std::lock_guard<std::mutex> lock(mutex_);
    if (!EnsureForestCommon()) {
      PredictOnCPU(gbdt_, data, data_type, nrow, ncol, predict_type, range, view, out_result);
      return;
    }

    const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
    const bool is_f64 = (data_type == C_API_DTYPE_FLOAT64);
    const bool use_n8 = (!is_f64 && can_use_n8_);
    bool use_fast_n8 = false;
    if (use_n8) {
      if (!is_leaf && !deterministic && EnsureNodes8Fast()) {
        use_fast_n8 = true;
      } else if (!EnsureNodes8()) {
        PredictOnCPU(gbdt_, data, data_type, nrow, ncol, predict_type, range, view, out_result);
        return;
      }
    } else {
      if (!EnsureNodes16(is_f64)) {
        PredictOnCPU(gbdt_, data, data_type, nrow, ncol, predict_type, range, view, out_result);
        return;
      }
    }
    const double t_pack_done = prof ? NowMs() : 0.0;

    uint32_t gpu_conv_kind = 0u;
    uint32_t gpu_use_avg = 0u;
    Float2 avg_inv_dd{1.0f, 0.0f};
    Float2 param_dd{1.0f, 0.0f};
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
    double prep_ms = 0.0;
    double gpu_cb_ms = 0.0;
    double out_copy_ms = 0.0;
    const char* kernel_tag = "other";

    @autoreleasepool {
      MetalPredRuntime& rt = MetalPredRuntime::Instance();
      id<MTLDevice> dev = rt.device();
      id<MTLCommandQueue> queue = rt.queue();
      const size_t page_size = rt.page_size();
      const size_t elem_in = is_f64 ? sizeof(double) : sizeof(float);
      const size_t row_in_bytes = static_cast<size_t>(ncol) * elem_in;
      const size_t row_out_bytes = static_cast<size_t>(num_out) * sizeof(double);
      const size_t total_in_bytes = static_cast<size_t>(nrow) * row_in_bytes;
      const size_t total_out_bytes = static_cast<size_t>(nrow) * row_out_bytes;

      // For <= 64 MiB inputs (e.g. 200K x 50 = 40 MB), persistent staging + FastParallelMemcpy
      // avoids Metal driver per-call IOMMU/TLB page-wiring penalty (~1.5-2.5 ms).
      // Above 64 MiB (e.g. 1M x 28 = 112 MB), aligned-prefix zero-copy wins.
      id<MTLBuffer> nocopy_in = nil;
      const bool prefer_in_nocopy =
          (total_in_bytes > (size_t(64) << 20)) ||
          ((total_in_bytes >= page_size) && ((total_in_bytes % page_size) == 0));
      if (prefer_in_nocopy && total_in_bytes >= page_size &&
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
      const bool prefer_out_nocopy =
          (total_out_bytes >= (size_t(4) << 20)) ||
          ((total_out_bytes >= page_size) && ((total_out_bytes % page_size) == 0));
      if (prefer_out_nocopy && total_out_bytes >= page_size &&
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
      const int32_t tail_rows = nrow - gpu_rows;
      bool tail_computed = false;

      // Determine if TG-staged 16KB ILP=4 kernel applies (K==1, non-det, TreeNode8, num_feat<=127)
      const uint32_t active_feat = static_cast<uint32_t>(std::max(1, num_feature_));
      const uint32_t tg_stride = ((active_feat & 1u) == 0u) ? (active_feat + 1u) : active_feat;
      uint32_t tgx_tg_size = 0u;
      if (use_n8 && !is_leaf && !deterministic && K == 1 &&
          num_feature_ > 0 && ncol > 0 && range.num_iteration >= 16) {
        if (64u * tg_stride <= 4096u) {
          tgx_tg_size = 256u;
        } else if (32u * tg_stride <= 4096u) {
          tgx_tg_size = 128u;
        }
      }

      for (int32_t r0 = 0; r0 < gpu_rows; r0 += chunk_rows) {
        const double tp0 = prof ? NowMs() : 0.0;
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
          out_offset = 0u;
        }
        const double tp1 = prof ? NowMs() : 0.0;
        prep_ms += (tp1 - tp0);

        InferParams params;
        params.N = static_cast<uint32_t>(nr);
        params.K = static_cast<uint32_t>(K);
        params.ncol = static_cast<uint32_t>(ncol);
        params.start_iter = static_cast<uint32_t>(range.start_iteration);
        params.num_iter = static_cast<uint32_t>(range.num_iteration);
        params.total_trees = static_cast<uint32_t>(total_range_trees);
        params.zero_lo = zero_lo;
        params.zero_hi = zero_hi;
        params.conv_kind = gpu_conv_kind;
        params.use_avg = gpu_use_avg;
        params.avg_inv_hi = avg_inv_dd.x;
        params.avg_inv_lo = avg_inv_dd.y;
        params.param_hi = param_dd.x;
        params.param_lo = param_dd.y;
        params.num_feat = active_feat;
        params.tg_stride = tg_stride;
        params.tile_sz = 0u;
        params.n_tiles = 1u;
        params.pad0 = 0u;
        params.pad1 = 0u;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (is_leaf) {
          kernel_tag = use_n8 ? "leaf_n8" : (is_f64 ? "leaf_n16_f64" : "leaf_n16_f32");
          id<MTLComputePipelineState> pso =
              use_n8 ? rt.pso_leaf_n8() : (is_f64 ? rt.pso_leaf_n16_f64() : rt.pso_leaf_n16_f32());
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
        } else if (tgx_tg_size > 0u && nr >= 1024) {
          const uint32_t rows_per_tg = tgx_tg_size >> 2;
          const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + rows_per_tg - 1u) / rows_per_tg);
          if (use_fast_n8) {
            uint32_t n_tiles = 1u;
            uint32_t tile_sz = static_cast<uint32_t>(range.num_iteration);
            id<MTLBuffer> buf_partial = nil;
            if (range.num_iteration >= 160) {
              const uint32_t target = (static_cast<uint32_t>(range.num_iteration) + 99u) / 100u;
              n_tiles = std::min<uint32_t>(16u, std::max<uint32_t>(2u, target));
              const size_t need_partial = static_cast<size_t>(nr) * static_cast<size_t>(n_tiles) * sizeof(float);
              if (need_partial <= (size_t(32) << 20)) {
                buf_partial = EnsureStaging(partial_staging_, partial_staging_bytes_, need_partial);
                if (buf_partial != nil) {
                  tile_sz = (static_cast<uint32_t>(range.num_iteration) + n_tiles - 1u) / n_tiles;
                } else {
                  n_tiles = 1u;
                }
              } else {
                n_tiles = 1u;
              }
            }
            if (n_tiles >= 2u && buf_partial != nil) {
              params.tile_sz = tile_sz;
              params.n_tiles = n_tiles;
              kernel_tag = (tgx_tg_size == 256u) ? "n8_fast_4t_ilp4_tgx16k_tile_256"
                                                 : "n8_fast_4t_ilp4_tgx16k_tile_128";
              [enc setComputePipelineState:rt.pso_n8_fast_4t_ilp4_tgx16k_tile()];
              [enc setBuffer:buf_in offset:in_offset atIndex:0];
              [enc setBuffer:buf_nodes8_fast_ offset:0 atIndex:1];
              [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
              [enc setBuffer:buf_partial offset:0 atIndex:3];
              [enc setBytes:&params length:sizeof(params) atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake(ntg, n_tiles, 1)
                  threadsPerThreadgroup:MTLSizeMake(tgx_tg_size, 1, 1)];

              [enc setComputePipelineState:rt.pso_reduce_tiles()];
              [enc setBuffer:buf_partial offset:0 atIndex:0];
              [enc setBuffer:buf_out offset:out_offset atIndex:1];
              [enc setBytes:&params length:sizeof(params) atIndex:2];
              const NSUInteger ntg_red = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 255u) / 256u);
              [enc dispatchThreadgroups:MTLSizeMake(ntg_red, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
              kernel_tag = (tgx_tg_size == 256u) ? "n8_fast_4t_ilp4_tgx16k_256"
                                                 : "n8_fast_4t_ilp4_tgx16k_128";
              [enc setComputePipelineState:rt.pso_n8_fast_4t_ilp4_tgx16k()];
              [enc setBuffer:buf_in offset:in_offset atIndex:0];
              [enc setBuffer:buf_nodes8_fast_ offset:0 atIndex:1];
              [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
              [enc setBuffer:buf_out offset:out_offset atIndex:3];
              [enc setBytes:&params length:sizeof(params) atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(tgx_tg_size, 1, 1)];
            }
          } else {
            kernel_tag = (tgx_tg_size == 256u) ? "n8_4t_ilp4_tgx16k_256" : "n8_4t_ilp4_tgx16k_128";
            [enc setComputePipelineState:rt.pso_n8_4t_ilp4_tgx16k()];
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:buf_nodes8_ offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_leaf_dd_ offset:0 atIndex:3];
            [enc setBuffer:buf_out offset:out_offset atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tgx_tg_size, 1, 1)];
          }
        } else {
          int tpr = 1;
          if (!deterministic && range.num_iteration >= 8) {
            if (ncol >= 128) {
              tpr = (range.num_iteration >= 16) ? 16 : 8;
            } else if (range.num_iteration >= 128 && static_cast<int64_t>(nr) * K <= 400000) {
              tpr = 4;
            } else {
              tpr = 2;
            }
          }
          id<MTLComputePipelineState> pso = nil;
          if (use_fast_n8) {
            switch (tpr) {
              case 16: pso = rt.pso_n8_fast_16t(); kernel_tag = "n8_fast_16t"; break;
              case 8:  pso = rt.pso_n8_fast_8t(); kernel_tag = "n8_fast_8t"; break;
              case 4:  pso = rt.pso_n8_fast_4t_ilp2(); kernel_tag = "n8_fast_4t_ilp2"; break;
              case 2:  pso = rt.pso_n8_fast_2t(); kernel_tag = "n8_fast_2t"; break;
              default: pso = rt.pso_n8_fast_1t(); kernel_tag = "n8_fast_1t"; break;
            }
          } else if (use_n8) {
            switch (tpr) {
              case 16: pso = rt.pso_n8_16t(); kernel_tag = "n8_16t"; break;
              case 8:  pso = rt.pso_n8_8t(); kernel_tag = "n8_8t"; break;
              case 4:  pso = rt.pso_n8_4t_ilp2(); kernel_tag = "n8_4t_ilp2"; break;
              case 2:  pso = rt.pso_n8_2t(); kernel_tag = "n8_2t"; break;
              default: pso = rt.pso_n8_1t(); kernel_tag = "n8_1t"; break;
            }
          } else if (is_f64) {
            switch (tpr) {
              case 16: pso = rt.pso_n16_f64_16t(); kernel_tag = "n16_f64_16t"; break;
              case 8:  pso = rt.pso_n16_f64_8t(); kernel_tag = "n16_f64_8t"; break;
              case 4:  pso = rt.pso_n16_f64_4t(); kernel_tag = "n16_f64_4t"; break;
              case 2:  pso = rt.pso_n16_f64_2t(); kernel_tag = "n16_f64_2t"; break;
              default: pso = rt.pso_n16_f64_1t(); kernel_tag = "n16_f64_1t"; break;
            }
          } else {
            switch (tpr) {
              case 16: pso = rt.pso_n16_f32_16t(); kernel_tag = "n16_f32_16t"; break;
              case 8:  pso = rt.pso_n16_f32_8t(); kernel_tag = "n16_f32_8t"; break;
              case 4:  pso = rt.pso_n16_f32_4t(); kernel_tag = "n16_f32_4t"; break;
              case 2:  pso = rt.pso_n16_f32_2t(); kernel_tag = "n16_f32_2t"; break;
              default: pso = rt.pso_n16_f32_1t(); kernel_tag = "n16_f32_1t"; break;
            }
          }
          [enc setComputePipelineState:pso];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          if (use_fast_n8) {
            [enc setBuffer:buf_nodes8_fast_ offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_out offset:out_offset atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
          } else if (use_n8) {
            [enc setBuffer:buf_nodes8_ offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_leaf_dd_ offset:0 atIndex:3];
            [enc setBuffer:buf_out offset:out_offset atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
          } else {
            [enc setBuffer:(is_f64 ? buf_nodes16_f64_ : buf_nodes16_f32_) offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_leaf_dd_ offset:0 atIndex:3];
            [enc setBuffer:buf_cat_words_ offset:0 atIndex:4];
            [enc setBuffer:buf_out offset:out_offset atIndex:5];
            [enc setBytes:&params length:sizeof(params) atIndex:6];
          }
          const uint64_t total_tasks = static_cast<uint64_t>(nr) * static_cast<uint64_t>(K);
          const uint64_t tasks_per_tg = 256ull / static_cast<uint64_t>(tpr);
          const NSUInteger ntg = static_cast<NSUInteger>((total_tasks + tasks_per_tg - 1ull) / tasks_per_tg);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];

        if (!tail_computed && tail_rows > 0) {
          tail_computed = true;
          PredictOnCPU(gbdt_,
                       static_cast<const uint8_t*>(data) + static_cast<size_t>(gpu_rows) * row_in_bytes,
                       data_type, tail_rows, ncol, predict_type, range, view,
                       out_result + static_cast<size_t>(gpu_rows) * num_out,
                       /*allow_omp=*/false);
        }

        [cb waitUntilCompleted];
        const double tp2 = prof ? NowMs() : 0.0;
        gpu_cb_ms += (tp2 - tp1);
        if ([cb status] == MTLCommandBufferStatusError) {
          NSError* cberr = [cb error];
          Log::Fatal("MetalPredictor: GPU command buffer failed: %s",
                     cberr ? [[cberr localizedDescription] UTF8String] : "unknown error");
        }

        if (nocopy_out == nil) {
          FastParallelMemcpy(out_result + static_cast<size_t>(r0) * num_out,
                             [buf_out contents],
                             chunk_out_bytes);
          if (prof) {
            out_copy_ms += (NowMs() - tp2);
          }
        }
      }
    }

    if (need_host_convert && gpu_rows > 0) {
      ConvertOnHost(gbdt_, range, out_result, gpu_rows, num_out);
    }

    if (prof) {
      const double total_ms = NowMs() - t_start;
      std::fprintf(stderr,
                   "[MetalPredictor] N=%d ncol=%d iter=%d K=%d kernel=%s tail=%d "
                   "pack=%.2fms prep=%.2fms gpu=%.2fms out=%.2fms total=%.2fms\n",
                   nrow, ncol, range.num_iteration, K, kernel_tag, nrow - gpu_rows,
                   t_pack_done - t_start, prep_ms, gpu_cb_ms, out_copy_ms, total_ms);
    }
  }

  bool CanPredict(int predict_type, int num_iteration) const {
    (void)num_iteration;
    if (!MetalPredRuntime::Instance().available()) {
      return false;
    }
    if (gbdt_ == nullptr || gbdt_->IsLinear() || gbdt_->LeafValueDim() != 1) {
      return false;
    }
    return predict_type == C_API_PREDICT_NORMAL ||
           predict_type == C_API_PREDICT_RAW_SCORE ||
           predict_type == C_API_PREDICT_LEAF_INDEX;
  }

  const GBDT* gbdt_;
  std::mutex mutex_;

  bool packed_common_valid_ = false;
  bool can_use_n8_ = false;
  bool all_leaves_dd_safe_ = true;
  uint32_t total_slots_ = 0;
  int num_tree_per_iteration_ = 1;
  int num_feature_ = 0;
  std::vector<const Tree*> packed_trees_;

  id<MTLBuffer> buf_nodes8_ = nil;
  id<MTLBuffer> buf_nodes8_fast_ = nil;
  id<MTLBuffer> buf_nodes16_f32_ = nil;
  id<MTLBuffer> buf_nodes16_f64_ = nil;
  id<MTLBuffer> buf_tree_offsets_ = nil;
  id<MTLBuffer> buf_leaf_dd_ = nil;
  id<MTLBuffer> buf_cat_words_ = nil;

  id<MTLBuffer> in_staging_ = nil;
  size_t in_staging_bytes_ = 0;
  id<MTLBuffer> out_staging_ = nil;
  size_t out_staging_bytes_ = 0;
  id<MTLBuffer> partial_staging_ = nil;
  size_t partial_staging_bytes_ = 0;
};

MetalPredictor::MetalPredictor(const GBDT* gbdt) : impl_(std::make_unique<Impl>(gbdt)) {}

MetalPredictor::~MetalPredictor() = default;

bool MetalPredictor::IsAvailable() {
  return MetalPredRuntime::Instance().available();
}

void MetalPredictor::Predict(const void* data, int data_type, int32_t nrow, int32_t ncol,
                             int predict_type, int start_iteration, int num_iteration,
                             bool deterministic, double* out_result) {
  impl_->Predict(data, data_type, nrow, ncol, predict_type, start_iteration, num_iteration,
                 deterministic, out_result);
}

bool MetalPredictor::CanPredict(int predict_type, int num_iteration) const {
  return impl_->CanPredict(predict_type, num_iteration);
}

}  // namespace Falcata

#endif  // USE_METAL
