/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "metal_predictor.hpp"

#ifdef USE_METAL

#include <Falcata/meta.h>
#include <Falcata/prediction_early_stop.h>
#include <Falcata/tree.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/quadrature_shap.h>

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

#include "../../metal/metal_context.hpp"
#include "../gbdt.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace Falcata {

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
  static bool HasCounts(const Tree& t) {
    const int nl = t.num_leaves_;
    return static_cast<int>(t.leaf_count_.size()) >= nl &&
           (nl <= 1 || static_cast<int>(t.internal_count_.size()) >= nl - 1);
  }
  static int NodeCount(const Tree& t, int node) { return t.internal_count_[node]; }
  static int LeafCount(const Tree& t, int leaf) { return t.leaf_count_[leaf]; }
  static double ExpectedValue(const Tree& t) { return t.ExpectedValue(); }
};

namespace {

struct alignas(8) TreeNode8 {
  uint16_t left;
  uint16_t feat_flag;
  float val;
};
static_assert(sizeof(TreeNode8) == 8, "TreeNode8 must be 8 bytes");
static_assert(std::is_trivially_copyable<TreeNode8>::value, "TreeNode8 must be trivially copyable");

struct alignas(8) EytzNode8 {
  uint32_t feat_flag;
  float val;
};
static_assert(sizeof(EytzNode8) == 8, "EytzNode8 must be 8 bytes");
static_assert(std::is_trivially_copyable<EytzNode8>::value, "EytzNode8 must be trivially copyable");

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
  uint32_t max_depth;
  uint32_t trees_per_tg;
  uint32_t es_mode;
  uint32_t es_period;
  uint32_t es_margin_lo;
  uint32_t es_margin_hi;
};
static_assert(sizeof(InferParams) == 96, "InferParams must be 96 bytes");

struct alignas(16) TransposeParams {
  uint32_t nrow;
  uint32_t ncol;
  uint32_t src_col_stride;
  uint32_t src_row_offset;
};
static_assert(sizeof(TransposeParams) == 16, "TransposeParams must be 16 bytes");

struct alignas(16) ShapParams {
  uint32_t N;
  uint32_t K;
  uint32_t ncol;
  uint32_t num_feat;
  uint32_t start_iter;
  uint32_t num_iter;
  uint32_t zero_lo;
  uint32_t zero_hi;
  uint32_t stage_phi;
  uint32_t stage_x;
  uint32_t max_depth;
  uint32_t pad0;
};
static_assert(sizeof(ShapParams) == 48, "ShapParams must be 48 bytes");

struct alignas(16) ShapNodeZF {
  Float2 left;
  Float2 right;
};
static_assert(sizeof(ShapNodeZF) == 16, "ShapNodeZF must be 16 bytes");
static_assert(std::is_trivially_copyable<ShapNodeZF>::value, "ShapNodeZF must be trivially copyable");

struct alignas(16) ShapOp {
  uint32_t meta;  // bits 0..1: kind, 2: is_left, 3..7: d, 8..13: prev_d, 14..31: arg0 (18 bits)
  float z_old;
  float z_new;
  float leaf_val;
};
static_assert(sizeof(ShapOp) == 16, "ShapOp must be 16 bytes");
static_assert(std::is_trivially_copyable<ShapOp>::value, "ShapOp must be trivially copyable");

struct alignas(16) ShapOpLo {
  float z_old_lo;
  float z_new_lo;
  float leaf_val_lo;
  float pad0;
};
static_assert(sizeof(ShapOpLo) == 16, "ShapOpLo must be 16 bytes");
static_assert(std::is_trivially_copyable<ShapOpLo>::value, "ShapOpLo must be trivially copyable");

struct QuadTableDD {
  Float2 t4[4];
  Float2 w4[4];
  Float2 t8[8];
  Float2 w8[8];
  Float2 t16[16];
  Float2 w16[16];
  Float2 t32[32];
  Float2 w32[32];
};
static_assert(sizeof(QuadTableDD) == (4 + 8 + 16 + 32) * 2 * sizeof(Float2),
              "QuadTableDD size mismatch");

struct QuadTableF32 {
  float t4[4];
  float w4[4];
  float t8[8];
  float w8[8];
  float t16[16];
  float w16[16];
  float t32[32];
  float w32[32];
};
static_assert(sizeof(QuadTableF32) == (4 + 8 + 16 + 32) * 2 * sizeof(float),
              "QuadTableF32 size mismatch");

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

inline void CopyColMajorChunk(void* dst, const void* src, int32_t full_nrow,
                              int32_t row_offset, int32_t nr, int32_t active_cols,
                              size_t elem_bytes) {
  if (nr <= 0 || active_cols <= 0) {
    return;
  }
  const size_t col_copy_bytes = static_cast<size_t>(nr) * elem_bytes;
  const size_t total_bytes = static_cast<size_t>(active_cols) * col_copy_bytes;
  const size_t src_col_stride = static_cast<size_t>(full_nrow) * elem_bytes;
  const size_t src_row_off = static_cast<size_t>(row_offset) * elem_bytes;
  uint8_t* d = static_cast<uint8_t*>(dst);
  const uint8_t* s = static_cast<const uint8_t*>(src);
#ifdef _OPENMP
  const int n_threads = OMP_NUM_THREADS();
  if (n_threads > 1 && total_bytes >= (size_t(2) << 20)) {
    const int workers = std::min(n_threads, 8);
    if (active_cols >= workers) {
      #pragma omp parallel for num_threads(workers) schedule(static)
      for (int32_t c = 0; c < active_cols; ++c) {
        std::memcpy(d + static_cast<size_t>(c) * col_copy_bytes,
                    s + static_cast<size_t>(c) * src_col_stride + src_row_off,
                    col_copy_bytes);
      }
      return;
    }
    for (int32_t c = 0; c < active_cols; ++c) {
      FastParallelMemcpy(d + static_cast<size_t>(c) * col_copy_bytes,
                         s + static_cast<size_t>(c) * src_col_stride + src_row_off,
                         col_copy_bytes);
    }
    return;
  }
#endif
  (void)total_bytes;
  for (int32_t c = 0; c < active_cols; ++c) {
    std::memcpy(d + static_cast<size_t>(c) * col_copy_bytes,
                s + static_cast<size_t>(c) * src_col_stride + src_row_off,
                col_copy_bytes);
  }
}

inline QuadTableDD BuildQuadTableDD() {
  QuadTableDD q;
  for (int i = 0; i < 4; ++i) {
    q.t4[i] = SplitDouble(QuadSHAP::kHostQuadTable.t4[i]);
    q.w4[i] = SplitDouble(QuadSHAP::kHostQuadTable.w4[i]);
  }
  for (int i = 0; i < 8; ++i) {
    q.t8[i] = SplitDouble(QuadSHAP::kHostQuadTable.t8[i]);
    q.w8[i] = SplitDouble(QuadSHAP::kHostQuadTable.w8[i]);
  }
  for (int i = 0; i < 16; ++i) {
    q.t16[i] = SplitDouble(QuadSHAP::kHostQuadTable.t16[i]);
    q.w16[i] = SplitDouble(QuadSHAP::kHostQuadTable.w16[i]);
  }
  for (int i = 0; i < 32; ++i) {
    q.t32[i] = SplitDouble(QuadSHAP::kHostQuadTable.t32[i]);
    q.w32[i] = SplitDouble(QuadSHAP::kHostQuadTable.w32[i]);
  }
  return q;
}

inline QuadTableF32 BuildQuadTableF32() {
  QuadTableF32 q;
  for (int i = 0; i < 4; ++i) {
    q.t4[i] = static_cast<float>(QuadSHAP::kHostQuadTable.t4[i]);
    q.w4[i] = static_cast<float>(QuadSHAP::kHostQuadTable.w4[i]);
  }
  for (int i = 0; i < 8; ++i) {
    q.t8[i] = static_cast<float>(QuadSHAP::kHostQuadTable.t8[i]);
    q.w8[i] = static_cast<float>(QuadSHAP::kHostQuadTable.w8[i]);
  }
  for (int i = 0; i < 16; ++i) {
    q.t16[i] = static_cast<float>(QuadSHAP::kHostQuadTable.t16[i]);
    q.w16[i] = static_cast<float>(QuadSHAP::kHostQuadTable.w16[i]);
  }
  for (int i = 0; i < 32; ++i) {
    q.t32[i] = static_cast<float>(QuadSHAP::kHostQuadTable.t32[i]);
    q.w32[i] = static_cast<float>(QuadSHAP::kHostQuadTable.w32[i]);
  }
  return q;
}

const char* const kMetalPredictShaders = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct TreeNode8 {
  ushort left;
  ushort feat_flag;
  float val;
};

struct EytzNode8 {
  uint feat_flag;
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
  uint max_depth;
  uint trees_per_tg;
  uint es_mode;
  uint es_period;
  uint es_margin_lo;
  uint es_margin_hi;
};

struct TransposeParams {
  uint nrow;
  uint ncol;
  uint src_col_stride;
  uint src_row_offset;
};

struct ShapParams {
  uint N;
  uint K;
  uint ncol;
  uint num_feat;
  uint start_iter;
  uint num_iter;
  uint zero_lo;
  uint zero_hi;
  uint stage_phi;
  uint stage_x;
  uint max_depth;
  uint pad0;
};

struct ShapNodeZF {
  float2 left;
  float2 right;
};

struct ShapOp {
  uint meta;
  float z_old;
  float z_new;
  float leaf_val;
};

struct ShapOpLo {
  float z_old_lo;
  float z_new_lo;
  float leaf_val_lo;
  float pad0;
};

struct QuadTableDD {
  float2 t4[4];
  float2 w4[4];
  float2 t8[8];
  float2 w8[8];
  float2 t16[16];
  float2 w16[16];
  float2 t32[32];
  float2 w32[32];
};

struct QuadTableF32 {
  float4 t4;
  float4 w4;
  float4 t8[2];
  float4 w8[2];
  float4 t16[4];
  float4 w16[4];
  float4 t32[8];
  float4 w32[8];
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

inline uint2 dd_ldexp_to_fp64_bits(float2 res, int k) {
  if (res.x == 0.0f && res.y == 0.0f) return uint2(0u, 0u);
  uint2 bits_u = dd_to_fp64_bits(res);
  ulong bits = ((ulong)bits_u.y << 32) | (ulong)bits_u.x;
  int exp64 = (int)((bits >> 52) & 0x7FFu) + k;
  if (exp64 >= 2047) return uint2(0u, 0x7FF00000u);
  if (exp64 <= 0) {
    int sh = 1 - exp64;
    if (sh > 53) return uint2(0u, 0u);
    ulong sig = (1ULL << 52) | (bits & 0x000FFFFFFFFFFFFFULL);
    ulong half_bit = 1ULL << (sh - 1);
    ulong rem = sig & ((1ULL << sh) - 1ULL);
    ulong sub = (sig >> sh) + ((rem > half_bit || (rem == half_bit && ((sig >> sh) & 1ULL) != 0ULL)) ? 1ULL : 0ULL);
    ulong out_bits = (bits & 0x8000000000000000ULL) | sub;
    return uint2((uint)(out_bits & 0xFFFFFFFFULL), (uint)(out_bits >> 32));
  }
  bits = (bits & 0x800FFFFFFFFFFFFFULL) | ((ulong)(uint)exp64 << 52);
  return uint2((uint)(bits & 0xFFFFFFFFULL), (uint)(bits >> 32));
}

inline uint2 dd_exp_to_fp64_bits(float2 x) {
  if (isnan(x.x)) return uint2(0u, 0x7FF80000u);
  if (x.x > 709.78f) return uint2(0u, 0x7FF00000u);
  if (x.x < -745.0f) return uint2(0u, 0u);
  int k = 0;
  float2 res = dd_exp_core(x, k);
  return dd_ldexp_to_fp64_bits(res, k);
}

inline float2 fp64_bits_to_dd(ulong bits) {
  uint sign = (uint)(bits >> 63);
  int exp64 = (int)((bits >> 52) & 0x7FFUL);
  ulong mant = bits & 0x000FFFFFFFFFFFFFUL;
  if (exp64 == 0x7FF) {
    if (mant != 0ul) return float2(NAN, 0.0f);
    return float2(sign != 0u ? -INFINITY : INFINITY, 0.0f);
  }
  if (exp64 == 0) {
    return float2(sign != 0u ? -0.0f : 0.0f, 0.0f);
  }
  int e = exp64 - 1023;
  if (e > 127) {
    return float2(sign != 0u ? -INFINITY : INFINITY, 0.0f);
  }
  if (e < -126) {
    return float2(sign != 0u ? -0.0f : 0.0f, 0.0f);
  }
  ulong sig53 = (1ul << 52) | mant;
  uint hi24 = (uint)(sig53 >> 29);
  ulong rem29 = sig53 & ((1ul << 29) - 1ul);
  float f_hi = ldexp((float)hi24, e - 23);
  float f_lo = ldexp((float)rem29, e - 52);
  if (sign != 0u) {
    f_hi = -f_hi;
    f_lo = -f_lo;
  }
  return dd_quick_two_sum(f_hi, f_lo);
}

inline float2 dd_log1p_unit(float2 e) {
  // Accurate double-double log(1 + e) for 0 <= e <= 1.
  if (e.x < 1e-4f) {
    float2 e2 = dd_mul(e, e);
    float2 e3 = dd_mul(e2, e);
    float2 t = dd_add(e, dd_mul_f(e2, -0.5f));
    return dd_add(t, dd_mul(e3, float2(0.333333343f, -9.93410746e-9f)));
  }
  float2 y = dd_add(float2(1.0f, 0.0f), e);
  float2 l = float2(log(y.x), 0.0f);
  // One Newton step in double-double: l <- l + (y - exp(l)) / exp(l)
  int k = 0;
  float2 ex_r = dd_exp_core(l, k);
  float2 ex = float2(ldexp(ex_r.x, k), ldexp(ex_r.y, k));
  float2 diff = dd_add(y, float2(-ex.x, -ex.y));
  return dd_add(l, dd_div(diff, ex));
}

inline uint2 dd_softplus_to_fp64_bits(float2 x) {
  if (isnan(x.x)) return uint2(0u, 0x7FF80000u);
  if (x.x > 40.0f) return dd_to_fp64_bits(x);
  if (x.x < -30.0f) return dd_exp_to_fp64_bits(x);
  bool neg = (x.x < 0.0f || (x.x == 0.0f && x.y < 0.0f));
  float2 ax = neg ? float2(-x.x, -x.y) : x;
  int k = 0;
  float2 er = dd_exp_core(float2(-ax.x, -ax.y), k);
  float2 e = float2(ldexp(er.x, k), ldexp(er.y, k));
  float2 lp = dd_log1p_unit(e);
  return dd_to_fp64_bits(neg ? lp : dd_add(x, lp));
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
  } else if (p.conv_kind == 5u) {
    return dd_softplus_to_fp64_bits(acc);
  }
  return dd_to_fp64_bits(acc);
}

kernel void convert_output_softmax_f64(
    device ulong* out [[buffer(0)]],
    constant InferParams& p [[buffer(1)]],
    uint row_id [[thread_position_in_grid]])
{
  if (row_id >= p.N) return;
  device ulong* row = out + (ulong)row_id * p.K;
  float2 max_v = fp64_bits_to_dd(row[0]);
  for (uint k = 1u; k < p.K; ++k) {
    float2 v = fp64_bits_to_dd(row[k]);
    if (v.x > max_v.x || (v.x == max_v.x && v.y > max_v.y)) {
      max_v = v;
    }
  }
  float2 sum_e = float2(0.0f, 0.0f);
  for (uint k = 0u; k < p.K; ++k) {
    float2 diff = dd_add(fp64_bits_to_dd(row[k]), float2(-max_v.x, -max_v.y));
    if (diff.x > -80.0f) {
      int ki = 0;
      float2 res = dd_exp_core(diff, ki);
      float2 ek = float2(ldexp(res.x, ki), ldexp(res.y, ki));
      sum_e = dd_add(sum_e, ek);
    }
  }
  for (uint k = 0u; k < p.K; ++k) {
    float2 diff = dd_add(fp64_bits_to_dd(row[k]), float2(-max_v.x, -max_v.y));
    uint2 pbits = uint2(0u, 0u);
    if (diff.x >= -745.0f && sum_e.x > 0.0f) {
      int ki = 0;
      float2 res = dd_exp_core(diff, ki);
      float2 pk = dd_div(res, sum_e);
      pbits = dd_ldexp_to_fp64_bits(pk, ki);
    }
    row[k] = ((ulong)pbits.y << 32) | (ulong)pbits.x;
  }
}

inline float f64_bits_to_f32(ulong bits) {
  uint sign32 = (uint)((bits >> 32) & 0x80000000u);
  int exp64 = (int)((bits >> 52) & 0x7FFUL);
  ulong mant64 = bits & 0x000FFFFFFFFFFFFFUL;
  if (exp64 == 0x7FF) {
    if (mant64 != 0UL) {
      return as_type<float>(sign32 | 0x7FC00000u | (uint)(mant64 >> 29));
    }
    return as_type<float>(sign32 | 0x7F800000u);
  }
  if (exp64 == 0) {
    return as_type<float>(sign32);
  }
  int exp32 = exp64 - 1023 + 127;
  if (exp32 >= 255) {
    return as_type<float>(sign32 | 0x7F800000u);
  }
  if (exp32 > 0) {
    uint mant32 = (uint)(mant64 >> 29);
    ulong rem = mant64 & ((1UL << 29) - 1UL);
    ulong half_bit = 1UL << 28;
    if (rem > half_bit || (rem == half_bit && (mant32 & 1u) != 0u)) {
      mant32 += 1u;
      if (mant32 == 0x00800000u) {
        mant32 = 0u;
        exp32 += 1;
        if (exp32 >= 255) {
          return as_type<float>(sign32 | 0x7F800000u);
        }
      }
    }
    return as_type<float>(sign32 | ((uint)exp32 << 23) | mant32);
  }
  int shift = 1 - exp32;
  if (shift > 24) {
    return as_type<float>(sign32);
  }
  ulong sig53 = (1UL << 52) | mant64;
  int total_shift = 29 + shift;
  uint sub_mant = (uint)(sig53 >> total_shift);
  ulong rem = sig53 & ((1UL << total_shift) - 1UL);
  ulong half_bit = 1UL << (total_shift - 1);
  if (rem > half_bit || (rem == half_bit && (sub_mant & 1u) != 0u)) {
    sub_mant += 1u;
  }
  return as_type<float>(sign32 | sub_mant);
}

kernel void cast_f64_to_f32(
    device const ulong* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
  if (gid >= count) return;
  dst[gid] = f64_bits_to_f32(src[gid]);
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

inline bool f64_is_nan(ulong a) {
  return (a & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL;
}

inline ulong f64_to_ordered(ulong a) {
  if ((a & 0x7FFFFFFFFFFFFFFFUL) == 0ul) a = 0ul;
  return (a & 0x8000000000000000UL) ? ~a : (a | 0x8000000000000000UL);
}

inline bool f64_gt_bits(ulong a, ulong b) {
  if (f64_is_nan(a) || f64_is_nan(b)) return false;
  return f64_to_ordered(a) > f64_to_ordered(b);
}

inline bool f64_binary_es_stop(ulong acc, ulong margin_bits) {
  if (f64_is_nan(acc) || f64_is_nan(margin_bits)) return false;
  ulong ax = acc & 0x7FFFFFFFFFFFFFFFUL;
  ulong ax2 = f64_add_bits(ax, ax);
  return f64_gt_bits(ax2, margin_bits);
}

inline ulong dd_to_fp64_u64(float2 dd) {
  uint2 b = dd_to_fp64_bits(dd);
  return ((ulong)b.y << 32) | (ulong)b.x;
}

// Ordered-integer float32 comparison: never flushes subnormals to zero.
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

inline uint eval_tree_n8_leaf_idx(
    device const TreeNode8* tree,
    device const float* row,
    thread uint& out_local_leaf)
{
  uint idx = 0u;
  for (;;) {
    TreeNode8 node = tree[idx];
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

inline float eval_tree_n8_fast(
    device const TreeNode8* tree,
    device const float* row)
{
  uint idx = 0u;
  for (;;) {
    TreeNode8 node = tree[idx];
    if (node.feat_flag & 0x8000u) {
      return node.val;
    }
    float v = row[node.feat_flag & 0x3FFFu];
    bool def_left = (node.feat_flag & 0x4000u) != 0u;
    uint go_right = def_left ? (uint)(v > node.val) : (uint)(!(v <= node.val));
    idx = (uint)node.left + go_right;
  }
}

inline bool n16_f32_go_left(TreeNode16 node, device const uint* cat_words, float v) {
  uint ff = node.feat_flags;
  if (ff & kN16FlagCat) {
    if (v > -1.0f && v < 2147483648.0f) {
      uint c = (uint)(int)v;
      uint w = c >> 5;
      if (w < node.val_hi) {
        return ((cat_words[node.val_lo + w] >> (c & 31u)) & 1u) != 0u;
      }
    }
    return false;
  }
  uint mtype = (ff >> 27) & 3u;
  bool def_left = (ff & kN16FlagDefaultLeft) != 0u;
  bool v_nan = isnan(v);
  if (mtype == 2u) {
    if (v_nan) return def_left;
    if (ff & kN16FlagThrNaN) return false;
    return f32_le_exact(v, as_type<float>(node.val_lo));
  } else if (mtype == 1u) {
    if (v_nan || fabs(v) <= 1e-35f) return def_left;
    if (ff & kN16FlagThrNaN) return false;
    return f32_le_exact(v, as_type<float>(node.val_lo));
  } else {
    float fv = v_nan ? 0.0f : v;
    if (ff & kN16FlagThrNaN) return false;
    return f32_le_exact(fv, as_type<float>(node.val_lo));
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
    TreeNode16 node = tree[idx];
    uint ff = node.feat_flags;
    if (ff & kN16FlagLeaf) {
      out_local_leaf = node.left;
      return node.val_lo;
    }
    float v = row[ff & kN16FeatMask];
    bool go_left = n16_f32_go_left(node, cat_words, v);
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

inline bool n16_f64_go_left(TreeNode16 node, device const uint* cat_words, uint2 xv,
                            uint zero_lo, uint zero_hi) {
  uint ff = node.feat_flags;
  bool v_nan = ((xv.y & 0x7FFFFFFFu) > 0x7FF00000u) ||
               (((xv.y & 0x7FFFFFFFu) == 0x7FF00000u) && (xv.x != 0u));
  if (ff & kN16FlagCat) {
    if (!v_nan) {
      if (xv.y & 0x80000000u) {
        if ((xv.y & 0x7FF00000u) < 0x3FF00000u) {
          if (node.val_hi > 0u) {
            return (cat_words[node.val_lo] & 1u) != 0u;
          }
        }
      } else {
        uint exp64 = (xv.y >> 20) & 0x7FFu;
        if (exp64 < 1023u) {
          if (node.val_hi > 0u) {
            return (cat_words[node.val_lo] & 1u) != 0u;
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
            return ((cat_words[node.val_lo + w] >> (c & 31u)) & 1u) != 0u;
          }
        }
      }
    }
    return false;
  }
  uint mtype = (ff >> 27) & 3u;
  bool def_left = (ff & kN16FlagDefaultLeft) != 0u;
  if (mtype == 2u) {
    if (v_nan) return def_left;
    if (ff & kN16FlagThrNaN) return false;
    return f64_le(xv, uint2(node.val_lo, node.val_hi));
  } else if (mtype == 1u) {
    uint abs_hi = xv.y & 0x7FFFFFFFu;
    bool v_zero = (abs_hi < zero_hi) || (abs_hi == zero_hi && xv.x <= zero_lo);
    if (v_nan || v_zero) return def_left;
    if (ff & kN16FlagThrNaN) return false;
    return f64_le(xv, uint2(node.val_lo, node.val_hi));
  } else {
    if (v_nan) {
      xv = uint2(0u, 0u);
    }
    if (ff & kN16FlagThrNaN) return false;
    return f64_le(xv, uint2(node.val_lo, node.val_hi));
  }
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
    TreeNode16 node = tree[idx];
    uint ff = node.feat_flags;
    if (ff & kN16FlagLeaf) {
      out_local_leaf = node.left;
      return node.val_lo;
    }
    uint2 xv = row[ff & kN16FeatMask];
    bool go_left = n16_f64_go_left(node, cat_words, xv, zero_lo, zero_hi);
    idx = node.left + (go_left ? 0u : 1u);
  }
}

// ---- TreeNode8 Kernels (float32) ----

kernel void infer_n8_det_1t(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device ulong* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
  ulong total_tasks = (ulong)p.N * p.K;
  if ((ulong)gid >= total_tasks) return;
  uint row_id = gid / p.K;
  uint k = gid - row_id * p.K;
  device const float* row = X + (ulong)row_id * p.ncol;
  ulong acc = 0ul;
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter; it < end_iter; ++it) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n8_leaf_idx(nodes + tree_offsets[t], row, dummy_leaf);
    acc = f64_add_bits(acc, leaf_f64[gleaf]);
  }
  out[gid] = acc;
}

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
      TreeNode8 node = td[dd ? 0u : id];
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
        if (node.feat_flag & 0x8000u) {
          id = as_type<uint>(node.val) | 0x80000000u;
        } else {
          float v = row[node.feat_flag & 0x3FFFu];
          id = (uint)node.left + ((node.feat_flag & 0x4000u) ? (uint)(v > node.val) : (uint)(!(v <= node.val)));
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
      TreeNode8 node = tree[idx];
      if (node.feat_flag & 0x8000u) {
        acc = dd_add(acc, leaf_dd[as_type<uint>(node.val)]);
        break;
      }
      float v = row[node.feat_flag & 0x3FFFu];
      idx = (uint)node.left + ((node.feat_flag & 0x4000u) ? (uint)(v > node.val) : (uint)(!(v <= node.val)));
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
      TreeNode8 node = td[dd ? 0u : id];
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
        if (node.feat_flag & 0x8000u) { acc += node.val; id = 0x80000000u; }
        else { float v = row[node.feat_flag & 0x3FFFu]; id = (uint)node.left + ((node.feat_flag & 0x4000u) ? (uint)(v > node.val) : (uint)(!(v <= node.val))); }
      }
    }
  }
  for (; t < t_end; t += 4u) {
    device const TreeNode8* tree = nodes + tree_offsets[t];
    uint idx = 0u;
    for (;;) {
      TreeNode8 node = tree[idx];
      if (node.feat_flag & 0x8000u) { acc += node.val; break; }
      float v = row[node.feat_flag & 0x3FFFu];
      idx = (uint)node.left + ((node.feat_flag & 0x4000u) ? (uint)(v > node.val) : (uint)(!(v <= node.val)));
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

// ---- Transposed TG-Staging + Eytzinger & Lockstep TreeNode8 Kernels ----

inline void load_tgxT_rows(
    device const float* X,
    threadgroup float* tg_x,
    uint base_row,
    uint nrows,
    uint tid,
    uint tg_size,
    uint row_shift,
    constant InferParams& p)
{
  device const float* src = X + (ulong)base_row * p.ncol;
  if ((p.ncol & 3u) == 0u && p.num_feat == p.ncol && (((ulong)src & 15u) == 0u)) {
    uint nf4 = p.num_feat >> 2;
    uint total4 = nrows * nf4;
    device const float4* src4 = (device const float4*)src;
    for (uint i = tid; i < total4; i += tg_size) {
      uint r = i / nf4;
      uint c = (i - r * nf4) << 2;
      float4 v = src4[i];
      tg_x[(c << row_shift) | r] = v.x;
      tg_x[((c + 1u) << row_shift) | r] = v.y;
      tg_x[((c + 2u) << row_shift) | r] = v.z;
      tg_x[((c + 3u) << row_shift) | r] = v.w;
    }
  } else if ((p.ncol & 1u) == 0u && p.num_feat == p.ncol && (((ulong)src & 7u) == 0u)) {
    uint nf2 = p.num_feat >> 1;
    uint total2 = nrows * nf2;
    device const float2* src2 = (device const float2*)src;
    for (uint i = tid; i < total2; i += tg_size) {
      uint r = i / nf2;
      uint c = (i - r * nf2) << 1;
      float2 v = src2[i];
      tg_x[(c << row_shift) | r] = v.x;
      tg_x[((c + 1u) << row_shift) | r] = v.y;
    }
  } else if (tg_size >= 128u && p.num_feat > 64u) {
    uint r_step = tg_size >> 7;
    uint r0 = tid >> 7;
    uint c0 = tid & 127u;
    if (c0 < p.num_feat) {
      for (uint r = r0; r < nrows; r += r_step) {
        tg_x[(c0 << row_shift) | r] = src[(ulong)r * p.ncol + c0];
      }
    }
  } else if (tg_size >= 64u && p.num_feat <= 64u) {
    uint r_step = tg_size >> 6;
    uint r0 = tid >> 6;
    uint c0 = tid & 63u;
    if (c0 < p.num_feat) {
      for (uint r = r0; r < nrows; r += r_step) {
        tg_x[(c0 << row_shift) | r] = src[(ulong)r * p.ncol + c0];
      }
    }
  } else {
    uint ncopy = nrows * p.num_feat;
    for (uint i = tid; i < ncopy; i += tg_size) {
      uint r = i / p.num_feat;
      uint c = i - r * p.num_feat;
      tg_x[(c << row_shift) | r] = src[(ulong)r * p.ncol + c];
    }
  }
}

template <uint DEPTH, uint ROW_SHIFT>
inline float eval_eytz_one_T(
    constant EytzNode8* tree,
    constant float* leaves,
    threadgroup const float* col_base)
{
  uint idx = 1u;
  #pragma unroll
  for (uint d = 0; d < DEPTH; ++d) {
    EytzNode8 node = tree[idx];
    float v = col_base[(node.feat_flag & 0x3FFFu) << ROW_SHIFT];
    idx = (idx << 1) | ((node.feat_flag & 0x4000u) ? (uint)(v > node.val) : (uint)(!(v <= node.val)));
  }
  return leaves[idx & ((1u << DEPTH) - 1u)];
}

template <uint DEPTH, uint ROW_SHIFT>
inline float eval_eytz_ilp8_chunk_T(
    constant EytzNode8* nodes,
    constant float* leaves,
    threadgroup const float* col_base,
    uint t)
{
  constexpr uint STRIDE = 1u << DEPTH;
  constexpr uint MASK = STRIDE - 1u;
  constant EytzNode8* t0 = nodes + (t << DEPTH);
  constant EytzNode8* t1 = nodes + ((t + 1u) << DEPTH);
  constant EytzNode8* t2 = nodes + ((t + 2u) << DEPTH);
  constant EytzNode8* t3 = nodes + ((t + 3u) << DEPTH);
  constant EytzNode8* t4 = nodes + ((t + 4u) << DEPTH);
  constant EytzNode8* t5 = nodes + ((t + 5u) << DEPTH);
  constant EytzNode8* t6 = nodes + ((t + 6u) << DEPTH);
  constant EytzNode8* t7 = nodes + ((t + 7u) << DEPTH);
  uint i0 = 1u, i1 = 1u, i2 = 1u, i3 = 1u, i4 = 1u, i5 = 1u, i6 = 1u, i7 = 1u;
  #pragma unroll
  for (uint d = 0; d < DEPTH; ++d) {
    EytzNode8 n0 = t0[i0]; float v0 = col_base[(n0.feat_flag & 0x3FFFu) << ROW_SHIFT]; i0 = (i0 << 1) | ((n0.feat_flag & 0x4000u) ? (uint)(v0 > n0.val) : (uint)(!(v0 <= n0.val)));
    EytzNode8 n1 = t1[i1]; float v1 = col_base[(n1.feat_flag & 0x3FFFu) << ROW_SHIFT]; i1 = (i1 << 1) | ((n1.feat_flag & 0x4000u) ? (uint)(v1 > n1.val) : (uint)(!(v1 <= n1.val)));
    EytzNode8 n2 = t2[i2]; float v2 = col_base[(n2.feat_flag & 0x3FFFu) << ROW_SHIFT]; i2 = (i2 << 1) | ((n2.feat_flag & 0x4000u) ? (uint)(v2 > n2.val) : (uint)(!(v2 <= n2.val)));
    EytzNode8 n3 = t3[i3]; float v3 = col_base[(n3.feat_flag & 0x3FFFu) << ROW_SHIFT]; i3 = (i3 << 1) | ((n3.feat_flag & 0x4000u) ? (uint)(v3 > n3.val) : (uint)(!(v3 <= n3.val)));
    EytzNode8 n4 = t4[i4]; float v4 = col_base[(n4.feat_flag & 0x3FFFu) << ROW_SHIFT]; i4 = (i4 << 1) | ((n4.feat_flag & 0x4000u) ? (uint)(v4 > n4.val) : (uint)(!(v4 <= n4.val)));
    EytzNode8 n5 = t5[i5]; float v5 = col_base[(n5.feat_flag & 0x3FFFu) << ROW_SHIFT]; i5 = (i5 << 1) | ((n5.feat_flag & 0x4000u) ? (uint)(v5 > n5.val) : (uint)(!(v5 <= n5.val)));
    EytzNode8 n6 = t6[i6]; float v6 = col_base[(n6.feat_flag & 0x3FFFu) << ROW_SHIFT]; i6 = (i6 << 1) | ((n6.feat_flag & 0x4000u) ? (uint)(v6 > n6.val) : (uint)(!(v6 <= n6.val)));
    EytzNode8 n7 = t7[i7]; float v7 = col_base[(n7.feat_flag & 0x3FFFu) << ROW_SHIFT]; i7 = (i7 << 1) | ((n7.feat_flag & 0x4000u) ? (uint)(v7 > n7.val) : (uint)(!(v7 <= n7.val)));
  }
  float s0 = leaves[(t << DEPTH) | (i0 & MASK)] + leaves[((t + 1u) << DEPTH) | (i1 & MASK)]
           + leaves[((t + 2u) << DEPTH) | (i2 & MASK)] + leaves[((t + 3u) << DEPTH) | (i3 & MASK)];
  float s1 = leaves[((t + 4u) << DEPTH) | (i4 & MASK)] + leaves[((t + 5u) << DEPTH) | (i5 & MASK)]
           + leaves[((t + 6u) << DEPTH) | (i6 & MASK)] + leaves[((t + 7u) << DEPTH) | (i7 & MASK)];
  return s0 + s1;
}

template <uint DEPTH>
inline void eytz_1t_ilp8_T128_impl(
    device const float* X,
    constant EytzNode8* nodes,
    constant float* leaves,
    device uint2* out,
    constant InferParams& p,
    threadgroup float* tg_x,
    uint tgid,
    uint tid,
    uint tg_size)
{
  uint base_row = tgid * tg_size;
  uint nrows = (base_row < p.N) ? min(tg_size, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 7u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row_id = base_row + tid;
  if (row_id >= p.N) return;
  threadgroup const float* col_base = tg_x + tid;
  float acc = 0.0f;
  uint end_iter = p.start_iter + p.num_iter;
  uint t = p.start_iter;
  for (; t + 7u < end_iter; t += 8u) {
    acc += eval_eytz_ilp8_chunk_T<DEPTH, 7u>(nodes, leaves, col_base, t);
  }
  for (; t < end_iter; ++t) {
    acc += eval_eytz_one_T<DEPTH, 7u>(nodes + (t << DEPTH), leaves + (t << DEPTH), col_base);
  }
  out[row_id] = finalize_output(float2(acc, 0.0f), p);
}

template <uint DEPTH>
inline void eytz_2t_lockstep_ilp8_T64_impl(
    device const float* X,
    constant EytzNode8* nodes,
    constant float* leaves,
    device uint2* out,
    constant InferParams& p,
    threadgroup float* tg_x,
    threadgroup float* tg_acc,
    uint tgid,
    uint tid,
    uint tg_size)
{
  uint base_row = tgid * 64u;
  uint nrows = (base_row < p.N) ? min(64u, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 6u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint local_r = tid & 63u;
  uint sub = tid >> 6;
  uint row_id = base_row + local_r;
  float acc = 0.0f;
  if (row_id < p.N) {
    threadgroup const float* col_base = tg_x + local_r;
    uint end_iter = p.start_iter + p.num_iter;
    uint t = p.start_iter + (sub << 3);
    for (; t + 7u < end_iter; t += 16u) {
      acc += eval_eytz_ilp8_chunk_T<DEPTH, 6u>(nodes, leaves, col_base, t);
    }
    for (; t < end_iter; t += 16u) {
      uint lim = min(t + 8u, end_iter);
      for (uint k = t; k < lim; ++k) {
        acc += eval_eytz_one_T<DEPTH, 6u>(nodes + (k << DEPTH), leaves + (k << DEPTH), col_base);
      }
    }
  }
  if (sub == 1u) tg_acc[local_r] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sub == 0u && row_id < p.N) {
    acc += tg_acc[local_r];
    out[row_id] = finalize_output(float2(acc, 0.0f), p);
  }
}

template <uint DEPTH>
inline void eytz_4t_lockstep_ilp8_T64_impl(
    device const float* X,
    constant EytzNode8* nodes,
    constant float* leaves,
    device uint2* out,
    constant InferParams& p,
    threadgroup float* tg_x,
    threadgroup float* tg_acc,
    uint tgid,
    uint tid,
    uint tg_size)
{
  uint base_row = tgid * 64u;
  uint nrows = (base_row < p.N) ? min(64u, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 6u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint local_r = tid & 63u;
  uint sub = tid >> 6;
  uint row_id = base_row + local_r;
  float acc = 0.0f;
  if (row_id < p.N) {
    threadgroup const float* col_base = tg_x + local_r;
    uint end_iter = p.start_iter + p.num_iter;
    uint t = p.start_iter + (sub << 3);
    for (; t + 7u < end_iter; t += 32u) {
      acc += eval_eytz_ilp8_chunk_T<DEPTH, 6u>(nodes, leaves, col_base, t);
    }
    for (; t < end_iter; t += 32u) {
      uint lim = min(t + 8u, end_iter);
      for (uint k = t; k < lim; ++k) {
        acc += eval_eytz_one_T<DEPTH, 6u>(nodes + (k << DEPTH), leaves + (k << DEPTH), col_base);
      }
    }
  }
  tg_acc[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sub == 0u && row_id < p.N) {
    float s = acc + tg_acc[local_r + 64u] + tg_acc[local_r + 128u] + tg_acc[local_r + 192u];
    out[row_id] = finalize_output(float2(s, 0.0f), p);
  }
}

template <uint DEPTH>
inline void eytz_8t_lockstep_ilp8_T32_impl(
    device const float* X,
    constant EytzNode8* nodes,
    constant float* leaves,
    device uint2* out,
    constant InferParams& p,
    threadgroup float* tg_x,
    threadgroup float* tg_acc,
    uint tgid,
    uint tid,
    uint tg_size)
{
  uint base_row = tgid * 32u;
  uint nrows = (base_row < p.N) ? min(32u, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 5u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint local_r = tid & 31u;
  uint sub = tid >> 5;
  uint row_id = base_row + local_r;
  float acc = 0.0f;
  if (row_id < p.N) {
    threadgroup const float* col_base = tg_x + local_r;
    uint end_iter = p.start_iter + p.num_iter;
    uint t = p.start_iter + (sub << 3);
    for (; t + 7u < end_iter; t += 64u) {
      acc += eval_eytz_ilp8_chunk_T<DEPTH, 5u>(nodes, leaves, col_base, t);
    }
    for (; t < end_iter; t += 64u) {
      uint lim = min(t + 8u, end_iter);
      for (uint k = t; k < lim; ++k) {
        acc += eval_eytz_one_T<DEPTH, 5u>(nodes + (k << DEPTH), leaves + (k << DEPTH), col_base);
      }
    }
  }
  tg_acc[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sub == 0u && row_id < p.N) {
    float s = acc + tg_acc[local_r + 32u] + tg_acc[local_r + 64u] + tg_acc[local_r + 96u]
            + tg_acc[local_r + 128u] + tg_acc[local_r + 160u] + tg_acc[local_r + 192u] + tg_acc[local_r + 224u];
    out[row_id] = finalize_output(float2(s, 0.0f), p);
  }
}

template <uint DEPTH>
inline void eytz_k_tgxT64_impl(
    device const float* X,
    constant EytzNode8* nodes,
    constant float* leaves,
    device uint2* out,
    constant InferParams& p,
    threadgroup float* tg_x,
    uint tgid,
    uint tid,
    uint tg_size)
{
  uint base_row = tgid * tg_size;
  uint nrows = (base_row < p.N) ? min(tg_size, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 6u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row_id = base_row + tid;
  if (row_id >= p.N) return;
  threadgroup const float* col_base = tg_x + tid;
  uint end_iter = p.start_iter + p.num_iter;
  constexpr uint STRIDE = 1u << DEPTH;
  constexpr uint MASK = STRIDE - 1u;
  for (uint k = 0u; k < p.K; ++k) {
    float acc = 0.0f;
    uint it = p.start_iter;
    for (; it + 7u < end_iter; it += 8u) {
      uint idx0 = (it * p.K + k);
      uint idx1 = ((it + 1u) * p.K + k);
      uint idx2 = ((it + 2u) * p.K + k);
      uint idx3 = ((it + 3u) * p.K + k);
      uint idx4 = ((it + 4u) * p.K + k);
      uint idx5 = ((it + 5u) * p.K + k);
      uint idx6 = ((it + 6u) * p.K + k);
      uint idx7 = ((it + 7u) * p.K + k);
      constant EytzNode8* t0 = nodes + (idx0 << DEPTH);
      constant EytzNode8* t1 = nodes + (idx1 << DEPTH);
      constant EytzNode8* t2 = nodes + (idx2 << DEPTH);
      constant EytzNode8* t3 = nodes + (idx3 << DEPTH);
      constant EytzNode8* t4 = nodes + (idx4 << DEPTH);
      constant EytzNode8* t5 = nodes + (idx5 << DEPTH);
      constant EytzNode8* t6 = nodes + (idx6 << DEPTH);
      constant EytzNode8* t7 = nodes + (idx7 << DEPTH);
      uint i0 = 1u, i1 = 1u, i2 = 1u, i3 = 1u, i4 = 1u, i5 = 1u, i6 = 1u, i7 = 1u;
      #pragma unroll
      for (uint d = 0; d < DEPTH; ++d) {
        EytzNode8 n0 = t0[i0]; float v0 = col_base[(n0.feat_flag & 0x3FFFu) << 6]; i0 = (i0 << 1) | ((n0.feat_flag & 0x4000u) ? (uint)(v0 > n0.val) : (uint)(!(v0 <= n0.val)));
        EytzNode8 n1 = t1[i1]; float v1 = col_base[(n1.feat_flag & 0x3FFFu) << 6]; i1 = (i1 << 1) | ((n1.feat_flag & 0x4000u) ? (uint)(v1 > n1.val) : (uint)(!(v1 <= n1.val)));
        EytzNode8 n2 = t2[i2]; float v2 = col_base[(n2.feat_flag & 0x3FFFu) << 6]; i2 = (i2 << 1) | ((n2.feat_flag & 0x4000u) ? (uint)(v2 > n2.val) : (uint)(!(v2 <= n2.val)));
        EytzNode8 n3 = t3[i3]; float v3 = col_base[(n3.feat_flag & 0x3FFFu) << 6]; i3 = (i3 << 1) | ((n3.feat_flag & 0x4000u) ? (uint)(v3 > n3.val) : (uint)(!(v3 <= n3.val)));
        EytzNode8 n4 = t4[i4]; float v4 = col_base[(n4.feat_flag & 0x3FFFu) << 6]; i4 = (i4 << 1) | ((n4.feat_flag & 0x4000u) ? (uint)(v4 > n4.val) : (uint)(!(v4 <= n4.val)));
        EytzNode8 n5 = t5[i5]; float v5 = col_base[(n5.feat_flag & 0x3FFFu) << 6]; i5 = (i5 << 1) | ((n5.feat_flag & 0x4000u) ? (uint)(v5 > n5.val) : (uint)(!(v5 <= n5.val)));
        EytzNode8 n6 = t6[i6]; float v6 = col_base[(n6.feat_flag & 0x3FFFu) << 6]; i6 = (i6 << 1) | ((n6.feat_flag & 0x4000u) ? (uint)(v6 > n6.val) : (uint)(!(v6 <= n6.val)));
        EytzNode8 n7 = t7[i7]; float v7 = col_base[(n7.feat_flag & 0x3FFFu) << 6]; i7 = (i7 << 1) | ((n7.feat_flag & 0x4000u) ? (uint)(v7 > n7.val) : (uint)(!(v7 <= n7.val)));
      }
      acc += leaves[(idx0 << DEPTH) | (i0 & MASK)] + leaves[(idx1 << DEPTH) | (i1 & MASK)]
           + leaves[(idx2 << DEPTH) | (i2 & MASK)] + leaves[(idx3 << DEPTH) | (i3 & MASK)]
           + leaves[(idx4 << DEPTH) | (i4 & MASK)] + leaves[(idx5 << DEPTH) | (i5 & MASK)]
           + leaves[(idx6 << DEPTH) | (i6 & MASK)] + leaves[(idx7 << DEPTH) | (i7 & MASK)];
    }
    for (; it < end_iter; ++it) {
      uint tidx = it * p.K + k;
      acc += eval_eytz_one_T<DEPTH, 6u>(nodes + (tidx << DEPTH), leaves + (tidx << DEPTH), col_base);
    }
    out[(ulong)row_id * p.K + k] = finalize_output(float2(acc, 0.0f), p);
  }
}

template <uint DEPTH>
inline void eytz_dev_16t_impl(
    device const float* X,
    constant EytzNode8* nodes,
    constant float* leaves,
    device uint2* out,
    constant InferParams& p,
    uint tgid,
    uint tid,
    uint tg_size)
{
  uint rows_per_tg = tg_size >> 4;
  uint row_id = tgid * rows_per_tg + (tid >> 4);
  if (row_id >= p.N) return;
  uint sub = tid & 15u;
  device const float* row = X + (ulong)row_id * p.ncol;
  float acc = 0.0f;
  uint end_iter = p.start_iter + p.num_iter;
  constexpr uint STRIDE = 1u << DEPTH;
  constexpr uint MASK = STRIDE - 1u;
  for (uint t = p.start_iter + sub; t < end_iter; t += 16u) {
    constant EytzNode8* tt = nodes + (t << DEPTH);
    uint idx = 1u;
    #pragma unroll
    for (uint d = 0; d < DEPTH; ++d) {
      EytzNode8 node = tt[idx];
      float v = row[node.feat_flag & 0x3FFFu];
      idx = (idx << 1) | ((node.feat_flag & 0x4000u) ? (uint)(v > node.val) : (uint)(!(v <= node.val)));
    }
    acc += leaves[(t << DEPTH) | (idx & MASK)];
  }
  acc += simd_shuffle_xor(acc, 8);
  acc += simd_shuffle_xor(acc, 4);
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 1);
  if (sub == 0u) out[row_id] = finalize_output(float2(acc, 0.0f), p);
}

kernel void eytz6_1t_ilp8_T128(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    constant float* leaves [[buffer(2)]], device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_1t_ilp8_T128_impl<6u>(X, nodes, leaves, out, p, tg_x, tgid, tid, tg_size);
}
kernel void eytz8_1t_ilp8_T128(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    constant float* leaves [[buffer(2)]], device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_1t_ilp8_T128_impl<8u>(X, nodes, leaves, out, p, tg_x, tgid, tid, tg_size);
}

kernel void eytz6_2t_lockstep_ilp8_T64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    constant float* leaves [[buffer(2)]], device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  threadgroup float tg_acc[64];
  eytz_2t_lockstep_ilp8_T64_impl<6u>(X, nodes, leaves, out, p, tg_x, tg_acc, tgid, tid, tg_size);
}
kernel void eytz8_2t_lockstep_ilp8_T64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    constant float* leaves [[buffer(2)]], device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  threadgroup float tg_acc[64];
  eytz_2t_lockstep_ilp8_T64_impl<8u>(X, nodes, leaves, out, p, tg_x, tg_acc, tgid, tid, tg_size);
}

kernel void eytz6_4t_lockstep_ilp8_T64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    constant float* leaves [[buffer(2)]], device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  threadgroup float tg_acc[256];
  eytz_4t_lockstep_ilp8_T64_impl<6u>(X, nodes, leaves, out, p, tg_x, tg_acc, tgid, tid, tg_size);
}
kernel void eytz8_4t_lockstep_ilp8_T64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    constant float* leaves [[buffer(2)]], device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  threadgroup float tg_acc[256];
  eytz_4t_lockstep_ilp8_T64_impl<8u>(X, nodes, leaves, out, p, tg_x, tg_acc, tgid, tid, tg_size);
}

kernel void eytz6_8t_lockstep_ilp8_T32(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    constant float* leaves [[buffer(2)]], device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  threadgroup float tg_acc[256];
  eytz_8t_lockstep_ilp8_T32_impl<6u>(X, nodes, leaves, out, p, tg_x, tg_acc, tgid, tid, tg_size);
}
kernel void eytz8_8t_lockstep_ilp8_T32(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    constant float* leaves [[buffer(2)]], device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  threadgroup float tg_acc[256];
  eytz_8t_lockstep_ilp8_T32_impl<8u>(X, nodes, leaves, out, p, tg_x, tg_acc, tgid, tid, tg_size);
}

kernel void eytz6_k_tgxT64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    constant float* leaves [[buffer(2)]], device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_k_tgxT64_impl<6u>(X, nodes, leaves, out, p, tg_x, tgid, tid, tg_size);
}
kernel void eytz8_k_tgxT64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    constant float* leaves [[buffer(2)]], device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_k_tgxT64_impl<8u>(X, nodes, leaves, out, p, tg_x, tgid, tid, tg_size);
}

kernel void eytz6_dev_16t(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    constant float* leaves [[buffer(2)]], device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  eytz_dev_16t_impl<6u>(X, nodes, leaves, out, p, tgid, tid, tg_size);
}
kernel void eytz8_dev_16t(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    constant float* leaves [[buffer(2)]], device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  eytz_dev_16t_impl<8u>(X, nodes, leaves, out, p, tgid, tid, tg_size);
}

inline uint step_n8_branchless_T64(TreeNode8 node, threadgroup const float* col_base, uint idx) {
  float v = col_base[(node.feat_flag & 0x3FFFu) << 6];
  uint r = (node.feat_flag & 0x4000u) ? (uint)(v > node.val) : (uint)(!(v <= node.val));
  return (node.feat_flag & 0x8000u) ? idx : ((uint)node.left + r);
}

inline float finish_n8_T64(device const TreeNode8* tree, threadgroup const float* col_base, uint idx) {
  for (;;) {
    TreeNode8 node = tree[idx];
    if (node.feat_flag & 0x8000u) return node.val;
    float v = col_base[(node.feat_flag & 0x3FFFu) << 6];
    idx = (uint)node.left + ((node.feat_flag & 0x4000u) ? (uint)(v > node.val) : (uint)(!(v <= node.val)));
  }
}

// General TreeNode8 lockstep fallback (max_depth > 8 or >4096 trees), 64 rows/TG, 2T or 4T (tg_size 128 or 256)
kernel void infer_n8_fast_lockstep_ilp8_tgxT64(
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
  threadgroup float tg_acc[256];
  uint base_row = tgid * 64u;
  uint nrows = (base_row < p.N) ? min(64u, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 6u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint local_r = tid & 63u;
  uint sub = tid >> 6;
  uint n_sub = tg_size >> 6; // 2 or 4
  uint t_step = n_sub << 3;  // 16 or 32
  uint row_id = base_row + local_r;
  float acc = 0.0f;
  if (row_id < p.N) {
    threadgroup const float* col_base = tg_x + local_r;
    uint end_iter = p.start_iter + p.num_iter;
    uint t = p.start_iter + (sub << 3);
    for (; t + 7u < end_iter; t += t_step) {
      device const TreeNode8* t0 = nodes + tree_offsets[t];
      device const TreeNode8* t1 = nodes + tree_offsets[t + 1u];
      device const TreeNode8* t2 = nodes + tree_offsets[t + 2u];
      device const TreeNode8* t3 = nodes + tree_offsets[t + 3u];
      device const TreeNode8* t4 = nodes + tree_offsets[t + 4u];
      device const TreeNode8* t5 = nodes + tree_offsets[t + 5u];
      device const TreeNode8* t6 = nodes + tree_offsets[t + 6u];
      device const TreeNode8* t7 = nodes + tree_offsets[t + 7u];
      uint i0 = 0u, i1 = 0u, i2 = 0u, i3 = 0u, i4 = 0u, i5 = 0u, i6 = 0u, i7 = 0u;
      #pragma unroll
      for (uint d = 0; d < 8u; ++d) {
        i0 = step_n8_branchless_T64(t0[i0], col_base, i0);
        i1 = step_n8_branchless_T64(t1[i1], col_base, i1);
        i2 = step_n8_branchless_T64(t2[i2], col_base, i2);
        i3 = step_n8_branchless_T64(t3[i3], col_base, i3);
        i4 = step_n8_branchless_T64(t4[i4], col_base, i4);
        i5 = step_n8_branchless_T64(t5[i5], col_base, i5);
        i6 = step_n8_branchless_T64(t6[i6], col_base, i6);
        i7 = step_n8_branchless_T64(t7[i7], col_base, i7);
      }
      acc += finish_n8_T64(t0, col_base, i0) + finish_n8_T64(t1, col_base, i1)
           + finish_n8_T64(t2, col_base, i2) + finish_n8_T64(t3, col_base, i3)
           + finish_n8_T64(t4, col_base, i4) + finish_n8_T64(t5, col_base, i5)
           + finish_n8_T64(t6, col_base, i6) + finish_n8_T64(t7, col_base, i7);
    }
    for (; t < end_iter; t += t_step) {
      uint lim = min(t + 8u, end_iter);
      for (uint k = t; k < lim; ++k) {
        acc += finish_n8_T64(nodes + tree_offsets[k], col_base, 0u);
      }
    }
  }
  tg_acc[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sub == 0u && row_id < p.N) {
    float s = acc + tg_acc[local_r + 64u];
    if (n_sub == 4u) {
      s += tg_acc[local_r + 128u] + tg_acc[local_r + 192u];
    }
    out[row_id] = finalize_output(float2(s, 0.0f), p);
  }
}

// ---- TreeNode16 Kernels (float32) ----

kernel void infer_n16_f32_det_1t(
    device const float* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device ulong* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
  ulong total_tasks = (ulong)p.N * p.K;
  if ((ulong)gid >= total_tasks) return;
  uint row_id = gid / p.K;
  uint k = gid - row_id * p.K;
  device const float* row = X + (ulong)row_id * p.ncol;
  ulong acc = 0ul;
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter; it < end_iter; ++it) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n16_f32(nodes + tree_offsets[t], cat_words, row, dummy_leaf);
    acc = f64_add_bits(acc, leaf_f64[gleaf]);
  }
  out[gid] = acc;
}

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

kernel void infer_n16_f64_det_1t(
    device const uint2* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device ulong* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
  ulong total_tasks = (ulong)p.N * p.K;
  if ((ulong)gid >= total_tasks) return;
  uint row_id = gid / p.K;
  uint k = gid - row_id * p.K;
  device const uint2* row = X + (ulong)row_id * p.ncol;
  ulong acc = 0ul;
  uint end_iter = p.start_iter + p.num_iter;
  for (uint it = p.start_iter; it < end_iter; ++it) {
    uint t = it * p.K + k;
    uint dummy_leaf = 0u;
    uint gleaf = eval_tree_n16_f64(nodes + tree_offsets[t], cat_words, row, p.zero_lo, p.zero_hi, dummy_leaf);
    acc = f64_add_bits(acc, leaf_f64[gleaf]);
  }
  out[gid] = acc;
}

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

// ---- Column-Major to Row-Major Tiled Transpose Kernels ----

kernel void transpose_colmajor_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TransposeParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
  threadgroup float tile[32][33];
  uint tile_r = tgid.x * 32u;
  uint tile_c = tgid.y * 32u;
  uint r = tile_r + tid.x;
  for (uint j = 0u; j < 32u; j += 8u) {
    uint c = tile_c + tid.y + j;
    if (r < p.nrow && c < p.ncol) {
      tile[tid.x][tid.y + j] = src[(ulong)c * p.src_col_stride + p.src_row_offset + r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c_out = tile_c + tid.x;
  for (uint j = 0u; j < 32u; j += 8u) {
    uint r_out = tile_r + tid.y + j;
    if (r_out < p.nrow && c_out < p.ncol) {
      dst[(ulong)r_out * p.ncol + c_out] = tile[tid.y + j][tid.x];
    }
  }
}

kernel void transpose_colmajor_f64(
    device const uint2* src [[buffer(0)]],
    device uint2* dst [[buffer(1)]],
    constant TransposeParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
  threadgroup uint2 tile[16][17];
  uint tile_r = tgid.x * 16u;
  uint tile_c = tgid.y * 16u;
  uint r = tile_r + tid.x;
  uint c = tile_c + tid.y;
  if (r < p.nrow && c < p.ncol) {
    tile[tid.x][tid.y] = src[(ulong)c * p.src_col_stride + p.src_row_offset + r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c_out = tile_c + tid.x;
  uint r_out = tile_r + tid.y;
  if (r_out < p.nrow && c_out < p.ncol) {
    dst[(ulong)r_out * p.ncol + c_out] = tile[tid.y][tid.x];
  }
}

// ---- Fast Bit-Exact Deterministic Kernels (Eytzinger + TreeNode8 TG-staged) ----

template <uint DEPTH, uint ROW_SHIFT>
inline ulong eval_eytz_det_one_T(
    constant EytzNode8* tree,
    device const ulong* leaves_f64,
    threadgroup const float* col_base)
{
  uint idx = 1u;
  #pragma unroll
  for (uint d = 0u; d < DEPTH; ++d) {
    EytzNode8 node = tree[idx];
    float v = col_base[(node.feat_flag & 0x3FFFu) << ROW_SHIFT];
    uint go_right = f32_go_right_exact(v, node.val, (node.feat_flag & 0x4000u) != 0u);
    idx = (idx << 1) | go_right;
  }
  return leaves_f64[idx & ((1u << DEPTH) - 1u)];
}

template <uint DEPTH, uint ROW_SHIFT>
inline void eytz_det_1t_ilp8_T_impl(
    device const float* X,
    constant EytzNode8* nodes,
    device const ulong* leaves_f64,
    device ulong* out,
    constant InferParams& p,
    threadgroup float* tg_x,
    uint tgid,
    uint tid,
    uint tg_size)
{
  constexpr uint ROWS_PER_TG = 1u << ROW_SHIFT;
  constexpr uint MASK = (1u << DEPTH) - 1u;
  uint base_row = tgid * ROWS_PER_TG;
  uint nrows = (base_row < p.N) ? min(ROWS_PER_TG, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, ROW_SHIFT, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row_id = base_row + tid;
  if (row_id >= p.N) return;
  threadgroup const float* col_base = tg_x + tid;
  ulong acc = 0ul;
  uint end_iter = p.start_iter + p.num_iter;
  uint t = p.start_iter;
  for (; t + 7u < end_iter; t += 8u) {
    constant EytzNode8* t0 = nodes + (t << DEPTH);
    constant EytzNode8* t1 = nodes + ((t + 1u) << DEPTH);
    constant EytzNode8* t2 = nodes + ((t + 2u) << DEPTH);
    constant EytzNode8* t3 = nodes + ((t + 3u) << DEPTH);
    constant EytzNode8* t4 = nodes + ((t + 4u) << DEPTH);
    constant EytzNode8* t5 = nodes + ((t + 5u) << DEPTH);
    constant EytzNode8* t6 = nodes + ((t + 6u) << DEPTH);
    constant EytzNode8* t7 = nodes + ((t + 7u) << DEPTH);
    uint i0 = 1u, i1 = 1u, i2 = 1u, i3 = 1u, i4 = 1u, i5 = 1u, i6 = 1u, i7 = 1u;
    #pragma unroll
    for (uint d = 0u; d < DEPTH; ++d) {
      EytzNode8 n0 = t0[i0]; i0 = (i0 << 1) | f32_go_right_exact(col_base[(n0.feat_flag & 0x3FFFu) << ROW_SHIFT], n0.val, (n0.feat_flag & 0x4000u) != 0u);
      EytzNode8 n1 = t1[i1]; i1 = (i1 << 1) | f32_go_right_exact(col_base[(n1.feat_flag & 0x3FFFu) << ROW_SHIFT], n1.val, (n1.feat_flag & 0x4000u) != 0u);
      EytzNode8 n2 = t2[i2]; i2 = (i2 << 1) | f32_go_right_exact(col_base[(n2.feat_flag & 0x3FFFu) << ROW_SHIFT], n2.val, (n2.feat_flag & 0x4000u) != 0u);
      EytzNode8 n3 = t3[i3]; i3 = (i3 << 1) | f32_go_right_exact(col_base[(n3.feat_flag & 0x3FFFu) << ROW_SHIFT], n3.val, (n3.feat_flag & 0x4000u) != 0u);
      EytzNode8 n4 = t4[i4]; i4 = (i4 << 1) | f32_go_right_exact(col_base[(n4.feat_flag & 0x3FFFu) << ROW_SHIFT], n4.val, (n4.feat_flag & 0x4000u) != 0u);
      EytzNode8 n5 = t5[i5]; i5 = (i5 << 1) | f32_go_right_exact(col_base[(n5.feat_flag & 0x3FFFu) << ROW_SHIFT], n5.val, (n5.feat_flag & 0x4000u) != 0u);
      EytzNode8 n6 = t6[i6]; i6 = (i6 << 1) | f32_go_right_exact(col_base[(n6.feat_flag & 0x3FFFu) << ROW_SHIFT], n6.val, (n6.feat_flag & 0x4000u) != 0u);
      EytzNode8 n7 = t7[i7]; i7 = (i7 << 1) | f32_go_right_exact(col_base[(n7.feat_flag & 0x3FFFu) << ROW_SHIFT], n7.val, (n7.feat_flag & 0x4000u) != 0u);
    }
    acc = f64_add_bits(acc, leaves_f64[(t << DEPTH) | (i0 & MASK)]);
    acc = f64_add_bits(acc, leaves_f64[((t + 1u) << DEPTH) | (i1 & MASK)]);
    acc = f64_add_bits(acc, leaves_f64[((t + 2u) << DEPTH) | (i2 & MASK)]);
    acc = f64_add_bits(acc, leaves_f64[((t + 3u) << DEPTH) | (i3 & MASK)]);
    acc = f64_add_bits(acc, leaves_f64[((t + 4u) << DEPTH) | (i4 & MASK)]);
    acc = f64_add_bits(acc, leaves_f64[((t + 5u) << DEPTH) | (i5 & MASK)]);
    acc = f64_add_bits(acc, leaves_f64[((t + 6u) << DEPTH) | (i6 & MASK)]);
    acc = f64_add_bits(acc, leaves_f64[((t + 7u) << DEPTH) | (i7 & MASK)]);
  }
  for (; t < end_iter; ++t) {
    acc = f64_add_bits(acc, eval_eytz_det_one_T<DEPTH, ROW_SHIFT>(
        nodes + (t << DEPTH), leaves_f64 + (t << DEPTH), col_base));
  }
  out[row_id] = acc;
}

kernel void eytz6_det_1t_ilp8_T128(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_det_1t_ilp8_T_impl<6u, 7u>(X, nodes, leaves_f64, out, p, tg_x, tgid, tid, tg_size);
}
kernel void eytz8_det_1t_ilp8_T128(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_det_1t_ilp8_T_impl<8u, 7u>(X, nodes, leaves_f64, out, p, tg_x, tgid, tid, tg_size);
}
kernel void eytz6_det_1t_ilp8_T64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_det_1t_ilp8_T_impl<6u, 6u>(X, nodes, leaves_f64, out, p, tg_x, tgid, tid, tg_size);
}
kernel void eytz8_det_1t_ilp8_T64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_det_1t_ilp8_T_impl<8u, 6u>(X, nodes, leaves_f64, out, p, tg_x, tgid, tid, tg_size);
}
kernel void eytz6_det_1t_ilp8_T32(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_det_1t_ilp8_T_impl<6u, 5u>(X, nodes, leaves_f64, out, p, tg_x, tgid, tid, tg_size);
}
kernel void eytz8_det_1t_ilp8_T32(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_det_1t_ilp8_T_impl<8u, 5u>(X, nodes, leaves_f64, out, p, tg_x, tgid, tid, tg_size);
}

// 4T per row (tg_size=256), 64 rows/TG, branchless Eytzinger ILP=4 + strict ascending f64_add_bits.
template <uint DEPTH>
inline void eytz_det_4t_ilp4_T64_impl(
    device const float* X,
    constant EytzNode8* nodes,
    device const ulong* leaves_f64,
    device ulong* out,
    constant InferParams& p,
    threadgroup float* tg_x,
    threadgroup ulong* tg_leaves,
    uint tgid,
    uint tid,
    uint tg_size)
{
  constexpr uint MASK = (1u << DEPTH) - 1u;
  uint base_row = tgid * 64u;
  uint nrows = (base_row < p.N) ? min(64u, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 6u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint local_r = tid & 63u;
  uint sub = tid >> 6;  // 0..3
  uint row_id = base_row + local_r;
  bool active = (row_id < p.N);
  threadgroup const float* col_base = tg_x + local_r;
  ulong acc = 0ul;
  uint end_iter = p.start_iter + p.num_iter;
  uint t = p.start_iter;

  for (; t + 15u < end_iter; t += 16u) {
    if (active) {
      uint tb = t + (sub << 2);
      constant EytzNode8* t0 = nodes + (tb << DEPTH);
      constant EytzNode8* t1 = nodes + ((tb + 1u) << DEPTH);
      constant EytzNode8* t2 = nodes + ((tb + 2u) << DEPTH);
      constant EytzNode8* t3 = nodes + ((tb + 3u) << DEPTH);
      uint i0 = 1u, i1 = 1u, i2 = 1u, i3 = 1u;
      #pragma unroll
      for (uint d = 0u; d < DEPTH; ++d) {
        EytzNode8 n0 = t0[i0]; i0 = (i0 << 1) | f32_go_right_exact(col_base[(n0.feat_flag & 0x3FFFu) << 6], n0.val, (n0.feat_flag & 0x4000u) != 0u);
        EytzNode8 n1 = t1[i1]; i1 = (i1 << 1) | f32_go_right_exact(col_base[(n1.feat_flag & 0x3FFFu) << 6], n1.val, (n1.feat_flag & 0x4000u) != 0u);
        EytzNode8 n2 = t2[i2]; i2 = (i2 << 1) | f32_go_right_exact(col_base[(n2.feat_flag & 0x3FFFu) << 6], n2.val, (n2.feat_flag & 0x4000u) != 0u);
        EytzNode8 n3 = t3[i3]; i3 = (i3 << 1) | f32_go_right_exact(col_base[(n3.feat_flag & 0x3FFFu) << 6], n3.val, (n3.feat_flag & 0x4000u) != 0u);
      }
      ulong v0 = leaves_f64[(tb << DEPTH) | (i0 & MASK)];
      ulong v1 = leaves_f64[((tb + 1u) << DEPTH) | (i1 & MASK)];
      ulong v2 = leaves_f64[((tb + 2u) << DEPTH) | (i2 & MASK)];
      ulong v3 = leaves_f64[((tb + 3u) << DEPTH) | (i3 & MASK)];
      if (sub == 0u) {
        acc = f64_add_bits(acc, v0);
        acc = f64_add_bits(acc, v1);
        acc = f64_add_bits(acc, v2);
        acc = f64_add_bits(acc, v3);
      } else {
        uint off = local_r * 12u + ((sub - 1u) << 2);
        tg_leaves[off]      = v0;
        tg_leaves[off + 1u] = v1;
        tg_leaves[off + 2u] = v2;
        tg_leaves[off + 3u] = v3;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active && sub == 0u) {
      uint off = local_r * 12u;
      acc = f64_add_bits(acc, tg_leaves[off]);
      acc = f64_add_bits(acc, tg_leaves[off + 1u]);
      acc = f64_add_bits(acc, tg_leaves[off + 2u]);
      acc = f64_add_bits(acc, tg_leaves[off + 3u]);
      acc = f64_add_bits(acc, tg_leaves[off + 4u]);
      acc = f64_add_bits(acc, tg_leaves[off + 5u]);
      acc = f64_add_bits(acc, tg_leaves[off + 6u]);
      acc = f64_add_bits(acc, tg_leaves[off + 7u]);
      acc = f64_add_bits(acc, tg_leaves[off + 8u]);
      acc = f64_add_bits(acc, tg_leaves[off + 9u]);
      acc = f64_add_bits(acc, tg_leaves[off + 10u]);
      acc = f64_add_bits(acc, tg_leaves[off + 11u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (active && sub == 0u) {
    for (; t < end_iter; ++t) {
      constant EytzNode8* tr = nodes + (t << DEPTH);
      uint idx = 1u;
      #pragma unroll
      for (uint d = 0u; d < DEPTH; ++d) {
        EytzNode8 n = tr[idx];
        idx = (idx << 1) | f32_go_right_exact(col_base[(n.feat_flag & 0x3FFFu) << 6], n.val, (n.feat_flag & 0x4000u) != 0u);
      }
      acc = f64_add_bits(acc, leaves_f64[(t << DEPTH) | (idx & MASK)]);
    }
    out[row_id] = acc;
  }
}

kernel void eytz6_det_4t_ilp4_T64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  threadgroup ulong tg_leaves[64 * 12];
  eytz_det_4t_ilp4_T64_impl<6u>(X, nodes, leaves_f64, out, p, tg_x, tg_leaves, tgid, tid, tg_size);
}

kernel void eytz8_det_4t_ilp4_T64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  threadgroup ulong tg_leaves[64 * 12];
  eytz_det_4t_ilp4_T64_impl<8u>(X, nodes, leaves_f64, out, p, tg_x, tg_leaves, tgid, tid, tg_size);
}

template <uint DEPTH>
inline void eytz_k_det_tgxT64_impl(
    device const float* X,
    constant EytzNode8* nodes,
    device const ulong* leaves_f64,
    device ulong* out,
    constant InferParams& p,
    threadgroup float* tg_x,
    uint tgid,
    uint tid,
    uint tg_size)
{
  constexpr uint MASK = (1u << DEPTH) - 1u;
  uint base_row = tgid * tg_size;
  uint nrows = (base_row < p.N) ? min(tg_size, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 6u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row_id = base_row + tid;
  if (row_id >= p.N) return;
  threadgroup const float* col_base = tg_x + tid;
  uint end_iter = p.start_iter + p.num_iter;
  for (uint k = 0u; k < p.K; ++k) {
    ulong acc = 0ul;
    uint it = p.start_iter;
    for (; it + 3u < end_iter; it += 4u) {
      uint idx0 = it * p.K + k;
      uint idx1 = (it + 1u) * p.K + k;
      uint idx2 = (it + 2u) * p.K + k;
      uint idx3 = (it + 3u) * p.K + k;
      constant EytzNode8* t0 = nodes + (idx0 << DEPTH);
      constant EytzNode8* t1 = nodes + (idx1 << DEPTH);
      constant EytzNode8* t2 = nodes + (idx2 << DEPTH);
      constant EytzNode8* t3 = nodes + (idx3 << DEPTH);
      uint i0 = 1u, i1 = 1u, i2 = 1u, i3 = 1u;
      #pragma unroll
      for (uint d = 0u; d < DEPTH; ++d) {
        EytzNode8 n0 = t0[i0]; i0 = (i0 << 1) | f32_go_right_exact(col_base[(n0.feat_flag & 0x3FFFu) << 6], n0.val, (n0.feat_flag & 0x4000u) != 0u);
        EytzNode8 n1 = t1[i1]; i1 = (i1 << 1) | f32_go_right_exact(col_base[(n1.feat_flag & 0x3FFFu) << 6], n1.val, (n1.feat_flag & 0x4000u) != 0u);
        EytzNode8 n2 = t2[i2]; i2 = (i2 << 1) | f32_go_right_exact(col_base[(n2.feat_flag & 0x3FFFu) << 6], n2.val, (n2.feat_flag & 0x4000u) != 0u);
        EytzNode8 n3 = t3[i3]; i3 = (i3 << 1) | f32_go_right_exact(col_base[(n3.feat_flag & 0x3FFFu) << 6], n3.val, (n3.feat_flag & 0x4000u) != 0u);
      }
      acc = f64_add_bits(acc, leaves_f64[(idx0 << DEPTH) | (i0 & MASK)]);
      acc = f64_add_bits(acc, leaves_f64[(idx1 << DEPTH) | (i1 & MASK)]);
      acc = f64_add_bits(acc, leaves_f64[(idx2 << DEPTH) | (i2 & MASK)]);
      acc = f64_add_bits(acc, leaves_f64[(idx3 << DEPTH) | (i3 & MASK)]);
    }
    for (; it < end_iter; ++it) {
      uint tidx = it * p.K + k;
      acc = f64_add_bits(acc, eval_eytz_det_one_T<DEPTH, 6u>(
          nodes + (tidx << DEPTH), leaves_f64 + (tidx << DEPTH), col_base));
    }
    out[(ulong)row_id * p.K + k] = acc;
  }
}

kernel void eytz6_k_det_tgxT64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_k_det_tgxT64_impl<6u>(X, nodes, leaves_f64, out, p, tg_x, tgid, tid, tg_size);
}
kernel void eytz8_k_det_tgxT64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_k_det_tgxT64_impl<8u>(X, nodes, leaves_f64, out, p, tg_x, tgid, tid, tg_size);
}

inline uint finish_n8_gleaf_T64(device const TreeNode8* tree, threadgroup const float* col_base, uint idx) {
  for (;;) {
    TreeNode8 node = tree[idx];
    if (node.feat_flag & 0x8000u) return as_type<uint>(node.val);
    float v = col_base[(node.feat_flag & 0x3FFFu) << 6];
    idx = (uint)node.left + ((node.feat_flag & 0x4000u) ? (uint)(v > node.val) : (uint)(!(v <= node.val)));
  }
}

inline uint step_n8_branchless_T32(TreeNode8 node, threadgroup const float* col_base, uint idx) {
  float v = col_base[(node.feat_flag & 0x3FFFu) << 5];
  uint r = (node.feat_flag & 0x4000u) ? (uint)(v > node.val) : (uint)(!(v <= node.val));
  return (node.feat_flag & 0x8000u) ? idx : ((uint)node.left + r);
}

inline uint finish_n8_local_leaf_T32(device const TreeNode8* tree, threadgroup const float* col_base, uint idx) {
  for (;;) {
    TreeNode8 node = tree[idx];
    if (node.feat_flag & 0x8000u) return (uint)node.left;
    float v = col_base[(node.feat_flag & 0x3FFFu) << 5];
    idx = (uint)node.left + ((node.feat_flag & 0x4000u) ? (uint)(v > node.val) : (uint)(!(v <= node.val)));
  }
}

// 4T per row (tg_size=256), 64 rows/TG, ILP=4 unrolled branchless + strict ascending-order f64_add_bits.
kernel void infer_n8_det_ilp4_tgxT64(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device ulong* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup float tg_x[4096];
  threadgroup ulong tg_leaves[64 * 12];
  uint base_row = tgid * 64u;
  uint nrows = (base_row < p.N) ? min(64u, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 6u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint local_r = tid & 63u;
  uint sub = tid >> 6;  // 0..3
  uint row_id = base_row + local_r;
  bool active = (row_id < p.N);
  threadgroup const float* col_base = tg_x + local_r;
  ulong acc = 0ul;
  uint end_iter = p.start_iter + p.num_iter;
  uint t = p.start_iter;

  for (; t + 15u < end_iter; t += 16u) {
    if (active) {
      uint tb = t + (sub << 2);
      device const TreeNode8* t0 = nodes + tree_offsets[tb];
      device const TreeNode8* t1 = nodes + tree_offsets[tb + 1u];
      device const TreeNode8* t2 = nodes + tree_offsets[tb + 2u];
      device const TreeNode8* t3 = nodes + tree_offsets[tb + 3u];
      uint i0 = 0u, i1 = 0u, i2 = 0u, i3 = 0u;
      #pragma unroll
      for (uint d = 0u; d < 8u; ++d) {
        i0 = step_n8_branchless_T64(t0[i0], col_base, i0);
        i1 = step_n8_branchless_T64(t1[i1], col_base, i1);
        i2 = step_n8_branchless_T64(t2[i2], col_base, i2);
        i3 = step_n8_branchless_T64(t3[i3], col_base, i3);
      }
      ulong v0 = leaf_f64[finish_n8_gleaf_T64(t0, col_base, i0)];
      ulong v1 = leaf_f64[finish_n8_gleaf_T64(t1, col_base, i1)];
      ulong v2 = leaf_f64[finish_n8_gleaf_T64(t2, col_base, i2)];
      ulong v3 = leaf_f64[finish_n8_gleaf_T64(t3, col_base, i3)];
      if (sub == 0u) {
        acc = f64_add_bits(acc, v0);
        acc = f64_add_bits(acc, v1);
        acc = f64_add_bits(acc, v2);
        acc = f64_add_bits(acc, v3);
      } else {
        uint off = local_r * 12u + ((sub - 1u) << 2);
        tg_leaves[off]      = v0;
        tg_leaves[off + 1u] = v1;
        tg_leaves[off + 2u] = v2;
        tg_leaves[off + 3u] = v3;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active && sub == 0u) {
      uint off = local_r * 12u;
      acc = f64_add_bits(acc, tg_leaves[off]);
      acc = f64_add_bits(acc, tg_leaves[off + 1u]);
      acc = f64_add_bits(acc, tg_leaves[off + 2u]);
      acc = f64_add_bits(acc, tg_leaves[off + 3u]);
      acc = f64_add_bits(acc, tg_leaves[off + 4u]);
      acc = f64_add_bits(acc, tg_leaves[off + 5u]);
      acc = f64_add_bits(acc, tg_leaves[off + 6u]);
      acc = f64_add_bits(acc, tg_leaves[off + 7u]);
      acc = f64_add_bits(acc, tg_leaves[off + 8u]);
      acc = f64_add_bits(acc, tg_leaves[off + 9u]);
      acc = f64_add_bits(acc, tg_leaves[off + 10u]);
      acc = f64_add_bits(acc, tg_leaves[off + 11u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (active && sub == 0u) {
    for (; t < end_iter; ++t) {
      acc = f64_add_bits(acc, leaf_f64[finish_n8_gleaf_T64(nodes + tree_offsets[t], col_base, 0u)]);
    }
    out[row_id] = acc;
  }
}

// ---- Tiled Coalesced pred_leaf Kernels (32 rows x 32 trees, ILP=4 uniform tree per SIMD group) ----

kernel void infer_leaf_n8_tiled_tgx32(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
  uint tid = tid2.x;
  uint tg_size = tg_size2.x;
  threadgroup float tg_x[4096];
  threadgroup uint tg_leaf[32 * 33];
  uint base_row = tgid.y * 32u;
  uint nrows = (base_row < p.N) ? min(32u, p.N - base_row) : 0u;
  if (nrows == 0u) return;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 5u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint tree_begin = tgid.x * p.trees_per_tg;
  uint tree_end = min(p.total_trees, tree_begin + p.trees_per_tg);
  uint base_tree_offset = p.start_iter * p.K;
  threadgroup const float* col_base = tg_x + lane;

  for (uint t0 = tree_begin; t0 < tree_end; t0 += 32u) {
    uint nt = min(32u, tree_end - t0);
    if (lane < nrows) {
      uint lt0 = sg << 2;
      if (lt0 + 3u < nt) {
        device const TreeNode8* tr0 = nodes + tree_offsets[base_tree_offset + t0 + lt0];
        device const TreeNode8* tr1 = nodes + tree_offsets[base_tree_offset + t0 + lt0 + 1u];
        device const TreeNode8* tr2 = nodes + tree_offsets[base_tree_offset + t0 + lt0 + 2u];
        device const TreeNode8* tr3 = nodes + tree_offsets[base_tree_offset + t0 + lt0 + 3u];
        uint i0 = 0u, i1 = 0u, i2 = 0u, i3 = 0u;
        #pragma unroll
        for (uint d = 0u; d < 8u; ++d) {
          i0 = step_n8_branchless_T32(tr0[i0], col_base, i0);
          i1 = step_n8_branchless_T32(tr1[i1], col_base, i1);
          i2 = step_n8_branchless_T32(tr2[i2], col_base, i2);
          i3 = step_n8_branchless_T32(tr3[i3], col_base, i3);
        }
        uint row_off = lane * 33u + lt0;
        tg_leaf[row_off]      = finish_n8_local_leaf_T32(tr0, col_base, i0);
        tg_leaf[row_off + 1u] = finish_n8_local_leaf_T32(tr1, col_base, i1);
        tg_leaf[row_off + 2u] = finish_n8_local_leaf_T32(tr2, col_base, i2);
        tg_leaf[row_off + 3u] = finish_n8_local_leaf_T32(tr3, col_base, i3);
      } else {
        for (uint lt = lt0; lt < min(lt0 + 4u, nt); ++lt) {
          tg_leaf[lane * 33u + lt] = finish_n8_local_leaf_T32(
              nodes + tree_offsets[base_tree_offset + t0 + lt], col_base, 0u);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < nt) {
      for (uint r = sg; r < nrows; r += 8u) {
        out[(ulong)(base_row + r) * p.total_trees + (t0 + lane)] = uint_to_fp64_bits(tg_leaf[r * 33u + lane]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void infer_leaf_n8_tiled(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device uint2* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
  uint tid = tid2.x;
  threadgroup uint tg_leaf[32 * 33];
  uint base_row = tgid.y * 32u;
  uint nrows = (base_row < p.N) ? min(32u, p.N - base_row) : 0u;
  if (nrows == 0u) return;

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint tree_begin = tgid.x * p.trees_per_tg;
  uint tree_end = min(p.total_trees, tree_begin + p.trees_per_tg);
  uint base_tree_offset = p.start_iter * p.K;
  device const float* row = X + (ulong)(base_row + lane) * p.ncol;

  for (uint t0 = tree_begin; t0 < tree_end; t0 += 32u) {
    uint nt = min(32u, tree_end - t0);
    if (lane < nrows) {
      for (uint lt = sg; lt < nt; lt += 8u) {
        uint local_leaf = 0u;
        eval_tree_n8_leaf_idx(nodes + tree_offsets[base_tree_offset + t0 + lt], row, local_leaf);
        tg_leaf[lane * 33u + lt] = local_leaf;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < nt) {
      for (uint r = sg; r < nrows; r += 8u) {
        out[(ulong)(base_row + r) * p.total_trees + (t0 + lane)] = uint_to_fp64_bits(tg_leaf[r * 33u + lane]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void infer_leaf_n16_f32_tiled(
    device const float* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const uint* cat_words [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
  uint tid = tid2.x;
  threadgroup uint tg_leaf[32 * 33];
  uint base_row = tgid.y * 32u;
  uint nrows = (base_row < p.N) ? min(32u, p.N - base_row) : 0u;
  if (nrows == 0u) return;

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint tree_begin = tgid.x * p.trees_per_tg;
  uint tree_end = min(p.total_trees, tree_begin + p.trees_per_tg);
  uint base_tree_offset = p.start_iter * p.K;
  device const float* row = X + (ulong)(base_row + lane) * p.ncol;

  for (uint t0 = tree_begin; t0 < tree_end; t0 += 32u) {
    uint nt = min(32u, tree_end - t0);
    if (lane < nrows) {
      for (uint lt = sg; lt < nt; lt += 8u) {
        uint local_leaf = 0u;
        eval_tree_n16_f32(nodes + tree_offsets[base_tree_offset + t0 + lt], cat_words, row, local_leaf);
        tg_leaf[lane * 33u + lt] = local_leaf;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < nt) {
      for (uint r = sg; r < nrows; r += 8u) {
        out[(ulong)(base_row + r) * p.total_trees + (t0 + lane)] = uint_to_fp64_bits(tg_leaf[r * 33u + lane]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void infer_leaf_n16_f64_tiled(
    device const uint2* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const uint* cat_words [[buffer(3)]],
    device uint2* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
  uint tid = tid2.x;
  threadgroup uint tg_leaf[32 * 33];
  uint base_row = tgid.y * 32u;
  uint nrows = (base_row < p.N) ? min(32u, p.N - base_row) : 0u;
  if (nrows == 0u) return;

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint tree_begin = tgid.x * p.trees_per_tg;
  uint tree_end = min(p.total_trees, tree_begin + p.trees_per_tg);
  uint base_tree_offset = p.start_iter * p.K;
  device const uint2* row = X + (ulong)(base_row + lane) * p.ncol;

  for (uint t0 = tree_begin; t0 < tree_end; t0 += 32u) {
    uint nt = min(32u, tree_end - t0);
    if (lane < nrows) {
      for (uint lt = sg; lt < nt; lt += 8u) {
        uint local_leaf = 0u;
        eval_tree_n16_f64(nodes + tree_offsets[base_tree_offset + t0 + lt], cat_words, row,
                          p.zero_lo, p.zero_hi, local_leaf);
        tg_leaf[lane * 33u + lt] = local_leaf;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < nt) {
      for (uint r = sg; r < nrows; r += 8u) {
        out[(ulong)(base_row + r) * p.total_trees + (t0 + lane)] = uint_to_fp64_bits(tg_leaf[r * 33u + lane]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---- Native int32 Tiled pred_leaf Kernels (halves output bandwidth & skips fp64 conversion) ----

template <uint DEPTH>
inline void eytz_leaf_tiled_tgx32_i32_impl(
    device const float* X,
    constant EytzNode8* nodes,
    device const int* eytz_leaf_idx,
    device int* out,
    constant InferParams& p,
    threadgroup float* tg_x,
    threadgroup int* tg_leaf,
    uint2 tgid,
    uint tid,
    uint tg_size)
{
  constexpr uint MASK = (1u << DEPTH) - 1u;
  uint base_row = tgid.y * 32u;
  uint nrows = (base_row < p.N) ? min(32u, p.N - base_row) : 0u;
  if (nrows == 0u) return;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 5u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint tree_begin = tgid.x * p.trees_per_tg;
  uint tree_end = min(p.total_trees, tree_begin + p.trees_per_tg);
  uint base_tree_offset = p.start_iter * p.K;
  threadgroup const float* col_base = tg_x + lane;

  for (uint t0 = tree_begin; t0 < tree_end; t0 += 32u) {
    uint nt = min(32u, tree_end - t0);
    if (lane < nrows) {
      uint lt0 = sg << 2;
      if (lt0 + 3u < nt) {
        uint ti0 = base_tree_offset + t0 + lt0;
        constant EytzNode8* tr0 = nodes + (ti0 << DEPTH);
        constant EytzNode8* tr1 = nodes + ((ti0 + 1u) << DEPTH);
        constant EytzNode8* tr2 = nodes + ((ti0 + 2u) << DEPTH);
        constant EytzNode8* tr3 = nodes + ((ti0 + 3u) << DEPTH);
        uint i0 = 1u, i1 = 1u, i2 = 1u, i3 = 1u;
        #pragma unroll
        for (uint d = 0u; d < DEPTH; ++d) {
          EytzNode8 n0 = tr0[i0]; i0 = (i0 << 1) | f32_go_right_exact(col_base[(n0.feat_flag & 0x3FFFu) << 5], n0.val, (n0.feat_flag & 0x4000u) != 0u);
          EytzNode8 n1 = tr1[i1]; i1 = (i1 << 1) | f32_go_right_exact(col_base[(n1.feat_flag & 0x3FFFu) << 5], n1.val, (n1.feat_flag & 0x4000u) != 0u);
          EytzNode8 n2 = tr2[i2]; i2 = (i2 << 1) | f32_go_right_exact(col_base[(n2.feat_flag & 0x3FFFu) << 5], n2.val, (n2.feat_flag & 0x4000u) != 0u);
          EytzNode8 n3 = tr3[i3]; i3 = (i3 << 1) | f32_go_right_exact(col_base[(n3.feat_flag & 0x3FFFu) << 5], n3.val, (n3.feat_flag & 0x4000u) != 0u);
        }
        uint row_off = lane * 33u + lt0;
        tg_leaf[row_off]      = eytz_leaf_idx[(ti0 << DEPTH) | (i0 & MASK)];
        tg_leaf[row_off + 1u] = eytz_leaf_idx[((ti0 + 1u) << DEPTH) | (i1 & MASK)];
        tg_leaf[row_off + 2u] = eytz_leaf_idx[((ti0 + 2u) << DEPTH) | (i2 & MASK)];
        tg_leaf[row_off + 3u] = eytz_leaf_idx[((ti0 + 3u) << DEPTH) | (i3 & MASK)];
      } else {
        for (uint lt = lt0; lt < min(lt0 + 4u, nt); ++lt) {
          uint ti = base_tree_offset + t0 + lt;
          constant EytzNode8* tr = nodes + (ti << DEPTH);
          uint idx = 1u;
          #pragma unroll
          for (uint d = 0u; d < DEPTH; ++d) {
            EytzNode8 n = tr[idx];
            idx = (idx << 1) | f32_go_right_exact(col_base[(n.feat_flag & 0x3FFFu) << 5], n.val, (n.feat_flag & 0x4000u) != 0u);
          }
          tg_leaf[lane * 33u + lt] = eytz_leaf_idx[(ti << DEPTH) | (idx & MASK)];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < nt) {
      for (uint r = sg; r < nrows; r += 8u) {
        out[(ulong)(base_row + r) * p.total_trees + (t0 + lane)] = tg_leaf[r * 33u + lane];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void eytz6_leaf_tiled_tgx32_i32(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const int* eytz_leaf_idx [[buffer(2)]], device int* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]], uint2 tg_size2 [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  threadgroup int tg_leaf[32 * 33];
  eytz_leaf_tiled_tgx32_i32_impl<6u>(X, nodes, eytz_leaf_idx, out, p, tg_x, tg_leaf, tgid, tid2.x, tg_size2.x);
}

kernel void eytz8_leaf_tiled_tgx32_i32(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const int* eytz_leaf_idx [[buffer(2)]], device int* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]], uint2 tg_size2 [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  threadgroup int tg_leaf[32 * 33];
  eytz_leaf_tiled_tgx32_i32_impl<8u>(X, nodes, eytz_leaf_idx, out, p, tg_x, tg_leaf, tgid, tid2.x, tg_size2.x);
}

kernel void infer_leaf_n8_tiled_tgx32_i32(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device int* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
  uint tid = tid2.x;
  uint tg_size = tg_size2.x;
  threadgroup float tg_x[4096];
  threadgroup uint tg_leaf[32 * 33];
  uint base_row = tgid.y * 32u;
  uint nrows = (base_row < p.N) ? min(32u, p.N - base_row) : 0u;
  if (nrows == 0u) return;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 5u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint tree_begin = tgid.x * p.trees_per_tg;
  uint tree_end = min(p.total_trees, tree_begin + p.trees_per_tg);
  uint base_tree_offset = p.start_iter * p.K;
  threadgroup const float* col_base = tg_x + lane;

  for (uint t0 = tree_begin; t0 < tree_end; t0 += 32u) {
    uint nt = min(32u, tree_end - t0);
    if (lane < nrows) {
      uint lt0 = sg << 2;
      if (lt0 + 3u < nt) {
        device const TreeNode8* tr0 = nodes + tree_offsets[base_tree_offset + t0 + lt0];
        device const TreeNode8* tr1 = nodes + tree_offsets[base_tree_offset + t0 + lt0 + 1u];
        device const TreeNode8* tr2 = nodes + tree_offsets[base_tree_offset + t0 + lt0 + 2u];
        device const TreeNode8* tr3 = nodes + tree_offsets[base_tree_offset + t0 + lt0 + 3u];
        uint i0 = 0u, i1 = 0u, i2 = 0u, i3 = 0u;
        #pragma unroll
        for (uint d = 0u; d < 8u; ++d) {
          i0 = step_n8_branchless_T32(tr0[i0], col_base, i0);
          i1 = step_n8_branchless_T32(tr1[i1], col_base, i1);
          i2 = step_n8_branchless_T32(tr2[i2], col_base, i2);
          i3 = step_n8_branchless_T32(tr3[i3], col_base, i3);
        }
        uint row_off = lane * 33u + lt0;
        tg_leaf[row_off]      = finish_n8_local_leaf_T32(tr0, col_base, i0);
        tg_leaf[row_off + 1u] = finish_n8_local_leaf_T32(tr1, col_base, i1);
        tg_leaf[row_off + 2u] = finish_n8_local_leaf_T32(tr2, col_base, i2);
        tg_leaf[row_off + 3u] = finish_n8_local_leaf_T32(tr3, col_base, i3);
      } else {
        for (uint lt = lt0; lt < min(lt0 + 4u, nt); ++lt) {
          tg_leaf[lane * 33u + lt] = finish_n8_local_leaf_T32(
              nodes + tree_offsets[base_tree_offset + t0 + lt], col_base, 0u);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < nt) {
      for (uint r = sg; r < nrows; r += 8u) {
        out[(ulong)(base_row + r) * p.total_trees + (t0 + lane)] = (int)tg_leaf[r * 33u + lane];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void infer_leaf_n8_tiled_i32(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device int* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
  uint tid = tid2.x;
  threadgroup uint tg_leaf[32 * 33];
  uint base_row = tgid.y * 32u;
  uint nrows = (base_row < p.N) ? min(32u, p.N - base_row) : 0u;
  if (nrows == 0u) return;

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint tree_begin = tgid.x * p.trees_per_tg;
  uint tree_end = min(p.total_trees, tree_begin + p.trees_per_tg);
  uint base_tree_offset = p.start_iter * p.K;
  device const float* row = X + (ulong)(base_row + lane) * p.ncol;

  for (uint t0 = tree_begin; t0 < tree_end; t0 += 32u) {
    uint nt = min(32u, tree_end - t0);
    if (lane < nrows) {
      for (uint lt = sg; lt < nt; lt += 8u) {
        uint local_leaf = 0u;
        eval_tree_n8_leaf_idx(nodes + tree_offsets[base_tree_offset + t0 + lt], row, local_leaf);
        tg_leaf[lane * 33u + lt] = local_leaf;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < nt) {
      for (uint r = sg; r < nrows; r += 8u) {
        out[(ulong)(base_row + r) * p.total_trees + (t0 + lane)] = (int)tg_leaf[r * 33u + lane];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void infer_leaf_n16_f32_tiled_i32(
    device const float* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const uint* cat_words [[buffer(3)]],
    device int* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
  uint tid = tid2.x;
  threadgroup uint tg_leaf[32 * 33];
  uint base_row = tgid.y * 32u;
  uint nrows = (base_row < p.N) ? min(32u, p.N - base_row) : 0u;
  if (nrows == 0u) return;

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint tree_begin = tgid.x * p.trees_per_tg;
  uint tree_end = min(p.total_trees, tree_begin + p.trees_per_tg);
  uint base_tree_offset = p.start_iter * p.K;
  device const float* row = X + (ulong)(base_row + lane) * p.ncol;

  for (uint t0 = tree_begin; t0 < tree_end; t0 += 32u) {
    uint nt = min(32u, tree_end - t0);
    if (lane < nrows) {
      for (uint lt = sg; lt < nt; lt += 8u) {
        uint local_leaf = 0u;
        eval_tree_n16_f32(nodes + tree_offsets[base_tree_offset + t0 + lt], cat_words, row, local_leaf);
        tg_leaf[lane * 33u + lt] = local_leaf;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < nt) {
      for (uint r = sg; r < nrows; r += 8u) {
        out[(ulong)(base_row + r) * p.total_trees + (t0 + lane)] = (int)tg_leaf[r * 33u + lane];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void infer_leaf_n16_f64_tiled_i32(
    device const uint2* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const uint* cat_words [[buffer(3)]],
    device int* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
  uint tid = tid2.x;
  threadgroup uint tg_leaf[32 * 33];
  uint base_row = tgid.y * 32u;
  uint nrows = (base_row < p.N) ? min(32u, p.N - base_row) : 0u;
  if (nrows == 0u) return;

  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint tree_begin = tgid.x * p.trees_per_tg;
  uint tree_end = min(p.total_trees, tree_begin + p.trees_per_tg);
  uint base_tree_offset = p.start_iter * p.K;
  device const uint2* row = X + (ulong)(base_row + lane) * p.ncol;

  for (uint t0 = tree_begin; t0 < tree_end; t0 += 32u) {
    uint nt = min(32u, tree_end - t0);
    if (lane < nrows) {
      for (uint lt = sg; lt < nt; lt += 8u) {
        uint local_leaf = 0u;
        eval_tree_n16_f64(nodes + tree_offsets[base_tree_offset + t0 + lt], cat_words, row,
                          p.zero_lo, p.zero_hi, local_leaf);
        tg_leaf[lane * 33u + lt] = local_leaf;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < nt) {
      for (uint r = sg; r < nrows; r += 8u) {
        out[(ulong)(base_row + r) * p.total_trees + (t0 + lane)] = (int)tg_leaf[r * 33u + lane];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---- TG-Staged ILP=4 Kernels for TreeNode16 (categorical f32 & float64 inputs) ----

inline uint eval_tree_n16_f32_T64(
    device const TreeNode16* tree,
    device const uint* cat_words,
    threadgroup const float* col_base)
{
  uint idx = 0u;
  for (;;) {
    TreeNode16 node = tree[idx];
    uint ff = node.feat_flags;
    if (ff & kN16FlagLeaf) return node.val_lo;
    float v = col_base[(ff & kN16FeatMask) << 6];
    idx = node.left + (n16_f32_go_left(node, cat_words, v) ? 0u : 1u);
  }
}

kernel void infer_n16_f32_4t_ilp4_tgxT64(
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
  threadgroup float tg_x[4096];
  uint base_row = tgid * 64u;
  uint nrows = (base_row < p.N) ? min(64u, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 6u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint local_r = tid >> 2;  // 0..63 (4 adjacent SIMD lanes per row)
  uint sub = tid & 3u;      // 0..3
  uint row_id = base_row + local_r;
  float2 acc = float2(0.0f, 0.0f);
  if (row_id < p.N) {
    threadgroup const float* col_base = tg_x + local_r;
    uint end_iter = p.start_iter + p.num_iter;
    uint it = p.start_iter + sub;
    for (; it + 4u < end_iter; it += 8u) {
      device const TreeNode16* t0 = nodes + tree_offsets[it];
      device const TreeNode16* t1 = nodes + tree_offsets[it + 4u];
      uint i0 = 0u, i1 = 0u;
      for (;;) {
        TreeNode16 n0 = t0[i0];
        TreeNode16 n1 = t1[i1];
        uint ff0 = n0.feat_flags;
        uint ff1 = n1.feat_flags;
        bool l0 = (ff0 & kN16FlagLeaf) != 0u;
        bool l1 = (ff1 & kN16FlagLeaf) != 0u;
        if (l0 && l1) {
          acc = dd_add(acc, leaf_dd[n0.val_lo]);
          acc = dd_add(acc, leaf_dd[n1.val_lo]);
          break;
        }
        if (!l0) {
          float v0 = col_base[(ff0 & kN16FeatMask) << 6];
          i0 = n0.left + (n16_f32_go_left(n0, cat_words, v0) ? 0u : 1u);
        }
        if (!l1) {
          float v1 = col_base[(ff1 & kN16FeatMask) << 6];
          i1 = n1.left + (n16_f32_go_left(n1, cat_words, v1) ? 0u : 1u);
        }
      }
    }
    for (; it < end_iter; it += 4u) {
      uint gleaf = eval_tree_n16_f32_T64(nodes + tree_offsets[it], cat_words, col_base);
      acc = dd_add(acc, leaf_dd[gleaf]);
    }
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 2), simd_shuffle_xor(acc.y, 2)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u && row_id < p.N) {
    out[row_id] = finalize_output(acc, p);
  }
}

inline uint eval_tree_n16_f64_T32(
    device const TreeNode16* tree,
    device const uint* cat_words,
    threadgroup const uint2* col_base,
    uint zero_lo,
    uint zero_hi)
{
  uint idx = 0u;
  for (;;) {
    TreeNode16 node = tree[idx];
    uint ff = node.feat_flags;
    if (ff & kN16FlagLeaf) return node.val_lo;
    uint2 xv = col_base[(ff & kN16FeatMask) << 5];
    idx = node.left + (n16_f64_go_left(node, cat_words, xv, zero_lo, zero_hi) ? 0u : 1u);
  }
}

kernel void infer_n16_f64_4t_ilp4_tgxT32(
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
  threadgroup uint2 tg_x[1024];
  uint base_row = tgid * 32u;
  uint nrows = (base_row < p.N) ? min(32u, p.N - base_row) : 0u;
  device const uint2* src = X + (ulong)base_row * p.ncol;
  uint ncopy = nrows * p.num_feat;
  for (uint i = tid; i < ncopy; i += tg_size) {
    uint r = i / p.num_feat;
    uint c = i - r * p.num_feat;
    tg_x[(c << 5) | r] = src[(ulong)r * p.ncol + c];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint local_r = tid >> 2;  // 0..31 (4 adjacent SIMD lanes per row)
  uint sub = tid & 3u;      // 0..3
  uint row_id = base_row + local_r;
  float2 acc = float2(0.0f, 0.0f);
  if (row_id < p.N) {
    threadgroup const uint2* col_base = tg_x + local_r;
    uint end_iter = p.start_iter + p.num_iter;
    for (uint it = p.start_iter + sub; it < end_iter; it += 4u) {
      uint gleaf = eval_tree_n16_f64_T32(nodes + tree_offsets[it], cat_words, col_base, p.zero_lo, p.zero_hi);
      acc = dd_add(acc, leaf_dd[gleaf]);
    }
  }
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 2), simd_shuffle_xor(acc.y, 2)));
  acc = dd_add(acc, float2(simd_shuffle_xor(acc.x, 1), simd_shuffle_xor(acc.y, 1)));
  if (sub == 0u && row_id < p.N) {
    out[row_id] = finalize_output(acc, p);
  }
}

// ---- Exact Early-Stop Kernels (100% CPU Bit-Exact Binary & Multiclass) ----

template <uint DEPTH>
inline void eytz_es_bin_tgxT64_impl(
    device const float* X,
    constant EytzNode8* nodes,
    device const ulong* leaves_f64,
    device ulong* out,
    constant InferParams& p,
    threadgroup float* tg_x,
    uint tgid,
    uint tid,
    uint tg_size)
{
  constexpr uint MASK = (1u << DEPTH) - 1u;
  uint base_row = tgid * 64u;
  uint nrows = (base_row < p.N) ? min(64u, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 6u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row_id = base_row + tid;
  if (row_id >= p.N) return;
  threadgroup const float* col_base = tg_x + tid;
  ulong margin_bits = ((ulong)p.es_margin_hi << 32) | (ulong)p.es_margin_lo;
  ulong acc = 0ul;
  uint end_iter = p.start_iter + p.num_iter;
  uint it = p.start_iter;
  while (it < end_iter) {
    uint next_check = min(it + p.es_period, end_iter);
    for (; it + 3u < next_check; it += 4u) {
      constant EytzNode8* t0 = nodes + (it << DEPTH);
      constant EytzNode8* t1 = nodes + ((it + 1u) << DEPTH);
      constant EytzNode8* t2 = nodes + ((it + 2u) << DEPTH);
      constant EytzNode8* t3 = nodes + ((it + 3u) << DEPTH);
      uint i0 = 1u, i1 = 1u, i2 = 1u, i3 = 1u;
      #pragma unroll
      for (uint d = 0u; d < DEPTH; ++d) {
        EytzNode8 n0 = t0[i0]; i0 = (i0 << 1) | f32_go_right_exact(col_base[(n0.feat_flag & 0x3FFFu) << 6], n0.val, (n0.feat_flag & 0x4000u) != 0u);
        EytzNode8 n1 = t1[i1]; i1 = (i1 << 1) | f32_go_right_exact(col_base[(n1.feat_flag & 0x3FFFu) << 6], n1.val, (n1.feat_flag & 0x4000u) != 0u);
        EytzNode8 n2 = t2[i2]; i2 = (i2 << 1) | f32_go_right_exact(col_base[(n2.feat_flag & 0x3FFFu) << 6], n2.val, (n2.feat_flag & 0x4000u) != 0u);
        EytzNode8 n3 = t3[i3]; i3 = (i3 << 1) | f32_go_right_exact(col_base[(n3.feat_flag & 0x3FFFu) << 6], n3.val, (n3.feat_flag & 0x4000u) != 0u);
      }
      acc = f64_add_bits(acc, leaves_f64[(it << DEPTH) | (i0 & MASK)]);
      acc = f64_add_bits(acc, leaves_f64[((it + 1u) << DEPTH) | (i1 & MASK)]);
      acc = f64_add_bits(acc, leaves_f64[((it + 2u) << DEPTH) | (i2 & MASK)]);
      acc = f64_add_bits(acc, leaves_f64[((it + 3u) << DEPTH) | (i3 & MASK)]);
    }
    for (; it < next_check; ++it) {
      acc = f64_add_bits(acc, eval_eytz_det_one_T<DEPTH, 6u>(
          nodes + (it << DEPTH), leaves_f64 + (it << DEPTH), col_base));
    }
    if (it < end_iter && f64_binary_es_stop(acc, margin_bits)) {
      break;
    }
  }
  out[row_id] = acc;
}

kernel void eytz6_es_bin_tgxT64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_es_bin_tgxT64_impl<6u>(X, nodes, leaves_f64, out, p, tg_x, tgid, tid, tg_size);
}
kernel void eytz8_es_bin_tgxT64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_es_bin_tgxT64_impl<8u>(X, nodes, leaves_f64, out, p, tg_x, tgid, tid, tg_size);
}

inline bool f64_multiclass_es_stop_reg(thread const ulong* acc, uint K, ulong margin_bits) {
  ulong largest = acc[0];
  ulong second = acc[1];
  if (f64_gt_bits(second, largest)) {
    ulong tmp = largest;
    largest = second;
    second = tmp;
  }
  for (uint k = 2u; k < K; ++k) {
    ulong v = acc[k];
    if (f64_gt_bits(v, largest)) {
      second = largest;
      largest = v;
    } else if (f64_gt_bits(v, second)) {
      second = v;
    }
  }
  ulong margin = f64_add_bits(largest, second ^ 0x8000000000000000UL);
  return f64_gt_bits(margin, margin_bits);
}

inline bool f64_multiclass_es_stop_dev(device const ulong* acc, uint K, ulong margin_bits) {
  ulong largest = acc[0];
  ulong second = acc[1];
  if (f64_gt_bits(second, largest)) {
    ulong tmp = largest;
    largest = second;
    second = tmp;
  }
  for (uint k = 2u; k < K; ++k) {
    ulong v = acc[k];
    if (f64_gt_bits(v, largest)) {
      second = largest;
      largest = v;
    } else if (f64_gt_bits(v, second)) {
      second = v;
    }
  }
  ulong margin = f64_add_bits(largest, second ^ 0x8000000000000000UL);
  return f64_gt_bits(margin, margin_bits);
}

template <uint DEPTH>
inline void eytz_es_multi_tgxT64_impl(
    device const float* X,
    constant EytzNode8* nodes,
    device const ulong* leaves_f64,
    device ulong* out,
    constant InferParams& p,
    threadgroup float* tg_x,
    uint tgid,
    uint tid,
    uint tg_size)
{
  uint base_row = tgid * 64u;
  uint nrows = (base_row < p.N) ? min(64u, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 6u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row_id = base_row + tid;
  if (row_id >= p.N) return;
  threadgroup const float* col_base = tg_x + tid;
  ulong margin_bits = ((ulong)p.es_margin_hi << 32) | (ulong)p.es_margin_lo;
  uint end_iter = p.start_iter + p.num_iter;
  device ulong* row_out = out + (ulong)row_id * p.K;

  if (p.K <= 16u) {
    ulong acc[16];
    for (uint k = 0u; k < p.K; ++k) acc[k] = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint base_t = it * p.K;
        for (uint k = 0u; k < p.K; ++k) {
          uint tidx = base_t + k;
          acc[k] = f64_add_bits(acc[k], eval_eytz_det_one_T<DEPTH, 6u>(
              nodes + (tidx << DEPTH), leaves_f64 + (tidx << DEPTH), col_base));
        }
      }
      if (it < end_iter && f64_multiclass_es_stop_reg(acc, p.K, margin_bits)) {
        break;
      }
    }
    for (uint k = 0u; k < p.K; ++k) row_out[k] = acc[k];
  } else {
    for (uint k = 0u; k < p.K; ++k) row_out[k] = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint base_t = it * p.K;
        for (uint k = 0u; k < p.K; ++k) {
          uint tidx = base_t + k;
          row_out[k] = f64_add_bits(row_out[k], eval_eytz_det_one_T<DEPTH, 6u>(
              nodes + (tidx << DEPTH), leaves_f64 + (tidx << DEPTH), col_base));
        }
      }
      if (it < end_iter && f64_multiclass_es_stop_dev(row_out, p.K, margin_bits)) {
        break;
      }
    }
  }
}

kernel void eytz6_es_multi_tgxT64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_es_multi_tgxT64_impl<6u>(X, nodes, leaves_f64, out, p, tg_x, tgid, tid, tg_size);
}
kernel void eytz8_es_multi_tgxT64(
    device const float* X [[buffer(0)]], constant EytzNode8* nodes [[buffer(1)]],
    device const ulong* leaves_f64 [[buffer(2)]], device ulong* out [[buffer(3)]],
    constant InferParams& p [[buffer(4)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float tg_x[4096];
  eytz_es_multi_tgxT64_impl<8u>(X, nodes, leaves_f64, out, p, tg_x, tgid, tid, tg_size);
}

kernel void infer_n8_es_1t(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device ulong* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint row_id [[thread_position_in_grid]])
{
  if (row_id >= p.N) return;
  device const float* row = X + (ulong)row_id * p.ncol;
  ulong margin_bits = ((ulong)p.es_margin_hi << 32) | (ulong)p.es_margin_lo;
  uint end_iter = p.start_iter + p.num_iter;
  device ulong* row_out = out + (ulong)row_id * p.K;

  if (p.K == 1u) {
    ulong acc = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint dummy_leaf = 0u;
        uint gleaf = eval_tree_n8_leaf_idx(nodes + tree_offsets[it], row, dummy_leaf);
        acc = f64_add_bits(acc, leaf_f64[gleaf]);
      }
      if (it < end_iter && f64_binary_es_stop(acc, margin_bits)) break;
    }
    row_out[0] = acc;
  } else if (p.K <= 16u) {
    ulong acc[16];
    for (uint k = 0u; k < p.K; ++k) acc[k] = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint base_t = it * p.K;
        for (uint k = 0u; k < p.K; ++k) {
          uint dummy_leaf = 0u;
          uint gleaf = eval_tree_n8_leaf_idx(nodes + tree_offsets[base_t + k], row, dummy_leaf);
          acc[k] = f64_add_bits(acc[k], leaf_f64[gleaf]);
        }
      }
      if (it < end_iter && f64_multiclass_es_stop_reg(acc, p.K, margin_bits)) break;
    }
    for (uint k = 0u; k < p.K; ++k) row_out[k] = acc[k];
  } else {
    for (uint k = 0u; k < p.K; ++k) row_out[k] = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint base_t = it * p.K;
        for (uint k = 0u; k < p.K; ++k) {
          uint dummy_leaf = 0u;
          uint gleaf = eval_tree_n8_leaf_idx(nodes + tree_offsets[base_t + k], row, dummy_leaf);
          row_out[k] = f64_add_bits(row_out[k], leaf_f64[gleaf]);
        }
      }
      if (it < end_iter && f64_multiclass_es_stop_dev(row_out, p.K, margin_bits)) break;
    }
  }
}

kernel void infer_n16_f32_es_1t(
    device const float* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device ulong* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint row_id [[thread_position_in_grid]])
{
  if (row_id >= p.N) return;
  device const float* row = X + (ulong)row_id * p.ncol;
  ulong margin_bits = ((ulong)p.es_margin_hi << 32) | (ulong)p.es_margin_lo;
  uint end_iter = p.start_iter + p.num_iter;
  device ulong* row_out = out + (ulong)row_id * p.K;

  if (p.K == 1u) {
    ulong acc = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint dummy_leaf = 0u;
        uint gleaf = eval_tree_n16_f32(nodes + tree_offsets[it], cat_words, row, dummy_leaf);
        acc = f64_add_bits(acc, leaf_f64[gleaf]);
      }
      if (it < end_iter && f64_binary_es_stop(acc, margin_bits)) break;
    }
    row_out[0] = acc;
  } else if (p.K <= 16u) {
    ulong acc[16];
    for (uint k = 0u; k < p.K; ++k) acc[k] = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint base_t = it * p.K;
        for (uint k = 0u; k < p.K; ++k) {
          uint dummy_leaf = 0u;
          uint gleaf = eval_tree_n16_f32(nodes + tree_offsets[base_t + k], cat_words, row, dummy_leaf);
          acc[k] = f64_add_bits(acc[k], leaf_f64[gleaf]);
        }
      }
      if (it < end_iter && f64_multiclass_es_stop_reg(acc, p.K, margin_bits)) break;
    }
    for (uint k = 0u; k < p.K; ++k) row_out[k] = acc[k];
  } else {
    for (uint k = 0u; k < p.K; ++k) row_out[k] = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint base_t = it * p.K;
        for (uint k = 0u; k < p.K; ++k) {
          uint dummy_leaf = 0u;
          uint gleaf = eval_tree_n16_f32(nodes + tree_offsets[base_t + k], cat_words, row, dummy_leaf);
          row_out[k] = f64_add_bits(row_out[k], leaf_f64[gleaf]);
        }
      }
      if (it < end_iter && f64_multiclass_es_stop_dev(row_out, p.K, margin_bits)) break;
    }
  }
}

kernel void infer_n16_f64_es_1t(
    device const uint2* X [[buffer(0)]],
    device const TreeNode16* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device const uint* cat_words [[buffer(4)]],
    device ulong* out [[buffer(5)]],
    constant InferParams& p [[buffer(6)]],
    uint row_id [[thread_position_in_grid]])
{
  if (row_id >= p.N) return;
  device const uint2* row = X + (ulong)row_id * p.ncol;
  ulong margin_bits = ((ulong)p.es_margin_hi << 32) | (ulong)p.es_margin_lo;
  uint end_iter = p.start_iter + p.num_iter;
  device ulong* row_out = out + (ulong)row_id * p.K;

  if (p.K == 1u) {
    ulong acc = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint dummy_leaf = 0u;
        uint gleaf = eval_tree_n16_f64(nodes + tree_offsets[it], cat_words, row, p.zero_lo, p.zero_hi, dummy_leaf);
        acc = f64_add_bits(acc, leaf_f64[gleaf]);
      }
      if (it < end_iter && f64_binary_es_stop(acc, margin_bits)) break;
    }
    row_out[0] = acc;
  } else if (p.K <= 16u) {
    ulong acc[16];
    for (uint k = 0u; k < p.K; ++k) acc[k] = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint base_t = it * p.K;
        for (uint k = 0u; k < p.K; ++k) {
          uint dummy_leaf = 0u;
          uint gleaf = eval_tree_n16_f64(nodes + tree_offsets[base_t + k], cat_words, row,
                                         p.zero_lo, p.zero_hi, dummy_leaf);
          acc[k] = f64_add_bits(acc[k], leaf_f64[gleaf]);
        }
      }
      if (it < end_iter && f64_multiclass_es_stop_reg(acc, p.K, margin_bits)) break;
    }
    for (uint k = 0u; k < p.K; ++k) row_out[k] = acc[k];
  } else {
    for (uint k = 0u; k < p.K; ++k) row_out[k] = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint base_t = it * p.K;
        for (uint k = 0u; k < p.K; ++k) {
          uint dummy_leaf = 0u;
          uint gleaf = eval_tree_n16_f64(nodes + tree_offsets[base_t + k], cat_words, row,
                                         p.zero_lo, p.zero_hi, dummy_leaf);
          row_out[k] = f64_add_bits(row_out[k], leaf_f64[gleaf]);
        }
      }
      if (it < end_iter && f64_multiclass_es_stop_dev(row_out, p.K, margin_bits)) break;
    }
  }
}

// ---- Native GPU Quadrature-TreeSHAP Kernels (C_API_PREDICT_CONTRIB) ----

struct ShapFrame {
  uint node_idx;
  uint feat_flags;  // bits 0..23: feat, 24..25: stage, 26: old_o, 27: has_old, 28: edge_o
  uint cold_child;
  uint pad0;
  float2 old_z;
  float2 edge_z;
  float2 cold_wf;
};

inline void load_quad_dd(constant QuadTableDD& qt, uint n_q, uint lane,
                         thread float2& tq, thread float2& wq) {
  if (lane >= n_q) {
    tq = float2(0.5f, 0.0f);
    wq = float2(0.0f, 0.0f);
    return;
  }
  if (n_q == 4u) {
    tq = qt.t4[lane];
    wq = qt.w4[lane];
  } else if (n_q == 8u) {
    tq = qt.t8[lane];
    wq = qt.w8[lane];
  } else if (n_q == 16u) {
    tq = qt.t16[lane];
    wq = qt.w16[lane];
  } else {
    tq = qt.t32[lane];
    wq = qt.w32[lane];
  }
}

inline float2 subwarp_dd_sum(float2 val, uint n_q) {
  for (uint stride = 1u; stride < n_q; stride <<= 1) {
    float ox = simd_shuffle_down(val.x, (ushort)stride);
    float oy = simd_shuffle_down(val.y, (ushort)stride);
    val = dd_add(val, float2(ox, oy));
  }
  return val;
}

inline bool dd_is_positive(float2 a) {
  return (a.x > 0.0f) || (a.x == 0.0f && a.y > 0.0f);
}

inline void compute_quad_child_edge_dd(
    float2 tq,
    float2 P_parent,
    float2 old_z,
    bool old_o,
    bool has_old,
    float2 new_z,
    bool new_o,
    thread float2& P_child,
    thread float2& delta_out)
{
  float2 one = float2(1.0f, 0.0f);
  float2 omt = dd_add(one, float2(-tq.x, -tq.y));
  float2 new_g = dd_mul(omt, new_z);
  if (new_o) new_g = dd_add(new_g, tq);
  float2 num_new = new_o ? dd_add(one, float2(-new_z.x, -new_z.y)) : float2(-new_z.x, -new_z.y);
  if (has_old) {
    float2 old_g = dd_mul(omt, old_z);
    if (old_o) old_g = dd_add(old_g, tq);
    float2 num_old = old_o ? dd_add(one, float2(-old_z.x, -old_z.y)) : float2(-old_z.x, -old_z.y);
    P_child = dd_mul(P_parent, dd_div(new_g, old_g));
    float2 d_new = dd_div(num_new, new_g);
    float2 d_old = dd_div(num_old, old_g);
    delta_out = dd_add(d_new, float2(-d_old.x, -d_old.y));
  } else {
    P_child = dd_mul(P_parent, new_g);
    delta_out = dd_div(num_new, new_g);
  }
}

template <uint MODE, uint SUBWARP, uint MAX_ST, bool USE_TG_PQD, bool STAGE_X_ENABLED>
inline void treeshap_quad_impl(
    device const void* X_raw,
    device const void* nodes_raw,
    device const uint* tree_offsets,
    device const float2* leaf_dd,
    device const uint* cat_words,
    device const ShapNodeZF* node_zf,
    device const ulong* tree_expected_f64,
    device const uint* tree_quad_order,
    constant QuadTableDD& quad_table,
    device ulong* out,
    constant ShapParams& p,
    threadgroup ShapFrame* all_frames,
    threadgroup float2* all_pqd,
    threadgroup float2* all_phi,
    threadgroup float* all_tg_x,
    uint2 tgid,
    uint tid)
{
  constexpr uint GROUPS = 32u / SUBWARP;
  uint group = tid / SUBWARP;
  uint lane = tid & (SUBWARP - 1u);
  uint row_id = tgid.x * GROUPS + group;
  uint k_cls = tgid.y;
  bool valid_row = (row_id < p.N) && (k_cls < p.K);

  threadgroup ShapFrame* frames = all_frames + group * MAX_ST;
  threadgroup float2* tg_pqd = all_pqd + group * (MAX_ST * 3u * SUBWARP);
  threadgroup float2* s_phi = all_phi + group * 64u;
  threadgroup float* row_tg_x = all_tg_x + group * 64u;

  float2 priv_P[USE_TG_PQD ? 1 : MAX_ST];
  float2 priv_Q[USE_TG_PQD ? 1 : MAX_ST];
  float2 priv_D[USE_TG_PQD ? 1 : MAX_ST];

  ulong f1 = (ulong)p.num_feat + 1ul;
  device ulong* out_dst = valid_row ? (out + ((ulong)row_id * p.K + k_cls) * f1) : nullptr;

  if (valid_row) {
    if (p.stage_phi != 0u) {
      for (uint f = lane; f < p.num_feat; f += SUBWARP) {
        s_phi[f] = float2(0.0f, 0.0f);
      }
    } else {
      for (uint f = lane; f <= p.num_feat; f += SUBWARP) {
        out_dst[f] = 0ul;
      }
    }
    if (STAGE_X_ENABLED && MODE == 0u && p.stage_x != 0u) {
      device const float* row_g = ((device const float*)X_raw) + (ulong)row_id * p.ncol;
      for (uint f = lane; f < p.num_feat; f += SUBWARP) {
        row_tg_x[f] = row_g[f];
      }
    }
  }
  simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  device const float* row_f32 = (valid_row && MODE != 2u)
      ? (((device const float*)X_raw) + (ulong)row_id * p.ncol) : nullptr;
  device const uint2* row_f64 = (valid_row && MODE == 2u)
      ? (((device const uint2*)X_raw) + (ulong)row_id * p.ncol) : nullptr;

  ulong bias_f64 = 0ul;
  uint end_iter = p.start_iter + p.num_iter;

  for (uint it = p.start_iter; it < end_iter; ++it) {
    uint tree = it * p.K + k_cls;
    if (valid_row && lane == 0u) {
      bias_f64 = f64_add_bits(bias_f64, tree_expected_f64[tree]);
    }

    uint base = tree_offsets[tree];
    bool root_is_leaf = false;
    if (MODE == 0u) {
      root_is_leaf = (((device const TreeNode8*)nodes_raw)[base].feat_flag & 0x8000u) != 0u;
    } else {
      root_is_leaf = (((device const TreeNode16*)nodes_raw)[base].feat_flags & kN16FlagLeaf) != 0u;
    }
    if (root_is_leaf) {
      continue;
    }

    uint n_q = tree_quad_order[tree];
    float2 tq = float2(0.5f, 0.0f);
    float2 wq = float2(0.0f, 0.0f);
    load_quad_dd(quad_table, n_q, lane, tq, wq);
    bool active_lane = (lane < n_q);

    int d = valid_row ? 0 : -1;
    if (valid_row) {
      if (lane == 0u) {
        frames[0].node_idx = 0u;
        frames[0].feat_flags = (1u << 26) | (1u << 28);
      }
      if (active_lane) {
        if (USE_TG_PQD) {
          tg_pqd[lane] = float2(1.0f, 0.0f);
        } else {
          priv_P[0] = float2(1.0f, 0.0f);
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    while (simd_any(d >= 0)) {
      bool active_row = (d >= 0);
      uint sf = active_row ? frames[d].feat_flags : 0u;
      uint stage = active_row ? ((sf >> 24) & 3u) : 3u;

      bool do_acc = active_row && (stage == 1u || stage == 2u);
      float2 acc_term = float2(0.0f, 0.0f);
      float2 qc_val = float2(0.0f, 0.0f);
      if (do_acc && active_lane) {
        float2 d_vec;
        if (USE_TG_PQD) {
          qc_val = tg_pqd[((uint)(d + 1) * 3u + 1u) * SUBWARP + lane];
          d_vec = tg_pqd[((uint)d * 3u + 2u) * SUBWARP + lane];
        } else {
          qc_val = priv_Q[d + 1];
          d_vec = priv_D[d];
        }
        acc_term = dd_mul(dd_mul(wq, qc_val), d_vec);
      }
      float2 first_order = subwarp_dd_sum(acc_term, n_q);
      if (do_acc) {
        if (lane == 0u) {
          uint f = sf & 0xFFFFFFu;
          if (p.stage_phi != 0u) {
            s_phi[f] = dd_add(s_phi[f], first_order);
          } else {
            out_dst[f] = f64_add_bits(out_dst[f], dd_to_fp64_u64(first_order));
          }
        }
        if (active_lane) {
          if (USE_TG_PQD) {
            uint q_idx = ((uint)d * 3u + 1u) * SUBWARP + lane;
            tg_pqd[q_idx] = dd_add(tg_pqd[q_idx], qc_val);
          } else {
            priv_Q[d] = dd_add(priv_Q[d], qc_val);
          }
        }
      }

      int next_d = d;
      bool write_cur = false;
      ShapFrame new_cur;
      bool write_child = false;
      uint child_node_idx = 0u;
      bool write_p_child = false;
      float2 next_p_child = float2(0.0f, 0.0f);
      float2 next_d_edge = float2(0.0f, 0.0f);
      bool clear_q_cur = false;
      bool write_q_leaf = false;
      float2 leaf_q_val = float2(0.0f, 0.0f);

      if (active_row) {
        float2 p_cur = float2(1.0f, 0.0f);
        if (active_lane) {
          p_cur = USE_TG_PQD ? tg_pqd[((uint)d * 3u + 0u) * SUBWARP + lane] : priv_P[d];
        }

        if (stage == 0u) {
          uint u = frames[d].node_idx;
          bool is_leaf = false;
          uint gleaf = 0u;
          uint split_feat = 0u;
          uint child_left = 0u;
          bool hot_is_left = true;

          if (MODE == 0u) {
            TreeNode8 node = ((device const TreeNode8*)nodes_raw)[base + u];
            if (node.feat_flag & 0x8000u) {
              is_leaf = true;
              gleaf = as_type<uint>(node.val);
            } else {
              split_feat = (uint)(node.feat_flag & 0x3FFFu);
              child_left = (uint)node.left;
              float v = (STAGE_X_ENABLED && p.stage_x != 0u) ? row_tg_x[split_feat] : row_f32[split_feat];
              hot_is_left = (f32_go_right_exact(v, node.val, (node.feat_flag & 0x4000u) != 0u) == 0u);
            }
          } else if (MODE == 1u) {
            TreeNode16 node = ((device const TreeNode16*)nodes_raw)[base + u];
            if (node.feat_flags & kN16FlagLeaf) {
              is_leaf = true;
              gleaf = node.val_lo;
            } else {
              split_feat = node.feat_flags & kN16FeatMask;
              child_left = node.left;
              float v = row_f32[split_feat];
              hot_is_left = n16_f32_go_left(node, cat_words, v);
            }
          } else {
            TreeNode16 node = ((device const TreeNode16*)nodes_raw)[base + u];
            if (node.feat_flags & kN16FlagLeaf) {
              is_leaf = true;
              gleaf = node.val_lo;
            } else {
              split_feat = node.feat_flags & kN16FeatMask;
              child_left = node.left;
              uint2 xv = row_f64[split_feat];
              hot_is_left = n16_f64_go_left(node, cat_words, xv, p.zero_lo, p.zero_hi);
            }
          }

          if (is_leaf) {
            if (active_lane) {
              leaf_q_val = dd_mul(leaf_dd[gleaf], p_cur);
              write_q_leaf = true;
            }
            next_d = d - 1;
          } else {
            ShapNodeZF zf = node_zf[base + u];
            float2 hot_wf = hot_is_left ? zf.left : zf.right;
            float2 cold_wf = hot_is_left ? zf.right : zf.left;
            uint hot_idx = child_left + (hot_is_left ? 0u : 1u);
            uint cold_idx = child_left + (hot_is_left ? 1u : 0u);

            float2 old_z = float2(1.0f, 0.0f);
            bool old_o = true;
            bool has_old = false;
            for (int k = d - 1; k >= 0; --k) {
              uint kff = frames[k].feat_flags;
              if ((kff & 0xFFFFFFu) == split_feat) {
                old_z = frames[k].edge_z;
                old_o = ((kff >> 28) & 1u) != 0u;
                has_old = true;
                break;
              }
            }

            clear_q_cur = true;
            float2 hot_zf = dd_mul(hot_wf, old_z);
            if (dd_is_positive(hot_zf) || old_o) {
              if (active_lane) {
                compute_quad_child_edge_dd(tq, p_cur, old_z, old_o, has_old,
                                           hot_zf, old_o, next_p_child, next_d_edge);
                write_p_child = true;
              }
              write_cur = true;
              new_cur.node_idx = u;
              new_cur.feat_flags = split_feat | (1u << 24) | (old_o ? (1u << 26) : 0u)
                                 | (has_old ? (1u << 27) : 0u) | (old_o ? (1u << 28) : 0u);
              new_cur.cold_child = cold_idx;
              new_cur.pad0 = 0u;
              new_cur.old_z = old_z;
              new_cur.edge_z = hot_zf;
              new_cur.cold_wf = cold_wf;
              write_child = true;
              child_node_idx = hot_idx;
              next_d = d + 1;
            } else {
              float2 cold_zf = dd_mul(cold_wf, old_z);
              if (dd_is_positive(cold_zf)) {
                if (active_lane) {
                  compute_quad_child_edge_dd(tq, p_cur, old_z, old_o, has_old,
                                             cold_zf, false, next_p_child, next_d_edge);
                  write_p_child = true;
                }
                write_cur = true;
                new_cur.node_idx = u;
                new_cur.feat_flags = split_feat | (2u << 24) | (old_o ? (1u << 26) : 0u)
                                   | (has_old ? (1u << 27) : 0u);
                new_cur.cold_child = cold_idx;
                new_cur.pad0 = 0u;
                new_cur.old_z = old_z;
                new_cur.edge_z = cold_zf;
                new_cur.cold_wf = cold_wf;
                write_child = true;
                child_node_idx = cold_idx;
                next_d = d + 1;
              } else {
                next_d = d - 1;
              }
            }
          }
        } else if (stage == 1u) {
          float2 old_z = frames[d].old_z;
          float2 cold_wf = frames[d].cold_wf;
          uint cold_idx = frames[d].cold_child;
          float2 cold_zf = dd_mul(cold_wf, old_z);
          if (dd_is_positive(cold_zf)) {
            bool old_o = ((sf >> 26) & 1u) != 0u;
            bool has_old = ((sf >> 27) & 1u) != 0u;
            if (active_lane) {
              compute_quad_child_edge_dd(tq, p_cur, old_z, old_o, has_old,
                                         cold_zf, false, next_p_child, next_d_edge);
              write_p_child = true;
            }
            write_cur = true;
            new_cur.node_idx = frames[d].node_idx;
            new_cur.feat_flags = (sf & 0x0CFFFFFFu) | (2u << 24);
            new_cur.cold_child = cold_idx;
            new_cur.pad0 = 0u;
            new_cur.old_z = old_z;
            new_cur.edge_z = cold_zf;
            new_cur.cold_wf = cold_wf;
            write_child = true;
            child_node_idx = cold_idx;
            next_d = d + 1;
          } else {
            next_d = d - 1;
          }
        } else {
          next_d = d - 1;
        }
      }

      simdgroup_barrier(mem_flags::mem_threadgroup);

      if (active_row) {
        if (write_q_leaf) {
          if (USE_TG_PQD) {
            tg_pqd[((uint)d * 3u + 1u) * SUBWARP + lane] = leaf_q_val;
          } else {
            priv_Q[d] = leaf_q_val;
          }
        }
        if (clear_q_cur && active_lane) {
          if (USE_TG_PQD) {
            tg_pqd[((uint)d * 3u + 1u) * SUBWARP + lane] = float2(0.0f, 0.0f);
          } else {
            priv_Q[d] = float2(0.0f, 0.0f);
          }
        }
        if (write_p_child) {
          if (USE_TG_PQD) {
            tg_pqd[((uint)(d + 1) * 3u + 0u) * SUBWARP + lane] = next_p_child;
            tg_pqd[((uint)d * 3u + 2u) * SUBWARP + lane] = next_d_edge;
          } else {
            priv_P[d + 1] = next_p_child;
            priv_D[d] = next_d_edge;
          }
        }
        if (lane == 0u) {
          if (write_cur) {
            frames[d] = new_cur;
          }
          if (write_child) {
            frames[d + 1].node_idx = child_node_idx;
            frames[d + 1].feat_flags = (1u << 26) | (1u << 28);
          }
        }
        d = next_d;
      }

      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (valid_row) {
    if (p.stage_phi != 0u) {
      for (uint f = lane; f < p.num_feat; f += SUBWARP) {
        out_dst[f] = dd_to_fp64_u64(s_phi[f]);
      }
    }
    if (lane == 0u) {
      out_dst[p.num_feat] = bias_f64;
    }
  }
}

#define DEFINE_TREESHAP_KERNELS(TAG, MODE, SUBWARP, MAX_ST, GROUPS, USE_TG_PQD, STAGE_X, X_ELEMS, PQD_ELEMS) \
kernel void treeshap_quad_##TAG( \
    device const void* X [[buffer(0)]], \
    device const void* nodes [[buffer(1)]], \
    device const uint* tree_offsets [[buffer(2)]], \
    device const float2* leaf_dd [[buffer(3)]], \
    device const uint* cat_words [[buffer(4)]], \
    device const ShapNodeZF* node_zf [[buffer(5)]], \
    device const ulong* tree_expected_f64 [[buffer(6)]], \
    device const uint* tree_quad_order [[buffer(7)]], \
    constant QuadTableDD& quad_table [[buffer(8)]], \
    device ulong* out [[buffer(9)]], \
    constant ShapParams& p [[buffer(10)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tid2 [[thread_position_in_threadgroup]]) \
{ \
  uint tid = tid2.x; \
  threadgroup ShapFrame all_frames[(GROUPS) * (MAX_ST)]; \
  threadgroup float2 all_pqd[PQD_ELEMS]; \
  threadgroup float2 all_phi[(GROUPS) * 64]; \
  threadgroup float all_tg_x[X_ELEMS]; \
  treeshap_quad_impl<MODE, SUBWARP, MAX_ST, USE_TG_PQD, STAGE_X>( \
      X, nodes, tree_offsets, leaf_dd, cat_words, node_zf, tree_expected_f64, \
      tree_quad_order, quad_table, out, p, all_frames, all_pqd, all_phi, all_tg_x, tgid, tid); \
}

DEFINE_TREESHAP_KERNELS(n8_q4,       0u,  4u, 10u, 8u, true,  true,  8 * 64, 8 * 10 * 3 * 4)
DEFINE_TREESHAP_KERNELS(n8_q8,       0u,  8u, 18u, 4u, true,  true,  4 * 64, 4 * 18 * 3 * 8)
DEFINE_TREESHAP_KERNELS(n8_q16,      0u, 16u, 34u, 2u, true,  false, 1,      2 * 34 * 3 * 16)
DEFINE_TREESHAP_KERNELS(n8_q32,      0u, 32u, 66u, 1u, false, false, 1,      1)

DEFINE_TREESHAP_KERNELS(n16_f32_q4,  1u,  4u, 10u, 8u, true,  false, 1,      8 * 10 * 3 * 4)
DEFINE_TREESHAP_KERNELS(n16_f32_q8,  1u,  8u, 18u, 4u, true,  false, 1,      4 * 18 * 3 * 8)
DEFINE_TREESHAP_KERNELS(n16_f32_q16, 1u, 16u, 34u, 2u, true,  false, 1,      2 * 34 * 3 * 16)
DEFINE_TREESHAP_KERNELS(n16_f32_q32, 1u, 32u, 66u, 1u, false, false, 1,      1)

DEFINE_TREESHAP_KERNELS(n16_f64_q4,  2u,  4u, 10u, 8u, true,  false, 1,      8 * 10 * 3 * 4)
DEFINE_TREESHAP_KERNELS(n16_f64_q8,  2u,  8u, 18u, 4u, true,  false, 1,      4 * 18 * 3 * 8)
DEFINE_TREESHAP_KERNELS(n16_f64_q16, 2u, 16u, 34u, 2u, true,  false, 1,      2 * 34 * 3 * 16)
DEFINE_TREESHAP_KERNELS(n16_f64_q32, 2u, 32u, 66u, 1u, false, false, 1,      1)

#undef DEFINE_TREESHAP_KERNELS

// ---- Fast TG-Staged N8 Early-Stop Kernels (64 rows/TG, unrolled ILP=4, 100% CPU Bit-Exact) ----

kernel void infer_n8_es_bin_tgxT64(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device ulong* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup float tg_x[4096];
  uint base_row = tgid * 64u;
  uint nrows = (base_row < p.N) ? min(64u, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 6u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row_id = base_row + tid;
  if (row_id >= p.N) return;
  threadgroup const float* col_base = tg_x + tid;
  ulong margin_bits = ((ulong)p.es_margin_hi << 32) | (ulong)p.es_margin_lo;
  ulong acc = 0ul;
  uint end_iter = p.start_iter + p.num_iter;
  uint it = p.start_iter;
  while (it < end_iter) {
    uint next_check = min(it + p.es_period, end_iter);
    for (; it + 3u < next_check; it += 4u) {
      device const TreeNode8* t0 = nodes + tree_offsets[it];
      device const TreeNode8* t1 = nodes + tree_offsets[it + 1u];
      device const TreeNode8* t2 = nodes + tree_offsets[it + 2u];
      device const TreeNode8* t3 = nodes + tree_offsets[it + 3u];
      uint i0 = 0u, i1 = 0u, i2 = 0u, i3 = 0u;
      #pragma unroll
      for (uint d = 0u; d < 8u; ++d) {
        i0 = step_n8_branchless_T64(t0[i0], col_base, i0);
        i1 = step_n8_branchless_T64(t1[i1], col_base, i1);
        i2 = step_n8_branchless_T64(t2[i2], col_base, i2);
        i3 = step_n8_branchless_T64(t3[i3], col_base, i3);
      }
      acc = f64_add_bits(acc, leaf_f64[finish_n8_gleaf_T64(t0, col_base, i0)]);
      acc = f64_add_bits(acc, leaf_f64[finish_n8_gleaf_T64(t1, col_base, i1)]);
      acc = f64_add_bits(acc, leaf_f64[finish_n8_gleaf_T64(t2, col_base, i2)]);
      acc = f64_add_bits(acc, leaf_f64[finish_n8_gleaf_T64(t3, col_base, i3)]);
    }
    for (; it < next_check; ++it) {
      acc = f64_add_bits(acc, leaf_f64[finish_n8_gleaf_T64(nodes + tree_offsets[it], col_base, 0u)]);
    }
    if (it < end_iter && f64_binary_es_stop(acc, margin_bits)) break;
  }
  out[row_id] = acc;
}

kernel void infer_n8_es_multi_tgxT64(
    device const float* X [[buffer(0)]],
    device const TreeNode8* nodes [[buffer(1)]],
    device const uint* tree_offsets [[buffer(2)]],
    device const ulong* leaf_f64 [[buffer(3)]],
    device ulong* out [[buffer(4)]],
    constant InferParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  threadgroup float tg_x[4096];
  uint base_row = tgid * 64u;
  uint nrows = (base_row < p.N) ? min(64u, p.N - base_row) : 0u;
  load_tgxT_rows(X, tg_x, base_row, nrows, tid, tg_size, 6u, p);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row_id = base_row + tid;
  if (row_id >= p.N) return;
  threadgroup const float* col_base = tg_x + tid;
  ulong margin_bits = ((ulong)p.es_margin_hi << 32) | (ulong)p.es_margin_lo;
  uint end_iter = p.start_iter + p.num_iter;
  device ulong* row_out = out + (ulong)row_id * p.K;

  if (p.K <= 16u) {
    ulong acc[16];
    for (uint k = 0u; k < p.K; ++k) acc[k] = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint base_t = it * p.K;
        for (uint k = 0u; k < p.K; ++k) {
          acc[k] = f64_add_bits(acc[k], leaf_f64[finish_n8_gleaf_T64(nodes + tree_offsets[base_t + k], col_base, 0u)]);
        }
      }
      if (it < end_iter && f64_multiclass_es_stop_reg(acc, p.K, margin_bits)) break;
    }
    for (uint k = 0u; k < p.K; ++k) row_out[k] = acc[k];
  } else {
    for (uint k = 0u; k < p.K; ++k) row_out[k] = 0ul;
    uint it = p.start_iter;
    while (it < end_iter) {
      uint next_check = min(it + p.es_period, end_iter);
      for (; it < next_check; ++it) {
        uint base_t = it * p.K;
        for (uint k = 0u; k < p.K; ++k) {
          row_out[k] = f64_add_bits(row_out[k], leaf_f64[finish_n8_gleaf_T64(nodes + tree_offsets[base_t + k], col_base, 0u)]);
        }
      }
      if (it < end_iter && f64_multiclass_es_stop_dev(row_out, p.K, margin_bits)) break;
    }
  }
}

// ---- 100% Lockstep Subwarp-Quadrature Static-Topology TreeSHAP (zero divergence, zero spill, 5-12KB TG) ----

inline void load_quad_f32_lane(constant QuadTableF32& qt, uint n_q, uint lane_q,
                               thread float& tq, thread float& wq) {
  if (lane_q >= n_q) {
    tq = 0.5f;
    wq = 0.0f;
    return;
  }
  uint v = lane_q >> 2;
  uint c = lane_q & 3u;
  if (n_q == 4u) {
    tq = qt.t4[c];
    wq = qt.w4[c];
  } else if (n_q == 8u) {
    tq = qt.t8[v][c];
    wq = qt.w8[v][c];
  } else {
    tq = qt.t16[v][c];
    wq = qt.w16[v][c];
  }
}

inline void quad_edge_safe_f32(
    float tq, float omt, float P_parent,
    float old_z, bool old_o, bool has_old,
    float new_z, bool new_o,
    thread float& P_child, thread float& D_cur)
{
  float new_g = new_o ? fma(omt, new_z, tq) : (omt * new_z);
  bool ok = (P_parent != 0.0f) && (new_g > 0.0f);
  float inv_new = fast::divide(1.0f, ok ? new_g : 1.0f);
  float num_new = new_o ? (1.0f - new_z) : (-new_z);
  if (has_old) {
    float old_g = old_o ? fma(omt, old_z, tq) : (omt * old_z);
    ok = ok && (old_g > 0.0f);
    float inv_old = fast::divide(1.0f, ok ? old_g : 1.0f);
    float num_old = old_o ? (1.0f - old_z) : (-old_z);
    P_child = ok ? (P_parent * (new_g * inv_old)) : 0.0f;
    D_cur = ok ? fma(num_new, inv_new, -(num_old * inv_old)) : 0.0f;
  } else {
    P_child = ok ? (P_parent * new_g) : 0.0f;
    D_cur = ok ? (num_new * inv_new) : 0.0f;
  }
}

template <uint MODE>
inline uint eval_split_left_ls(
    constant void* nodes_raw,
    uint slot,
    device const uint* cat_words,
    device const float* row_f32,
    device const uint2* row_f64,
    uint zero_lo,
    uint zero_hi)
{
  if (MODE == 0u) {
    TreeNode8 node = ((constant TreeNode8*)nodes_raw)[slot];
    float v = row_f32[(uint)(node.feat_flag & 0x3FFFu)];
    return (node.feat_flag & 0x4000u) ? (uint)(!(v > node.val)) : (uint)(v <= node.val);
  } else if (MODE == 1u) {
    TreeNode16 node = ((constant TreeNode16*)nodes_raw)[slot];
    float v = row_f32[node.feat_flags & kN16FeatMask];
    return n16_f32_go_left(node, cat_words, v) ? 1u : 0u;
  } else {
    TreeNode16 node = ((constant TreeNode16*)nodes_raw)[slot];
    uint2 xv = row_f64[node.feat_flags & kN16FeatMask];
    return n16_f64_go_left(node, cat_words, xv, zero_lo, zero_hi) ? 1u : 0u;
  }
}

template <uint SUBWARP>
inline float subwarp_reduce_sum_f32(float v) {
  if (SUBWARP >= 16u) v += simd_shuffle_xor(v, (ushort)8);
  if (SUBWARP >= 8u)  v += simd_shuffle_xor(v, (ushort)4);
  if (SUBWARP >= 4u)  v += simd_shuffle_xor(v, (ushort)2);
  v += simd_shuffle_xor(v, (ushort)1);
  return v;
}

template <uint MODE, uint SUBWARP, uint MAX_D, bool STAGE_PHI>
inline void treeshap_ls_impl(
    device const void* X_raw,
    constant void* nodes_raw,
    constant uint* tree_offsets,
    device const uint* cat_words,
    constant ShapOp* shap_ops,
    constant uint* shap_op_offsets,
    constant ulong* tree_expected_f64,
    constant uint* tree_quad_order,
    constant QuadTableF32& qt,
    device ulong* out,
    constant ShapParams& p,
    threadgroup float* tg_P,
    threadgroup float* tg_Q,
    threadgroup float* tg_D,
    threadgroup float* tg_phi,
    uint2 tgid,
    uint lane)
{
  constexpr uint GROUPS = 32u / SUBWARP;
  uint group = lane / SUBWARP;
  uint lane_q = lane & (SUBWARP - 1u);
  ushort src_lane = (ushort)(group * SUBWARP);
  uint row_id = tgid.x * GROUPS + group;
  uint k_cls = tgid.y;
  bool valid_row = (row_id < p.N) && (k_cls < p.K);

  ulong f1 = (ulong)p.num_feat + 1ul;
  device ulong* out_dst = valid_row ? (out + ((ulong)row_id * p.K + k_cls) * f1) : nullptr;
  device float2* out_dd = (device float2*)out_dst;
  threadgroup float* row_phi = tg_phi + group * 65u;

  device const float* row_f32 = (valid_row && MODE != 2u)
      ? (((device const float*)X_raw) + (ulong)row_id * p.ncol) : nullptr;
  device const uint2* row_f64 = (valid_row && MODE == 2u)
      ? (((device const uint2*)X_raw) + (ulong)row_id * p.ncol) : nullptr;

  if (valid_row) {
    if (STAGE_PHI) {
      for (uint f = lane_q; f < p.num_feat; f += SUBWARP) {
        row_phi[f] = 0.0f;
        out_dst[f] = 0ul;
      }
    } else {
      for (uint f = lane_q; f < p.num_feat; f += SUBWARP) {
        out_dd[f] = float2(0.0f, 0.0f);
      }
    }
  }
  simdgroup_barrier(STAGE_PHI ? mem_flags::mem_threadgroup
                              : (mem_flags::mem_device | mem_flags::mem_threadgroup));

  ulong bias_f64 = 0ul;
  uint end_iter = p.start_iter + p.num_iter;
  uint flush_cnt = 0u;

  for (uint it = p.start_iter; it < end_iter; ++it) {
    uint tree = it * p.K + k_cls;
    if (valid_row && lane_q == 0u) {
      bias_f64 = f64_add_bits(bias_f64, tree_expected_f64[tree]);
    }
    uint op_begin = shap_op_offsets[tree];
    uint op_end = shap_op_offsets[tree + 1u];
    if (op_begin == op_end) continue;

    uint base = tree_offsets[tree];
    uint n_q = tree_quad_order[tree];
    float tq = 0.5f;
    float wq = 0.0f;
    load_quad_f32_lane(qt, n_q, lane_q, tq, wq);
    float omt = 1.0f - tq;
    bool active_q = (lane_q < n_q);

    uint root_left_local = (valid_row && lane_q == 0u)
        ? eval_split_left_ls<MODE>(nodes_raw, base, cat_words, row_f32, row_f64, p.zero_lo, p.zero_hi)
        : 0u;
    uint dir_mask = simd_shuffle(root_left_local, src_lane);
    uint edge_o_mask = 0u;
    tg_P[lane] = 1.0f;
    tg_Q[lane] = 0.0f;

    for (uint oi = op_begin; oi < op_end; ++oi) {
      ShapOp op = shap_ops[oi];
      uint kind = op.meta & 3u;
      uint d = (op.meta >> 3) & 31u;
      uint arg0 = op.meta >> 14;

      if (kind == 2u) {
        // POP_EDGE
        float qc = tg_Q[((d + 1u) << 5) | lane];
        tg_Q[(d << 5) | lane] += qc;
        float contrib = active_q ? ((wq * qc) * tg_D[(d << 5) | lane]) : 0.0f;
        float sum_c = subwarp_reduce_sum_f32<SUBWARP>(contrib);
        if (valid_row && lane_q == 0u) {
          if (STAGE_PHI) {
            row_phi[arg0] += sum_c;
          } else {
            out_dd[arg0] = dd_add(out_dd[arg0], float2(sum_c, 0.0f));
          }
        }
      } else {
        uint is_left = (op.meta >> 2) & 1u;
        uint prev_d = (op.meta >> 8) & 63u;
        bool take_hot = (((dir_mask >> d) & 1u) == is_left);
        bool has_old = (prev_d != 63u);
        bool old_o = has_old ? (((edge_o_mask >> prev_d) & 1u) != 0u) : true;
        bool new_o = take_hot ? old_o : false;

        float p_cur = tg_P[(d << 5) | lane];
        float p_ch = 0.0f;
        float d_e = 0.0f;
        quad_edge_safe_f32(tq, omt, p_cur, op.z_old, old_o, has_old, op.z_new, new_o, p_ch, d_e);

        if (kind == 1u) {
          // LEAF_EDGE
          float qc = op.leaf_val * p_ch;
          tg_Q[(d << 5) | lane] += qc;
          float contrib = active_q ? ((wq * qc) * d_e) : 0.0f;
          float sum_c = subwarp_reduce_sum_f32<SUBWARP>(contrib);
          if (valid_row && lane_q == 0u) {
            if (STAGE_PHI) {
              row_phi[arg0] += sum_c;
            } else {
              out_dd[arg0] = dd_add(out_dd[arg0], float2(sum_c, 0.0f));
            }
          }
        } else {
          // PUSH_INT
          if (new_o) {
            edge_o_mask |= (1u << d);
          } else {
            edge_o_mask &= ~(1u << d);
          }
          uint cd = d + 1u;
          tg_P[(cd << 5) | lane] = p_ch;
          tg_Q[(cd << 5) | lane] = 0.0f;
          tg_D[(d << 5) | lane] = d_e;
          uint cl_local = (valid_row && lane_q == 0u)
              ? eval_split_left_ls<MODE>(nodes_raw, base + arg0, cat_words, row_f32, row_f64, p.zero_lo, p.zero_hi)
              : 0u;
          uint cl = simd_shuffle(cl_local, src_lane);
          if (cl != 0u) {
            dir_mask |= (1u << cd);
          } else {
            dir_mask &= ~(1u << cd);
          }
        }
      }
    }

    if (STAGE_PHI) {
      ++flush_cnt;
      if (flush_cnt == 64u) {
        flush_cnt = 0u;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_row) {
          for (uint f = lane_q; f < p.num_feat; f += SUBWARP) {
            float v = row_phi[f];
            row_phi[f] = 0.0f;
            if (v != 0.0f) {
              out_dst[f] = f64_add_bits(out_dst[f], dd_to_fp64_u64(float2(v, 0.0f)));
            }
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  simdgroup_barrier(STAGE_PHI ? mem_flags::mem_threadgroup
                              : (mem_flags::mem_device | mem_flags::mem_threadgroup));
  if (valid_row) {
    if (STAGE_PHI) {
      for (uint f = lane_q; f < p.num_feat; f += SUBWARP) {
        float v = row_phi[f];
        if (v != 0.0f) {
          out_dst[f] = f64_add_bits(out_dst[f], dd_to_fp64_u64(float2(v, 0.0f)));
        }
      }
    } else {
      for (uint f = lane_q; f < p.num_feat; f += SUBWARP) {
        float2 v = out_dd[f];
        out_dst[f] = dd_to_fp64_u64(v);
      }
    }
    if (lane_q == 0u) {
      out_dst[p.num_feat] = bias_f64;
    }
  }
}

#define DEFINE_TREESHAP_LS(TAG, MODE, SUBWARP, MAX_D, STAGE_PHI, PHI_ELEMS) \
kernel void treeshap_ls_##TAG( \
    device const void* X [[buffer(0)]], \
    constant void* nodes [[buffer(1)]], \
    constant uint* tree_offsets [[buffer(2)]], \
    device const uint* cat_words [[buffer(3)]], \
    constant ShapOp* shap_ops [[buffer(4)]], \
    constant uint* shap_op_offsets [[buffer(5)]], \
    constant ulong* tree_expected_f64 [[buffer(6)]], \
    constant uint* tree_quad_order [[buffer(7)]], \
    constant QuadTableF32& qt [[buffer(8)]], \
    device ulong* out [[buffer(9)]], \
    constant ShapParams& p [[buffer(10)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tid2 [[thread_position_in_threadgroup]]) \
{ \
  threadgroup float tg_P[(MAX_D) * 32]; \
  threadgroup float tg_Q[(MAX_D) * 32]; \
  threadgroup float tg_D[(MAX_D) * 32]; \
  threadgroup float tg_phi[PHI_ELEMS]; \
  treeshap_ls_impl<MODE, SUBWARP, MAX_D, STAGE_PHI>( \
      X, nodes, tree_offsets, cat_words, shap_ops, shap_op_offsets, \
      tree_expected_f64, tree_quad_order, qt, out, p, \
      tg_P, tg_Q, tg_D, tg_phi, tgid, tid2.x); \
}

DEFINE_TREESHAP_LS(n8_d8_tg,        0u,  4u,  8u, true,  8 * 65)
DEFINE_TREESHAP_LS(n8_d8_dev,       0u,  4u,  8u, false, 1)
DEFINE_TREESHAP_LS(n8_d16_tg,       0u,  8u, 16u, true,  4 * 65)
DEFINE_TREESHAP_LS(n8_d16_dev,      0u,  8u, 16u, false, 1)
DEFINE_TREESHAP_LS(n8_d32_tg,       0u, 16u, 32u, true,  2 * 65)
DEFINE_TREESHAP_LS(n8_d32_dev,      0u, 16u, 32u, false, 1)

DEFINE_TREESHAP_LS(n16_f32_d8_tg,   1u,  4u,  8u, true,  8 * 65)
DEFINE_TREESHAP_LS(n16_f32_d8_dev,  1u,  4u,  8u, false, 1)
DEFINE_TREESHAP_LS(n16_f32_d16_tg,  1u,  8u, 16u, true,  4 * 65)
DEFINE_TREESHAP_LS(n16_f32_d16_dev, 1u,  8u, 16u, false, 1)
DEFINE_TREESHAP_LS(n16_f32_d32_tg,  1u, 16u, 32u, true,  2 * 65)
DEFINE_TREESHAP_LS(n16_f32_d32_dev, 1u, 16u, 32u, false, 1)

DEFINE_TREESHAP_LS(n16_f64_d8_tg,   2u,  4u,  8u, true,  8 * 65)
DEFINE_TREESHAP_LS(n16_f64_d8_dev,  2u,  4u,  8u, false, 1)
DEFINE_TREESHAP_LS(n16_f64_d16_tg,  2u,  8u, 16u, true,  4 * 65)
DEFINE_TREESHAP_LS(n16_f64_d16_dev, 2u,  8u, 16u, false, 1)
DEFINE_TREESHAP_LS(n16_f64_d32_tg,  2u, 16u, 32u, true,  2 * 65)
DEFINE_TREESHAP_LS(n16_f64_d32_dev, 2u, 16u, 32u, false, 1)

#undef DEFINE_TREESHAP_LS

// ---- Lockstep Double-Double TreeSHAP (deterministic=True, exact f64 accumulation) ----

inline void quad_edge_safe_dd(
    float2 tq,
    float2 omt,
    float2 P_parent,
    float2 old_z,
    bool old_o,
    bool has_old,
    float2 new_z,
    bool new_o,
    thread float2& P_child,
    thread float2& D_cur)
{
  float2 one = float2(1.0f, 0.0f);
  float2 new_g = dd_mul(omt, new_z);
  if (new_o) new_g = dd_add(new_g, tq);
  bool ok = (P_parent.x != 0.0f || P_parent.y != 0.0f) && dd_is_positive(new_g);
  float2 safe_new = ok ? new_g : one;
  float2 num_new = new_o ? dd_add(one, float2(-new_z.x, -new_z.y)) : float2(-new_z.x, -new_z.y);
  if (has_old) {
    float2 old_g = dd_mul(omt, old_z);
    if (old_o) old_g = dd_add(old_g, tq);
    ok = ok && dd_is_positive(old_g);
    float2 safe_old = ok ? old_g : one;
    float2 num_old = old_o ? dd_add(one, float2(-old_z.x, -old_z.y)) : float2(-old_z.x, -old_z.y);
    P_child = ok ? dd_mul(P_parent, dd_div(safe_new, safe_old)) : float2(0.0f, 0.0f);
    float2 d_new = dd_div(num_new, safe_new);
    float2 d_old = dd_div(num_old, safe_old);
    D_cur = ok ? dd_add(d_new, float2(-d_old.x, -d_old.y)) : float2(0.0f, 0.0f);
  } else {
    P_child = ok ? dd_mul(P_parent, safe_new) : float2(0.0f, 0.0f);
    D_cur = ok ? dd_div(num_new, safe_new) : float2(0.0f, 0.0f);
  }
}

template <uint SUBWARP>
inline float2 subwarp_reduce_sum_dd(float2 v) {
  if (SUBWARP >= 16u) {
    float ox = simd_shuffle_xor(v.x, (ushort)8);
    float oy = simd_shuffle_xor(v.y, (ushort)8);
    v = dd_add(v, float2(ox, oy));
  }
  if (SUBWARP >= 8u) {
    float ox = simd_shuffle_xor(v.x, (ushort)4);
    float oy = simd_shuffle_xor(v.y, (ushort)4);
    v = dd_add(v, float2(ox, oy));
  }
  if (SUBWARP >= 4u) {
    float ox = simd_shuffle_xor(v.x, (ushort)2);
    float oy = simd_shuffle_xor(v.y, (ushort)2);
    v = dd_add(v, float2(ox, oy));
  }
  {
    float ox = simd_shuffle_xor(v.x, (ushort)1);
    float oy = simd_shuffle_xor(v.y, (ushort)1);
    v = dd_add(v, float2(ox, oy));
  }
  return v;
}

template <uint MODE, uint SUBWARP, uint MAX_D, bool STAGE_PHI>
inline void treeshap_ls_dd_impl(
    device const void* X_raw,
    constant void* nodes_raw,
    constant uint* tree_offsets,
    device const uint* cat_words,
    constant ShapOp* shap_ops,
    constant ShapOpLo* shap_op_lo,
    constant uint* shap_op_offsets,
    constant ulong* tree_expected_f64,
    constant uint* tree_quad_order,
    constant QuadTableDD& qt,
    device ulong* out,
    constant ShapParams& p,
    threadgroup float2* tg_P,
    threadgroup float2* tg_Q,
    threadgroup float2* tg_D,
    threadgroup ulong* tg_phi,
    uint2 tgid,
    uint lane)
{
  constexpr uint GROUPS = 32u / SUBWARP;
  uint group = lane / SUBWARP;
  uint lane_q = lane & (SUBWARP - 1u);
  ushort src_lane = (ushort)(group * SUBWARP);
  uint row_id = tgid.x * GROUPS + group;
  uint k_cls = tgid.y;
  bool valid_row = (row_id < p.N) && (k_cls < p.K);

  ulong f1 = (ulong)p.num_feat + 1ul;
  device ulong* out_dst = valid_row ? (out + ((ulong)row_id * p.K + k_cls) * f1) : nullptr;
  threadgroup ulong* row_phi = tg_phi + group * 65u;

  device const float* row_f32 = (valid_row && MODE != 2u)
      ? (((device const float*)X_raw) + (ulong)row_id * p.ncol) : nullptr;
  device const uint2* row_f64 = (valid_row && MODE == 2u)
      ? (((device const uint2*)X_raw) + (ulong)row_id * p.ncol) : nullptr;

  if (valid_row) {
    if (STAGE_PHI) {
      for (uint f = lane_q; f < p.num_feat; f += SUBWARP) {
        row_phi[f] = 0ul;
      }
    } else {
      for (uint f = lane_q; f < p.num_feat; f += SUBWARP) {
        out_dst[f] = 0ul;
      }
    }
  }
  simdgroup_barrier(STAGE_PHI ? mem_flags::mem_threadgroup
                              : (mem_flags::mem_device | mem_flags::mem_threadgroup));

  ulong bias_f64 = 0ul;
  uint end_iter = p.start_iter + p.num_iter;

  for (uint it = p.start_iter; it < end_iter; ++it) {
    uint tree = it * p.K + k_cls;
    if (valid_row && lane_q == 0u) {
      bias_f64 = f64_add_bits(bias_f64, tree_expected_f64[tree]);
    }
    uint op_begin = shap_op_offsets[tree];
    uint op_end = shap_op_offsets[tree + 1u];
    if (op_begin == op_end) continue;

    uint base = tree_offsets[tree];
    uint n_q = tree_quad_order[tree];
    float2 tq = float2(0.5f, 0.0f);
    float2 wq = float2(0.0f, 0.0f);
    load_quad_dd(qt, n_q, lane_q, tq, wq);
    float2 omt = dd_add(float2(1.0f, 0.0f), float2(-tq.x, -tq.y));
    bool active_q = (lane_q < n_q);

    uint root_left_local = (valid_row && lane_q == 0u)
        ? eval_split_left_ls<MODE>(nodes_raw, base, cat_words, row_f32, row_f64, p.zero_lo, p.zero_hi)
        : 0u;
    uint dir_mask = simd_shuffle(root_left_local, src_lane);
    uint edge_o_mask = 0u;
    tg_P[lane] = float2(1.0f, 0.0f);
    tg_Q[lane] = float2(0.0f, 0.0f);

    for (uint oi = op_begin; oi < op_end; ++oi) {
      ShapOp op = shap_ops[oi];
      uint kind = op.meta & 3u;
      uint d = (op.meta >> 3) & 31u;
      uint arg0 = op.meta >> 14;

      if (kind == 2u) {
        // POP_EDGE
        float2 qc = tg_Q[((d + 1u) << 5) | lane];
        tg_Q[(d << 5) | lane] = dd_add(tg_Q[(d << 5) | lane], qc);
        float2 contrib = active_q ? dd_mul(dd_mul(wq, qc), tg_D[(d << 5) | lane]) : float2(0.0f, 0.0f);
        float2 sum_c = subwarp_reduce_sum_dd<SUBWARP>(contrib);
        if (valid_row && lane_q == 0u) {
          ulong sc_bits = dd_to_fp64_u64(sum_c);
          if (STAGE_PHI) {
            row_phi[arg0] = f64_add_bits(row_phi[arg0], sc_bits);
          } else {
            out_dst[arg0] = f64_add_bits(out_dst[arg0], sc_bits);
          }
        }
      } else {
        ShapOpLo lo = shap_op_lo[oi];
        uint is_left = (op.meta >> 2) & 1u;
        uint prev_d = (op.meta >> 8) & 63u;
        bool take_hot = (((dir_mask >> d) & 1u) == is_left);
        bool has_old = (prev_d != 63u);
        bool old_o = has_old ? (((edge_o_mask >> prev_d) & 1u) != 0u) : true;
        bool new_o = take_hot ? old_o : false;

        float2 p_cur = tg_P[(d << 5) | lane];
        float2 p_ch = float2(0.0f, 0.0f);
        float2 d_e = float2(0.0f, 0.0f);
        quad_edge_safe_dd(tq, omt, p_cur, float2(op.z_old, lo.z_old_lo), old_o, has_old,
                          float2(op.z_new, lo.z_new_lo), new_o, p_ch, d_e);

        if (kind == 1u) {
          // LEAF_EDGE
          float2 qc = dd_mul(float2(op.leaf_val, lo.leaf_val_lo), p_ch);
          tg_Q[(d << 5) | lane] = dd_add(tg_Q[(d << 5) | lane], qc);
          float2 contrib = active_q ? dd_mul(dd_mul(wq, qc), d_e) : float2(0.0f, 0.0f);
          float2 sum_c = subwarp_reduce_sum_dd<SUBWARP>(contrib);
          if (valid_row && lane_q == 0u) {
            ulong sc_bits = dd_to_fp64_u64(sum_c);
            if (STAGE_PHI) {
              row_phi[arg0] = f64_add_bits(row_phi[arg0], sc_bits);
            } else {
              out_dst[arg0] = f64_add_bits(out_dst[arg0], sc_bits);
            }
          }
        } else {
          // PUSH_INT
          if (new_o) {
            edge_o_mask |= (1u << d);
          } else {
            edge_o_mask &= ~(1u << d);
          }
          uint cd = d + 1u;
          tg_P[(cd << 5) | lane] = p_ch;
          tg_Q[(cd << 5) | lane] = float2(0.0f, 0.0f);
          tg_D[(d << 5) | lane] = d_e;
          uint cl_local = (valid_row && lane_q == 0u)
              ? eval_split_left_ls<MODE>(nodes_raw, base + arg0, cat_words, row_f32, row_f64, p.zero_lo, p.zero_hi)
              : 0u;
          uint cl = simd_shuffle(cl_local, src_lane);
          if (cl != 0u) {
            dir_mask |= (1u << cd);
          } else {
            dir_mask &= ~(1u << cd);
          }
        }
      }
    }
  }

  simdgroup_barrier(STAGE_PHI ? mem_flags::mem_threadgroup
                              : (mem_flags::mem_device | mem_flags::mem_threadgroup));
  if (valid_row) {
    if (STAGE_PHI) {
      for (uint f = lane_q; f < p.num_feat; f += SUBWARP) {
        out_dst[f] = row_phi[f];
      }
    }
    if (lane_q == 0u) {
      out_dst[p.num_feat] = bias_f64;
    }
  }
}

#define DEFINE_TREESHAP_LS_DD(TAG, MODE, SUBWARP, MAX_D, STAGE_PHI, PHI_ELEMS) \
kernel void treeshap_ls_dd_##TAG( \
    device const void* X [[buffer(0)]], \
    constant void* nodes [[buffer(1)]], \
    constant uint* tree_offsets [[buffer(2)]], \
    device const uint* cat_words [[buffer(3)]], \
    constant ShapOp* shap_ops [[buffer(4)]], \
    constant ShapOpLo* shap_op_lo [[buffer(5)]], \
    constant uint* shap_op_offsets [[buffer(6)]], \
    constant ulong* tree_expected_f64 [[buffer(7)]], \
    constant uint* tree_quad_order [[buffer(8)]], \
    constant QuadTableDD& qt [[buffer(9)]], \
    device ulong* out [[buffer(10)]], \
    constant ShapParams& p [[buffer(11)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tid2 [[thread_position_in_threadgroup]]) \
{ \
  threadgroup float2 tg_P[(MAX_D) * 32]; \
  threadgroup float2 tg_Q[(MAX_D) * 32]; \
  threadgroup float2 tg_D[(MAX_D) * 32]; \
  threadgroup ulong tg_phi[PHI_ELEMS]; \
  treeshap_ls_dd_impl<MODE, SUBWARP, MAX_D, STAGE_PHI>( \
      X, nodes, tree_offsets, cat_words, shap_ops, shap_op_lo, shap_op_offsets, \
      tree_expected_f64, tree_quad_order, qt, out, p, \
      tg_P, tg_Q, tg_D, tg_phi, tgid, tid2.x); \
}

DEFINE_TREESHAP_LS_DD(n8_d8_tg,        0u,  4u,  8u, true,  8 * 65)
DEFINE_TREESHAP_LS_DD(n8_d8_dev,       0u,  4u,  8u, false, 1)
DEFINE_TREESHAP_LS_DD(n8_d16_tg,       0u,  8u, 16u, true,  4 * 65)
DEFINE_TREESHAP_LS_DD(n8_d16_dev,      0u,  8u, 16u, false, 1)
DEFINE_TREESHAP_LS_DD(n8_d32_tg,       0u, 16u, 32u, true,  2 * 65)
DEFINE_TREESHAP_LS_DD(n8_d32_dev,      0u, 16u, 32u, false, 1)

DEFINE_TREESHAP_LS_DD(n16_f32_d8_tg,   1u,  4u,  8u, true,  8 * 65)
DEFINE_TREESHAP_LS_DD(n16_f32_d8_dev,  1u,  4u,  8u, false, 1)
DEFINE_TREESHAP_LS_DD(n16_f32_d16_tg,  1u,  8u, 16u, true,  4 * 65)
DEFINE_TREESHAP_LS_DD(n16_f32_d16_dev, 1u,  8u, 16u, false, 1)
DEFINE_TREESHAP_LS_DD(n16_f32_d32_tg,  1u, 16u, 32u, true,  2 * 65)
DEFINE_TREESHAP_LS_DD(n16_f32_d32_dev, 1u, 16u, 32u, false, 1)

DEFINE_TREESHAP_LS_DD(n16_f64_d8_tg,   2u,  4u,  8u, true,  8 * 65)
DEFINE_TREESHAP_LS_DD(n16_f64_d8_dev,  2u,  4u,  8u, false, 1)
DEFINE_TREESHAP_LS_DD(n16_f64_d16_tg,  2u,  8u, 16u, true,  4 * 65)
DEFINE_TREESHAP_LS_DD(n16_f64_d16_dev, 2u,  8u, 16u, false, 1)
DEFINE_TREESHAP_LS_DD(n16_f64_d32_tg,  2u, 16u, 32u, true,  2 * 65)
DEFINE_TREESHAP_LS_DD(n16_f64_d32_dev, 2u, 16u, 32u, false, 1)

#undef DEFINE_TREESHAP_LS_DD
)MSL";

class MetalPredRuntime {
 public:
  static MetalPredRuntime& Instance() {
    static MetalPredRuntime instance;
    return instance;
  }

  bool available() const { return available_; }
  bool shap_available() const { return available_ && shap_available_; }
  bool profile_enabled() const { return profile_enabled_; }
  id<MTLDevice> device() const { return device_; }
  id<MTLCommandQueue> queue() const { return queue_; }
  size_t page_size() const { return page_size_; }

  id<MTLComputePipelineState> pso_n8_det_1t() const { return pso_n8_det_1t_; }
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
  id<MTLComputePipelineState> pso_n8_fast_lockstep_tgxT64() const {
    return pso_n8_fast_lockstep_tgxT64_;
  }

  id<MTLComputePipelineState> pso_eytz_1t_T128(bool d6) const {
    return d6 ? pso_eytz6_1t_ilp8_T128_ : pso_eytz8_1t_ilp8_T128_;
  }
  id<MTLComputePipelineState> pso_eytz_2t_T64(bool d6) const {
    return d6 ? pso_eytz6_2t_lockstep_ilp8_T64_ : pso_eytz8_2t_lockstep_ilp8_T64_;
  }
  id<MTLComputePipelineState> pso_eytz_4t_T64(bool d6) const {
    return d6 ? pso_eytz6_4t_lockstep_ilp8_T64_ : pso_eytz8_4t_lockstep_ilp8_T64_;
  }
  id<MTLComputePipelineState> pso_eytz_8t_T32(bool d6) const {
    return d6 ? pso_eytz6_8t_lockstep_ilp8_T32_ : pso_eytz8_8t_lockstep_ilp8_T32_;
  }
  id<MTLComputePipelineState> pso_eytz_k_T64(bool d6) const {
    return d6 ? pso_eytz6_k_tgxT64_ : pso_eytz8_k_tgxT64_;
  }
  id<MTLComputePipelineState> pso_eytz_dev_16t(bool d6) const {
    return d6 ? pso_eytz6_dev_16t_ : pso_eytz8_dev_16t_;
  }

  id<MTLComputePipelineState> pso_n16_f32_det_1t() const { return pso_n16_f32_det_1t_; }
  id<MTLComputePipelineState> pso_n16_f32_1t() const { return pso_n16_f32_1t_; }
  id<MTLComputePipelineState> pso_n16_f32_2t() const { return pso_n16_f32_2t_; }
  id<MTLComputePipelineState> pso_n16_f32_4t() const { return pso_n16_f32_4t_; }
  id<MTLComputePipelineState> pso_n16_f32_8t() const { return pso_n16_f32_8t_; }
  id<MTLComputePipelineState> pso_n16_f32_16t() const { return pso_n16_f32_16t_; }
  id<MTLComputePipelineState> pso_leaf_n16_f32() const { return pso_leaf_n16_f32_; }

  id<MTLComputePipelineState> pso_n16_f64_det_1t() const { return pso_n16_f64_det_1t_; }
  id<MTLComputePipelineState> pso_n16_f64_1t() const { return pso_n16_f64_1t_; }
  id<MTLComputePipelineState> pso_n16_f64_2t() const { return pso_n16_f64_2t_; }
  id<MTLComputePipelineState> pso_n16_f64_4t() const { return pso_n16_f64_4t_; }
  id<MTLComputePipelineState> pso_n16_f64_8t() const { return pso_n16_f64_8t_; }
  id<MTLComputePipelineState> pso_n16_f64_16t() const { return pso_n16_f64_16t_; }
  id<MTLComputePipelineState> pso_leaf_n16_f64() const { return pso_leaf_n16_f64_; }

  id<MTLComputePipelineState> pso_transpose_f32() const { return pso_transpose_f32_; }
  id<MTLComputePipelineState> pso_transpose_f64() const { return pso_transpose_f64_; }

  id<MTLComputePipelineState> pso_eytz_det_1t_T128(bool d6) const {
    return d6 ? pso_eytz6_det_1t_ilp8_T128_ : pso_eytz8_det_1t_ilp8_T128_;
  }
  id<MTLComputePipelineState> pso_eytz_det_1t_T64(bool d6) const {
    return d6 ? pso_eytz6_det_1t_ilp8_T64_ : pso_eytz8_det_1t_ilp8_T64_;
  }
  id<MTLComputePipelineState> pso_eytz_det_1t_T32(bool d6) const {
    return d6 ? pso_eytz6_det_1t_ilp8_T32_ : pso_eytz8_det_1t_ilp8_T32_;
  }
  id<MTLComputePipelineState> pso_eytz_det_4t_T64(bool d6) const {
    return d6 ? pso_eytz6_det_4t_ilp4_T64_ : pso_eytz8_det_4t_ilp4_T64_;
  }
  id<MTLComputePipelineState> pso_eytz_k_det_T64(bool d6) const {
    return d6 ? pso_eytz6_k_det_tgxT64_ : pso_eytz8_k_det_tgxT64_;
  }
  id<MTLComputePipelineState> pso_n8_det_ilp4_tgxT64() const { return pso_n8_det_ilp4_tgxT64_; }

  id<MTLComputePipelineState> pso_leaf_n8_tiled_tgx32() const { return pso_leaf_n8_tiled_tgx32_; }
  id<MTLComputePipelineState> pso_leaf_n8_tiled() const { return pso_leaf_n8_tiled_; }
  id<MTLComputePipelineState> pso_leaf_n16_f32_tiled() const { return pso_leaf_n16_f32_tiled_; }
  id<MTLComputePipelineState> pso_leaf_n16_f64_tiled() const { return pso_leaf_n16_f64_tiled_; }

  id<MTLComputePipelineState> pso_eytz_leaf_tiled_tgx32_i32(bool d6) const {
    return d6 ? pso_eytz6_leaf_tiled_tgx32_i32_ : pso_eytz8_leaf_tiled_tgx32_i32_;
  }
  id<MTLComputePipelineState> pso_leaf_n8_tiled_tgx32_i32() const { return pso_leaf_n8_tiled_tgx32_i32_; }
  id<MTLComputePipelineState> pso_leaf_n8_tiled_i32() const { return pso_leaf_n8_tiled_i32_; }
  id<MTLComputePipelineState> pso_leaf_n16_f32_tiled_i32() const { return pso_leaf_n16_f32_tiled_i32_; }
  id<MTLComputePipelineState> pso_leaf_n16_f64_tiled_i32() const { return pso_leaf_n16_f64_tiled_i32_; }

  id<MTLComputePipelineState> pso_n16_f32_4t_ilp4_tgxT64() const { return pso_n16_f32_4t_ilp4_tgxT64_; }
  id<MTLComputePipelineState> pso_n16_f64_4t_ilp4_tgxT32() const { return pso_n16_f64_4t_ilp4_tgxT32_; }
  id<MTLComputePipelineState> pso_convert_softmax_f64() const { return pso_convert_softmax_f64_; }
  id<MTLComputePipelineState> pso_cast_f64_to_f32() const { return pso_cast_f64_to_f32_; }

  id<MTLComputePipelineState> pso_eytz_es_bin_T64(bool d6) const {
    return d6 ? pso_eytz6_es_bin_tgxT64_ : pso_eytz8_es_bin_tgxT64_;
  }
  id<MTLComputePipelineState> pso_eytz_es_multi_T64(bool d6) const {
    return d6 ? pso_eytz6_es_multi_tgxT64_ : pso_eytz8_es_multi_tgxT64_;
  }
  id<MTLComputePipelineState> pso_n8_es_bin_tgxT64() const { return pso_n8_es_bin_tgxT64_; }
  id<MTLComputePipelineState> pso_n8_es_multi_tgxT64() const { return pso_n8_es_multi_tgxT64_; }
  id<MTLComputePipelineState> pso_n8_es_1t() const { return pso_n8_es_1t_; }
  id<MTLComputePipelineState> pso_n16_f32_es_1t() const { return pso_n16_f32_es_1t_; }
  id<MTLComputePipelineState> pso_n16_f64_es_1t() const { return pso_n16_f64_es_1t_; }

  id<MTLComputePipelineState> pso_treeshap(int mode, int q_idx) const {
    return pso_treeshap_[mode][q_idx];
  }
  id<MTLComputePipelineState> pso_treeshap_ls(int mode, int d_idx, int tg_idx) const {
    return pso_treeshap_ls_[mode][d_idx][tg_idx];
  }
  id<MTLComputePipelineState> pso_treeshap_ls_dd(int mode, int d_idx, int tg_idx) const {
    return pso_treeshap_ls_dd_[mode][d_idx][tg_idx];
  }
  id<MTLBuffer> buf_quad_table() const { return buf_quad_table_; }
  id<MTLBuffer> buf_quad_table_f32() const { return buf_quad_table_f32_; }
  id<MTLBuffer> buf_dummy() const { return buf_dummy_; }

  id<MTLBuffer> UploadPrivateBuffer(const void* data, size_t bytes) const {
    if (device_ == nil || queue_ == nil || bytes == 0) {
      return nil;
    }
    id<MTLBuffer> stage = [device_ newBufferWithBytes:data
                                               length:bytes
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> priv = [device_ newBufferWithLength:bytes
                                              options:MTLResourceStorageModePrivate];
    if (stage == nil || priv == nil) {
      return stage;  // graceful fallback to shared if private fails
    }
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue_ commandBuffer];
      id<MTLBlitCommandEncoder> blit = (cb != nil) ? [cb blitCommandEncoder] : nil;
      if (cb == nil || blit == nil) {
        return stage;
      }
      [blit copyFromBuffer:stage sourceOffset:0 toBuffer:priv destinationOffset:0 size:bytes];
      [blit endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] == MTLCommandBufferStatusError) {
        return stage;
      }
    }
    return priv;
  }

 private:
  MetalPredRuntime() {
    @autoreleasepool {
      const char* prof_env = std::getenv("FALCATA_METAL_PREDICT_PROFILE");
      profile_enabled_ = (prof_env != nullptr && prof_env[0] == '1');

      long ps = sysconf(_SC_PAGESIZE);
      page_size_ = (ps > 0) ? static_cast<size_t>(ps) : 16384u;

      metal::MetalContext& ctx = metal::MetalContext::Instance();
      if (!ctx.IsAvailable()) {
        return;
      }
      device_ = (__bridge id<MTLDevice>)ctx.device();
      queue_ = (__bridge id<MTLCommandQueue>)ctx.command_queue();
      if (device_ == nil || queue_ == nil) {
        device_ = nil;
        queue_ = nil;
        return;
      }

      auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
        try {
          void* ptr = ctx.GetOrCreatePipeline("falcata_predictor_v4", kMetalPredictShaders, name);
          return (__bridge id<MTLComputePipelineState>)ptr;
        } catch (const std::exception& ex) {
          Log::Warning("MetalPredictor: pipeline '%s' failed: %s", name, ex.what());
          return nil;
        }
      };

      pso_n8_det_1t_ = make_pso("infer_n8_det_1t");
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
      pso_n8_fast_lockstep_tgxT64_ = make_pso("infer_n8_fast_lockstep_ilp8_tgxT64");

      pso_eytz6_1t_ilp8_T128_ = make_pso("eytz6_1t_ilp8_T128");
      pso_eytz8_1t_ilp8_T128_ = make_pso("eytz8_1t_ilp8_T128");
      pso_eytz6_2t_lockstep_ilp8_T64_ = make_pso("eytz6_2t_lockstep_ilp8_T64");
      pso_eytz8_2t_lockstep_ilp8_T64_ = make_pso("eytz8_2t_lockstep_ilp8_T64");
      pso_eytz6_4t_lockstep_ilp8_T64_ = make_pso("eytz6_4t_lockstep_ilp8_T64");
      pso_eytz8_4t_lockstep_ilp8_T64_ = make_pso("eytz8_4t_lockstep_ilp8_T64");
      pso_eytz6_8t_lockstep_ilp8_T32_ = make_pso("eytz6_8t_lockstep_ilp8_T32");
      pso_eytz8_8t_lockstep_ilp8_T32_ = make_pso("eytz8_8t_lockstep_ilp8_T32");
      pso_eytz6_k_tgxT64_ = make_pso("eytz6_k_tgxT64");
      pso_eytz8_k_tgxT64_ = make_pso("eytz8_k_tgxT64");
      pso_eytz6_dev_16t_ = make_pso("eytz6_dev_16t");
      pso_eytz8_dev_16t_ = make_pso("eytz8_dev_16t");

      pso_n16_f32_det_1t_ = make_pso("infer_n16_f32_det_1t");
      pso_n16_f32_1t_ = make_pso("infer_n16_f32_1t");
      pso_n16_f32_2t_ = make_pso("infer_n16_f32_2t");
      pso_n16_f32_4t_ = make_pso("infer_n16_f32_4t");
      pso_n16_f32_8t_ = make_pso("infer_n16_f32_8t");
      pso_n16_f32_16t_ = make_pso("infer_n16_f32_16t");
      pso_leaf_n16_f32_ = make_pso("infer_leaf_n16_f32");

      pso_n16_f64_det_1t_ = make_pso("infer_n16_f64_det_1t");
      pso_n16_f64_1t_ = make_pso("infer_n16_f64_1t");
      pso_n16_f64_2t_ = make_pso("infer_n16_f64_2t");
      pso_n16_f64_4t_ = make_pso("infer_n16_f64_4t");
      pso_n16_f64_8t_ = make_pso("infer_n16_f64_8t");
      pso_n16_f64_16t_ = make_pso("infer_n16_f64_16t");
      pso_leaf_n16_f64_ = make_pso("infer_leaf_n16_f64");

      pso_transpose_f32_ = make_pso("transpose_colmajor_f32");
      pso_transpose_f64_ = make_pso("transpose_colmajor_f64");

      pso_eytz6_det_1t_ilp8_T128_ = make_pso("eytz6_det_1t_ilp8_T128");
      pso_eytz8_det_1t_ilp8_T128_ = make_pso("eytz8_det_1t_ilp8_T128");
      pso_eytz6_det_1t_ilp8_T64_ = make_pso("eytz6_det_1t_ilp8_T64");
      pso_eytz8_det_1t_ilp8_T64_ = make_pso("eytz8_det_1t_ilp8_T64");
      pso_eytz6_det_1t_ilp8_T32_ = make_pso("eytz6_det_1t_ilp8_T32");
      pso_eytz8_det_1t_ilp8_T32_ = make_pso("eytz8_det_1t_ilp8_T32");
      pso_eytz6_det_4t_ilp4_T64_ = make_pso("eytz6_det_4t_ilp4_T64");
      pso_eytz8_det_4t_ilp4_T64_ = make_pso("eytz8_det_4t_ilp4_T64");
      pso_eytz6_k_det_tgxT64_ = make_pso("eytz6_k_det_tgxT64");
      pso_eytz8_k_det_tgxT64_ = make_pso("eytz8_k_det_tgxT64");
      pso_n8_det_ilp4_tgxT64_ = make_pso("infer_n8_det_ilp4_tgxT64");

      pso_leaf_n8_tiled_tgx32_ = make_pso("infer_leaf_n8_tiled_tgx32");
      pso_leaf_n8_tiled_ = make_pso("infer_leaf_n8_tiled");
      pso_leaf_n16_f32_tiled_ = make_pso("infer_leaf_n16_f32_tiled");
      pso_leaf_n16_f64_tiled_ = make_pso("infer_leaf_n16_f64_tiled");

      pso_eytz6_leaf_tiled_tgx32_i32_ = make_pso("eytz6_leaf_tiled_tgx32_i32");
      pso_eytz8_leaf_tiled_tgx32_i32_ = make_pso("eytz8_leaf_tiled_tgx32_i32");
      pso_leaf_n8_tiled_tgx32_i32_ = make_pso("infer_leaf_n8_tiled_tgx32_i32");
      pso_leaf_n8_tiled_i32_ = make_pso("infer_leaf_n8_tiled_i32");
      pso_leaf_n16_f32_tiled_i32_ = make_pso("infer_leaf_n16_f32_tiled_i32");
      pso_leaf_n16_f64_tiled_i32_ = make_pso("infer_leaf_n16_f64_tiled_i32");

      pso_n16_f32_4t_ilp4_tgxT64_ = make_pso("infer_n16_f32_4t_ilp4_tgxT64");
      pso_n16_f64_4t_ilp4_tgxT32_ = make_pso("infer_n16_f64_4t_ilp4_tgxT32");
      pso_convert_softmax_f64_ = make_pso("convert_output_softmax_f64");
      pso_cast_f64_to_f32_ = make_pso("cast_f64_to_f32");

      pso_eytz6_es_bin_tgxT64_ = make_pso("eytz6_es_bin_tgxT64");
      pso_eytz8_es_bin_tgxT64_ = make_pso("eytz8_es_bin_tgxT64");
      pso_eytz6_es_multi_tgxT64_ = make_pso("eytz6_es_multi_tgxT64");
      pso_eytz8_es_multi_tgxT64_ = make_pso("eytz8_es_multi_tgxT64");
      pso_n8_es_bin_tgxT64_ = make_pso("infer_n8_es_bin_tgxT64");
      pso_n8_es_multi_tgxT64_ = make_pso("infer_n8_es_multi_tgxT64");
      pso_n8_es_1t_ = make_pso("infer_n8_es_1t");
      pso_n16_f32_es_1t_ = make_pso("infer_n16_f32_es_1t");
      pso_n16_f64_es_1t_ = make_pso("infer_n16_f64_es_1t");

      const char* shap_names[3][4] = {
          {"treeshap_quad_n8_q4", "treeshap_quad_n8_q8", "treeshap_quad_n8_q16", "treeshap_quad_n8_q32"},
          {"treeshap_quad_n16_f32_q4", "treeshap_quad_n16_f32_q8", "treeshap_quad_n16_f32_q16", "treeshap_quad_n16_f32_q32"},
          {"treeshap_quad_n16_f64_q4", "treeshap_quad_n16_f64_q8", "treeshap_quad_n16_f64_q16", "treeshap_quad_n16_f64_q32"},
      };
      const char* shap_ls_names[3][3][2] = {
          {{"treeshap_ls_n8_d8_tg", "treeshap_ls_n8_d8_dev"},
           {"treeshap_ls_n8_d16_tg", "treeshap_ls_n8_d16_dev"},
           {"treeshap_ls_n8_d32_tg", "treeshap_ls_n8_d32_dev"}},
          {{"treeshap_ls_n16_f32_d8_tg", "treeshap_ls_n16_f32_d8_dev"},
           {"treeshap_ls_n16_f32_d16_tg", "treeshap_ls_n16_f32_d16_dev"},
           {"treeshap_ls_n16_f32_d32_tg", "treeshap_ls_n16_f32_d32_dev"}},
          {{"treeshap_ls_n16_f64_d8_tg", "treeshap_ls_n16_f64_d8_dev"},
           {"treeshap_ls_n16_f64_d16_tg", "treeshap_ls_n16_f64_d16_dev"},
           {"treeshap_ls_n16_f64_d32_tg", "treeshap_ls_n16_f64_d32_dev"}},
      };
      const char* shap_ls_dd_names[3][3][2] = {
          {{"treeshap_ls_dd_n8_d8_tg", "treeshap_ls_dd_n8_d8_dev"},
           {"treeshap_ls_dd_n8_d16_tg", "treeshap_ls_dd_n8_d16_dev"},
           {"treeshap_ls_dd_n8_d32_tg", "treeshap_ls_dd_n8_d32_dev"}},
          {{"treeshap_ls_dd_n16_f32_d8_tg", "treeshap_ls_dd_n16_f32_d8_dev"},
           {"treeshap_ls_dd_n16_f32_d16_tg", "treeshap_ls_dd_n16_f32_d16_dev"},
           {"treeshap_ls_dd_n16_f32_d32_tg", "treeshap_ls_dd_n16_f32_d32_dev"}},
          {{"treeshap_ls_dd_n16_f64_d8_tg", "treeshap_ls_dd_n16_f64_d8_dev"},
           {"treeshap_ls_dd_n16_f64_d16_tg", "treeshap_ls_dd_n16_f64_d16_dev"},
           {"treeshap_ls_dd_n16_f64_d32_tg", "treeshap_ls_dd_n16_f64_d32_dev"}},
      };
      bool shap_ok = true;
      for (int m = 0; m < 3; ++m) {
        for (int q = 0; q < 4; ++q) {
          pso_treeshap_[m][q] = make_pso(shap_names[m][q]);
          if (pso_treeshap_[m][q] == nil) {
            shap_ok = false;
          }
        }
        for (int d = 0; d < 3; ++d) {
          for (int tg = 0; tg < 2; ++tg) {
            pso_treeshap_ls_[m][d][tg] = make_pso(shap_ls_names[m][d][tg]);
            pso_treeshap_ls_dd_[m][d][tg] = make_pso(shap_ls_dd_names[m][d][tg]);
            if (pso_treeshap_ls_[m][d][tg] == nil || pso_treeshap_ls_dd_[m][d][tg] == nil) {
              shap_ok = false;
            }
          }
        }
      }

      const QuadTableDD qt = BuildQuadTableDD();
      buf_quad_table_ = UploadPrivateBuffer(&qt, sizeof(qt));
      const QuadTableF32 qtf32 = BuildQuadTableF32();
      buf_quad_table_f32_ = UploadPrivateBuffer(&qtf32, sizeof(qtf32));
      const uint32_t zero_dummy = 0u;
      buf_dummy_ = UploadPrivateBuffer(&zero_dummy, sizeof(zero_dummy));

      available_ = (pso_n8_det_1t_ != nil && pso_n8_1t_ != nil && pso_n8_2t_ != nil &&
                    pso_n8_4t_ilp2_ != nil &&
                    pso_n8_4t_ilp4_tgx16k_ != nil && pso_n8_8t_ != nil && pso_n8_16t_ != nil &&
                    pso_leaf_n8_ != nil &&
                    pso_n8_fast_1t_ != nil && pso_n8_fast_2t_ != nil && pso_n8_fast_4t_ilp2_ != nil &&
                    pso_n8_fast_4t_ilp4_tgx16k_ != nil && pso_n8_fast_4t_ilp4_tgx16k_tile_ != nil &&
                    pso_reduce_tiles_ != nil && pso_n8_fast_8t_ != nil && pso_n8_fast_16t_ != nil &&
                    pso_n8_fast_lockstep_tgxT64_ != nil &&
                    pso_eytz6_1t_ilp8_T128_ != nil && pso_eytz8_1t_ilp8_T128_ != nil &&
                    pso_eytz6_2t_lockstep_ilp8_T64_ != nil && pso_eytz8_2t_lockstep_ilp8_T64_ != nil &&
                    pso_eytz6_4t_lockstep_ilp8_T64_ != nil && pso_eytz8_4t_lockstep_ilp8_T64_ != nil &&
                    pso_eytz6_8t_lockstep_ilp8_T32_ != nil && pso_eytz8_8t_lockstep_ilp8_T32_ != nil &&
                    pso_eytz6_k_tgxT64_ != nil && pso_eytz8_k_tgxT64_ != nil &&
                    pso_eytz6_dev_16t_ != nil && pso_eytz8_dev_16t_ != nil &&
                    pso_n16_f32_det_1t_ != nil && pso_n16_f32_1t_ != nil && pso_n16_f32_2t_ != nil &&
                    pso_n16_f32_4t_ != nil && pso_n16_f32_8t_ != nil && pso_n16_f32_16t_ != nil &&
                    pso_leaf_n16_f32_ != nil &&
                    pso_n16_f64_det_1t_ != nil && pso_n16_f64_1t_ != nil && pso_n16_f64_2t_ != nil &&
                    pso_n16_f64_4t_ != nil && pso_n16_f64_8t_ != nil && pso_n16_f64_16t_ != nil &&
                    pso_leaf_n16_f64_ != nil &&
                    pso_transpose_f32_ != nil && pso_transpose_f64_ != nil &&
                    pso_eytz6_det_1t_ilp8_T128_ != nil && pso_eytz8_det_1t_ilp8_T128_ != nil &&
                    pso_eytz6_det_1t_ilp8_T64_ != nil && pso_eytz8_det_1t_ilp8_T64_ != nil &&
                    pso_eytz6_det_1t_ilp8_T32_ != nil && pso_eytz8_det_1t_ilp8_T32_ != nil &&
                    pso_eytz6_det_4t_ilp4_T64_ != nil && pso_eytz8_det_4t_ilp4_T64_ != nil &&
                    pso_eytz6_k_det_tgxT64_ != nil && pso_eytz8_k_det_tgxT64_ != nil &&
                    pso_n8_det_ilp4_tgxT64_ != nil &&
                    pso_leaf_n8_tiled_tgx32_ != nil && pso_leaf_n8_tiled_ != nil &&
                    pso_leaf_n16_f32_tiled_ != nil && pso_leaf_n16_f64_tiled_ != nil &&
                    pso_eytz6_leaf_tiled_tgx32_i32_ != nil && pso_eytz8_leaf_tiled_tgx32_i32_ != nil &&
                    pso_leaf_n8_tiled_tgx32_i32_ != nil && pso_leaf_n8_tiled_i32_ != nil &&
                    pso_leaf_n16_f32_tiled_i32_ != nil && pso_leaf_n16_f64_tiled_i32_ != nil &&
                    pso_n16_f32_4t_ilp4_tgxT64_ != nil && pso_n16_f64_4t_ilp4_tgxT32_ != nil &&
                    pso_convert_softmax_f64_ != nil && pso_cast_f64_to_f32_ != nil &&
                    pso_eytz6_es_bin_tgxT64_ != nil && pso_eytz8_es_bin_tgxT64_ != nil &&
                    pso_eytz6_es_multi_tgxT64_ != nil && pso_eytz8_es_multi_tgxT64_ != nil &&
                    pso_n8_es_bin_tgxT64_ != nil && pso_n8_es_multi_tgxT64_ != nil &&
                    pso_n8_es_1t_ != nil && pso_n16_f32_es_1t_ != nil && pso_n16_f64_es_1t_ != nil &&
                    buf_dummy_ != nil);
      shap_available_ = (shap_ok && buf_quad_table_ != nil && buf_quad_table_f32_ != nil);
    }
  }

  bool available_ = false;
  bool shap_available_ = false;
  bool profile_enabled_ = false;
  size_t page_size_ = 16384u;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;

  id<MTLComputePipelineState> pso_n8_det_1t_ = nil;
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
  id<MTLComputePipelineState> pso_n8_fast_lockstep_tgxT64_ = nil;

  id<MTLComputePipelineState> pso_eytz6_1t_ilp8_T128_ = nil;
  id<MTLComputePipelineState> pso_eytz8_1t_ilp8_T128_ = nil;
  id<MTLComputePipelineState> pso_eytz6_2t_lockstep_ilp8_T64_ = nil;
  id<MTLComputePipelineState> pso_eytz8_2t_lockstep_ilp8_T64_ = nil;
  id<MTLComputePipelineState> pso_eytz6_4t_lockstep_ilp8_T64_ = nil;
  id<MTLComputePipelineState> pso_eytz8_4t_lockstep_ilp8_T64_ = nil;
  id<MTLComputePipelineState> pso_eytz6_8t_lockstep_ilp8_T32_ = nil;
  id<MTLComputePipelineState> pso_eytz8_8t_lockstep_ilp8_T32_ = nil;
  id<MTLComputePipelineState> pso_eytz6_k_tgxT64_ = nil;
  id<MTLComputePipelineState> pso_eytz8_k_tgxT64_ = nil;
  id<MTLComputePipelineState> pso_eytz6_dev_16t_ = nil;
  id<MTLComputePipelineState> pso_eytz8_dev_16t_ = nil;

  id<MTLComputePipelineState> pso_n16_f32_det_1t_ = nil;
  id<MTLComputePipelineState> pso_n16_f32_1t_ = nil;
  id<MTLComputePipelineState> pso_n16_f32_2t_ = nil;
  id<MTLComputePipelineState> pso_n16_f32_4t_ = nil;
  id<MTLComputePipelineState> pso_n16_f32_8t_ = nil;
  id<MTLComputePipelineState> pso_n16_f32_16t_ = nil;
  id<MTLComputePipelineState> pso_leaf_n16_f32_ = nil;

  id<MTLComputePipelineState> pso_n16_f64_det_1t_ = nil;
  id<MTLComputePipelineState> pso_n16_f64_1t_ = nil;
  id<MTLComputePipelineState> pso_n16_f64_2t_ = nil;
  id<MTLComputePipelineState> pso_n16_f64_4t_ = nil;
  id<MTLComputePipelineState> pso_n16_f64_8t_ = nil;
  id<MTLComputePipelineState> pso_n16_f64_16t_ = nil;
  id<MTLComputePipelineState> pso_leaf_n16_f64_ = nil;

  id<MTLComputePipelineState> pso_transpose_f32_ = nil;
  id<MTLComputePipelineState> pso_transpose_f64_ = nil;

  id<MTLComputePipelineState> pso_eytz6_det_1t_ilp8_T128_ = nil;
  id<MTLComputePipelineState> pso_eytz8_det_1t_ilp8_T128_ = nil;
  id<MTLComputePipelineState> pso_eytz6_det_1t_ilp8_T64_ = nil;
  id<MTLComputePipelineState> pso_eytz8_det_1t_ilp8_T64_ = nil;
  id<MTLComputePipelineState> pso_eytz6_det_1t_ilp8_T32_ = nil;
  id<MTLComputePipelineState> pso_eytz8_det_1t_ilp8_T32_ = nil;
  id<MTLComputePipelineState> pso_eytz6_det_4t_ilp4_T64_ = nil;
  id<MTLComputePipelineState> pso_eytz8_det_4t_ilp4_T64_ = nil;
  id<MTLComputePipelineState> pso_eytz6_k_det_tgxT64_ = nil;
  id<MTLComputePipelineState> pso_eytz8_k_det_tgxT64_ = nil;
  id<MTLComputePipelineState> pso_n8_det_ilp4_tgxT64_ = nil;

  id<MTLComputePipelineState> pso_leaf_n8_tiled_tgx32_ = nil;
  id<MTLComputePipelineState> pso_leaf_n8_tiled_ = nil;
  id<MTLComputePipelineState> pso_leaf_n16_f32_tiled_ = nil;
  id<MTLComputePipelineState> pso_leaf_n16_f64_tiled_ = nil;

  id<MTLComputePipelineState> pso_eytz6_leaf_tiled_tgx32_i32_ = nil;
  id<MTLComputePipelineState> pso_eytz8_leaf_tiled_tgx32_i32_ = nil;
  id<MTLComputePipelineState> pso_leaf_n8_tiled_tgx32_i32_ = nil;
  id<MTLComputePipelineState> pso_leaf_n8_tiled_i32_ = nil;
  id<MTLComputePipelineState> pso_leaf_n16_f32_tiled_i32_ = nil;
  id<MTLComputePipelineState> pso_leaf_n16_f64_tiled_i32_ = nil;

  id<MTLComputePipelineState> pso_n16_f32_4t_ilp4_tgxT64_ = nil;
  id<MTLComputePipelineState> pso_n16_f64_4t_ilp4_tgxT32_ = nil;
  id<MTLComputePipelineState> pso_convert_softmax_f64_ = nil;
  id<MTLComputePipelineState> pso_cast_f64_to_f32_ = nil;

  id<MTLComputePipelineState> pso_eytz6_es_bin_tgxT64_ = nil;
  id<MTLComputePipelineState> pso_eytz8_es_bin_tgxT64_ = nil;
  id<MTLComputePipelineState> pso_eytz6_es_multi_tgxT64_ = nil;
  id<MTLComputePipelineState> pso_eytz8_es_multi_tgxT64_ = nil;
  id<MTLComputePipelineState> pso_n8_es_bin_tgxT64_ = nil;
  id<MTLComputePipelineState> pso_n8_es_multi_tgxT64_ = nil;
  id<MTLComputePipelineState> pso_n8_es_1t_ = nil;
  id<MTLComputePipelineState> pso_n16_f32_es_1t_ = nil;
  id<MTLComputePipelineState> pso_n16_f64_es_1t_ = nil;

  id<MTLComputePipelineState> pso_treeshap_[3][4] = {};
  id<MTLComputePipelineState> pso_treeshap_ls_[3][3][2] = {};
  id<MTLComputePipelineState> pso_treeshap_ls_dd_[3][3][2] = {};
  id<MTLBuffer> buf_quad_table_ = nil;
  id<MTLBuffer> buf_quad_table_f32_ = nil;
  id<MTLBuffer> buf_dummy_ = nil;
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

void PredictOnCPU(const GBDT* gbdt, const void* data, int data_type,
                  int32_t full_nrow, int32_t row_offset, int32_t nrow, int32_t ncol,
                  int is_row_major, int predict_type, const Boosting::PredictRange& range,
                  const Boosting::TreeRangeView& view, const MetalEarlyStopConfig& early_stop,
                  double* out_result, bool allow_omp = true) {
  if (nrow <= 0) {
    return;
  }
  const int num_feature = std::max(0, view.num_feature);
  const int K = view.num_tree_per_iteration;
  const int total_trees = range.num_iteration * K;
  const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
  const bool is_contrib = (predict_type == C_API_PREDICT_CONTRIB);
  const bool is_raw = (predict_type == C_API_PREDICT_RAW_SCORE);
  const int num_out = is_leaf ? total_trees
                              : (is_contrib ? K * (num_feature + 1) : view.num_output);

  const bool has_es = !is_leaf && !is_contrib && early_stop.mode != 0 &&
                      early_stop.round_period > 0 && early_stop.round_period <= range.num_iteration;
  PredictionEarlyStopInstance es_inst;
  const PredictionEarlyStopInstance* es_ptr = nullptr;
  if (has_es) {
    PredictionEarlyStopConfig es_cfg;
    es_cfg.round_period = early_stop.round_period;
    es_cfg.margin_threshold = early_stop.margin_threshold;
    es_inst = CreatePredictionEarlyStopInstance(early_stop.mode == 1 ? "binary" : "multiclass", es_cfg);
    es_ptr = &es_inst;
  }

  if (!is_leaf && !is_contrib && !has_es && is_row_major != 0 &&
      data_type == C_API_DTYPE_FLOAT32 && ncol >= num_feature && gbdt->SupportsDenseFloatPredict()) {
    const float* base = reinterpret_cast<const float*>(data) + static_cast<size_t>(row_offset) * ncol;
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

  const bool need_sanitize = gbdt->NeedsZeroThresholdSanitize();
  const bool direct_f64 = (is_row_major != 0 && data_type == C_API_DTYPE_FLOAT64 &&
                           ncol >= num_feature && !need_sanitize);
  const int copy_cols = std::min(ncol, num_feature);
  constexpr int32_t kBlock = 64;
  const int64_t nblocks = (static_cast<int64_t>(nrow) + kBlock - 1) / kBlock;
  const int64_t work_scale = is_contrib ? 64 : 1;
  const int n_threads = (allow_omp && OMP_NUM_THREADS() > 1 &&
                         static_cast<int64_t>(nrow) * std::max(1, total_trees) * work_scale >= 8192)
                            ? OMP_NUM_THREADS()
                            : 1;

  auto run_blk = [&](int64_t b, std::vector<double>* stage) {
    const int32_t r0 = static_cast<int32_t>(b * kBlock);
    const int32_t nr = std::min<int32_t>(kBlock, nrow - r0);
    const double* row_ptrs[kBlock];
    if (direct_f64) {
      const double* base = reinterpret_cast<const double*>(data) + static_cast<size_t>(row_offset) * ncol;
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
        const size_t global_r = static_cast<size_t>(row_offset + r0 + r);
        if (is_row_major != 0) {
          if (data_type == C_API_DTYPE_FLOAT32) {
            const float* src = reinterpret_cast<const float*>(data) + global_r * ncol;
            for (int c = 0; c < copy_cols; ++c) {
              double v = static_cast<double>(src[c]);
              if (need_sanitize && !(std::fabs(v) > kZeroThreshold || std::isnan(v))) {
                v = 0.0;
              }
              dst[c] = v;
            }
          } else {
            const double* src = reinterpret_cast<const double*>(data) + global_r * ncol;
            for (int c = 0; c < copy_cols; ++c) {
              double v = src[c];
              if (need_sanitize && !(std::fabs(v) > kZeroThreshold || std::isnan(v))) {
                v = 0.0;
              }
              dst[c] = v;
            }
          }
        } else {
          if (data_type == C_API_DTYPE_FLOAT32) {
            const float* base = reinterpret_cast<const float*>(data);
            for (int c = 0; c < copy_cols; ++c) {
              double v = static_cast<double>(base[static_cast<size_t>(c) * full_nrow + global_r]);
              if (need_sanitize && !(std::fabs(v) > kZeroThreshold || std::isnan(v))) {
                v = 0.0;
              }
              dst[c] = v;
            }
          } else {
            const double* base = reinterpret_cast<const double*>(data);
            for (int c = 0; c < copy_cols; ++c) {
              double v = base[static_cast<size_t>(c) * full_nrow + global_r];
              if (need_sanitize && !(std::fabs(v) > kZeroThreshold || std::isnan(v))) {
                v = 0.0;
              }
              dst[c] = v;
            }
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
    } else if (is_contrib) {
      for (int32_t r = 0; r < nr; ++r) {
        gbdt->PredictContribInRange(row_ptrs[r], out_blk + static_cast<size_t>(r) * num_out, range);
      }
    } else {
      gbdt->PredictDenseBatchInRange(row_ptrs, nr, out_blk, is_raw, es_ptr, range);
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

void PredictLeafOnCPU(const GBDT* gbdt, const void* data, int data_type,
                      int32_t full_nrow, int32_t row_offset, int32_t nrow, int32_t ncol,
                      int is_row_major, const Boosting::PredictRange& range,
                      const Boosting::TreeRangeView& view, const MetalEarlyStopConfig& early_stop,
                      int32_t* out_leaf_i32, bool allow_omp = true) {
  if (nrow <= 0) {
    return;
  }
  const int total_trees = range.num_iteration * view.num_tree_per_iteration;
  if (total_trees <= 0) {
    return;
  }
  constexpr int32_t kChunk = 256;
  std::vector<double> tmp(static_cast<size_t>(std::min(nrow, kChunk)) * total_trees);
  for (int32_t r0 = 0; r0 < nrow; r0 += kChunk) {
    const int32_t nr = std::min(kChunk, nrow - r0);
    PredictOnCPU(gbdt, data, data_type, full_nrow, row_offset + r0, nr, ncol, is_row_major,
                 C_API_PREDICT_LEAF_INDEX, range, view, early_stop, tmp.data(), allow_omp);
    const size_t n = static_cast<size_t>(nr) * total_trees;
    int32_t* dst = out_leaf_i32 + static_cast<size_t>(r0) * total_trees;
    for (size_t i = 0; i < n; ++i) {
      dst[i] = static_cast<int32_t>(tmp[i]);
    }
  }
}

void CopyFromMTLBufferToHost(id<MTLBuffer> buf, size_t offset, size_t bytes, void* dst) {
  if (bytes == 0 || buf == nil) {
    return;
  }
  if ([buf storageMode] != MTLStorageModePrivate && [buf contents] != nullptr) {
    std::memcpy(dst, static_cast<const uint8_t*>([buf contents]) + offset, bytes);
    return;
  }
  @autoreleasepool {
    const MetalPredRuntime& rt = MetalPredRuntime::Instance();
    id<MTLBuffer> stage = [rt.device() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
    id<MTLBlitCommandEncoder> blit = (cb != nil) ? [cb blitCommandEncoder] : nil;
    if (stage == nil || cb == nil || blit == nil) {
      Log::Fatal("MetalPredictor: failed to read Private MTLBuffer to host");
    }
    [blit copyFromBuffer:buf sourceOffset:offset toBuffer:stage destinationOffset:0 size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] == MTLCommandBufferStatusError) {
      Log::Fatal("MetalPredictor: blit readback from Private MTLBuffer failed");
    }
    std::memcpy(dst, [stage contents], bytes);
  }
}

void CopyFromHostToMTLBuffer(const void* src, size_t bytes, id<MTLBuffer> buf, size_t offset) {
  if (bytes == 0 || buf == nil) {
    return;
  }
  if ([buf storageMode] != MTLStorageModePrivate && [buf contents] != nullptr) {
    std::memcpy(static_cast<uint8_t*>([buf contents]) + offset, src, bytes);
    return;
  }
  @autoreleasepool {
    const MetalPredRuntime& rt = MetalPredRuntime::Instance();
    id<MTLBuffer> stage = [rt.device() newBufferWithBytes:src
                                                   length:bytes
                                                  options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
    id<MTLBlitCommandEncoder> blit = (cb != nil) ? [cb blitCommandEncoder] : nil;
    if (stage == nil || cb == nil || blit == nil) {
      Log::Fatal("MetalPredictor: failed to upload host data to Private MTLBuffer");
    }
    [blit copyFromBuffer:stage sourceOffset:0 toBuffer:buf destinationOffset:offset size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] == MTLCommandBufferStatusError) {
      Log::Fatal("MetalPredictor: blit upload to Private MTLBuffer failed");
    }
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
    buf_eytz_nodes_ = nil;
    buf_eytz_leaves_ = nil;
    buf_eytz_leaves_f64_ = nil;
    buf_eytz_leaf_idx_ = nil;
    buf_nodes16_f32_ = nil;
    buf_nodes16_f64_ = nil;
    buf_tree_offsets_ = nil;
    buf_leaf_dd_ = nil;
    buf_leaf_f64_ = nil;
    buf_cat_words_ = nil;
    buf_shap_node_zf_ = nil;
    buf_shap_leaf_dd_ = nil;
    buf_shap_ops_ = nil;
    buf_shap_op_lo_ = nil;
    buf_shap_op_offsets_ = nil;
    buf_shap_expected_f64_ = nil;
    buf_shap_quad_order_ = nil;
    shap_valid_ = false;
    shap_ls_ok_ = true;
    tree_depths_.clear();
    packed_trees_ = view.trees;
    num_tree_per_iteration_ = view.num_tree_per_iteration;
    num_feature_ = view.num_feature;
    can_use_n8_ = (num_feature_ <= 16384);
    max_tree_depth_ = 0;
    eytz_depth_ = 0u;
    all_leaves_dd_safe_ = true;
    total_slots_ = 0;

    using P = TreeDevicePacker;
    std::vector<uint32_t> tree_offsets;
    tree_offsets.reserve(view.trees.size());
    tree_depths_.reserve(view.trees.size());
    std::vector<Float2> leaf_dd;
    std::vector<uint64_t> leaf_f64;
    std::vector<std::pair<int, int>> depth_stack;

    int64_t leaf_total = 0;
    for (const Tree* tree : view.trees) {
      if (tree == nullptr || P::IsLinear(*tree) || P::LeafDim(*tree) != 1 || P::NumOblique(*tree) > 0) {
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
        uint64_t lv_bits = 0;
        std::memcpy(&lv_bits, &lv, sizeof(lv_bits));
        leaf_f64.push_back(lv_bits);
      }
      leaf_total += n_leaves;

      int this_tree_depth = 0;
      if (n_leaves > 1) {
        const auto& lc = P::LeftChild(*tree);
        const auto& rc = P::RightChild(*tree);
        depth_stack.clear();
        depth_stack.emplace_back(0, 0);
        while (!depth_stack.empty()) {
          const int cur = depth_stack.back().first;
          const int dp = depth_stack.back().second;
          depth_stack.pop_back();
          if (lc[cur] < 0) {
            if (dp + 1 > this_tree_depth) this_tree_depth = dp + 1;
          } else {
            depth_stack.emplace_back(lc[cur], dp + 1);
          }
          if (rc[cur] < 0) {
            if (dp + 1 > this_tree_depth) this_tree_depth = dp + 1;
          } else {
            depth_stack.emplace_back(rc[cur], dp + 1);
          }
        }
      }
      tree_depths_.push_back(this_tree_depth);
      if (this_tree_depth > max_tree_depth_) {
        max_tree_depth_ = this_tree_depth;
      }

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

    const MetalPredRuntime& rt = MetalPredRuntime::Instance();
    buf_tree_offsets_ = rt.UploadPrivateBuffer(tree_offsets.data(), tree_offsets.size() * sizeof(uint32_t));
    buf_leaf_dd_ = rt.UploadPrivateBuffer(leaf_dd.data(), leaf_dd.size() * sizeof(Float2));
    buf_leaf_f64_ = rt.UploadPrivateBuffer(leaf_f64.data(), leaf_f64.size() * sizeof(uint64_t));
    if (buf_tree_offsets_ == nil || buf_leaf_dd_ == nil || buf_leaf_f64_ == nil) {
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
        TreeNode8& node = nodes[slot_cursor++];
        node.left = 0;
        node.feat_flag = 0x8000u;
        node.val = direct_leaf_float ? static_cast<float>(P::LeafValue(t, 0, 0))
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

    target = MetalPredRuntime::Instance().UploadPrivateBuffer(nodes.data(), nodes.size() * sizeof(TreeNode8));
    return target != nil;
  }

  bool EnsureNodes8() { return BuildNodes8(buf_nodes8_, /*direct_leaf_float=*/false); }

  bool EnsureNodes8Fast() { return BuildNodes8(buf_nodes8_fast_, /*direct_leaf_float=*/true); }

  bool EnsureEytzinger8(bool need_f32_leaves, bool need_f64_leaves, bool need_leaf_idx = false) {
    const bool have_nodes = (buf_eytz_nodes_ != nil);
    const bool have_f32 = (!need_f32_leaves || buf_eytz_leaves_ != nil);
    const bool have_f64 = (!need_f64_leaves || buf_eytz_leaves_f64_ != nil);
    const bool have_lidx = (!need_leaf_idx || buf_eytz_leaf_idx_ != nil);
    if (have_nodes && have_f32 && have_f64 && have_lidx) {
      return true;
    }
    if (!can_use_n8_ || max_tree_depth_ > 8 || packed_trees_.size() > 4096) {
      return false;
    }
    eytz_depth_ = (max_tree_depth_ <= 6) ? 6u : 8u;
    const uint32_t stride = 1u << eytz_depth_;
    const size_t total_trees = packed_trees_.size();

    using P = TreeDevicePacker;
    const bool build_nodes = !have_nodes;
    const bool build_f32 = !have_f32;
    const bool build_f64 = !have_f64;
    const bool build_lidx = !have_lidx;
    std::vector<EytzNode8> eytz_nodes;
    std::vector<float> eytz_leaves;
    std::vector<uint64_t> eytz_leaves_f64;
    std::vector<int32_t> eytz_leaf_idx;
    if (build_nodes) eytz_nodes.assign(total_trees * stride, EytzNode8{0u, 0.0f});
    if (build_f32) eytz_leaves.assign(total_trees * stride, 0.0f);
    if (build_f64) eytz_leaves_f64.assign(total_trees * stride, 0ull);
    if (build_lidx) eytz_leaf_idx.assign(total_trees * stride, 0);

    struct StackEntry {
      int src;
      uint32_t eytz;
      uint32_t depth;
    };
    std::vector<StackEntry> stack;
    stack.reserve(64);

    for (size_t ti = 0; ti < total_trees; ++ti) {
      const Tree& t = *packed_trees_[ti];
      EytzNode8* en = build_nodes ? (eytz_nodes.data() + ti * stride) : nullptr;
      float* el = build_f32 ? (eytz_leaves.data() + ti * stride) : nullptr;
      uint64_t* el64 = build_f64 ? (eytz_leaves_f64.data() + ti * stride) : nullptr;
      int32_t* eli = build_lidx ? (eytz_leaf_idx.data() + ti * stride) : nullptr;
      const int n_leaves = P::NumLeaves(t);
      if (n_leaves == 1) {
        const double lv_d = P::LeafValue(t, 0, 0);
        const float lv = static_cast<float>(lv_d);
        uint64_t lv_bits = 0ull;
        std::memcpy(&lv_bits, &lv_d, sizeof(lv_bits));
        for (uint32_t j = 0; j < stride; ++j) {
          if (build_f32) el[j] = lv;
          if (build_f64) el64[j] = lv_bits;
          if (build_lidx) eli[j] = 0;
        }
        continue;
      }
      const auto& feature = P::SplitFeature(t);
      const auto& threshold = P::Threshold(t);
      const auto& decision = P::DecisionType(t);
      const auto& left = P::LeftChild(t);
      const auto& right = P::RightChild(t);

      stack.clear();
      stack.push_back(StackEntry{0, 1u, 0u});
      while (!stack.empty()) {
        const StackEntry e = stack.back();
        stack.pop_back();
        if (e.src < 0) {
          const int local_leaf = ~e.src;
          const double lv_d = P::LeafValue(t, local_leaf, 0);
          const float lv = static_cast<float>(lv_d);
          uint64_t lv_bits = 0ull;
          std::memcpy(&lv_bits, &lv_d, sizeof(lv_bits));
          if (e.depth == eytz_depth_) {
            const uint32_t idx = e.eytz - stride;
            if (build_f32) el[idx] = lv;
            if (build_f64) el64[idx] = lv_bits;
            if (build_lidx) eli[idx] = static_cast<int32_t>(local_leaf);
          } else {
            const uint32_t rem = eytz_depth_ - e.depth;
            const uint32_t span = 1u << rem;
            const uint32_t first_leaf = (e.eytz << rem) - stride;
            for (uint32_t j = 0; j < span; ++j) {
              if (build_f32) el[first_leaf + j] = lv;
              if (build_f64) el64[first_leaf + j] = lv_bits;
              if (build_lidx) eli[first_leaf + j] = static_cast<int32_t>(local_leaf);
            }
          }
        } else {
          if (build_nodes) {
            const int8_t mtype = Tree::GetMissingType(decision[e.src]);
            const bool raw_def_left = Tree::GetDecisionType(decision[e.src], kDefaultLeftMask);
            const double thr = threshold[e.src];
            float folded_thr = 0.0f;
            uint32_t folded_mtype = 0u;
            bool folded_def_left = false;
            FoldNumericalThresholdF32(thr, mtype, raw_def_left, &folded_thr, &folded_mtype, &folded_def_left);
            const bool nan_goes_left =
                (folded_mtype == static_cast<uint32_t>(MissingType::None)) ? (0.0 <= thr) : folded_def_left;

            en[e.eytz].feat_flag = static_cast<uint32_t>(feature[e.src]) | (nan_goes_left ? 0x4000u : 0u);
            en[e.eytz].val = folded_thr;
          }
          stack.push_back(StackEntry{right[e.src], (e.eytz << 1) | 1u, e.depth + 1u});
          stack.push_back(StackEntry{left[e.src], e.eytz << 1, e.depth + 1u});
        }
      }
    }

    const MetalPredRuntime& rt = MetalPredRuntime::Instance();
    if (build_nodes) {
      buf_eytz_nodes_ = rt.UploadPrivateBuffer(eytz_nodes.data(), eytz_nodes.size() * sizeof(EytzNode8));
    }
    if (build_f32) {
      buf_eytz_leaves_ = rt.UploadPrivateBuffer(eytz_leaves.data(), eytz_leaves.size() * sizeof(float));
    }
    if (build_f64) {
      buf_eytz_leaves_f64_ = rt.UploadPrivateBuffer(eytz_leaves_f64.data(), eytz_leaves_f64.size() * sizeof(uint64_t));
    }
    if (build_lidx) {
      buf_eytz_leaf_idx_ = rt.UploadPrivateBuffer(eytz_leaf_idx.data(), eytz_leaf_idx.size() * sizeof(int32_t));
    }
    return buf_eytz_nodes_ != nil &&
           (!need_f32_leaves || buf_eytz_leaves_ != nil) &&
           (!need_f64_leaves || buf_eytz_leaves_f64_ != nil) &&
           (!need_leaf_idx || buf_eytz_leaf_idx_ != nil);
  }

  bool EnsureEytzinger8Fast() { return EnsureEytzinger8(/*need_f32_leaves=*/true, /*need_f64_leaves=*/false); }
  bool EnsureEytzinger8Det() { return EnsureEytzinger8(/*need_f32_leaves=*/false, /*need_f64_leaves=*/true); }
  bool EnsureEytzinger8LeafIdx() {
    return EnsureEytzinger8(/*need_f32_leaves=*/false, /*need_f64_leaves=*/false, /*need_leaf_idx=*/true);
  }

  bool EnsureShapData() {
    if (shap_valid_) {
      return buf_shap_node_zf_ != nil && buf_shap_leaf_dd_ != nil &&
             buf_shap_ops_ != nil && buf_shap_op_lo_ != nil && buf_shap_op_offsets_ != nil &&
             buf_shap_expected_f64_ != nil && buf_shap_quad_order_ != nil;
    }
    shap_valid_ = true;
    if (max_tree_depth_ > 64 || num_feature_ > 0xFFFFFF) {
      return false;
    }
    using P = TreeDevicePacker;
    std::vector<ShapNodeZF> node_zf(static_cast<size_t>(total_slots_), ShapNodeZF{Float2{0.0f, 0.0f}, Float2{0.0f, 0.0f}});
    std::vector<Float2> shap_leaf_dd;
    shap_leaf_dd.reserve(static_cast<size_t>(total_slots_));
    std::vector<ShapOp> shap_ops;
    shap_ops.reserve(static_cast<size_t>(total_slots_) * 2u);
    std::vector<ShapOpLo> shap_op_lo;
    shap_op_lo.reserve(static_cast<size_t>(total_slots_) * 2u);
    std::vector<uint32_t> shap_op_offsets(packed_trees_.size() + 1u, 0u);
    std::vector<uint64_t> expected_f64(packed_trees_.size(), 0ull);
    std::vector<uint32_t> quad_order(packed_trees_.size(), 4u);
    std::vector<int> queue;
    std::vector<uint32_t> bfs_slot;
    std::vector<double> left_wf;
    std::vector<double> right_wf;
    std::vector<int> prev_depth(static_cast<size_t>(std::max(0, num_feature_)), -1);
    std::vector<double> prev_z_table(static_cast<size_t>(std::max(0, num_feature_)), 1.0);
    size_t slot_cursor = 0;

    for (size_t ti = 0; ti < packed_trees_.size(); ++ti) {
      const Tree& t = *packed_trees_[ti];
      if (!P::HasCounts(t)) {
        return false;
      }
      const double ev = P::ExpectedValue(t);
      uint64_t ev_bits = 0ull;
      std::memcpy(&ev_bits, &ev, sizeof(ev_bits));
      expected_f64[ti] = ev_bits;
      quad_order[ti] = static_cast<uint32_t>(QuadSHAP::SelectQuadOrder(tree_depths_[ti]));
      shap_op_offsets[ti] = static_cast<uint32_t>(shap_ops.size());

      const int n_leaves = P::NumLeaves(t);
      // Center each leaf by the tree expected value in double before SplitDouble so
      // high-precision double-double TreeSHAP avoids catastrophic cancellation on large baselines.
      for (int l = 0; l < n_leaves; ++l) {
        shap_leaf_dd.push_back(SplitDouble(P::LeafValue(t, l, 0) - ev));
      }
      if (n_leaves == 1) {
        slot_cursor += 1u;
        shap_op_offsets[ti + 1u] = static_cast<uint32_t>(shap_ops.size());
        continue;
      }
      const auto& left = P::LeftChild(t);
      const auto& right = P::RightChild(t);
      const auto& feature = P::SplitFeature(t);
      const size_t n_int = static_cast<size_t>(n_leaves - 1);
      bfs_slot.assign(n_int, 0u);
      left_wf.assign(n_int, 0.0);
      right_wf.assign(n_int, 0.0);

      queue.assign(1, 0);
      for (size_t head = 0; head < queue.size(); ++head) {
        const int cur = queue[head];
        if (cur >= 0) {
          bfs_slot[static_cast<size_t>(cur)] = static_cast<uint32_t>(head);
          queue.push_back(left[cur]);
          queue.push_back(right[cur]);
          const int ic = P::NodeCount(t, cur);
          const int lc = left[cur] >= 0 ? P::NodeCount(t, left[cur]) : P::LeafCount(t, ~left[cur]);
          const int rc = right[cur] >= 0 ? P::NodeCount(t, right[cur]) : P::LeafCount(t, ~right[cur]);
          const double w = static_cast<double>(ic);
          const double lzf = (w > 0.0) ? (static_cast<double>(lc) / w) : 0.0;
          const double rzf = (w > 0.0) ? (static_cast<double>(rc) / w) : 0.0;
          left_wf[static_cast<size_t>(cur)] = lzf;
          right_wf[static_cast<size_t>(cur)] = rzf;
          node_zf[slot_cursor + head] = ShapNodeZF{SplitDouble(lzf), SplitDouble(rzf)};
        }
      }
      slot_cursor += queue.size();

      if (tree_depths_[ti] <= 32 && num_feature_ <= (1 << 18) && n_leaves <= (1 << 17)) {
        if (shap_ops.size() + static_cast<size_t>(n_leaves) * 4u >
            static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
          return false;
        }
        bool ops_ok = true;
        auto emit_dfs = [&](auto& self, int u, int d) -> void {
          const int feat = feature[u];
          if (feat < 0 || feat >= num_feature_ || feat >= (1 << 18)) {
            ops_ok = false;
            return;
          }
          const int prev_d = prev_depth[static_cast<size_t>(feat)];
          const double prev_z = prev_z_table[static_cast<size_t>(feat)];
          const uint32_t prev_enc = (prev_d < 0) ? 63u : static_cast<uint32_t>(prev_d);

          for (int side = 0; side < 2; ++side) {
            const uint32_t is_left = (side == 0) ? 1u : 0u;
            const int child = (side == 0) ? left[u] : right[u];
            const double wf = (side == 0) ? left_wf[static_cast<size_t>(u)] : right_wf[static_cast<size_t>(u)];
            const double child_z = wf * prev_z;
            if (child < 0) {
              const int local_leaf = ~child;
              const Float2 z_old_dd = SplitDouble(prev_z);
              const Float2 z_new_dd = SplitDouble(child_z);
              // Center leaf value by tree expected value in double before splitting:
              // Shapley values are shift-invariant, so this preserves small leaf differences on large baselines.
              const Float2 lv_dd = SplitDouble(P::LeafValue(t, local_leaf, 0) - ev);
              ShapOp op;
              op.meta = 1u | (is_left << 2) | (static_cast<uint32_t>(d) << 3) |
                        (prev_enc << 8) | (static_cast<uint32_t>(feat) << 14);
              op.z_old = z_old_dd.x;
              op.z_new = z_new_dd.x;
              op.leaf_val = lv_dd.x;
              shap_ops.push_back(op);
              shap_op_lo.push_back(ShapOpLo{z_old_dd.y, z_new_dd.y, lv_dd.y, 0.0f});
            } else {
              const uint32_t cslot = bfs_slot[static_cast<size_t>(child)];
              if (cslot >= (1u << 18)) {
                ops_ok = false;
                return;
              }
              const Float2 z_old_dd = SplitDouble(prev_z);
              const Float2 z_new_dd = SplitDouble(child_z);
              ShapOp push_op;
              push_op.meta = 0u | (is_left << 2) | (static_cast<uint32_t>(d) << 3) |
                             (prev_enc << 8) | (cslot << 14);
              push_op.z_old = z_old_dd.x;
              push_op.z_new = z_new_dd.x;
              push_op.leaf_val = 0.0f;
              shap_ops.push_back(push_op);
              shap_op_lo.push_back(ShapOpLo{z_old_dd.y, z_new_dd.y, 0.0f, 0.0f});

              prev_depth[static_cast<size_t>(feat)] = d;
              prev_z_table[static_cast<size_t>(feat)] = child_z;
              self(self, child, d + 1);
              prev_depth[static_cast<size_t>(feat)] = prev_d;
              prev_z_table[static_cast<size_t>(feat)] = prev_z;
              if (!ops_ok) {
                return;
              }

              ShapOp pop_op;
              pop_op.meta = 2u | (static_cast<uint32_t>(d) << 3) |
                            (static_cast<uint32_t>(feat) << 14);
              pop_op.z_old = 0.0f;
              pop_op.z_new = 0.0f;
              pop_op.leaf_val = 0.0f;
              shap_ops.push_back(pop_op);
              shap_op_lo.push_back(ShapOpLo{0.0f, 0.0f, 0.0f, 0.0f});
            }
          }
        };
        emit_dfs(emit_dfs, 0, 0);
        if (!ops_ok) {
          return false;
        }
      } else if (tree_depths_[ti] <= 32) {
        shap_ls_ok_ = false;
      }
      shap_op_offsets[ti + 1u] = static_cast<uint32_t>(shap_ops.size());
    }

    if (shap_leaf_dd.empty()) {
      shap_leaf_dd.push_back(Float2{0.0f, 0.0f});
    }
    if (shap_ops.empty()) {
      shap_ops.push_back(ShapOp{0u, 0.0f, 0.0f, 0.0f});
      shap_op_lo.push_back(ShapOpLo{0.0f, 0.0f, 0.0f, 0.0f});
    }

    const MetalPredRuntime& rt = MetalPredRuntime::Instance();
    buf_shap_node_zf_ = rt.UploadPrivateBuffer(
        node_zf.data(), std::max<size_t>(1u, node_zf.size()) * sizeof(ShapNodeZF));
    buf_shap_leaf_dd_ = rt.UploadPrivateBuffer(shap_leaf_dd.data(), shap_leaf_dd.size() * sizeof(Float2));
    buf_shap_ops_ = rt.UploadPrivateBuffer(shap_ops.data(), shap_ops.size() * sizeof(ShapOp));
    buf_shap_op_lo_ = rt.UploadPrivateBuffer(shap_op_lo.data(), shap_op_lo.size() * sizeof(ShapOpLo));
    buf_shap_op_offsets_ = rt.UploadPrivateBuffer(shap_op_offsets.data(), shap_op_offsets.size() * sizeof(uint32_t));
    buf_shap_expected_f64_ = rt.UploadPrivateBuffer(expected_f64.data(), expected_f64.size() * sizeof(uint64_t));
    buf_shap_quad_order_ = rt.UploadPrivateBuffer(quad_order.data(), quad_order.size() * sizeof(uint32_t));
    if (buf_shap_node_zf_ == nil || buf_shap_leaf_dd_ == nil || buf_shap_ops_ == nil ||
        buf_shap_op_lo_ == nil || buf_shap_op_offsets_ == nil ||
        buf_shap_expected_f64_ == nil || buf_shap_quad_order_ == nil) {
      buf_shap_node_zf_ = nil;
      buf_shap_leaf_dd_ = nil;
      buf_shap_ops_ = nil;
      buf_shap_op_lo_ = nil;
      buf_shap_op_offsets_ = nil;
      buf_shap_expected_f64_ = nil;
      buf_shap_quad_order_ = nil;
      return false;
    }
    return true;
  }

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
        TreeNode16& node = nodes[slot_cursor++];
        node.left = 0u;
        node.feat_flags = kN16FlagLeaf;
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
            const int8_t raw_mtype = Tree::GetMissingType(decision[cur]);
            const bool raw_def_left = Tree::GetDecisionType(decision[cur], kDefaultLeftMask);
            const double thr = threshold[cur];
            if (std::isnan(thr)) {
              ff |= (static_cast<uint32_t>(raw_mtype) << kN16MissingShift);
              if (raw_def_left) {
                ff |= kN16FlagDefaultLeft;
              }
              ff |= kN16FlagThrNaN;
              dst.val_lo = 0u;
              dst.val_hi = 0u;
            } else if (is_f64) {
              double folded_thr = thr;
              uint32_t folded_mtype = static_cast<uint32_t>(raw_mtype);
              bool folded_def_left = raw_def_left;
              FoldNumericalThresholdF64(thr, raw_mtype, raw_def_left, &folded_thr, &folded_mtype, &folded_def_left);
              ff |= (folded_mtype << kN16MissingShift);
              if (folded_def_left) {
                ff |= kN16FlagDefaultLeft;
              }
              const uint64_t ord = DoubleToOrderedInt(folded_thr);
              dst.val_lo = static_cast<uint32_t>(ord & 0xFFFFFFFFULL);
              dst.val_hi = static_cast<uint32_t>(ord >> 32);
            } else {
              float folded_thr = 0.0f;
              uint32_t folded_mtype = static_cast<uint32_t>(raw_mtype);
              bool folded_def_left = raw_def_left;
              FoldNumericalThresholdF32(thr, raw_mtype, raw_def_left, &folded_thr, &folded_mtype, &folded_def_left);
              ff |= (folded_mtype << kN16MissingShift);
              if (folded_def_left) {
                ff |= kN16FlagDefaultLeft;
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

    const MetalPredRuntime& rt = MetalPredRuntime::Instance();
    target = rt.UploadPrivateBuffer(nodes.data(), nodes.size() * sizeof(TreeNode16));
    if (build_cat) {
      if (cat_words.empty()) {
        uint32_t dummy = 0u;
        buf_cat_words_ = rt.UploadPrivateBuffer(&dummy, sizeof(uint32_t));
      } else {
        buf_cat_words_ = rt.UploadPrivateBuffer(cat_words.data(), cat_words.size() * sizeof(uint32_t));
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
      id<MTLDevice> dev = MetalPredRuntime::Instance().device();
      size_t alloc_bytes = std::max(need_bytes, static_cast<size_t>(4096));
      buf = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
      cap = (buf != nil) ? alloc_bytes : 0u;
    }
    return buf;
  }

  void PredictCore(const void* data, int data_type, int32_t nrow, int32_t ncol,
                   int is_row_major, int predict_type, int start_iteration, int num_iteration,
                   bool deterministic, const MetalEarlyStopConfig& early_stop,
                   double* out_result, int32_t* leaf_out_i32,
                   id<MTLBuffer> ext_in_buf, size_t ext_in_offset,
                   id<MTLBuffer> ext_out_buf, size_t ext_out_offset,
                   int out_data_type) {
    if (data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) {
      Log::Fatal("MetalPredictor: data_type must be float32 or float64 (got %d)", data_type);
    }
    if (predict_type != C_API_PREDICT_NORMAL &&
        predict_type != C_API_PREDICT_RAW_SCORE &&
        predict_type != C_API_PREDICT_LEAF_INDEX &&
        predict_type != C_API_PREDICT_CONTRIB) {
      Log::Fatal("MetalPredictor: unsupported predict_type %d", predict_type);
    }
    if (out_data_type != C_API_DTYPE_FLOAT64 &&
        out_data_type != C_API_DTYPE_FLOAT32 &&
        out_data_type != C_API_DTYPE_INT32) {
      Log::Fatal("MetalPredictor: unsupported out_data_type %d", out_data_type);
    }
    if (out_data_type == C_API_DTYPE_INT32 && predict_type != C_API_PREDICT_LEAF_INDEX) {
      Log::Fatal("MetalPredictor: C_API_DTYPE_INT32 output is only supported for leaf index prediction");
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

    const bool use_ext_in = (ext_in_buf != nil);
    const bool use_ext_out = (ext_out_buf != nil);
    const bool is_leaf = (predict_type == C_API_PREDICT_LEAF_INDEX);
    const bool is_contrib = (predict_type == C_API_PREDICT_CONTRIB);
    const bool leaf_i32 = (is_leaf && out_data_type == C_API_DTYPE_INT32);
    const bool out_is_f32 = (out_data_type == C_API_DTYPE_FLOAT32);
    const Boosting::PredictRange range = gbdt_->ResolvePredictRange(start_iteration, num_iteration, is_contrib);
    const Boosting::TreeRangeView view = gbdt_->RangeShape(range);
    const int K = view.num_tree_per_iteration;
    const int total_range_trees = range.num_iteration * K;
    const int num_out = is_leaf
                            ? total_range_trees
                            : (is_contrib ? K * (std::max(0, view.num_feature) + 1) : view.num_output);

    const bool is_f64 = (data_type == C_API_DTYPE_FLOAT64);
    const size_t elem_in = is_f64 ? sizeof(double) : sizeof(float);
    const size_t ext_out_elem = (leaf_i32 || out_is_f32) ? 4u : sizeof(double);
    const size_t total_in_bytes = static_cast<size_t>(nrow) * static_cast<size_t>(ncol) * elem_in;
    const size_t total_ext_out_bytes = static_cast<size_t>(nrow) * static_cast<size_t>(num_out) * ext_out_elem;

    if (num_out > 0 && !use_ext_out) {
      if (leaf_i32) {
        if (leaf_out_i32 == nullptr) {
          Log::Fatal("MetalPredictor: out_result cannot be null");
        }
      } else if (out_result == nullptr) {
        Log::Fatal("MetalPredictor: out_result cannot be null");
      }
    }
    if (ncol > 0 && !use_ext_in && data == nullptr) {
      Log::Fatal("MetalPredictor: data cannot be null");
    }
    if (use_ext_in) {
      if (MetalPredRuntime::Instance().available() && [ext_in_buf device] != MetalPredRuntime::Instance().device()) {
        Log::Fatal("MetalPredictor: in_mtl_buffer belongs to a different MTLDevice");
      }
      const size_t buf_len = static_cast<size_t>([ext_in_buf length]);
      if (ext_in_offset > buf_len || total_in_bytes > buf_len - ext_in_offset) {
        Log::Fatal("MetalPredictor: in_mtl_buffer too small (need %zu bytes at offset %zu, have %zu)",
                   total_in_bytes, ext_in_offset, buf_len);
      }
      if ((ext_in_offset % elem_in) != 0) {
        Log::Fatal("MetalPredictor: in_byte_offset (%zu) must be aligned to %zu bytes",
                   ext_in_offset, elem_in);
      }
    }
    if (use_ext_out) {
      if (MetalPredRuntime::Instance().available() && [ext_out_buf device] != MetalPredRuntime::Instance().device()) {
        Log::Fatal("MetalPredictor: out_mtl_buffer belongs to a different MTLDevice");
      }
      const size_t buf_len = static_cast<size_t>([ext_out_buf length]);
      if (ext_out_offset > buf_len || total_ext_out_bytes > buf_len - ext_out_offset) {
        Log::Fatal("MetalPredictor: out_mtl_buffer too small (need %zu bytes at offset %zu, have %zu)",
                   total_ext_out_bytes, ext_out_offset, buf_len);
      }
      if ((ext_out_offset % ext_out_elem) != 0) {
        Log::Fatal("MetalPredictor: out_byte_offset (%zu) must be aligned to %zu bytes",
                   ext_out_offset, ext_out_elem);
      }
      if (use_ext_in && ext_in_buf == ext_out_buf && total_in_bytes > 0 && total_ext_out_bytes > 0) {
        const size_t in_end = ext_in_offset + total_in_bytes;
        const size_t out_end = ext_out_offset + total_ext_out_bytes;
        if (ext_in_offset < out_end && ext_out_offset < in_end) {
          Log::Fatal("MetalPredictor: in_mtl_buffer and out_mtl_buffer regions must not overlap");
        }
      }
    }

    auto fallback_to_cpu = [&]() {
      std::vector<uint8_t> host_in;
      const void* cpu_in = data;
      if (use_ext_in && total_in_bytes > 0) {
        if ([ext_in_buf storageMode] != MTLStorageModePrivate && [ext_in_buf contents] != nullptr) {
          cpu_in = static_cast<const uint8_t*>([ext_in_buf contents]) + ext_in_offset;
        } else {
          host_in.resize(total_in_bytes);
          CopyFromMTLBufferToHost(ext_in_buf, ext_in_offset, total_in_bytes, host_in.data());
          cpu_in = host_in.data();
        }
      }
      if (!use_ext_out) {
        if (leaf_i32) {
          PredictLeafOnCPU(gbdt_, cpu_in, data_type, nrow, 0, nrow, ncol, is_row_major,
                           range, view, early_stop, leaf_out_i32);
        } else if (out_is_f32) {
          std::vector<double> tmp(static_cast<size_t>(nrow) * num_out);
          PredictOnCPU(gbdt_, cpu_in, data_type, nrow, 0, nrow, ncol, is_row_major,
                       predict_type, range, view, early_stop, tmp.data());
          float* dst = reinterpret_cast<float*>(out_result);
          for (size_t i = 0; i < tmp.size(); ++i) {
            dst[i] = static_cast<float>(tmp[i]);
          }
        } else {
          PredictOnCPU(gbdt_, cpu_in, data_type, nrow, 0, nrow, ncol, is_row_major,
                       predict_type, range, view, early_stop, out_result);
        }
        return;
      }
      if (num_out <= 0) {
        return;
      }
      if (leaf_i32) {
        std::vector<int32_t> tmp(static_cast<size_t>(nrow) * num_out);
        PredictLeafOnCPU(gbdt_, cpu_in, data_type, nrow, 0, nrow, ncol, is_row_major,
                         range, view, early_stop, tmp.data());
        CopyFromHostToMTLBuffer(tmp.data(), tmp.size() * sizeof(int32_t), ext_out_buf, ext_out_offset);
      } else if (out_is_f32) {
        std::vector<double> tmp(static_cast<size_t>(nrow) * num_out);
        PredictOnCPU(gbdt_, cpu_in, data_type, nrow, 0, nrow, ncol, is_row_major,
                     predict_type, range, view, early_stop, tmp.data());
        std::vector<float> tmp_f32(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) {
          tmp_f32[i] = static_cast<float>(tmp[i]);
        }
        CopyFromHostToMTLBuffer(tmp_f32.data(), tmp_f32.size() * sizeof(float), ext_out_buf, ext_out_offset);
      } else {
        std::vector<double> tmp(static_cast<size_t>(nrow) * num_out);
        PredictOnCPU(gbdt_, cpu_in, data_type, nrow, 0, nrow, ncol, is_row_major,
                     predict_type, range, view, early_stop, tmp.data());
        CopyFromHostToMTLBuffer(tmp.data(), tmp.size() * sizeof(double), ext_out_buf, ext_out_offset);
      }
    };

    if (range.num_iteration <= 0) {
      if (!is_leaf && num_out > 0) {
        if (!use_ext_out && !out_is_f32) {
          std::memset(out_result, 0, static_cast<size_t>(nrow) * num_out * sizeof(double));
          if (predict_type == C_API_PREDICT_NORMAL && gbdt_->HasOutputConversion()) {
            ConvertOnHost(gbdt_, range, out_result, nrow, num_out);
          }
        } else {
          std::vector<double> zeros(static_cast<size_t>(nrow) * num_out, 0.0);
          if (predict_type == C_API_PREDICT_NORMAL && gbdt_->HasOutputConversion()) {
            ConvertOnHost(gbdt_, range, zeros.data(), nrow, num_out);
          }
          if (out_is_f32) {
            std::vector<float> zeros_f32(zeros.size());
            for (size_t i = 0; i < zeros.size(); ++i) {
              zeros_f32[i] = static_cast<float>(zeros[i]);
            }
            if (use_ext_out) {
              CopyFromHostToMTLBuffer(zeros_f32.data(), zeros_f32.size() * sizeof(float), ext_out_buf, ext_out_offset);
            } else {
              std::memcpy(out_result, zeros_f32.data(), zeros_f32.size() * sizeof(float));
            }
          } else {
            CopyFromHostToMTLBuffer(zeros.data(), zeros.size() * sizeof(double), ext_out_buf, ext_out_offset);
          }
        }
      }
      return;
    }

    const bool es_active = !is_leaf && !is_contrib && early_stop.mode != 0 &&
                           early_stop.round_period > 0 && early_stop.round_period <= range.num_iteration;
    const bool es_invalid_k = es_active && ((early_stop.mode == 1 && K != 1) || (early_stop.mode == 2 && K < 2));

    const int64_t work = static_cast<int64_t>(nrow) * std::max(1, total_range_trees);
    const int64_t min_work = (is_contrib || use_ext_in || use_ext_out) ? 1 : 4096;
    if (!MetalPredRuntime::Instance().available() ||
        (is_contrib && !MetalPredRuntime::Instance().shap_available()) || es_invalid_k ||
        view.vector_leaf || gbdt_->IsLinear() || gbdt_->LeafValueDim() != 1 ||
        ncol < view.num_feature || work < min_work) {
      fallback_to_cpu();
      return;
    }

    const bool prof = MetalPredRuntime::Instance().profile_enabled();
    const double t_start = prof ? NowMs() : 0.0;

    std::lock_guard<std::mutex> lock(mutex_);
    if (!EnsureForestCommon()) {
      fallback_to_cpu();
      return;
    }

    int range_max_depth = 0;
    if (is_contrib) {
      const int start_t = range.start_iteration * K;
      const int end_t = start_t + total_range_trees;
      for (int ti = start_t; ti < end_t; ++ti) {
        if (tree_depths_[static_cast<size_t>(ti)] > range_max_depth) {
          range_max_depth = tree_depths_[static_cast<size_t>(ti)];
        }
      }
      if (range_max_depth > 64 || !EnsureShapData()) {
        fallback_to_cpu();
        return;
      }
    }

    const bool use_n8 = (!is_f64 && can_use_n8_);
    bool use_fast_n8 = false;
    bool use_eytz = false;
    bool use_eytz_det = false;
    bool use_eytz_es = false;
    bool use_eytz_leaf = false;

    if (is_contrib) {
      if (use_n8) {
        if (!EnsureNodes8()) {
          fallback_to_cpu();
          return;
        }
      } else if (!EnsureNodes16(is_f64)) {
        fallback_to_cpu();
        return;
      }
    } else if (es_active) {
      const bool want_eytz_es = use_n8 && num_feature_ > 0 && num_feature_ <= 64 && ncol > 0;
      if (want_eytz_es && EnsureEytzinger8Det()) {
        use_eytz_es = true;
      } else if (use_n8) {
        if (!EnsureNodes8()) {
          fallback_to_cpu();
          return;
        }
      } else if (!EnsureNodes16(is_f64)) {
        fallback_to_cpu();
        return;
      }
    } else if (use_n8) {
      if (!is_leaf && !deterministic) {
        if (num_feature_ > 0 && ncol > 0 && EnsureEytzinger8Fast()) {
          use_eytz = true;
        }
        use_fast_n8 = true;
        if (!use_eytz && !EnsureNodes8Fast()) {
          use_fast_n8 = false;
          if (!EnsureNodes8()) {
            fallback_to_cpu();
            return;
          }
        }
      } else if (!is_leaf && deterministic) {
        const bool want_eytz_det =
            num_feature_ > 0 && ncol > 0 &&
            ((K == 1 && num_feature_ <= 128) || (K > 1 && K <= 64 && num_feature_ <= 64));
        if (want_eytz_det && EnsureEytzinger8Det()) {
          use_eytz_det = true;
        } else if (!EnsureNodes8()) {
          fallback_to_cpu();
          return;
        }
      } else {
        if (leaf_i32 && num_feature_ > 0 && num_feature_ <= 128 && ncol > 0 && EnsureEytzinger8LeafIdx()) {
          use_eytz_leaf = true;
        } else if (!EnsureNodes8()) {
          fallback_to_cpu();
          return;
        }
      }
    } else {
      if (!EnsureNodes16(is_f64)) {
        fallback_to_cpu();
        return;
      }
    }
    const double t_pack_done = prof ? NowMs() : 0.0;

    uint32_t gpu_conv_kind = 0u;
    uint32_t gpu_use_avg = 0u;
    bool gpu_post_softmax = false;
    Float2 avg_inv_dd{1.0f, 0.0f};
    Float2 param_dd{1.0f, 0.0f};
    bool need_host_convert = false;
    if (predict_type == C_API_PREDICT_NORMAL) {
      const Boosting::OutputConversion conv = gbdt_->DescribeOutputConversion(range);
      if (!conv.is_noop()) {
        // For f32 GPU outputs (PyTorch MPS), 47-bit double-double link functions exceed float32
        // precision by >20 bits, so avoid host round-trips even if deterministic=true.
        const bool allow_gpu_conv = (!deterministic || (use_ext_out && out_is_f32)) && !es_active;
        const bool can_fuse_gpu =
            allow_gpu_conv && !deterministic &&
            (conv.kind == Boosting::OutputConversion::kNone ||
             conv.kind == Boosting::OutputConversion::kSigmoid ||
             conv.kind == Boosting::OutputConversion::kExp ||
             conv.kind == Boosting::OutputConversion::kRegSqrt ||
             conv.kind == Boosting::OutputConversion::kSoftplus);
        const bool can_gpu_softmax =
            allow_gpu_conv && (!deterministic || conv.average_divisor <= 1) &&
            conv.kind == Boosting::OutputConversion::kSoftmax && K > 1 && num_out == K;
        if (can_fuse_gpu) {
          gpu_conv_kind = static_cast<uint32_t>(conv.kind);
          if (conv.average_divisor > 1) {
            gpu_use_avg = 1u;
            avg_inv_dd = SplitDouble(1.0 / static_cast<double>(conv.average_divisor));
          }
          param_dd = SplitDouble(conv.param);
        } else if (can_gpu_softmax) {
          gpu_conv_kind = 0u;
          gpu_post_softmax = true;
          if (conv.average_divisor > 1) {
            gpu_use_avg = 1u;
            avg_inv_dd = SplitDouble(1.0 / static_cast<double>(conv.average_divisor));
          }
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
      const uint32_t active_feat_exact = static_cast<uint32_t>(std::max(0, num_feature_));
      const bool need_transpose = (is_row_major == 0 && active_feat_exact > 0u);
      const size_t row_in_bytes = static_cast<size_t>(ncol) * elem_in;
      const size_t active_row_in_bytes = static_cast<size_t>(active_feat_exact) * elem_in;
      const size_t kernel_out_elem = leaf_i32 ? sizeof(int32_t) : sizeof(double);
      const size_t row_out_bytes = static_cast<size_t>(num_out) * kernel_out_elem;
      const size_t row_ext_out_bytes = static_cast<size_t>(num_out) * ext_out_elem;
      const size_t total_out_bytes = static_cast<size_t>(nrow) * row_out_bytes;

      id<MTLBuffer> nocopy_in = nil;
      size_t nocopy_in_head_off = 0u;
      if (use_ext_in) {
        nocopy_in = ext_in_buf;
        nocopy_in_head_off = ext_in_offset;
      } else if (total_in_bytes > 0) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(data);
        const uintptr_t page_base = addr & ~(static_cast<uintptr_t>(page_size) - 1u);
        const size_t head_off = static_cast<size_t>(addr - page_base);
        const size_t aligned_len = ((head_off + total_in_bytes + page_size - 1u) / page_size) * page_size;
        const bool addr_elem_aligned = ((addr % elem_in) == 0);
        const bool prefer_in_nocopy =
            (total_in_bytes >= (size_t(512) << 10)) ||
            (head_off == 0u && total_in_bytes >= page_size && (total_in_bytes % page_size) == 0);
        if (addr_elem_aligned && prefer_in_nocopy && (is_row_major != 0 || need_transpose)) {
          nocopy_in = [dev newBufferWithBytesNoCopy:reinterpret_cast<void*>(page_base)
                                             length:aligned_len
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
          if (nocopy_in != nil) {
            nocopy_in_head_off = head_off;
          }
        }
      }

      id<MTLBuffer> nocopy_out = nil;
      size_t nocopy_out_head_off = 0u;
      if (use_ext_out) {
        if (!out_is_f32) {
          nocopy_out = ext_out_buf;
          nocopy_out_head_off = ext_out_offset;
        }
      } else if (!out_is_f32) {
        void* raw_out_ptr = leaf_i32 ? static_cast<void*>(leaf_out_i32) : static_cast<void*>(out_result);
        const bool prefer_out_nocopy =
            (total_out_bytes >= (size_t(4) << 20)) ||
            ((total_out_bytes >= page_size) && ((total_out_bytes % page_size) == 0));
        if (prefer_out_nocopy && total_out_bytes >= page_size &&
            (reinterpret_cast<uintptr_t>(raw_out_ptr) % page_size) == 0) {
          const size_t gpu_out_bytes = static_cast<size_t>(gpu_rows) * row_out_bytes;
          const size_t aligned_out_bytes = (gpu_out_bytes / page_size) * page_size;
          const int32_t prefix_out_rows = static_cast<int32_t>(aligned_out_bytes / row_out_bytes);
          // Never shrink gpu_rows when input lives in an external MTLBuffer (data == nullptr for CPU tail).
          const bool can_partial = !use_ext_in && (prefix_out_rows >= 4096);
          if (aligned_out_bytes >= page_size && (aligned_out_bytes == gpu_out_bytes || can_partial)) {
            nocopy_out = [dev newBufferWithBytesNoCopy:raw_out_ptr
                                                length:aligned_out_bytes
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
            if (nocopy_out != nil) {
              gpu_rows = std::min(gpu_rows, prefix_out_rows);
            }
          }
        }
      }

      const size_t max_chunk_bytes = size_t(128) << 20;
      int32_t chunk_rows = gpu_rows;
      if (nocopy_in == nil || nocopy_out == nil || need_transpose) {
        const size_t in_stage_row = need_transpose
                                        ? ((nocopy_in == nil ? active_row_in_bytes : 0u) + active_row_in_bytes)
                                        : (nocopy_in == nil ? row_in_bytes : 0u);
        const size_t staged_row_bytes = in_stage_row + (nocopy_out == nil ? row_out_bytes : 0u);
        if (staged_row_bytes > 0 && static_cast<size_t>(gpu_rows) * staged_row_bytes > max_chunk_bytes) {
          chunk_rows = std::max<int32_t>(1, static_cast<int32_t>(max_chunk_bytes / staged_row_bytes));
        }
      }
      if (is_contrib && total_range_trees > 0) {
        // Bound per-command-buffer SHAP work so huge zero-copy batches never hit the macOS GPU watchdog.
        const int64_t max_shap_work = deterministic ? 10000000LL : 25000000LL;
        const int32_t shap_chunk_rows =
            std::max<int32_t>(32, static_cast<int32_t>(std::min<int64_t>(gpu_rows, max_shap_work / total_range_trees)));
        chunk_rows = std::min(chunk_rows, shap_chunk_rows);
      }

      uint64_t zero_bits = 0;
      std::memcpy(&zero_bits, &kZeroThreshold, sizeof(zero_bits));
      const uint32_t zero_lo = static_cast<uint32_t>(zero_bits & 0xFFFFFFFFULL);
      const uint32_t zero_hi = static_cast<uint32_t>(zero_bits >> 32);

      uint64_t margin_bits = 0;
      const double es_margin_canon = (early_stop.margin_threshold == 0.0) ? 0.0 : early_stop.margin_threshold;
      std::memcpy(&margin_bits, &es_margin_canon, sizeof(margin_bits));
      const uint32_t es_margin_lo = static_cast<uint32_t>(margin_bits & 0xFFFFFFFFULL);
      const uint32_t es_margin_hi = static_cast<uint32_t>(margin_bits >> 32);

      const int32_t tail_rows = nrow - gpu_rows;
      bool tail_computed = false;

      const uint32_t active_feat = static_cast<uint32_t>(std::max(1, num_feature_));
      const uint32_t tg_stride = ((active_feat & 1u) == 0u) ? (active_feat + 1u) : active_feat;
      uint32_t tgx_tg_size = 0u;
      if (use_n8 && !is_leaf && !is_contrib && !deterministic && !es_active && K == 1 &&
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
        const size_t chunk_out_bytes = static_cast<size_t>(nr) * row_out_bytes;

        id<MTLBuffer> buf_in = nil;
        size_t in_offset = 0u;
        id<MTLBuffer> transpose_src = nil;
        size_t transpose_src_offset = 0u;
        uint32_t transpose_col_stride = 0u;
        uint32_t transpose_row_offset = 0u;
        uint32_t eff_ncol = static_cast<uint32_t>(ncol);

        if (need_transpose) {
          const size_t chunk_active_bytes = static_cast<size_t>(nr) * active_row_in_bytes;
          if (nocopy_in != nil) {
            transpose_src = nocopy_in;
            transpose_src_offset = nocopy_in_head_off;
            transpose_col_stride = static_cast<uint32_t>(nrow);
            transpose_row_offset = static_cast<uint32_t>(r0);
          } else {
            transpose_src = EnsureStaging(in_staging_, in_staging_bytes_, chunk_active_bytes);
            if (transpose_src == nil) {
              Log::Fatal("MetalPredictor: failed to allocate %zu-byte colmajor staging buffer", chunk_active_bytes);
            }
            CopyColMajorChunk([transpose_src contents], data, nrow, r0, nr,
                              static_cast<int32_t>(active_feat_exact), elem_in);
            transpose_src_offset = 0u;
            transpose_col_stride = static_cast<uint32_t>(nr);
            transpose_row_offset = 0u;
          }
          buf_in = EnsureStaging(transposed_staging_, transposed_staging_bytes_, chunk_active_bytes);
          if (buf_in == nil) {
            Log::Fatal("MetalPredictor: failed to allocate %zu-byte transpose buffer", chunk_active_bytes);
          }
          in_offset = 0u;
          eff_ncol = active_feat_exact;
        } else if (is_row_major == 0) {
          // Column-major with 0 active features (constant trees only)
          buf_in = EnsureStaging(in_staging_, in_staging_bytes_, 64u);
          if (buf_in == nil) {
            Log::Fatal("MetalPredictor: failed to allocate input staging buffer");
          }
          in_offset = 0u;
          eff_ncol = 0u;
        } else {
          const size_t chunk_in_bytes = static_cast<size_t>(nr) * row_in_bytes;
          buf_in = nocopy_in;
          in_offset = nocopy_in_head_off + static_cast<size_t>(r0) * row_in_bytes;
          if (buf_in == nil) {
            if (chunk_in_bytes == 0) {
              buf_in = EnsureStaging(in_staging_, in_staging_bytes_, 64u);
            } else {
              buf_in = EnsureStaging(in_staging_, in_staging_bytes_, chunk_in_bytes);
              if (buf_in == nil) {
                Log::Fatal("MetalPredictor: failed to allocate %zu-byte input staging buffer", chunk_in_bytes);
              }
              FastParallelMemcpy([buf_in contents],
                                 static_cast<const uint8_t*>(data) + static_cast<size_t>(r0) * row_in_bytes,
                                 chunk_in_bytes);
            }
            if (buf_in == nil) {
              Log::Fatal("MetalPredictor: failed to allocate input staging buffer");
            }
            in_offset = 0u;
          }
        }

        id<MTLBuffer> buf_out = nocopy_out;
        size_t out_offset = nocopy_out_head_off + static_cast<size_t>(r0) * row_out_bytes;
        if (buf_out == nil) {
          buf_out = EnsureStaging(out_staging_, out_staging_bytes_, chunk_out_bytes);
          if (buf_out == nil) {
            Log::Fatal("MetalPredictor: failed to allocate %zu-byte output staging buffer", chunk_out_bytes);
          }
          out_offset = 0u;
        }
        const double tp1 = prof ? NowMs() : 0.0;
        prep_ms += (tp1 - tp0);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
          if (use_ext_in || use_ext_out) {
            Log::Fatal("MetalPredictor: failed to create command buffer for MTLBuffer prediction");
          }
          if (leaf_i32) {
            PredictLeafOnCPU(gbdt_, data, data_type, nrow, r0, nr, ncol, is_row_major,
                             range, view, early_stop,
                             leaf_out_i32 + static_cast<size_t>(r0) * num_out);
          } else {
            PredictOnCPU(gbdt_, data, data_type, nrow, r0, nr, ncol, is_row_major,
                         need_host_convert ? C_API_PREDICT_RAW_SCORE : predict_type, range, view, early_stop,
                         out_result + static_cast<size_t>(r0) * num_out);
          }
          continue;
        }

        if (need_transpose) {
          TransposeParams tparams;
          tparams.nrow = static_cast<uint32_t>(nr);
          tparams.ncol = active_feat_exact;
          tparams.src_col_stride = transpose_col_stride;
          tparams.src_row_offset = transpose_row_offset;
          if (is_f64) {
            [enc setComputePipelineState:rt.pso_transpose_f64()];
            [enc setBuffer:transpose_src offset:transpose_src_offset atIndex:0];
            [enc setBuffer:buf_in offset:0 atIndex:1];
            [enc setBytes:&tparams length:sizeof(tparams) atIndex:2];
            const NSUInteger gx = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 15u) / 16u);
            const NSUInteger gy = static_cast<NSUInteger>((active_feat_exact + 15u) / 16u);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
          } else {
            [enc setComputePipelineState:rt.pso_transpose_f32()];
            [enc setBuffer:transpose_src offset:transpose_src_offset atIndex:0];
            [enc setBuffer:buf_in offset:0 atIndex:1];
            [enc setBytes:&tparams length:sizeof(tparams) atIndex:2];
            const NSUInteger gx = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 31u) / 32u);
            const NSUInteger gy = static_cast<NSUInteger>((active_feat_exact + 31u) / 32u);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
          }
        }

        InferParams params;
        params.N = static_cast<uint32_t>(nr);
        params.K = static_cast<uint32_t>(K);
        params.ncol = eff_ncol;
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
        params.max_depth = static_cast<uint32_t>(std::max(0, max_tree_depth_));
        params.trees_per_tg = 0u;
        params.es_mode = es_active ? static_cast<uint32_t>(early_stop.mode) : 0u;
        params.es_period = es_active ? static_cast<uint32_t>(early_stop.round_period) : 0u;
        params.es_margin_lo = es_margin_lo;
        params.es_margin_hi = es_margin_hi;

        if (is_contrib) {
          const int subwarp = QuadSHAP::SelectQuadOrder(range_max_depth);
          const int q_idx = (subwarp == 4) ? 0 : ((subwarp == 8) ? 1 : ((subwarp == 16) ? 2 : 3));
          const int mode = use_n8 ? 0 : (is_f64 ? 2 : 1);
          const bool use_lockstep = (shap_ls_ok_ && range_max_depth <= 32);

          ShapParams sparams;
          sparams.N = static_cast<uint32_t>(nr);
          sparams.K = static_cast<uint32_t>(K);
          sparams.ncol = eff_ncol;
          sparams.num_feat = active_feat_exact;
          sparams.start_iter = static_cast<uint32_t>(range.start_iteration);
          sparams.num_iter = static_cast<uint32_t>(range.num_iteration);
          sparams.zero_lo = zero_lo;
          sparams.zero_hi = zero_hi;
          sparams.stage_phi = (active_feat_exact > 0u && active_feat_exact <= 64u) ? 1u : 0u;
          sparams.stage_x = (mode == 0 && q_idx <= 1 && active_feat_exact > 0u && active_feat_exact <= 64u) ? 1u : 0u;
          sparams.max_depth = static_cast<uint32_t>(std::max(0, range_max_depth));
          sparams.pad0 = 0u;

          id<MTLBuffer> nodes_buf = use_n8 ? buf_nodes8_ : (is_f64 ? buf_nodes16_f64_ : buf_nodes16_f32_);
          id<MTLBuffer> cat_buf = (buf_cat_words_ != nil) ? buf_cat_words_ : rt.buf_dummy();

          if (use_lockstep && !deterministic) {
            const int d_idx = (range_max_depth <= 8) ? 0 : ((range_max_depth <= 16) ? 1 : 2);
            const int tg_idx = (active_feat_exact > 0u && active_feat_exact <= 64u) ? 0 : 1;
            const uint32_t ls_groups = (d_idx == 0) ? 8u : ((d_idx == 1) ? 4u : 2u);
            static const char* kShapLsTags[3][3][2] = {
                {{"treeshap_ls_n8_d8_tg", "treeshap_ls_n8_d8_dev"},
                 {"treeshap_ls_n8_d16_tg", "treeshap_ls_n8_d16_dev"},
                 {"treeshap_ls_n8_d32_tg", "treeshap_ls_n8_d32_dev"}},
                {{"treeshap_ls_n16_f32_d8_tg", "treeshap_ls_n16_f32_d8_dev"},
                 {"treeshap_ls_n16_f32_d16_tg", "treeshap_ls_n16_f32_d16_dev"},
                 {"treeshap_ls_n16_f32_d32_tg", "treeshap_ls_n16_f32_d32_dev"}},
                {{"treeshap_ls_n16_f64_d8_tg", "treeshap_ls_n16_f64_d8_dev"},
                 {"treeshap_ls_n16_f64_d16_tg", "treeshap_ls_n16_f64_d16_dev"},
                 {"treeshap_ls_n16_f64_d32_tg", "treeshap_ls_n16_f64_d32_dev"}},
            };
            kernel_tag = kShapLsTags[mode][d_idx][tg_idx];
            [enc setComputePipelineState:rt.pso_treeshap_ls(mode, d_idx, tg_idx)];
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:nodes_buf offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:cat_buf offset:0 atIndex:3];
            [enc setBuffer:buf_shap_ops_ offset:0 atIndex:4];
            [enc setBuffer:buf_shap_op_offsets_ offset:0 atIndex:5];
            [enc setBuffer:buf_shap_expected_f64_ offset:0 atIndex:6];
            [enc setBuffer:buf_shap_quad_order_ offset:0 atIndex:7];
            [enc setBuffer:rt.buf_quad_table_f32() offset:0 atIndex:8];
            [enc setBuffer:buf_out offset:out_offset atIndex:9];
            [enc setBytes:&sparams length:sizeof(sparams) atIndex:10];
            const NSUInteger gx = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + ls_groups - 1u) / ls_groups);
            const NSUInteger gy = static_cast<NSUInteger>(K);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          } else if (use_lockstep && deterministic) {
            const int d_idx = (range_max_depth <= 8) ? 0 : ((range_max_depth <= 16) ? 1 : 2);
            const int tg_idx = (active_feat_exact > 0u && active_feat_exact <= 64u) ? 0 : 1;
            const uint32_t ls_groups = (d_idx == 0) ? 8u : ((d_idx == 1) ? 4u : 2u);
            static const char* kShapLsDdTags[3][3][2] = {
                {{"treeshap_ls_dd_n8_d8_tg", "treeshap_ls_dd_n8_d8_dev"},
                 {"treeshap_ls_dd_n8_d16_tg", "treeshap_ls_dd_n8_d16_dev"},
                 {"treeshap_ls_dd_n8_d32_tg", "treeshap_ls_dd_n8_d32_dev"}},
                {{"treeshap_ls_dd_n16_f32_d8_tg", "treeshap_ls_dd_n16_f32_d8_dev"},
                 {"treeshap_ls_dd_n16_f32_d16_tg", "treeshap_ls_dd_n16_f32_d16_dev"},
                 {"treeshap_ls_dd_n16_f32_d32_tg", "treeshap_ls_dd_n16_f32_d32_dev"}},
                {{"treeshap_ls_dd_n16_f64_d8_tg", "treeshap_ls_dd_n16_f64_d8_dev"},
                 {"treeshap_ls_dd_n16_f64_d16_tg", "treeshap_ls_dd_n16_f64_d16_dev"},
                 {"treeshap_ls_dd_n16_f64_d32_tg", "treeshap_ls_dd_n16_f64_d32_dev"}},
            };
            kernel_tag = kShapLsDdTags[mode][d_idx][tg_idx];
            [enc setComputePipelineState:rt.pso_treeshap_ls_dd(mode, d_idx, tg_idx)];
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:nodes_buf offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:cat_buf offset:0 atIndex:3];
            [enc setBuffer:buf_shap_ops_ offset:0 atIndex:4];
            [enc setBuffer:buf_shap_op_lo_ offset:0 atIndex:5];
            [enc setBuffer:buf_shap_op_offsets_ offset:0 atIndex:6];
            [enc setBuffer:buf_shap_expected_f64_ offset:0 atIndex:7];
            [enc setBuffer:buf_shap_quad_order_ offset:0 atIndex:8];
            [enc setBuffer:rt.buf_quad_table() offset:0 atIndex:9];
            [enc setBuffer:buf_out offset:out_offset atIndex:10];
            [enc setBytes:&sparams length:sizeof(sparams) atIndex:11];
            const NSUInteger gx = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + ls_groups - 1u) / ls_groups);
            const NSUInteger gy = static_cast<NSUInteger>(K);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          } else {
            const uint32_t groups = 32u / static_cast<uint32_t>(subwarp);
            static const char* kShapTags[3][4] = {
                {"treeshap_n8_q4", "treeshap_n8_q8", "treeshap_n8_q16", "treeshap_n8_q32"},
                {"treeshap_n16_f32_q4", "treeshap_n16_f32_q8", "treeshap_n16_f32_q16", "treeshap_n16_f32_q32"},
                {"treeshap_n16_f64_q4", "treeshap_n16_f64_q8", "treeshap_n16_f64_q16", "treeshap_n16_f64_q32"},
            };
            kernel_tag = kShapTags[mode][q_idx];
            [enc setComputePipelineState:rt.pso_treeshap(mode, q_idx)];
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:nodes_buf offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_shap_leaf_dd_ offset:0 atIndex:3];
            [enc setBuffer:cat_buf offset:0 atIndex:4];
            [enc setBuffer:buf_shap_node_zf_ offset:0 atIndex:5];
            [enc setBuffer:buf_shap_expected_f64_ offset:0 atIndex:6];
            [enc setBuffer:buf_shap_quad_order_ offset:0 atIndex:7];
            [enc setBuffer:rt.buf_quad_table() offset:0 atIndex:8];
            [enc setBuffer:buf_out offset:out_offset atIndex:9];
            [enc setBytes:&sparams length:sizeof(sparams) atIndex:10];
            const NSUInteger gx = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + groups - 1u) / groups);
            const NSUInteger gy = static_cast<NSUInteger>(K);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
        } else if (is_leaf) {
          const uint32_t total_t = static_cast<uint32_t>(total_range_trees);
          const uint32_t trees_per_tg = (nr >= 4096) ? total_t : std::min<uint32_t>(total_t, 64u);
          params.trees_per_tg = std::max<uint32_t>(32u, ((trees_per_tg + 31u) / 32u) * 32u);
          const uint32_t gx = (total_t + params.trees_per_tg - 1u) / params.trees_per_tg;
          const uint32_t gy = (static_cast<uint32_t>(nr) + 31u) / 32u;
          if (leaf_i32) {
            if (use_eytz_leaf && num_feature_ > 0 && num_feature_ <= 128 && eff_ncol > 0) {
              const bool d6 = (eytz_depth_ == 6u);
              kernel_tag = d6 ? "eytz6_leaf_tiled_tgx32_i32" : "eytz8_leaf_tiled_tgx32_i32";
              [enc setComputePipelineState:rt.pso_eytz_leaf_tiled_tgx32_i32(d6)];
              [enc setBuffer:buf_in offset:in_offset atIndex:0];
              [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
              [enc setBuffer:buf_eytz_leaf_idx_ offset:0 atIndex:2];
              [enc setBuffer:buf_out offset:out_offset atIndex:3];
              [enc setBytes:&params length:sizeof(params) atIndex:4];
            } else if (use_n8 && num_feature_ > 0 && num_feature_ <= 128 && eff_ncol > 0) {
              kernel_tag = "leaf_n8_tiled_tgx32_i32";
              [enc setComputePipelineState:rt.pso_leaf_n8_tiled_tgx32_i32()];
              [enc setBuffer:buf_in offset:in_offset atIndex:0];
              [enc setBuffer:buf_nodes8_ offset:0 atIndex:1];
              [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
              [enc setBuffer:buf_out offset:out_offset atIndex:3];
              [enc setBytes:&params length:sizeof(params) atIndex:4];
            } else if (use_n8) {
              kernel_tag = "leaf_n8_tiled_i32";
              [enc setComputePipelineState:rt.pso_leaf_n8_tiled_i32()];
              [enc setBuffer:buf_in offset:in_offset atIndex:0];
              [enc setBuffer:buf_nodes8_ offset:0 atIndex:1];
              [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
              [enc setBuffer:buf_out offset:out_offset atIndex:3];
              [enc setBytes:&params length:sizeof(params) atIndex:4];
            } else {
              kernel_tag = is_f64 ? "leaf_n16_f64_tiled_i32" : "leaf_n16_f32_tiled_i32";
              [enc setComputePipelineState:(is_f64 ? rt.pso_leaf_n16_f64_tiled_i32()
                                                   : rt.pso_leaf_n16_f32_tiled_i32())];
              [enc setBuffer:buf_in offset:in_offset atIndex:0];
              [enc setBuffer:(is_f64 ? buf_nodes16_f64_ : buf_nodes16_f32_) offset:0 atIndex:1];
              [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
              [enc setBuffer:buf_cat_words_ offset:0 atIndex:3];
              [enc setBuffer:buf_out offset:out_offset atIndex:4];
              [enc setBytes:&params length:sizeof(params) atIndex:5];
            }
          } else if (use_n8 && num_feature_ > 0 && num_feature_ <= 128 && eff_ncol > 0) {
            kernel_tag = "leaf_n8_tiled_tgx32";
            [enc setComputePipelineState:rt.pso_leaf_n8_tiled_tgx32()];
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:buf_nodes8_ offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_out offset:out_offset atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
          } else if (use_n8) {
            kernel_tag = "leaf_n8_tiled";
            [enc setComputePipelineState:rt.pso_leaf_n8_tiled()];
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:buf_nodes8_ offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_out offset:out_offset atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
          } else {
            kernel_tag = is_f64 ? "leaf_n16_f64_tiled" : "leaf_n16_f32_tiled";
            [enc setComputePipelineState:(is_f64 ? rt.pso_leaf_n16_f64_tiled() : rt.pso_leaf_n16_f32_tiled())];
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:(is_f64 ? buf_nodes16_f64_ : buf_nodes16_f32_) offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_cat_words_ offset:0 atIndex:3];
            [enc setBuffer:buf_out offset:out_offset atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
          }
          [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (es_active) {
          if (use_eytz_es) {
            const bool d6 = (eytz_depth_ == 6u);
            if (K == 1) {
              kernel_tag = d6 ? "eytz6_es_bin_tgxT64" : "eytz8_es_bin_tgxT64";
              [enc setComputePipelineState:rt.pso_eytz_es_bin_T64(d6)];
            } else {
              kernel_tag = d6 ? "eytz6_es_multi_tgxT64" : "eytz8_es_multi_tgxT64";
              [enc setComputePipelineState:rt.pso_eytz_es_multi_T64(d6)];
            }
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
            [enc setBuffer:buf_eytz_leaves_f64_ offset:0 atIndex:2];
            [enc setBuffer:buf_out offset:out_offset atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 63u) / 64u);
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
          } else if (use_n8 && num_feature_ > 0 && num_feature_ <= 64 && eff_ncol > 0) {
            if (K == 1) {
              kernel_tag = "n8_es_bin_tgxT64";
              [enc setComputePipelineState:rt.pso_n8_es_bin_tgxT64()];
            } else {
              kernel_tag = "n8_es_multi_tgxT64";
              [enc setComputePipelineState:rt.pso_n8_es_multi_tgxT64()];
            }
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:buf_nodes8_ offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_leaf_f64_ offset:0 atIndex:3];
            [enc setBuffer:buf_out offset:out_offset atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 63u) / 64u);
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
          } else {
            if (use_n8) {
              kernel_tag = "n8_es_1t";
              [enc setComputePipelineState:rt.pso_n8_es_1t()];
              [enc setBuffer:buf_in offset:in_offset atIndex:0];
              [enc setBuffer:buf_nodes8_ offset:0 atIndex:1];
              [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
              [enc setBuffer:buf_leaf_f64_ offset:0 atIndex:3];
              [enc setBuffer:buf_out offset:out_offset atIndex:4];
              [enc setBytes:&params length:sizeof(params) atIndex:5];
            } else {
              kernel_tag = is_f64 ? "n16_f64_es_1t" : "n16_f32_es_1t";
              [enc setComputePipelineState:(is_f64 ? rt.pso_n16_f64_es_1t() : rt.pso_n16_f32_es_1t())];
              [enc setBuffer:buf_in offset:in_offset atIndex:0];
              [enc setBuffer:(is_f64 ? buf_nodes16_f64_ : buf_nodes16_f32_) offset:0 atIndex:1];
              [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
              [enc setBuffer:buf_leaf_f64_ offset:0 atIndex:3];
              [enc setBuffer:buf_cat_words_ offset:0 atIndex:4];
              [enc setBuffer:buf_out offset:out_offset atIndex:5];
              [enc setBytes:&params length:sizeof(params) atIndex:6];
            }
            const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 255u) / 256u);
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        } else if (use_eytz_det && K == 1 && num_feature_ <= 64 && range.num_iteration >= 32 && nr >= 256) {
          const bool d6 = (eytz_depth_ == 6u);
          kernel_tag = d6 ? "eytz6_det_4t_ilp4_T64" : "eytz8_det_4t_ilp4_T64";
          [enc setComputePipelineState:rt.pso_eytz_det_4t_T64(d6)];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
          [enc setBuffer:buf_eytz_leaves_f64_ offset:0 atIndex:2];
          [enc setBuffer:buf_out offset:out_offset atIndex:3];
          [enc setBytes:&params length:sizeof(params) atIndex:4];
          const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 63u) / 64u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (use_eytz_det && K == 1 && num_feature_ <= 32) {
          const bool d6 = (eytz_depth_ == 6u);
          kernel_tag = d6 ? "eytz6_det_1t_ilp8_T128" : "eytz8_det_1t_ilp8_T128";
          [enc setComputePipelineState:rt.pso_eytz_det_1t_T128(d6)];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
          [enc setBuffer:buf_eytz_leaves_f64_ offset:0 atIndex:2];
          [enc setBuffer:buf_out offset:out_offset atIndex:3];
          [enc setBytes:&params length:sizeof(params) atIndex:4];
          const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 127u) / 128u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (use_eytz_det && K == 1 && num_feature_ <= 64) {
          const bool d6 = (eytz_depth_ == 6u);
          kernel_tag = d6 ? "eytz6_det_1t_ilp8_T64" : "eytz8_det_1t_ilp8_T64";
          [enc setComputePipelineState:rt.pso_eytz_det_1t_T64(d6)];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
          [enc setBuffer:buf_eytz_leaves_f64_ offset:0 atIndex:2];
          [enc setBuffer:buf_out offset:out_offset atIndex:3];
          [enc setBytes:&params length:sizeof(params) atIndex:4];
          const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 63u) / 64u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (use_eytz_det && K == 1 && num_feature_ <= 128) {
          const bool d6 = (eytz_depth_ == 6u);
          kernel_tag = d6 ? "eytz6_det_1t_ilp8_T32" : "eytz8_det_1t_ilp8_T32";
          [enc setComputePipelineState:rt.pso_eytz_det_1t_T32(d6)];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
          [enc setBuffer:buf_eytz_leaves_f64_ offset:0 atIndex:2];
          [enc setBuffer:buf_out offset:out_offset atIndex:3];
          [enc setBytes:&params length:sizeof(params) atIndex:4];
          const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 31u) / 32u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (use_eytz_det && K > 1 && K <= 64 && num_feature_ <= 64) {
          const bool d6 = (eytz_depth_ == 6u);
          kernel_tag = d6 ? "eytz6_k_det_tgxT64" : "eytz8_k_det_tgxT64";
          [enc setComputePipelineState:rt.pso_eytz_k_det_T64(d6)];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
          [enc setBuffer:buf_eytz_leaves_f64_ offset:0 atIndex:2];
          [enc setBuffer:buf_out offset:out_offset atIndex:3];
          [enc setBytes:&params length:sizeof(params) atIndex:4];
          const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 63u) / 64u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (deterministic && use_n8 && K == 1 && num_feature_ > 0 && num_feature_ <= 64 &&
                   eff_ncol > 0 && nr >= 256 && EnsureNodes8()) {
          kernel_tag = "n8_det_4t_ilp4_tgxT64";
          [enc setComputePipelineState:rt.pso_n8_det_ilp4_tgxT64()];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          [enc setBuffer:buf_nodes8_ offset:0 atIndex:1];
          [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
          [enc setBuffer:buf_leaf_f64_ offset:0 atIndex:3];
          [enc setBuffer:buf_out offset:out_offset atIndex:4];
          [enc setBytes:&params length:sizeof(params) atIndex:5];
          const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 63u) / 64u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (use_eytz && K == 1 && num_feature_ <= 32 && nr >= 1024 && range.num_iteration >= 16) {
          const bool d6 = (eytz_depth_ == 6u);
          kernel_tag = d6 ? "eytz6_1t_ilp8_T128" : "eytz8_1t_ilp8_T128";
          [enc setComputePipelineState:rt.pso_eytz_1t_T128(d6)];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
          [enc setBuffer:buf_eytz_leaves_ offset:0 atIndex:2];
          [enc setBuffer:buf_out offset:out_offset atIndex:3];
          [enc setBytes:&params length:sizeof(params) atIndex:4];
          const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 127u) / 128u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (use_eytz && K == 1 && num_feature_ <= 64 && nr >= 1024 && range.num_iteration >= 16) {
          const bool d6 = (eytz_depth_ == 6u);
          if (range.num_iteration >= 128) {
            kernel_tag = d6 ? "eytz6_4t_lockstep_T64" : "eytz8_4t_lockstep_T64";
            [enc setComputePipelineState:rt.pso_eytz_4t_T64(d6)];
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
            [enc setBuffer:buf_eytz_leaves_ offset:0 atIndex:2];
            [enc setBuffer:buf_out offset:out_offset atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 63u) / 64u);
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          } else {
            kernel_tag = d6 ? "eytz6_2t_lockstep_T64" : "eytz8_2t_lockstep_T64";
            [enc setComputePipelineState:rt.pso_eytz_2t_T64(d6)];
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
            [enc setBuffer:buf_eytz_leaves_ offset:0 atIndex:2];
            [enc setBuffer:buf_out offset:out_offset atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 63u) / 64u);
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
        } else if (use_eytz && K == 1 && num_feature_ <= 128 && nr >= 512 && range.num_iteration >= 32) {
          const bool d6 = (eytz_depth_ == 6u);
          kernel_tag = d6 ? "eytz6_8t_lockstep_T32" : "eytz8_8t_lockstep_T32";
          [enc setComputePipelineState:rt.pso_eytz_8t_T32(d6)];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
          [enc setBuffer:buf_eytz_leaves_ offset:0 atIndex:2];
          [enc setBuffer:buf_out offset:out_offset atIndex:3];
          [enc setBytes:&params length:sizeof(params) atIndex:4];
          const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 31u) / 32u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (use_eytz && K > 1 && K <= 64 && num_feature_ <= 64 && nr >= 512 && range.num_iteration >= 8) {
          const bool d6 = (eytz_depth_ == 6u);
          kernel_tag = d6 ? "eytz6_k_tgxT64" : "eytz8_k_tgxT64";
          [enc setComputePipelineState:rt.pso_eytz_k_T64(d6)];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
          [enc setBuffer:buf_eytz_leaves_ offset:0 atIndex:2];
          [enc setBuffer:buf_out offset:out_offset atIndex:3];
          [enc setBytes:&params length:sizeof(params) atIndex:4];
          const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 63u) / 64u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else if (use_eytz && K == 1 && num_feature_ > 128 && range.num_iteration >= 16) {
          const bool d6 = (eytz_depth_ == 6u);
          kernel_tag = d6 ? "eytz6_dev_16t" : "eytz8_dev_16t";
          [enc setComputePipelineState:rt.pso_eytz_dev_16t(d6)];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          [enc setBuffer:buf_eytz_nodes_ offset:0 atIndex:1];
          [enc setBuffer:buf_eytz_leaves_ offset:0 atIndex:2];
          [enc setBuffer:buf_out offset:out_offset atIndex:3];
          [enc setBytes:&params length:sizeof(params) atIndex:4];
          const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 15u) / 16u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (use_fast_n8 && K == 1 && num_feature_ > 0 && num_feature_ <= 64 &&
                   eff_ncol > 0 && nr >= 1024 && range.num_iteration >= 32 && EnsureNodes8Fast()) {
          const uint32_t tg_sz = (range.num_iteration >= 128) ? 256u : 128u;
          kernel_tag = (tg_sz == 256u) ? "n8_fast_lockstep_ilp8_T64_256"
                                       : "n8_fast_lockstep_ilp8_T64_128";
          [enc setComputePipelineState:rt.pso_n8_fast_lockstep_tgxT64()];
          [enc setBuffer:buf_in offset:in_offset atIndex:0];
          [enc setBuffer:buf_nodes8_fast_ offset:0 atIndex:1];
          [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
          [enc setBuffer:buf_out offset:out_offset atIndex:3];
          [enc setBytes:&params length:sizeof(params) atIndex:4];
          const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 63u) / 64u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
        } else if (tgx_tg_size > 0u && nr >= 1024 && (!use_fast_n8 || EnsureNodes8Fast())) {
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
        } else if (!deterministic && !use_n8 && K == 1 && num_feature_ > 0 &&
                   ((!is_f64 && num_feature_ <= 64) || (is_f64 && num_feature_ <= 32)) &&
                   eff_ncol > 0 && nr >= 512 && range.num_iteration >= 16) {
          if (is_f64) {
            kernel_tag = "n16_f64_4t_ilp4_tgxT32";
            [enc setComputePipelineState:rt.pso_n16_f64_4t_ilp4_tgxT32()];
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:buf_nodes16_f64_ offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_leaf_dd_ offset:0 atIndex:3];
            [enc setBuffer:buf_cat_words_ offset:0 atIndex:4];
            [enc setBuffer:buf_out offset:out_offset atIndex:5];
            [enc setBytes:&params length:sizeof(params) atIndex:6];
            const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 31u) / 32u);
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            kernel_tag = "n16_f32_4t_ilp4_tgxT64";
            [enc setComputePipelineState:rt.pso_n16_f32_4t_ilp4_tgxT64()];
            [enc setBuffer:buf_in offset:in_offset atIndex:0];
            [enc setBuffer:buf_nodes16_f32_ offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_leaf_dd_ offset:0 atIndex:3];
            [enc setBuffer:buf_cat_words_ offset:0 atIndex:4];
            [enc setBuffer:buf_out offset:out_offset atIndex:5];
            [enc setBytes:&params length:sizeof(params) atIndex:6];
            const NSUInteger ntg = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 63u) / 64u);
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        } else {
          int tpr = 1;
          if (!deterministic && range.num_iteration >= 8) {
            if (eff_ncol >= 128u) {
              tpr = (range.num_iteration >= 16) ? 16 : 8;
            } else if (range.num_iteration >= 128 && static_cast<int64_t>(nr) * K <= 400000) {
              tpr = 4;
            } else {
              tpr = 2;
            }
          }
          if (use_fast_n8 && !EnsureNodes8Fast()) {
            use_fast_n8 = false;
            if (!EnsureNodes8()) {
              [enc endEncoding];
              Log::Fatal("MetalPredictor: failed to allocate TreeNode8 buffer");
            }
          }
          if (use_n8 && (!use_fast_n8 || deterministic) && !EnsureNodes8()) {
            [enc endEncoding];
            Log::Fatal("MetalPredictor: failed to allocate TreeNode8 buffer");
          }
          id<MTLComputePipelineState> pso = nil;
          if (deterministic) {
            if (use_n8) {
              pso = rt.pso_n8_det_1t();
              kernel_tag = "n8_det_1t";
            } else if (is_f64) {
              pso = rt.pso_n16_f64_det_1t();
              kernel_tag = "n16_f64_det_1t";
            } else {
              pso = rt.pso_n16_f32_det_1t();
              kernel_tag = "n16_f32_det_1t";
            }
          } else if (use_fast_n8) {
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
          if (use_fast_n8 && !deterministic) {
            [enc setBuffer:buf_nodes8_fast_ offset:0 atIndex:1];
            [enc setBuffer:buf_tree_offsets_ offset:0 atIndex:2];
            [enc setBuffer:buf_out offset:out_offset atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
          } else if (use_n8) {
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
          const uint64_t total_tasks = static_cast<uint64_t>(nr) * static_cast<uint64_t>(K);
          const uint64_t tasks_per_tg = 256ull / static_cast<uint64_t>(tpr);
          const NSUInteger ntg = static_cast<NSUInteger>((total_tasks + tasks_per_tg - 1ull) / tasks_per_tg);
          [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        if (gpu_post_softmax) {
          [enc setComputePipelineState:rt.pso_convert_softmax_f64()];
          [enc setBuffer:buf_out offset:out_offset atIndex:0];
          [enc setBytes:&params length:sizeof(params) atIndex:1];
          const NSUInteger ntg_sm = static_cast<NSUInteger>((static_cast<uint32_t>(nr) + 255u) / 256u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg_sm, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        const bool gpu_cast_f32_in_cb = (use_ext_out && out_is_f32 && !need_host_convert);
        if (gpu_cast_f32_in_cb) {
          const uint32_t elem_cnt = static_cast<uint32_t>(static_cast<uint64_t>(nr) * static_cast<uint64_t>(num_out));
          const size_t ext_chunk_off = ext_out_offset + static_cast<size_t>(r0) * row_ext_out_bytes;
          [enc setComputePipelineState:rt.pso_cast_f64_to_f32()];
          [enc setBuffer:buf_out offset:out_offset atIndex:0];
          [enc setBuffer:ext_out_buf offset:ext_chunk_off atIndex:1];
          [enc setBytes:&elem_cnt length:sizeof(elem_cnt) atIndex:2];
          const NSUInteger ntg_c = static_cast<NSUInteger>((elem_cnt + 255u) / 256u);
          [enc dispatchThreadgroups:MTLSizeMake(ntg_c, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        struct CmdBufWaitGuard {
          id<MTLCommandBuffer> buf;
          bool waited = false;
          ~CmdBufWaitGuard() {
            if (!waited && buf != nil) {
              [buf waitUntilCompleted];
            }
          }
        } wait_guard{cb, false};

        if (!tail_computed && tail_rows > 0) {
          tail_computed = true;
          if (leaf_i32) {
            PredictLeafOnCPU(gbdt_, data, data_type, nrow, gpu_rows, tail_rows, ncol, is_row_major,
                             range, view, early_stop,
                             leaf_out_i32 + static_cast<size_t>(gpu_rows) * num_out,
                             /*allow_omp=*/false);
          } else {
            PredictOnCPU(gbdt_, data, data_type, nrow, gpu_rows, tail_rows, ncol, is_row_major,
                         predict_type, range, view, early_stop,
                         out_result + static_cast<size_t>(gpu_rows) * num_out,
                         /*allow_omp=*/false);
          }
        }

        [cb waitUntilCompleted];
        wait_guard.waited = true;
        const double tp2 = prof ? NowMs() : 0.0;
        gpu_cb_ms += (tp2 - tp1);
        if ([cb status] == MTLCommandBufferStatusError) {
          NSError* cberr = [cb error];
          Log::Fatal("MetalPredictor: GPU command buffer failed: %s",
                     cberr ? [[cberr localizedDescription] UTF8String] : "unknown error");
        }

        if (out_is_f32) {
          if (!gpu_cast_f32_in_cb) {
            double* f64_ptr = reinterpret_cast<double*>([buf_out contents]);
            if (need_host_convert) {
              ConvertOnHost(gbdt_, range, f64_ptr, nr, num_out);
            }
            const size_t n_elem = static_cast<size_t>(nr) * num_out;
            if (use_ext_out) {
              std::vector<float> tmp_f32(n_elem);
              for (size_t i = 0; i < n_elem; ++i) {
                tmp_f32[i] = static_cast<float>(f64_ptr[i]);
              }
              CopyFromHostToMTLBuffer(tmp_f32.data(), n_elem * sizeof(float),
                                      ext_out_buf, ext_out_offset + static_cast<size_t>(r0) * row_ext_out_bytes);
            } else {
              float* dst_f32 = reinterpret_cast<float*>(out_result) + static_cast<size_t>(r0) * num_out;
              for (size_t i = 0; i < n_elem; ++i) {
                dst_f32[i] = static_cast<float>(f64_ptr[i]);
              }
            }
            if (prof) {
              out_copy_ms += (NowMs() - tp2);
            }
          }
        } else if (nocopy_out == nil) {
          if (leaf_i32) {
            FastParallelMemcpy(leaf_out_i32 + static_cast<size_t>(r0) * num_out,
                               [buf_out contents],
                               chunk_out_bytes);
          } else {
            FastParallelMemcpy(out_result + static_cast<size_t>(r0) * num_out,
                               [buf_out contents],
                               chunk_out_bytes);
          }
          if (prof) {
            out_copy_ms += (NowMs() - tp2);
          }
        }
      }
      if (!tail_computed && tail_rows > 0) {
        tail_computed = true;
        if (leaf_i32) {
          PredictLeafOnCPU(gbdt_, data, data_type, nrow, gpu_rows, tail_rows, ncol, is_row_major,
                           range, view, early_stop,
                           leaf_out_i32 + static_cast<size_t>(gpu_rows) * num_out);
        } else {
          PredictOnCPU(gbdt_, data, data_type, nrow, gpu_rows, tail_rows, ncol, is_row_major,
                       predict_type, range, view, early_stop,
                       out_result + static_cast<size_t>(gpu_rows) * num_out);
        }
      }
    }

    if (need_host_convert && gpu_rows > 0 && !out_is_f32) {
      if (use_ext_out) {
        if ([ext_out_buf storageMode] != MTLStorageModePrivate && [ext_out_buf contents] != nullptr) {
          double* ext_f64 = reinterpret_cast<double*>(
              static_cast<uint8_t*>([ext_out_buf contents]) + ext_out_offset);
          ConvertOnHost(gbdt_, range, ext_f64, gpu_rows, num_out);
        } else {
          std::vector<double> tmp(static_cast<size_t>(gpu_rows) * num_out);
          CopyFromMTLBufferToHost(ext_out_buf, ext_out_offset, tmp.size() * sizeof(double), tmp.data());
          ConvertOnHost(gbdt_, range, tmp.data(), gpu_rows, num_out);
          CopyFromHostToMTLBuffer(tmp.data(), tmp.size() * sizeof(double), ext_out_buf, ext_out_offset);
        }
      } else {
        ConvertOnHost(gbdt_, range, out_result, gpu_rows, num_out);
      }
    }

    if (prof) {
      const double total_ms = NowMs() - t_start;
      std::fprintf(stderr,
                   "[MetalPredictor] N=%d ncol=%d iter=%d K=%d rm=%d kernel=%s tail=%d "
                   "pack=%.2fms prep=%.2fms gpu=%.2fms out=%.2fms total=%.2fms\n",
                   nrow, ncol, range.num_iteration, K, is_row_major, kernel_tag, nrow - gpu_rows,
                   t_pack_done - t_start, prep_ms, gpu_cb_ms, out_copy_ms, total_ms);
    }
  }

  void Predict(const void* data, int data_type, int32_t nrow, int32_t ncol,
               int is_row_major, int predict_type, int start_iteration, int num_iteration,
               bool deterministic, const MetalEarlyStopConfig& early_stop,
               double* out_result) {
    PredictCore(data, data_type, nrow, ncol, is_row_major, predict_type, start_iteration,
                num_iteration, deterministic, early_stop, out_result, nullptr,
                nil, 0u, nil, 0u, C_API_DTYPE_FLOAT64);
  }

  void PredictLeaf(const void* data, int data_type, int32_t nrow, int32_t ncol,
                   int is_row_major, int start_iteration, int num_iteration,
                   int32_t* out_result) {
    MetalEarlyStopConfig no_es;
    PredictCore(data, data_type, nrow, ncol, is_row_major, C_API_PREDICT_LEAF_INDEX,
                start_iteration, num_iteration, /*deterministic=*/true, no_es,
                nullptr, out_result, nil, 0u, nil, 0u, C_API_DTYPE_INT32);
  }

  void PredictMTLBuffer(void* in_mtl_buffer, int64_t in_byte_offset, int data_type,
                        int32_t nrow, int32_t ncol, int is_row_major,
                        int predict_type, int start_iteration, int num_iteration,
                        bool deterministic, const MetalEarlyStopConfig& early_stop,
                        void* out_mtl_buffer, int64_t out_byte_offset, int out_data_type,
                        void* out_host_result) {
    if (in_mtl_buffer == nullptr) {
      Log::Fatal("MetalPredictor::PredictMTLBuffer: in_mtl_buffer cannot be null");
    }
    if (in_byte_offset < 0 || (out_mtl_buffer != nullptr && out_byte_offset < 0)) {
      Log::Fatal("MetalPredictor::PredictMTLBuffer: negative byte offset");
    }
    id<MTLBuffer> in_buf = (__bridge id<MTLBuffer>)in_mtl_buffer;
    id<MTLBuffer> out_buf = (out_mtl_buffer != nullptr) ? (__bridge id<MTLBuffer>)out_mtl_buffer : nil;
    const size_t safe_out_offset = (out_buf != nil) ? static_cast<size_t>(out_byte_offset) : 0u;
    double* host_f64 = (out_buf == nil && out_data_type != C_API_DTYPE_INT32)
                           ? static_cast<double*>(out_host_result)
                           : nullptr;
    int32_t* host_i32 = (out_buf == nil && out_data_type == C_API_DTYPE_INT32)
                            ? static_cast<int32_t*>(out_host_result)
                            : nullptr;
    PredictCore(nullptr, data_type, nrow, ncol, is_row_major, predict_type, start_iteration,
                num_iteration, deterministic, early_stop, host_f64, host_i32,
                in_buf, static_cast<size_t>(in_byte_offset),
                out_buf, safe_out_offset, out_data_type);
  }

  bool CanPredict(int predict_type, int num_iteration) const {
    (void)num_iteration;
    if (!MetalPredRuntime::Instance().available()) {
      return false;
    }
    if (gbdt_ == nullptr || gbdt_->IsLinear() || gbdt_->LeafValueDim() != 1) {
      return false;
    }
    if (predict_type == C_API_PREDICT_CONTRIB) {
      return MetalPredRuntime::Instance().shap_available();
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
  bool shap_valid_ = false;
  bool shap_ls_ok_ = true;
  uint32_t total_slots_ = 0;
  int num_tree_per_iteration_ = 1;
  int num_feature_ = 0;
  int max_tree_depth_ = 0;
  uint32_t eytz_depth_ = 0;
  std::vector<const Tree*> packed_trees_;
  std::vector<int> tree_depths_;

  id<MTLBuffer> buf_nodes8_ = nil;
  id<MTLBuffer> buf_nodes8_fast_ = nil;
  id<MTLBuffer> buf_eytz_nodes_ = nil;
  id<MTLBuffer> buf_eytz_leaves_ = nil;
  id<MTLBuffer> buf_eytz_leaves_f64_ = nil;
  id<MTLBuffer> buf_eytz_leaf_idx_ = nil;
  id<MTLBuffer> buf_nodes16_f32_ = nil;
  id<MTLBuffer> buf_nodes16_f64_ = nil;
  id<MTLBuffer> buf_tree_offsets_ = nil;
  id<MTLBuffer> buf_leaf_dd_ = nil;
  id<MTLBuffer> buf_leaf_f64_ = nil;
  id<MTLBuffer> buf_cat_words_ = nil;
  id<MTLBuffer> buf_shap_node_zf_ = nil;
  id<MTLBuffer> buf_shap_leaf_dd_ = nil;
  id<MTLBuffer> buf_shap_ops_ = nil;
  id<MTLBuffer> buf_shap_op_lo_ = nil;
  id<MTLBuffer> buf_shap_op_offsets_ = nil;
  id<MTLBuffer> buf_shap_expected_f64_ = nil;
  id<MTLBuffer> buf_shap_quad_order_ = nil;

  id<MTLBuffer> in_staging_ = nil;
  size_t in_staging_bytes_ = 0;
  id<MTLBuffer> transposed_staging_ = nil;
  size_t transposed_staging_bytes_ = 0;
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
                             int is_row_major, int predict_type, int start_iteration, int num_iteration,
                             bool deterministic, const MetalEarlyStopConfig& early_stop,
                             double* out_result) {
  impl_->Predict(data, data_type, nrow, ncol, is_row_major, predict_type, start_iteration,
                 num_iteration, deterministic, early_stop, out_result);
}

void MetalPredictor::PredictLeaf(const void* data, int data_type, int32_t nrow, int32_t ncol,
                                 int is_row_major, int start_iteration, int num_iteration,
                                 int32_t* out_result) {
  impl_->PredictLeaf(data, data_type, nrow, ncol, is_row_major, start_iteration, num_iteration,
                     out_result);
}

void MetalPredictor::PredictMTLBuffer(void* in_mtl_buffer, int64_t in_byte_offset, int data_type,
                                      int32_t nrow, int32_t ncol, int is_row_major,
                                      int predict_type, int start_iteration, int num_iteration,
                                      bool deterministic, const MetalEarlyStopConfig& early_stop,
                                      void* out_mtl_buffer, int64_t out_byte_offset, int out_data_type,
                                      void* out_host_result) {
  impl_->PredictMTLBuffer(in_mtl_buffer, in_byte_offset, data_type, nrow, ncol, is_row_major,
                          predict_type, start_iteration, num_iteration, deterministic, early_stop,
                          out_mtl_buffer, out_byte_offset, out_data_type, out_host_result);
}

bool MetalPredictor::CanPredict(int predict_type, int num_iteration) const {
  return impl_->CanPredict(predict_type, num_iteration);
}

}  // namespace Falcata

#endif  // USE_METAL
