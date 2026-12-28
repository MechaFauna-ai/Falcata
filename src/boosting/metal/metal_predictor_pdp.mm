/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Apple Silicon Metal kernels for Partial Dependence (recursion and brute-force).
 * Uses exact IEEE-754 double-bit threshold comparisons and double-double (float2)
 * deterministic reductions with zero atomic contention.
 */
#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_predictor_pdp.hpp"

#include <Falcata/boosting.h>
#include <Falcata/c_api.h>
#include <Falcata/tree.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <Falcata/meta.h>

#include "../../metal/metal_context.hpp"
#include "metal_tree_packer.hpp"

namespace Falcata {

namespace {

constexpr const char* kPDPMetalLibKey = "falcata_pdp_metal_v1";
constexpr int kPDPMaxTargets = 8;
constexpr int kPDPMaxOutputs = 64;

constexpr uint32_t kNodeFeatureMask = 0x00FFFFFFu;
constexpr uint32_t kNodeCategorical = 1u << 24;
constexpr uint32_t kNodeDefaultLeft = 1u << 25;
constexpr uint32_t kNodeMissingShift = 26u;
constexpr uint32_t kNodeOblique = 1u << 28;

// Double-double split: double x -> (float hi, float lo) with ~48-bit precision.
struct Float2Host {
  float x;
  float y;
};

struct Uint2Host {
  uint32_t x;
  uint32_t y;
};

inline Float2Host DoubleToDD(double v) {
  const float hi = static_cast<float>(v);
  const float lo = static_cast<float>(v - static_cast<double>(hi));
  return Float2Host{hi, lo};
}

inline Uint2Host DoubleToU2(double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return Uint2Host{static_cast<uint32_t>(bits & 0xFFFFFFFFULL), static_cast<uint32_t>(bits >> 32)};
}

struct PDPNodeMetal {
  uint32_t thr_lo;
  uint32_t thr_hi;
  uint32_t feature_flags;
  int32_t left;
  int32_t right;
  uint32_t aux_offset;  // cat_bitset offset or oblique term offset
  uint32_t aux_len;     // cat_bitset words or oblique term count
  uint32_t pad0;
};

struct PDPRecParams {
  int32_t num_iteration;
  int32_t num_tree_per_iteration;
  int32_t leaf_dim;
  int32_t num_target_features;
  int32_t num_grid_points;
  int32_t num_out;
  int32_t vector_leaf;
  int32_t has_cat;
  float avg_div_hi;
  float avg_div_lo;
  uint32_t zero_thresh_lo;
  uint32_t zero_thresh_hi;
};

struct PDPBruteParams {
  int32_t num_iteration;
  int32_t num_tree_per_iteration;
  int32_t leaf_dim;
  int32_t num_target_features;
  int32_t num_grid_points;
  int32_t grid_offset;
  int32_t num_out;
  int32_t vector_leaf;
  int32_t has_cat;
  int32_t has_oblique;
  int32_t is_f64_input;
  int32_t has_weight;
  int32_t apply_convert;
  int32_t rowwise_convert;
  int32_t conv_kind;
  float conv_sigmoid;
  float conv_avg_div;
  uint32_t zero_thresh_lo;
  uint32_t zero_thresh_hi;
  int32_t pad0;
  int64_t num_row;
  int32_t num_col;
  int32_t blocks_y;
  int64_t row_stride;
  int64_t col_stride;
};

static const char* kPDPMetalMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint kNodeFeatureMask = 0x00FFFFFFu;
constant uint kNodeCategorical = 1u << 24;
constant uint kNodeDefaultLeft = 1u << 25;
constant uint kNodeMissingShift = 26u;
constant uint kNodeOblique = 1u << 28;
constant int kPDPMaxTargets = 8;
constant int kPDPMaxStack = 64;
constant int kPDPMaxOutputs = 64;

// Boosting::OutputConversion::Kind values (from include/Falcata/boosting.h)
constant int kConvNone = 0;
constant int kConvSigmoid = 1;
constant int kConvExp = 2;
constant int kConvRegSqrt = 3;
constant int kConvSoftplus = 4;
constant int kConvSoftmax = 5;
constant int kConvNormalize = 6;

struct PDPNodeMetal {
  uint thr_lo;
  uint thr_hi;
  uint feature_flags;
  int left;
  int right;
  uint aux_offset;
  uint aux_len;
  uint pad0;
};

struct PDPRecParams {
  int num_iteration;
  int num_tree_per_iteration;
  int leaf_dim;
  int num_target_features;
  int num_grid_points;
  int num_out;
  int vector_leaf;
  int has_cat;
  float avg_div_hi;
  float avg_div_lo;
  uint zero_thresh_lo;
  uint zero_thresh_hi;
};

struct PDPBruteParams {
  int num_iteration;
  int num_tree_per_iteration;
  int leaf_dim;
  int num_target_features;
  int num_grid_points;
  int grid_offset;
  int num_out;
  int vector_leaf;
  int has_cat;
  int has_oblique;
  int is_f64_input;
  int has_weight;
  int apply_convert;
  int rowwise_convert;
  int conv_kind;
  float conv_sigmoid;
  float conv_avg_div;
  uint zero_thresh_lo;
  uint zero_thresh_hi;
  int pad0;
  long num_row;
  int num_col;
  int blocks_y;
  long row_stride;
  long col_stride;
};

inline float2 dd_two_sum(float a, float b) {
  float s = a + b;
  float v = s - a;
  float e = (a - (s - v)) + (b - v);
  return float2(s, e);
}

inline float2 dd_add(float2 a, float2 b) {
  float2 s = dd_two_sum(a.x, b.x);
  float2 t = dd_two_sum(a.y, b.y);
  s.y += t.x;
  s = dd_two_sum(s.x, s.y);
  s.y += t.y;
  return dd_two_sum(s.x, s.y);
}

inline float2 dd_mul(float2 a, float2 b) {
  float p = a.x * b.x;
  float e = fma(a.x, b.x, -p) + a.x * b.y + a.y * b.x;
  return dd_two_sum(p, e);
}

inline float2 dd_sub(float2 a, float2 b) {
  return dd_add(a, float2(-b.x, -b.y));
}

inline bool dd_le(float2 a, float2 b) {
  float2 d = dd_sub(a, b);
  return (d.x < 0.0f) || (d.x == 0.0f && d.y <= 0.0f);
}

// Exact IEEE-754 double bit helpers (uint2 = {lo, hi}).
inline bool f64_isnan(uint2 a) {
  uint exp = (a.y >> 20) & 0x7FFu;
  uint frac_hi = a.y & 0xFFFFFu;
  return (exp == 0x7FFu) && ((frac_hi | a.x) != 0u);
}

inline bool f64_is_zero_thresh(uint2 a, uint zt_lo, uint zt_hi) {
  ulong mag = (((ulong)(a.y & 0x7FFFFFFFu)) << 32) | (ulong)a.x;
  ulong thr = (((ulong)(zt_hi & 0x7FFFFFFFu)) << 32) | (ulong)zt_lo;
  return mag <= thr;
}

inline bool f64_le(uint2 a, uint2 b) {
  ulong ua = ((ulong)a.y << 32) | (ulong)a.x;
  ulong ub = ((ulong)b.y << 32) | (ulong)b.x;
  ulong ma = (ua == 0x8000000000000000UL) ? 0x8000000000000000UL
           : (((ua & 0x8000000000000000UL) != 0UL) ? (~ua) : (ua ^ 0x8000000000000000UL));
  ulong mb = (ub == 0x8000000000000000UL) ? 0x8000000000000000UL
           : (((ub & 0x8000000000000000UL) != 0UL) ? (~ub) : (ub ^ 0x8000000000000000UL));
  return ma <= mb;
}

inline uint2 f32_to_f64_bits(float v) {
  uint u = as_type<uint>(v);
  uint sign = u & 0x80000000u;
  uint exp = (u >> 23) & 0xFFu;
  uint frac = u & 0x7FFFFFu;
  if (exp == 0u) {
    if (frac == 0u) return uint2(0u, sign);
    uint shift = clz(frac) - 8u;
    uint norm_frac = (frac << shift) & 0x7FFFFFu;
    uint d_exp = 1023u - 126u - shift;
    uint hi = sign | (d_exp << 20) | (norm_frac >> 3);
    uint lo = norm_frac << 29;
    return uint2(lo, hi);
  }
  if (exp == 0xFFu) {
    uint hi = sign | 0x7FF00000u | (frac >> 3);
    uint lo = frac << 29;
    return uint2(lo, hi);
  }
  uint d_exp = exp + (1023u - 127u);
  uint hi = sign | (d_exp << 20) | (frac >> 3);
  uint lo = frac << 29;
  return uint2(lo, hi);
}

inline float f64_bits_to_f32(uint2 a) {
  uint sign = a.y & 0x80000000u;
  int exp = (int)((a.y >> 20) & 0x7FFu);
  uint frac_hi = a.y & 0xFFFFFu;
  if (exp == 0) return as_type<float>(sign);
  if (exp == 0x7FF) {
    if ((frac_hi | a.x) != 0u) return NAN;
    return as_type<float>(sign | 0x7F800000u);
  }
  int f_exp = exp - 1023 + 127;
  if (f_exp >= 255) return as_type<float>(sign | 0x7F800000u);
  if (f_exp <= 0) {
    if (f_exp < -24) return as_type<float>(sign);
    uint mant = 0x800000u | (frac_hi << 3) | (a.x >> 29);
    uint shift = (uint)(1 - f_exp);
    return as_type<float>(sign | (mant >> shift));
  }
  uint mant = (frac_hi << 3) | (a.x >> 29);
  uint round_bit = (a.x >> 28) & 1u;
  uint sticky = (a.x & 0x0FFFFFFFu) != 0u ? 1u : 0u;
  uint f_bits = sign | ((uint)f_exp << 23) | mant;
  if (round_bit != 0u && (sticky != 0u || (mant & 1u) != 0u)) {
    f_bits += 1u;
  }
  return as_type<float>(f_bits);
}

// Convert exact IEEE-754 float64 bits into ~48-bit double-double (float2) without losing low mantissa bits.
inline float2 f64_bits_to_dd(uint2 a) {
  uint sign = a.y & 0x80000000u;
  int exp = (int)((a.y >> 20) & 0x7FFu);
  uint frac_hi = a.y & 0xFFFFFu;
  if (exp == 0) return float2(as_type<float>(sign), 0.0f);
  if (exp == 0x7FF) {
    if ((frac_hi | a.x) != 0u) return float2(NAN, 0.0f);
    return float2(as_type<float>(sign | 0x7F800000u), 0.0f);
  }
  int f_exp = exp - 1023 + 127;
  if (f_exp >= 255) return float2(as_type<float>(sign | 0x7F800000u), 0.0f);
  if (f_exp <= 0) {
    return float2(f64_bits_to_f32(a), 0.0f);
  }
  // Truncate top 24 bits of mantissa into hi (exact), put remaining 29 bits into lo.
  uint mant_hi = (frac_hi << 3) | (a.x >> 29);
  float hi = as_type<float>(sign | ((uint)f_exp << 23) | mant_hi);
  uint rem = a.x & 0x1FFFFFFFu;
  if (rem == 0u) return float2(hi, 0.0f);
  int lz = (int)clz(rem);
  int msb = 31 - lz;  // in [0, 28]
  int lo_exp = exp - 1023 - 52 + msb + 127;
  if (lo_exp <= 0 || lo_exp >= 255) return float2(hi, 0.0f);
  uint lo_mant = (msb >= 23) ? ((rem >> (uint)(msb - 23)) & 0x7FFFFFu)
                             : ((rem << (uint)(23 - msb)) & 0x7FFFFFu);
  float lo = as_type<float>(sign | ((uint)lo_exp << 23) | lo_mant);
  return dd_two_sum(hi, lo);
}

inline int f64_to_int_for_cat(uint2 a) {
  // Match Tree::CategoricalDecision: truncate to int first, then reject negative values.
  // Thus -0.0 and (-1.0, 0.0) truncate to 0, while <= -1.0 returns -1.
  if (f64_isnan(a)) return -1;
  int exp = (int)((a.y >> 20) & 0x7FFu) - 1023;
  if (exp < 0) return 0;
  if ((a.y & 0x80000000u) != 0u) return -1;
  if (exp > 30) return -1;
  ulong mant = (1UL << 52) | (((ulong)(a.y & 0xFFFFFu)) << 32) | (ulong)a.x;
  return (int)(mant >> (uint)(52 - exp));
}

inline int pdp_numerical_next(PDPNodeMetal n, uint2 x_bits, uint zt_lo, uint zt_hi) {
  const uint ff = n.feature_flags;
  const uint missing_type = (ff >> kNodeMissingShift) & 3u;
  const bool def_left = (ff & kNodeDefaultLeft) != 0u;
  bool is_missing = false;
  if (f64_isnan(x_bits)) {
    if (missing_type != 2u) {
      x_bits = uint2(0u, 0u);  // MissingType::None or Zero maps NaN to 0.0 (matching Tree::NumericalDecision)
    } else {
      is_missing = true;
    }
  }
  if (!is_missing && missing_type == 1u && f64_is_zero_thresh(x_bits, zt_lo, zt_hi)) {
    is_missing = true;
  }
  if (is_missing) {
    return def_left ? n.left : n.right;
  }
  const uint2 thr_bits = uint2(n.thr_lo, n.thr_hi);
  return f64_le(x_bits, thr_bits) ? n.left : n.right;
}

inline int pdp_categorical_next(PDPNodeMetal n, uint2 x_bits, device const uint* cat_bitsets) {
  if (f64_isnan(x_bits)) {
    return n.right;
  }
  const int cat = f64_to_int_for_cat(x_bits);
  if (cat < 0) return n.right;
  const uint word_idx = (uint)cat >> 5;
  if (word_idx >= n.aux_len) return n.right;
  const uint word = cat_bitsets[n.aux_offset + word_idx];
  return ((word >> ((uint)cat & 31u)) & 1u) != 0u ? n.left : n.right;
}

inline float pdp_apply_scalar_conv(float score, int conv_kind, float sig, float avg_div) {
  if (avg_div > 1.0f) score /= avg_div;
  if (conv_kind == kConvSigmoid) {
    return 1.0f / (1.0f + exp(-sig * score));
  } else if (conv_kind == kConvExp) {
    return exp(score);
  } else if (conv_kind == kConvRegSqrt) {
    return (score >= 0.0f) ? (score * score) : -(score * score);
  } else if (conv_kind == kConvSoftplus) {
    return max(score, 0.0f) + log(1.0f + exp(-abs(score)));
  }
  return score;
}

inline void pdp_apply_rowwise_conv(thread float* vals, int num_out, int conv_kind, float avg_div) {
  if (avg_div > 1.0f) {
    for (int k = 0; k < num_out; ++k) vals[k] /= avg_div;
  }
  if (conv_kind == kConvSoftmax) {
    float max_v = vals[0];
    for (int k = 1; k < num_out; ++k) max_v = max(max_v, vals[k]);
    float sum_exp = 0.0f;
    for (int k = 0; k < num_out; ++k) {
      vals[k] = exp(vals[k] - max_v);
      sum_exp += vals[k];
    }
    if (sum_exp > 0.0f) {
      for (int k = 0; k < num_out; ++k) vals[k] /= sum_exp;
    }
  } else if (conv_kind == kConvNormalize) {
    float sum_v = 0.0f;
    for (int k = 0; k < num_out; ++k) {
      vals[k] = max(vals[k], 0.0f);
      sum_v += vals[k];
    }
    if (sum_v > 0.0f) {
      for (int k = 0; k < num_out; ++k) vals[k] /= sum_v;
    } else if (num_out > 0) {
      const float unif = 1.0f / (float)num_out;
      for (int k = 0; k < num_out; ++k) vals[k] = unif;
    }
  }
}

// ============================================================================
// 1. Friedman Tree Recursion PDP Kernel (deterministic 128-thread TG reduction)
// ============================================================================
kernel void pdp_recursion_kernel(
    device const PDPNodeMetal* nodes [[buffer(0)]],
    device const float2* node_zero_frac_l [[buffer(1)]],
    device const float2* node_zero_frac_r [[buffer(2)]],
    device const int* tree_root [[buffer(3)]],
    device const float2* leaf_values [[buffer(4)]],
    device const uint* cat_bitsets [[buffer(5)]],
    device const int* target_features [[buffer(6)]],
    device const uint2* grid_values_u2 [[buffer(7)]],
    device float2* out_dd [[buffer(8)]],
    constant PDPRecParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  const int g = (int)tgid.x;
  const int out_k = (int)tgid.y;
  if (g >= p.num_grid_points || out_k >= p.num_out) return;

  int tf[kPDPMaxTargets];
  uint2 gp[kPDPMaxTargets];
  for (int t = 0; t < p.num_target_features; ++t) {
    tf[t] = target_features[t];
    gp[t] = grid_values_u2[(long)g * (long)p.num_target_features + (long)t];
  }

  const int iters_per_thread = (p.num_iteration + 127) / 128;
  const int i_begin = (int)tid * iters_per_thread;
  const int i_end = min(p.num_iteration, i_begin + iters_per_thread);

  float2 acc = float2(0.0f, 0.0f);
  int stk_node[kPDPMaxStack];
  float2 stk_w[kPDPMaxStack];

  for (int i = i_begin; i < i_end; ++i) {
    const int tree_idx = (p.vector_leaf != 0) ? i : (i * p.num_tree_per_iteration + out_k);
    const int root = tree_root[tree_idx];
    if (root < 0) {
      const int leaf = ~root;
      const float2 lv = (p.vector_leaf != 0)
                            ? leaf_values[(long)leaf * (long)p.leaf_dim + (long)out_k]
                            : leaf_values[leaf];
      acc = dd_add(acc, lv);
      continue;
    }

    int sp = 0;
    stk_node[sp] = root;
    stk_w[sp] = float2(1.0f, 0.0f);
    ++sp;
    while (sp > 0) {
      --sp;
      const int u = stk_node[sp];
      const float2 w = stk_w[sp];
      if (u < 0) {
        const int leaf = ~u;
        const float2 lv = (p.vector_leaf != 0)
                              ? leaf_values[(long)leaf * (long)p.leaf_dim + (long)out_k]
                              : leaf_values[leaf];
        acc = dd_add(acc, dd_mul(w, lv));
        continue;
      }
      const PDPNodeMetal n = nodes[u];
      const uint ff = n.feature_flags;
      const int feat = (int)(ff & kNodeFeatureMask);
      int matched = -1;
      for (int t = 0; t < p.num_target_features; ++t) {
        if (tf[t] == feat) {
          matched = t;
          break;
        }
      }
      if (matched >= 0) {
        const uint2 x_bits = gp[matched];
        const int child = (p.has_cat != 0 && (ff & kNodeCategorical) != 0u)
                              ? pdp_categorical_next(n, x_bits, cat_bitsets)
                              : pdp_numerical_next(n, x_bits, p.zero_thresh_lo, p.zero_thresh_hi);
        stk_node[sp] = child;
        stk_w[sp] = w;
        ++sp;
      } else {
        const float2 zf_r = node_zero_frac_r[u];
        const float2 zf_l = node_zero_frac_l[u];
        if (zf_r.x > 0.0f) {
          stk_node[sp] = n.right;
          stk_w[sp] = dd_mul(w, zf_r);
          ++sp;
        }
        if (zf_l.x > 0.0f) {
          stk_node[sp] = n.left;
          stk_w[sp] = dd_mul(w, zf_l);
          ++sp;
        }
      }
    }
  }

  threadgroup float2 s_partials[128];
  s_partials[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float2 total = float2(0.0f, 0.0f);
    for (int t = 0; t < 128; ++t) {
      total = dd_add(total, s_partials[t]);
    }
    out_dd[(long)g * (long)p.num_out + (long)out_k] = total;
  }
}

// ============================================================================
// 2. Brute-Force PDP Kernel (deterministic block partials; zero atomics)
// ============================================================================
kernel void pdp_brute_kernel(
    device const PDPNodeMetal* nodes [[buffer(0)]],
    device const int* tree_root [[buffer(1)]],
    device const float2* leaf_values [[buffer(2)]],
    device const uint* cat_bitsets [[buffer(3)]],
    device const int* oblique_feats [[buffer(4)]],
    device const float2* oblique_weights [[buffer(5)]],
    device const float2* oblique_imputes [[buffer(6)]],
    device const float* x_f32 [[buffer(7)]],
    device const uint2* x_f64 [[buffer(8)]],
    device const int* target_features [[buffer(9)]],
    device const uint2* grid_values_u2 [[buffer(10)]],
    device const float2* sample_weight [[buffer(11)]],
    device float2* out_partials [[buffer(12)]],
    constant PDPBruteParams& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  const int g_local = (int)tgid.x;
  const int blk_y = (int)tgid.y;
  if (g_local >= p.num_grid_points || blk_y >= p.blocks_y) return;
  const int g_global = p.grid_offset + g_local;

  int tf[kPDPMaxTargets];
  uint2 gp[kPDPMaxTargets];
  for (int t = 0; t < p.num_target_features; ++t) {
    tf[t] = target_features[t];
    gp[t] = grid_values_u2[(long)g_global * (long)p.num_target_features + (long)t];
  }

  const long row_step = (long)p.blocks_y * 256l;
  const long r_start = (long)blk_y * 256l + (long)tid;

  threadgroup float2 s_red[256];

  if (p.vector_leaf == 0 && p.num_out == 1) {
    float2 thread_sum = float2(0.0f, 0.0f);
    for (long r = r_start; r < p.num_row; r += row_step) {
      const float2 w_dd = (p.has_weight != 0) ? sample_weight[r] : float2(1.0f, 0.0f);
      if (w_dd.x == 0.0f && w_dd.y == 0.0f) continue;
      float2 score_dd = float2(0.0f, 0.0f);
      for (int i = 0; i < p.num_iteration; ++i) {
        int u = tree_root[i];
        while (u >= 0) {
          const PDPNodeMetal n = nodes[u];
          const uint ff = n.feature_flags;
          if (p.has_oblique != 0 && (ff & kNodeOblique) != 0u) {
            float2 dot_dd = float2(0.0f, 0.0f);
            for (uint k = 0u; k < n.aux_len; ++k) {
              const int feat = oblique_feats[n.aux_offset + k];
              uint2 xv = uint2(0u, 0u);
              bool hit = false;
              for (int t = 0; t < p.num_target_features; ++t) {
                if (tf[t] == feat) { xv = gp[t]; hit = true; break; }
              }
              if (!hit && feat < p.num_col) {
                const long idx = r * p.row_stride + (long)feat * p.col_stride;
                xv = (p.is_f64_input != 0) ? x_f64[idx] : f32_to_f64_bits(x_f32[idx]);
              }
              const float2 v_dd = f64_isnan(xv) ? oblique_imputes[n.aux_offset + k] : f64_bits_to_dd(xv);
              dot_dd = dd_add(dot_dd, dd_mul(oblique_weights[n.aux_offset + k], v_dd));
            }
            const float2 thr_dd = f64_bits_to_dd(uint2(n.thr_lo, n.thr_hi));
            u = dd_le(dot_dd, thr_dd) ? n.left : n.right;
          } else {
            const int feat = (int)(ff & kNodeFeatureMask);
            uint2 xv = uint2(0u, 0u);
            bool hit = false;
            for (int t = 0; t < p.num_target_features; ++t) {
              if (tf[t] == feat) { xv = gp[t]; hit = true; break; }
            }
            if (!hit && feat < p.num_col) {
              const long idx = r * p.row_stride + (long)feat * p.col_stride;
              xv = (p.is_f64_input != 0) ? x_f64[idx] : f32_to_f64_bits(x_f32[idx]);
            }
            u = (p.has_cat != 0 && (ff & kNodeCategorical) != 0u)
                    ? pdp_categorical_next(n, xv, cat_bitsets)
                    : pdp_numerical_next(n, xv, p.zero_thresh_lo, p.zero_thresh_hi);
          }
        }
        score_dd = dd_add(score_dd, leaf_values[~u]);
      }
      if (p.apply_convert != 0) {
        const float sc = pdp_apply_scalar_conv(score_dd.x + score_dd.y, p.conv_kind, p.conv_sigmoid, p.conv_avg_div);
        thread_sum = dd_add(thread_sum, dd_mul(w_dd, float2(sc, 0.0f)));
      } else {
        thread_sum = dd_add(thread_sum, dd_mul(w_dd, score_dd));
      }
    }
    s_red[tid] = thread_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1) {
      if (tid < off) s_red[tid] = dd_add(s_red[tid], s_red[tid + off]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      out_partials[(long)g_local * (long)p.blocks_y + (long)blk_y] = s_red[0];
    }
    return;
  }

  float2 thread_acc[kPDPMaxOutputs];
  for (int k = 0; k < p.num_out; ++k) thread_acc[k] = float2(0.0f, 0.0f);

  for (long r = r_start; r < p.num_row; r += row_step) {
    const float2 w_dd = (p.has_weight != 0) ? sample_weight[r] : float2(1.0f, 0.0f);
    if (w_dd.x == 0.0f && w_dd.y == 0.0f) continue;
    float2 vals_dd[kPDPMaxOutputs];
    for (int k = 0; k < p.num_out; ++k) vals_dd[k] = float2(0.0f, 0.0f);

    if (p.vector_leaf != 0) {
      for (int i = 0; i < p.num_iteration; ++i) {
        int u = tree_root[i];
        while (u >= 0) {
          const PDPNodeMetal n = nodes[u];
          const uint ff = n.feature_flags;
          const int feat = (int)(ff & kNodeFeatureMask);
          uint2 xv = uint2(0u, 0u);
          bool hit = false;
          for (int t = 0; t < p.num_target_features; ++t) {
            if (tf[t] == feat) { xv = gp[t]; hit = true; break; }
          }
          if (!hit && feat < p.num_col) {
            const long idx = r * p.row_stride + (long)feat * p.col_stride;
            xv = (p.is_f64_input != 0) ? x_f64[idx] : f32_to_f64_bits(x_f32[idx]);
          }
          u = (p.has_cat != 0 && (ff & kNodeCategorical) != 0u)
                  ? pdp_categorical_next(n, xv, cat_bitsets)
                  : pdp_numerical_next(n, xv, p.zero_thresh_lo, p.zero_thresh_hi);
        }
        const long lbase = (long)(~u) * (long)p.leaf_dim;
        for (int k = 0; k < p.num_out; ++k) {
          vals_dd[k] = dd_add(vals_dd[k], leaf_values[lbase + (long)k]);
        }
      }
    } else {
      for (int i = 0; i < p.num_iteration; ++i) {
        for (int k = 0; k < p.num_out; ++k) {
          int u = tree_root[i * p.num_tree_per_iteration + k];
          while (u >= 0) {
            const PDPNodeMetal n = nodes[u];
            const uint ff = n.feature_flags;
            if (p.has_oblique != 0 && (ff & kNodeOblique) != 0u) {
              float2 dot_dd = float2(0.0f, 0.0f);
              for (uint m = 0u; m < n.aux_len; ++m) {
                const int feat = oblique_feats[n.aux_offset + m];
                uint2 xv = uint2(0u, 0u);
                bool hit = false;
                for (int t = 0; t < p.num_target_features; ++t) {
                  if (tf[t] == feat) { xv = gp[t]; hit = true; break; }
                }
                if (!hit && feat < p.num_col) {
                  const long idx = r * p.row_stride + (long)feat * p.col_stride;
                  xv = (p.is_f64_input != 0) ? x_f64[idx] : f32_to_f64_bits(x_f32[idx]);
                }
                const float2 v_dd = f64_isnan(xv) ? oblique_imputes[n.aux_offset + m] : f64_bits_to_dd(xv);
                dot_dd = dd_add(dot_dd, dd_mul(oblique_weights[n.aux_offset + m], v_dd));
              }
              const float2 thr_dd = f64_bits_to_dd(uint2(n.thr_lo, n.thr_hi));
              u = dd_le(dot_dd, thr_dd) ? n.left : n.right;
            } else {
              const int feat = (int)(ff & kNodeFeatureMask);
              uint2 xv = uint2(0u, 0u);
              bool hit = false;
              for (int t = 0; t < p.num_target_features; ++t) {
                if (tf[t] == feat) { xv = gp[t]; hit = true; break; }
              }
              if (!hit && feat < p.num_col) {
                const long idx = r * p.row_stride + (long)feat * p.col_stride;
                xv = (p.is_f64_input != 0) ? x_f64[idx] : f32_to_f64_bits(x_f32[idx]);
              }
              u = (p.has_cat != 0 && (ff & kNodeCategorical) != 0u)
                      ? pdp_categorical_next(n, xv, cat_bitsets)
                      : pdp_numerical_next(n, xv, p.zero_thresh_lo, p.zero_thresh_hi);
            }
          }
          vals_dd[k] = dd_add(vals_dd[k], leaf_values[~u]);
        }
      }
    }

    if (p.apply_convert != 0) {
      float vals_f[kPDPMaxOutputs];
      for (int k = 0; k < p.num_out; ++k) vals_f[k] = vals_dd[k].x + vals_dd[k].y;
      if (p.rowwise_convert != 0) {
        pdp_apply_rowwise_conv(vals_f, p.num_out, p.conv_kind, p.conv_avg_div);
      } else {
        for (int k = 0; k < p.num_out; ++k) {
          vals_f[k] = pdp_apply_scalar_conv(vals_f[k], p.conv_kind, p.conv_sigmoid, p.conv_avg_div);
        }
      }
      for (int k = 0; k < p.num_out; ++k) {
        thread_acc[k] = dd_add(thread_acc[k], dd_mul(w_dd, float2(vals_f[k], 0.0f)));
      }
    } else {
      for (int k = 0; k < p.num_out; ++k) {
        thread_acc[k] = dd_add(thread_acc[k], dd_mul(w_dd, vals_dd[k]));
      }
    }
  }

  for (int k = 0; k < p.num_out; ++k) {
    s_red[tid] = thread_acc[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1) {
      if (tid < off) s_red[tid] = dd_add(s_red[tid], s_red[tid + off]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      out_partials[((long)g_local * (long)p.blocks_y + (long)blk_y) * (long)p.num_out + (long)k] = s_red[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
)MSL";

id<MTLBuffer> AllocShared(id<MTLDevice> dev, size_t bytes) {
  const size_t nbytes = std::max<size_t>(bytes, 16);
  id<MTLBuffer> buf = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
  if (buf == nil) {
    Log::Fatal("MetalPartialDependence: failed to allocate %zu bytes", nbytes);
  }
  return buf;
}

id<MTLComputePipelineState> GetPDPPSO(const char* name) {
  void* raw = metal::MetalContext::Instance().GetOrCreatePipeline(
      kPDPMetalLibKey, kPDPMetalMSL, name, metal::MetalMathMode::kSafe);
  if (raw == nullptr) {
    Log::Fatal("MetalPartialDependence: failed to compile pipeline '%s'", name);
  }
  return (__bridge id<MTLComputePipelineState>)raw;
}

}  // namespace

void MetalPartialDependence(const Boosting* boosting,
                            const Boosting::PredictRange& range,
                            const int32_t* target_features,
                            int32_t num_target_features,
                            const double* grid_values,
                            int32_t num_grid_points,
                            const void* data,
                            int data_type,
                            int64_t num_row,
                            int32_t num_col,
                            int64_t row_stride,
                            int64_t col_stride,
                            const double* sample_weight,
                            int method,
                            bool raw_score,
                            double* out) {
  const Boosting::TreeRangeView view = boosting->TreesInRange(range);
  const int num_output = view.num_output;
  const size_t out_elems = static_cast<size_t>(num_grid_points) * static_cast<size_t>(num_output);
  if (num_grid_points <= 0) return;
  if (range.num_iteration <= 0 || view.trees.empty()) {
    std::memset(out, 0, out_elems * sizeof(double));
    return;
  }

  const bool brute = (method == C_API_PDP_METHOD_BRUTE);

  // Recursion PDP is unsupported for sparse-oblique or linear trees on both CPU and GPU.
  if (!brute) {
    for (const Tree* t : view.trees) {
      if (t->num_oblique() > 0) {
        boosting->PartialDependenceRecursion(target_features, num_target_features, grid_values,
                                             num_grid_points, range, out);
        return;
      }
    }
  }

  const bool has_embed = (boosting->GetCatCTRPool() != nullptr ||
                          boosting->GetFeaturePool() != nullptr ||
                          boosting->GetObliquePool() != nullptr);

  Boosting::OutputConversion conv;
  conv.kind = Boosting::OutputConversion::kNone;
  if (brute && !raw_score) {
    conv = boosting->DescribeOutputConversion(range);
  } else {
    conv.average_divisor = boosting->DescribeOutputConversion(range).average_divisor;
  }

  const bool rowwise_conv = (brute && !raw_score && conv.is_rowwise());
  const bool unsupported_conv =
      (brute && !raw_score &&
       (conv.kind == Boosting::OutputConversion::kHostOnly ||
        conv.kind == Boosting::OutputConversion::kMeanVariance ||
        conv.kind == Boosting::OutputConversion::kSortQuantiles ||
        conv.kind == Boosting::OutputConversion::kDistributional ||
        (rowwise_conv && conv.kind != Boosting::OutputConversion::kSoftmax &&
         conv.kind != Boosting::OutputConversion::kNormalize)));

  auto fallback_cpu = [&](const char* reason) {
    Log::Warning("MetalPartialDependence: falling back to CPU (%s).", reason);
    if (brute) {
      boosting->PartialDependenceBrute(target_features, num_target_features, grid_values, num_grid_points,
                                       data, data_type, num_row, num_col, row_stride, col_stride,
                                       sample_weight, raw_score, range, out);
    } else {
      boosting->PartialDependenceRecursion(target_features, num_target_features, grid_values,
                                           num_grid_points, range, out);
    }
  };

  if (num_target_features > kPDPMaxTargets || (brute && num_output > kPDPMaxOutputs) ||
      boosting->IsLinear() || has_embed ||
      (brute && data_type != C_API_DTYPE_FLOAT32 && data_type != C_API_DTYPE_FLOAT64) ||
      unsupported_conv) {
    fallback_cpu("unsupported model, output width, or conversion");
    return;
  }

  // Validate and normalize sample weights in double before narrowing to double-double (prevents 1e40/1e-50 overflow/underflow).
  double total_weight = 0.0;
  std::vector<Float2Host> sw_dd;
  if (brute) {
    if (num_row <= 0) {
      std::memset(out, 0, out_elems * sizeof(double));
      return;
    }
    if (sample_weight != nullptr) {
      double max_w = 0.0;
      for (int64_t r = 0; r < num_row; ++r) {
        const double w = sample_weight[r];
        if (!std::isfinite(w) || w < 0.0) {
          Log::Fatal("Partial dependence: sample_weight must be finite and non-negative.");
        }
        if (w > max_w) max_w = w;
      }
      if (!(max_w > 0.0)) {
        Log::Fatal("Partial dependence: sum of sample_weight must be positive.");
      }
      // Scale by max_w first so even 1e300 or 1e-300 weights sum cleanly without overflow/underflow.
      const double inv_max_w = 1.0 / max_w;
      double scaled_sum = 0.0;
      for (int64_t r = 0; r < num_row; ++r) {
        scaled_sum += sample_weight[r] * inv_max_w;
      }
      if (!(scaled_sum > 0.0)) {
        Log::Fatal("Partial dependence: sum of sample_weight must be positive.");
      }
      sw_dd.resize(static_cast<size_t>(num_row));
      const double inv_scaled_sum = 1.0 / scaled_sum;
      for (int64_t r = 0; r < num_row; ++r) {
        sw_dd[static_cast<size_t>(r)] = DoubleToDD((sample_weight[r] * inv_max_w) * inv_scaled_sum);
      }
      total_weight = 1.0;
    } else {
      total_weight = static_cast<double>(num_row);
    }
  }

  // Pack the requested tree range into compact Metal buffers.
  const int leaf_dim = (view.trees.empty()) ? 1 : TreeDevicePacker::LeafDim(*view.trees[0]);
  const bool is_vec = (leaf_dim > 1);
  std::vector<PDPNodeMetal> nodes;
  std::vector<Float2Host> zero_frac_l;
  std::vector<Float2Host> zero_frac_r;
  std::vector<int32_t> tree_root;
  std::vector<Float2Host> leaf_values;
  std::vector<uint32_t> cat_bitsets;
  std::vector<int32_t> oblique_feats;
  std::vector<Float2Host> oblique_weights;
  std::vector<Float2Host> oblique_imputes;

  tree_root.reserve(view.trees.size());
  bool has_cat = false;
  bool has_oblique = false;
  int max_depth_seen = 0;

  for (const Tree* tp : view.trees) {
    const Tree& t = *tp;
    const int nl = TreeDevicePacker::NumLeaves(t);
    const int ni = std::max(0, nl - 1);
    const int32_t node_base = static_cast<int32_t>(nodes.size());
    const int32_t leaf_base = static_cast<int32_t>(leaf_values.size() / static_cast<size_t>(leaf_dim));

    for (int l = 0; l < nl; ++l) {
      for (int d = 0; d < leaf_dim; ++d) {
        leaf_values.push_back(DoubleToDD(TreeDevicePacker::LeafValue(t, l, d)));
      }
    }

    if (nl <= 1) {
      tree_root.push_back(~leaf_base);
      continue;
    }
    tree_root.push_back(node_base);

    // Traverse from root 0 to compute true max depth (supports non-topological node numbering).
    if (!brute) {
      const auto& lc_vec = TreeDevicePacker::LeftChild(t);
      const auto& rc_vec = TreeDevicePacker::RightChild(t);
      std::vector<std::pair<int, int>> dfs;
      dfs.reserve(64);
      dfs.push_back({0, 0});
      while (!dfs.empty()) {
        const auto cur = dfs.back();
        dfs.pop_back();
        const int u = cur.first;
        const int d = cur.second;
        if (d > max_depth_seen) max_depth_seen = d;
        if (max_depth_seen >= 62) {
          fallback_cpu("tree depth >= 62 exceeds recursion stack");
          return;
        }
        if (lc_vec[u] >= 0 && lc_vec[u] < ni) dfs.push_back({lc_vec[u], d + 1});
        if (rc_vec[u] >= 0 && rc_vec[u] < ni) dfs.push_back({rc_vec[u], d + 1});
      }
    }

    const auto& sfeat = TreeDevicePacker::SplitFeature(t);
    const auto& thr = TreeDevicePacker::Threshold(t);
    const auto& dtype = TreeDevicePacker::DecisionType(t);
    const auto& lchild = TreeDevicePacker::LeftChild(t);
    const auto& rchild = TreeDevicePacker::RightChild(t);
    const auto& cat_b = TreeDevicePacker::CatBoundaries(t);
    const auto& cat_t = TreeDevicePacker::CatThreshold(t);

    // Tree::RebuildObliqueNodeMap stores oblique_node_idx_[node] = oblique_index directly.
    const bool tree_has_oblique = (TreeDevicePacker::NumOblique(t) > 0);
    const std::vector<int>* ob_node_idx_ptr = nullptr;
    if (tree_has_oblique) {
      has_oblique = true;
      ob_node_idx_ptr = &TreeDevicePacker::ObliqueNodeIdx(t);
    }

    for (int u = 0; u < ni; ++u) {
      PDPNodeMetal node{};
      const Uint2Host tb = DoubleToU2(thr[u]);
      node.thr_lo = tb.x;
      node.thr_hi = tb.y;
      const int8_t dt = dtype[u];
      const bool is_cat = Tree::GetDecisionType(dt, 1);  // kCategoricalMask = 1
      const bool def_left = Tree::GetDecisionType(dt, 2);  // kDefaultLeftMask = 2
      const uint32_t mtype = static_cast<uint32_t>(Tree::GetMissingType(dt)) & 3u;
      uint32_t ff = (static_cast<uint32_t>(sfeat[u]) & kNodeFeatureMask) | (mtype << kNodeMissingShift);
      if (def_left) ff |= kNodeDefaultLeft;
      if (is_cat) {
        has_cat = true;
        ff |= kNodeCategorical;
        const int cat_idx = static_cast<int>(thr[u]);
        const int b0 = cat_b[cat_idx];
        const int b1 = cat_b[cat_idx + 1];
        node.aux_offset = static_cast<uint32_t>(cat_bitsets.size());
        node.aux_len = static_cast<uint32_t>(b1 - b0);
        for (int k = b0; k < b1; ++k) {
          cat_bitsets.push_back(cat_t[k]);
        }
      } else if (ob_node_idx_ptr != nullptr && u < static_cast<int>(ob_node_idx_ptr->size()) &&
                 (*ob_node_idx_ptr)[static_cast<size_t>(u)] >= 0) {
        ff |= kNodeOblique;
        const int oi = (*ob_node_idx_ptr)[static_cast<size_t>(u)];
        const auto& ob_b = TreeDevicePacker::ObliqueBoundaries(t);
        const auto& ob_f = TreeDevicePacker::ObliqueFeatures(t);
        const auto& ob_w = TreeDevicePacker::ObliqueWeights(t);
        const auto& ob_imp = TreeDevicePacker::ObliqueImputes(t);
        const int b0 = ob_b[oi];
        const int b1 = ob_b[oi + 1];
        node.aux_offset = static_cast<uint32_t>(oblique_feats.size());
        node.aux_len = static_cast<uint32_t>(b1 - b0);
        for (int k = b0; k < b1; ++k) {
          oblique_feats.push_back(ob_f[k]);
          oblique_weights.push_back(DoubleToDD(ob_w[k]));
          oblique_imputes.push_back(DoubleToDD(ob_imp[k]));
        }
      }
      node.feature_flags = ff;
      node.left = (lchild[u] >= 0) ? (node_base + lchild[u]) : (~(leaf_base + (~lchild[u])));
      node.right = (rchild[u] >= 0) ? (node_base + rchild[u]) : (~(leaf_base + (~rchild[u])));
      nodes.push_back(node);

      if (!brute) {
        const int ic = TreeDevicePacker::NodeCount(t, u);
        const int lc = (lchild[u] >= 0) ? TreeDevicePacker::NodeCount(t, lchild[u])
                                       : TreeDevicePacker::LeafCount(t, ~lchild[u]);
        const int rc = (rchild[u] >= 0) ? TreeDevicePacker::NodeCount(t, rchild[u])
                                       : TreeDevicePacker::LeafCount(t, ~rchild[u]);
        const double denom = static_cast<double>(ic);
        const double lf = denom > 0.0 ? (static_cast<double>(lc) / denom) : 0.0;
        const double rf = denom > 0.0 ? (static_cast<double>(rc) / denom) : 0.0;
        zero_frac_l.push_back(DoubleToDD(lf));
        zero_frac_r.push_back(DoubleToDD(rf));
      }
    }
  }

  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    fallback_cpu("Metal device unavailable");
    return;
  }

  std::vector<Uint2Host> grid_u2(static_cast<size_t>(num_grid_points) * static_cast<size_t>(num_target_features));
  for (size_t i = 0; i < grid_u2.size(); ++i) {
    grid_u2[i] = DoubleToU2(grid_values[i]);
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    id<MTLBuffer> buf_nodes = AllocShared(dev, nodes.size() * sizeof(PDPNodeMetal));
    if (!nodes.empty()) std::memcpy(buf_nodes.contents, nodes.data(), nodes.size() * sizeof(PDPNodeMetal));
    id<MTLBuffer> buf_roots = AllocShared(dev, tree_root.size() * sizeof(int32_t));
    std::memcpy(buf_roots.contents, tree_root.data(), tree_root.size() * sizeof(int32_t));
    id<MTLBuffer> buf_leaves = AllocShared(dev, leaf_values.size() * sizeof(Float2Host));
    std::memcpy(buf_leaves.contents, leaf_values.data(), leaf_values.size() * sizeof(Float2Host));
    id<MTLBuffer> buf_cat = AllocShared(dev, cat_bitsets.size() * sizeof(uint32_t));
    if (!cat_bitsets.empty()) std::memcpy(buf_cat.contents, cat_bitsets.data(), cat_bitsets.size() * sizeof(uint32_t));
    id<MTLBuffer> buf_tf = AllocShared(dev, static_cast<size_t>(num_target_features) * sizeof(int32_t));
    std::memcpy(buf_tf.contents, target_features, static_cast<size_t>(num_target_features) * sizeof(int32_t));
    id<MTLBuffer> buf_grid = AllocShared(dev, grid_u2.size() * sizeof(Uint2Host));
    std::memcpy(buf_grid.contents, grid_u2.data(), grid_u2.size() * sizeof(Uint2Host));

    if (!brute) {
      id<MTLBuffer> buf_zfl = AllocShared(dev, zero_frac_l.size() * sizeof(Float2Host));
      if (!zero_frac_l.empty()) {
        std::memcpy(buf_zfl.contents, zero_frac_l.data(), zero_frac_l.size() * sizeof(Float2Host));
      }
      id<MTLBuffer> buf_zfr = AllocShared(dev, zero_frac_r.size() * sizeof(Float2Host));
      if (!zero_frac_r.empty()) {
        std::memcpy(buf_zfr.contents, zero_frac_r.data(), zero_frac_r.size() * sizeof(Float2Host));
      }
      id<MTLBuffer> buf_out = AllocShared(dev, out_elems * sizeof(Float2Host));

      const double avg_div = (conv.average_divisor > 1.0) ? conv.average_divisor : 1.0;
      const Float2Host avg_dd = DoubleToDD(avg_div);
      const Uint2Host zt_bits = DoubleToU2(static_cast<double>(kZeroThreshold));
      PDPRecParams rp{
          range.num_iteration, view.num_tree_per_iteration, leaf_dim,
          num_target_features, num_grid_points, num_output,
          is_vec ? 1 : 0, has_cat ? 1 : 0, avg_dd.x, avg_dd.y, zt_bits.x, zt_bits.y};

      id<MTLComputePipelineState> pso = GetPDPPSO("pdp_recursion_kernel");
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:buf_nodes offset:0 atIndex:0];
      [enc setBuffer:buf_zfl offset:0 atIndex:1];
      [enc setBuffer:buf_zfr offset:0 atIndex:2];
      [enc setBuffer:buf_roots offset:0 atIndex:3];
      [enc setBuffer:buf_leaves offset:0 atIndex:4];
      [enc setBuffer:buf_cat offset:0 atIndex:5];
      [enc setBuffer:buf_tf offset:0 atIndex:6];
      [enc setBuffer:buf_grid offset:0 atIndex:7];
      [enc setBuffer:buf_out offset:0 atIndex:8];
      [enc setBytes:&rp length:sizeof(rp) atIndex:9];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_grid_points),
                                            static_cast<NSUInteger>(num_output), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] != MTLCommandBufferStatusCompleted) {
        fallback_cpu("Metal recursion command buffer failed");
        return;
      }
      const Float2Host* res = reinterpret_cast<const Float2Host*>(buf_out.contents);
      for (size_t i = 0; i < out_elems; ++i) {
        double v = static_cast<double>(res[i].x) + static_cast<double>(res[i].y);
        if (avg_div > 1.0) v /= avg_div;
        out[i] = v;
      }
    } else {
      id<MTLBuffer> buf_ob_f = AllocShared(dev, oblique_feats.size() * sizeof(int32_t));
      id<MTLBuffer> buf_ob_w = AllocShared(dev, oblique_weights.size() * sizeof(Float2Host));
      id<MTLBuffer> buf_ob_i = AllocShared(dev, oblique_imputes.size() * sizeof(Float2Host));
      if (!oblique_feats.empty()) {
        std::memcpy(buf_ob_f.contents, oblique_feats.data(), oblique_feats.size() * sizeof(int32_t));
        std::memcpy(buf_ob_w.contents, oblique_weights.data(), oblique_weights.size() * sizeof(Float2Host));
        std::memcpy(buf_ob_i.contents, oblique_imputes.data(), oblique_imputes.size() * sizeof(Float2Host));
      }

      const bool is_f64 = (data_type == C_API_DTYPE_FLOAT64);
      const size_t x_elems = static_cast<size_t>(num_row) * static_cast<size_t>(num_col);
      const size_t x_bytes = x_elems * (is_f64 ? sizeof(double) : sizeof(float));
      if (x_bytes > ctx.MaxBufferLength()) {
        fallback_cpu("background matrix exceeds Metal maxBufferLength");
        return;
      }
      id<MTLBuffer> buf_x = AllocShared(dev, x_bytes);
      if (x_bytes > 0) {
        std::memcpy(buf_x.contents, data, x_bytes);
      }
      id<MTLBuffer> buf_sw = AllocShared(dev, sw_dd.size() * sizeof(Float2Host));
      if (!sw_dd.empty()) {
        std::memcpy(buf_sw.contents, sw_dd.data(), sw_dd.size() * sizeof(Float2Host));
      }

      const int32_t blocks_y = static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>((num_row + 255) / 256, 256)));
      // Bound both partial buffer memory (<= 64 MiB) and per-CB compute work (<= 32M row-tree-grid ops).
      const size_t bytes_per_grid = static_cast<size_t>(blocks_y) * static_cast<size_t>(num_output) * sizeof(Float2Host);
      const int32_t max_g_by_mem = static_cast<int32_t>(
          std::max<size_t>(1, (size_t{64} << 20) / std::max<size_t>(1, bytes_per_grid)));
      const int64_t work_per_grid =
          std::max<int64_t>(1, num_row) * std::max<int64_t>(1, range.num_iteration);
      const int32_t max_g_by_work = static_cast<int32_t>(
          std::max<int64_t>(1, 32000000LL / work_per_grid));
      const int32_t g_batch = std::min<int32_t>(num_grid_points, std::min<int32_t>(max_g_by_mem, max_g_by_work));

      const size_t partial_elems = static_cast<size_t>(g_batch) * static_cast<size_t>(blocks_y) *
                                   static_cast<size_t>(num_output);
      id<MTLBuffer> buf_partials = AllocShared(dev, partial_elems * sizeof(Float2Host));

      const bool apply_conv = !raw_score && (conv.kind != Boosting::OutputConversion::kNone || conv.average_divisor > 1.0);
      int conv_kind_code = 0;
      switch (conv.kind) {
        case Boosting::OutputConversion::kSigmoid: conv_kind_code = 1; break;
        case Boosting::OutputConversion::kExp: conv_kind_code = 2; break;
        case Boosting::OutputConversion::kRegSqrt: conv_kind_code = 3; break;
        case Boosting::OutputConversion::kSoftplus: conv_kind_code = 4; break;
        case Boosting::OutputConversion::kSoftmax: conv_kind_code = 5; break;
        case Boosting::OutputConversion::kNormalize: conv_kind_code = 6; break;
        default: conv_kind_code = 0; break;
      }

      const Uint2Host zt_bits = DoubleToU2(static_cast<double>(kZeroThreshold));
      id<MTLComputePipelineState> pso = GetPDPPSO("pdp_brute_kernel");
      // Raw RF margins are NOT divided by average_divisor (matching GBDT::PartialDependenceBrute);
      // transformed RF predictions already apply conv.average_divisor inside the kernel.
      const double inv_w = 1.0 / total_weight;

      for (int32_t g0 = 0; g0 < num_grid_points; g0 += g_batch) {
        const int32_t g_cur = std::min<int32_t>(g_batch, num_grid_points - g0);
        PDPBruteParams bp{
            range.num_iteration, view.num_tree_per_iteration, leaf_dim,
            num_target_features, g_cur, g0, num_output,
            is_vec ? 1 : 0, has_cat ? 1 : 0, has_oblique ? 1 : 0,
            is_f64 ? 1 : 0, (sample_weight != nullptr) ? 1 : 0,
            apply_conv ? 1 : 0, rowwise_conv ? 1 : 0, conv_kind_code,
            static_cast<float>(conv.param), static_cast<float>(conv.average_divisor),
            zt_bits.x, zt_bits.y, 0,
            num_row, num_col, blocks_y, row_stride, col_stride};

        @autoreleasepool {
          id<MTLCommandBuffer> cb = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso];
          [enc setBuffer:buf_nodes offset:0 atIndex:0];
          [enc setBuffer:buf_roots offset:0 atIndex:1];
          [enc setBuffer:buf_leaves offset:0 atIndex:2];
          [enc setBuffer:buf_cat offset:0 atIndex:3];
          [enc setBuffer:buf_ob_f offset:0 atIndex:4];
          [enc setBuffer:buf_ob_w offset:0 atIndex:5];
          [enc setBuffer:buf_ob_i offset:0 atIndex:6];
          [enc setBuffer:buf_x offset:0 atIndex:7];
          [enc setBuffer:buf_x offset:0 atIndex:8];
          [enc setBuffer:buf_tf offset:0 atIndex:9];
          [enc setBuffer:buf_grid offset:0 atIndex:10];
          [enc setBuffer:buf_sw offset:0 atIndex:11];
          [enc setBuffer:buf_partials offset:0 atIndex:12];
          [enc setBytes:&bp length:sizeof(bp) atIndex:13];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(g_cur),
                                                static_cast<NSUInteger>(blocks_y), 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          if ([cb status] != MTLCommandBufferStatusCompleted) {
            fallback_cpu("Metal brute command buffer failed");
            return;
          }
        }

        const Float2Host* parts = reinterpret_cast<const Float2Host*>(buf_partials.contents);
        for (int32_t gl = 0; gl < g_cur; ++gl) {
          const int32_t g_out = g0 + gl;
          for (int k = 0; k < num_output; ++k) {
            double sum = 0.0;
            for (int b = 0; b < blocks_y; ++b) {
              const size_t idx = (static_cast<size_t>(gl) * static_cast<size_t>(blocks_y) + static_cast<size_t>(b)) *
                                 static_cast<size_t>(num_output) + static_cast<size_t>(k);
              sum += static_cast<double>(parts[idx].x) + static_cast<double>(parts[idx].y);
            }
            out[static_cast<size_t>(g_out) * static_cast<size_t>(num_output) + static_cast<size_t>(k)] = sum * inv_w;
          }
        }
      }
    }
  }
}

}  // namespace Falcata

#endif  // USE_METAL
