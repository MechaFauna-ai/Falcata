/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_METAL

#include "metal_ensemble_aggregate.hpp"

#include <Falcata/utils/log.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unistd.h>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../ensemble_aggregate.hpp"

namespace Falcata {

namespace {

struct alignas(8) AggDD {
  float x;
  float y;
};
static_assert(sizeof(AggDD) == 8, "AggDD must match MSL float2");

inline AggDD DoubleToAggDD(double v) {
  const float hi = static_cast<float>(v);
  const float lo = static_cast<float>(v - static_cast<double>(hi));
  return AggDD{hi, lo};
}

struct alignas(16) MetalEnsembleAggParams {
  uint64_t nrow;
  uint32_t num_members;
  uint32_t agg_mode;
  uint32_t apply_sig;
  uint32_t pad0;
  AggDD sig0;
};
static_assert(sizeof(MetalEnsembleAggParams) == 32, "MetalEnsembleAggParams must be 32 bytes");

static const char* const kEnsembleAggMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

typedef float2 dd;

inline dd dd_from_f(float a) { return dd(a, 0.0f); }

inline dd dd_two_sum(float a, float b) {
  float s = a + b;
  float bb = s - a;
  float e = (a - (s - bb)) + (b - bb);
  return dd(s, e);
}

inline dd dd_quick_two_sum(float a, float b) {
  float s = a + b;
  float e = b - (s - a);
  return dd(s, e);
}

inline dd dd_add(dd a, dd b) {
  if (isnan(a.x) || isnan(b.x) || isinf(a.x) || isinf(b.x)) {
    return dd(a.x + b.x, 0.0f);
  }
  dd s = dd_two_sum(a.x, b.x);
  float t = a.y + b.y;
  s.y += t;
  return dd_quick_two_sum(s.x, s.y);
}

inline dd dd_sub(dd a, dd b) { return dd_add(a, dd(-b.x, -b.y)); }

inline dd dd_two_prod(float a, float b) {
  float p = a * b;
  float e = fma(a, b, -p);
  return dd(p, e);
}

inline dd dd_mul(dd a, dd b) {
  if (isnan(a.x) || isnan(b.x) || isinf(a.x) || isinf(b.x)) {
    return dd(a.x * b.x, 0.0f);
  }
  dd p = dd_two_prod(a.x, b.x);
  p.y += fma(a.x, b.y, a.y * b.x);
  return dd_quick_two_sum(p.x, p.y);
}

inline dd dd_div(dd a, dd b) {
  float q1 = a.x / b.x;
  dd r = dd_sub(a, dd_mul(dd_from_f(q1), b));
  float q2 = r.x / b.x;
  r = dd_sub(r, dd_mul(dd_from_f(q2), b));
  float q3 = r.x / b.x;
  dd s = dd_quick_two_sum(q1, q2);
  return dd_add(s, dd_from_f(q3));
}

inline dd dd_ldexp(dd a, int shift) {
  return dd(ldexp(a.x, shift), ldexp(a.y, shift));
}

// Convert IEEE-754 float64 bits into double-double (float2).
inline dd fp64_bits_to_dd(ulong bits) {
  uint sign = uint(bits >> 63);
  int exp = int((bits >> 52) & 0x7FFUL);
  ulong frac = bits & 0xFFFFFFFFFFFFFUL;
  if (exp == 0) {
    return dd(0.0f, 0.0f);
  }
  if (exp == 0x7FF) {
    uint fbits = (sign << 31) | 0x7F800000u | (frac != 0UL ? 0x00400000u : 0u);
    return dd(as_type<float>(fbits), 0.0f);
  }
  int e = exp - 1023;
  if (e < -105) {
    return dd(0.0f, 0.0f);
  }
  if (e > 120) {
    uint fbits = (sign << 31) | 0x7F800000u;
    return dd(as_type<float>(fbits), 0.0f);
  }
  ulong mant = (1UL << 52) | frac;
  // Split 53-bit mantissa into top 24 bits, next 24 bits, bottom 5 bits (exact in float).
  uint top24 = uint(mant >> 29);
  uint mid24 = uint((mant >> 5) & 0xFFFFFFUL);
  uint bot5 = uint(mant & 31ULL);
  dd r = dd_add(dd_from_f(ldexp(float(top24), e - 23)),
                dd_from_f(ldexp(float(mid24), e - 47)));
  if (bot5 != 0u) {
    r = dd_add(r, dd_from_f(ldexp(float(bot5), e - 52)));
  }
  return (sign != 0u) ? dd(-r.x, -r.y) : r;
}

// Convert double-double (float2) into IEEE-754 float64 bits (preserving NaN/Inf/0).
inline ulong dd_to_fp64_bits(dd v) {
  if (isnan(v.x)) return 0x7FF8000000000000UL;
  if (isinf(v.x)) return (v.x < 0.0f) ? 0xFFF0000000000000UL : 0x7FF0000000000000UL;
  if (v.x == 0.0f && v.y == 0.0f) return 0UL;
  v = dd_quick_two_sum(v.x, v.y);
  if (v.x == 0.0f) return 0UL;
  ulong sign = (v.x < 0.0f) ? (1UL << 63) : 0UL;
  dd av = (v.x < 0.0f) ? dd(-v.x, -v.y) : v;
  int e = 0;
  float mx = frexp(av.x, e);  // av.x = mx * 2^e, mx in [0.5, 1)
  // Normalize mantissa to [1, 2) accounting for both hi and lo components.
  float m_hi = mx * 2.0f;
  float m_lo = ldexp(av.y, 1 - e);
  dd m = dd_quick_two_sum(m_hi, m_lo);
  int exp2 = e - 1;
  if (m.x > 2.0f || (m.x == 2.0f && m.y >= 0.0f)) {
    m = dd_ldexp(m, -1);
    exp2 += 1;
  } else if (m.x < 1.0f || (m.x == 1.0f && m.y < 0.0f)) {
    m = dd_ldexp(m, 1);
    exp2 -= 1;
  }
  int biased = exp2 + 1023;
  if (biased <= 0) return sign;
  if (biased >= 0x7FF) return sign | (0x7FFUL << 52);
  // Extract 52 fractional bits from (m - 1) * 2^52.
  dd frac_dd = dd_sub(m, dd_from_f(1.0f));
  dd scaled = dd_ldexp(frac_dd, 52);
  // Split scaled into integer ulong (up to 2^52).
  float rx = floor(scaled.x);
  float rem = (scaled.x - rx) + scaled.y;
  long frac_i = long(rx) + long(rint(rem));
  if (frac_i < 0L) {
    frac_i = 0L;
  } else if (frac_i >= (1L << 52)) {
    frac_i = 0L;
    biased += 1;
    if (biased >= 0x7FF) return sign | (0x7FFUL << 52);
  }
  return sign | (ulong(biased) << 52) | ulong(frac_i);
}

inline dd dd_exp_nonpos(dd x) {
  if (x.x < -88.0f) return dd(0.0f, 0.0f);
  const float inv_ln2 = 1.4426950408889634f;
  const dd ln2 = dd(0.693147182464599609375f, -1.904654299957768e-09f);
  float kf = rint(x.x * inv_ln2);
  int k = int(kf);
  dd r = dd_sub(x, dd_mul(dd_from_f(kf), ln2));
  // Exact double-double reciprocal factorials 1/n! for full 48-bit accuracy.
  const dd inv3  = dd(0.1666666716337204f, -4.967053879300753e-09f);   // 1/6
  const dd inv4  = dd(0.0416666679084301f, -1.2417634698251883e-09f);  // 1/24
  const dd inv5  = dd(0.008333333767950535f, -4.346172017254079e-10f); // 1/120
  const dd inv6  = dd(0.0013888889225199819f, -3.363109293933725e-11f);// 1/720
  const dd inv7  = dd(0.00019841270113829523f, -2.725596678930417e-12f);// 1/5040
  const dd inv8  = dd(2.4801587642286904e-05f, -3.406995848663021e-13f);// 1/40320
  dd acc = dd_from_f(1.0f / 39916800.0f);
  acc = dd_add(dd_mul(acc, r), dd_from_f(1.0f / 3628800.0f));
  acc = dd_add(dd_mul(acc, r), dd_from_f(1.0f / 362880.0f));
  acc = dd_add(dd_mul(acc, r), inv8);
  acc = dd_add(dd_mul(acc, r), inv7);
  acc = dd_add(dd_mul(acc, r), inv6);
  acc = dd_add(dd_mul(acc, r), inv5);
  acc = dd_add(dd_mul(acc, r), inv4);
  acc = dd_add(dd_mul(acc, r), inv3);
  acc = dd_add(dd_mul(acc, r), dd_from_f(0.5f));
  acc = dd_add(dd_mul(acc, r), dd_from_f(1.0f));
  acc = dd_add(dd_mul(acc, r), dd_from_f(1.0f));
  return dd_ldexp(acc, k);
}

inline dd dd_sigmoid(dd x) {
  if (isnan(x.x)) return x;
  if (isinf(x.x)) return (x.x > 0.0f) ? dd(1.0f, 0.0f) : dd(0.0f, 0.0f);
  if (x.x >= 0.0f) {
    if (x.x > 40.0f) return dd(1.0f, 0.0f);
    dd e = dd_exp_nonpos(dd(-x.x, -x.y));
    return dd_div(dd_from_f(1.0f), dd_add(dd_from_f(1.0f), e));
  }
  if (x.x < -88.0f) return dd(0.0f, 0.0f);
  dd e = dd_exp_nonpos(x);
  return dd_div(e, dd_add(dd_from_f(1.0f), e));
}

struct MetalEnsembleAggParams {
  ulong nrow;
  uint num_members;
  uint agg_mode;
  uint apply_sig;
  uint lanes_per_row;
  dd sig0;
};

inline dd dd_sigmoid_scaled(dd sig, dd v) {
  if (!isfinite(sig.x) || !isfinite(v.x)) return dd(NAN, 0.0f);
  if (fabs(sig.x) > 0.0f && fabs(v.x) > 1e6f && fabs(sig.x) >= 1e-4f) {
    return ((sig.x > 0.0f) == (v.x > 0.0f)) ? dd(1.0f, 0.0f) : dd(0.0f, 0.0f);
  }
  return dd_sigmoid(dd_mul(sig, v));
}

// Coalesced SIMD-parallel row reduction: lanes_per_row (power of 2 in [1..32]) contiguous lanes per row.
kernel void ensemble_agg_rows_f64(
    device const ulong* raw_margins [[buffer(0)]],
    device const dd* weights [[buffer(1)]],
    device const dd* deltas [[buffer(2)]],
    device const dd* sigmoids [[buffer(3)]],
    device const dd* scales [[buffer(4)]],
    device ulong* out [[buffer(5)]],
    constant MetalEnsembleAggParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
  const uint lpr = p.lanes_per_row;
  const ulong row = ulong(gid) / ulong(lpr);
  if (row >= p.nrow) return;
  const uint sub_lane = gid & (lpr - 1u);
  const uint K = p.num_members;
  device const ulong* rptr = raw_margins + row * ulong(K);

  dd acc = dd(0.0f, 0.0f);
  if (p.agg_mode == 0u) {
    for (uint k = sub_lane; k < K; k += lpr) {
      dd m = fp64_bits_to_dd(rptr[k]);
      dd v = dd_add(dd_mul(m, scales[k]), deltas[k]);
      acc = dd_add(acc, dd_mul(v, weights[k]));
    }
  } else {
    for (uint k = sub_lane; k < K; k += lpr) {
      dd m = fp64_bits_to_dd(rptr[k]);
      dd v = dd_add(dd_mul(m, scales[k]), deltas[k]);
      dd val = (p.apply_sig != 0u) ? dd_sigmoid_scaled(sigmoids[k], v) : v;
      acc = dd_add(acc, dd_mul(val, weights[k]));
    }
  }

  for (uint off = lpr >> 1; off > 0u; off >>= 1) {
    float ox = simd_shuffle_down(acc.x, off);
    float oy = simd_shuffle_down(acc.y, off);
    acc = dd_add(acc, dd(ox, oy));
  }

  if (sub_lane == 0u) {
    dd res = (p.agg_mode == 0u && p.apply_sig != 0u) ? dd_sigmoid_scaled(p.sig0, acc) : acc;
    out[row] = dd_to_fp64_bits(res);
  }
}

kernel void ensemble_agg_members_f64(
    device const ulong* raw_margins [[buffer(0)]],
    device const dd* deltas [[buffer(1)]],
    device const dd* sigmoids [[buffer(2)]],
    device const dd* scales [[buffer(3)]],
    device ulong* out [[buffer(4)]],
    constant MetalEnsembleAggParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  ulong total = p.nrow * ulong(p.num_members);
  ulong idx = ulong(gid);
  if (idx >= total) return;
  uint k = uint(idx % ulong(p.num_members));
  dd m = fp64_bits_to_dd(raw_margins[idx]);
  dd v = dd_add(dd_mul(m, scales[k]), deltas[k]);
  dd res = (p.apply_sig != 0u) ? dd_sigmoid_scaled(sigmoids[k], v) : v;
  out[idx] = dd_to_fp64_bits(res);
}
)MSL";

inline bool IsSafeForDD(double v) {
  if (!std::isfinite(v)) return false;
  const double av = std::fabs(v);
  return av == 0.0 || (av >= 1e-12 && av <= 1e12);
}

id<MTLBuffer> TryWrapExactPageAlignedNoCopy(id<MTLDevice> dev, void* ptr, size_t bytes) {
  const size_t page_size = static_cast<size_t>(getpagesize());
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  if ((addr & (page_size - 1)) != 0) {
    return nil;
  }
  const size_t aligned_len = ((bytes + page_size - 1) / page_size) * page_size;
  return [dev newBufferWithBytesNoCopy:ptr
                                length:aligned_len
                               options:MTLResourceStorageModeShared
                           deallocator:nil];
}

}  // namespace

bool EnsembleAggregatePredictionsMetal(const double* raw_margins,
                                       int64_t nrow,
                                       int32_t num_members,
                                       int agg_mode,
                                       int is_binary,
                                       int raw_score,
                                       const double* weights,
                                       const double* prior_deltas,
                                       const double* sigmoids,
                                       const double* member_scales,
                                       double* out) {
  if (nrow <= 0 || num_members <= 0 || raw_margins == nullptr || out == nullptr) {
    return false;
  }
  if (agg_mode != kEnsembleAggMarginMean && agg_mode != kEnsembleAggProbMean &&
      agg_mode != kEnsembleAggMembers) {
    return false;
  }
  const int64_t total_elems = nrow * static_cast<int64_t>(num_members);
  // Only offload to Metal GPU when work amortizes CB dispatch over 18-core OpenMP CPU.
  const bool has_sig_per_member =
      (agg_mode == kEnsembleAggProbMean && is_binary != 0) ||
      (agg_mode == kEnsembleAggMembers && is_binary != 0 && raw_score == 0);
  const int64_t min_elems = has_sig_per_member ? 131072LL : 1048576LL;
  if (total_elems < min_elems || nrow > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  if (agg_mode == kEnsembleAggMembers && total_elems > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }

  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    return false;
  }

  const int32_t K = num_members;
  std::vector<AggDD> w_dd(static_cast<size_t>(K), DoubleToAggDD(1.0 / static_cast<double>(K)));
  std::vector<AggDD> d_dd(static_cast<size_t>(K), AggDD{0.0f, 0.0f});
  std::vector<AggDD> s_dd(static_cast<size_t>(K), AggDD{1.0f, 0.0f});
  std::vector<AggDD> sc_dd(static_cast<size_t>(K), AggDD{1.0f, 0.0f});
  for (int32_t k = 0; k < K; ++k) {
    if (weights != nullptr) {
      if (!IsSafeForDD(weights[k])) return false;
      w_dd[static_cast<size_t>(k)] = DoubleToAggDD(weights[k]);
    }
    if (prior_deltas != nullptr) {
      if (!IsSafeForDD(prior_deltas[k])) return false;
      d_dd[static_cast<size_t>(k)] = DoubleToAggDD(prior_deltas[k]);
    }
    if (sigmoids != nullptr) {
      if (!IsSafeForDD(sigmoids[k])) return false;
      s_dd[static_cast<size_t>(k)] = DoubleToAggDD(sigmoids[k]);
    }
    if (member_scales != nullptr) {
      if (!IsSafeForDD(member_scales[k])) return false;
      sc_dd[static_cast<size_t>(k)] = DoubleToAggDD(member_scales[k]);
    }
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    const size_t raw_bytes = static_cast<size_t>(total_elems) * sizeof(double);
    const size_t out_elems = (agg_mode == kEnsembleAggMembers) ? static_cast<size_t>(total_elems)
                                                               : static_cast<size_t>(nrow);
    const size_t out_bytes = out_elems * sizeof(double);
    const size_t max_buf = ctx.MaxBufferLength();
    if (max_buf > 0 && (raw_bytes > max_buf || out_bytes > max_buf)) {
      return false;
    }

    id<MTLBuffer> raw_buf = TryWrapExactPageAlignedNoCopy(dev, const_cast<double*>(raw_margins), raw_bytes);
    if (raw_buf == nil) {
      raw_buf = [dev newBufferWithBytes:raw_margins length:raw_bytes options:MTLResourceStorageModeShared];
    }
    if (raw_buf == nil) return false;

    const size_t page_size = static_cast<size_t>(getpagesize());
    bool out_is_nocopy = false;
    id<MTLBuffer> out_buf = nil;
    if ((reinterpret_cast<uintptr_t>(out) & (page_size - 1)) == 0 && (out_bytes & (page_size - 1)) == 0) {
      out_buf = [dev newBufferWithBytesNoCopy:out
                                       length:out_bytes
                                      options:MTLResourceStorageModeShared
                                  deallocator:nil];
      out_is_nocopy = (out_buf != nil);
    }
    if (out_buf == nil) {
      out_buf = [dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
      out_is_nocopy = false;
    }
    if (out_buf == nil) return false;
    const size_t raw_off = 0;
    const size_t out_off = 0;

    const size_t param_bytes = static_cast<size_t>(K) * sizeof(AggDD);
    id<MTLBuffer> w_buf = [dev newBufferWithBytes:w_dd.data() length:param_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> d_buf = [dev newBufferWithBytes:d_dd.data() length:param_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_buf = [dev newBufferWithBytes:s_dd.data() length:param_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> sc_buf = [dev newBufferWithBytes:sc_dd.data() length:param_bytes options:MTLResourceStorageModeShared];
    if (w_buf == nil || d_buf == nil || s_buf == nil || sc_buf == nil) return false;

    const std::string lib_key = "ensemble_agg_metal_v2";
    const char* fn_name = (agg_mode == kEnsembleAggMembers) ? "ensemble_agg_members_f64" : "ensemble_agg_rows_f64";
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline(lib_key, kEnsembleAggMetalShaderSource, fn_name);

    uint32_t lpr = 1u;
    while (lpr < 32u && lpr < static_cast<uint32_t>(K)) {
      lpr <<= 1;
    }
    if (agg_mode != kEnsembleAggMembers &&
        static_cast<uint64_t>(nrow) * static_cast<uint64_t>(lpr) >
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      lpr = 1u;
    }

    MetalEnsembleAggParams kp{};
    kp.nrow = static_cast<uint64_t>(nrow);
    kp.num_members = static_cast<uint32_t>(K);
    kp.agg_mode = static_cast<uint32_t>(agg_mode);
    const bool apply_sig = (agg_mode == kEnsembleAggProbMean)
                               ? (is_binary != 0)
                               : (is_binary != 0 && raw_score == 0);
    kp.apply_sig = apply_sig ? 1u : 0u;
    kp.pad0 = lpr;
    kp.sig0 = s_dd[0];

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    if (agg_mode == kEnsembleAggMembers) {
      [enc setBuffer:raw_buf offset:raw_off atIndex:0];
      [enc setBuffer:d_buf offset:0 atIndex:1];
      [enc setBuffer:s_buf offset:0 atIndex:2];
      [enc setBuffer:sc_buf offset:0 atIndex:3];
      [enc setBuffer:out_buf offset:out_off atIndex:4];
      [enc setBytes:&kp length:sizeof(kp) atIndex:5];
      const NSUInteger tg = 256;
      const NSUInteger n_threads = static_cast<NSUInteger>(total_elems);
      [enc dispatchThreadgroups:MTLSizeMake((n_threads + tg - 1) / tg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else {
      [enc setBuffer:raw_buf offset:raw_off atIndex:0];
      [enc setBuffer:w_buf offset:0 atIndex:1];
      [enc setBuffer:d_buf offset:0 atIndex:2];
      [enc setBuffer:s_buf offset:0 atIndex:3];
      [enc setBuffer:sc_buf offset:0 atIndex:4];
      [enc setBuffer:out_buf offset:out_off atIndex:5];
      [enc setBytes:&kp length:sizeof(kp) atIndex:6];
      const NSUInteger tg = 256;
      const NSUInteger n_threads = static_cast<NSUInteger>(nrow) * static_cast<NSUInteger>(lpr);
      [enc dispatchThreadgroups:MTLSizeMake((n_threads + tg - 1) / tg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      return false;
    }
    if (!out_is_nocopy) {
      std::memcpy(out, [out_buf contents], out_bytes);
    }
    return true;
  }
}

}  // namespace Falcata

#endif  // USE_METAL
