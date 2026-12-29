/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 *
 * Apple Silicon Metal GPU backend for FLC_BuildRowMult.
 * Stateless Philox4x32-10 sampling matching CPU and CUDA (exact parity for all
 * policies except normal-approximation stochastic ROS with target multiplier > 21,
 * which uses the same Philox stream subject to single-precision transcendental rounding).
 */
#ifdef USE_METAL

#include "metal_row_mult.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "../../metal/metal_context.hpp"

namespace Falcata {
namespace {

constexpr const char* kRowMultMetalLibKey = "falcata_row_mult_metal_v1";

struct RowMultParamsMetal {
  uint32_t num_data;
  uint32_t policy;
  uint32_t seed;
  uint32_t stream_id;
  uint32_t holdout_fold;
  uint32_t pos_is_minority;
  uint32_t stochastic;
  uint32_t base_m;
  float param_f;
  float frac_m;
  float extra_lambda;
  float exp_neg_lambda;
};
static_assert(sizeof(RowMultParamsMetal) == 48, "RowMultParamsMetal layout mismatch");

static const char* kRowMultMetalMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct RowMultParamsMetal {
  uint num_data;
  uint policy;
  uint seed;
  uint stream_id;
  uint holdout_fold;
  uint pos_is_minority;
  uint stochastic;
  uint base_m;
  float param_f;
  float frac_m;
  float extra_lambda;
  float exp_neg_lambda;
};

inline uint4 philox_round(uint4 ctr, uint k0, uint k1) {
  ulong p0 = ulong(0xD2511F53u) * ulong(ctr.x);
  ulong p1 = ulong(0xCD9E8D57u) * ulong(ctr.z);
  uint hi0 = uint(p0 >> 32);
  uint lo0 = uint(p0);
  uint hi1 = uint(p1 >> 32);
  uint lo1 = uint(p1);
  return uint4(hi1 ^ ctr.y ^ k0, lo1, hi0 ^ ctr.w ^ k1, lo0);
}

inline uint4 philox10(uint4 ctr, uint k0, uint k1) {
  for (int r = 0; r < 10; ++r) {
    ctr = philox_round(ctr, k0, k1);
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return ctr;
}

inline float uniform_u32(uint x) {
  return float(x >> 8) * 5.9604644775390625e-08f;
}

inline uchar poisson1(uint seed, uint stream_id, uint row) {
  const float kExpNeg1 = 0.36787944117144233f;
  float prod = 1.0f;
  uint k = 0u;
  for (uint round = 0u; round < 64u; ++round) {
    uint4 r = philox10(uint4(row, stream_id, round, 0xB00757A9u), seed, 0x9E3779B9u);
    uint words[4] = {r.x, r.y, r.z, r.w};
    for (int j = 0; j < 4; ++j) {
      float u = uniform_u32(words[j]);
      prod *= (u > 1e-7f) ? u : 1e-7f;
      if (prod <= kExpNeg1) {
        return uchar(k > 255u ? 255u : k);
      }
      ++k;
      if (k >= 255u) return uchar(255u);
    }
  }
  return uchar(k > 255u ? 255u : k);
}

inline uchar poisson_lambda(float lambda, float exp_neg_lambda, uint seed, uint stream_id, uint row) {
  if (lambda <= 0.0f) return uchar(0u);
  if (lambda <= 20.0f) {
    float prod = 1.0f;
    uint k = 0u;
    for (uint round = 0u; round < 64u; ++round) {
      uint4 r = philox10(uint4(row, stream_id, round, 0xA05A0501u), seed, 0x9E3779B9u);
      uint words[4] = {r.x, r.y, r.z, r.w};
      for (int j = 0; j < 4; ++j) {
        float u = uniform_u32(words[j]);
        prod *= (u > 1e-7f) ? u : 1e-7f;
        if (prod <= exp_neg_lambda) {
          return uchar(k > 255u ? 255u : k);
        }
        ++k;
        if (k >= 255u) return uchar(255u);
      }
    }
    return uchar(k > 255u ? 255u : k);
  }
  uint4 r = philox10(uint4(row, stream_id, 0u, 0xA05A0502u), seed, 0x9E3779B9u);
  float u1 = max(uniform_u32(r.x), 1e-7f);
  float u2 = uniform_u32(r.y);
  float z = sqrt(-2.0f * log(u1)) * cos(6.2831853071795864769f * u2);
  float val = floor(lambda + sqrt(lambda) * z + 0.5f);
  if (val <= 0.0f) return uchar(0u);
  if (val >= 255.0f) return uchar(255u);
  return uchar(val);
}

kernel void build_row_mult_kernel(
    const device float* labels [[buffer(0)]],
    const device uchar* fold_ids [[buffer(1)]],
    device uchar* out_mult [[buffer(2)]],
    constant RowMultParamsMetal& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= p.num_data) return;
  if (p.policy == 0u) {
    out_mult[gid] = uchar(1u);
  } else if (p.policy == 1u) {
    // Distinct domain tag (0x53554253u, "SUBS") matching CPU/CUDA so Subsample stays independent of iter-0 bagging.
    uint4 r = philox10(uint4(gid, p.stream_id, 0u, 0x53554253u), p.seed, 0x9E3779B9u);
    out_mult[gid] = (uniform_u32(r.x) < p.param_f) ? uchar(1u) : uchar(0u);
  } else if (p.policy == 2u) {
    out_mult[gid] = poisson1(p.seed, p.stream_id, gid);
  } else if (p.policy == 3u) {
    out_mult[gid] = (uint(fold_ids[gid]) == p.holdout_fold) ? uchar(0u) : uchar(1u);
  } else if (p.policy == 4u) {
    bool is_pos = (labels[gid] > 0.5f);
    if (is_pos == (p.pos_is_minority != 0u)) {
      out_mult[gid] = uchar(1u);
    } else {
      uint4 r = philox10(uint4(gid, p.stream_id, 0u, 0x52555301u), p.seed, 0x9E3779B9u);
      out_mult[gid] = (uniform_u32(r.x) < p.param_f) ? uchar(1u) : uchar(0u);
    }
  } else if (p.policy == 5u) {
    bool is_pos = (labels[gid] > 0.5f);
    if (is_pos != (p.pos_is_minority != 0u)) {
      out_mult[gid] = uchar(1u);
    } else if (p.stochastic != 0u) {
      uchar extra = poisson_lambda(p.extra_lambda, p.exp_neg_lambda, p.seed, p.stream_id, gid);
      uint m = 1u + uint(extra);
      out_mult[gid] = uchar(m > 255u ? 255u : m);
    } else {
      uint m = p.base_m;
      if (p.frac_m > 0.0f) {
        uint4 r = philox10(uint4(gid, p.stream_id, 0u, 0x524F5301u), p.seed, 0x9E3779B9u);
        if (uniform_u32(r.x) < p.frac_m) ++m;
      }
      out_mult[gid] = uchar(m > 255u ? 255u : (m < 1u ? 1u : m));
    }
  }
}
)MSL";

}  // namespace

void BuildRowMultMetal(RowMultPolicy policy,
                       int32_t num_data,
                       const label_t* labels,
                       const uint8_t* fold_ids,
                       uint8_t holdout_fold,
                       double param,
                       bool stochastic,
                       uint32_t seed,
                       uint32_t stream_id,
                       uint8_t* out_row_mult) {
  if (num_data <= 0) return;
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("FLC_BuildRowMult requested device='metal', but no usable Metal GPU device was found.");
  }
  id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
  id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
  id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
      kRowMultMetalLibKey, kRowMultMetalMSL, "build_row_mult_kernel", metal::MetalMathMode::kSafe);
  if (dev == nil || queue == nil || pso == nil) {
    Log::Fatal("FLC_BuildRowMult: failed to initialize Metal compute pipeline.");
  }

  RowMultParamsMetal p{};
  p.num_data = static_cast<uint32_t>(num_data);
  p.policy = static_cast<uint32_t>(policy);
  p.seed = seed;
  p.stream_id = stream_id;
  p.holdout_fold = static_cast<uint32_t>(holdout_fold);
  p.stochastic = stochastic ? 1u : 0u;

  bool need_labels = false;
  bool need_folds = false;

  switch (policy) {
    case RowMultPolicy::kAll:
      break;
    case RowMultPolicy::kSubsample:
      if (!(param > 0.0 && param <= 1.0)) {
        Log::Fatal("Subsample fraction must be in (0, 1], got %g", param);
      }
      p.param_f = static_cast<float>(param);
      break;
    case RowMultPolicy::kBootstrap:
      break;
    case RowMultPolicy::kFoldMask:
      CHECK_NOTNULL(fold_ids);
      need_folds = true;
      break;
    case RowMultPolicy::kBalancedRUS:
    case RowMultPolicy::kBalancedROS: {
      CHECK_NOTNULL(labels);
      if (!(param > 0.0)) {
        Log::Fatal("BalancedRUS/ROS ratio must be > 0, got %g", param);
      }
      data_size_t n_pos = 0;
      data_size_t n_neg = 0;
      CountBinaryLabelsCPU(labels, num_data, &n_pos, &n_neg);
      if (n_pos == 0 || n_neg == 0) {
        p.policy = static_cast<uint32_t>(RowMultPolicy::kAll);
      } else {
        need_labels = true;
        const bool pos_is_minority = (n_pos <= n_neg);
        const double n_min = static_cast<double>(pos_is_minority ? n_pos : n_neg);
        const double n_maj = static_cast<double>(pos_is_minority ? n_neg : n_pos);
        p.pos_is_minority = pos_is_minority ? 1u : 0u;
        if (policy == RowMultPolicy::kBalancedRUS) {
          p.param_f = static_cast<float>(std::min(1.0, (n_min / param) / n_maj));
        } else {
          const double target_mult = std::min(255.0, std::max(1.0, (n_maj * param) / n_min));
          p.base_m = static_cast<uint32_t>(std::floor(target_mult));
          p.frac_m = static_cast<float>(target_mult - static_cast<double>(p.base_m));
          p.extra_lambda = static_cast<float>(std::max(0.0, target_mult - 1.0));
          p.exp_neg_lambda = static_cast<float>(std::exp(-static_cast<double>(p.extra_lambda)));
        }
      }
      break;
    }
    default:
      Log::Fatal("Unknown RowMultPolicy %d", static_cast<int>(policy));
  }

  const size_t n = static_cast<size_t>(num_data);
  const size_t need_bytes = std::max<size_t>(n, need_labels ? n * sizeof(float) : 16);
  if (need_bytes > static_cast<size_t>(dev.maxBufferLength)) {
    Log::Fatal("FLC_BuildRowMult Metal: buffer size (%zu bytes) exceeds maxBufferLength (%llu).",
               need_bytes, static_cast<unsigned long long>(dev.maxBufferLength));
  }

  @autoreleasepool {
    id<MTLBuffer> buf_dummy = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_labels = need_labels
        ? [dev newBufferWithBytes:labels length:n * sizeof(float) options:MTLResourceStorageModeShared]
        : buf_dummy;
    id<MTLBuffer> buf_folds = need_folds
        ? [dev newBufferWithBytes:fold_ids length:n options:MTLResourceStorageModeShared]
        : buf_dummy;
    id<MTLBuffer> buf_out = [dev newBufferWithLength:std::max<size_t>(16, n) options:MTLResourceStorageModeShared];
    if (buf_dummy == nil || buf_labels == nil || buf_folds == nil || buf_out == nil) {
      Log::Fatal("FLC_BuildRowMult Metal: failed to allocate shared Metal buffers.");
    }

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:buf_labels offset:0 atIndex:0];
    [enc setBuffer:buf_folds offset:0 atIndex:1];
    [enc setBuffer:buf_out offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    const NSUInteger tg = 256;
    [enc dispatchThreadgroups:MTLSizeMake((n + tg - 1) / tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      NSError* err = cb.error;
      Log::Fatal("FLC_BuildRowMult Metal: kernel failed (status=%ld, err=%s).",
                 static_cast<long>(cb.status),
                 err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    std::memcpy(out_row_mult, buf_out.contents, n);
  }
}

}  // namespace Falcata

#endif  // USE_METAL
