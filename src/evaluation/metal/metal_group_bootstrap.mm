/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../group_bootstrap.hpp"

namespace Falcata {
namespace group_bootstrap {
namespace {

constexpr const char* kGroupBootstrapLibKey = "falcata_group_bootstrap_metal_v1";
constexpr int kBlockSize = 256;
constexpr int kDrawsPerBlock = kBlockSize * 64;
// Bound each command buffer to <= 16,384 threadgroups (~268M draws) to avoid macOS GPU watchdog timeouts.
constexpr int64_t kMaxBlocksPerCB = 16384;
constexpr int32_t kCpuPrefetchBatch = 64;

#if defined(__GNUC__) || defined(__clang__)
#define FLC_METAL_BOOTSTRAP_PREFETCH(p) __builtin_prefetch(p)
#else
#define FLC_METAL_BOOTSTRAP_PREFETCH(p)
#endif

struct DDHost {
  float hi;
  float lo;
};

inline DDHost DoubleToDD(double v) {
  const float hi = static_cast<float>(v);
  const float lo = static_cast<float>(v - static_cast<double>(hi));
  return {hi, lo};
}

inline double DDToDouble(DDHost d) {
  return static_cast<double>(d.hi) + static_cast<double>(d.lo);
}

inline bool IsSafePositiveWeightDD(double w) {
  if (w == 0.0) return true;
  if (!std::isfinite(w)) return false;
  return w >= 1e-30 && w <= 1e15;
}

inline bool IsSafeFiniteBoundDD(double v, double max_abs) {
  return std::isfinite(v) && std::fabs(v) <= max_abs;
}

inline bool IsSafeNonNegMomentDD(double v) {
  if (v == 0.0) return true;
  if (!std::isfinite(v)) return false;
  // Prevent tiny positive within-group variance (< 1e-35) from underflowing to 0.0f
  // and falsely triggering the exact constant-column check.
  return v >= 1e-35 && v <= 1e25;
}

struct ErrorGroupDD {
  DDHost w;
  DDHost a;
  DDHost b;
};

struct MomentGroupDD {
  DDHost w;
  DDHost y;
  DDHost a;
  DDHost b;
  DDHost yy;
  DDHost aa;
  DDHost bb;
  DDHost ya;
  DDHost yb;
};

struct CentersDD {
  DDHost y;
  DDHost a;
  DDHost b;
};

struct SumDrawsParams {
  int32_t num_groups;
  int32_t parts_per_replicate;
  uint32_t num_blocks;
  uint32_t pad0;
  uint64_t seed;
};

struct SumPartsParams {
  int32_t num_sums;
  int32_t parts_per_replicate;
  int64_t num_outputs;
};

static_assert(sizeof(DDHost) == 8, "DDHost must match MSL float2");
static_assert(sizeof(ErrorGroupDD) == 24, "ErrorGroupDD layout mismatch");
static_assert(sizeof(MomentGroupDD) == 72, "MomentGroupDD layout mismatch");
static_assert(sizeof(CentersDD) == 24, "CentersDD layout mismatch");

static const char* const kGroupBootstrapMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

typedef float2 dd;

inline dd dd_quick_two_sum(float a, float b) {
  float s = a + b;
  float e = b - (s - a);
  return dd(s, e);
}

inline dd dd_two_sum(float a, float b) {
  float s = a + b;
  float bb = s - a;
  float e = (a - (s - bb)) + (b - bb);
  return dd(s, e);
}

inline dd dd_two_prod(float a, float b) {
  float p = a * b;
  float e = fma(a, b, -p);
  return dd(p, e);
}

inline dd dd_add(dd a, dd b) {
  dd s = dd_two_sum(a.x, b.x);
  dd t = dd_two_sum(a.y, b.y);
  s.y += t.x;
  s = dd_quick_two_sum(s.x, s.y);
  s.y += t.y;
  return dd_quick_two_sum(s.x, s.y);
}

inline dd dd_sub(dd a, dd b) {
  return dd_add(a, dd(-b.x, -b.y));
}

inline dd dd_mul(dd a, dd b) {
  dd p = dd_two_prod(a.x, b.x);
  p.y += fma(a.x, b.y, a.y * b.x);
  return dd_quick_two_sum(p.x, p.y);
}

inline dd dd_simd_reduce(dd v) {
  for (ushort off = 16u; off > 0u; off >>= 1) {
    float ox = simd_shuffle_down(v.x, off);
    float oy = simd_shuffle_down(v.y, off);
    v = dd_add(v, dd(ox, oy));
  }
  return v;
}

inline ulong gb_mix(ulong x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9UL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebUL;
  return x ^ (x >> 31);
}

inline ulong gb_replicate_key(ulong seed, int replicate) {
  return gb_mix(gb_mix(seed + 0x9e3779b97f4a7c15UL) +
                0xd1342543de82ef95UL * (ulong(uint(replicate)) + 1UL));
}

inline int gb_draw_group(ulong replicate_key, int i, int num_groups) {
  ulong hash = gb_mix(replicate_key + 0x9e3779b97f4a7c15UL * (ulong(uint(i)) + 1UL));
  return int(mulhi(hash, ulong(uint(num_groups))));
}

struct ErrorGroupDD {
  dd w;
  dd a;
  dd b;
};

struct MomentGroupDD {
  dd w;
  dd y;
  dd a;
  dd b;
  dd yy;
  dd aa;
  dd bb;
  dd ya;
  dd yb;
};

struct CentersDD {
  dd y;
  dd a;
  dd b;
};

struct SumDrawsParams {
  int num_groups;
  int parts_per_replicate;
  uint num_blocks;
  uint pad0;
  ulong seed;
};

struct SumPartsParams {
  int num_sums;
  int parts_per_replicate;
  long num_outputs;
};

kernel void sum_error_draws_kernel(
    device const ErrorGroupDD* groups [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device dd* part_sums [[buffer(2)]],
    constant SumDrawsParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (tgid >= p.num_blocks) return;
  constexpr uint kBlock = 256u;
  constexpr long kDrawsPerBlock = 256L * 64L;
  threadgroup dd shared[3][8];

  uint k = tgid / uint(p.parts_per_replicate);
  long begin = long(tgid % uint(p.parts_per_replicate)) * kDrawsPerBlock;
  long end = min(begin + kDrawsPerBlock, long(p.num_groups));
  ulong key = gb_replicate_key(p.seed, ids[k]);

  dd s0 = dd(0.0f, 0.0f);
  dd s1 = dd(0.0f, 0.0f);
  dd s2 = dd(0.0f, 0.0f);
  for (long i = begin + long(tid); i < end; i += long(kBlock)) {
    ErrorGroupDD g = groups[gb_draw_group(key, int(i), p.num_groups)];
    s0 = dd_add(s0, g.w);
    s1 = dd_add(s1, g.a);
    s2 = dd_add(s2, g.b);
  }
  s0 = dd_simd_reduce(s0);
  s1 = dd_simd_reduce(s1);
  s2 = dd_simd_reduce(s2);
  if (lane == 0u) {
    shared[0][sg] = s0;
    shared[1][sg] = s1;
    shared[2][sg] = s2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 3u) {
    dd acc = dd(0.0f, 0.0f);
    for (uint g = 0u; g < 8u; ++g) {
      acc = dd_add(acc, shared[tid][g]);
    }
    part_sums[ulong(tgid) * 3UL + ulong(tid)] = acc;
  }
}

kernel void sum_moment_draws_kernel(
    device const MomentGroupDD* groups [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const CentersDD* centers [[buffer(2)]],
    device dd* part_sums [[buffer(3)]],
    constant SumDrawsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (tgid >= p.num_blocks) return;
  constexpr uint kBlock = 256u;
  constexpr long kDrawsPerBlock = 256L * 64L;
  threadgroup dd shared[9][8];

  uint k = tgid / uint(p.parts_per_replicate);
  long begin = long(tgid % uint(p.parts_per_replicate)) * kDrawsPerBlock;
  long end = min(begin + kDrawsPerBlock, long(p.num_groups));
  ulong key = gb_replicate_key(p.seed, ids[k]);
  CentersDD c = centers[k];

  dd s[9];
  for (int m = 0; m < 9; ++m) s[m] = dd(0.0f, 0.0f);

  for (long i = begin + long(tid); i < end; i += long(kBlock)) {
    MomentGroupDD g = groups[gb_draw_group(key, int(i), p.num_groups)];
    dd dy = dd_sub(g.y, c.y);
    dd da = dd_sub(g.a, c.a);
    dd db = dd_sub(g.b, c.b);
    dd wy = dd_mul(g.w, dy);
    dd wa = dd_mul(g.w, da);
    dd wb = dd_mul(g.w, db);
    s[0] = dd_add(s[0], g.w);
    s[1] = dd_add(s[1], wy);
    s[2] = dd_add(s[2], wa);
    s[3] = dd_add(s[3], wb);
    s[4] = dd_add(s[4], dd_add(g.yy, dd_mul(wy, dy)));
    s[5] = dd_add(s[5], dd_add(g.aa, dd_mul(wa, da)));
    s[6] = dd_add(s[6], dd_add(g.bb, dd_mul(wb, db)));
    s[7] = dd_add(s[7], dd_add(g.ya, dd_mul(wy, da)));
    s[8] = dd_add(s[8], dd_add(g.yb, dd_mul(wy, db)));
  }
  for (int m = 0; m < 9; ++m) {
    dd v = dd_simd_reduce(s[m]);
    if (lane == 0u) {
      shared[m][sg] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 9u) {
    dd acc = dd(0.0f, 0.0f);
    for (uint g = 0u; g < 8u; ++g) {
      acc = dd_add(acc, shared[tid][g]);
    }
    part_sums[ulong(tgid) * 9UL + ulong(tid)] = acc;
  }
}

kernel void sum_parts_kernel(
    device const dd* part_sums [[buffer(0)]],
    device dd* out [[buffer(1)]],
    constant SumPartsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  long index = long(gid);
  if (index >= p.num_outputs) return;
  long replicate = index / long(p.num_sums);
  long which = index % long(p.num_sums);
  dd sum = dd(0.0f, 0.0f);
  for (long part = 0; part < long(p.parts_per_replicate); ++part) {
    sum = dd_add(sum, part_sums[(replicate * long(p.parts_per_replicate) + part) * long(p.num_sums) + which]);
  }
  out[index] = sum;
}
)METAL";

inline bool ConvertGroupsInPlace(const std::vector<ErrorGroup>& src, ErrorGroupDD* dst) {
  for (size_t i = 0; i < src.size(); ++i) {
    if (!IsSafePositiveWeightDD(src[i].w) || !IsSafeFiniteBoundDD(src[i].a, 1e25) ||
        !IsSafeFiniteBoundDD(src[i].b, 1e25)) {
      return false;
    }
    dst[i] = {DoubleToDD(src[i].w), DoubleToDD(src[i].a), DoubleToDD(src[i].b)};
  }
  return true;
}

inline bool ConvertGroupsInPlace(const std::vector<MomentGroup>& src, MomentGroupDD* dst) {
  for (size_t i = 0; i < src.size(); ++i) {
    const auto& g = src[i];
    if (!IsSafePositiveWeightDD(g.w) || !IsSafeFiniteBoundDD(g.y, 1e15) ||
        !IsSafeFiniteBoundDD(g.a, 1e15) || !IsSafeFiniteBoundDD(g.b, 1e15) ||
        !IsSafeNonNegMomentDD(g.yy) || !IsSafeNonNegMomentDD(g.aa) || !IsSafeNonNegMomentDD(g.bb) ||
        !IsSafeFiniteBoundDD(g.ya, 1e25) || !IsSafeFiniteBoundDD(g.yb, 1e25)) {
      return false;
    }
    dst[i] = {DoubleToDD(g.w),  DoubleToDD(g.y),  DoubleToDD(g.a),
              DoubleToDD(g.b),  DoubleToDD(g.yy), DoubleToDD(g.aa),
              DoubleToDD(g.bb), DoubleToDD(g.ya), DoubleToDD(g.yb)};
  }
  return true;
}

inline bool NeedsFP64Refinement(const ErrorGroup&, const double* s) {
  return !std::isfinite(s[0]) || !std::isfinite(s[1]) || !std::isfinite(s[2]) ||
         s[0] < 1e-23 || s[1] < 1e-23 || s[2] < 1e-23;
}

inline bool NeedsFP64Refinement(const MomentGroup&, const double* s) {
  for (int m = 0; m < MomentGroup::kNumSums; ++m) {
    if (!std::isfinite(s[m])) return true;
  }
  return s[kW] < 1e-23 || s[kYY] < 1e-23 || s[kAA] < 1e-23 || s[kBB] < 1e-23;
}

template <typename GROUP>
struct GroupDDType;
template <>
struct GroupDDType<ErrorGroup> {
  using type = ErrorGroupDD;
  static constexpr const char* kKernelName = "sum_error_draws_kernel";
};
template <>
struct GroupDDType<MomentGroup> {
  using type = MomentGroupDD;
  static constexpr const char* kKernelName = "sum_moment_draws_kernel";
};

template <typename GROUP>
class DrawSummerMetal : public DrawSummer<GROUP> {
 public:
  DrawSummerMetal(const std::vector<GROUP>& groups, uint64_t seed, int threads, bool explicit_metal)
      : groups_host_(groups),
        num_groups_(static_cast<int32_t>(groups.size())),
        seed_(seed),
        threads_(threads),
        explicit_metal_(explicit_metal) {
    auto& ctx = metal::MetalContext::Instance();
    if (!ctx.IsAvailable()) {
      Log::Fatal("Paired group bootstrap requested device='metal', but no Metal GPU is available.");
    }
    @autoreleasepool {
      device_ = (__bridge id<MTLDevice>)ctx.device();
      queue_ = (__bridge id<MTLCommandQueue>)ctx.command_queue();
      pso_draws_ = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
          kGroupBootstrapLibKey, kGroupBootstrapMetalSource, GroupDDType<GROUP>::kKernelName,
          metal::MetalMathMode::kSafe);
      pso_parts_ = (__bridge id<MTLComputePipelineState>)ctx.GetOrCreatePipeline(
          kGroupBootstrapLibKey, kGroupBootstrapMetalSource, "sum_parts_kernel",
          metal::MetalMathMode::kSafe);
      if (device_ == nil || queue_ == nil || pso_draws_ == nil || pso_parts_ == nil) {
        Log::Fatal("Paired group bootstrap: failed to initialize Metal compute pipelines.");
      }

      using DDGroup = typename GroupDDType<GROUP>::type;
      const size_t max_buf = static_cast<size_t>([device_ maxBufferLength]);
      const size_t working_set = static_cast<size_t>([device_ recommendedMaxWorkingSetSize]);
      const size_t mem_budget = (working_set > 0) ? std::min(max_buf, working_set / 2) : max_buf;
      const size_t bytes = groups.size() * sizeof(DDGroup);
      if (bytes == 0 || bytes > mem_budget) {
        WarnFallbackOnce("group summary buffer exceeds Metal device memory budget");
        dd_safe_ = false;
        return;
      }
      // Allocate shared Metal buffer directly and convert in-place (zero staging vector).
      groups_buf_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (groups_buf_ == nil) {
        WarnFallbackOnce("failed to allocate Metal shared group buffer");
        dd_safe_ = false;
        return;
      }
      auto* dst = static_cast<DDGroup*>([groups_buf_ contents]);
      dd_safe_ = ConvertGroupsInPlace(groups, dst);
      if (!dd_safe_) {
        groups_buf_ = nil;
        WarnFallbackOnce("group values exceed float32 double-double dynamic range");
      }
    }
  }

  void Sum(const std::vector<int32_t>& ids, const std::vector<Centers>& centers, double* sums) override {
    if (ids.empty()) return;
    const int pass = call_count_++;
    // Run recentered passes (pass >= 1, typically only a handful of replicates) in exact FP64
    // so 53-bit between-group differences and constant-column checks match CPU exactly.
    if (pass > 0) {
      SumFallbackCPU(ids, centers, sums, 0, static_cast<int64_t>(ids.size()));
      return;
    }
    if (!dd_safe_ || !AreCentersSafe(centers)) {
      if (dd_safe_) {
        WarnFallbackOnce("centers exceed float32 double-double dynamic range");
      }
      SumFallbackCPU(ids, centers, sums, 0, static_cast<int64_t>(ids.size()));
      return;
    }

    constexpr int kSums = GROUP::kNumSums;
    const int64_t count = static_cast<int64_t>(ids.size());
    const int parts = static_cast<int>((static_cast<int64_t>(num_groups_) + kDrawsPerBlock - 1) / kDrawsPerBlock);
    const int64_t batch = std::min(count, std::max<int64_t>(1, kMaxBlocksPerCB / parts));

    @autoreleasepool {
      const size_t max_buf = static_cast<size_t>([device_ maxBufferLength]);
      const size_t ids_bytes = ids.size() * sizeof(int32_t);
      const size_t out_bytes = static_cast<size_t>(count) * kSums * sizeof(DDHost);
      const size_t part_bytes = static_cast<size_t>(batch) * static_cast<size_t>(parts) * kSums * sizeof(DDHost);
      if (ids_bytes > max_buf || out_bytes > max_buf || (parts > 1 && part_bytes > max_buf)) {
        WarnFallbackOnce("replicate buffer exceeds Metal maxBufferLength");
        SumFallbackCPU(ids, centers, sums, 0, count);
        return;
      }

      id<MTLBuffer> ids_buf = [device_ newBufferWithBytes:ids.data()
                                                   length:ids_bytes
                                                  options:MTLResourceStorageModeShared];
      id<MTLBuffer> out_buf = [device_ newBufferWithLength:out_bytes
                                                   options:MTLResourceStorageModeShared];
      id<MTLBuffer> part_buf = (parts > 1)
                                   ? [device_ newBufferWithLength:part_bytes
                                                          options:MTLResourceStorageModePrivate]
                                   : nil;
      id<MTLBuffer> centers_buf = nil;
      if (std::is_same<GROUP, MomentGroup>::value) {
        const size_t c_bytes = centers.size() * sizeof(CentersDD);
        if (c_bytes <= max_buf) {
          centers_buf = [device_ newBufferWithLength:c_bytes options:MTLResourceStorageModeShared];
          if (centers_buf != nil) {
            auto* c_dst = static_cast<CentersDD*>([centers_buf contents]);
            for (size_t i = 0; i < centers.size(); ++i) {
              c_dst[i] = {DoubleToDD(centers[i].y), DoubleToDD(centers[i].a), DoubleToDD(centers[i].b)};
            }
          }
        }
      }
      if (ids_buf == nil || out_buf == nil || (parts > 1 && part_buf == nil) ||
          (std::is_same<GROUP, MomentGroup>::value && centers_buf == nil)) {
        WarnFallbackOnce("failed to allocate Metal replicate buffers");
        SumFallbackCPU(ids, centers, sums, 0, count);
        return;
      }

      // Commit one bounded command buffer per batch (<= 16,384 threadgroups / ~268M draws)
      // to stay well within macOS GPU watchdog limits.
      for (int64_t begin = 0; begin < count; begin += batch) {
        const int64_t size = std::min(batch, count - begin);
        const uint32_t num_blocks = static_cast<uint32_t>(size * parts);
        const size_t ids_off = static_cast<size_t>(begin) * sizeof(int32_t);
        const size_t out_off = static_cast<size_t>(begin) * kSums * sizeof(DDHost);
        SumDrawsParams dp{};
        dp.num_groups = num_groups_;
        dp.parts_per_replicate = parts;
        dp.num_blocks = num_blocks;
        dp.seed = seed_;

        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (cb == nil || enc == nil) {
          WarnFallbackOnce("failed to create Metal command encoder");
          SumFallbackCPU(ids, centers, sums, begin, count);
          return;
        }
        [enc setComputePipelineState:pso_draws_];
        [enc setBuffer:groups_buf_ offset:0 atIndex:0];
        [enc setBuffer:ids_buf offset:ids_off atIndex:1];
        if (std::is_same<GROUP, MomentGroup>::value) {
          const size_t c_off = static_cast<size_t>(begin) * sizeof(CentersDD);
          [enc setBuffer:centers_buf offset:c_off atIndex:2];
          [enc setBuffer:(parts == 1 ? out_buf : part_buf) offset:(parts == 1 ? out_off : 0) atIndex:3];
          [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        } else {
          [enc setBuffer:(parts == 1 ? out_buf : part_buf) offset:(parts == 1 ? out_off : 0) atIndex:2];
          [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        }
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kBlockSize, 1, 1)];

        if (parts > 1) {
          const int64_t outputs = size * kSums;
          const uint32_t part_blocks = static_cast<uint32_t>((outputs + kBlockSize - 1) / kBlockSize);
          SumPartsParams pp{};
          pp.num_sums = kSums;
          pp.parts_per_replicate = parts;
          pp.num_outputs = outputs;
          [enc setComputePipelineState:pso_parts_];
          [enc setBuffer:part_buf offset:0 atIndex:0];
          [enc setBuffer:out_buf offset:out_off atIndex:1];
          [enc setBytes:&pp length:sizeof(pp) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(part_blocks, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(kBlockSize, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
          WarnFallbackOnce("Metal command buffer failed; falling back to CPU");
          SumFallbackCPU(ids, centers, sums, begin, count);
          return;
        }
      }

      const auto* out_dd = static_cast<const DDHost*>([out_buf contents]);
      const size_t total_out = static_cast<size_t>(count) * kSums;
      for (size_t i = 0; i < total_out; ++i) {
        sums[i] = DDToDouble(out_dd[i]);
      }

      // Refine any replicate with tiny/zero/non-finite sums in exact FP64 so squared-term
      // underflow (e.g. 1e-30^2) never produces false zeros or false constant classifications.
      std::vector<int64_t> refine_indices;
      const GROUP tag{};
      for (int64_t k = 0; k < count; ++k) {
        if (NeedsFP64Refinement(tag, sums + static_cast<size_t>(k) * kSums)) {
          refine_indices.push_back(k);
        }
      }
      if (!refine_indices.empty()) {
        SumSubsetCPU(ids, centers, refine_indices, sums);
      }
    }
  }

 private:
  void WarnFallbackOnce(const char* reason) {
    if (explicit_metal_ && !warned_fallback_) {
      warned_fallback_ = true;
      Log::Warning("Paired group bootstrap (device=metal): %s; running on CPU.", reason);
    }
  }

  static bool AreCentersSafe(const std::vector<Centers>& centers) {
    if (!std::is_same<GROUP, MomentGroup>::value) return true;
    for (const auto& c : centers) {
      if (!IsSafeFiniteBoundDD(c.y, 1e15) || !IsSafeFiniteBoundDD(c.a, 1e15) ||
          !IsSafeFiniteBoundDD(c.b, 1e15)) {
        return false;
      }
    }
    return true;
  }

  void SumOneCPU(int32_t replicate_id, const Centers& center, double* dst) const {
    const uint64_t key = ReplicateKey(seed_, replicate_id);
    double total[GROUP::kNumSums] = {};
    int32_t drawn[kCpuPrefetchBatch];
    for (int32_t begin = 0; begin < num_groups_;) {
      const int32_t size = std::min(kCpuPrefetchBatch, num_groups_ - begin);
      for (int32_t i = 0; i < size; ++i) {
        drawn[i] = DrawGroup(key, begin + i, num_groups_);
        FLC_METAL_BOOTSTRAP_PREFETCH(&groups_host_[drawn[i]]);
        FLC_METAL_BOOTSTRAP_PREFETCH(reinterpret_cast<const char*>(&groups_host_[drawn[i]] + 1) - 1);
      }
      for (int32_t i = 0; i < size; ++i) {
        groups_host_[drawn[i]].AddTo(center, total);
      }
      begin += size;
    }
    std::copy(total, total + GROUP::kNumSums, dst);
  }

  void SumFallbackCPU(const std::vector<int32_t>& ids, const std::vector<Centers>& centers, double* sums,
                      int64_t begin_k, int64_t end_k) const {
#pragma omp parallel for num_threads(threads_) schedule(dynamic)
    for (int64_t k = begin_k; k < end_k; ++k) {
      SumOneCPU(ids[static_cast<size_t>(k)], centers[static_cast<size_t>(k)],
                sums + static_cast<size_t>(k) * GROUP::kNumSums);
    }
  }

  void SumSubsetCPU(const std::vector<int32_t>& ids, const std::vector<Centers>& centers,
                    const std::vector<int64_t>& subset, double* sums) const {
    const int64_t n_sub = static_cast<int64_t>(subset.size());
#pragma omp parallel for num_threads(threads_) schedule(dynamic)
    for (int64_t idx = 0; idx < n_sub; ++idx) {
      const int64_t k = subset[static_cast<size_t>(idx)];
      SumOneCPU(ids[static_cast<size_t>(k)], centers[static_cast<size_t>(k)],
                sums + static_cast<size_t>(k) * GROUP::kNumSums);
    }
  }

  const std::vector<GROUP>& groups_host_;
  const int32_t num_groups_;
  const uint64_t seed_;
  const int threads_;
  const bool explicit_metal_;
  bool dd_safe_ = false;
  bool warned_fallback_ = false;
  int call_count_ = 0;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLComputePipelineState> pso_draws_ = nil;
  id<MTLComputePipelineState> pso_parts_ = nil;
  id<MTLBuffer> groups_buf_ = nil;
};

}  // namespace

bool ShouldUseMetalGroupBootstrap(int32_t num_groups, int32_t num_replicates) {
  // Calibrated on Apple M5 Max: Metal beats 18-core CPU starting around 50M draws
  // (1.1x-1.3x at 100M draws, 2.0x-2.4x at 400M draws, 3.8x-5.0x at 6B draws).
  const int64_t total_draws = static_cast<int64_t>(num_groups) * static_cast<int64_t>(num_replicates);
  return total_draws >= 50000000LL;
}

template <typename GROUP>
std::unique_ptr<DrawSummer<GROUP>> CreateDrawSummerMetal(const std::vector<GROUP>& groups, uint64_t seed, int threads,
                                                         bool explicit_metal) {
  return std::unique_ptr<DrawSummer<GROUP>>(new DrawSummerMetal<GROUP>(groups, seed, threads, explicit_metal));
}

template std::unique_ptr<DrawSummer<ErrorGroup>> CreateDrawSummerMetal(const std::vector<ErrorGroup>&, uint64_t, int,
                                                                       bool);
template std::unique_ptr<DrawSummer<MomentGroup>> CreateDrawSummerMetal(const std::vector<MomentGroup>&, uint64_t, int,
                                                                        bool);

}  // namespace group_bootstrap
}  // namespace Falcata

#endif  // USE_METAL
