/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Apple Silicon Metal backend for FLC_ManyTargetImportance (GRNBoost2 & GENIE3).
 * Mirrors src/many_target/cuda/cuda_many_target.cu using 32-lane SIMD groups,
 * UMA shared buffers, and deterministic fixed-point / double-double reductions.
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
#include <string>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../many_target.hpp"

namespace Falcata {
namespace many_target {
namespace {

constexpr const char* kManyTargetMetalLibKey = "falcata_many_target_metal_v1";
constexpr uint32_t kRowMask = 0x7fffffffu;
constexpr int kTiledMinRows = 32768;
constexpr int kSlotsFewRows = 8192;
constexpr int kSlotsTiled = 2048;
constexpr int kTileRows = 8192;
constexpr uint32_t kMaxTiledBins = 256;
constexpr int kRowsPerBlock = 256;
constexpr size_t kMaxMetalTGMemBytes = 32768;

struct SplitOut {
  float gain;
  uint32_t entry;
  float grad;
  int32_t count;
};

struct NodeSplit {
  uint16_t feature;
  uint16_t threshold;
  uint32_t valid;
};

struct BoostDispatchParams {
  int32_t n;
  int32_t f;
  int32_t b;
  int32_t half_bits;
  int32_t per_node;
  int32_t tiles;
  int32_t bins;
  int32_t level;
  int32_t last_level;
  uint32_t keep;
  float rate;
  int32_t eval_per_node;
  uint64_t seed;
  uint64_t step;
};

struct ForestDispatchParams {
  int32_t n;
  int32_t f;
  int32_t tries;
  int32_t trees;
  int32_t first_target;
  int32_t smem_n;
  uint64_t seed;
  int64_t key_offset;
};

static const char* kManyTargetMetalMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint kRowMask = 0x7fffffffu;
constant uint kCodeMask = 15u;
constant uint kOobBit = 8u;
constant float kFixedScaleF = 1073741824.0f;
constant uint kMaxTiledBins = 256u;
constant int kRowsPerBlock = 256;

struct SplitOut {
  float gain;
  uint entry;
  float grad;
  int count;
};

struct NodeSplit {
  ushort feature;
  ushort threshold;
  uint valid;
};

struct BoostDispatchParams {
  int n;
  int f;
  int b;
  int half_bits;
  int per_node;
  int tiles;
  int bins;
  int level;
  int last_level;
  uint keep;
  float rate;
  int eval_per_node;
  ulong seed;
  ulong step;
};

struct ForestDispatchParams {
  int n;
  int f;
  int tries;
  int trees;
  int first_target;
  int smem_n;
  ulong seed;
  long key_offset;
};

// Double-double (float2) addition for deterministic ~48-bit precision accumulation.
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

inline float2 dd_add_f(float2 a, float b) {
  float2 s = dd_two_sum(a.x, b);
  s.y += a.y;
  return dd_two_sum(s.x, s.y);
}

inline void device_atomic_add_i64(device atomic_uint* buf, ulong idx, long val) {
  ulong u = as_type<ulong>(val);
  uint u_lo = (uint)(u & 0xFFFFFFFFUL);
  uint u_hi = (uint)(u >> 32);
  device atomic_uint* lo = buf + idx * 2ul;
  device atomic_uint* hi = lo + 1ul;
  uint old_lo = atomic_fetch_add_explicit(lo, u_lo, memory_order_relaxed);
  uint carry = ((old_lo + u_lo) < old_lo) ? 1u : 0u;
  atomic_fetch_add_explicit(hi, u_hi + carry, memory_order_relaxed);
}

inline long device_load_i64(device const uint* buf, ulong idx) {
  uint lo = buf[idx * 2ul];
  uint hi = buf[idx * 2ul + 1ul];
  return as_type<long>((ulong)lo | ((ulong)hi << 32));
}

inline void device_store_i64(device uint* buf, ulong idx, long val) {
  ulong u = as_type<ulong>(val);
  buf[idx * 2ul] = (uint)(u & 0xFFFFFFFFUL);
  buf[idx * 2ul + 1ul] = (uint)(u >> 32);
}

inline long dd_to_fixed(float2 v) {
  return (long)rint(v.x * kFixedScaleF) + (long)rint(v.y * kFixedScaleF);
}

inline float fixed_to_float(long q) {
  // Split into high/low 24-bit chunks so conversion preserves full float precision.
  long hi = q >> 24;
  long lo = q - (hi << 24);
  return ((float)hi * 16777216.0f + (float)lo) * (1.0f / kFixedScaleF);
}

inline ulong mt_mix(ulong x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9UL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebUL;
  return x ^ (x >> 31);
}

inline uint mt_below(ulong h, uint n) {
  return mulhi((uint)(h >> 32), n);
}

inline ulong mt_key(ulong seed, ulong a, ulong b) {
  return mt_mix(mt_mix(seed + 0x9e3779b97f4a7c15UL * (a + 1ul)) + 0xd1342543de82ef95UL * (b + 1ul));
}

inline uint mt_permuted_index(uint k, uint n, int half_bits, ulong key) {
  const uint mask = (1u << (uint)half_bits) - 1u;
  uint x = k;
  do {
    uint l = x >> (uint)half_bits;
    uint r = x & mask;
    for (int round = 0; round < 6; ++round) {
      const uint f = (uint)(mt_mix(key + ((ulong)(round + 1) << 40) + (ulong)r)) & mask;
      const uint t = l ^ f;
      l = r;
      r = t;
    }
    x = (l << (uint)half_bits) | r;
  } while (x >= n);
  return x;
}

inline ulong mt_sample_key(ulong seed, ulong step, int level, int group, int node) {
  return mt_key(seed, (step << 4) | (ulong)level, ((ulong)group << 4) | (ulong)node);
}

inline bool mt_is_tiled(int tiles, device const ushort* num_values, uint feature) {
  return tiles > 0 && (uint)num_values[feature] <= kMaxTiledBins;
}

inline bool mt_in_bag(ulong slot_key, uint tree, int row, uint keep) {
  return (uint)(mt_mix(slot_key + ((ulong)tree << 32) + (ulong)(uint)row) >> 32) < keep;
}

inline uint mt_child(device const NodeSplit* splits, device const ushort* codes,
                     int n, int b, int level, uint node, int slot, int row) {
  const NodeSplit s = splits[(long)(level * 8 + (int)node) * (long)b + (long)slot];
  return 2u * node + ((uint)codes[(long)s.feature * (long)n + (long)row] > (uint)s.threshold ? 1u : 0u);
}

kernel void mt_scan(
    device const uint* entries [[buffer(0)]],
    device const long* lo_begin [[buffer(1)]],
    device const long* lo_end [[buffer(2)]],
    device const long* hi_end [[buffer(3)]],
    device const float* words [[buffer(4)]],
    device const float* node_grad [[buffer(5)]],
    device const int* node_count [[buffer(6)]],
    device const int* self_feature [[buffer(7)]],
    device const uchar* active [[buffer(8)]],
    device const ushort* num_values [[buffer(9)]],
    device SplitOut* found [[buffer(10)]],
    constant BoostDispatchParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const int nodes = 1 << p.level;
  const int items = nodes * p.eval_per_node;
  const int group = (int)tgid / items;
  const int item = (int)tgid % items;
  const int node = item / p.eval_per_node;
  const int k = item % p.eval_per_node;
  const int slot = group * 32 + (int)tid;
  const uint feature = mt_permuted_index((uint)k, (uint)p.f, p.half_bits,
                                         mt_sample_key(p.seed, p.step, p.level, group, node));
  if (mt_is_tiled(p.tiles, num_values, feature)) {
    return;
  }
  SplitOut best;
  best.gain = -1.0f;
  best.entry = 0u;
  best.grad = 0.0f;
  best.count = 0;
  const float total = node_grad[(long)node * (long)p.b + (long)slot];
  const int count = node_count[(long)node * (long)p.b + (long)slot];
  const bool on = active[slot] != 0 && count >= 2 && self_feature[slot] != (int)feature;
  if (simd_any(on)) {
    device const float* wcol = words + slot;
    for (int side = 0; side < 2; ++side) {
      const long begin = (side == 0) ? lo_begin[feature] : lo_end[feature];
      const long end = (side == 0) ? lo_end[feature] : hi_end[feature];
      float g = 0.0f;
      int c = 0;
      long e = begin;
      while (e < end) {
        uint ent[4];
        float w[4];
        const int m = (int)((end - e < 4) ? (end - e) : 4);
        for (int i = 0; i < 4; ++i) {
          ent[i] = (i < m) ? entries[e + i] : 0u;
        }
        for (int i = 0; i < 4; ++i) {
          w[i] = (i < m) ? wcol[(long)(ent[i] & kRowMask) * (long)p.b] : 0.0f;
        }
        for (int i = 0; i < 4; ++i) {
          if (i >= m) break;
          const uint bits = as_type<uint>(w[i]);
          const bool mine = (bits & kCodeMask) == (uint)node;
          g += mine ? as_type<float>(bits & ~kCodeMask) : 0.0f;
          c += mine ? 1 : 0;
          if ((ent[i] >> 31) != 0u && c > 0 && c < count) {
            const float rest = total - g;
            const float gain = g * g / (float)c + rest * rest / (float)(count - c);
            if (gain > best.gain) {
              best.gain = gain;
              best.entry = (uint)(e + i - lo_begin[feature]) | ((uint)side << 31);
              best.grad = g;
              best.count = c;
            }
          }
        }
        e += 4;
      }
    }
    if (!on) {
      best.gain = -1.0f;
    }
  }
  found[(long)item * (long)p.b + (long)slot] = best;
}

kernel void mt_tile(
    device const uint* tile_entries [[buffer(0)]],
    device const long* tile_begin [[buffer(1)]],
    device const ushort* codes [[buffer(2)]],
    device const float* words [[buffer(3)]],
    device const int* node_count [[buffer(4)]],
    device const uchar* active [[buffer(5)]],
    device const ushort* num_values [[buffer(6)]],
    device atomic_uint* bin_grad [[buffer(7)]],
    device atomic_int* bin_count [[buffer(8)]],
    constant BoostDispatchParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const int items = p.eval_per_node << p.level;
  const int item = (int)tgid % items;
  const int tile = ((int)tgid / items) % p.tiles;
  const int group = (int)tgid / items / p.tiles;
  const int node = item / p.eval_per_node;
  const int k = item % p.eval_per_node;
  const int slot = group * 32 + (int)tid;
  const uint feature = mt_permuted_index((uint)k, (uint)p.f, p.half_bits,
                                         mt_sample_key(p.seed, p.step, p.level, group, node));
  if (!mt_is_tiled(p.tiles, num_values, feature)) {
    return;
  }
  const bool on = active[slot] != 0 && node_count[(long)node * (long)p.b + (long)slot] >= 2;
  if (!simd_any(on)) {
    return;
  }
  device const float* wcol = words + slot;
  device const ushort* fcodes = codes + (long)feature * (long)p.n;
  device const long* range = tile_begin + (long)tile * (long)(p.f + 1) + (long)feature;
  const long end = range[1];
  float g = 0.0f;
  int c = 0;
  for (long e = range[0]; e < end; e += 8) {
    uint ent[8];
    float w[8];
    const int m = (int)((end - e < 8) ? (end - e) : 8);
    for (int i = 0; i < 8; ++i) {
      ent[i] = (i < m) ? tile_entries[e + i] : 0u;
    }
    for (int i = 0; i < 8; ++i) {
      w[i] = (i < m) ? wcol[(long)(ent[i] & kRowMask) * (long)p.b] : 0.0f;
    }
    for (int i = 0; i < 8; ++i) {
      if (i >= m) break;
      const uint bits = as_type<uint>(w[i]);
      const bool mine = (bits & kCodeMask) == (uint)node;
      g += mine ? as_type<float>(bits & ~kCodeMask) : 0.0f;
      c += mine ? 1 : 0;
      if ((ent[i] >> 31) != 0u) {
        if (on && c > 0) {
          const ulong at = ((ulong)item * (ulong)p.bins + (ulong)fcodes[ent[i] & kRowMask]) * (ulong)p.b + (ulong)slot;
          device_atomic_add_i64(bin_grad, at, (long)rint(g * kFixedScaleF));
          atomic_fetch_add_explicit(bin_count + at, c, memory_order_relaxed);
        }
        g = 0.0f;
        c = 0;
      }
    }
  }
}

kernel void mt_bin(
    device const float* node_grad [[buffer(0)]],
    device const int* node_count [[buffer(1)]],
    device const int* self_feature [[buffer(2)]],
    device const uchar* active [[buffer(3)]],
    device const ushort* num_values [[buffer(4)]],
    device const ushort* common_value [[buffer(5)]],
    device uint* bin_grad [[buffer(6)]],
    device int* bin_count [[buffer(7)]],
    device SplitOut* found [[buffer(8)]],
    constant BoostDispatchParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
  const int items = p.eval_per_node << p.level;
  const int group = (int)tgid / items;
  const int item = (int)tgid % items;
  const int node = item / p.eval_per_node;
  const int k = item % p.eval_per_node;
  const int slot = group * 32 + (int)tid;
  const uint feature = mt_permuted_index((uint)k, (uint)p.f, p.half_bits,
                                         mt_sample_key(p.seed, p.step, p.level, group, node));
  if (!mt_is_tiled(p.tiles, num_values, feature)) {
    return;
  }
  SplitOut best;
  best.gain = -1.0f;
  best.entry = 0u;
  best.grad = 0.0f;
  best.count = 0;
  const float total = node_grad[(long)node * (long)p.b + (long)slot];
  const int count = node_count[(long)node * (long)p.b + (long)slot];
  if (active[slot] != 0 && count >= 2) {
    const bool usable = (self_feature[slot] != (int)feature);
    const int values = (int)num_values[feature];
    const int common = (int)common_value[feature];
    const ulong base = (ulong)item * (ulong)p.bins;
    for (int side = 0; side < 2; ++side) {
      long sum = 0;
      int c = 0;
      const int stride = (side == 0) ? 1 : -1;
      for (int code = (side == 0) ? 0 : (values - 1); code != common; code += stride) {
        const ulong at = (base + (ulong)code) * (ulong)p.b + (ulong)slot;
        const int here = bin_count[at];
        if (here == 0) continue;
        sum += device_load_i64(bin_grad, at);
        c += here;
        device_store_i64(bin_grad, at, 0);
        bin_count[at] = 0;
        if (usable && c < count) {
          const float g = fixed_to_float(sum);
          const float rest = total - g;
          const float gain = g * g / (float)c + rest * rest / (float)(count - c);
          if (gain > best.gain) {
            best.gain = gain;
            best.entry = (uint)code | ((uint)side << 31);
            best.grad = g;
            best.count = c;
          }
        }
      }
    }
  }
  found[(long)item * (long)p.b + (long)slot] = best;
}

kernel void mt_pick(
    device const uint* entries [[buffer(0)]],
    device const long* lo_begin [[buffer(1)]],
    device const ushort* codes [[buffer(2)]],
    device float* node_grad [[buffer(3)]],
    device int* node_count [[buffer(4)]],
    device const SplitOut* found [[buffer(5)]],
    device NodeSplit* splits [[buffer(6)]],
    device float2* importance [[buffer(7)]],
    device const uchar* active [[buffer(8)]],
    device const int* root_count [[buffer(9)]],
    device const ushort* num_values [[buffer(10)]],
    device const int* self_feature [[buffer(11)]],
    constant BoostDispatchParams& p [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
  const int slot = (int)gid;
  if (slot >= p.b) return;
  const int nodes = 1 << p.level;
  float cg[16];
  int cc[16];
  const int self_f = self_feature[slot];
  for (int node = 0; node < nodes; ++node) {
    const float total = node_grad[(long)node * (long)p.b + (long)slot];
    const int count = node_count[(long)node * (long)p.b + (long)slot];
    SplitOut best;
    best.gain = -1.0f;
    best.entry = 0u;
    best.grad = 0.0f;
    best.count = 0;
    int best_k = -1;
    if (active[slot] != 0) {
      const ulong skey = mt_sample_key(p.seed, p.step, p.level, slot / 32, node);
      int usable_seen = 0;
      for (int k = 0; k < p.eval_per_node; ++k) {
        const uint feat_k = mt_permuted_index((uint)k, (uint)p.f, p.half_bits, skey);
        if ((int)feat_k == self_f) continue;
        const SplitOut s = found[(long)(node * p.eval_per_node + k) * (long)p.b + (long)slot];
        if (s.gain > best.gain) {
          best = s;
          best_k = k;
        }
        ++usable_seen;
        if (usable_seen >= p.per_node && best.gain >= 0.0f) {
          break;
        }
      }
    }
    NodeSplit split;
    split.feature = 0;
    split.threshold = 0xffffu;
    split.valid = 0u;
    const float parent = (count > 0) ? (total * total / (float)count) : 0.0f;
    const float improvement = best.gain - parent;
    if (best_k >= 0 && improvement > 1e-7f * parent && improvement > 0.0f) {
      const uint feature = mt_permuted_index((uint)best_k, (uint)p.f, p.half_bits,
                                             mt_sample_key(p.seed, p.step, p.level, slot / 32, node));
      const bool top = (best.entry >> 31) != 0u;
      uint code = best.entry & kRowMask;
      if (!mt_is_tiled(p.tiles, num_values, feature)) {
        const uint row = entries[lo_begin[feature] + (long)code] & kRowMask;
        code = (uint)codes[(long)feature * (long)p.n + (long)row];
      }
      split.feature = (ushort)feature;
      split.valid = 1u;
      split.threshold = (ushort)(top ? (code - 1u) : code);
      const float gl = top ? (total - best.grad) : best.grad;
      const int cl = top ? (count - best.count) : best.count;
      cg[2 * node] = gl;
      cc[2 * node] = cl;
      cg[2 * node + 1] = total - gl;
      cc[2 * node + 1] = count - cl;
      const long imp_idx = (long)slot * (long)p.f + (long)feature;
      importance[imp_idx] = dd_add_f(importance[imp_idx], improvement / (float)root_count[slot]);
    } else {
      cg[2 * node] = total;
      cc[2 * node] = count;
      cg[2 * node + 1] = 0.0f;
      cc[2 * node + 1] = 0;
    }
    splits[(long)(p.level * 8 + node) * (long)p.b + (long)slot] = split;
  }
  for (int c = 0; c < 2 * nodes; ++c) {
    node_grad[(long)c * (long)p.b + (long)slot] = cg[c];
    node_count[(long)c * (long)p.b + (long)slot] = cc[c];
  }
}

kernel void mt_route(
    device const ushort* codes [[buffer(0)]],
    device const NodeSplit* splits [[buffer(1)]],
    device const uchar* active [[buffer(2)]],
    device float* words [[buffer(3)]],
    constant BoostDispatchParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  const int slot = (int)tgid.x * 32 + (int)tid;
  if (active[slot] == 0) return;
  const int begin = (int)tgid.y * kRowsPerBlock;
  const int end = min(begin + kRowsPerBlock, p.n);
  for (int row = begin; row < end; ++row) {
    device float* wp = words + (long)row * (long)p.b + (long)slot;
    const uint bits = as_type<uint>(*wp);
    *wp = as_type<float>((bits & ~7u) | mt_child(splits, codes, p.n, p.b, p.level, bits & 7u, slot, row));
  }
}

kernel void mt_advance(
    device const ushort* codes [[buffer(0)]],
    device const NodeSplit* splits [[buffer(1)]],
    device const float* node_grad [[buffer(2)]],
    device const int* node_count [[buffer(3)]],
    device const uchar* active [[buffer(4)]],
    device const ulong* slot_key [[buffer(5)]],
    device const int* tree_of_slot [[buffer(6)]],
    device float* words [[buffer(7)]],
    device atomic_uint* sum_grad [[buffer(8)]],
    device atomic_uint* sum_oob [[buffer(9)]],
    device atomic_int* cnt_bag [[buffer(10)]],
    device atomic_int* cnt_oob [[buffer(11)]],
    constant BoostDispatchParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  const int slot = (int)tgid.x * 32 + (int)tid;
  if (active[slot] == 0) return;
  const int begin = (int)tgid.y * kRowsPerBlock;
  const int end = min(begin + kRowsPerBlock, p.n);
  const ulong key = slot_key[slot];
  const uint next_tree = (uint)(tree_of_slot[slot] + 1);
  float2 grad = float2(0.0f, 0.0f);
  float2 oob = float2(0.0f, 0.0f);
  int bag_rows = 0;
  int oob_rows = 0;
  for (int row = begin; row < end; ++row) {
    device float* wp = words + (long)row * (long)p.b + (long)slot;
    const uint bits = as_type<uint>(*wp);
    const uint leaf = mt_child(splits, codes, p.n, p.b, p.last_level, bits & 7u, slot, row);
    const int leaf_rows = node_count[(long)leaf * (long)p.b + (long)slot];
    const float value = (leaf_rows > 0) ? (node_grad[(long)leaf * (long)p.b + (long)slot] / (float)leaf_rows) : 0.0f;
    const float r = as_type<float>(bits & ~kCodeMask);
    const float next = r - p.rate * value;
    if ((bits & kOobBit) != 0u) {
      oob = dd_add_f(oob, (r - next) * (r + next));
      ++oob_rows;
    }
    const bool in = mt_in_bag(key, next_tree, row, p.keep);
    const uint stored = (as_type<uint>(next) & ~kCodeMask) | (in ? 0u : kOobBit);
    *wp = as_type<float>(stored);
    if (in) {
      grad = dd_add_f(grad, as_type<float>(stored & ~kCodeMask));
      ++bag_rows;
    }
  }
  device_atomic_add_i64(sum_grad, (ulong)slot, dd_to_fixed(grad));
  device_atomic_add_i64(sum_oob, (ulong)slot, dd_to_fixed(oob));
  atomic_fetch_add_explicit(cnt_bag + slot, bag_rows, memory_order_relaxed);
  atomic_fetch_add_explicit(cnt_oob + slot, oob_rows, memory_order_relaxed);
}

kernel void mt_load(
    device const float* staged [[buffer(0)]],
    device const int* slot_of [[buffer(1)]],
    device const ulong* slot_key [[buffer(2)]],
    device float* words [[buffer(3)]],
    device atomic_uint* sum_grad [[buffer(4)]],
    device atomic_int* cnt_bag [[buffer(5)]],
    constant BoostDispatchParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
  const int slot = slot_of[tgid];
  device const float* y = staged + (long)tgid * (long)p.n;
  const ulong key = slot_key[slot];
  float2 grad = float2(0.0f, 0.0f);
  int rows = 0;
  for (int row = (int)tid; row < p.n; row += (int)tg_size) {
    const bool in = mt_in_bag(key, 0u, row, p.keep);
    const uint stored = (as_type<uint>(y[row]) & ~kCodeMask) | (in ? 0u : kOobBit);
    words[(long)row * (long)p.b + (long)slot] = as_type<float>(stored);
    if (in) {
      grad = dd_add_f(grad, as_type<float>(stored & ~kCodeMask));
      ++rows;
    }
  }
  device_atomic_add_i64(sum_grad, (ulong)slot, dd_to_fixed(grad));
  atomic_fetch_add_explicit(cnt_bag + slot, rows, memory_order_relaxed);
}

kernel void mt_root(
    device const uchar* active [[buffer(0)]],
    device uint* sum_grad [[buffer(1)]],
    device uint* sum_oob [[buffer(2)]],
    device int* cnt_bag [[buffer(3)]],
    device int* cnt_oob [[buffer(4)]],
    device float* node_grad [[buffer(5)]],
    device int* node_count [[buffer(6)]],
    device int* root_count [[buffer(7)]],
    device float* out_oob [[buffer(8)]],
    constant BoostDispatchParams& p [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
  const int slot = (int)gid;
  if (slot >= p.b) return;
  if (active[slot] != 0) {
    const long sg = device_load_i64(sum_grad, (ulong)slot);
    const long so = device_load_i64(sum_oob, (ulong)slot);
    node_grad[slot] = fixed_to_float(sg);
    node_count[slot] = cnt_bag[slot];
    root_count[slot] = max(cnt_bag[slot], 1);
    out_oob[slot] = (cnt_oob[slot] > 0) ? (fixed_to_float(so) / (float)cnt_oob[slot]) : 0.0f;
  }
  device_store_i64(sum_grad, (ulong)slot, 0);
  device_store_i64(sum_oob, (ulong)slot, 0);
  cnt_bag[slot] = 0;
  cnt_oob[slot] = 0;
}

kernel void mt_collect(
    device float2* importance [[buffer(0)]],
    device const int* slot_of [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant BoostDispatchParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]])
{
  device float2* gain = importance + (long)slot_of[tgid] * (long)p.f;
  float2 sum = float2(0.0f, 0.0f);
  for (int i = 0; i < p.f; ++i) {
    sum = dd_add(sum, gain[i]);
  }
  const float total = sum.x + sum.y;
  const float sc = scale[tgid];
  device float* dst = out + (long)tgid * (long)p.f;
  for (int i = 0; i < p.f; ++i) {
    const float g = gain[i].x + gain[i].y;
    dst[i] = (total > 0.0f) ? ((g / total) * sc) : 0.0f;
    gain[i] = float2(0.0f, 0.0f);
  }
}

// ============================================================================
// GENIE3-style random forest kernel: 1 SIMD group (32 lanes) grows 1 tree to
// purity depth-first completely inside Apple Silicon threadgroup memory.
// ============================================================================
kernel void mt_forest(
    device const ushort* codes [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device const float* max_abs [[buffer(2)]],
    device const int* self_feature [[buffer(3)]],
    device atomic_uint* importance [[buffer(4)]],
    constant ForestDispatchParams& v [[buffer(5)]],
    threadgroup uchar* smem [[threadgroup(0)]],
    threadgroup atomic_int* bin_sum [[threadgroup(1)]],
    threadgroup atomic_int* bin_cnt [[threadgroup(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  const int lane = (int)tid;
  const int n = v.n;
  const int smem_n = v.smem_n;
  const int target = v.first_target + (int)tgid.y;
  const int tree = (int)tgid.x;

  threadgroup int* q = (threadgroup int*)smem;
  threadgroup float* imp = (threadgroup float*)(q + smem_n);
  threadgroup ushort* rows = (threadgroup ushort*)(imp + v.f);
  threadgroup ushort* tmp = rows + smem_n;
  threadgroup ushort* perm = tmp + smem_n;
  threadgroup uchar* weight = (threadgroup uchar*)(perm + v.f + (v.f & 1));
  threadgroup uint* small = (threadgroup uint*)(weight + ((smem_n + 3) & ~3));
  threadgroup uint* stack = small + 96;

  const ulong key = mt_key(v.seed, (ulong)(target + v.key_offset), (ulong)tree);
  device const float* y = targets + (long)target * (long)n;
  const float scale = 1073741824.0f / ((float)n * max_abs[target]);
  for (int i = lane; i < n; i += 32) {
    q[i] = (int)rint(y[i] * scale);
    atomic_store_explicit(&bin_cnt[i], 0, memory_order_relaxed);
  }
  for (int i = lane; i < v.f; i += 32) {
    imp[i] = 0.0f;
    perm[i] = (ushort)i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = lane; i < n; i += 32) {
    const uint pick = mt_below(mt_mix(key + (ulong)(uint)i), (uint)n);
    atomic_fetch_add_explicit(&bin_cnt[pick], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int m = 0;
  const uint below_mask = (lane == 0) ? 0u : ((1u << (uint)lane) - 1u);
  for (int i = 0; i < n; i += 32) {
    const int r = i + lane;
    const int w = (r < n) ? atomic_load_explicit(&bin_cnt[r], memory_order_relaxed) : 0;
    if (r < n) {
      weight[r] = (uchar)min(w, 255);
    }
    const uint mask = (uint)static_cast<simd_vote::vote_t>(simd_ballot(w > 0));
    if (w > 0) {
      rows[m + (int)popcount(mask & below_mask)] = (ushort)r;
    }
    m += (int)popcount(mask);
  }

  int depth = 1;
  uint draw = 0u;
  if (lane == 0) {
    stack[0] = ((uint)m) << 16;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int self = self_feature[target];

  while (depth > 0) {
    const uint seg = stack[--depth];
    const int begin = (int)(seg & 0xffffu);
    const int size = (int)(seg >> 16) - begin;
    if (size < 2) continue;

    int sum = 0;
    int cnt = 0;
    int lo = 2147483647;
    int hi = (-2147483647 - 1);
    for (int i = lane; i < size; i += 32) {
      const int r = (int)rows[begin + i];
      const int w = (int)weight[r];
      sum += q[r] * w;
      cnt += w;
      lo = min(lo, q[r]);
      hi = max(hi, q[r]);
    }
    sum = simd_sum(sum);
    cnt = simd_sum(cnt);
    lo = simd_min(lo);
    hi = simd_max(hi);
    if (lo == hi) continue;

    const float parent = (float)sum * (float)sum / (float)cnt;
    float best_gain = -1.0f;
    int best_feature = -1;
    uint best_code = 0u;
    uint me_code = 0xffffffffu;
    int me_q = 0;
    int me_w = 0;
    const bool tiny = (size <= 32);
    if (tiny && lane < size) {
      const int r = (int)rows[begin + lane];
      me_w = (int)weight[r];
      me_q = q[r] * me_w;
    }
    if (tiny) {
      small[32 + lane] = (uint)me_q;
      small[64 + lane] = (uint)me_w;
    }

    int left = v.f;
    int tried = 0;
    while (left > 0 && (tried < v.tries || best_feature < 0)) {
      const int pick = (int)mt_below(mt_mix(key ^ (0x5851f42d4c957f2dUL + (ulong)(++draw))), (uint)left);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int feature = (int)perm[pick];
      const int last = (int)perm[left - 1];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0) {
        perm[pick] = (ushort)last;
        perm[left - 1] = (ushort)feature;
      }
      --left;
      if (feature == self) continue;
      ++tried;

      device const ushort* fcode = codes + (long)feature * (long)n;
      float gain = -1.0f;
      uint cut = 0u;
      if (tiny) {
        me_code = (lane < size) ? (uint)fcode[rows[begin + lane]] : 0xffffffffu;
        small[lane] = me_code;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int sl = 0;
        int cl = 0;
        for (int j = 0; j < size; ++j) {
          if (small[j] <= me_code) {
            sl += (int)small[32 + j];
            cl += (int)small[64 + j];
          }
        }
        if (lane < size && cl < cnt) {
          const float a = (float)sl;
          const float b = (float)(sum - sl);
          gain = a * a / (float)cl + b * b / (float)(cnt - cl);
          cut = me_code;
        }
      } else {
        for (int i = lane; i < n; i += 32) {
          atomic_store_explicit(&bin_sum[i], 0, memory_order_relaxed);
          atomic_store_explicit(&bin_cnt[i], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = lane; i < size; i += 32) {
          const int r = (int)rows[begin + i];
          const int c = (int)fcode[r];
          const int w = (int)weight[r];
          atomic_fetch_add_explicit(&bin_sum[c], q[r] * w, memory_order_relaxed);
          atomic_fetch_add_explicit(&bin_cnt[c], w, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int sum_before = 0;
        int cnt_before = 0;
        for (int i = 0; i < n && cnt_before < cnt; i += 32) {
          const int c = i + lane;
          const int own = (c < n) ? atomic_load_explicit(&bin_cnt[c], memory_order_relaxed) : 0;
          const int raw_s = (c < n) ? atomic_load_explicit(&bin_sum[c], memory_order_relaxed) : 0;
          const int sl = simd_prefix_inclusive_sum(raw_s) + sum_before;
          const int cl = simd_prefix_inclusive_sum(own) + cnt_before;
          if (own > 0 && cl < cnt) {
            const float a = (float)sl;
            const float b = (float)(sum - sl);
            const float g = a * a / (float)cl + b * b / (float)(cnt - cl);
            if (g > gain) {
              gain = g;
              cut = (uint)c;
            }
          }
          sum_before = simd_shuffle(sl, 31);
          cnt_before = simd_shuffle(cl, 31);
        }
      }
      const float top = simd_max(gain);
      if (top > best_gain) {
        const uint win_mask = (uint)static_cast<simd_vote::vote_t>(simd_ballot(gain == top));
        const ushort who = (ushort)ctz(win_mask);
        best_gain = top;
        best_feature = feature;
        best_code = simd_shuffle(cut, who);
      }
    }

    if (best_feature < 0) continue;
    if (lane == 0) {
      imp[best_feature] += max(best_gain - parent, 0.0f);
    }

    device const ushort* fcode = codes + (long)best_feature * (long)n;
    int nl = 0;
    int nr = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < size; i += 32) {
      const bool here = (i + lane < size);
      const ushort r = here ? rows[begin + i + lane] : (ushort)0;
      const bool goes_left = here && ((uint)fcode[r] <= best_code);
      const uint ml = (uint)static_cast<simd_vote::vote_t>(simd_ballot(goes_left));
      const uint mr = (uint)static_cast<simd_vote::vote_t>(simd_ballot(here && !goes_left));
      if (goes_left) {
        tmp[nl + (int)popcount(ml & below_mask)] = r;
      } else if (here) {
        tmp[size - 1 - nr - (int)popcount(mr & below_mask)] = r;
      }
      nl += (int)popcount(ml);
      nr += (int)popcount(mr);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = lane; i < size; i += 32) {
      rows[begin + i] = tmp[i];
    }
    if (lane == 0) {
      const uint l = (uint)begin | ((uint)(begin + nl) << 16);
      const uint r = (uint)(begin + nl) | ((uint)(begin + size) << 16);
      stack[depth] = (nl > nr) ? l : r;
      stack[depth + 1] = (nl > nr) ? r : l;
    }
    depth += 2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int i = lane; i < v.f; i += 32) {
    total += imp[i];
  }
  total = simd_sum(total);
  if (total > 0.0f) {
    for (int i = lane; i < v.f; i += 32) {
      if (imp[i] > 0.0f) {
        const long qimp = (long)rint((imp[i] / total) * kFixedScaleF);
        device_atomic_add_i64(importance, (ulong)target * (ulong)v.f + (ulong)i, qimp);
      }
    }
  }
}
)MSL";

int HalfBits(int n) {
  int h = 1;
  while ((1LL << (2 * h)) < n) {
    ++h;
  }
  return h;
}

inline uint64_t MixHost(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint64_t KeyHost(uint64_t seed, uint64_t a, uint64_t b) {
  return MixHost(MixHost(seed + 0x9e3779b97f4a7c15ULL * (a + 1)) + 0xd1342543de82ef95ULL * (b + 1));
}

struct TiledEntriesMetal {
  int tiles = 0;
  int bins = 0;
  bool all = true;
  std::vector<uint32_t> entries;
  std::vector<int64_t> begin;
  std::vector<uint16_t> num_values;
  std::vector<uint16_t> common_value;

  void Build(const RankedFeatures& x) {
    const int n = x.num_rows;
    const int f = x.num_features;
    num_values.resize(static_cast<size_t>(f));
    common_value.resize(static_cast<size_t>(f));
#pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
    for (int j = 0; j < f; ++j) {
      const uint16_t* code = x.codes.data() + static_cast<size_t>(j) * static_cast<size_t>(n);
      num_values[static_cast<size_t>(j)] = static_cast<uint16_t>(*std::max_element(code, code + n) + 1);
      common_value[static_cast<size_t>(j)] = static_cast<uint16_t>(
          x.lo_end[j] > x.lo_begin[j] ? code[x.entries[x.lo_end[j] - 1] & kRowMask] + 1 : 0);
    }
    for (int j = 0; j < f; ++j) {
      if (num_values[static_cast<size_t>(j)] <= kMaxTiledBins) {
        bins = std::max<int>(bins, num_values[static_cast<size_t>(j)]);
      } else {
        all = false;
      }
    }
    if (n < kTiledMinRows || bins == 0) {
      return;
    }
    tiles = (n + kTileRows - 1) / kTileRows;
    begin.assign(static_cast<size_t>(tiles) * static_cast<size_t>(f + 1) + 1, 0);
    const auto cell = [&](int tile, int j) {
      return static_cast<size_t>(tile) * static_cast<size_t>(f + 1) + static_cast<size_t>(j);
    };
#pragma omp parallel for schedule(dynamic, 8) num_threads(OMP_NUM_THREADS())
    for (int j = 0; j < f; ++j) {
      if (num_values[static_cast<size_t>(j)] <= kMaxTiledBins) {
        for (int64_t e = x.lo_begin[j]; e < x.hi_end[j]; ++e) {
          ++begin[cell((x.entries[e] & kRowMask) / kTileRows, j) + 1];
        }
      }
    }
    for (size_t i = 1; i < begin.size(); ++i) {
      begin[i] += begin[i - 1];
    }
    entries.resize(static_cast<size_t>(begin.back()));
#pragma omp parallel num_threads(OMP_NUM_THREADS())
    {
      std::vector<int64_t> at(static_cast<size_t>(tiles));
#pragma omp for schedule(dynamic, 8)
      for (int j = 0; j < f; ++j) {
        if (num_values[static_cast<size_t>(j)] > kMaxTiledBins) {
          continue;
        }
        const uint16_t* code = x.codes.data() + static_cast<size_t>(j) * static_cast<size_t>(n);
        for (int t = 0; t < tiles; ++t) {
          at[static_cast<size_t>(t)] = begin[cell(t, j)];
        }
        for (int64_t e = x.lo_begin[j]; e < x.hi_end[j]; ++e) {
          const uint32_t row = x.entries[e] & kRowMask;
          entries[static_cast<size_t>(at[row / kTileRows]++)] = row;
        }
        for (int t = 0; t < tiles; ++t) {
          const int64_t end = begin[cell(t, j) + 1];
          for (int64_t e = begin[cell(t, j)]; e < end; ++e) {
            if (e + 1 == end || code[entries[static_cast<size_t>(e + 1)]] !=
                                    code[entries[static_cast<size_t>(e)] & kRowMask]) {
              entries[static_cast<size_t>(e)] |= RankedFeatures::kEndOfRun;
            }
          }
        }
      }
    }
  }
};

id<MTLBuffer> AllocShared(id<MTLDevice> dev, size_t bytes) {
  const size_t nbytes = std::max<size_t>(bytes, 16);
  id<MTLBuffer> buf = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
  if (buf == nil) {
    Log::Fatal("ManyTargetMetal: failed to allocate %zu bytes", nbytes);
  }
  return buf;
}

id<MTLBuffer> AllocSharedZero(id<MTLDevice> dev, size_t bytes) {
  id<MTLBuffer> buf = AllocShared(dev, bytes);
  std::memset(buf.contents, 0, std::max<size_t>(bytes, 16));
  return buf;
}

template <typename T>
id<MTLBuffer> UploadShared(id<MTLDevice> dev, const T* src, size_t count) {
  const size_t bytes = count * sizeof(T);
  id<MTLBuffer> buf = AllocShared(dev, bytes);
  if (bytes > 0) {
    std::memcpy(buf.contents, src, bytes);
  }
  return buf;
}

id<MTLComputePipelineState> GetPSO(const char* name) {
  void* raw = metal::MetalContext::Instance().GetOrCreatePipeline(
      kManyTargetMetalLibKey, kManyTargetMetalMSL, name, metal::MetalMathMode::kSafe);
  if (raw == nullptr) {
    Log::Fatal("ManyTargetMetal: failed to compile pipeline '%s'", name);
  }
  return (__bridge id<MTLComputePipelineState>)raw;
}

void CommitAndWait(id<MTLCommandBuffer> cb, const char* label) {
  [cb commit];
  [cb waitUntilCompleted];
  if ([cb status] != MTLCommandBufferStatusCompleted) {
    Log::Fatal("ManyTargetMetal: command buffer '%s' failed (status=%ld)",
               label, static_cast<long>([cb status]));
  }
}

}  // namespace

void BoostMetal(const RankedFeatures& x, const TargetSource& y, const Params& p,
                float* out_importance, int* out_trees) {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("ManyTargetMetal: no usable Apple Metal GPU device is available");
  }

  const int n = x.num_rows;
  const int f = x.num_features;
  const int base_targets = y.num_targets();
  const int num_targets = base_targets * p.num_repeats;
  const int per_node = std::max(1, std::min(f, static_cast<int>(p.feature_fraction * f)));
  bool any_self = false;
  for (int t = 0; t < base_targets; ++t) {
    if (y.self_feature(t) >= 0) {
      any_self = true;
      break;
    }
  }
  const int eval_per_node = std::min(f, per_node + (any_self ? 1 : 0));
  const int depth = p.max_depth;
  const int deepest = 1 << (depth - 1);
  const int half_bits = HalfBits(f);

  TiledEntriesMetal tiled;
  tiled.Build(x);

  const size_t working_set = ctx.RecommendedMaxWorkingSetSize();
  const size_t budget = (working_set > (512ULL << 20)) ? (working_set * 3ULL / 4ULL) : (2ULL << 30);
  const size_t bins_per_slot = tiled.tiles > 0 ? static_cast<size_t>(deepest) * eval_per_node * tiled.bins : 0;
  const size_t fixed = x.entries.size() * 4ULL + x.codes.size() * 2ULL + tiled.entries.size() * 4ULL +
                       tiled.begin.size() * 8ULL + (256ULL << 20);
  const size_t per_slot = static_cast<size_t>(n) * 4ULL + static_cast<size_t>(f) * 12ULL +
                          static_cast<size_t>(deepest) * eval_per_node * sizeof(SplitOut) + bins_per_slot * 12ULL +
                          1024ULL;
  if (budget <= fixed + 32ULL * per_slot) {
    Log::Warning("ManyTargetMetal: problem (%d rows x %d features) exceeds GPU memory budget; falling back to CPU.",
                 n, f);
    BoostCPU(x, y, p, out_importance, out_trees);
    return;
  }

  const int wanted = p.max_concurrent_targets > 0 ? p.max_concurrent_targets
                     : (tiled.tiles > 0 ? kSlotsTiled : kSlotsFewRows);
  size_t slots_sz = std::min<size_t>((budget - fixed) / per_slot, static_cast<size_t>(wanted));
  const size_t max_buf_len = ctx.MaxBufferLength();
  if (max_buf_len > 0 && static_cast<size_t>(n) * 4ULL > 0) {
    slots_sz = std::min<size_t>(slots_sz, max_buf_len / (static_cast<size_t>(n) * 4ULL));
  }
  int slots = static_cast<int>(std::min<size_t>(slots_sz, static_cast<size_t>(INT32_MAX)));
  slots = std::max(32, std::min(slots, (num_targets + 31) / 32 * 32) / 32 * 32);

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    id<MTLComputePipelineState> pso_scan = GetPSO("mt_scan");
    id<MTLComputePipelineState> pso_tile = (tiled.tiles > 0) ? GetPSO("mt_tile") : nil;
    id<MTLComputePipelineState> pso_bin = (tiled.tiles > 0) ? GetPSO("mt_bin") : nil;
    id<MTLComputePipelineState> pso_pick = GetPSO("mt_pick");
    id<MTLComputePipelineState> pso_route = (depth > 1) ? GetPSO("mt_route") : nil;
    id<MTLComputePipelineState> pso_advance = GetPSO("mt_advance");
    id<MTLComputePipelineState> pso_load = GetPSO("mt_load");
    id<MTLComputePipelineState> pso_root = GetPSO("mt_root");
    id<MTLComputePipelineState> pso_collect = GetPSO("mt_collect");

    id<MTLBuffer> buf_entries = UploadShared(dev, x.entries.data(), x.entries.size());
    id<MTLBuffer> buf_codes = UploadShared(dev, x.codes.data(), x.codes.size());
    id<MTLBuffer> buf_lo_begin = UploadShared(dev, x.lo_begin.data(), static_cast<size_t>(f));
    id<MTLBuffer> buf_lo_end = UploadShared(dev, x.lo_end.data(), static_cast<size_t>(f));
    id<MTLBuffer> buf_hi_end = UploadShared(dev, x.hi_end.data(), static_cast<size_t>(f));
    id<MTLBuffer> buf_num_values = UploadShared(dev, tiled.num_values.data(), static_cast<size_t>(f));
    id<MTLBuffer> buf_common_value = UploadShared(dev, tiled.common_value.data(), static_cast<size_t>(f));

    id<MTLBuffer> buf_tile_entries = nil;
    id<MTLBuffer> buf_tile_begin = nil;
    id<MTLBuffer> buf_bin_grad = nil;
    id<MTLBuffer> buf_bin_count = nil;
    if (tiled.tiles > 0) {
      buf_tile_entries = UploadShared(dev, tiled.entries.data(), tiled.entries.size());
      buf_tile_begin = UploadShared(dev, tiled.begin.data(), tiled.begin.size());
      buf_bin_grad = AllocSharedZero(dev, bins_per_slot * static_cast<size_t>(slots) * sizeof(int64_t));
      buf_bin_count = AllocSharedZero(dev, bins_per_slot * static_cast<size_t>(slots) * sizeof(int32_t));
    }

    id<MTLBuffer> buf_words = AllocShared(dev, static_cast<size_t>(n) * static_cast<size_t>(slots) * sizeof(float));
    id<MTLBuffer> buf_node_grad = AllocSharedZero(dev, 16ULL * static_cast<size_t>(slots) * sizeof(float));
    id<MTLBuffer> buf_node_count = AllocSharedZero(dev, 16ULL * static_cast<size_t>(slots) * sizeof(int32_t));
    id<MTLBuffer> buf_found = AllocShared(
        dev, static_cast<size_t>(deepest) * static_cast<size_t>(eval_per_node) * static_cast<size_t>(slots) * sizeof(SplitOut));
    id<MTLBuffer> buf_splits = AllocShared(
        dev, 8ULL * static_cast<size_t>(depth) * static_cast<size_t>(slots) * sizeof(NodeSplit));
    id<MTLBuffer> buf_importance = AllocSharedZero(
        dev, static_cast<size_t>(slots) * static_cast<size_t>(f) * 2ULL * sizeof(float));
    id<MTLBuffer> buf_self = AllocShared(dev, static_cast<size_t>(slots) * sizeof(int32_t));
    id<MTLBuffer> buf_active = AllocSharedZero(dev, static_cast<size_t>(slots) * sizeof(uint8_t));
    id<MTLBuffer> buf_root_count = AllocSharedZero(dev, static_cast<size_t>(slots) * sizeof(int32_t));
    id<MTLBuffer> buf_slot_key = AllocSharedZero(dev, static_cast<size_t>(slots) * sizeof(uint64_t));
    id<MTLBuffer> buf_sum_grad = AllocSharedZero(dev, static_cast<size_t>(slots) * sizeof(int64_t));
    id<MTLBuffer> buf_sum_oob = AllocSharedZero(dev, static_cast<size_t>(slots) * sizeof(int64_t));
    id<MTLBuffer> buf_cnt_bag = AllocSharedZero(dev, static_cast<size_t>(slots) * sizeof(int32_t));
    id<MTLBuffer> buf_cnt_oob = AllocSharedZero(dev, static_cast<size_t>(slots) * sizeof(int32_t));
    id<MTLBuffer> buf_trees = AllocSharedZero(dev, static_cast<size_t>(slots) * sizeof(int32_t));
    id<MTLBuffer> buf_oob_mean = AllocSharedZero(dev, static_cast<size_t>(slots) * sizeof(float));
    id<MTLBuffer> buf_finished = AllocShared(dev, static_cast<size_t>(slots) * static_cast<size_t>(f) * sizeof(float));
    id<MTLBuffer> buf_finished_scale = AllocShared(dev, static_cast<size_t>(slots) * sizeof(float));
    id<MTLBuffer> buf_finished_slot = AllocShared(dev, static_cast<size_t>(slots) * sizeof(int32_t));

    const int stage_cap = std::max(
        1, std::min(slots, static_cast<int>((size_t{256} << 20) / std::max<size_t>(1, static_cast<size_t>(n) * 4ULL))));
    id<MTLBuffer> buf_staged = AllocShared(dev, static_cast<size_t>(stage_cap) * static_cast<size_t>(n) * sizeof(float));
    id<MTLBuffer> buf_slot_of = AllocShared(dev, static_cast<size_t>(stage_cap) * sizeof(int32_t));

    std::fill_n(out_importance, static_cast<size_t>(base_targets) * static_cast<size_t>(f), 0.0f);
    if (out_trees != nullptr) {
      std::fill_n(out_trees, base_targets, 0);
    }

    const uint32_t keep = p.subsample >= 1.0 ? 0xffffffffu : static_cast<uint32_t>(p.subsample * 4294967296.0);
    const int window = p.early_stop_window;
    const bool stopping = window > 0 && p.subsample < 1.0;

    std::vector<int> target_of(static_cast<size_t>(slots), -1);
    std::vector<int> trees(static_cast<size_t>(slots), 0);
    std::vector<double> history(static_cast<size_t>(slots) * static_cast<size_t>(std::max(window, 1)), 0.0);

    int32_t* self_ptr = reinterpret_cast<int32_t*>(buf_self.contents);
    uint8_t* active_ptr = reinterpret_cast<uint8_t*>(buf_active.contents);
    uint64_t* key_ptr = reinterpret_cast<uint64_t*>(buf_slot_key.contents);
    int32_t* trees_ptr = reinterpret_cast<int32_t*>(buf_trees.contents);
    const float* oob_ptr = reinterpret_cast<const float*>(buf_oob_mean.contents);
    float* staged_ptr = reinterpret_cast<float*>(buf_staged.contents);
    int32_t* slot_of_ptr = reinterpret_cast<int32_t*>(buf_slot_of.contents);

    int next_target = 0;
    int running = 0;
    const int groups = slots / 32;
    const int row_blocks = (n + kRowsPerBlock - 1) / kRowsPerBlock;
    const int slot_blocks = (slots + 255) / 256;

    BoostDispatchParams dp{};
    dp.n = n;
    dp.f = f;
    dp.b = slots;
    dp.half_bits = half_bits;
    dp.per_node = per_node;
    dp.eval_per_node = eval_per_node;
    dp.tiles = tiled.tiles;
    dp.bins = tiled.bins;
    dp.level = 0;
    dp.last_level = depth - 1;
    dp.keep = keep;
    dp.rate = static_cast<float>(p.learning_rate);
    dp.seed = p.seed;
    dp.step = 0;

    const auto refill = [&](const std::vector<int>& empty) {
      size_t done = 0;
      while (done < empty.size() && next_target < num_targets) {
        const int count = static_cast<int>(std::min<size_t>(
            {empty.size() - done, static_cast<size_t>(stage_cap), static_cast<size_t>(num_targets - next_target)}));
        for (int i = 0; i < count; ++i) {
          const int s = empty[done + static_cast<size_t>(i)];
          const int t = next_target + i;
          target_of[static_cast<size_t>(s)] = t;
          trees[static_cast<size_t>(s)] = 0;
          self_ptr[s] = y.self_feature(t % base_targets);
          active_ptr[s] = 1u;
          key_ptr[s] = KeyHost(p.seed, 0x7a26e7ULL, static_cast<uint64_t>(t));
          slot_of_ptr[i] = s;
        }
        OMP_INIT_EX();
#pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
        for (int i = 0; i < count; ++i) {
          OMP_LOOP_EX_BEGIN();
          y.Standardized((next_target + i) % base_targets, staged_ptr + static_cast<size_t>(i) * static_cast<size_t>(n));
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso_load];
          [enc setBuffer:buf_staged offset:0 atIndex:0];
          [enc setBuffer:buf_slot_of offset:0 atIndex:1];
          [enc setBuffer:buf_slot_key offset:0 atIndex:2];
          [enc setBuffer:buf_words offset:0 atIndex:3];
          [enc setBuffer:buf_sum_grad offset:0 atIndex:4];
          [enc setBuffer:buf_cnt_bag offset:0 atIndex:5];
          [enc setBytes:&dp length:sizeof(dp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc endEncoding];
          CommitAndWait(cb, "mt_load");
        }
        next_target += count;
        done += static_cast<size_t>(count);
        running += count;
      }
    };

    std::vector<int> empty(static_cast<size_t>(slots));
    for (int s = 0; s < slots; ++s) {
      empty[static_cast<size_t>(s)] = s;
    }
    refill(empty);

    // Initial root reduction for loaded targets.
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso_root];
      [enc setBuffer:buf_active offset:0 atIndex:0];
      [enc setBuffer:buf_sum_grad offset:0 atIndex:1];
      [enc setBuffer:buf_sum_oob offset:0 atIndex:2];
      [enc setBuffer:buf_cnt_bag offset:0 atIndex:3];
      [enc setBuffer:buf_cnt_oob offset:0 atIndex:4];
      [enc setBuffer:buf_node_grad offset:0 atIndex:5];
      [enc setBuffer:buf_node_count offset:0 atIndex:6];
      [enc setBuffer:buf_root_count offset:0 atIndex:7];
      [enc setBuffer:buf_oob_mean offset:0 atIndex:8];
      [enc setBytes:&dp length:sizeof(dp) atIndex:9];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(slot_blocks), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      CommitAndWait(cb, "mt_root_init");
    }

    std::vector<uint8_t> active_saved(static_cast<size_t>(slots), 0u);
    for (uint64_t step = 0; running > 0; ++step) {
      std::memcpy(trees_ptr, trees.data(), static_cast<size_t>(slots) * sizeof(int32_t));
      dp.step = step;

      @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int level = 0; level < depth; ++level) {
          dp.level = level;
          const NSUInteger level_items = static_cast<NSUInteger>(groups) *
                                         static_cast<NSUInteger>(eval_per_node << level);
          if (tiled.tiles > 0) {
            [enc setComputePipelineState:pso_tile];
            [enc setBuffer:buf_tile_entries offset:0 atIndex:0];
            [enc setBuffer:buf_tile_begin offset:0 atIndex:1];
            [enc setBuffer:buf_codes offset:0 atIndex:2];
            [enc setBuffer:buf_words offset:0 atIndex:3];
            [enc setBuffer:buf_node_count offset:0 atIndex:4];
            [enc setBuffer:buf_active offset:0 atIndex:5];
            [enc setBuffer:buf_num_values offset:0 atIndex:6];
            [enc setBuffer:buf_bin_grad offset:0 atIndex:7];
            [enc setBuffer:buf_bin_count offset:0 atIndex:8];
            [enc setBytes:&dp length:sizeof(dp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(level_items * static_cast<NSUInteger>(tiled.tiles), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:pso_bin];
            [enc setBuffer:buf_node_grad offset:0 atIndex:0];
            [enc setBuffer:buf_node_count offset:0 atIndex:1];
            [enc setBuffer:buf_self offset:0 atIndex:2];
            [enc setBuffer:buf_active offset:0 atIndex:3];
            [enc setBuffer:buf_num_values offset:0 atIndex:4];
            [enc setBuffer:buf_common_value offset:0 atIndex:5];
            [enc setBuffer:buf_bin_grad offset:0 atIndex:6];
            [enc setBuffer:buf_bin_count offset:0 atIndex:7];
            [enc setBuffer:buf_found offset:0 atIndex:8];
            [enc setBytes:&dp length:sizeof(dp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(level_items, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
          if (tiled.tiles == 0 || !tiled.all) {
            [enc setComputePipelineState:pso_scan];
            [enc setBuffer:buf_entries offset:0 atIndex:0];
            [enc setBuffer:buf_lo_begin offset:0 atIndex:1];
            [enc setBuffer:buf_lo_end offset:0 atIndex:2];
            [enc setBuffer:buf_hi_end offset:0 atIndex:3];
            [enc setBuffer:buf_words offset:0 atIndex:4];
            [enc setBuffer:buf_node_grad offset:0 atIndex:5];
            [enc setBuffer:buf_node_count offset:0 atIndex:6];
            [enc setBuffer:buf_self offset:0 atIndex:7];
            [enc setBuffer:buf_active offset:0 atIndex:8];
            [enc setBuffer:buf_num_values offset:0 atIndex:9];
            [enc setBuffer:buf_found offset:0 atIndex:10];
            [enc setBytes:&dp length:sizeof(dp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(level_items, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }

          [enc setComputePipelineState:pso_pick];
          [enc setBuffer:buf_entries offset:0 atIndex:0];
          [enc setBuffer:buf_lo_begin offset:0 atIndex:1];
          [enc setBuffer:buf_codes offset:0 atIndex:2];
          [enc setBuffer:buf_node_grad offset:0 atIndex:3];
          [enc setBuffer:buf_node_count offset:0 atIndex:4];
          [enc setBuffer:buf_found offset:0 atIndex:5];
          [enc setBuffer:buf_splits offset:0 atIndex:6];
          [enc setBuffer:buf_importance offset:0 atIndex:7];
          [enc setBuffer:buf_active offset:0 atIndex:8];
          [enc setBuffer:buf_root_count offset:0 atIndex:9];
          [enc setBuffer:buf_num_values offset:0 atIndex:10];
          [enc setBuffer:buf_self offset:0 atIndex:11];
          [enc setBytes:&dp length:sizeof(dp) atIndex:12];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(slot_blocks), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          if (level + 1 < depth) {
            [enc setComputePipelineState:pso_route];
            [enc setBuffer:buf_codes offset:0 atIndex:0];
            [enc setBuffer:buf_splits offset:0 atIndex:1];
            [enc setBuffer:buf_active offset:0 atIndex:2];
            [enc setBuffer:buf_words offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(groups),
                                                  static_cast<NSUInteger>(row_blocks), 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
        }

        [enc setComputePipelineState:pso_advance];
        [enc setBuffer:buf_codes offset:0 atIndex:0];
        [enc setBuffer:buf_splits offset:0 atIndex:1];
        [enc setBuffer:buf_node_grad offset:0 atIndex:2];
        [enc setBuffer:buf_node_count offset:0 atIndex:3];
        [enc setBuffer:buf_active offset:0 atIndex:4];
        [enc setBuffer:buf_slot_key offset:0 atIndex:5];
        [enc setBuffer:buf_trees offset:0 atIndex:6];
        [enc setBuffer:buf_words offset:0 atIndex:7];
        [enc setBuffer:buf_sum_grad offset:0 atIndex:8];
        [enc setBuffer:buf_sum_oob offset:0 atIndex:9];
        [enc setBuffer:buf_cnt_bag offset:0 atIndex:10];
        [enc setBuffer:buf_cnt_oob offset:0 atIndex:11];
        [enc setBytes:&dp length:sizeof(dp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(groups),
                                              static_cast<NSUInteger>(row_blocks), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:pso_root];
        [enc setBuffer:buf_active offset:0 atIndex:0];
        [enc setBuffer:buf_sum_grad offset:0 atIndex:1];
        [enc setBuffer:buf_sum_oob offset:0 atIndex:2];
        [enc setBuffer:buf_cnt_bag offset:0 atIndex:3];
        [enc setBuffer:buf_cnt_oob offset:0 atIndex:4];
        [enc setBuffer:buf_node_grad offset:0 atIndex:5];
        [enc setBuffer:buf_node_count offset:0 atIndex:6];
        [enc setBuffer:buf_root_count offset:0 atIndex:7];
        [enc setBuffer:buf_oob_mean offset:0 atIndex:8];
        [enc setBytes:&dp length:sizeof(dp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(slot_blocks), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        CommitAndWait(cb, "mt_step");
      }

      empty.clear();
      for (int s = 0; s < slots; ++s) {
        if (active_ptr[s] == 0u) continue;
        if (stopping) {
          history[static_cast<size_t>(s) * static_cast<size_t>(window) +
                  static_cast<size_t>(trees[static_cast<size_t>(s)] % window)] = oob_ptr[s];
        }
        ++trees[static_cast<size_t>(s)];
        bool stop = (trees[static_cast<size_t>(s)] >= p.num_trees);
        if (!stop && stopping && trees[static_cast<size_t>(s)] >= window) {
          double sum = 0.0;
          for (int i = 0; i < window; ++i) {
            sum += history[static_cast<size_t>(s) * static_cast<size_t>(window) + static_cast<size_t>(i)];
          }
          stop = (sum < 0.0);
        }
        if (stop) {
          empty.push_back(s);
        }
      }
      if (empty.empty()) continue;

      const int count = static_cast<int>(empty.size());
      int32_t* fin_slot_ptr = reinterpret_cast<int32_t*>(buf_finished_slot.contents);
      float* fin_scale_ptr = reinterpret_cast<float*>(buf_finished_scale.contents);
      for (int i = 0; i < count; ++i) {
        fin_slot_ptr[i] = empty[static_cast<size_t>(i)];
        fin_scale_ptr[i] = static_cast<float>(
            static_cast<double>(trees[static_cast<size_t>(empty[static_cast<size_t>(i)])]) / p.num_repeats);
      }

      @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_collect];
        [enc setBuffer:buf_importance offset:0 atIndex:0];
        [enc setBuffer:buf_finished_slot offset:0 atIndex:1];
        [enc setBuffer:buf_finished_scale offset:0 atIndex:2];
        [enc setBuffer:buf_finished offset:0 atIndex:3];
        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        CommitAndWait(cb, "mt_collect");
      }

      const float* fin_ptr = reinterpret_cast<const float*>(buf_finished.contents);
      for (int j = 0; j < count; ++j) {
        const int s = empty[static_cast<size_t>(j)];
        const int t = target_of[static_cast<size_t>(s)] % base_targets;
        const float* in = fin_ptr + static_cast<size_t>(j) * static_cast<size_t>(f);
        float* out = out_importance + static_cast<size_t>(t) * static_cast<size_t>(f);
        for (int i = 0; i < f; ++i) {
          out[i] += in[i];
        }
        if (out_trees != nullptr) {
          out_trees[t] += trees[static_cast<size_t>(s)];
        }
        active_ptr[s] = 0u;
        --running;
      }

      refill(empty);

      if (next_target > 0) {
        bool any = false;
        std::memcpy(active_saved.data(), active_ptr, static_cast<size_t>(slots));
        std::memset(active_ptr, 0, static_cast<size_t>(slots));
        for (const int s : empty) {
          if (active_saved[static_cast<size_t>(s)] != 0u) {
            active_ptr[s] = 1u;
            any = true;
          }
        }
        if (any) {
          @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_root];
            [enc setBuffer:buf_active offset:0 atIndex:0];
            [enc setBuffer:buf_sum_grad offset:0 atIndex:1];
            [enc setBuffer:buf_sum_oob offset:0 atIndex:2];
            [enc setBuffer:buf_cnt_bag offset:0 atIndex:3];
            [enc setBuffer:buf_cnt_oob offset:0 atIndex:4];
            [enc setBuffer:buf_node_grad offset:0 atIndex:5];
            [enc setBuffer:buf_node_count offset:0 atIndex:6];
            [enc setBuffer:buf_root_count offset:0 atIndex:7];
            [enc setBuffer:buf_oob_mean offset:0 atIndex:8];
            [enc setBytes:&dp length:sizeof(dp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(slot_blocks), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            CommitAndWait(cb, "mt_root_refill");
          }
        }
        std::memcpy(active_ptr, active_saved.data(), static_cast<size_t>(slots));
      }
    }
  }
}

void ForestMetal(const RankedFeatures& x, const TargetSource& y, const Params& p,
                 float* out_importance, int* out_trees) {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("ManyTargetMetal: no usable Apple Metal GPU device is available");
  }

  const int n = x.num_rows;
  const int f = x.num_features;
  const int num_targets = y.num_targets();
  const int smem_n = (n + 3) & ~3;
  // Separate threadgroup slots:
  //   slot 0: q (4*smem_n) + imp (4*f) + rows/tmp (4*smem_n) + perm (2*(f+(f&1))) + weight (smem_n) + small (384) + stack (96)
  //   slot 1: bin_sum (4*smem_n)
  //   slot 2: bin_cnt (4*smem_n)
  const size_t align16 = 16;
  const size_t slot0_raw = static_cast<size_t>(smem_n) * 9ULL + static_cast<size_t>(f) * 6ULL +
                           static_cast<size_t>(f & 1) * 2ULL + 96ULL * 4ULL + 24ULL * 4ULL + 16ULL;
  const size_t slot0 = (slot0_raw + align16 - 1) & ~(align16 - 1);
  const size_t slot1 = (static_cast<size_t>(smem_n) * 4ULL + align16 - 1) & ~(align16 - 1);
  const size_t slot2 = slot1;
  const size_t total_tg = slot0 + slot1 + slot2;

  if (n > 65535 || f > 65535 || total_tg > kMaxMetalTGMemBytes) {
    Log::Warning("ManyTargetMetal: forest shape (%d rows x %d features) needs %zu bytes of threadgroup "
                 "memory (Apple Silicon limit %zu); falling back to CPU.",
                 n, f, total_tg, kMaxMetalTGMemBytes);
    ForestCPU(x, y, p, out_importance, out_trees);
    return;
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();
    id<MTLComputePipelineState> pso_forest = GetPSO("mt_forest");

    id<MTLBuffer> buf_codes = UploadShared(dev, x.codes.data(), x.codes.size());
    id<MTLBuffer> buf_targets = AllocShared(dev, static_cast<size_t>(num_targets) * static_cast<size_t>(n) * sizeof(float));
    id<MTLBuffer> buf_max_abs = AllocShared(dev, static_cast<size_t>(num_targets) * sizeof(float));
    id<MTLBuffer> buf_self = AllocShared(dev, static_cast<size_t>(num_targets) * sizeof(int32_t));
    id<MTLBuffer> buf_importance = AllocSharedZero(
        dev, static_cast<size_t>(num_targets) * static_cast<size_t>(f) * sizeof(int64_t));

    float* targets_ptr = reinterpret_cast<float*>(buf_targets.contents);
    float* max_abs_ptr = reinterpret_cast<float*>(buf_max_abs.contents);
    int32_t* self_ptr = reinterpret_cast<int32_t*>(buf_self.contents);

    OMP_INIT_EX();
#pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
    for (int t = 0; t < num_targets; ++t) {
      OMP_LOOP_EX_BEGIN();
      float* col = targets_ptr + static_cast<size_t>(t) * static_cast<size_t>(n);
      y.Standardized(t, col);
      self_ptr[t] = y.self_feature(t);
      float m = 1e-30f;
      for (int i = 0; i < n; ++i) {
        m = std::max(m, std::fabs(col[i]));
      }
      max_abs_ptr[t] = m;
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    ForestDispatchParams fp{};
    fp.n = n;
    fp.f = f;
    fp.tries = std::max(1, std::min(f, static_cast<int>(p.feature_fraction * f)));
    fp.trees = p.num_trees;
    fp.smem_n = smem_n;
    fp.seed = p.seed;

    // Cap per-CB tree dispatches to keep GPU command buffers responsive and avoid watchdog timeouts.
    const int per_launch = std::max(1, 4096 / std::max(1, p.num_trees));
    const size_t imp_elems = static_cast<size_t>(num_targets) * static_cast<size_t>(f);
    std::fill_n(out_importance, imp_elems, 0.0f);

    const int64_t* imp_ptr = reinterpret_cast<const int64_t*>(buf_importance.contents);
    for (int repeat = 0; repeat < p.num_repeats; ++repeat) {
      fp.key_offset = static_cast<int64_t>(repeat) * static_cast<int64_t>(num_targets);
      std::memset(buf_importance.contents, 0, imp_elems * sizeof(int64_t));
      for (int t = 0; t < num_targets; t += per_launch) {
        fp.first_target = t;
        const int batch_t = std::min(per_launch, num_targets - t);
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso_forest];
          [enc setBuffer:buf_codes offset:0 atIndex:0];
          [enc setBuffer:buf_targets offset:0 atIndex:1];
          [enc setBuffer:buf_max_abs offset:0 atIndex:2];
          [enc setBuffer:buf_self offset:0 atIndex:3];
          [enc setBuffer:buf_importance offset:0 atIndex:4];
          [enc setBytes:&fp length:sizeof(fp) atIndex:5];
          [enc setThreadgroupMemoryLength:slot0 atIndex:0];
          [enc setThreadgroupMemoryLength:slot1 atIndex:1];
          [enc setThreadgroupMemoryLength:slot2 atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(p.num_trees),
                                                static_cast<NSUInteger>(batch_t), 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          [enc endEncoding];
          CommitAndWait(cb, "mt_forest");
        }
      }

#pragma omp parallel for schedule(static) num_threads(OMP_NUM_THREADS())
      for (int t = 0; t < num_targets; ++t) {
        double sum = 0.0;
        const int64_t* in = imp_ptr + static_cast<size_t>(t) * static_cast<size_t>(f);
        for (int i = 0; i < f; ++i) {
          sum += static_cast<double>(in[i]);
        }
        if (sum > 0.0) {
          for (int i = 0; i < f; ++i) {
            out_importance[static_cast<size_t>(t) * static_cast<size_t>(f) + static_cast<size_t>(i)] +=
                static_cast<float>(static_cast<double>(in[i]) / sum / static_cast<double>(p.num_repeats));
          }
        }
      }
    }
    if (out_trees != nullptr) {
      std::fill_n(out_trees, num_targets, p.num_trees * p.num_repeats);
    }
  }
}

}  // namespace many_target
}  // namespace Falcata

#endif  // USE_METAL
