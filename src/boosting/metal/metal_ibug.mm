/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Apple Silicon Metal GPU backend for IBUG (Instance-Based Uncertainty for GBDT).
 * Zero-atomic exact tree-order leaf affinity accumulation, exact 8-bit radix-select top-k,
 * in-kernel GPU top-k ordering, and device-resident 0-ULP IEEE-754 binary64 moment reductions
 * (keeping neighbor intermediates in Private GPU memory for Predict and Calibrate).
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
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "../../metal/metal_context.hpp"
#include "../ibug.hpp"

namespace Falcata {

namespace {

constexpr int32_t kIBUGMetalThreads = 256;
constexpr int32_t kIBUGMetalMaxChunkRows = 512;
constexpr size_t kIBUGMetalTargetWorkspaceBytes = 128ULL * 1024ULL * 1024ULL;
constexpr size_t kIBUGMetalMaxCalibTopKBytes = 128ULL * 1024ULL * 1024ULL;

struct alignas(16) MetalIBUGParams {
  int32_t batch_size;
  int32_t num_train;
  int32_t num_trees;
  int32_t k;
};
static_assert(sizeof(MetalIBUGParams) == 16, "MetalIBUGParams must be 16 bytes");

struct alignas(16) MetalIBUGMomentParams {
  int32_t batch_size;
  int32_t k_stride;
  int32_t kc;
  uint32_t flags;  // bit 0: normalized, bit 1: weighted
};
static_assert(sizeof(MetalIBUGMomentParams) == 16, "MetalIBUGMomentParams must be 16 bytes");

id<MTLBuffer> MakeSharedIBUGBuf(id<MTLDevice> dev, const void* src, size_t bytes, const char* label) {
  const size_t alloc = std::max<size_t>(16, bytes);
  id<MTLBuffer> buf = [dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
  if (buf == nil) {
    Log::Fatal("IBUGIndex Metal: failed to allocate %zu-byte buffer for %s.", alloc, label);
  }
  if (bytes > 0 && src != nullptr) {
    std::memcpy([buf contents], src, bytes);
  } else {
    std::memset([buf contents], 0, alloc);
  }
  return buf;
}

void CheckIBUGCmd(id<MTLCommandBuffer> cmd, const char* where) {
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    const char* err = (cmd.error != nil && cmd.error.localizedDescription != nil)
                          ? [cmd.error.localizedDescription UTF8String]
                          : "unknown Metal execution error";
    Log::Fatal("IBUGIndex Metal (%s): command buffer failed: %s", where, err);
  }
}

static const char* const kIBUGMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint kIBUGThreads = 256u;

struct MetalIBUGParams {
  int batch_size;
  int num_train;
  int num_trees;
  int k;
};

struct MetalIBUGMomentParams {
  int batch_size;
  int k_stride;
  int kc;
  uint flags;
};

// ---- Pure-integer 0-ULP IEEE-754 binary64 arithmetic (round-to-nearest-even) ----
constant ulong F64_SIGN = 0x8000000000000000UL;
constant ulong F64_ABS  = 0x7FFFFFFFFFFFFFFFUL;
constant ulong F64_EXP  = 0x7FF0000000000000UL;
constant ulong F64_FRAC = 0x000FFFFFFFFFFFFFUL;
constant ulong F64_INF  = 0x7FF0000000000000UL;
constant ulong F64_QNAN = 0x7FF8000000000000UL;
constant ulong F64_ONE  = 0x3FF0000000000000UL;
constant ulong F64_EPS12 = 0x3D719799812DEA11UL;  // 1e-12

inline bool f64_is_nan(ulong a) { return (a & F64_ABS) > F64_INF; }
inline bool f64_is_inf(ulong a) { return (a & F64_ABS) == F64_INF; }
inline bool f64_is_zero(ulong a) { return (a & F64_ABS) == 0UL; }
inline ulong f64_abs(ulong a) { return a & F64_ABS; }
inline ulong f64_neg(ulong a) { return a ^ F64_SIGN; }

inline bool f64_lt(ulong a, ulong b) {
  if (f64_is_nan(a) || f64_is_nan(b)) return false;
  if (f64_is_zero(a) && f64_is_zero(b)) return false;
  bool sa = (a & F64_SIGN) != 0UL;
  bool sb = (b & F64_SIGN) != 0UL;
  if (sa != sb) return sa;
  return sa ? (a > b) : (a < b);
}
inline bool f64_gt(ulong a, ulong b) { return f64_lt(b, a); }

inline ulong f64_from_u32(uint x) {
  if (x == 0u) return 0UL;
  int lz = int(clz(x));
  int e = 31 - lz;
  ulong mant = (ulong(x) << uint(52 - e)) & F64_FRAC;
  return (ulong(1023 + e) << 52) | mant;
}

inline ulong f64_from_f32_bits(uint bits) {
  ulong sign = ulong(bits >> 31) << 63;
  uint e = (bits >> 23) & 0xFFu;
  uint f = bits & 0x007FFFFFu;
  if (e == 0xFFu) {
    return (f == 0u) ? (sign | F64_INF) : (sign | F64_QNAN | (ulong(f) << 29));
  }
  if (e == 0u) {
    if (f == 0u) return sign;
    int lz = int(clz(f)) - 9;
    int exp64 = 1023 - 126 - (lz + 1);
    ulong m = (ulong(f) << uint(lz + 1)) & 0x007FFFFFUL;
    return sign | (ulong(exp64) << 52) | (m << 29);
  }
  return sign | (ulong(int(e) + (1023 - 127)) << 52) | (ulong(f) << 29);
}

inline ulong f64_pack_round(ulong sign, int exp_unbiased, ulong sig, bool sticky) {
  if (sig == 0UL) return sign;
  int lz = int(clz(sig));
  if (lz < 8) {
    int sh = 8 - lz;
    ulong lost = sig & ((1UL << uint(sh)) - 1UL);
    sticky = sticky || (lost != 0UL);
    sig >>= uint(sh);
    exp_unbiased += sh;
  } else if (lz > 8) {
    int sh = lz - 8;
    sig <<= uint(sh);
    exp_unbiased -= sh;
  }
  int biased = exp_unbiased + 1023;
  if (biased <= 0) {
    int rsh = 1 - biased;
    if (rsh >= 63) {
      sticky = sticky || (sig != 0UL);
      sig = 0UL;
    } else {
      ulong lost = sig & ((1UL << uint(rsh)) - 1UL);
      sticky = sticky || (lost != 0UL);
      sig >>= uint(rsh);
    }
    biased = 0;
  }
  ulong round_bits = (sig & 7UL) | (sticky ? 1UL : 0UL);
  ulong mant = sig >> 3;
  if (round_bits > 4UL || (round_bits == 4UL && (mant & 1UL) != 0UL)) {
    mant += 1UL;
    if (biased == 0) {
      if (mant == (1UL << 52)) biased = 1;
    } else if (mant == (1UL << 53)) {
      mant >>= 1;
      biased += 1;
    }
  }
  if (biased >= 2047) return sign | F64_INF;
  if (biased == 0) return sign | (mant & F64_FRAC);
  return sign | (ulong(biased) << 52) | (mant & F64_FRAC);
}

inline void f64_unpack(ulong a, thread int& exp_u, thread ulong& sig53) {
  int e = int((a >> 52) & 0x7FFUL);
  ulong f = a & F64_FRAC;
  if (e == 0) {
    int lz = int(clz(f)) - 11;
    sig53 = f << uint(lz);
    exp_u = -1022 - lz;
  } else {
    sig53 = (1UL << 52) | f;
    exp_u = e - 1023;
  }
}

inline ulong f64_add(ulong a, ulong b) {
  if (f64_is_nan(a) || f64_is_nan(b)) return F64_QNAN;
  ulong sa = a & F64_SIGN;
  ulong sb = b & F64_SIGN;
  if (f64_is_inf(a)) {
    if (f64_is_inf(b) && sa != sb) return F64_QNAN;
    return a;
  }
  if (f64_is_inf(b)) return b;
  if (f64_is_zero(a)) {
    if (f64_is_zero(b)) return (sa & sb);
    return b;
  }
  if (f64_is_zero(b)) return a;
  if ((a & F64_ABS) < (b & F64_ABS)) {
    ulong t = a; a = b; b = t;
    ulong ts = sa; sa = sb; sb = ts;
  }
  int ea, eb;
  ulong ma, mb;
  f64_unpack(a, ea, ma);
  f64_unpack(b, eb, mb);
  int diff = ea - eb;
  ulong ma_ext = ma << 3;
  ulong mb_ext = mb << 3;
  bool sticky = false;
  if (diff >= 60) {
    sticky = (mb_ext != 0UL);
    mb_ext = 0UL;
  } else if (diff > 0) {
    ulong lost = mb_ext & ((1UL << uint(diff)) - 1UL);
    sticky = (lost != 0UL);
    mb_ext >>= uint(diff);
  }
  if (sa == sb) {
    return f64_pack_round(sa, ea, ma_ext + mb_ext, sticky);
  } else {
    ulong res = ma_ext - mb_ext - (sticky ? 1UL : 0UL);
    if (res == 0UL && !sticky) return 0UL;
    return f64_pack_round(sa, ea, res, sticky);
  }
}

inline ulong f64_sub(ulong a, ulong b) { return f64_add(a, f64_neg(b)); }

inline ulong f64_mul(ulong a, ulong b) {
  if (f64_is_nan(a) || f64_is_nan(b)) return F64_QNAN;
  ulong sign = (a ^ b) & F64_SIGN;
  if (f64_is_inf(a) || f64_is_inf(b)) {
    if (f64_is_zero(a) || f64_is_zero(b)) return F64_QNAN;
    return sign | F64_INF;
  }
  if (f64_is_zero(a) || f64_is_zero(b)) return sign;
  int ea, eb;
  ulong ma, mb;
  f64_unpack(a, ea, ma);
  f64_unpack(b, eb, mb);
  ulong a_sh = ma << 11;
  ulong b_sh = mb << 11;
  ulong hi = mulhi(a_sh, b_sh);
  ulong lo = a_sh * b_sh;
  bool top_bit = (hi & (1UL << 63)) != 0UL;
  int shift = top_bit ? 8 : 7;
  int exp_u = ea + eb + (top_bit ? 1 : 0);
  ulong sig = hi >> uint(shift);
  bool sticky = ((hi & ((1UL << uint(shift)) - 1UL)) != 0UL) || (lo != 0UL);
  return f64_pack_round(sign, exp_u, sig, sticky);
}

inline ulong f64_div(ulong a, ulong b) {
  if (f64_is_nan(a) || f64_is_nan(b)) return F64_QNAN;
  ulong sign = (a ^ b) & F64_SIGN;
  if (f64_is_inf(a)) return f64_is_inf(b) ? F64_QNAN : (sign | F64_INF);
  if (f64_is_inf(b)) return sign;
  if (f64_is_zero(b)) return f64_is_zero(a) ? F64_QNAN : (sign | F64_INF);
  if (f64_is_zero(a)) return sign;
  int ea, eb;
  ulong ma, mb;
  f64_unpack(a, ea, ma);
  f64_unpack(b, eb, mb);
  int exp_u = ea - eb;
  if (ma < mb) {
    ma <<= 1;
    exp_u -= 1;
  }
  ulong rem = ma;
  ulong q = 0UL;
  for (int i = 0; i < 56; ++i) {
    q <<= 1;
    if (rem >= mb) {
      rem -= mb;
      q |= 1UL;
    }
    rem <<= 1;
  }
  return f64_pack_round(sign, exp_u, q, rem != 0UL);
}

inline bool ibug_pair_before(uint ka, int ra, uint kb, int rb) {
  return (ka > kb) || (ka == kb && ra < rb);
}

inline long ibug_lookup_leaf(device const long* tree_leaf_offset,
                             device const int* tree_leaf_ids,
                             device const uchar* tree_is_dense,
                             int t,
                             int leaf) {
  if (leaf < 0) return -1L;
  long off = tree_leaf_offset[t];
  long end_off = tree_leaf_offset[t + 1];
  long n_leaves = end_off - off;
  if (tree_is_dense[t] != 0u) {
    return (long(leaf) < n_leaves) ? (off + long(leaf)) : -1L;
  }
  long lo = 0L;
  long hi = n_leaves;
  while (lo < hi) {
    long mid = lo + ((hi - lo) >> 1);
    if (tree_leaf_ids[off + mid] < leaf) {
      lo = mid + 1L;
    } else {
      hi = mid;
    }
  }
  if (lo < n_leaves && tree_leaf_ids[off + lo] == leaf) {
    return off + lo;
  }
  return -1L;
}

template <bool kNormalized>
inline void ibug_affinity_and_topk_impl(
    device const int* query_leaves,
    device const long* tree_leaf_offset,
    device const int* tree_leaf_ids,
    device const uchar* tree_is_dense,
    device const long* leaf_ptr,
    device const int* leaf_rows,
    device const float* leaf_inv_size,
    device uint* score_workspace,
    device int* out_rows,
    device uint* out_keys,
    constant MetalIBUGParams& p,
    uint q_u,
    uint tid,
    threadgroup atomic_uint* s_hist,
    threadgroup uint& s_prefix,
    threadgroup uint& s_mask,
    threadgroup int& s_remaining,
    threadgroup int& s_gt_count,
    threadgroup int& s_eq_count,
    threadgroup int* s_scan_gt,
    threadgroup int* s_scan_eq,
    threadgroup uint* s_sort_k,
    threadgroup int* s_sort_r) {
  int q = int(q_u);
  if (q >= p.batch_size) return;

  long n_tr = long(p.num_train);
  int num_trees = p.num_trees;
  int k = p.k;
  device uint* scores_u32 = score_workspace + ulong(q) * ulong(p.num_train);

  // Step 1: zero this query row's affinity workspace.
  for (long i = long(tid); i < n_tr; i += long(kIBUGThreads)) {
    scores_u32[i] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  // Step 2: accumulate leaf co-occurrence in exact tree order t = 0..num_trees-1 (zero atomics).
  device const int* q_row = query_leaves + long(q) * long(num_trees);
  for (int t = 0; t < num_trees; ++t) {
    long gid = ibug_lookup_leaf(tree_leaf_offset, tree_leaf_ids, tree_is_dense, t, q_row[t]);
    if (gid >= 0L) {
      long start = leaf_ptr[gid];
      long end = leaf_ptr[gid + 1L];
      if (kNormalized) {
        float w = leaf_inv_size[gid];
        for (long pos = start + long(tid); pos < end; pos += long(kIBUGThreads)) {
          int r = leaf_rows[pos];
          float updated = as_type<float>(scores_u32[r]) + w;
          scores_u32[r] = as_type<uint>(updated);
        }
      } else {
        for (long pos = start + long(tid); pos < end; pos += long(kIBUGThreads)) {
          scores_u32[leaf_rows[pos]] += 1u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }

  // Step 3: Exact top-down 8-bit radix-select over uint32 order-preserving keys.
  if (tid == 0u) {
    s_prefix = 0u;
    s_mask = 0u;
    s_remaining = k;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int start_shift = kNormalized ? 24 : (num_trees < 256 ? 0 : (num_trees < 65536 ? 8 : 24));
  for (int shift = start_shift; shift >= 0; shift -= 8) {
    atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pref = s_prefix;
    uint msk = s_mask;
    for (long i = long(tid); i < n_tr; i += long(kIBUGThreads)) {
      uint key = scores_u32[i];
      if ((key & msk) == pref) {
        atomic_fetch_add_explicit(&s_hist[(key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      int acc = 0;
      uint chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        int cnt = int(atomic_load_explicit(&s_hist[b], memory_order_relaxed));
        if (acc + cnt >= s_remaining) {
          chosen = uint(b);
          s_remaining -= acc;
          break;
        }
        acc += cnt;
      }
      s_prefix = pref | (chosen << uint(shift));
      s_mask = msk | (255u << uint(shift));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint tau_key = s_prefix;
  int need_eq = s_remaining;
  int eq_start_slot = k - need_eq;

  // Step 4: Deterministic collection in ascending row order using exact threadgroup prefix sums.
  if (tid == 0u) {
    s_gt_count = 0;
    s_eq_count = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device int* dst_r = out_rows + long(q) * long(k);
  device uint* dst_k = out_keys + long(q) * long(k);

  for (long base = 0L; base < n_tr; base += long(kIBUGThreads)) {
    long row64 = base + long(tid);
    int is_gt = 0;
    int is_eq = 0;
    uint key = 0u;
    if (row64 < n_tr) {
      key = scores_u32[row64];
      if (key > tau_key) {
        is_gt = 1;
      } else if (key == tau_key) {
        is_eq = 1;
      }
    }
    s_scan_gt[tid] = is_gt;
    s_scan_eq[tid] = is_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = 1u; offset < kIBUGThreads; offset <<= 1) {
      int v_gt = (tid >= offset) ? s_scan_gt[tid - offset] : 0;
      int v_eq = (tid >= offset) ? s_scan_eq[tid - offset] : 0;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      s_scan_gt[tid] += v_gt;
      s_scan_eq[tid] += v_eq;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int gt_before = s_gt_count + s_scan_gt[tid] - is_gt;
    int eq_before = s_eq_count + s_scan_eq[tid] - is_eq;
    if (is_gt != 0 && gt_before < eq_start_slot) {
      dst_r[gt_before] = int(row64);
      dst_k[gt_before] = key;
    } else if (is_eq != 0 && eq_before < need_eq) {
      int slot = eq_start_slot + eq_before;
      dst_r[slot] = int(row64);
      dst_k[slot] = key;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == kIBUGThreads - 1u) {
      s_gt_count += s_scan_gt[tid];
      s_eq_count += s_scan_eq[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Step 5: Order the strictly-greater prefix [0, eq_start_slot) by (key DESC, row_idx ASC)
  // directly on the GPU. Entries in [eq_start_slot, k) all equal tau_key and are already
  // collected in ascending row_idx order.
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  int n_sort = eq_start_slot;
  if (n_sort >= 2) {
    if (n_sort <= 1024) {
      int p2 = 2;
      while (p2 < n_sort) p2 <<= 1;
      for (int i = int(tid); i < p2; i += int(kIBUGThreads)) {
        if (i < n_sort) {
          s_sort_k[i] = dst_k[i];
          s_sort_r[i] = dst_r[i];
        } else {
          // Sentinel sorts strictly after every entry in [0, n_sort) because every entry has key > tau_key >= 0.
          s_sort_k[i] = 0u;
          s_sort_r[i] = 0x7FFFFFFF;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int size = 2; size <= p2; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
          for (int i = int(tid); i < p2; i += int(kIBUGThreads)) {
            int j = i ^ stride;
            if (j > i) {
              bool ascending_block = ((i & size) == 0);
              uint ki = s_sort_k[i];
              int ri = s_sort_r[i];
              uint kj = s_sort_k[j];
              int rj = s_sort_r[j];
              bool i_before_j = ibug_pair_before(ki, ri, kj, rj);
              bool need_swap = ascending_block ? (!i_before_j) : i_before_j;
              if (need_swap) {
                s_sort_k[i] = kj;
                s_sort_r[i] = rj;
                s_sort_k[j] = ki;
                s_sort_r[j] = ri;
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }

      for (int i = int(tid); i < n_sort; i += int(kIBUGThreads)) {
        dst_k[i] = s_sort_k[i];
        dst_r[i] = s_sort_r[i];
      }
    } else if (tid == 0u) {
      // In-place O(n log n) heapsort for very large k > 1024 (max-heap using inverted order
      // so the worst element pops to the end, leaving [0, n_sort) sorted by (key DESC, row ASC)).
      for (int start = (n_sort >> 1) - 1; start >= 0; --start) {
        int root = start;
        while ((root << 1) + 1 < n_sort) {
          int child = (root << 1) + 1;
          int swap_idx = root;
          if (ibug_pair_before(dst_k[swap_idx], dst_r[swap_idx], dst_k[child], dst_r[child])) {
            swap_idx = child;
          }
          if (child + 1 < n_sort &&
              ibug_pair_before(dst_k[swap_idx], dst_r[swap_idx], dst_k[child + 1], dst_r[child + 1])) {
            swap_idx = child + 1;
          }
          if (swap_idx == root) break;
          uint tk = dst_k[root]; dst_k[root] = dst_k[swap_idx]; dst_k[swap_idx] = tk;
          int tr = dst_r[root]; dst_r[root] = dst_r[swap_idx]; dst_r[swap_idx] = tr;
          root = swap_idx;
        }
      }
      for (int end = n_sort - 1; end > 0; --end) {
        uint tk = dst_k[0]; dst_k[0] = dst_k[end]; dst_k[end] = tk;
        int tr = dst_r[0]; dst_r[0] = dst_r[end]; dst_r[end] = tr;
        int root = 0;
        while ((root << 1) + 1 < end) {
          int child = (root << 1) + 1;
          int swap_idx = root;
          if (ibug_pair_before(dst_k[swap_idx], dst_r[swap_idx], dst_k[child], dst_r[child])) {
            swap_idx = child;
          }
          if (child + 1 < end &&
              ibug_pair_before(dst_k[swap_idx], dst_r[swap_idx], dst_k[child + 1], dst_r[child + 1])) {
            swap_idx = child + 1;
          }
          if (swap_idx == root) break;
          uint sk = dst_k[root]; dst_k[root] = dst_k[swap_idx]; dst_k[swap_idx] = sk;
          int sr = dst_r[root]; dst_r[root] = dst_r[swap_idx]; dst_r[swap_idx] = sr;
          root = swap_idx;
        }
      }
    }
  }
}

kernel void ibug_affinity_and_topk_count(
    device const int* query_leaves [[buffer(0)]],
    device const long* tree_leaf_offset [[buffer(1)]],
    device const int* tree_leaf_ids [[buffer(2)]],
    device const uchar* tree_is_dense [[buffer(3)]],
    device const long* leaf_ptr [[buffer(4)]],
    device const int* leaf_rows [[buffer(5)]],
    device const float* leaf_inv_size [[buffer(6)]],
    device uint* score_workspace [[buffer(7)]],
    device int* out_rows [[buffer(8)]],
    device uint* out_keys [[buffer(9)]],
    constant MetalIBUGParams& p [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup atomic_uint s_hist[256];
  threadgroup uint s_prefix;
  threadgroup uint s_mask;
  threadgroup int s_remaining;
  threadgroup int s_gt_count;
  threadgroup int s_eq_count;
  threadgroup int s_scan_gt[256];
  threadgroup int s_scan_eq[256];
  threadgroup uint s_sort_k[1024];
  threadgroup int s_sort_r[1024];
  ibug_affinity_and_topk_impl<false>(
      query_leaves, tree_leaf_offset, tree_leaf_ids, tree_is_dense,
      leaf_ptr, leaf_rows, leaf_inv_size, score_workspace, out_rows, out_keys, p,
      tg_id, tid, s_hist, s_prefix, s_mask, s_remaining, s_gt_count, s_eq_count, s_scan_gt, s_scan_eq,
      s_sort_k, s_sort_r);
}

kernel void ibug_affinity_and_topk_norm(
    device const int* query_leaves [[buffer(0)]],
    device const long* tree_leaf_offset [[buffer(1)]],
    device const int* tree_leaf_ids [[buffer(2)]],
    device const uchar* tree_is_dense [[buffer(3)]],
    device const long* leaf_ptr [[buffer(4)]],
    device const int* leaf_rows [[buffer(5)]],
    device const float* leaf_inv_size [[buffer(6)]],
    device uint* score_workspace [[buffer(7)]],
    device int* out_rows [[buffer(8)]],
    device uint* out_keys [[buffer(9)]],
    constant MetalIBUGParams& p [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup atomic_uint s_hist[256];
  threadgroup uint s_prefix;
  threadgroup uint s_mask;
  threadgroup int s_remaining;
  threadgroup int s_gt_count;
  threadgroup int s_eq_count;
  threadgroup int s_scan_gt[256];
  threadgroup int s_scan_eq[256];
  threadgroup uint s_sort_k[1024];
  threadgroup int s_sort_r[1024];
  ibug_affinity_and_topk_impl<true>(
      query_leaves, tree_leaf_offset, tree_leaf_ids, tree_is_dense,
      leaf_ptr, leaf_rows, leaf_inv_size, score_workspace, out_rows, out_keys, p,
      tg_id, tid, s_hist, s_prefix, s_mask, s_remaining, s_gt_count, s_eq_count, s_scan_gt, s_scan_eq,
      s_sort_k, s_sort_r);
}

inline ulong ibug_key_to_f64(uint key, bool normalized) {
  return normalized ? f64_from_f32_bits(key) : f64_from_u32(key);
}

// Device-resident 0-ULP IEEE-754 binary64 Kahan-compensated moment reduction matching IBUGComputeMoments.
// Reads top-k neighbor indices & keys directly from GPU-resident buffers and writes only [km, kv] per query.
kernel void ibug_moments_from_topk(
    device const int* topk_rows [[buffer(0)]],
    device const uint* topk_keys [[buffer(1)]],
    device const ulong* train_labels [[buffer(2)]],
    device ulong* out_moments [[buffer(3)]],
    constant MetalIBUGMomentParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  int q = int(gid);
  if (q >= p.batch_size) return;

  int k = p.kc;
  bool normalized = (p.flags & 1u) != 0u;
  bool weighted = (p.flags & 2u) != 0u;
  device const int* rows = topk_rows + ulong(q) * ulong(p.k_stride);
  device const uint* keys = topk_keys + ulong(q) * ulong(p.k_stride);
  device ulong* dst = out_moments + ulong(q) * 2UL;

  if (k <= 0) {
    dst[0] = 0UL;
    dst[1] = 0UL;
    return;
  }
  if (k == 1) {
    dst[0] = train_labels[rows[0]];
    dst[1] = 0UL;
    return;
  }

  bool run_unweighted = !weighted;
  if (weighted) {
    ulong w_max = 0UL;
    int first_pos = -1;
    int n_pos = 0;
    for (int j = 0; j < k; ++j) {
      ulong wj = ibug_key_to_f64(keys[j], normalized);
      if (f64_gt(wj, 0UL)) {
        if (first_pos < 0) first_pos = j;
        ++n_pos;
        if (f64_gt(wj, w_max)) w_max = wj;
      }
    }
    if (n_pos == 0 || !f64_gt(w_max, 0UL)) {
      run_unweighted = true;
    } else if (n_pos == 1) {
      dst[0] = train_labels[rows[first_pos]];
      dst[1] = 0UL;
      return;
    } else {
      ulong y0 = train_labels[rows[first_pos]];
      ulong max_abs_d = 0UL;
      ulong w1 = 0UL;
      ulong w2 = 0UL;
      for (int j = 0; j < k; ++j) {
        ulong wj = ibug_key_to_f64(keys[j], normalized);
        if (!f64_gt(wj, 0UL)) continue;
        ulong wn = f64_div(wj, w_max);
        w1 = f64_add(w1, wn);
        w2 = f64_add(w2, f64_mul(wn, wn));
        ulong ad = f64_abs(f64_sub(train_labels[rows[j]], y0));
        if (f64_gt(ad, max_abs_d)) max_abs_d = ad;
      }
      if (f64_is_zero(max_abs_d)) {
        dst[0] = y0;
        dst[1] = 0UL;
        return;
      }
      ulong inv_s = f64_div(F64_ONE, max_abs_d);
      ulong wu = 0UL;
      ulong c_wu = 0UL;
      for (int j = 0; j < k; ++j) {
        ulong wj = ibug_key_to_f64(keys[j], normalized);
        if (!f64_gt(wj, 0UL)) continue;
        ulong wn = f64_div(wj, w_max);
        ulong term = f64_mul(wn, f64_mul(f64_sub(train_labels[rows[j]], y0), inv_s));
        ulong t = f64_sub(term, c_wu);
        ulong next = f64_add(wu, t);
        c_wu = f64_sub(f64_sub(next, wu), t);
        wu = next;
      }
      ulong mean_u = f64_div(wu, w1);
      dst[0] = f64_add(y0, f64_mul(mean_u, max_abs_d));

      ulong denom = f64_sub(w1, f64_div(w2, w1));
      if (!f64_gt(denom, f64_mul(F64_EPS12, w1))) {
        dst[1] = 0UL;
        return;
      }
      ulong wss_u = 0UL;
      ulong c_wss = 0UL;
      for (int j = 0; j < k; ++j) {
        ulong wj = ibug_key_to_f64(keys[j], normalized);
        if (!f64_gt(wj, 0UL)) continue;
        ulong wn = f64_div(wj, w_max);
        ulong du = f64_sub(f64_mul(f64_sub(train_labels[rows[j]], y0), inv_s), mean_u);
        ulong term = f64_mul(wn, f64_mul(du, du));
        ulong t = f64_sub(term, c_wss);
        ulong next = f64_add(wss_u, t);
        c_wss = f64_sub(f64_sub(next, wss_u), t);
        wss_u = next;
      }
      ulong var_u = f64_div(wss_u, denom);
      ulong out_v = f64_mul(f64_mul(var_u, max_abs_d), max_abs_d);
      dst[1] = f64_gt(out_v, 0UL) ? out_v : 0UL;
      return;
    }
  }

  if (run_unweighted) {
    ulong y0 = train_labels[rows[0]];
    ulong max_abs_d = 0UL;
    for (int j = 1; j < k; ++j) {
      ulong ad = f64_abs(f64_sub(train_labels[rows[j]], y0));
      if (f64_gt(ad, max_abs_d)) max_abs_d = ad;
    }
    if (f64_is_zero(max_abs_d)) {
      dst[0] = y0;
      dst[1] = 0UL;
      return;
    }
    ulong inv_s = f64_div(F64_ONE, max_abs_d);
    ulong sum_u = 0UL;
    ulong c_u = 0UL;
    for (int j = 0; j < k; ++j) {
      ulong u = f64_mul(f64_sub(train_labels[rows[j]], y0), inv_s);
      ulong t = f64_sub(u, c_u);
      ulong next = f64_add(sum_u, t);
      c_u = f64_sub(f64_sub(next, sum_u), t);
      sum_u = next;
    }
    ulong kf = f64_from_u32(uint(k));
    ulong mean_u = f64_div(sum_u, kf);
    dst[0] = f64_add(y0, f64_mul(mean_u, max_abs_d));

    ulong ss_u = 0UL;
    ulong c_ss = 0UL;
    ulong corr = 0UL;
    for (int j = 0; j < k; ++j) {
      ulong du = f64_sub(f64_mul(f64_sub(train_labels[rows[j]], y0), inv_s), mean_u);
      corr = f64_add(corr, du);
      ulong sq = f64_mul(du, du);
      ulong t = f64_sub(sq, c_ss);
      ulong next = f64_add(ss_u, t);
      c_ss = f64_sub(f64_sub(next, ss_u), t);
      ss_u = next;
    }
    ulong adj = f64_sub(ss_u, f64_div(f64_mul(corr, corr), kf));
    ss_u = f64_gt(adj, 0UL) ? adj : 0UL;
    ulong var_u = f64_div(ss_u, f64_from_u32(uint(k - 1)));
    ulong out_v = f64_mul(f64_mul(var_u, max_abs_d), max_abs_d);
    dst[1] = f64_gt(out_v, 0UL) ? out_v : 0UL;
  }
}
)MSL";

int32_t ComputeIBUGMetalChunkRows(int32_t num_train,
                                  int32_t num_trees,
                                  size_t leaf_rows_size,
                                  size_t leaf_inv_size,
                                  int32_t num_query,
                                  size_t max_buf_len) {
  const size_t row_bytes = static_cast<size_t>(num_train) * sizeof(uint32_t);
  const size_t max_buf = std::min<size_t>(kIBUGMetalTargetWorkspaceBytes, max_buf_len);
  if (row_bytes > max_buf_len) {
    Log::Fatal("IBUGIndex Metal: training row workspace (%zu bytes) exceeds Metal maxBufferLength (%zu).",
               row_bytes, max_buf_len);
  }
  int32_t chunk_rows = static_cast<int32_t>(std::max<size_t>(1, max_buf / std::max<size_t>(1, row_bytes)));
  // Bound estimated leaf-scatter work per command buffer to avoid GPU watchdog timeouts on huge forests.
  constexpr size_t kIBUGMaxWorkPerCB = 128ULL * 1024ULL * 1024ULL;
  const size_t avg_leaf_sz = std::max<size_t>(1u, leaf_rows_size / std::max<size_t>(1u, leaf_inv_size));
  const size_t est_work_per_query =
      std::max<size_t>(static_cast<size_t>(num_train), static_cast<size_t>(num_trees) * avg_leaf_sz);
  const int32_t work_rows = static_cast<int32_t>(std::max<size_t>(1u, kIBUGMaxWorkPerCB / est_work_per_query));
  chunk_rows = std::min<int32_t>(chunk_rows, std::min<int32_t>(kIBUGMetalMaxChunkRows, work_rows));
  chunk_rows = std::min<int32_t>(chunk_rows, num_query);
  return std::max<int32_t>(1, chunk_rows);
}

}  // namespace

class MetalBufferIBUG {
 public:
  MetalBufferIBUG(id<MTLDevice> dev,
                  const std::vector<double>& train_labels,
                  const std::vector<int64_t>& tree_leaf_offset,
                  const std::vector<int32_t>& tree_leaf_ids,
                  const std::vector<uint8_t>& tree_is_dense,
                  const std::vector<int64_t>& leaf_ptr,
                  const std::vector<int32_t>& leaf_rows,
                  const std::vector<float>& leaf_inv_size) {
    buf_train_labels_ = MakeSharedIBUGBuf(
        dev, train_labels.data(), train_labels.size() * sizeof(double), "train_labels");
    buf_tree_leaf_offset_ = MakeSharedIBUGBuf(
        dev, tree_leaf_offset.data(), tree_leaf_offset.size() * sizeof(int64_t), "tree_leaf_offset");
    buf_tree_leaf_ids_ = MakeSharedIBUGBuf(
        dev, tree_leaf_ids.data(), tree_leaf_ids.size() * sizeof(int32_t), "tree_leaf_ids");
    buf_tree_is_dense_ = MakeSharedIBUGBuf(
        dev, tree_is_dense.data(), tree_is_dense.size() * sizeof(uint8_t), "tree_is_dense");
    buf_leaf_ptr_ = MakeSharedIBUGBuf(
        dev, leaf_ptr.data(), leaf_ptr.size() * sizeof(int64_t), "leaf_ptr");
    buf_leaf_rows_ = MakeSharedIBUGBuf(
        dev, leaf_rows.data(), leaf_rows.size() * sizeof(int32_t), "leaf_rows");
    buf_leaf_inv_size_ = MakeSharedIBUGBuf(
        dev, leaf_inv_size.data(), leaf_inv_size.size() * sizeof(float), "leaf_inv_size");
  }

  id<MTLBuffer> train_labels() const { return buf_train_labels_; }
  id<MTLBuffer> tree_leaf_offset() const { return buf_tree_leaf_offset_; }
  id<MTLBuffer> tree_leaf_ids() const { return buf_tree_leaf_ids_; }
  id<MTLBuffer> tree_is_dense() const { return buf_tree_is_dense_; }
  id<MTLBuffer> leaf_ptr() const { return buf_leaf_ptr_; }
  id<MTLBuffer> leaf_rows() const { return buf_leaf_rows_; }
  id<MTLBuffer> leaf_inv_size() const { return buf_leaf_inv_size_; }

 private:
  id<MTLBuffer> buf_train_labels_ = nil;
  id<MTLBuffer> buf_tree_leaf_offset_ = nil;
  id<MTLBuffer> buf_tree_leaf_ids_ = nil;
  id<MTLBuffer> buf_tree_is_dense_ = nil;
  id<MTLBuffer> buf_leaf_ptr_ = nil;
  id<MTLBuffer> buf_leaf_rows_ = nil;
  id<MTLBuffer> buf_leaf_inv_size_ = nil;
};

bool IBUGIndex::HasMetalIBUGDevice() {
  return metal::MetalContext::Instance().IsAvailable();
}

void IBUGIndex::ComputeTopKMetal(const int32_t* query_leaves,
                                 int32_t num_query,
                                 int32_t k,
                                 IBUGAffinityMode affinity_mode,
                                 int32_t* out_rows,
                                 uint32_t* out_keys) const {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("IBUGIndex: Metal execution requested, but no Apple Silicon Metal GPU device is available.");
  }

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    std::shared_ptr<const MetalBufferIBUG> cache_ref;
    {
      std::lock_guard<std::mutex> lock(metal_cache_mutex_);
      if (metal_cache_ == nullptr) {
        metal_cache_ = std::make_shared<MetalBufferIBUG>(
            dev, train_labels_, tree_leaf_offset_, tree_leaf_ids_, tree_is_dense_,
            leaf_ptr_, leaf_rows_, leaf_inv_size_);
      }
      cache_ref = metal_cache_;
    }

    const char* fn_name = (affinity_mode == IBUGAffinityMode::kNormalized)
                              ? "ibug_affinity_and_topk_norm"
                              : "ibug_affinity_and_topk_count";
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ibug_metal", kIBUGMetalShaderSource, fn_name);

    const int32_t chunk_rows = ComputeIBUGMetalChunkRows(
        num_train_, num_trees_, leaf_rows_.size(), leaf_inv_size_.size(), num_query, ctx.MaxBufferLength());
    const size_t row_bytes = static_cast<size_t>(num_train_) * sizeof(uint32_t);
    const size_t ws_bytes = std::max<size_t>(16, static_cast<size_t>(chunk_rows) * row_bytes);
    const size_t q_bytes =
        std::max<size_t>(16, static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_trees_) * sizeof(int32_t));
    const size_t out_r_bytes =
        std::max<size_t>(16, static_cast<size_t>(chunk_rows) * static_cast<size_t>(k) * sizeof(int32_t));
    const size_t out_k_bytes =
        std::max<size_t>(16, static_cast<size_t>(chunk_rows) * static_cast<size_t>(k) * sizeof(uint32_t));

    id<MTLBuffer> buf_ws = [dev newBufferWithLength:ws_bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> buf_q = [dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_out_r = [dev newBufferWithLength:out_r_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_out_k = [dev newBufferWithLength:out_k_bytes options:MTLResourceStorageModeShared];
    if (buf_ws == nil || buf_q == nil || buf_out_r == nil || buf_out_k == nil) {
      Log::Fatal("IBUGIndex Metal: failed to allocate working Metal buffers.");
    }

    for (int64_t q0 = 0; q0 < static_cast<int64_t>(num_query); q0 += chunk_rows) {
      const int32_t b = static_cast<int32_t>(std::min<int64_t>(chunk_rows, static_cast<int64_t>(num_query) - q0));
      std::memcpy([buf_q contents],
                  query_leaves + q0 * static_cast<int64_t>(num_trees_),
                  static_cast<size_t>(b) * static_cast<size_t>(num_trees_) * sizeof(int32_t));

      MetalIBUGParams params{b, num_train_, num_trees_, k};
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf_q offset:0 atIndex:0];
        [enc setBuffer:cache_ref->tree_leaf_offset() offset:0 atIndex:1];
        [enc setBuffer:cache_ref->tree_leaf_ids() offset:0 atIndex:2];
        [enc setBuffer:cache_ref->tree_is_dense() offset:0 atIndex:3];
        [enc setBuffer:cache_ref->leaf_ptr() offset:0 atIndex:4];
        [enc setBuffer:cache_ref->leaf_rows() offset:0 atIndex:5];
        [enc setBuffer:cache_ref->leaf_inv_size() offset:0 atIndex:6];
        [enc setBuffer:buf_ws offset:0 atIndex:7];
        [enc setBuffer:buf_out_r offset:0 atIndex:8];
        [enc setBuffer:buf_out_k offset:0 atIndex:9];
        [enc setBytes:&params length:sizeof(params) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(b), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(kIBUGMetalThreads), 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        CheckIBUGCmd(cmd, "ComputeTopKMetal");
      }

      // GPU kernel already outputs neighbors ordered by (key DESC, row_idx ASC).
      std::memcpy(out_rows + q0 * static_cast<int64_t>(k),
                  [buf_out_r contents],
                  static_cast<size_t>(b) * static_cast<size_t>(k) * sizeof(int32_t));
      std::memcpy(out_keys + q0 * static_cast<int64_t>(k),
                  [buf_out_k contents],
                  static_cast<size_t>(b) * static_cast<size_t>(k) * sizeof(uint32_t));
    }
  }
}

void IBUGIndex::PredictMetal(const int32_t* query_leaves,
                             const double* point_preds,
                             int32_t num_query,
                             int32_t k,
                             IBUGAffinityMode affinity_mode,
                             bool weighted,
                             double gamma,
                             double delta,
                             double alpha,
                             IBUGIntervalMode interval_mode,
                             double z_gauss,
                             double* out_mean,
                             double* out_var,
                             double* out_knn_mean,
                             double* out_knn_var,
                             double* out_lower,
                             double* out_upper) const {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("IBUGIndex: Metal execution requested, but no Apple Silicon Metal GPU device is available.");
  }

  const bool want_intervals = (out_lower != nullptr || out_upper != nullptr);
  const bool need_empirical = (want_intervals && interval_mode == IBUGIntervalMode::kEmpirical);

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    std::shared_ptr<const MetalBufferIBUG> cache_ref;
    {
      std::lock_guard<std::mutex> lock(metal_cache_mutex_);
      if (metal_cache_ == nullptr) {
        metal_cache_ = std::make_shared<MetalBufferIBUG>(
            dev, train_labels_, tree_leaf_offset_, tree_leaf_ids_, tree_is_dense_,
            leaf_ptr_, leaf_rows_, leaf_inv_size_);
      }
      cache_ref = metal_cache_;
    }

    const char* topk_fn = (affinity_mode == IBUGAffinityMode::kNormalized)
                              ? "ibug_affinity_and_topk_norm"
                              : "ibug_affinity_and_topk_count";
    id<MTLComputePipelineState> pso_topk = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ibug_metal", kIBUGMetalShaderSource, topk_fn);
    id<MTLComputePipelineState> pso_mom = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ibug_metal", kIBUGMetalShaderSource, "ibug_moments_from_topk");

    int32_t chunk_rows = ComputeIBUGMetalChunkRows(
        num_train_, num_trees_, leaf_rows_.size(), leaf_inv_size_.size(), num_query, ctx.MaxBufferLength());
    const size_t topk_row_bytes = static_cast<size_t>(k) * (sizeof(int32_t) + sizeof(uint32_t));
    if (topk_row_bytes > 0) {
      const size_t max_topk_chunk = std::max<size_t>(1, kIBUGMetalTargetWorkspaceBytes / topk_row_bytes);
      chunk_rows = std::min<int32_t>(chunk_rows, static_cast<int32_t>(std::min<size_t>(max_topk_chunk, num_query)));
    }

    const size_t ws_bytes = std::max<size_t>(16, static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_train_) * sizeof(uint32_t));
    const size_t q_bytes =
        std::max<size_t>(16, static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_trees_) * sizeof(int32_t));
    const size_t topk_r_bytes =
        std::max<size_t>(16, static_cast<size_t>(chunk_rows) * static_cast<size_t>(k) * sizeof(int32_t));
    const size_t topk_k_bytes =
        std::max<size_t>(16, static_cast<size_t>(chunk_rows) * static_cast<size_t>(k) * sizeof(uint32_t));
    const size_t mom_bytes = std::max<size_t>(16, static_cast<size_t>(chunk_rows) * 2ULL * sizeof(double));

    // Keep top-k neighbor intermediates 100% GPU-Private unless empirical quantile extraction needs UMA reads.
    const MTLResourceOptions topk_opts = need_empirical ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
    id<MTLBuffer> buf_ws = [dev newBufferWithLength:ws_bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> buf_q = [dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_topk_r = [dev newBufferWithLength:topk_r_bytes options:topk_opts];
    id<MTLBuffer> buf_topk_k = [dev newBufferWithLength:topk_k_bytes options:topk_opts];
    id<MTLBuffer> buf_mom = [dev newBufferWithLength:mom_bytes options:MTLResourceStorageModeShared];
    if (buf_ws == nil || buf_q == nil || buf_topk_r == nil || buf_topk_k == nil || buf_mom == nil) {
      Log::Fatal("IBUGIndex Metal: failed to allocate PredictMetal working buffers.");
    }

    const uint32_t mom_flags = (affinity_mode == IBUGAffinityMode::kNormalized ? 1u : 0u) |
                               (weighted ? 2u : 0u);
    const NSUInteger mom_tg = std::min<NSUInteger>(256, pso_mom.maxTotalThreadsPerThreadgroup);

    for (int64_t q0 = 0; q0 < static_cast<int64_t>(num_query); q0 += chunk_rows) {
      const int32_t b = static_cast<int32_t>(std::min<int64_t>(chunk_rows, static_cast<int64_t>(num_query) - q0));
      std::memcpy([buf_q contents],
                  query_leaves + q0 * static_cast<int64_t>(num_trees_),
                  static_cast<size_t>(b) * static_cast<size_t>(num_trees_) * sizeof(int32_t));

      MetalIBUGParams params{b, num_train_, num_trees_, k};
      MetalIBUGMomentParams mparams{b, k, k, mom_flags};

      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso_topk];
        [enc setBuffer:buf_q offset:0 atIndex:0];
        [enc setBuffer:cache_ref->tree_leaf_offset() offset:0 atIndex:1];
        [enc setBuffer:cache_ref->tree_leaf_ids() offset:0 atIndex:2];
        [enc setBuffer:cache_ref->tree_is_dense() offset:0 atIndex:3];
        [enc setBuffer:cache_ref->leaf_ptr() offset:0 atIndex:4];
        [enc setBuffer:cache_ref->leaf_rows() offset:0 atIndex:5];
        [enc setBuffer:cache_ref->leaf_inv_size() offset:0 atIndex:6];
        [enc setBuffer:buf_ws offset:0 atIndex:7];
        [enc setBuffer:buf_topk_r offset:0 atIndex:8];
        [enc setBuffer:buf_topk_k offset:0 atIndex:9];
        [enc setBytes:&params length:sizeof(params) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(b), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(kIBUGMetalThreads), 1, 1)];

        // Chain exact FP64 moment reduction on the same command buffer (zero host round-trip).
        [enc setComputePipelineState:pso_mom];
        [enc setBuffer:buf_topk_r offset:0 atIndex:0];
        [enc setBuffer:buf_topk_k offset:0 atIndex:1];
        [enc setBuffer:cache_ref->train_labels() offset:0 atIndex:2];
        [enc setBuffer:buf_mom offset:0 atIndex:3];
        [enc setBytes:&mparams length:sizeof(mparams) atIndex:4];
        const NSUInteger num_tg = (static_cast<NSUInteger>(b) + mom_tg - 1) / mom_tg;
        [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(mom_tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        CheckIBUGCmd(cmd, "PredictMetal");
      }

      const auto* moments = reinterpret_cast<const double*>([buf_mom contents]);
      const int32_t* uma_rows = need_empirical ? reinterpret_cast<const int32_t*>([buf_topk_r contents]) : nullptr;
      const uint32_t* uma_keys = need_empirical ? reinterpret_cast<const uint32_t*>([buf_topk_k contents]) : nullptr;

      const int n_threads = std::min(OMP_NUM_THREADS(), std::max(1, b));
      (void)n_threads;
      OMP_INIT_EX();
      #pragma omp parallel num_threads(n_threads) if (need_empirical && b >= 64)
      {
        OMP_LOOP_EX_BEGIN();
        std::vector<double> y_buf;
        std::vector<double> w_buf;
        std::vector<std::pair<double, double>> yw_buf;
        if (need_empirical) {
          y_buf.resize(static_cast<size_t>(k));
          w_buf.resize(static_cast<size_t>(k));
          yw_buf.resize(static_cast<size_t>(k));
        }
        #pragma omp for schedule(static)
        for (int32_t qi = 0; qi < b; ++qi) {
          const int64_t q = q0 + qi;
          const double km = moments[static_cast<size_t>(qi) * 2u];
          const double kv = moments[static_cast<size_t>(qi) * 2u + 1u];
          const double pred_mean = (point_preds != nullptr) ? point_preds[q] : km;
          const double pred_var = std::max(0.0, gamma * kv + delta);
          if (out_mean != nullptr) out_mean[q] = pred_mean;
          if (out_var != nullptr) out_var[q] = pred_var;
          if (out_knn_mean != nullptr) out_knn_mean[q] = km;
          if (out_knn_var != nullptr) out_knn_var[q] = kv;
          if (want_intervals) {
            if (interval_mode == IBUGIntervalMode::kGaussian) {
              const double half = z_gauss * std::sqrt(pred_var);
              out_lower[q] = pred_mean - half;
              out_upper[q] = pred_mean + half;
            } else {
              const size_t base = static_cast<size_t>(qi) * static_cast<size_t>(k);
              for (int32_t j = 0; j < k; ++j) {
                const double yj = train_labels_[static_cast<size_t>(uma_rows[base + static_cast<size_t>(j)])];
                const uint32_t key = uma_keys[base + static_cast<size_t>(j)];
                const double wj = (affinity_mode == IBUGAffinityMode::kNormalized)
                                      ? static_cast<double>(IBUGOrderedKeyToFloat(key))
                                      : static_cast<double>(key);
                yw_buf[static_cast<size_t>(j)] = {yj, wj};
              }
              std::sort(yw_buf.begin(), yw_buf.end(),
                        [](const std::pair<double, double>& a, const std::pair<double, double>& b_pair) {
                          return a.first < b_pair.first;
                        });
              for (int32_t j = 0; j < k; ++j) {
                y_buf[static_cast<size_t>(j)] = yw_buf[static_cast<size_t>(j)].first;
                w_buf[static_cast<size_t>(j)] = yw_buf[static_cast<size_t>(j)].second;
              }
              out_lower[q] = IBUGEmpiricalQuantileSorted(
                  y_buf.data(), weighted ? w_buf.data() : nullptr, k, 0.5 * alpha);
              out_upper[q] = IBUGEmpiricalQuantileSorted(
                  y_buf.data(), weighted ? w_buf.data() : nullptr, k, 1.0 - 0.5 * alpha);
            }
          }
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
  }
}

void IBUGIndex::CalibrateMetal(const int32_t* val_leaves,
                               const double* val_labels,
                               const double* val_point_preds,
                               int32_t num_val,
                               const std::vector<int32_t>& ks,
                               int32_t k_max,
                               IBUGAffinityMode affinity_mode,
                               bool weighted,
                               bool use_point_preds,
                               int32_t* out_best_k,
                               double* out_best_gamma,
                               double* out_best_delta,
                               double* out_best_nll) const {
  auto& ctx = metal::MetalContext::Instance();
  if (!ctx.IsAvailable()) {
    Log::Fatal("IBUGIndex: Metal execution requested, but no Apple Silicon Metal GPU device is available.");
  }

  const size_t num_k = ks.size();
  // Store only per-k (residuals, raw_var) on host; top-k neighbor buffers stay 100% GPU-Private.
  std::vector<std::vector<double>> all_residuals(num_k, std::vector<double>(static_cast<size_t>(num_val)));
  std::vector<std::vector<double>> all_raw_var(num_k, std::vector<double>(static_cast<size_t>(num_val)));

  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device();
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.command_queue();

    std::shared_ptr<const MetalBufferIBUG> cache_ref;
    {
      std::lock_guard<std::mutex> lock(metal_cache_mutex_);
      if (metal_cache_ == nullptr) {
        metal_cache_ = std::make_shared<MetalBufferIBUG>(
            dev, train_labels_, tree_leaf_offset_, tree_leaf_ids_, tree_is_dense_,
            leaf_ptr_, leaf_rows_, leaf_inv_size_);
      }
      cache_ref = metal_cache_;
    }

    const char* topk_fn = (affinity_mode == IBUGAffinityMode::kNormalized)
                              ? "ibug_affinity_and_topk_norm"
                              : "ibug_affinity_and_topk_count";
    id<MTLComputePipelineState> pso_topk = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ibug_metal", kIBUGMetalShaderSource, topk_fn);
    id<MTLComputePipelineState> pso_mom = (__bridge id<MTLComputePipelineState>)
        ctx.GetOrCreatePipeline("ibug_metal", kIBUGMetalShaderSource, "ibug_moments_from_topk");

    int32_t chunk_rows = ComputeIBUGMetalChunkRows(
        num_train_, num_trees_, leaf_rows_.size(), leaf_inv_size_.size(), num_val, ctx.MaxBufferLength());
    const size_t topk_row_bytes = static_cast<size_t>(k_max) * (sizeof(int32_t) + sizeof(uint32_t));
    if (topk_row_bytes > 0) {
      const size_t max_topk_chunk = std::max<size_t>(1, kIBUGMetalMaxCalibTopKBytes / topk_row_bytes);
      chunk_rows = std::min<int32_t>(chunk_rows, static_cast<int32_t>(std::min<size_t>(max_topk_chunk, num_val)));
    }

    const size_t ws_bytes = std::max<size_t>(16, static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_train_) * sizeof(uint32_t));
    const size_t q_bytes =
        std::max<size_t>(16, static_cast<size_t>(chunk_rows) * static_cast<size_t>(num_trees_) * sizeof(int32_t));
    const size_t topk_r_bytes =
        std::max<size_t>(16, static_cast<size_t>(chunk_rows) * static_cast<size_t>(k_max) * sizeof(int32_t));
    const size_t topk_k_bytes =
        std::max<size_t>(16, static_cast<size_t>(chunk_rows) * static_cast<size_t>(k_max) * sizeof(uint32_t));
    const size_t mom_bytes = std::max<size_t>(16, static_cast<size_t>(chunk_rows) * 2ULL * sizeof(double));

    id<MTLBuffer> buf_ws = [dev newBufferWithLength:ws_bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> buf_q = [dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_topk_r = [dev newBufferWithLength:topk_r_bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> buf_topk_k = [dev newBufferWithLength:topk_k_bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> buf_mom = [dev newBufferWithLength:mom_bytes options:MTLResourceStorageModeShared];
    if (buf_ws == nil || buf_q == nil || buf_topk_r == nil || buf_topk_k == nil || buf_mom == nil) {
      Log::Fatal("IBUGIndex Metal: failed to allocate CalibrateMetal working buffers.");
    }

    const uint32_t mom_flags = (affinity_mode == IBUGAffinityMode::kNormalized ? 1u : 0u) |
                               (weighted ? 2u : 0u);
    const NSUInteger mom_tg = std::min<NSUInteger>(256, pso_mom.maxTotalThreadsPerThreadgroup);

    for (int64_t q0 = 0; q0 < static_cast<int64_t>(num_val); q0 += chunk_rows) {
      const int32_t b = static_cast<int32_t>(std::min<int64_t>(chunk_rows, static_cast<int64_t>(num_val) - q0));
      std::memcpy([buf_q contents],
                  val_leaves + q0 * static_cast<int64_t>(num_trees_),
                  static_cast<size_t>(b) * static_cast<size_t>(num_trees_) * sizeof(int32_t));

      MetalIBUGParams params{b, num_train_, num_trees_, k_max};
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso_topk];
        [enc setBuffer:buf_q offset:0 atIndex:0];
        [enc setBuffer:cache_ref->tree_leaf_offset() offset:0 atIndex:1];
        [enc setBuffer:cache_ref->tree_leaf_ids() offset:0 atIndex:2];
        [enc setBuffer:cache_ref->tree_is_dense() offset:0 atIndex:3];
        [enc setBuffer:cache_ref->leaf_ptr() offset:0 atIndex:4];
        [enc setBuffer:cache_ref->leaf_rows() offset:0 atIndex:5];
        [enc setBuffer:cache_ref->leaf_inv_size() offset:0 atIndex:6];
        [enc setBuffer:buf_ws offset:0 atIndex:7];
        [enc setBuffer:buf_topk_r offset:0 atIndex:8];
        [enc setBuffer:buf_topk_k offset:0 atIndex:9];
        [enc setBytes:&params length:sizeof(params) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(b), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(kIBUGMetalThreads), 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        CheckIBUGCmd(cmd, "CalibrateMetal topk");
      }

      // Sweep all candidate k values directly against the GPU-Private top-k buffers without ever
      // copying neighbor indices or affinity keys to host memory.
      const NSUInteger num_tg = (static_cast<NSUInteger>(b) + mom_tg - 1) / mom_tg;
      for (size_t ki = 0; ki < num_k; ++ki) {
        MetalIBUGMomentParams mparams{b, k_max, ks[ki], mom_flags};
        @autoreleasepool {
          id<MTLCommandBuffer> cmd = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
          [enc setComputePipelineState:pso_mom];
          [enc setBuffer:buf_topk_r offset:0 atIndex:0];
          [enc setBuffer:buf_topk_k offset:0 atIndex:1];
          [enc setBuffer:cache_ref->train_labels() offset:0 atIndex:2];
          [enc setBuffer:buf_mom offset:0 atIndex:3];
          [enc setBytes:&mparams length:sizeof(mparams) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(mom_tg, 1, 1)];
          [enc endEncoding];
          [cmd commit];
          [cmd waitUntilCompleted];
          CheckIBUGCmd(cmd, "CalibrateMetal moments");
        }
        const auto* moments = reinterpret_cast<const double*>([buf_mom contents]);
        auto& res_k = all_residuals[ki];
        auto& var_k = all_raw_var[ki];
        for (int32_t qi = 0; qi < b; ++qi) {
          const int64_t q = q0 + qi;
          const double km = moments[static_cast<size_t>(qi) * 2u];
          const double kv = moments[static_cast<size_t>(qi) * 2u + 1u];
          const double mu = use_point_preds ? val_point_preds[q] : km;
          res_k[static_cast<size_t>(q)] = val_labels[q] - mu;
          var_k[static_cast<size_t>(q)] = kv;
        }
      }
    }
  }

  bool found_valid = false;
  int32_t best_k = ks[0];
  double best_gamma = 1.0;
  double best_delta = 0.0;
  double best_nll = std::numeric_limits<double>::infinity();

  for (size_t ki = 0; ki < num_k; ++ki) {
    double g = 1.0;
    double d = 0.0;
    const double nll = IBUGFitVarianceCalibration(all_residuals[ki], all_raw_var[ki], &g, &d);
    if (std::isfinite(nll) && (!found_valid || nll < best_nll)) {
      found_valid = true;
      best_nll = nll;
      best_k = ks[ki];
      best_gamma = g;
      best_delta = d;
    }
  }

  if (!found_valid) {
    Log::Fatal("IBUGIndex::Calibrate: no candidate k yielded a finite calibration NLL.");
  }
  *out_best_k = best_k;
  *out_best_gamma = best_gamma;
  *out_best_delta = best_delta;
  if (out_best_nll != nullptr) {
    *out_best_nll = best_nll;
  }
}

}  // namespace Falcata

#endif  // USE_METAL
