/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_ranger_device_ops.hpp"

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/ranger_forest.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "../ranger_internal.hpp"
#include "../ranger_math.hpp"
#include "cuda_ranger_buffer.hpp"

namespace Falcata {

namespace {

constexpr uint32_t kGPUCompactImpureLeaf = 0xFFFFFFFFu;
constexpr uint32_t kGPUCatSplitFlag = 1u << 29;
constexpr uint32_t kGPUCatFeatFlag = 1u << 30;
constexpr uint32_t kGPUDefaultLeftFlag = 1u << 31;
constexpr uint32_t kGPUCatFeatMask = (1u << 29) - 1u;
constexpr uint32_t kGPUNumFeatMask = 0x7FFFFFFFu;

// RAII guard that switches to target_dev and restores the caller's device on exit.
struct CudaDeviceGuard {
  int prev_dev = -1;
  int target_dev = -1;
  bool switched = false;

  explicit CudaDeviceGuard(int dev) : target_dev(dev) {
    if (cudaGetDevice(&prev_dev) != cudaSuccess) {
      cudaGetLastError();
      prev_dev = -1;
    }
    if (prev_dev != target_dev) {
      RF_CUDA_CHECK(cudaSetDevice(target_dev));
      switched = true;
    }
  }

  ~CudaDeviceGuard() {
    if (switched && prev_dev >= 0) {
      const cudaError_t err = cudaSetDevice(prev_dev);
      if (err != cudaSuccess) {
        cudaGetLastError();
      }
    }
  }

  CudaDeviceGuard(const CudaDeviceGuard&) = delete;
  CudaDeviceGuard& operator=(const CudaDeviceGuard&) = delete;
};

// 16-byte compact node for purely numeric raw traversal (single LDG.128 per level).
struct alignas(16) GPUNumNode {
  int32_t left;   // >= 0: left child; < 0: leaf (-(impure_idx + 1) or -1)
  int32_t right;  // internal: right child; leaf: original node_id in RangerTree
  union {
    struct {
      uint32_t feat_dl;  // internal: feature | (default_left << 31);
                         // leaf (prob): pure class id or kGPUCompactImpureLeaf;
                         // leaf (hard-vote cls): winning class id
      float threshold;   // internal: DoubleThresholdToFloatFloor(split_threshold)
    } split;
    double leaf_val;     // leaf (regression): node_values[orig_nid]
  };
};
static_assert(sizeof(GPUNumNode) == 16, "GPUNumNode must be 16 bytes");

// 32-byte general node for raw traversal with categoricals or subnormal thresholds.
struct alignas(16) GPUFullNode {
  int32_t left;         // >= 0: left child; < 0: leaf
  int32_t right;        // internal: right child; leaf: original node_id in RangerTree
  uint32_t feat_flags;  // internal: feature | kGPUCatSplitFlag | kGPUCatFeatFlag | kGPUDefaultLeftFlag;
                        // leaf (prob): pure class id or kGPUCompactImpureLeaf;
                        // leaf (hard-vote cls): winning class id
  int32_t aux;          // internal: cat_mask_offset (if bitset) or split_bin (if ignore-mode cat);
                        // leaf (prob impure): impure_idx
  double threshold_val;  // internal: exact double split_threshold; leaf (reg): node_values[orig_nid]
  int32_t pad0;
  int32_t pad1;
};
static_assert(sizeof(GPUFullNode) == 32, "GPUFullNode must be 32 bytes");

// 16-byte compact node for binned OOB & permutation traversal (single LDG.128 per level).
struct alignas(16) GPUBinnedNode {
  int32_t left;         // >= 0: left child; < 0: leaf (-(impure_idx + 1) or -1)
  int32_t right;        // internal: right child; leaf: tree-local compact node idx
  uint32_t feat_flags;  // internal: feature | kGPUCatSplitFlag | kGPUDefaultLeftFlag;
                        // leaf (prob): pure class id or kGPUCompactImpureLeaf;
                        // leaf (hard-vote cls): winning class id
  int32_t aux;          // internal: cat_mask_offset (if bitset) or split_bin
};
static_assert(sizeof(GPUBinnedNode) == 16, "GPUBinnedNode must be 16 bytes");

inline bool IsSubnormalFloatThresholdHost(double t) {
  return t != 0.0 && std::fabs(t) < static_cast<double>(std::numeric_limits<float>::min());
}

inline float DoubleThresholdToFloatFloorHost(double t) {
  if (std::isnan(t)) return std::numeric_limits<float>::quiet_NaN();
  if (t >= static_cast<double>(std::numeric_limits<float>::max())) {
    return std::numeric_limits<float>::infinity();
  }
  if (t < static_cast<double>(-std::numeric_limits<float>::max())) {
    return -std::numeric_limits<float>::infinity();
  }
  if (t == 0.0) return 0.0f;
  float f = static_cast<float>(t);
  if (static_cast<double>(f) > t) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    bits = (f > 0.0f) ? (bits - 1u) : (bits + 1u);
    std::memcpy(&f, &bits, sizeof(float));
  }
  return f;
}

inline bool IsPureProbLeafHost(const double* vals, int32_t C, uint32_t* out_pure_c) {
  int32_t found = -1;
  for (int32_t c = 0; c < C; ++c) {
    const double v = vals[c];
    if (v == 1.0) {
      if (found >= 0) return false;
      found = c;
    } else if (v == 0.0 && !std::signbit(v)) {
      continue;
    } else {
      return false;
    }
  }
  if (found < 0) return false;
  *out_pure_c = static_cast<uint32_t>(found);
  return true;
}

inline uint32_t HardVoteBestClassHost(const double* vals, int32_t C) {
  int32_t best_c = 0;
  double best_p = -1.0;
  for (int32_t c = 0; c < C; ++c) {
    const double p = vals[c];
    if (p > best_p) {
      best_p = p;
      best_c = c;
    }
  }
  return static_cast<uint32_t>(best_c);
}

// Compute cache-oblivious BFS (top 9 levels) + DFS ordering for a single RangerTree.
void BuildTreeOrder(const RangerTree& tree,
                    std::vector<int32_t>* out_order,
                    std::vector<int32_t>* out_orig_to_new) {
  const int32_t nn = static_cast<int32_t>(tree.left_child.size());
  out_order->clear();
  out_order->reserve(static_cast<size_t>(nn));
  out_orig_to_new->assign(static_cast<size_t>(nn), -1);
  if (nn <= 0) return;

  constexpr int32_t kBfsDepth = 9;
  std::vector<std::pair<int32_t, int32_t>> bfs_q;
  bfs_q.reserve(1024);
  std::vector<int32_t> frontier;
  frontier.reserve(512);

  bfs_q.emplace_back(0, 0);
  size_t q_head = 0;
  while (q_head < bfs_q.size()) {
    const int32_t u = bfs_q[q_head].first;
    const int32_t d = bfs_q[q_head].second;
    ++q_head;
    if (u < 0 || u >= nn || (*out_orig_to_new)[static_cast<size_t>(u)] != -1) continue;
    if (d < kBfsDepth) {
      (*out_orig_to_new)[static_cast<size_t>(u)] = static_cast<int32_t>(out_order->size());
      out_order->push_back(u);
      const int32_t lc = tree.left_child[static_cast<size_t>(u)];
      if (lc >= 0) {
        const int32_t rc = tree.right_child[static_cast<size_t>(u)];
        bfs_q.emplace_back(lc, d + 1);
        bfs_q.emplace_back(rc, d + 1);
      }
    } else {
      frontier.push_back(u);
    }
  }

  std::vector<int32_t> dfs_stack;
  dfs_stack.reserve(256);
  for (int32_t f_root : frontier) {
    dfs_stack.clear();
    dfs_stack.push_back(f_root);
    while (!dfs_stack.empty()) {
      const int32_t u = dfs_stack.back();
      dfs_stack.pop_back();
      if (u < 0 || u >= nn || (*out_orig_to_new)[static_cast<size_t>(u)] != -1) continue;
      (*out_orig_to_new)[static_cast<size_t>(u)] = static_cast<int32_t>(out_order->size());
      out_order->push_back(u);
      const int32_t lc = tree.left_child[static_cast<size_t>(u)];
      if (lc >= 0) {
        const int32_t rc = tree.right_child[static_cast<size_t>(u)];
        dfs_stack.push_back(rc);
        dfs_stack.push_back(lc);
      }
    }
  }
}

// ===========================================================================
// Device-side helpers
// ===========================================================================

__device__ __forceinline__ uint8_t LookupCatBinDev(double val, const double* cats, int32_t n_cats) {
  if (!isfinite(val) || n_cats <= 0) return kRangerMissingBin;
  const double rounded = floor(val + 0.5);
  if (rounded < cats[0] || rounded > cats[n_cats - 1]) return kRangerMissingBin;
  const double idx_d = rounded - cats[0];
  if (idx_d >= 0.0 && idx_d < static_cast<double>(n_cats)) {
    const int32_t idx = static_cast<int32_t>(idx_d);
    if (idx < static_cast<int32_t>(kRangerMissingBin) && cats[idx] == rounded) {
      return static_cast<uint8_t>(idx);
    }
  }
  int32_t lo = 0;
  int32_t hi = n_cats;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (cats[mid] < rounded) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo < n_cats && lo < static_cast<int32_t>(kRangerMissingBin) && cats[lo] == rounded) {
    return static_cast<uint8_t>(lo);
  }
  return kRangerMissingBin;
}

__device__ __forceinline__ bool CatBitsetTestDev(const uint64_t* words, uint8_t b) {
  return ((words[b >> 6] >> (b & 63)) & 1ULL) != 0ULL;
}

__device__ __forceinline__ GPUNumNode LoadNumNode(const GPUNumNode* base, int32_t nid) {
  const uint4 v = reinterpret_cast<const uint4*>(base)[nid];
  GPUNumNode n;
  n.left = static_cast<int32_t>(v.x);
  n.right = static_cast<int32_t>(v.y);
  n.split.feat_dl = v.z;
  n.split.threshold = __uint_as_float(v.w);
  return n;
}

__device__ __forceinline__ GPUBinnedNode LoadBinnedNode(const GPUBinnedNode* base, int32_t nid) {
  const uint4 v = reinterpret_cast<const uint4*>(base)[nid];
  GPUBinnedNode n;
  n.left = static_cast<int32_t>(v.x);
  n.right = static_cast<int32_t>(v.y);
  n.feat_flags = v.z;
  n.aux = static_cast<int32_t>(v.w);
  return n;
}

__device__ __forceinline__ GPUNumNode TraverseNumRawDev(
    const GPUNumNode* nodes,
    const float* x_row,
    int32_t perm_feat = -1,
    const float* perm_row = nullptr) {
  int32_t nid = 0;
  while (true) {
    const GPUNumNode node = LoadNumNode(nodes, nid);
    if (node.left < 0) return node;
    const int32_t f = static_cast<int32_t>(node.split.feat_dl & kGPUNumFeatMask);
    const float v = (f == perm_feat) ? perm_row[f] : x_row[f];
    bool go_left;
    if (!isfinite(v)) {
      go_left = (node.split.feat_dl & kGPUDefaultLeftFlag) != 0u;
    } else {
      go_left = (v <= node.split.threshold);
    }
    nid = go_left ? node.left : node.right;
  }
}

__device__ __forceinline__ GPUFullNode TraverseFullRawDev(
    const GPUFullNode* nodes,
    const int32_t* bin_offsets,
    const double* bin_bounds,
    const uint64_t* cat_bitsets,
    const float* x_row,
    int32_t perm_feat = -1,
    const float* perm_row = nullptr) {
  int32_t nid = 0;
  while (true) {
    const GPUFullNode node = nodes[nid];
    if (node.left < 0) return node;
    const uint32_t ff = node.feat_flags;
    const int32_t f = static_cast<int32_t>(ff & kGPUCatFeatMask);
    const float v = (f == perm_feat) ? perm_row[f] : x_row[f];
    bool go_left;
    if ((ff & (kGPUCatSplitFlag | kGPUCatFeatFlag)) != 0u) {
      const int32_t off = bin_offsets[f];
      const int32_t n_cats = bin_offsets[f + 1] - off;
      const uint8_t b = LookupCatBinDev(static_cast<double>(v), bin_bounds + off, n_cats);
      if (b == kRangerMissingBin) {
        go_left = (ff & kGPUDefaultLeftFlag) != 0u;
      } else if ((ff & kGPUCatSplitFlag) != 0u) {
        go_left = CatBitsetTestDev(cat_bitsets + node.aux, b);
      } else {
        go_left = (static_cast<int32_t>(b) <= node.aux);
      }
    } else {
      if (!isfinite(v)) {
        go_left = (ff & kGPUDefaultLeftFlag) != 0u;
      } else {
        go_left = (static_cast<double>(v) <= node.threshold_val);
      }
    }
    nid = go_left ? node.left : node.right;
  }
}

__device__ __forceinline__ GPUBinnedNode TraverseBinnedDev(
    const GPUBinnedNode* nodes,
    const uint64_t* cat_bitsets,
    const uint8_t* bins,
    int32_t n_rows,
    int32_t row,
    int32_t perm_feat = -1,
    int32_t perm_src_row = -1) {
  int32_t nid = 0;
  while (true) {
    const GPUBinnedNode node = LoadBinnedNode(nodes, nid);
    if (node.left < 0) return node;
    const uint32_t ff = node.feat_flags;
    const int32_t f = static_cast<int32_t>(ff & kGPUCatFeatMask);
    const int32_t src_r = (f == perm_feat) ? perm_src_row : row;
    const uint8_t b = bins[static_cast<size_t>(f) * static_cast<size_t>(n_rows) + static_cast<size_t>(src_r)];
    bool go_left;
    if (b == kRangerMissingBin) {
      go_left = (ff & kGPUDefaultLeftFlag) != 0u;
    } else if ((ff & kGPUCatSplitFlag) != 0u) {
      go_left = CatBitsetTestDev(cat_bitsets + node.aux, b);
    } else {
      go_left = (static_cast<int32_t>(b) <= node.aux);
    }
    nid = go_left ? node.left : node.right;
  }
}

// ===========================================================================
// Component 1: Device-side row sampling & quantreg leaf gather kernels
// ===========================================================================

__global__ void SampleReplaceUniformKernel(
    const int32_t* __restrict__ pool,
    int32_t m,
    int32_t k_draw,
    int32_t t0,
    int32_t n_rows,
    uint32_t stream_tag,
    uint32_t seed,
    uint32_t* __restrict__ inbag_u32) {
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (i >= k_draw) return;
  const RFUint4 u = RFPhilox4x32_10(static_cast<uint32_t>(i), static_cast<uint32_t>(t0 + b),
                                    stream_tag, 0xB00757A9u, seed, 0x517CC1B7u);
  const int32_t pick = static_cast<int32_t>((static_cast<uint64_t>(u.x) * static_cast<uint64_t>(m)) >> 32);
  const int32_t row = pool[pick];
  atomicAdd(&inbag_u32[static_cast<size_t>(b) * static_cast<size_t>(n_rows) + static_cast<size_t>(row)], 1u);
}

__global__ void SampleReplaceWeightedKernel(
    const int32_t* __restrict__ pool,
    const double* __restrict__ cdf,
    double total_w,
    int32_t m,
    int32_t k_draw,
    int32_t t0,
    int32_t n_rows,
    uint32_t stream_tag,
    uint32_t seed,
    uint32_t* __restrict__ inbag_u32) {
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (i >= k_draw) return;
  const RFUint4 u = RFPhilox4x32_10(static_cast<uint32_t>(i), static_cast<uint32_t>(t0 + b),
                                    stream_tag, 0xB00757A9u, seed, 0x517CC1B7u);
  const double target = __dmul_rn(RFUint32ToUniform01(u.x), total_w);
  int32_t lo = 0;
  int32_t hi = m;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (cdf[mid] < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const int32_t pick = (lo < m) ? lo : (m - 1);
  const int32_t row = pool[pick];
  atomicAdd(&inbag_u32[static_cast<size_t>(b) * static_cast<size_t>(n_rows) + static_cast<size_t>(row)], 1u);
}

__global__ void SampleAllKernel(
    const int32_t* __restrict__ pool,
    int32_t m,
    int32_t n_rows,
    uint32_t* __restrict__ inbag_u32) {
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (i >= m) return;
  inbag_u32[static_cast<size_t>(b) * static_cast<size_t>(n_rows) + static_cast<size_t>(pool[i])] = 1u;
}

__global__ void SampleFisherYatesSmemKernel(
    const int32_t* __restrict__ pool,
    int32_t m,
    int32_t k_eff,
    int32_t t0,
    int32_t n_rows,
    uint32_t stream_tag,
    uint32_t seed,
    uint32_t* __restrict__ inbag_u32) {
  extern __shared__ int32_t s_tmp[];
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t i = tid; i < m; i += static_cast<int32_t>(blockDim.x)) {
    s_tmp[i] = pool[i];
  }
  __syncthreads();
  if (tid == 0) {
    const uint32_t tree_id = static_cast<uint32_t>(t0 + b);
    for (int32_t i = 0; i < k_eff; ++i) {
      const RFUint4 u = RFPhilox4x32_10(static_cast<uint32_t>(i), tree_id,
                                        stream_tag, 0x50B5A11u, seed, 0x9E3779B9u);
      const int32_t j = i + static_cast<int32_t>((static_cast<uint64_t>(u.x) *
                                                  static_cast<uint64_t>(m - i)) >> 32);
      const int32_t t = s_tmp[i];
      s_tmp[i] = s_tmp[j];
      s_tmp[j] = t;
    }
  }
  __syncthreads();
  uint32_t* dst = inbag_u32 + static_cast<size_t>(b) * static_cast<size_t>(n_rows);
  for (int32_t i = tid; i < k_eff; i += static_cast<int32_t>(blockDim.x)) {
    dst[s_tmp[i]] = 1u;
  }
}

__global__ void CopyPoolToFYTmpKernel(
    const int32_t* __restrict__ pool,
    int32_t m,
    int32_t* __restrict__ fy_tmp) {
  const int32_t sb = static_cast<int32_t>(blockIdx.y);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (i >= m) return;
  fy_tmp[static_cast<size_t>(sb) * static_cast<size_t>(m) + static_cast<size_t>(i)] = pool[i];
}

__global__ void SampleFisherYatesGlobalKernel(
    int32_t* __restrict__ fy_tmp,
    int32_t m,
    int32_t k_eff,
    int32_t t0,
    int32_t b_offset,
    int32_t n_rows,
    uint32_t stream_tag,
    uint32_t seed,
    uint32_t* __restrict__ inbag_u32) {
  const int32_t sb = static_cast<int32_t>(blockIdx.x);
  const int32_t b = b_offset + sb;
  const uint32_t tree_id = static_cast<uint32_t>(t0 + b);
  int32_t* tmp = fy_tmp + static_cast<size_t>(sb) * static_cast<size_t>(m);
  uint32_t* dst = inbag_u32 + static_cast<size_t>(b) * static_cast<size_t>(n_rows);
  for (int32_t i = 0; i < k_eff; ++i) {
    const RFUint4 u = RFPhilox4x32_10(static_cast<uint32_t>(i), tree_id,
                                      stream_tag, 0x50B5A11u, seed, 0x9E3779B9u);
    const int32_t j = i + static_cast<int32_t>((static_cast<uint64_t>(u.x) *
                                                static_cast<uint64_t>(m - i)) >> 32);
    const int32_t t = tmp[i];
    tmp[i] = tmp[j];
    tmp[j] = t;
    dst[tmp[i]] = 1u;
  }
}

__global__ void SampleESKeysKernel(
    const int32_t* __restrict__ pool,
    const double* __restrict__ pool_w,
    int32_t m,
    int32_t t0,
    int32_t b_offset,
    uint32_t stream_tag,
    uint32_t seed,
    double* __restrict__ keys,
    int32_t* __restrict__ vals) {
  const int32_t sb = static_cast<int32_t>(blockIdx.y);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (i >= m) return;
  const uint32_t tree_id = static_cast<uint32_t>(t0 + b_offset + sb);
  const RFUint4 u = RFPhilox4x32_10(static_cast<uint32_t>(i), tree_id,
                                    stream_tag, 0x50B5A11u, seed, 0x9E3779B9u);
  const double uv = RFUint32ToUniform01(u.x);
  const double w = pool_w[i];
  const double denom = (w > 1e-30) ? w : 1e-30;
  const size_t idx = static_cast<size_t>(sb) * static_cast<size_t>(m) + static_cast<size_t>(i);
  keys[idx] = log(uv) / denom;
  vals[idx] = pool[i];
}

__global__ void SampleESMarkKernel(
    const int32_t* __restrict__ sorted_vals,
    int32_t m,
    int32_t k_eff,
    int32_t b_offset,
    int32_t n_rows,
    uint32_t* __restrict__ inbag_u32) {
  const int32_t sb = static_cast<int32_t>(blockIdx.y);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (i >= k_eff) return;
  const int32_t row = sorted_vals[static_cast<size_t>(sb) * static_cast<size_t>(m) + static_cast<size_t>(i)];
  inbag_u32[static_cast<size_t>(b_offset + sb) * static_cast<size_t>(n_rows) + static_cast<size_t>(row)] = 1u;
}

// Kernel 1 of compaction: convert uint32_t -> uint16_t, pack 1-bit inbag mask from the stored uint16_t count,
// and count active rows per 256-row tile.
__global__ void CompactCountAndPackKernel(
    const uint32_t* __restrict__ inbag_u32,
    int32_t n_rows,
    int32_t t0,
    int32_t row_words,
    int32_t tiles,
    uint16_t* __restrict__ inbag_u16,
    uint32_t* __restrict__ inbag_bits_tm,
    int32_t* __restrict__ tile_counts) {
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t r = tile * 256 + tid;

  uint16_t cnt16 = 0u;
  if (r < n_rows) {
    const size_t idx = static_cast<size_t>(b) * static_cast<size_t>(n_rows) + static_cast<size_t>(r);
    cnt16 = static_cast<uint16_t>(inbag_u32[idx]);
    inbag_u16[idx] = cnt16;
  }
  const bool active = (r < n_rows && cnt16 > 0u);
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, active);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t word_idx = (tile * 8) + warp_id;
  if (lane == 0 && word_idx < row_words) {
    inbag_bits_tm[static_cast<size_t>(t0 + b) * static_cast<size_t>(row_words) + static_cast<size_t>(word_idx)] = mask;
  }

  __shared__ int32_t s_warp_cnt[8];
  if (lane == 0) {
    s_warp_cnt[warp_id] = __popc(mask);
  }
  __syncthreads();
  if (tid == 0) {
    int32_t total = 0;
    for (int32_t w = 0; w < 8; ++w) total += s_warp_cnt[w];
    tile_counts[static_cast<size_t>(b) * static_cast<size_t>(tiles) + static_cast<size_t>(tile)] = total;
  }
}

// Kernel 2 of compaction: exclusive prefix sum over tile_counts[b, 0..tiles) and write total into root_len[b].
__global__ void PrefixSumTileCountsKernel(
    int32_t* __restrict__ tile_counts,
    int32_t tiles,
    int32_t* __restrict__ root_len) {
  using BlockScanT = cub::BlockScan<int32_t, 256>;
  __shared__ typename BlockScanT::TempStorage temp_storage;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  int32_t* row = tile_counts + static_cast<size_t>(b) * static_cast<size_t>(tiles);

  int32_t running = 0;
  for (int32_t base = 0; base < tiles; base += 256) {
    const int32_t idx = base + tid;
    const int32_t val = (idx < tiles) ? row[idx] : 0;
    int32_t excl = 0;
    int32_t block_sum = 0;
    BlockScanT(temp_storage).ExclusiveSum(val, excl, block_sum);
    if (idx < tiles) {
      row[idx] = running + excl;
    }
    running += block_sum;
    __syncthreads();
  }
  if (tid == 0) {
    root_len[b] = running;
  }
}

// Kernel 3 of compaction: scatter ascending active row indices from packed 1-bit mask.
__global__ void CompactScatterRowsKernel(
    const uint32_t* __restrict__ inbag_bits_tm,
    const int32_t* __restrict__ tile_offsets,
    int32_t n_rows,
    int32_t t0,
    int32_t row_words,
    int32_t tiles,
    int32_t* __restrict__ row_idx) {
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t r = tile * 256 + tid;
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t word_idx = (tile * 8) + warp_id;

  const uint32_t mask =
      (word_idx < row_words)
          ? inbag_bits_tm[static_cast<size_t>(t0 + b) * static_cast<size_t>(row_words) + static_cast<size_t>(word_idx)]
          : 0u;

  __shared__ int32_t s_warp_off[8];
  if (lane == 0) {
    s_warp_off[warp_id] = __popc(mask);
  }
  __syncthreads();
  if (tid == 0) {
    int32_t acc = tile_offsets[static_cast<size_t>(b) * static_cast<size_t>(tiles) + static_cast<size_t>(tile)];
    for (int32_t w = 0; w < 8; ++w) {
      const int32_t c = s_warp_off[w];
      s_warp_off[w] = acc;
      acc += c;
    }
  }
  __syncthreads();

  if (r < n_rows && ((mask >> lane) & 1u) != 0u) {
    const int32_t local_pos = s_warp_off[warp_id] + __popc(mask & ((1u << lane) - 1u));
    row_idx[static_cast<size_t>(b) * static_cast<size_t>(n_rows) + static_cast<size_t>(local_pos)] = r;
  }
}

__global__ void GeurtsMinWeightKernel(
    const uint16_t* __restrict__ inbag,
    const int64_t* __restrict__ q_weight,
    int64_t unit,
    double min_weight_fraction,
    int32_t n_rows,
    int64_t* __restrict__ out_min_weight) {
  using BlockReduceT = cub::BlockReduce<int64_t, 256>;
  __shared__ typename BlockReduceT::TempStorage temp_storage;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint16_t* ib = inbag + static_cast<size_t>(b) * static_cast<size_t>(n_rows);

  int64_t sum = 0;
  for (int32_t r = tid; r < n_rows; r += 256) {
    const uint16_t cnt = ib[r];
    if (cnt != 0u) {
      const int64_t w = (q_weight != nullptr) ? q_weight[r] : unit;
      sum += w * static_cast<int64_t>(cnt);
    }
  }
  const int64_t total = BlockReduceT(temp_storage).Sum(sum);
  if (tid == 0) {
    const double scaled = min_weight_fraction * static_cast<double>(total) * (1.0 - 1e-9);
    const int64_t mw = static_cast<int64_t>(ceil(scaled));
    out_min_weight[b] = (mw > 1) ? mw : 1;
  }
}

struct QuantLeafCopyJob {
  int32_t b;
  int32_t src_start;
  int32_t len;
  int64_t dst_offset;
};

__global__ void GatherQuantLeafObsKernel(
    const QuantLeafCopyJob* __restrict__ jobs,
    int32_t n_jobs,
    const int32_t* __restrict__ row_idx,
    const uint16_t* __restrict__ inbag,
    const float* __restrict__ y,
    int32_t n_rows,
    float* __restrict__ out_y,
    float* __restrict__ out_w) {
  const int32_t j = static_cast<int32_t>(blockIdx.x);
  if (j >= n_jobs) return;
  const QuantLeafCopyJob job = jobs[j];
  const int32_t* rows_b = row_idx + static_cast<size_t>(job.b) * static_cast<size_t>(n_rows);
  const uint16_t* inbag_b = inbag + static_cast<size_t>(job.b) * static_cast<size_t>(n_rows);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < job.len; i += static_cast<int32_t>(blockDim.x)) {
    const int32_t r = rows_b[job.src_start + i];
    const int64_t dst = job.dst_offset + static_cast<int64_t>(i);
    out_y[dst] = y[r];
    out_w[dst] = static_cast<float>(inbag_b[r]);
  }
}

__global__ void BuildPoolSingleTreeBitsKernel(
    const int32_t* __restrict__ pool,
    int32_t pool_size,
    uint32_t* __restrict__ bits_tree0) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (i >= pool_size) return;
  const int32_t r = pool[i];
  atomicOr(&bits_tree0[r >> 5], 1u << (r & 31));
}

__global__ void ReplicateTreeBitsKernel(
    int32_t row_words,
    int32_t num_trees,
    uint32_t* __restrict__ bits_all) {
  const int32_t w = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (w >= row_words) return;
  const uint32_t val = bits_all[w];
  for (int32_t t = 1; t < num_trees; ++t) {
    bits_all[static_cast<size_t>(t) * static_cast<size_t>(row_words) + static_cast<size_t>(w)] = val;
  }
}

// ===========================================================================
// Component 2: Device-side OOB & Permutation / Local Importance kernels
// ===========================================================================

__device__ __forceinline__ void AccumulateLeafReg(
    double leaf_val,
    double* acc) {
  acc[0] = __dadd_rn(acc[0], leaf_val);
}

__device__ __forceinline__ void AccumulateLeafClsOrProb(
    int32_t task_type,
    int32_t C,
    uint32_t leaf_tag,
    int32_t impure_idx,
    const double* impure_vals,
    double* acc) {
  if (task_type == kRangerTaskProbability) {
    if (leaf_tag != kGPUCompactImpureLeaf) {
      acc[leaf_tag] = __dadd_rn(acc[leaf_tag], 1.0);
    } else {
      const double* lv = impure_vals + static_cast<size_t>(impure_idx) * static_cast<size_t>(C);
      for (int32_t c = 0; c < C; ++c) {
        acc[c] = __dadd_rn(acc[c], lv[c]);
      }
    }
  } else {
    acc[leaf_tag] = __dadd_rn(acc[leaf_tag], 1.0);
  }
}

__device__ __forceinline__ double LeafLossDev(
    int32_t task_type,
    int32_t C,
    float y_val,
    double reg_val,
    uint32_t leaf_tag,
    int32_t impure_idx,
    const double* impure_vals) {
  if (task_type == kRangerTaskRegression) {
    const double d = reg_val - static_cast<double>(y_val);
    return __dmul_rn(d, d);
  }
  const int32_t y_cls = static_cast<int32_t>(y_val);
  if (task_type == kRangerTaskProbability) {
    double brier = 0.0;
    if (leaf_tag != kGPUCompactImpureLeaf) {
      for (int32_t c = 0; c < C; ++c) {
        const double p = (static_cast<uint32_t>(c) == leaf_tag) ? 1.0 : 0.0;
        const double d = p - ((c == y_cls) ? 1.0 : 0.0);
        brier = __dadd_rn(brier, __dmul_rn(d, d));
      }
    } else {
      const double* lv = impure_vals + static_cast<size_t>(impure_idx) * static_cast<size_t>(C);
      for (int32_t c = 0; c < C; ++c) {
        const double d = lv[c] - ((c == y_cls) ? 1.0 : 0.0);
        brier = __dadd_rn(brier, __dmul_rn(d, d));
      }
    }
    return brier;
  }
  return (static_cast<int32_t>(leaf_tag) != y_cls) ? 1.0 : 0.0;
}

__global__ void CheckAnyOOBKernel(
    const uint32_t* __restrict__ inbag_bits_tm,
    const uint8_t* __restrict__ holdout_excl,
    const float* __restrict__ y,
    int32_t n_rows,
    int32_t num_trees,
    int32_t row_words,
    int32_t* __restrict__ out_any) {
  const int32_t r = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (r >= n_rows || *out_any != 0) return;
  if (holdout_excl != nullptr && holdout_excl[r] != 0u) return;
  if (!isfinite(y[r])) return;
  const int32_t word_col = r >> 5;
  const uint32_t bit_mask = 1u << (r & 31);
  for (int32_t t = 0; t < num_trees; ++t) {
    const uint32_t word = inbag_bits_tm[static_cast<size_t>(t) * static_cast<size_t>(row_words) +
                                        static_cast<size_t>(word_col)];
    if ((word & bit_mask) == 0u) {
      atomicExch(out_any, 1);
      return;
    }
  }
}

// Accumulate OOB predictions for one tree chunk [t_chunk_start, t_chunk_start + n_trees_chunk)
// and one row chunk [r0, r0 + n_rows_chunk). Tree order 0..T-1 is strictly preserved.
template <int Mode>
__global__ void RangerOOBAccumChunkKernel(
    const GPUBinnedNode* __restrict__ binned_nodes,
    const GPUNumNode* __restrict__ num_nodes,
    const GPUFullNode* __restrict__ full_nodes,
    const int64_t* __restrict__ chunk_tree_offsets,
    const double* __restrict__ binned_reg_vals,
    const double* __restrict__ impure_vals,
    const int32_t* __restrict__ bin_offsets,
    const double* __restrict__ bin_bounds,
    const uint64_t* __restrict__ cat_bitsets,
    const uint8_t* __restrict__ bins,
    const float* __restrict__ x_chunk,
    const uint32_t* __restrict__ inbag_bits_tm,
    const uint8_t* __restrict__ holdout_excl,
    int32_t n_rows_total,
    int32_t r0,
    int32_t n_rows_chunk,
    int32_t n_features,
    int32_t t_chunk_start,
    int32_t n_trees_chunk,
    int32_t row_words,
    int32_t task_type,
    int32_t num_classes,
    double* __restrict__ oob_sum,
    int32_t* __restrict__ oob_cnt) {
  const int32_t local_r = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (local_r >= n_rows_chunk) return;
  const int32_t r = r0 + local_r;
  if (holdout_excl != nullptr && holdout_excl[r] != 0u) return;

  const int32_t out_dim = (task_type == kRangerTaskRegression) ? 1 : num_classes;
  double* dst = oob_sum + static_cast<size_t>(r) * static_cast<size_t>(out_dim);
  double acc_reg[8];
  if (out_dim <= 8) {
    for (int32_t d = 0; d < out_dim; ++d) acc_reg[d] = dst[d];
  }
  double* acc_ptr = (out_dim <= 8) ? acc_reg : dst;
  const float* x_row = (Mode != 0) ? (x_chunk + static_cast<size_t>(local_r) * static_cast<size_t>(n_features)) : nullptr;
  const int32_t word_col = r >> 5;
  const uint32_t bit_mask = 1u << (r & 31);
  int32_t cnt = oob_cnt[r];

  for (int32_t lt = 0; lt < n_trees_chunk; ++lt) {
    const int32_t t = t_chunk_start + lt;
    const uint32_t word = inbag_bits_tm[static_cast<size_t>(t) * static_cast<size_t>(row_words) +
                                        static_cast<size_t>(word_col)];
    if ((word & bit_mask) != 0u) continue;
    const int64_t base_off = chunk_tree_offsets[lt];
    if constexpr (Mode == 0) {
      const GPUBinnedNode leaf = TraverseBinnedDev(binned_nodes + base_off, cat_bitsets, bins, n_rows_total, r);
      if (task_type == kRangerTaskRegression) {
        AccumulateLeafReg(binned_reg_vals[base_off + leaf.right], acc_ptr);
      } else {
        AccumulateLeafClsOrProb(task_type, num_classes, leaf.feat_flags, -(leaf.left + 1), impure_vals, acc_ptr);
      }
    } else if constexpr (Mode == 1) {
      const GPUNumNode leaf = TraverseNumRawDev(num_nodes + base_off, x_row);
      if (task_type == kRangerTaskRegression) {
        AccumulateLeafReg(leaf.leaf_val, acc_ptr);
      } else {
        AccumulateLeafClsOrProb(task_type, num_classes, leaf.split.feat_dl, -(leaf.left + 1), impure_vals, acc_ptr);
      }
    } else {
      const GPUFullNode leaf = TraverseFullRawDev(full_nodes + base_off, bin_offsets, bin_bounds, cat_bitsets, x_row);
      if (task_type == kRangerTaskRegression) {
        AccumulateLeafReg(leaf.threshold_val, acc_ptr);
      } else {
        AccumulateLeafClsOrProb(task_type, num_classes, leaf.feat_flags, leaf.aux, impure_vals, acc_ptr);
      }
    }
    ++cnt;
  }

  oob_cnt[r] = cnt;
  if (out_dim <= 8) {
    for (int32_t d = 0; d < out_dim; ++d) dst[d] = acc_reg[d];
  }
}

__global__ void RangerOOBFinalizeKernel(
    const float* __restrict__ y,
    const int32_t* __restrict__ oob_cnt,
    int32_t n_rows,
    int32_t task_type,
    int32_t num_classes,
    double* __restrict__ oob_preds,
    double* __restrict__ block_err_sum,
    int32_t* __restrict__ block_err_cnt) {
  using DoubleReduce = cub::BlockReduce<double, 256>;
  using IntReduce = cub::BlockReduce<int32_t, 256>;
  __shared__ union {
    typename DoubleReduce::TempStorage d_tmp;
    typename IntReduce::TempStorage i_tmp;
  } temp_storage;

  const int32_t r = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t out_dim = (task_type == kRangerTaskRegression) ? 1 : num_classes;
  double row_err = 0.0;
  int32_t row_valid = 0;

  if (r < n_rows) {
    double* dst = oob_preds + static_cast<size_t>(r) * static_cast<size_t>(out_dim);
    const int32_t cnt = oob_cnt[r];
    const float yv = y[r];
    if (cnt <= 0 || !isfinite(yv)) {
      for (int32_t d = 0; d < out_dim; ++d) dst[d] = nan("");
    } else {
      const double inv = 1.0 / static_cast<double>(cnt);
      if (task_type == kRangerTaskRegression) {
        const double pred = __dmul_rn(dst[0], inv);
        dst[0] = pred;
        const double diff = pred - static_cast<double>(yv);
        row_err = __dmul_rn(diff, diff);
        row_valid = 1;
      } else if (task_type == kRangerTaskProbability) {
        const int32_t y_cls = static_cast<int32_t>(yv);
        double brier = 0.0;
        for (int32_t c = 0; c < num_classes; ++c) {
          const double p = __dmul_rn(dst[c], inv);
          dst[c] = p;
          const double diff = p - ((c == y_cls) ? 1.0 : 0.0);
          brier = __dadd_rn(brier, __dmul_rn(diff, diff));
        }
        row_err = brier;
        row_valid = 1;
      } else {
        int32_t best_c = 0;
        double best_v = -1.0;
        for (int32_t c = 0; c < num_classes; ++c) {
          const double p = __dmul_rn(dst[c], inv);
          dst[c] = p;
          if (p > best_v) {
            best_v = p;
            best_c = c;
          }
        }
        row_err = (best_c != static_cast<int32_t>(yv)) ? 1.0 : 0.0;
        row_valid = 1;
      }
    }
  }

  const double sum_err = DoubleReduce(temp_storage.d_tmp).Sum(row_err);
  __syncthreads();
  const int32_t sum_cnt = IntReduce(temp_storage.i_tmp).Sum(row_valid);
  if (threadIdx.x == 0) {
    block_err_sum[blockIdx.x] = sum_err;
    block_err_cnt[blockIdx.x] = sum_cnt;
  }
}

// Compact valid OOB rows (inbag == 0 && !holdout_excl && isfinite(y)) for a batch of trees.
__global__ void CompactOOBCountKernel(
    const uint32_t* __restrict__ inbag_bits_tm,
    const uint8_t* __restrict__ holdout_excl,
    const float* __restrict__ y,
    int32_t n_rows,
    int32_t t0,
    int32_t row_words,
    int32_t tiles,
    uint32_t* __restrict__ oob_valid_bits,
    int32_t* __restrict__ tile_counts) {
  const int32_t sb = static_cast<int32_t>(blockIdx.y);
  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t r = tile * 256 + tid;
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t word_idx = (tile * 8) + warp_id;

  bool is_oob = false;
  if (r < n_rows) {
    const uint32_t in_word = inbag_bits_tm[static_cast<size_t>(t0 + sb) * static_cast<size_t>(row_words) +
                                           static_cast<size_t>(word_idx)];
    const bool inbag = ((in_word >> lane) & 1u) != 0u;
    const bool excl = (holdout_excl != nullptr && holdout_excl[r] != 0u);
    is_oob = !inbag && !excl && isfinite(y[r]);
  }
  const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_oob);
  if (lane == 0 && word_idx < row_words) {
    oob_valid_bits[static_cast<size_t>(sb) * static_cast<size_t>(row_words) + static_cast<size_t>(word_idx)] = mask;
  }
  __shared__ int32_t s_warp_cnt[8];
  if (lane == 0) s_warp_cnt[warp_id] = __popc(mask);
  __syncthreads();
  if (tid == 0) {
    int32_t total = 0;
    for (int32_t w = 0; w < 8; ++w) total += s_warp_cnt[w];
    tile_counts[static_cast<size_t>(sb) * static_cast<size_t>(tiles) + static_cast<size_t>(tile)] = total;
  }
}

__global__ void CompactOOBScatterKernel(
    const uint32_t* __restrict__ oob_valid_bits,
    const int32_t* __restrict__ tile_offsets,
    int32_t n_rows,
    int32_t row_words,
    int32_t tiles,
    int32_t* __restrict__ oob_rows) {
  const int32_t sb = static_cast<int32_t>(blockIdx.y);
  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t r = tile * 256 + tid;
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t word_idx = (tile * 8) + warp_id;

  const uint32_t mask =
      (word_idx < row_words)
          ? oob_valid_bits[static_cast<size_t>(sb) * static_cast<size_t>(row_words) + static_cast<size_t>(word_idx)]
          : 0u;
  __shared__ int32_t s_warp_off[8];
  if (lane == 0) s_warp_off[warp_id] = __popc(mask);
  __syncthreads();
  if (tid == 0) {
    int32_t acc = tile_offsets[static_cast<size_t>(sb) * static_cast<size_t>(tiles) + static_cast<size_t>(tile)];
    for (int32_t w = 0; w < 8; ++w) {
      const int32_t c = s_warp_off[w];
      s_warp_off[w] = acc;
      acc += c;
    }
  }
  __syncthreads();
  if (r < n_rows && ((mask >> lane) & 1u) != 0u) {
    const int32_t pos = s_warp_off[warp_id] + __popc(mask & ((1u << lane) - 1u));
    oob_rows[static_cast<size_t>(sb) * static_cast<size_t>(n_rows) + static_cast<size_t>(pos)] = r;
  }
}

template <int Mode>
__global__ void ComputeOOBBaseLossKernel(
    const GPUBinnedNode* __restrict__ binned_nodes,
    const GPUNumNode* __restrict__ num_nodes,
    const GPUFullNode* __restrict__ full_nodes,
    const int64_t* __restrict__ chunk_tree_offsets,
    const double* __restrict__ binned_reg_vals,
    const double* __restrict__ impure_vals,
    const int32_t* __restrict__ bin_offsets,
    const double* __restrict__ bin_bounds,
    const uint64_t* __restrict__ cat_bitsets,
    const uint8_t* __restrict__ bins,
    const float* __restrict__ x,
    const float* __restrict__ y,
    const int32_t* __restrict__ oob_rows,
    const int32_t* __restrict__ n_oob_arr,
    int32_t n_rows,
    int32_t n_features,
    int32_t task_type,
    int32_t num_classes,
    double* __restrict__ base_loss) {
  const int32_t sb = static_cast<int32_t>(blockIdx.y);
  const int32_t n_oob = n_oob_arr[sb];
  if (n_oob <= 1) return;
  const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (i >= n_oob) return;

  const int32_t r = oob_rows[static_cast<size_t>(sb) * static_cast<size_t>(n_rows) + static_cast<size_t>(i)];
  const int64_t base_off = chunk_tree_offsets[sb];
  double loss = 0.0;
  if constexpr (Mode == 0) {
    const GPUBinnedNode leaf = TraverseBinnedDev(binned_nodes + base_off, cat_bitsets, bins, n_rows, r);
    const double rv = (task_type == kRangerTaskRegression) ? binned_reg_vals[base_off + leaf.right] : 0.0;
    loss = LeafLossDev(task_type, num_classes, y[r], rv, leaf.feat_flags, -(leaf.left + 1), impure_vals);
  } else if constexpr (Mode == 1) {
    const float* x_row = x + static_cast<size_t>(r) * static_cast<size_t>(n_features);
    const GPUNumNode leaf = TraverseNumRawDev(num_nodes + base_off, x_row);
    const double rv = (task_type == kRangerTaskRegression) ? leaf.leaf_val : 0.0;
    loss = LeafLossDev(task_type, num_classes, y[r], rv, leaf.split.feat_dl, -(leaf.left + 1), impure_vals);
  } else {
    const float* x_row = x + static_cast<size_t>(r) * static_cast<size_t>(n_features);
    const GPUFullNode leaf = TraverseFullRawDev(full_nodes + base_off, bin_offsets, bin_bounds, cat_bitsets, x_row);
    const double rv = (task_type == kRangerTaskRegression) ? leaf.threshold_val : 0.0;
    loss = LeafLossDev(task_type, num_classes, y[r], rv, leaf.feat_flags, leaf.aux, impure_vals);
  }
  base_loss[static_cast<size_t>(sb) * static_cast<size_t>(n_rows) + static_cast<size_t>(i)] = loss;
}

struct PermJobDev {
  int32_t sb;       // batch-local tree index (indexes chunk_tree_offsets & oob_rows)
  int32_t tree_id;  // global tree index (for RNG tag & tree_perm)
  int32_t feat;     // feature index
  int32_t n_oob;
  int32_t perm_bits;
};

template <int Mode>
__global__ void PermImportanceJobsKernel(
    const PermJobDev* __restrict__ jobs,
    const GPUBinnedNode* __restrict__ binned_nodes,
    const GPUNumNode* __restrict__ num_nodes,
    const GPUFullNode* __restrict__ full_nodes,
    const int64_t* __restrict__ chunk_tree_offsets,
    const double* __restrict__ binned_reg_vals,
    const double* __restrict__ impure_vals,
    const int32_t* __restrict__ bin_offsets,
    const double* __restrict__ bin_bounds,
    const uint64_t* __restrict__ cat_bitsets,
    const uint8_t* __restrict__ bins,
    const float* __restrict__ x,
    const float* __restrict__ y,
    const int32_t* __restrict__ oob_rows,
    const double* __restrict__ base_loss,
    int32_t n_rows,
    int32_t n_features,
    int32_t task_type,
    int32_t num_classes,
    uint32_t seed_xored,
    int32_t blocks_per_job,
    double* __restrict__ job_partials,
    double* __restrict__ local_imp) {
  using BlockReduceT = cub::BlockReduce<double, 256>;
  __shared__ typename BlockReduceT::TempStorage temp_storage;

  const int32_t job_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t blk = static_cast<int32_t>(blockIdx.x);
  const PermJobDev job = jobs[job_idx];
  const int32_t n_oob = job.n_oob;
  const int64_t base_off = chunk_tree_offsets[job.sb];
  const int32_t* rows = oob_rows + static_cast<size_t>(job.sb) * static_cast<size_t>(n_rows);
  const double* bl = base_loss + static_cast<size_t>(job.sb) * static_cast<size_t>(n_rows);
  const uint32_t tag = (static_cast<uint32_t>(job.tree_id) * 0x9E3779B9u) ^
                       (static_cast<uint32_t>(job.feat) * 0x85EBCA6Bu);

  const int32_t stride = blocks_per_job * 256;
  const int32_t start = blk * 256 + static_cast<int32_t>(threadIdx.x);
  double local_sum = 0.0;

  for (int32_t i = start; i < n_oob; i += stride) {
    const int32_t r = rows[i];
    const int32_t pi = RFFeistelPermute(i, n_oob, job.perm_bits, seed_xored, tag);
    const int32_t src_r = rows[pi];
    double perm_loss = 0.0;
    if constexpr (Mode == 0) {
      const GPUBinnedNode leaf =
          TraverseBinnedDev(binned_nodes + base_off, cat_bitsets, bins, n_rows, r, job.feat, src_r);
      const double rv = (task_type == kRangerTaskRegression) ? binned_reg_vals[base_off + leaf.right] : 0.0;
      perm_loss = LeafLossDev(task_type, num_classes, y[r], rv, leaf.feat_flags, -(leaf.left + 1), impure_vals);
    } else if constexpr (Mode == 1) {
      const float* x_row = x + static_cast<size_t>(r) * static_cast<size_t>(n_features);
      const float* p_row = x + static_cast<size_t>(src_r) * static_cast<size_t>(n_features);
      const GPUNumNode leaf = TraverseNumRawDev(num_nodes + base_off, x_row, job.feat, p_row);
      const double rv = (task_type == kRangerTaskRegression) ? leaf.leaf_val : 0.0;
      perm_loss = LeafLossDev(task_type, num_classes, y[r], rv, leaf.split.feat_dl, -(leaf.left + 1), impure_vals);
    } else {
      const float* x_row = x + static_cast<size_t>(r) * static_cast<size_t>(n_features);
      const float* p_row = x + static_cast<size_t>(src_r) * static_cast<size_t>(n_features);
      const GPUFullNode leaf =
          TraverseFullRawDev(full_nodes + base_off, bin_offsets, bin_bounds, cat_bitsets, x_row, job.feat, p_row);
      const double rv = (task_type == kRangerTaskRegression) ? leaf.threshold_val : 0.0;
      perm_loss = LeafLossDev(task_type, num_classes, y[r], rv, leaf.feat_flags, leaf.aux, impure_vals);
    }
    const double delta = perm_loss - bl[i];
    local_sum += delta;
    if (local_imp != nullptr) {
      local_imp[static_cast<size_t>(r) * static_cast<size_t>(n_features) + static_cast<size_t>(job.feat)] += delta;
    }
  }

  const double blk_sum = BlockReduceT(temp_storage).Sum(local_sum);
  if (threadIdx.x == 0) {
    job_partials[static_cast<size_t>(job_idx) * static_cast<size_t>(blocks_per_job) + static_cast<size_t>(blk)] =
        blk_sum;
  }
}

__global__ void ReducePermJobsKernel(
    const PermJobDev* __restrict__ jobs,
    const double* __restrict__ job_partials,
    int32_t n_jobs,
    int32_t blocks_per_job,
    int32_t n_features,
    double* __restrict__ tree_perm) {
  const int32_t j = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (j >= n_jobs) return;
  const PermJobDev job = jobs[j];
  const double* p = job_partials + static_cast<size_t>(j) * static_cast<size_t>(blocks_per_job);
  double sum = 0.0;
  for (int32_t b = 0; b < blocks_per_job; ++b) {
    sum += p[b];
  }
  tree_perm[static_cast<size_t>(job.tree_id) * static_cast<size_t>(n_features) + static_cast<size_t>(job.feat)] =
      sum / static_cast<double>(job.n_oob);
}

// Reduce T x P permutation importance matrix on device in deterministic tree order t = 0..T-1,
// downloading only P doubles instead of T * P.
__global__ void FinalizePermImportanceKernel(
    const double* __restrict__ tree_perm,
    int32_t num_trees,
    int32_t n_features,
    int32_t scale_perm,
    double* __restrict__ out_imp_raw) {
  const int32_t f = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (f >= n_features) return;
  double sum = 0.0;
  double sum2 = 0.0;
  for (int32_t t = 0; t < num_trees; ++t) {
    const double v = tree_perm[static_cast<size_t>(t) * static_cast<size_t>(n_features) + static_cast<size_t>(f)];
    sum = __dadd_rn(sum, v);
    sum2 = __dadd_rn(sum2, __dmul_rn(v, v));
  }
  const double inv_t = (num_trees > 0) ? (1.0 / static_cast<double>(num_trees)) : 0.0;
  const double mean = __dmul_rn(sum, inv_t);
  double val = mean;
  if (scale_perm != 0 && num_trees > 1) {
    const double var_raw = __dmul_rn(sum2, inv_t) - __dmul_rn(mean, mean);
    const double var = (var_raw > 0.0) ? var_raw : 0.0;
    const double se = sqrt(var / static_cast<double>(num_trees));
    val = (se > 1e-12) ? (mean / se) : 0.0;
  }
  out_imp_raw[f] = val;
}

__global__ void ScaleLocalImportanceKernel(
    const int32_t* __restrict__ oob_cnt,
    int32_t n_rows,
    int32_t n_features,
    double* __restrict__ local_imp) {
  const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(n_features);
  const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                     static_cast<size_t>(threadIdx.x);
  if (idx >= total) return;
  const int32_t r = static_cast<int32_t>(idx / static_cast<size_t>(n_features));
  const int32_t c = oob_cnt[r];
  const double inv = (c > 0) ? (1.0 / static_cast<double>(c)) : 0.0;
  local_imp[idx] = __dmul_rn(local_imp[idx], inv);
}

// ===========================================================================
// Component 3: Device-side Prediction / Apply / SE / Quantiles kernels
// ===========================================================================

template <bool UseFull>
__global__ void RangerPredictTiledKernel(
    const GPUNumNode* __restrict__ num_nodes,
    const GPUFullNode* __restrict__ full_nodes,
    const int64_t* __restrict__ tree_node_offsets,
    const double* __restrict__ impure_vals,
    const int32_t* __restrict__ bin_offsets,
    const double* __restrict__ bin_bounds,
    const uint64_t* __restrict__ cat_bitsets,
    const float* __restrict__ x,
    int32_t n_test,
    int32_t n_features,
    int32_t t_start,
    int32_t t_end,
    int32_t total_trees,
    int32_t task_type,
    int32_t num_classes,
    double* __restrict__ out_preds) {
  const int32_t r = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (r >= n_test) return;

  const int32_t out_dim = (task_type == kRangerTaskRegression) ? 1 : num_classes;
  double* dst = out_preds + static_cast<size_t>(r) * static_cast<size_t>(out_dim);
  const float* x_row = x + static_cast<size_t>(r) * static_cast<size_t>(n_features);

  double acc_reg[8];
  if (out_dim <= 8) {
    if (t_start == 0) {
      for (int32_t d = 0; d < out_dim; ++d) acc_reg[d] = 0.0;
    } else {
      for (int32_t d = 0; d < out_dim; ++d) acc_reg[d] = dst[d];
    }
  } else if (t_start == 0) {
    for (int32_t d = 0; d < out_dim; ++d) dst[d] = 0.0;
  }
  double* acc_ptr = (out_dim <= 8) ? acc_reg : dst;

  for (int32_t t = t_start; t < t_end; ++t) {
    const int64_t base_off = tree_node_offsets[t];
    if constexpr (!UseFull) {
      const GPUNumNode leaf = TraverseNumRawDev(num_nodes + base_off, x_row);
      if (task_type == kRangerTaskRegression) {
        AccumulateLeafReg(leaf.leaf_val, acc_ptr);
      } else {
        AccumulateLeafClsOrProb(task_type, num_classes, leaf.split.feat_dl, -(leaf.left + 1), impure_vals, acc_ptr);
      }
    } else {
      const GPUFullNode leaf = TraverseFullRawDev(full_nodes + base_off, bin_offsets, bin_bounds, cat_bitsets, x_row);
      if (task_type == kRangerTaskRegression) {
        AccumulateLeafReg(leaf.threshold_val, acc_ptr);
      } else {
        AccumulateLeafClsOrProb(task_type, num_classes, leaf.feat_flags, leaf.aux, impure_vals, acc_ptr);
      }
    }
  }

  if (t_end == total_trees) {
    const double inv_t = 1.0 / static_cast<double>(total_trees);
    for (int32_t d = 0; d < out_dim; ++d) {
      dst[d] = __dmul_rn(acc_ptr[d], inv_t);
    }
  } else if (out_dim <= 8) {
    for (int32_t d = 0; d < out_dim; ++d) {
      dst[d] = acc_reg[d];
    }
  }
}

template <bool UseFull>
__global__ void RangerPredictWarpKernel(
    const GPUNumNode* __restrict__ num_nodes,
    const GPUFullNode* __restrict__ full_nodes,
    const int64_t* __restrict__ tree_node_offsets,
    const double* __restrict__ impure_vals,
    const int32_t* __restrict__ bin_offsets,
    const double* __restrict__ bin_bounds,
    const uint64_t* __restrict__ cat_bitsets,
    const float* __restrict__ x,
    int32_t n_test,
    int32_t n_features,
    int32_t num_trees,
    int32_t task_type,
    int32_t num_classes,
    double* __restrict__ out_preds) {
  const int32_t warp_global = (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                               static_cast<int32_t>(threadIdx.x)) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (warp_global >= n_test) return;

  const int32_t r = warp_global;
  const float* x_row = x + static_cast<size_t>(r) * static_cast<size_t>(n_features);
  const int32_t out_dim = (task_type == kRangerTaskRegression) ? 1 : num_classes;
  double acc = 0.0;

  for (int32_t t0 = 0; t0 < num_trees; t0 += 32) {
    const int32_t t = t0 + lane;
    const int32_t cnt = ((num_trees - t0) < 32) ? (num_trees - t0) : 32;
    double my_reg = 0.0;
    uint32_t my_tag = 0u;
    int32_t my_impure = -1;
    if (t < num_trees) {
      const int64_t base_off = tree_node_offsets[t];
      if constexpr (!UseFull) {
        const GPUNumNode leaf = TraverseNumRawDev(num_nodes + base_off, x_row);
        if (task_type == kRangerTaskRegression) {
          my_reg = leaf.leaf_val;
        } else {
          my_tag = leaf.split.feat_dl;
          my_impure = -(leaf.left + 1);
        }
      } else {
        const GPUFullNode leaf =
            TraverseFullRawDev(full_nodes + base_off, bin_offsets, bin_bounds, cat_bitsets, x_row);
        if (task_type == kRangerTaskRegression) {
          my_reg = leaf.threshold_val;
        } else {
          my_tag = leaf.feat_flags;
          my_impure = leaf.aux;
        }
      }
    }

    if (task_type == kRangerTaskRegression) {
      for (int32_t k = 0; k < cnt; ++k) {
        const double vk = __shfl_sync(0xFFFFFFFFu, my_reg, k);
        if (lane == 0) acc = __dadd_rn(acc, vk);
      }
    } else if (task_type == kRangerTaskProbability) {
      for (int32_t k = 0; k < cnt; ++k) {
        const uint32_t tag_k = __shfl_sync(0xFFFFFFFFu, my_tag, k);
        const int32_t imp_k = __shfl_sync(0xFFFFFFFFu, my_impure, k);
        if (lane < num_classes) {
          if (tag_k != kGPUCompactImpureLeaf) {
            if (static_cast<uint32_t>(lane) == tag_k) acc = __dadd_rn(acc, 1.0);
          } else {
            acc = __dadd_rn(acc, impure_vals[static_cast<size_t>(imp_k) * static_cast<size_t>(num_classes) +
                                             static_cast<size_t>(lane)]);
          }
        }
      }
    } else {
      for (int32_t k = 0; k < cnt; ++k) {
        const uint32_t tag_k = __shfl_sync(0xFFFFFFFFu, my_tag, k);
        if (lane < num_classes && static_cast<uint32_t>(lane) == tag_k) {
          acc = __dadd_rn(acc, 1.0);
        }
      }
    }
  }

  if (lane < out_dim) {
    const double inv_t = 1.0 / static_cast<double>(num_trees);
    out_preds[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(lane)] =
        __dmul_rn(acc, inv_t);
  }
}

template <bool UseFull>
__global__ void RangerPredictPerTreeKernel(
    const GPUNumNode* __restrict__ num_nodes,
    const GPUFullNode* __restrict__ full_nodes,
    const int64_t* __restrict__ tree_node_offsets,
    const double* __restrict__ impure_vals,
    const int32_t* __restrict__ bin_offsets,
    const double* __restrict__ bin_bounds,
    const uint64_t* __restrict__ cat_bitsets,
    const float* __restrict__ x,
    int32_t n_rows_chunk,
    int32_t n_features,
    int32_t num_trees,
    int32_t task_type,
    int32_t num_classes,
    double* __restrict__ per_tree) {
  const int32_t t = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  const int32_t r = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) +
                    static_cast<int32_t>(threadIdx.y);
  if (r >= n_rows_chunk || t >= num_trees) return;

  const int32_t out_dim = (task_type == kRangerTaskRegression) ? 1 : num_classes;
  const float* x_row = x + static_cast<size_t>(r) * static_cast<size_t>(n_features);
  const int64_t base_off = tree_node_offsets[t];

  double reg_val = 0.0;
  uint32_t tag = 0u;
  int32_t impure_idx = -1;
  if constexpr (!UseFull) {
    const GPUNumNode leaf = TraverseNumRawDev(num_nodes + base_off, x_row);
    if (task_type == kRangerTaskRegression) {
      reg_val = leaf.leaf_val;
    } else {
      tag = leaf.split.feat_dl;
      impure_idx = -(leaf.left + 1);
    }
  } else {
    const GPUFullNode leaf = TraverseFullRawDev(full_nodes + base_off, bin_offsets, bin_bounds, cat_bitsets, x_row);
    if (task_type == kRangerTaskRegression) {
      reg_val = leaf.threshold_val;
    } else {
      tag = leaf.feat_flags;
      impure_idx = leaf.aux;
    }
  }

  if (task_type == kRangerTaskRegression) {
    per_tree[static_cast<size_t>(r) * static_cast<size_t>(num_trees) + static_cast<size_t>(t)] = reg_val;
  } else if (task_type == kRangerTaskProbability) {
    for (int32_t c = 0; c < num_classes; ++c) {
      double v = 0.0;
      if (tag != kGPUCompactImpureLeaf) {
        v = (static_cast<uint32_t>(c) == tag) ? 1.0 : 0.0;
      } else {
        v = impure_vals[static_cast<size_t>(impure_idx) * static_cast<size_t>(num_classes) + static_cast<size_t>(c)];
      }
      per_tree[(static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(c)) *
                   static_cast<size_t>(num_trees) +
               static_cast<size_t>(t)] = v;
    }
  } else {
    for (int32_t c = 0; c < num_classes; ++c) {
      const double v = (static_cast<uint32_t>(c) == tag) ? 1.0 : 0.0;
      per_tree[(static_cast<size_t>(r) * static_cast<size_t>(out_dim) + static_cast<size_t>(c)) *
                   static_cast<size_t>(num_trees) +
               static_cast<size_t>(t)] = v;
    }
  }
}

__global__ void TransposeInbagRMtoTMKernel(
    const uint16_t* __restrict__ inbag_rm,
    int32_t n_rows,
    int32_t num_trees,
    uint16_t* __restrict__ inbag_tm) {
  const int32_t r = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) +
                    static_cast<int32_t>(threadIdx.y);
  if (r >= n_rows || t >= num_trees) return;
  inbag_tm[static_cast<size_t>(t) * static_cast<size_t>(n_rows) + static_cast<size_t>(r)] =
      inbag_rm[static_cast<size_t>(r) * static_cast<size_t>(num_trees) + static_cast<size_t>(t)];
}

__global__ void RangerSEFinalizeKernel(
    const double* __restrict__ per_tree,
    const uint16_t* __restrict__ inbag_tm,
    int32_t n_rows_train,
    int32_t num_trees,
    int32_t se_mode,
    double* __restrict__ out_preds,
    double* __restrict__ out_se) {
  using DoubleReduce = cub::BlockReduce<double, 256>;
  using IntReduce = cub::BlockReduce<int32_t, 256>;
  constexpr int32_t kTileT = 2048;
  __shared__ double s_pt[kTileT];
  __shared__ double s_ybar;
  __shared__ double s_tree_var;
  __shared__ union {
    typename DoubleReduce::TempStorage d_tmp;
    typename IntReduce::TempStorage i_tmp;
  } temp_storage;

  const int32_t rd = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const double* pt = per_tree + static_cast<size_t>(rd) * static_cast<size_t>(num_trees);
  const double inv_t = 1.0 / static_cast<double>(num_trees);

  if (tid == 0) {
    double sum = 0.0;
    for (int32_t t = 0; t < num_trees; ++t) {
      sum = __dadd_rn(sum, pt[t]);
    }
    const double yb = __dmul_rn(sum, inv_t);
    double tvar = 0.0;
    for (int32_t t = 0; t < num_trees; ++t) {
      const double diff = pt[t] - yb;
      tvar = __dadd_rn(tvar, __dmul_rn(diff, diff));
    }
    s_ybar = yb;
    s_tree_var = __dmul_rn(tvar, inv_t);
    out_preds[rd] = yb;
  }
  __syncthreads();

  const double y_bar = s_ybar;
  const double tree_var = s_tree_var;

  if (se_mode == kRangerSEInfJack) {
    double local_cov2 = 0.0;
    if (num_trees <= kTileT) {
      for (int32_t t = tid; t < num_trees; t += 256) s_pt[t] = pt[t];
      __syncthreads();
      for (int32_t i = tid; i < n_rows_train; i += 256) {
        double sum_n = 0.0;
        double sum_ny = 0.0;
        for (int32_t t = 0; t < num_trees; ++t) {
          const uint16_t nib = inbag_tm[static_cast<size_t>(t) * static_cast<size_t>(n_rows_train) +
                                        static_cast<size_t>(i)];
          if (nib != 0u) {
            const double dn = static_cast<double>(nib);
            sum_n += dn;
            sum_ny += dn * s_pt[t];
          }
        }
        const double cov = (sum_ny - sum_n * y_bar) * inv_t;
        local_cov2 += cov * cov;
      }
    } else {
      for (int32_t i = tid; i < n_rows_train; i += 256) {
        double sum_n = 0.0;
        double sum_ny = 0.0;
        for (int32_t t = 0; t < num_trees; ++t) {
          const uint16_t nib = inbag_tm[static_cast<size_t>(t) * static_cast<size_t>(n_rows_train) +
                                        static_cast<size_t>(i)];
          if (nib != 0u) {
            const double dn = static_cast<double>(nib);
            sum_n += dn;
            sum_ny += dn * pt[t];
          }
        }
        const double cov = (sum_ny - sum_n * y_bar) * inv_t;
        local_cov2 += cov * cov;
      }
    }
    const double cov2_sum = DoubleReduce(temp_storage.d_tmp).Sum(local_cov2);
    if (tid == 0) {
      const double bias = (static_cast<double>(n_rows_train) * inv_t) * tree_var;
      const double var_est = (cov2_sum > bias) ? (cov2_sum - bias) : 0.0;
      out_se[rd] = sqrt(var_est);
    }
  } else {
    double local_jack = 0.0;
    int32_t local_valid = 0;
    if (num_trees <= kTileT) {
      for (int32_t t = tid; t < num_trees; t += 256) s_pt[t] = pt[t];
      __syncthreads();
      for (int32_t i = tid; i < n_rows_train; i += 256) {
        double oob_y_sum = 0.0;
        int32_t oob_c = 0;
        for (int32_t t = 0; t < num_trees; ++t) {
          if (inbag_tm[static_cast<size_t>(t) * static_cast<size_t>(n_rows_train) + static_cast<size_t>(i)] == 0u) {
            oob_y_sum += s_pt[t];
            ++oob_c;
          }
        }
        if (oob_c > 0) {
          const double diff = (oob_y_sum / static_cast<double>(oob_c)) - y_bar;
          local_jack += diff * diff;
          ++local_valid;
        }
      }
    } else {
      for (int32_t i = tid; i < n_rows_train; i += 256) {
        double oob_y_sum = 0.0;
        int32_t oob_c = 0;
        for (int32_t t = 0; t < num_trees; ++t) {
          if (inbag_tm[static_cast<size_t>(t) * static_cast<size_t>(n_rows_train) + static_cast<size_t>(i)] == 0u) {
            oob_y_sum += pt[t];
            ++oob_c;
          }
        }
        if (oob_c > 0) {
          const double diff = (oob_y_sum / static_cast<double>(oob_c)) - y_bar;
          local_jack += diff * diff;
          ++local_valid;
        }
      }
    }
    const double jack_sum = DoubleReduce(temp_storage.d_tmp).Sum(local_jack);
    __syncthreads();
    const int32_t valid_i = IntReduce(temp_storage.i_tmp).Sum(local_valid);
    if (tid == 0) {
      double var_est = 0.0;
      if (valid_i > 1) {
        const double scale = static_cast<double>(valid_i - 1) / static_cast<double>(valid_i);
        const double bias = (exp(1.0) - 1.0) * (static_cast<double>(valid_i) * inv_t) * tree_var;
        const double raw = scale * jack_sum - bias;
        var_est = (raw > 0.0) ? raw : 0.0;
      }
      out_se[rd] = sqrt(var_est);
    }
  }
}

template <bool UseFull>
__global__ void RangerPredictNodesKernel(
    const GPUNumNode* __restrict__ num_nodes,
    const GPUFullNode* __restrict__ full_nodes,
    const int64_t* __restrict__ tree_node_offsets,
    const int32_t* __restrict__ bin_offsets,
    const double* __restrict__ bin_bounds,
    const uint64_t* __restrict__ cat_bitsets,
    const float* __restrict__ x,
    int32_t n_rows_chunk,
    int32_t n_features,
    int32_t num_trees,
    int32_t* __restrict__ out_nodes) {
  const int32_t t = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  const int32_t r = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) +
                    static_cast<int32_t>(threadIdx.y);
  if (r >= n_rows_chunk || t >= num_trees) return;

  const float* x_row = x + static_cast<size_t>(r) * static_cast<size_t>(n_features);
  const int64_t base_off = tree_node_offsets[t];
  int32_t orig_nid;
  if constexpr (!UseFull) {
    orig_nid = TraverseNumRawDev(num_nodes + base_off, x_row).right;
  } else {
    orig_nid = TraverseFullRawDev(full_nodes + base_off, bin_offsets, bin_bounds, cat_bitsets, x_row).right;
  }
  out_nodes[static_cast<size_t>(r) * static_cast<size_t>(num_trees) + static_cast<size_t>(t)] = orig_nid;
}

// Quantiles: count total observations per test row across all T trees using 64-bit offsets (1 warp per row).
__global__ void QuantileCountObsKernel(
    const int32_t* __restrict__ nodes,
    const int64_t* __restrict__ qr_tree_node_offsets,
    const int64_t* __restrict__ qr_leaf_y_offsets,
    int32_t n_rows_chunk,
    int32_t num_trees,
    int64_t* __restrict__ row_obs_cnt) {
  const int32_t warp_id = (static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                           static_cast<int32_t>(threadIdx.x)) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (warp_id >= n_rows_chunk) return;

  const int32_t* row_nodes = nodes + static_cast<size_t>(warp_id) * static_cast<size_t>(num_trees);
  int64_t cnt = 0;
  for (int32_t t = lane; t < num_trees; t += 32) {
    const int64_t g_nid = qr_tree_node_offsets[t] + static_cast<int64_t>(row_nodes[t]);
    cnt += qr_leaf_y_offsets[g_nid + 1] - qr_leaf_y_offsets[g_nid];
  }
  for (int32_t off = 16; off > 0; off >>= 1) {
    cnt += __shfl_down_sync(0xFFFFFFFFu, cnt, off);
  }
  if (lane == 0) {
    row_obs_cnt[warp_id] = cnt;
  }
}

__global__ void ShiftOffsetsToInt32Kernel(
    const int64_t* __restrict__ row_offsets_i64,
    int32_t c0,
    int32_t cn,
    int64_t base_off,
    int32_t* __restrict__ out_i32) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (i > cn) return;
  out_i32[i] = static_cast<int32_t>(row_offsets_i64[c0 + i] - base_off);
}

// Quantiles: gather (y, scaled_w) for each row in the sub-chunk (1 block of 256 threads per row, 64-bit leaf offsets).
__global__ void QuantileGatherObsKernel(
    const int32_t* __restrict__ nodes,
    const int64_t* __restrict__ qr_tree_node_offsets,
    const int64_t* __restrict__ qr_leaf_y_offsets,
    const float* __restrict__ qr_leaf_y_vals,
    const double* __restrict__ qr_leaf_y_scaled_w,
    const int32_t* __restrict__ chunk_row_offsets,
    int32_t row_start_in_batch,
    int32_t num_trees,
    float* __restrict__ out_y,
    double* __restrict__ out_w) {
  const int32_t local_r = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t* row_nodes =
      nodes + static_cast<size_t>(row_start_in_batch + local_r) * static_cast<size_t>(num_trees);
  int32_t dst_base = chunk_row_offsets[local_r];

  using BlockScanT = cub::BlockScan<int32_t, 256>;
  __shared__ typename BlockScanT::TempStorage temp_storage;
  __shared__ int64_t s_off0[256];
  __shared__ int32_t s_cnt[256];
  __shared__ int32_t s_dst[256];

  for (int32_t t0 = 0; t0 < num_trees; t0 += 256) {
    const int32_t t = t0 + tid;
    int64_t off0 = 0;
    int32_t cnt = 0;
    if (t < num_trees) {
      const int64_t g_nid = qr_tree_node_offsets[t] + static_cast<int64_t>(row_nodes[t]);
      off0 = qr_leaf_y_offsets[g_nid];
      cnt = static_cast<int32_t>(qr_leaf_y_offsets[g_nid + 1] - off0);
    }
    int32_t excl = 0;
    int32_t wave_total = 0;
    BlockScanT(temp_storage).ExclusiveSum(cnt, excl, wave_total);
    s_off0[tid] = off0;
    s_cnt[tid] = cnt;
    s_dst[tid] = dst_base + excl;
    __syncthreads();

    const int32_t wave_n = ((num_trees - t0) < 256) ? (num_trees - t0) : 256;
    for (int32_t k = 0; k < wave_n; ++k) {
      const int32_t c = s_cnt[k];
      if (c == 0) continue;
      const int64_t src = s_off0[k];
      const int32_t dst = s_dst[k];
      for (int32_t i = tid; i < c; i += 256) {
        out_y[dst + i] = qr_leaf_y_vals[src + static_cast<int64_t>(i)];
        out_w[dst + i] = qr_leaf_y_scaled_w[src + static_cast<int64_t>(i)];
      }
    }
    dst_base += wave_total;
    __syncthreads();
  }
}

// Quantiles: 1 block of 256 threads per row; coalesced 256-wide global loads/stores into shared memory
// with exact sequential FP64 __dadd_rn prefix sum in shared memory + parallel binary search per quantile.
// Matches CPU PredictQuantiles bit-for-bit at exact cumulative-weight boundaries and on NaN quantiles.
__global__ void QuantileExtractKernel(
    const float* __restrict__ sorted_y,
    double* __restrict__ sorted_w,
    const int32_t* __restrict__ chunk_row_offsets,
    const double* __restrict__ quantiles,
    int32_t n_quantiles,
    double* __restrict__ out_quantiles) {
  __shared__ double s_w[256];
  __shared__ double s_total_w;

  const int32_t local_r = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t base = chunk_row_offsets[local_r];
  const int32_t cnt = chunk_row_offsets[local_r + 1] - base;
  double* dst = out_quantiles + static_cast<size_t>(local_r) * static_cast<size_t>(n_quantiles);

  if (cnt <= 0) {
    for (int32_t q = tid; q < n_quantiles; q += 256) {
      dst[q] = nan("");
    }
    return;
  }

  double running = 0.0;
  for (int32_t pos = 0; pos < cnt; pos += 256) {
    const int32_t i = pos + tid;
    if (i < cnt) s_w[tid] = sorted_w[base + i];
    __syncthreads();
    if (tid == 0) {
      const int32_t tile_n = ((cnt - pos) < 256) ? (cnt - pos) : 256;
      for (int32_t k = 0; k < tile_n; ++k) {
        running = __dadd_rn(running, s_w[k]);
        s_w[k] = running;
      }
    }
    __syncthreads();
    if (i < cnt) sorted_w[base + i] = s_w[tid];
  }
  if (tid == 0) {
    s_total_w = running;
  }
  __syncthreads();

  const double total_w = s_total_w;
  for (int32_t q = tid; q < n_quantiles; q += 256) {
    // Match CPU std::max(0.0, std::min(1.0, quantiles[q])) including NaN -> largest observation.
    double qv = quantiles[q];
    if (isnan(qv)) {
      dst[q] = static_cast<double>(sorted_y[base + cnt - 1]);
      continue;
    }
    if (qv < 0.0) qv = 0.0;
    if (qv > 1.0) qv = 1.0;
    const double target = __dmul_rn(qv, total_w);
    int32_t lo = 0;
    int32_t hi = cnt;
    while (lo < hi) {
      const int32_t mid = lo + ((hi - lo) >> 1);
      if (sorted_w[base + mid] < target) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    const int32_t idx = (lo < cnt) ? lo : (cnt - 1);
    dst[q] = static_cast<double>(sorted_y[base + idx]);
  }
}

}  // namespace

// ===========================================================================
// RangerCUDAPredictCache (cached flattened GPU forest + lazy SE/Quantreg tables)
// ===========================================================================

struct RangerCUDAPredictCache {
  int device_id = 0;
  int32_t num_trees = 0;
  int32_t n_features = 0;
  int32_t num_classes = 1;
  int32_t task_type = kRangerTaskRegression;
  int32_t out_dim = 1;
  bool use_full_nodes = false;

  ranger_detail::CudaBuf<int64_t> d_tree_node_offsets;
  ranger_detail::CudaBuf<GPUNumNode> d_num_nodes;
  ranger_detail::CudaBuf<GPUFullNode> d_full_nodes;
  ranger_detail::CudaBuf<double> d_impure_vals;
  ranger_detail::CudaBuf<int32_t> d_bin_offsets;
  ranger_detail::CudaBuf<double> d_bin_bounds;
  ranger_detail::CudaBuf<uint64_t> d_cat_bitsets;

  // Lazy SE cache (tree-major inbag_counts [T, n_rows]).
  mutable std::mutex se_mu;
  mutable std::atomic<bool> se_ready{false};
  mutable ranger_detail::CudaBuf<uint16_t> d_inbag_tm;

  // Lazy Quantreg cache (flattened leaf observation tables with 64-bit offsets and pre-scaled weights).
  mutable std::mutex qr_mu;
  mutable std::atomic<bool> qr_ready{false};
  mutable ranger_detail::CudaBuf<int64_t> d_qr_tree_node_offsets;
  mutable ranger_detail::CudaBuf<int64_t> d_qr_leaf_y_offsets;
  mutable ranger_detail::CudaBuf<float> d_qr_leaf_y_vals;
  mutable ranger_detail::CudaBuf<double> d_qr_leaf_y_scaled_w;

  ~RangerCUDAPredictCache() {
    int prev_dev = -1;
    const cudaError_t cur_err = cudaGetDevice(&prev_dev);
    if (cur_err == cudaErrorCudartUnloading) {
      d_tree_node_offsets.ptr = nullptr;
      d_num_nodes.ptr = nullptr;
      d_full_nodes.ptr = nullptr;
      d_impure_vals.ptr = nullptr;
      d_bin_offsets.ptr = nullptr;
      d_bin_bounds.ptr = nullptr;
      d_cat_bitsets.ptr = nullptr;
      d_inbag_tm.ptr = nullptr;
      d_qr_tree_node_offsets.ptr = nullptr;
      d_qr_leaf_y_offsets.ptr = nullptr;
      d_qr_leaf_y_vals.ptr = nullptr;
      d_qr_leaf_y_scaled_w.ptr = nullptr;
      return;
    }
    if (cur_err != cudaSuccess) {
      cudaGetLastError();
      prev_dev = -1;
    }
    bool switched = false;
    if (prev_dev != device_id) {
      if (cudaSetDevice(device_id) == cudaSuccess) {
        switched = true;
      } else {
        cudaGetLastError();
      }
    }
    d_qr_leaf_y_scaled_w.Free();
    d_qr_leaf_y_vals.Free();
    d_qr_leaf_y_offsets.Free();
    d_qr_tree_node_offsets.Free();
    d_inbag_tm.Free();
    d_cat_bitsets.Free();
    d_bin_bounds.Free();
    d_bin_offsets.Free();
    d_impure_vals.Free();
    d_full_nodes.Free();
    d_num_nodes.Free();
    d_tree_node_offsets.Free();
    if (switched && prev_dev >= 0) {
      if (cudaSetDevice(prev_dev) != cudaSuccess) cudaGetLastError();
    }
  }
};

namespace ranger_detail {

namespace {

// Temporary GPU forest chunk for trees [t_start, t_end), used during OOB/permutation evaluation
// so VRAM is bounded even for very large forests and never persists after fit().
struct ChunkedGPUForest {
  int mode = 0;  // 0 = binned, 1 = raw num, 2 = raw full
  CudaBuf<int64_t> d_tree_offsets;
  CudaBuf<GPUBinnedNode> d_binned_nodes;
  CudaBuf<double> d_binned_reg_vals;
  CudaBuf<GPUNumNode> d_num_nodes;
  CudaBuf<GPUFullNode> d_full_nodes;
  CudaBuf<double> d_impure_vals;
  CudaBuf<uint64_t> d_cat_bitsets;
};

void BuildGPUForestChunk(const RangerForestModel& model,
                         int32_t t_start,
                         int32_t t_end,
                         bool use_raw,
                         ChunkedGPUForest* out) {
  const int32_t n_chunk = t_end - t_start;
  const int32_t P = model.n_features;
  const int32_t C = model.num_classes;
  const int32_t task_type = model.params.task_type;
  const bool is_reg = (task_type == kRangerTaskRegression);
  const bool is_prob = (task_type == kRangerTaskProbability);
  const bool has_feat_cat_arr = (static_cast<int32_t>(model.is_categorical.size()) == P);

  std::vector<std::vector<int32_t>> orders(static_cast<size_t>(n_chunk));
  std::vector<std::vector<int32_t>> orig_to_new(static_cast<size_t>(n_chunk));
  std::vector<int64_t> tree_offsets(static_cast<size_t>(n_chunk) + 1, 0);

  bool use_full = false;
  if (use_raw) {
    use_full = (static_cast<uint32_t>(P) >= kGPUCatSplitFlag);
    if (!use_full && has_feat_cat_arr) {
      for (int32_t f = 0; f < P; ++f) {
        if (model.is_categorical[static_cast<size_t>(f)] != 0u) {
          use_full = true;
          break;
        }
      }
    }
  }

  for (int32_t lt = 0; lt < n_chunk; ++lt) {
    const RangerTree& tree = model.trees[static_cast<size_t>(t_start + lt)];
    BuildTreeOrder(tree, &orders[static_cast<size_t>(lt)], &orig_to_new[static_cast<size_t>(lt)]);
    tree_offsets[static_cast<size_t>(lt) + 1] =
        tree_offsets[static_cast<size_t>(lt)] + static_cast<int64_t>(orders[static_cast<size_t>(lt)].size());
    if (use_raw && !use_full) {
      for (int32_t u : orders[static_cast<size_t>(lt)]) {
        if (tree.left_child[static_cast<size_t>(u)] < 0) continue;
        if (tree.is_cat_split[static_cast<size_t>(u)] != 0u ||
            IsSubnormalFloatThresholdHost(tree.split_threshold[static_cast<size_t>(u)])) {
          use_full = true;
          break;
        }
      }
    }
  }

  const size_t total_nodes = static_cast<size_t>(tree_offsets[static_cast<size_t>(n_chunk)]);
  std::vector<double> impure_vals;
  std::vector<uint64_t> cat_bitsets;

  if (!use_raw) {
    out->mode = 0;
    std::vector<GPUBinnedNode> h_bnodes(total_nodes);
    std::vector<double> h_reg_vals;
    if (is_reg) h_reg_vals.assign(total_nodes, 0.0);
    int32_t impure_count = 0;
    for (int32_t lt = 0; lt < n_chunk; ++lt) {
      const RangerTree& tree = model.trees[static_cast<size_t>(t_start + lt)];
      const auto& ord = orders[static_cast<size_t>(lt)];
      const auto& o2n = orig_to_new[static_cast<size_t>(lt)];
      const int64_t base = tree_offsets[static_cast<size_t>(lt)];
      const int32_t cat_base = static_cast<int32_t>(cat_bitsets.size());
      cat_bitsets.insert(cat_bitsets.end(), tree.cat_bitsets.begin(), tree.cat_bitsets.end());
      for (size_t idx = 0; idx < ord.size(); ++idx) {
        const int32_t u = ord[idx];
        GPUBinnedNode& node = h_bnodes[static_cast<size_t>(base) + idx];
        const int32_t lc = tree.left_child[static_cast<size_t>(u)];
        if (lc >= 0) {
          const int32_t rc = tree.right_child[static_cast<size_t>(u)];
          const int32_t f = tree.split_feature[static_cast<size_t>(u)];
          const bool is_cat_sp = (tree.is_cat_split[static_cast<size_t>(u)] != 0u);
          uint32_t ff = static_cast<uint32_t>(f);
          if (is_cat_sp) ff |= kGPUCatSplitFlag;
          if (tree.default_left[static_cast<size_t>(u)] != 0u) ff |= kGPUDefaultLeftFlag;
          node.left = o2n[static_cast<size_t>(lc)];
          node.right = o2n[static_cast<size_t>(rc)];
          node.feat_flags = ff;
          node.aux = is_cat_sp ? (cat_base + tree.cat_mask_offset[static_cast<size_t>(u)])
                               : static_cast<int32_t>(tree.split_bin[static_cast<size_t>(u)]);
        } else {
          node.right = static_cast<int32_t>(idx);
          if (is_reg) {
            node.left = -1;
            node.feat_flags = 0u;
            node.aux = 0;
            h_reg_vals[static_cast<size_t>(base) + idx] = tree.node_values[static_cast<size_t>(u)];
          } else if (is_prob) {
            const double* vals = tree.node_values.data() + static_cast<size_t>(u) * static_cast<size_t>(C);
            uint32_t pure_c = 0u;
            if (IsPureProbLeafHost(vals, C, &pure_c)) {
              node.left = -1;
              node.feat_flags = pure_c;
              node.aux = 0;
            } else {
              node.left = -(impure_count + 1);
              node.feat_flags = kGPUCompactImpureLeaf;
              node.aux = 0;
              impure_vals.insert(impure_vals.end(), vals, vals + C);
              ++impure_count;
            }
          } else {
            const double* vals = tree.node_values.data() + static_cast<size_t>(u) * static_cast<size_t>(C);
            node.left = -1;
            node.feat_flags = HardVoteBestClassHost(vals, C);
            node.aux = 0;
          }
        }
      }
    }
    out->d_binned_nodes.Upload(h_bnodes.data(), h_bnodes.size());
    if (!h_reg_vals.empty()) out->d_binned_reg_vals.Upload(h_reg_vals.data(), h_reg_vals.size());
  } else if (!use_full) {
    out->mode = 1;
    std::vector<GPUNumNode> h_nodes(total_nodes);
    int32_t impure_count = 0;
    for (int32_t lt = 0; lt < n_chunk; ++lt) {
      const RangerTree& tree = model.trees[static_cast<size_t>(t_start + lt)];
      const auto& ord = orders[static_cast<size_t>(lt)];
      const auto& o2n = orig_to_new[static_cast<size_t>(lt)];
      const int64_t base = tree_offsets[static_cast<size_t>(lt)];
      for (size_t idx = 0; idx < ord.size(); ++idx) {
        const int32_t u = ord[idx];
        GPUNumNode& node = h_nodes[static_cast<size_t>(base) + idx];
        const int32_t lc = tree.left_child[static_cast<size_t>(u)];
        if (lc >= 0) {
          const int32_t rc = tree.right_child[static_cast<size_t>(u)];
          const int32_t f = tree.split_feature[static_cast<size_t>(u)];
          const uint32_t dl = (tree.default_left[static_cast<size_t>(u)] != 0u) ? kGPUDefaultLeftFlag : 0u;
          node.left = o2n[static_cast<size_t>(lc)];
          node.right = o2n[static_cast<size_t>(rc)];
          node.split.feat_dl = static_cast<uint32_t>(f) | dl;
          node.split.threshold = DoubleThresholdToFloatFloorHost(tree.split_threshold[static_cast<size_t>(u)]);
        } else {
          node.right = u;
          if (is_reg) {
            node.left = -1;
            node.leaf_val = tree.node_values[static_cast<size_t>(u)];
          } else if (is_prob) {
            const double* vals = tree.node_values.data() + static_cast<size_t>(u) * static_cast<size_t>(C);
            uint32_t pure_c = 0u;
            if (IsPureProbLeafHost(vals, C, &pure_c)) {
              node.left = -1;
              node.split.feat_dl = pure_c;
              node.split.threshold = 0.0f;
            } else {
              node.left = -(impure_count + 1);
              node.split.feat_dl = kGPUCompactImpureLeaf;
              node.split.threshold = 0.0f;
              impure_vals.insert(impure_vals.end(), vals, vals + C);
              ++impure_count;
            }
          } else {
            const double* vals = tree.node_values.data() + static_cast<size_t>(u) * static_cast<size_t>(C);
            node.left = -1;
            node.split.feat_dl = HardVoteBestClassHost(vals, C);
            node.split.threshold = 0.0f;
          }
        }
      }
    }
    out->d_num_nodes.Upload(h_nodes.data(), h_nodes.size());
  } else {
    out->mode = 2;
    std::vector<GPUFullNode> h_nodes(total_nodes);
    int32_t impure_count = 0;
    for (int32_t lt = 0; lt < n_chunk; ++lt) {
      const RangerTree& tree = model.trees[static_cast<size_t>(t_start + lt)];
      const auto& ord = orders[static_cast<size_t>(lt)];
      const auto& o2n = orig_to_new[static_cast<size_t>(lt)];
      const int64_t base = tree_offsets[static_cast<size_t>(lt)];
      const int32_t cat_base = static_cast<int32_t>(cat_bitsets.size());
      cat_bitsets.insert(cat_bitsets.end(), tree.cat_bitsets.begin(), tree.cat_bitsets.end());
      for (size_t idx = 0; idx < ord.size(); ++idx) {
        const int32_t u = ord[idx];
        GPUFullNode& node = h_nodes[static_cast<size_t>(base) + idx];
        node.pad0 = 0;
        node.pad1 = 0;
        const int32_t lc = tree.left_child[static_cast<size_t>(u)];
        if (lc >= 0) {
          const int32_t rc = tree.right_child[static_cast<size_t>(u)];
          const int32_t f = tree.split_feature[static_cast<size_t>(u)];
          const bool is_cat_sp = (tree.is_cat_split[static_cast<size_t>(u)] != 0u);
          const bool feat_cat = has_feat_cat_arr && (model.is_categorical[static_cast<size_t>(f)] != 0u);
          uint32_t ff = static_cast<uint32_t>(f);
          if (is_cat_sp) ff |= kGPUCatSplitFlag;
          if (feat_cat) ff |= kGPUCatFeatFlag;
          if (tree.default_left[static_cast<size_t>(u)] != 0u) ff |= kGPUDefaultLeftFlag;
          node.left = o2n[static_cast<size_t>(lc)];
          node.right = o2n[static_cast<size_t>(rc)];
          node.feat_flags = ff;
          node.aux = is_cat_sp ? (cat_base + tree.cat_mask_offset[static_cast<size_t>(u)])
                               : static_cast<int32_t>(tree.split_bin[static_cast<size_t>(u)]);
          node.threshold_val = tree.split_threshold[static_cast<size_t>(u)];
        } else {
          node.left = -1;
          node.right = u;
          node.aux = 0;
          node.threshold_val = 0.0;
          if (is_reg) {
            node.feat_flags = 0u;
            node.threshold_val = tree.node_values[static_cast<size_t>(u)];
          } else if (is_prob) {
            const double* vals = tree.node_values.data() + static_cast<size_t>(u) * static_cast<size_t>(C);
            uint32_t pure_c = 0u;
            if (IsPureProbLeafHost(vals, C, &pure_c)) {
              node.feat_flags = pure_c;
            } else {
              node.feat_flags = kGPUCompactImpureLeaf;
              node.aux = impure_count;
              impure_vals.insert(impure_vals.end(), vals, vals + C);
              ++impure_count;
            }
          } else {
            const double* vals = tree.node_values.data() + static_cast<size_t>(u) * static_cast<size_t>(C);
            node.feat_flags = HardVoteBestClassHost(vals, C);
          }
        }
      }
    }
    out->d_full_nodes.Upload(h_nodes.data(), h_nodes.size());
  }

  out->d_tree_offsets.Upload(tree_offsets.data(), tree_offsets.size());
  if (!impure_vals.empty()) out->d_impure_vals.Upload(impure_vals.data(), impure_vals.size());
  if (!cat_bitsets.empty()) out->d_cat_bitsets.Upload(cat_bitsets.data(), cat_bitsets.size());
}

std::shared_ptr<const RangerCUDAPredictCache> BuildCUDAPredictCache(
    const RangerForestModel& model,
    int device_id) {
  auto cache = std::make_shared<RangerCUDAPredictCache>();
  cache->device_id = device_id;
  const int32_t T = static_cast<int32_t>(model.trees.size());
  const int32_t P = model.n_features;
  const int32_t C = model.num_classes;
  const int32_t task_type = model.params.task_type;
  const bool is_reg = (task_type == kRangerTaskRegression);
  cache->num_trees = T;
  cache->n_features = P;
  cache->num_classes = C;
  cache->task_type = task_type;
  cache->out_dim = is_reg ? 1 : C;

  ChunkedGPUForest chunk;
  BuildGPUForestChunk(model, 0, T, /*use_raw=*/true, &chunk);
  cache->use_full_nodes = (chunk.mode == 2);
  cache->d_tree_node_offsets = std::move(chunk.d_tree_offsets);
  cache->d_num_nodes = std::move(chunk.d_num_nodes);
  cache->d_full_nodes = std::move(chunk.d_full_nodes);
  cache->d_impure_vals = std::move(chunk.d_impure_vals);
  cache->d_cat_bitsets = std::move(chunk.d_cat_bitsets);
  if (cache->use_full_nodes) {
    if (!model.bin_offsets.empty()) cache->d_bin_offsets.Upload(model.bin_offsets.data(), model.bin_offsets.size());
    if (!model.bin_bounds.empty()) cache->d_bin_bounds.Upload(model.bin_bounds.data(), model.bin_bounds.size());
  }
  return cache;
}

std::shared_ptr<const RangerCUDAPredictCache> GetOrBuildCUDAPredictCache(
    const RangerForestModel& model,
    int device_id) {
  std::lock_guard<std::mutex> lock(model.cuda_predict_cache_.mu);
  if (model.cuda_predict_cache_.owner && model.cuda_predict_cache_.owner->device_id == device_id) {
    return model.cuda_predict_cache_.owner;
  }
  auto built = BuildCUDAPredictCache(model, device_id);
  model.cuda_predict_cache_.owner = built;
  return built;
}

void EnsureSEInbagUploaded(const RangerForestModel& model, const RangerCUDAPredictCache& cache) {
  if (cache.se_ready.load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> lock(cache.se_mu);
  if (cache.se_ready.load(std::memory_order_relaxed)) return;
  const int32_t n_tr = model.n_rows;
  const int32_t T = cache.num_trees;
  CudaBuf<uint16_t> d_inbag_rm;
  d_inbag_rm.Upload(model.inbag_counts.data(), model.inbag_counts.size());
  cache.d_inbag_tm.Alloc(static_cast<size_t>(T) * static_cast<size_t>(n_tr));
  const dim3 block(32, 8);
  const dim3 grid((static_cast<uint32_t>(n_tr) + 31u) / 32u, (static_cast<uint32_t>(T) + 7u) / 8u);
  TransposeInbagRMtoTMKernel<<<grid, block>>>(d_inbag_rm.ptr, n_tr, T, cache.d_inbag_tm.ptr);
  RF_CUDA_CHECK(cudaGetLastError());
  RF_CUDA_CHECK(Falcata::SynchronizeCUDADeviceNoThrow());
  cache.se_ready.store(true, std::memory_order_release);
}

void EnsureQuantregUploaded(const RangerForestModel& model, const RangerCUDAPredictCache& cache) {
  if (cache.qr_ready.load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> lock(cache.qr_mu);
  if (cache.qr_ready.load(std::memory_order_relaxed)) return;
  const int32_t T = cache.num_trees;
  const double inv_t = 1.0 / static_cast<double>(T);

  std::vector<int64_t> qr_tree_node_offsets(static_cast<size_t>(T) + 1, 0);
  int64_t total_orig_nodes = 0;
  size_t total_obs = 0;
  for (int32_t t = 0; t < T; ++t) {
    const RangerTree& tree = model.trees[static_cast<size_t>(t)];
    qr_tree_node_offsets[static_cast<size_t>(t)] = total_orig_nodes;
    total_orig_nodes += static_cast<int64_t>(tree.left_child.size());
    total_obs += tree.leaf_y_vals.size();
  }
  qr_tree_node_offsets[static_cast<size_t>(T)] = total_orig_nodes;

  std::vector<int64_t> qr_leaf_y_offsets(static_cast<size_t>(total_orig_nodes) + 1, 0);
  std::vector<float> qr_leaf_y_vals;
  std::vector<double> qr_leaf_y_scaled_w;
  qr_leaf_y_vals.reserve(total_obs);
  qr_leaf_y_scaled_w.reserve(total_obs);

  size_t node_cursor = 0;
  for (int32_t t = 0; t < T; ++t) {
    const RangerTree& tree = model.trees[static_cast<size_t>(t)];
    const int32_t nn = static_cast<int32_t>(tree.left_child.size());
    for (int32_t nid = 0; nid < nn; ++nid) {
      qr_leaf_y_offsets[node_cursor] = static_cast<int64_t>(qr_leaf_y_vals.size());
      const int32_t off0 = tree.leaf_y_offsets[static_cast<size_t>(nid)];
      const int32_t off1 = tree.leaf_y_offsets[static_cast<size_t>(nid) + 1];
      double leaf_w = 0.0;
      for (int32_t k = off0; k < off1; ++k) {
        leaf_w += static_cast<double>(tree.leaf_y_weights[static_cast<size_t>(k)]);
      }
      if (leaf_w > 0.0) {
        const double w_scale = inv_t / leaf_w;
        for (int32_t k = off0; k < off1; ++k) {
          qr_leaf_y_vals.push_back(tree.leaf_y_vals[static_cast<size_t>(k)]);
          qr_leaf_y_scaled_w.push_back(static_cast<double>(tree.leaf_y_weights[static_cast<size_t>(k)]) * w_scale);
        }
      }
      ++node_cursor;
    }
  }
  qr_leaf_y_offsets[static_cast<size_t>(total_orig_nodes)] = static_cast<int64_t>(qr_leaf_y_vals.size());

  cache.d_qr_tree_node_offsets.Upload(qr_tree_node_offsets.data(), qr_tree_node_offsets.size());
  cache.d_qr_leaf_y_offsets.Upload(qr_leaf_y_offsets.data(), qr_leaf_y_offsets.size());
  if (!qr_leaf_y_vals.empty()) {
    cache.d_qr_leaf_y_vals.Upload(qr_leaf_y_vals.data(), qr_leaf_y_vals.size());
    cache.d_qr_leaf_y_scaled_w.Upload(qr_leaf_y_scaled_w.data(), qr_leaf_y_scaled_w.size());
  }
  cache.qr_ready.store(true, std::memory_order_release);
}

// Validate all caller pointers (rejecting cross-GPU mismatches) and resolve target CUDA device.
// Emits a warning if falling back to CPU because no usable CUDA device is present.
int ValidateAndResolvePredictDevice(const RangerForestModel& model,
                                    std::initializer_list<const void*> ptrs,
                                    bool* out_has_cuda) {
  bool any_dev = false;
  int fixed_dev = -1;
  for (const void* p : ptrs) {
    if (p == nullptr) continue;
    int p_dev = -1;
    if (RangerIsDevicePointer(p, &p_dev)) {
      any_dev = true;
      if (p_dev >= 0) {
        if (fixed_dev < 0) {
          fixed_dev = p_dev;
        } else if (fixed_dev != p_dev) {
          Log::Fatal("RangerForestModel::Predict: CUDA device pointers reside on different devices (%d vs %d).",
                     fixed_dev, p_dev);
        }
      }
    }
  }

  int dev_count = 0;
  const cudaError_t err = cudaGetDeviceCount(&dev_count);
  if (err != cudaSuccess || dev_count <= 0) {
    if (err != cudaSuccess) cudaGetLastError();
    if (any_dev) {
      Log::Fatal("RangerForestModel::Predict: CUDA device pointer passed but no usable CUDA device found.");
    }
    static std::atomic<bool> warned_fallback{false};
    if (!warned_fallback.exchange(true)) {
      Log::Warning("RangerForestModel::Predict: model requested CUDA prediction, but no usable CUDA device was found; "
                   "falling back to CPU.");
    }
    *out_has_cuda = false;
    return -1;
  }
  *out_has_cuda = true;
  if (fixed_dev >= 0 && fixed_dev < dev_count) {
    return fixed_dev;
  }
  if (model.params.gpu_device_id >= 0 && model.params.gpu_device_id < dev_count) {
    return model.params.gpu_device_id;
  }
  return 0;
}

}  // namespace

bool RangerIsDevicePointer(const void* ptr, int* out_device) {
  if (ptr == nullptr) return false;
  cudaPointerAttributes attr{};
  const cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged) {
    if (out_device != nullptr && attr.type == cudaMemoryTypeDevice) {
      *out_device = attr.device;
    }
    return true;
  }
  return false;
}

// ===========================================================================
// RangerRowSamplerCUDA implementation
// ===========================================================================

void RangerRowSamplerCUDA::Init(const RangerFitInput& input, const RangerParams& params, int32_t num_trees) {
  n_rows_ = input.n_rows;
  num_trees_ = num_trees;
  row_words_ = (n_rows_ + 31) / 32;
  replace_ = params.replace;
  seed_ = params.seed;
  pools_.clear();

  const bool is_clf = (params.task_type != kRangerTaskRegression);
  const int32_t n_cls = is_clf ? input.num_classes : 1;
  const bool use_per_class = (is_clf && input.per_class_sample_frac != nullptr);

  auto add_pool = [&](const std::vector<int32_t>& pool,
                      const std::vector<double>& pool_w,
                      int32_t k_draw,
                      uint32_t stream_tag) {
    if (pool.empty() || k_draw <= 0) return;
    PoolDev pd;
    pd.m = static_cast<int32_t>(pool.size());
    pd.k_draw = k_draw;
    pd.stream_tag = stream_tag;
    pd.uniform_w = pool_w.empty();
    if (!pd.uniform_w) {
      const double first = pool_w[0];
      pd.uniform_w = true;
      const bool relative = (params.sklearn_rules != 0 || params.split_rule == kRangerSplitGeurts);
      const double tolerance = relative ? 1e-12 * first : 1e-12;
      for (double v : pool_w) {
        if (std::fabs(v - first) > tolerance) {
          pd.uniform_w = false;
          break;
        }
      }
    }
    if (replace_ != 0 && !pd.uniform_w) {
      std::vector<double> cdf(static_cast<size_t>(pd.m));
      double acc = 0.0;
      for (int32_t i = 0; i < pd.m; ++i) {
        acc += pool_w[static_cast<size_t>(i)];
        cdf[static_cast<size_t>(i)] = acc;
      }
      if (!(acc > 0.0)) {
        pd.skip = true;
        return;
      }
      pd.total_w = acc;
      pd.d_cdf.Upload(cdf.data(), cdf.size());
    } else if (replace_ == 0 && !pd.uniform_w && std::min(pd.k_draw, pd.m) < pd.m) {
      pd.d_pool_w.Upload(pool_w.data(), pool_w.size());
    }
    pd.d_pool.Upload(pool.data(), pool.size());
    pools_.push_back(std::move(pd));
  };

  if (use_per_class) {
    std::vector<std::vector<int32_t>> cls_pool(static_cast<size_t>(n_cls));
    std::vector<std::vector<double>> cls_w(static_cast<size_t>(n_cls));
    for (int32_t r = 0; r < n_rows_; ++r) {
      const double w = (input.case_weights != nullptr) ? static_cast<double>(input.case_weights[r]) : 1.0;
      if (!CanDraw(input, params, r)) continue;
      const int32_t c = static_cast<int32_t>(input.y[r]);
      if (c >= 0 && c < n_cls) {
        cls_pool[static_cast<size_t>(c)].push_back(r);
        if (input.case_weights != nullptr) cls_w[static_cast<size_t>(c)].push_back(w);
      }
    }
    for (int32_t c = 0; c < n_cls; ++c) {
      const double frac = input.per_class_sample_frac[c];
      const int32_t k = std::max<int32_t>(
          1, static_cast<int32_t>(std::floor(frac * static_cast<double>(cls_pool[static_cast<size_t>(c)].size()) + 0.5)));
      add_pool(cls_pool[static_cast<size_t>(c)], cls_w[static_cast<size_t>(c)], k, static_cast<uint32_t>(c + 1));
    }
  } else {
    std::vector<int32_t> pool;
    std::vector<double> pool_w;
    pool.reserve(static_cast<size_t>(n_rows_));
    if (input.case_weights != nullptr) pool_w.reserve(static_cast<size_t>(n_rows_));
    for (int32_t r = 0; r < n_rows_; ++r) {
      const double w = (input.case_weights != nullptr) ? static_cast<double>(input.case_weights[r]) : 1.0;
      if (!CanDraw(input, params, r)) continue;
      pool.push_back(r);
      if (input.case_weights != nullptr) pool_w.push_back(w);
    }
    const int32_t k = std::max<int32_t>(
        1, static_cast<int32_t>(std::floor(params.sample_fraction * static_cast<double>(pool.size()) + 0.5)));
    add_pool(pool, pool_w, k, 0u);
  }

  d_inbag_bits_tm_.Alloc(static_cast<size_t>(num_trees_) * static_cast<size_t>(row_words_));
  RF_CUDA_CHECK(cudaMemsetAsync(d_inbag_bits_tm_.ptr, 0,
                                static_cast<size_t>(num_trees_) * static_cast<size_t>(row_words_) * sizeof(uint32_t),
                                nullptr));
}

void RangerRowSamplerCUDA::SampleBatch(
    int32_t t0,
    int32_t B,
    uint16_t* d_inbag,
    int32_t* d_row_idx,
    int32_t* d_root_len,
    std::vector<int32_t>* h_root_len,
    uint16_t* h_inbag_all_if_keep,
    int32_t total_trees_for_keep,
    int32_t n_threads) {
  const size_t batch_elems = static_cast<size_t>(B) * static_cast<size_t>(n_rows_);
  d_inbag_u32_.Alloc(batch_elems);
  RF_CUDA_CHECK(cudaMemsetAsync(d_inbag_u32_.ptr, 0, batch_elems * sizeof(uint32_t), nullptr));

  for (const PoolDev& pd : pools_) {
    if (pd.skip || pd.m <= 0 || pd.k_draw <= 0) continue;
    if (replace_ != 0) {
      const dim3 grid((static_cast<uint32_t>(pd.k_draw) + 255u) / 256u, static_cast<uint32_t>(B), 1u);
      if (pd.uniform_w) {
        SampleReplaceUniformKernel<<<grid, 256>>>(
            pd.d_pool.ptr, pd.m, pd.k_draw, t0, n_rows_, pd.stream_tag, seed_, d_inbag_u32_.ptr);
      } else {
        SampleReplaceWeightedKernel<<<grid, 256>>>(
            pd.d_pool.ptr, pd.d_cdf.ptr, pd.total_w, pd.m, pd.k_draw, t0, n_rows_, pd.stream_tag, seed_,
            d_inbag_u32_.ptr);
      }
      RF_CUDA_CHECK(cudaGetLastError());
    } else {
      const int32_t k_eff = std::min(pd.k_draw, pd.m);
      if (k_eff >= pd.m) {
        const dim3 grid((static_cast<uint32_t>(pd.m) + 255u) / 256u, static_cast<uint32_t>(B), 1u);
        SampleAllKernel<<<grid, 256>>>(pd.d_pool.ptr, pd.m, n_rows_, d_inbag_u32_.ptr);
        RF_CUDA_CHECK(cudaGetLastError());
      } else if (pd.uniform_w) {
        if (pd.m <= 8192) {
          const size_t smem = static_cast<size_t>(pd.m) * sizeof(int32_t);
          SampleFisherYatesSmemKernel<<<static_cast<uint32_t>(B), 256, smem>>>(
              pd.d_pool.ptr, pd.m, k_eff, t0, n_rows_, pd.stream_tag, seed_, d_inbag_u32_.ptr);
          RF_CUDA_CHECK(cudaGetLastError());
        } else {
          size_t free_mem = 0;
          size_t total_mem = 0;
          size_t fy_budget = 256ULL << 20;
          if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
            fy_budget = std::min<size_t>(fy_budget, std::max<size_t>(64ULL << 20, free_mem / 4));
          } else {
            cudaGetLastError();
          }
          const int32_t b_chunk = std::max<int32_t>(
              1, std::min<int32_t>(B, static_cast<int32_t>(fy_budget / (static_cast<size_t>(pd.m) * sizeof(int32_t)))));
          d_fy_tmp_.Alloc(static_cast<size_t>(b_chunk) * static_cast<size_t>(pd.m));
          for (int32_t b0 = 0; b0 < B; b0 += b_chunk) {
            const int32_t b_cur = std::min(b_chunk, B - b0);
            const dim3 grid_cp((static_cast<uint32_t>(pd.m) + 255u) / 256u, static_cast<uint32_t>(b_cur), 1u);
            CopyPoolToFYTmpKernel<<<grid_cp, 256>>>(pd.d_pool.ptr, pd.m, d_fy_tmp_.ptr);
            RF_CUDA_CHECK(cudaGetLastError());
            SampleFisherYatesGlobalKernel<<<static_cast<uint32_t>(b_cur), 1>>>(
                d_fy_tmp_.ptr, pd.m, k_eff, t0, b0, n_rows_, pd.stream_tag, seed_, d_inbag_u32_.ptr);
            RF_CUDA_CHECK(cudaGetLastError());
          }
        }
      } else {
        // Weighted without-replacement via Efraimidis-Spirakis + stable CUB segmented radix sort descending
        // (preserving ascending pool order on equal keys, matching CPU SampleTreeRows).
        const int32_t b_chunk = std::max<int32_t>(
            1, std::min<int32_t>(B, static_cast<int32_t>((128ULL << 20) / (static_cast<size_t>(pd.m) * 24u))));
        const size_t chunk_elems = static_cast<size_t>(b_chunk) * static_cast<size_t>(pd.m);
        d_es_keys_.Alloc(chunk_elems);
        d_es_keys_sorted_.Alloc(chunk_elems);
        d_es_vals_.Alloc(chunk_elems);
        d_es_vals_sorted_.Alloc(chunk_elems);
        std::vector<int32_t> h_off(static_cast<size_t>(b_chunk) + 1);
        for (int32_t sb = 0; sb <= b_chunk; ++sb) h_off[static_cast<size_t>(sb)] = sb * pd.m;
        d_es_offsets_.Upload(h_off.data(), h_off.size());

        for (int32_t b0 = 0; b0 < B; b0 += b_chunk) {
          const int32_t b_cur = std::min(b_chunk, B - b0);
          const int32_t num_items = b_cur * pd.m;
          const dim3 grid_k((static_cast<uint32_t>(pd.m) + 255u) / 256u, static_cast<uint32_t>(b_cur), 1u);
          SampleESKeysKernel<<<grid_k, 256>>>(
              pd.d_pool.ptr, pd.d_pool_w.ptr, pd.m, t0, b0, pd.stream_tag, seed_,
              d_es_keys_.ptr, d_es_vals_.ptr);
          RF_CUDA_CHECK(cudaGetLastError());

          size_t temp_bytes = 0;
          RF_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairsDescending(
              nullptr, temp_bytes,
              d_es_keys_.ptr, d_es_keys_sorted_.ptr,
              d_es_vals_.ptr, d_es_vals_sorted_.ptr,
              num_items, b_cur, d_es_offsets_.ptr, d_es_offsets_.ptr + 1));
          d_cub_temp_.Alloc(std::max<size_t>(1, temp_bytes));
          RF_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairsDescending(
              d_cub_temp_.ptr, temp_bytes,
              d_es_keys_.ptr, d_es_keys_sorted_.ptr,
              d_es_vals_.ptr, d_es_vals_sorted_.ptr,
              num_items, b_cur, d_es_offsets_.ptr, d_es_offsets_.ptr + 1));

          const dim3 grid_m((static_cast<uint32_t>(k_eff) + 255u) / 256u, static_cast<uint32_t>(b_cur), 1u);
          SampleESMarkKernel<<<grid_m, 256>>>(
              d_es_vals_sorted_.ptr, pd.m, k_eff, b0, n_rows_, d_inbag_u32_.ptr);
          RF_CUDA_CHECK(cudaGetLastError());
        }
      }
    }
  }

  // Pack uint16_t inbag + 1-bit inbag mask + compact ascending active row indices on device.
  const int32_t tiles = (n_rows_ + 255) / 256;
  d_tile_counts_.Alloc(static_cast<size_t>(B) * static_cast<size_t>(tiles));
  const dim3 grid_comp(static_cast<uint32_t>(tiles), static_cast<uint32_t>(B), 1u);
  CompactCountAndPackKernel<<<grid_comp, 256>>>(
      d_inbag_u32_.ptr, n_rows_, t0, row_words_, tiles,
      d_inbag, d_inbag_bits_tm_.ptr, d_tile_counts_.ptr);
  RF_CUDA_CHECK(cudaGetLastError());

  PrefixSumTileCountsKernel<<<static_cast<uint32_t>(B), 256>>>(d_tile_counts_.ptr, tiles, d_root_len);
  RF_CUDA_CHECK(cudaGetLastError());

  CompactScatterRowsKernel<<<grid_comp, 256>>>(
      d_inbag_bits_tm_.ptr, d_tile_counts_.ptr, n_rows_, t0, row_words_, tiles, d_row_idx);
  RF_CUDA_CHECK(cudaGetLastError());

  h_root_len->resize(static_cast<size_t>(B));
  RF_CUDA_CHECK(cudaMemcpy(h_root_len->data(), d_root_len, static_cast<size_t>(B) * sizeof(int32_t),
                           cudaMemcpyDeviceToHost));

  if (h_inbag_all_if_keep != nullptr) {
    h_inbag_stage_.resize(batch_elems);
    RF_CUDA_CHECK(cudaMemcpy(h_inbag_stage_.data(), d_inbag, batch_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    const int32_t n_thr = std::max(1, n_threads);
    (void)n_thr;
    #pragma omp parallel for num_threads(n_thr) schedule(static)
    for (int32_t r = 0; r < n_rows_; ++r) {
      uint16_t* dst = h_inbag_all_if_keep + static_cast<size_t>(r) * static_cast<size_t>(total_trees_for_keep) +
                      static_cast<size_t>(t0);
      for (int32_t b = 0; b < B; ++b) {
        dst[b] = h_inbag_stage_[static_cast<size_t>(b) * static_cast<size_t>(n_rows_) + static_cast<size_t>(r)];
      }
    }
  }
}

void RangerRowSamplerCUDA::ComputeGeurtsMinWeightBatch(
    int32_t B,
    const uint16_t* d_inbag,
    const int64_t* d_q_weight,
    int64_t unit,
    double min_weight_fraction,
    std::vector<int64_t>* h_min_weight) {
  h_min_weight->assign(static_cast<size_t>(B), 1);
  if (!(min_weight_fraction > 0.0)) return;
  d_min_weight_.Alloc(static_cast<size_t>(B));
  GeurtsMinWeightKernel<<<static_cast<uint32_t>(B), 256>>>(
      d_inbag, d_q_weight, unit, min_weight_fraction, n_rows_, d_min_weight_.ptr);
  RF_CUDA_CHECK(cudaGetLastError());
  RF_CUDA_CHECK(cudaMemcpy(h_min_weight->data(), d_min_weight_.ptr,
                           static_cast<size_t>(B) * sizeof(int64_t), cudaMemcpyDeviceToHost));
}

void RangerRowSamplerCUDA::ReleaseScratch() {
  d_inbag_u32_.Free();
  d_tile_counts_.Free();
  d_fy_tmp_.Free();
  d_es_keys_.Free();
  d_es_keys_sorted_.Free();
  d_es_vals_.Free();
  d_es_vals_sorted_.Free();
  d_es_offsets_.Free();
  d_cub_temp_.Free();
  d_min_weight_.Free();
  h_inbag_stage_.clear();
  h_inbag_stage_.shrink_to_fit();
}

void RangerGatherQuantLeafObsCUDA(
    const int32_t* d_row_idx,
    const uint16_t* d_inbag,
    const float* d_y,
    int32_t n_rows,
    int32_t B,
    const std::vector<std::vector<std::pair<int32_t, std::pair<int32_t, int32_t>>>>& quant_leaf_ranges,
    RangerTree* trees_batch) {
  std::vector<QuantLeafCopyJob> jobs;
  std::vector<int64_t> tree_packed_start(static_cast<size_t>(B) + 1, 0);
  int64_t total_obs = 0;

  for (int32_t b = 0; b < B; ++b) {
    RangerTree& tree = trees_batch[b];
    const int32_t n_nodes = static_cast<int32_t>(tree.left_child.size());
    std::vector<std::pair<int32_t, int32_t>> node_range(static_cast<size_t>(n_nodes), {0, 0});
    for (const auto& kv : quant_leaf_ranges[static_cast<size_t>(b)]) {
      node_range[static_cast<size_t>(kv.first)] = kv.second;
    }
    tree.leaf_y_offsets.assign(static_cast<size_t>(n_nodes) + 1, 0);
    int32_t tree_obs = 0;
    tree_packed_start[static_cast<size_t>(b)] = total_obs;
    for (int32_t nid = 0; nid < n_nodes; ++nid) {
      const auto rg = node_range[static_cast<size_t>(nid)];
      const int32_t len = rg.second - rg.first;
      if (len > 0) {
        jobs.push_back(QuantLeafCopyJob{b, rg.first, len, total_obs});
        total_obs += static_cast<int64_t>(len);
        tree_obs += len;
      }
      tree.leaf_y_offsets[static_cast<size_t>(nid) + 1] = tree_obs;
    }
  }
  tree_packed_start[static_cast<size_t>(B)] = total_obs;
  if (total_obs <= 0) return;

  CudaBuf<QuantLeafCopyJob> d_jobs;
  CudaBuf<float> d_packed_y, d_packed_w;
  d_jobs.Upload(jobs.data(), jobs.size());
  d_packed_y.Alloc(static_cast<size_t>(total_obs));
  d_packed_w.Alloc(static_cast<size_t>(total_obs));

  constexpr size_t kMaxJobBlocks = 65535;
  for (size_t j0 = 0; j0 < jobs.size(); j0 += kMaxJobBlocks) {
    const int32_t nj = static_cast<int32_t>(std::min(kMaxJobBlocks, jobs.size() - j0));
    GatherQuantLeafObsKernel<<<static_cast<uint32_t>(nj), 64>>>(
        d_jobs.ptr + j0, nj, d_row_idx, d_inbag, d_y, n_rows, d_packed_y.ptr, d_packed_w.ptr);
    RF_CUDA_CHECK(cudaGetLastError());
  }

  std::vector<float> h_y(static_cast<size_t>(total_obs));
  std::vector<float> h_w(static_cast<size_t>(total_obs));
  RF_CUDA_CHECK(cudaMemcpy(h_y.data(), d_packed_y.ptr, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
  RF_CUDA_CHECK(cudaMemcpy(h_w.data(), d_packed_w.ptr, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost));

  for (int32_t b = 0; b < B; ++b) {
    const int64_t s0 = tree_packed_start[static_cast<size_t>(b)];
    const int64_t s1 = tree_packed_start[static_cast<size_t>(b) + 1];
    trees_batch[b].leaf_y_vals.assign(h_y.begin() + s0, h_y.begin() + s1);
    trees_batch[b].leaf_y_weights.assign(h_w.begin() + s0, h_w.begin() + s1);
  }
}

void BuildPoolInbagBitsCUDA(const int32_t* d_pool,
                            int32_t pool_size,
                            int32_t n_rows,
                            int32_t num_trees,
                            CudaBuf<uint32_t>* out_inbag_bits_tm) {
  const int32_t row_words = (n_rows + 31) / 32;
  out_inbag_bits_tm->Alloc(static_cast<size_t>(num_trees) * static_cast<size_t>(row_words));
  RF_CUDA_CHECK(cudaMemsetAsync(out_inbag_bits_tm->ptr, 0,
                                static_cast<size_t>(num_trees) * static_cast<size_t>(row_words) * sizeof(uint32_t),
                                nullptr));
  if (pool_size > 0) {
    BuildPoolSingleTreeBitsKernel<<<(static_cast<uint32_t>(pool_size) + 255u) / 256u, 256>>>(
        d_pool, pool_size, out_inbag_bits_tm->ptr);
    RF_CUDA_CHECK(cudaGetLastError());
    if (num_trees > 1) {
      ReplicateTreeBitsKernel<<<(static_cast<uint32_t>(row_words) + 255u) / 256u, 256>>>(
          row_words, num_trees, out_inbag_bits_tm->ptr);
      RF_CUDA_CHECK(cudaGetLastError());
    }
  }
}

// ===========================================================================
// Component 2: ComputeOOBAndPermImportanceCUDA (bounded VRAM, chunked trees & x)
// ===========================================================================

void ComputeOOBAndPermImportanceCUDA(const RangerFitInput& input,
                                     const RangerParams& params,
                                     const uint8_t* d_bins,
                                     const float* d_y,
                                     const uint32_t* d_inbag_bits_tm,
                                     RangerForestModel* model) {
  const int32_t n = input.n_rows;
  const int32_t P = input.n_features;
  const int32_t T = static_cast<int32_t>(model->trees.size());
  const int32_t C = model->num_classes;
  const bool is_reg = (params.task_type == kRangerTaskRegression);
  const int32_t out_dim = is_reg ? 1 : C;
  const int32_t row_words = (n + 31) / 32;

  auto fill_empty_oob = [&]() {
    model->oob_predictions.assign(static_cast<size_t>(std::max(0, n)) * static_cast<size_t>(out_dim),
                                  std::numeric_limits<double>::quiet_NaN());
    model->oob_error = std::numeric_limits<double>::quiet_NaN();
    if (params.local_importance != 0) {
      model->local_importance.assign(static_cast<size_t>(std::max(0, n)) * static_cast<size_t>(P), 0.0);
    }
    if (params.importance_mode == kRangerImpPermutation) {
      model->importance_raw.assign(static_cast<size_t>(P), 0.0);
      model->importance_normalized.assign(static_cast<size_t>(P), 0.0);
    }
  };

  if (n <= 0 || T <= 0) {
    fill_empty_oob();
    return;
  }

  CudaBuf<uint8_t> d_holdout_excl;
  if (params.holdout != 0 && input.case_weights != nullptr) {
    std::vector<uint8_t> h_excl(static_cast<size_t>(n), 0u);
    for (int32_t r = 0; r < n; ++r) {
      h_excl[static_cast<size_t>(r)] = (input.case_weights[r] > 0.0f) ? 1u : 0u;
    }
    d_holdout_excl.Upload(h_excl.data(), h_excl.size());
  }

  // Fast exit when no row qualifies as OOB (e.g. bootstrap=False, sample_fraction=1.0, holdout=False):
  // skips uploading raw x and tree nodes completely.
  {
    CudaBuf<int32_t> d_any_oob;
    d_any_oob.Alloc(1);
    RF_CUDA_CHECK(cudaMemsetAsync(d_any_oob.ptr, 0, sizeof(int32_t), nullptr));
    CheckAnyOOBKernel<<<(static_cast<uint32_t>(n) + 255u) / 256u, 256>>>(
        d_inbag_bits_tm, d_holdout_excl.ptr, d_y, n, T, row_words, d_any_oob.ptr);
    RF_CUDA_CHECK(cudaGetLastError());
    int32_t h_any = 0;
    RF_CUDA_CHECK(cudaMemcpy(&h_any, d_any_oob.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (h_any == 0) {
      fill_empty_oob();
      return;
    }
  }

  const bool use_raw = (params.split_rule == kRangerSplitGeurts || params.sklearn_rules != 0);
  const bool need_perm_or_local = (params.importance_mode == kRangerImpPermutation || params.local_importance != 0);

  // Categorical bin metadata (uploaded once when use_raw).
  CudaBuf<int32_t> d_bin_offsets;
  CudaBuf<double> d_bin_bounds;
  if (use_raw) {
    if (!model->bin_offsets.empty()) d_bin_offsets.Upload(model->bin_offsets.data(), model->bin_offsets.size());
    if (!model->bin_bounds.empty()) d_bin_bounds.Upload(model->bin_bounds.data(), model->bin_bounds.size());
  }

  // Decide whether full raw x fits comfortably in bounded VRAM (<= 128 MiB) or should be streamed in row chunks.
  const size_t full_x_bytes = static_cast<size_t>(n) * static_cast<size_t>(P) * sizeof(float);
  constexpr size_t kOOBRawXBudget = 128ULL << 20;
  const bool x_fits_once = use_raw && (full_x_bytes <= kOOBRawXBudget || need_perm_or_local);
  CudaBuf<float> d_x_full;
  CudaBuf<float> d_x_chunk;
  int32_t x_row_chunk = n;
  if (use_raw) {
    if (x_fits_once) {
      d_x_full.Upload(input.x, static_cast<size_t>(n) * static_cast<size_t>(P));
    } else {
      x_row_chunk = std::max<int32_t>(
          1, std::min<int32_t>(n, static_cast<int32_t>(kOOBRawXBudget / std::max<size_t>(1, static_cast<size_t>(P) * sizeof(float)))));
      d_x_chunk.Alloc(static_cast<size_t>(x_row_chunk) * static_cast<size_t>(P));
    }
  }

  // Step 1: OOB predictions & OOB error in bounded tree chunks (<= 64 trees and <= 4M nodes per chunk).
  CudaBuf<double> d_oob_sum;
  CudaBuf<int32_t> d_oob_cnt;
  d_oob_sum.Alloc(static_cast<size_t>(n) * static_cast<size_t>(out_dim));
  d_oob_cnt.Alloc(static_cast<size_t>(n));
  RF_CUDA_CHECK(cudaMemsetAsync(d_oob_sum.ptr, 0,
                                static_cast<size_t>(n) * static_cast<size_t>(out_dim) * sizeof(double), nullptr));
  RF_CUDA_CHECK(cudaMemsetAsync(d_oob_cnt.ptr, 0, static_cast<size_t>(n) * sizeof(int32_t), nullptr));

  constexpr int64_t kMaxNodesPerChunk = 4000000LL;
  constexpr int32_t kMaxTreesPerChunk = 64;

  auto next_tree_chunk_end = [&](int32_t t0, int32_t max_t) -> int32_t {
    int64_t acc_nodes = 0;
    int32_t t1 = t0;
    while (t1 < T && (t1 - t0) < max_t) {
      const int64_t nn = static_cast<int64_t>(model->trees[static_cast<size_t>(t1)].left_child.size());
      if (t1 > t0 && acc_nodes + nn > kMaxNodesPerChunk) break;
      acc_nodes += nn;
      ++t1;
    }
    return t1;
  };

  for (int32_t t0 = 0; t0 < T;) {
    const int32_t t1 = next_tree_chunk_end(t0, kMaxTreesPerChunk);
    const int32_t n_tc = t1 - t0;
    ChunkedGPUForest chunk;
    BuildGPUForestChunk(*model, t0, t1, use_raw, &chunk);

    if (!use_raw || x_fits_once) {
      const uint32_t grid_r = (static_cast<uint32_t>(n) + 255u) / 256u;
      if (chunk.mode == 0) {
        RangerOOBAccumChunkKernel<0><<<grid_r, 256>>>(
            chunk.d_binned_nodes.ptr, nullptr, nullptr, chunk.d_tree_offsets.ptr, chunk.d_binned_reg_vals.ptr,
            chunk.d_impure_vals.ptr, nullptr, nullptr, chunk.d_cat_bitsets.ptr, d_bins, nullptr,
            d_inbag_bits_tm, d_holdout_excl.ptr, n, 0, n, P, t0, n_tc, row_words, params.task_type, C,
            d_oob_sum.ptr, d_oob_cnt.ptr);
      } else if (chunk.mode == 1) {
        RangerOOBAccumChunkKernel<1><<<grid_r, 256>>>(
            nullptr, chunk.d_num_nodes.ptr, nullptr, chunk.d_tree_offsets.ptr, nullptr,
            chunk.d_impure_vals.ptr, nullptr, nullptr, nullptr, nullptr, d_x_full.ptr,
            d_inbag_bits_tm, d_holdout_excl.ptr, n, 0, n, P, t0, n_tc, row_words, params.task_type, C,
            d_oob_sum.ptr, d_oob_cnt.ptr);
      } else {
        RangerOOBAccumChunkKernel<2><<<grid_r, 256>>>(
            nullptr, nullptr, chunk.d_full_nodes.ptr, chunk.d_tree_offsets.ptr, nullptr,
            chunk.d_impure_vals.ptr, d_bin_offsets.ptr, d_bin_bounds.ptr, chunk.d_cat_bitsets.ptr, nullptr,
            d_x_full.ptr, d_inbag_bits_tm, d_holdout_excl.ptr, n, 0, n, P, t0, n_tc, row_words, params.task_type, C,
            d_oob_sum.ptr, d_oob_cnt.ptr);
      }
      RF_CUDA_CHECK(cudaGetLastError());
    } else {
      for (int32_t r0 = 0; r0 < n; r0 += x_row_chunk) {
        const int32_t cn = std::min(x_row_chunk, n - r0);
        RF_CUDA_CHECK(cudaMemcpy(d_x_chunk.ptr, input.x + static_cast<size_t>(r0) * static_cast<size_t>(P),
                                 static_cast<size_t>(cn) * static_cast<size_t>(P) * sizeof(float),
                                 cudaMemcpyHostToDevice));
        const uint32_t grid_r = (static_cast<uint32_t>(cn) + 255u) / 256u;
        if (chunk.mode == 1) {
          RangerOOBAccumChunkKernel<1><<<grid_r, 256>>>(
              nullptr, chunk.d_num_nodes.ptr, nullptr, chunk.d_tree_offsets.ptr, nullptr,
              chunk.d_impure_vals.ptr, nullptr, nullptr, nullptr, nullptr, d_x_chunk.ptr,
              d_inbag_bits_tm, d_holdout_excl.ptr, n, r0, cn, P, t0, n_tc, row_words, params.task_type, C,
              d_oob_sum.ptr, d_oob_cnt.ptr);
        } else {
          RangerOOBAccumChunkKernel<2><<<grid_r, 256>>>(
              nullptr, nullptr, chunk.d_full_nodes.ptr, chunk.d_tree_offsets.ptr, nullptr,
              chunk.d_impure_vals.ptr, d_bin_offsets.ptr, d_bin_bounds.ptr, chunk.d_cat_bitsets.ptr, nullptr,
              d_x_chunk.ptr, d_inbag_bits_tm, d_holdout_excl.ptr, n, r0, cn, P, t0, n_tc, row_words, params.task_type, C,
              d_oob_sum.ptr, d_oob_cnt.ptr);
        }
        RF_CUDA_CHECK(cudaGetLastError());
      }
    }
    t0 = t1;
  }

  d_x_chunk.Free();

  const uint32_t grid_fin = (static_cast<uint32_t>(n) + 255u) / 256u;
  CudaBuf<double> d_blk_err_sum;
  CudaBuf<int32_t> d_blk_err_cnt;
  d_blk_err_sum.Alloc(static_cast<size_t>(grid_fin));
  d_blk_err_cnt.Alloc(static_cast<size_t>(grid_fin));

  RangerOOBFinalizeKernel<<<grid_fin, 256>>>(
      d_y, d_oob_cnt.ptr, n, params.task_type, C, d_oob_sum.ptr, d_blk_err_sum.ptr, d_blk_err_cnt.ptr);
  RF_CUDA_CHECK(cudaGetLastError());

  model->oob_predictions.resize(static_cast<size_t>(n) * static_cast<size_t>(out_dim));
  RF_CUDA_CHECK(cudaMemcpy(model->oob_predictions.data(), d_oob_sum.ptr,
                           model->oob_predictions.size() * sizeof(double), cudaMemcpyDeviceToHost));

  std::vector<double> h_blk_err(static_cast<size_t>(grid_fin));
  std::vector<int32_t> h_blk_cnt(static_cast<size_t>(grid_fin));
  RF_CUDA_CHECK(cudaMemcpy(h_blk_err.data(), d_blk_err_sum.ptr,
                           static_cast<size_t>(grid_fin) * sizeof(double), cudaMemcpyDeviceToHost));
  RF_CUDA_CHECK(cudaMemcpy(h_blk_cnt.data(), d_blk_err_cnt.ptr,
                           static_cast<size_t>(grid_fin) * sizeof(int32_t), cudaMemcpyDeviceToHost));
  double err_sum = 0.0;
  int64_t err_cnt = 0;
  for (uint32_t b = 0; b < grid_fin; ++b) {
    err_sum += h_blk_err[b];
    err_cnt += h_blk_cnt[b];
  }
  model->oob_error = (err_cnt > 0) ? (err_sum / static_cast<double>(err_cnt))
                                   : std::numeric_limits<double>::quiet_NaN();

  d_oob_sum.Free();
  d_blk_err_sum.Free();
  d_blk_err_cnt.Free();

  if (!need_perm_or_local) {
    return;
  }

  // Step 2: Chunked OOB permutation importance & local importance.
  std::vector<std::vector<int32_t>> tree_used_feats(static_cast<size_t>(T));
  std::vector<uint8_t> feat_seen(static_cast<size_t>(P), 0u);
  for (int32_t t = 0; t < T; ++t) {
    const RangerTree& tree = model->trees[static_cast<size_t>(t)];
    auto& uf = tree_used_feats[static_cast<size_t>(t)];
    for (int32_t f : tree.split_feature) {
      if (f >= 0 && f < P && feat_seen[static_cast<size_t>(f)] == 0u) {
        feat_seen[static_cast<size_t>(f)] = 1u;
        uf.push_back(f);
      }
    }
    for (int32_t f : uf) feat_seen[static_cast<size_t>(f)] = 0u;
  }

  CudaBuf<double> d_tree_perm;
  d_tree_perm.Alloc(static_cast<size_t>(T) * static_cast<size_t>(P));
  RF_CUDA_CHECK(cudaMemsetAsync(d_tree_perm.ptr, 0,
                                static_cast<size_t>(T) * static_cast<size_t>(P) * sizeof(double), nullptr));

  CudaBuf<double> d_local_imp;
  const bool want_local = (params.local_importance != 0);
  if (want_local) {
    d_local_imp.Alloc(static_cast<size_t>(n) * static_cast<size_t>(P));
    RF_CUDA_CHECK(cudaMemsetAsync(d_local_imp.ptr, 0,
                                  static_cast<size_t>(n) * static_cast<size_t>(P) * sizeof(double), nullptr));
  }

  const size_t bytes_per_tree_perm = static_cast<size_t>(n) * (sizeof(int32_t) + sizeof(double)) +
                                     static_cast<size_t>(row_words) * sizeof(uint32_t);
  const int32_t b_perm_max = std::max<int32_t>(
      1, std::min<int32_t>(T, std::min<int32_t>(64, static_cast<int32_t>((128ULL << 20) / std::max<size_t>(1, bytes_per_tree_perm)))));
  const int32_t tiles = (n + 255) / 256;

  CudaBuf<uint32_t> d_oob_valid_bits;
  CudaBuf<int32_t> d_tile_counts;
  CudaBuf<int32_t> d_n_oob;
  CudaBuf<int32_t> d_oob_rows;
  CudaBuf<double> d_base_loss;
  CudaBuf<PermJobDev> d_jobs;
  CudaBuf<double> d_job_partials;

  d_oob_valid_bits.Alloc(static_cast<size_t>(b_perm_max) * static_cast<size_t>(row_words));
  d_tile_counts.Alloc(static_cast<size_t>(b_perm_max) * static_cast<size_t>(tiles));
  d_n_oob.Alloc(static_cast<size_t>(b_perm_max));
  d_oob_rows.Alloc(static_cast<size_t>(b_perm_max) * static_cast<size_t>(n));
  d_base_loss.Alloc(static_cast<size_t>(b_perm_max) * static_cast<size_t>(n));

  std::vector<int32_t> h_n_oob(static_cast<size_t>(b_perm_max));
  const uint32_t seed_xored = params.seed ^ 0xA5A5A5A5u;
  std::vector<PermJobDev> jobs;

  for (int32_t t0 = 0; t0 < T;) {
    const int32_t t1 = next_tree_chunk_end(t0, b_perm_max);
    const int32_t B_cur = t1 - t0;

    ChunkedGPUForest chunk;
    BuildGPUForestChunk(*model, t0, t1, use_raw, &chunk);

    const dim3 grid_c(static_cast<uint32_t>(tiles), static_cast<uint32_t>(B_cur), 1u);
    CompactOOBCountKernel<<<grid_c, 256>>>(
        d_inbag_bits_tm, d_holdout_excl.ptr, d_y, n, t0, row_words, tiles,
        d_oob_valid_bits.ptr, d_tile_counts.ptr);
    RF_CUDA_CHECK(cudaGetLastError());

    PrefixSumTileCountsKernel<<<static_cast<uint32_t>(B_cur), 256>>>(d_tile_counts.ptr, tiles, d_n_oob.ptr);
    RF_CUDA_CHECK(cudaGetLastError());

    CompactOOBScatterKernel<<<grid_c, 256>>>(
        d_oob_valid_bits.ptr, d_tile_counts.ptr, n, row_words, tiles, d_oob_rows.ptr);
    RF_CUDA_CHECK(cudaGetLastError());

    RF_CUDA_CHECK(cudaMemcpy(h_n_oob.data(), d_n_oob.ptr,
                             static_cast<size_t>(B_cur) * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int32_t max_noob = 0;
    for (int32_t sb = 0; sb < B_cur; ++sb) max_noob = std::max(max_noob, h_n_oob[static_cast<size_t>(sb)]);
    if (max_noob <= 1) {
      t0 = t1;
      continue;
    }

    const dim3 grid_bl((static_cast<uint32_t>(max_noob) + 255u) / 256u, static_cast<uint32_t>(B_cur), 1u);
    if (chunk.mode == 0) {
      ComputeOOBBaseLossKernel<0><<<grid_bl, 256>>>(
          chunk.d_binned_nodes.ptr, nullptr, nullptr, chunk.d_tree_offsets.ptr, chunk.d_binned_reg_vals.ptr,
          chunk.d_impure_vals.ptr, nullptr, nullptr, chunk.d_cat_bitsets.ptr, d_bins, nullptr, d_y,
          d_oob_rows.ptr, d_n_oob.ptr, n, P, params.task_type, C, d_base_loss.ptr);
    } else if (chunk.mode == 1) {
      ComputeOOBBaseLossKernel<1><<<grid_bl, 256>>>(
          nullptr, chunk.d_num_nodes.ptr, nullptr, chunk.d_tree_offsets.ptr, nullptr,
          chunk.d_impure_vals.ptr, nullptr, nullptr, nullptr, nullptr, d_x_full.ptr, d_y,
          d_oob_rows.ptr, d_n_oob.ptr, n, P, params.task_type, C, d_base_loss.ptr);
    } else {
      ComputeOOBBaseLossKernel<2><<<grid_bl, 256>>>(
          nullptr, nullptr, chunk.d_full_nodes.ptr, chunk.d_tree_offsets.ptr, nullptr,
          chunk.d_impure_vals.ptr, d_bin_offsets.ptr, d_bin_bounds.ptr, chunk.d_cat_bitsets.ptr, nullptr,
          d_x_full.ptr, d_y, d_oob_rows.ptr, d_n_oob.ptr, n, P, params.task_type, C, d_base_loss.ptr);
    }
    RF_CUDA_CHECK(cudaGetLastError());

    auto dispatch_perm_jobs = [&](const std::vector<PermJobDev>& batch_jobs) {
      if (batch_jobs.empty()) return;
      constexpr size_t kMaxJobsChunk = 32768;
      for (size_t j0 = 0; j0 < batch_jobs.size(); j0 += kMaxJobsChunk) {
        const int32_t nj = static_cast<int32_t>(std::min(kMaxJobsChunk, batch_jobs.size() - j0));
        int32_t max_noob_chunk = 0;
        for (int32_t k = 0; k < nj; ++k) {
          max_noob_chunk = std::max(max_noob_chunk, batch_jobs[j0 + static_cast<size_t>(k)].n_oob);
        }
        int32_t blocks_per_job = std::max<int32_t>(1, std::min<int32_t>(64, (2048 + nj - 1) / nj));
        blocks_per_job = std::min<int32_t>(blocks_per_job, std::max<int32_t>(1, (max_noob_chunk + 255) / 256));

        d_jobs.Upload(batch_jobs.data() + j0, static_cast<size_t>(nj));
        d_job_partials.Alloc(static_cast<size_t>(nj) * static_cast<size_t>(blocks_per_job));

        const dim3 grid_p(static_cast<uint32_t>(blocks_per_job), static_cast<uint32_t>(nj), 1u);
        if (chunk.mode == 0) {
          PermImportanceJobsKernel<0><<<grid_p, 256>>>(
              d_jobs.ptr, chunk.d_binned_nodes.ptr, nullptr, nullptr, chunk.d_tree_offsets.ptr,
              chunk.d_binned_reg_vals.ptr, chunk.d_impure_vals.ptr, nullptr, nullptr, chunk.d_cat_bitsets.ptr,
              d_bins, nullptr, d_y, d_oob_rows.ptr, d_base_loss.ptr, n, P, params.task_type, C, seed_xored,
              blocks_per_job, d_job_partials.ptr, want_local ? d_local_imp.ptr : nullptr);
        } else if (chunk.mode == 1) {
          PermImportanceJobsKernel<1><<<grid_p, 256>>>(
              d_jobs.ptr, nullptr, chunk.d_num_nodes.ptr, nullptr, chunk.d_tree_offsets.ptr,
              nullptr, chunk.d_impure_vals.ptr, nullptr, nullptr, nullptr,
              nullptr, d_x_full.ptr, d_y, d_oob_rows.ptr, d_base_loss.ptr, n, P, params.task_type, C, seed_xored,
              blocks_per_job, d_job_partials.ptr, want_local ? d_local_imp.ptr : nullptr);
        } else {
          PermImportanceJobsKernel<2><<<grid_p, 256>>>(
              d_jobs.ptr, nullptr, nullptr, chunk.d_full_nodes.ptr, chunk.d_tree_offsets.ptr,
              nullptr, chunk.d_impure_vals.ptr, d_bin_offsets.ptr, d_bin_bounds.ptr, chunk.d_cat_bitsets.ptr,
              nullptr, d_x_full.ptr, d_y, d_oob_rows.ptr, d_base_loss.ptr, n, P, params.task_type, C, seed_xored,
              blocks_per_job, d_job_partials.ptr, want_local ? d_local_imp.ptr : nullptr);
        }
        RF_CUDA_CHECK(cudaGetLastError());

        ReducePermJobsKernel<<<(static_cast<uint32_t>(nj) + 255u) / 256u, 256>>>(
            d_jobs.ptr, d_job_partials.ptr, nj, blocks_per_job, P, d_tree_perm.ptr);
        RF_CUDA_CHECK(cudaGetLastError());
      }
    };

    if (!want_local) {
      jobs.clear();
      for (int32_t sb = 0; sb < B_cur; ++sb) {
        const int32_t n_oob = h_n_oob[static_cast<size_t>(sb)];
        if (n_oob <= 1) continue;
        const int32_t perm_bits = RFComputeFeistelBits(n_oob);
        for (int32_t f : tree_used_feats[static_cast<size_t>(t0 + sb)]) {
          jobs.push_back(PermJobDev{sb, t0 + sb, f, n_oob, perm_bits});
        }
      }
      dispatch_perm_jobs(jobs);
    } else {
      for (int32_t sb = 0; sb < B_cur; ++sb) {
        const int32_t n_oob = h_n_oob[static_cast<size_t>(sb)];
        if (n_oob <= 1) continue;
        const int32_t perm_bits = RFComputeFeistelBits(n_oob);
        jobs.clear();
        for (int32_t f : tree_used_feats[static_cast<size_t>(t0 + sb)]) {
          jobs.push_back(PermJobDev{sb, t0 + sb, f, n_oob, perm_bits});
        }
        dispatch_perm_jobs(jobs);
      }
    }
    t0 = t1;
  }

  if (want_local) {
    const size_t total_loc = static_cast<size_t>(n) * static_cast<size_t>(P);
    const uint32_t grid_loc = static_cast<uint32_t>((total_loc + 255u) / 256u);
    ScaleLocalImportanceKernel<<<grid_loc, 256>>>(d_oob_cnt.ptr, n, P, d_local_imp.ptr);
    RF_CUDA_CHECK(cudaGetLastError());
    model->local_importance.resize(total_loc);
    RF_CUDA_CHECK(cudaMemcpy(model->local_importance.data(), d_local_imp.ptr,
                             total_loc * sizeof(double), cudaMemcpyDeviceToHost));
  }

  if (params.importance_mode == kRangerImpPermutation) {
    CudaBuf<double> d_imp_raw;
    d_imp_raw.Alloc(static_cast<size_t>(P));
    FinalizePermImportanceKernel<<<(static_cast<uint32_t>(P) + 255u) / 256u, 256>>>(
        d_tree_perm.ptr, T, P, params.scale_permutation_importance, d_imp_raw.ptr);
    RF_CUDA_CHECK(cudaGetLastError());

    model->importance_raw.resize(static_cast<size_t>(P));
    RF_CUDA_CHECK(cudaMemcpy(model->importance_raw.data(), d_imp_raw.ptr,
                             static_cast<size_t>(P) * sizeof(double), cudaMemcpyDeviceToHost));

    model->importance_normalized.assign(static_cast<size_t>(P), 0.0);
    double total = 0.0;
    for (int32_t f = 0; f < P; ++f) {
      if (model->importance_raw[static_cast<size_t>(f)] > 0.0) {
        total += model->importance_raw[static_cast<size_t>(f)];
      }
    }
    for (int32_t f = 0; f < P; ++f) {
      model->importance_normalized[static_cast<size_t>(f)] =
          (total > 0.0) ? (model->importance_raw[static_cast<size_t>(f)] / total) : 0.0;
    }
  }
}

// ===========================================================================
// Component 3: RangerPredictCUDA / PredictTerminalNodesCUDA / PredictQuantilesCUDA
// ===========================================================================

bool RangerPredictCUDA(const RangerForestModel& model,
                       const float* x,
                       int32_t n_test,
                       int32_t se_mode,
                       double* out_preds,
                       double* out_se) {
  const bool want_se = (se_mode != kRangerSENone && out_se != nullptr);
  bool has_cuda = false;
  const int target_dev = ValidateAndResolvePredictDevice(
      model, {x, out_preds, want_se ? out_se : nullptr}, &has_cuda);
  if (!has_cuda) return false;

  const bool x_dev = RangerIsDevicePointer(x);
  const bool pred_dev = RangerIsDevicePointer(out_preds);
  const bool se_dev = want_se && RangerIsDevicePointer(out_se);

  CudaDeviceGuard guard(target_dev);
  const auto cache = GetOrBuildCUDAPredictCache(model, target_dev);
  const int32_t P = cache->n_features;
  const int32_t T = cache->num_trees;
  const int32_t C = cache->num_classes;
  const int32_t out_dim = cache->out_dim;

  if (!want_se) {
    const size_t bytes_per_row =
        (x_dev ? 0 : static_cast<size_t>(P) * sizeof(float)) +
        (pred_dev ? 0 : static_cast<size_t>(out_dim) * sizeof(double));
    const int32_t max_chunk = (bytes_per_row > 0)
        ? std::max<int32_t>(1, std::min<int32_t>(n_test, static_cast<int32_t>((256ULL << 20) / bytes_per_row)))
        : n_test;

    CudaBuf<float> d_x_buf;
    CudaBuf<double> d_out_buf;
    if (!x_dev) d_x_buf.Alloc(static_cast<size_t>(max_chunk) * static_cast<size_t>(P));
    if (!pred_dev) d_out_buf.Alloc(static_cast<size_t>(max_chunk) * static_cast<size_t>(out_dim));

    for (int32_t r0 = 0; r0 < n_test; r0 += max_chunk) {
      const int32_t cn = std::min(max_chunk, n_test - r0);
      const float* d_x_ptr = x_dev ? (x + static_cast<size_t>(r0) * static_cast<size_t>(P)) : d_x_buf.ptr;
      if (!x_dev) {
        RF_CUDA_CHECK(cudaMemcpy(d_x_buf.ptr, x + static_cast<size_t>(r0) * static_cast<size_t>(P),
                                 static_cast<size_t>(cn) * static_cast<size_t>(P) * sizeof(float),
                                 cudaMemcpyHostToDevice));
      }
      double* d_out_ptr = pred_dev ? (out_preds + static_cast<size_t>(r0) * static_cast<size_t>(out_dim))
                                   : d_out_buf.ptr;

      const bool use_warp = (cn < 4096 && T >= 32 && (cache->task_type == kRangerTaskRegression || C <= 32));
      if (use_warp) {
        const uint32_t grid_w = (static_cast<uint32_t>(cn) + 3u) / 4u;
        if (!cache->use_full_nodes) {
          RangerPredictWarpKernel<false><<<grid_w, 128>>>(
              cache->d_num_nodes.ptr, nullptr, cache->d_tree_node_offsets.ptr, cache->d_impure_vals.ptr,
              nullptr, nullptr, nullptr, d_x_ptr, cn, P, T, cache->task_type, C, d_out_ptr);
        } else {
          RangerPredictWarpKernel<true><<<grid_w, 128>>>(
              nullptr, cache->d_full_nodes.ptr, cache->d_tree_node_offsets.ptr, cache->d_impure_vals.ptr,
              cache->d_bin_offsets.ptr, cache->d_bin_bounds.ptr, cache->d_cat_bitsets.ptr,
              d_x_ptr, cn, P, T, cache->task_type, C, d_out_ptr);
        }
        RF_CUDA_CHECK(cudaGetLastError());
      } else {
        constexpr int32_t kTileT = 64;
        const uint32_t grid_r = (static_cast<uint32_t>(cn) + 255u) / 256u;
        for (int32_t t0 = 0; t0 < T; t0 += kTileT) {
          const int32_t t1 = std::min(T, t0 + kTileT);
          if (!cache->use_full_nodes) {
            RangerPredictTiledKernel<false><<<grid_r, 256>>>(
                cache->d_num_nodes.ptr, nullptr, cache->d_tree_node_offsets.ptr, cache->d_impure_vals.ptr,
                nullptr, nullptr, nullptr, d_x_ptr, cn, P, t0, t1, T, cache->task_type, C, d_out_ptr);
          } else {
            RangerPredictTiledKernel<true><<<grid_r, 256>>>(
                nullptr, cache->d_full_nodes.ptr, cache->d_tree_node_offsets.ptr, cache->d_impure_vals.ptr,
                cache->d_bin_offsets.ptr, cache->d_bin_bounds.ptr, cache->d_cat_bitsets.ptr,
                d_x_ptr, cn, P, t0, t1, T, cache->task_type, C, d_out_ptr);
          }
          RF_CUDA_CHECK(cudaGetLastError());
        }
      }

      if (!pred_dev) {
        RF_CUDA_CHECK(cudaMemcpy(out_preds + static_cast<size_t>(r0) * static_cast<size_t>(out_dim), d_out_buf.ptr,
                                 static_cast<size_t>(cn) * static_cast<size_t>(out_dim) * sizeof(double),
                                 cudaMemcpyDeviceToHost));
      }
    }
    if (pred_dev) RF_CUDA_CHECK(Falcata::SynchronizeCUDADeviceNoThrow());
    return true;
  }

  // Standard error path: include x, per-tree, and output buffers in budget and cap chunk to gridDim.y <= 65535.
  EnsureSEInbagUploaded(model, *cache);
  const size_t bytes_per_row_se =
      (x_dev ? 0 : static_cast<size_t>(P) * sizeof(float)) +
      static_cast<size_t>(out_dim) * static_cast<size_t>(T) * sizeof(double) +
      (pred_dev ? 0 : static_cast<size_t>(out_dim) * sizeof(double)) +
      (se_dev ? 0 : static_cast<size_t>(out_dim) * sizeof(double));
  constexpr int32_t kMaxSEChunkRows = 65535 * 8;
  const int32_t max_chunk = std::max<int32_t>(
      1, std::min<int32_t>(n_test, std::min<int32_t>(
             kMaxSEChunkRows, static_cast<int32_t>((128ULL << 20) / std::max<size_t>(1, bytes_per_row_se)))));

  CudaBuf<float> d_x_buf;
  CudaBuf<double> d_per_tree;
  CudaBuf<double> d_out_buf;
  CudaBuf<double> d_se_buf;
  if (!x_dev) d_x_buf.Alloc(static_cast<size_t>(max_chunk) * static_cast<size_t>(P));
  d_per_tree.Alloc(static_cast<size_t>(max_chunk) * static_cast<size_t>(out_dim) * static_cast<size_t>(T));
  if (!pred_dev) d_out_buf.Alloc(static_cast<size_t>(max_chunk) * static_cast<size_t>(out_dim));
  if (!se_dev) d_se_buf.Alloc(static_cast<size_t>(max_chunk) * static_cast<size_t>(out_dim));

  for (int32_t r0 = 0; r0 < n_test; r0 += max_chunk) {
    const int32_t cn = std::min(max_chunk, n_test - r0);
    const float* d_x_ptr = x_dev ? (x + static_cast<size_t>(r0) * static_cast<size_t>(P)) : d_x_buf.ptr;
    if (!x_dev) {
      RF_CUDA_CHECK(cudaMemcpy(d_x_buf.ptr, x + static_cast<size_t>(r0) * static_cast<size_t>(P),
                               static_cast<size_t>(cn) * static_cast<size_t>(P) * sizeof(float),
                               cudaMemcpyHostToDevice));
    }
    double* d_out_ptr = pred_dev ? (out_preds + static_cast<size_t>(r0) * static_cast<size_t>(out_dim))
                                 : d_out_buf.ptr;
    double* d_se_ptr = se_dev ? (out_se + static_cast<size_t>(r0) * static_cast<size_t>(out_dim))
                              : d_se_buf.ptr;

    const dim3 blk_pt(32, 8);
    const dim3 grd_pt((static_cast<uint32_t>(T) + 31u) / 32u, (static_cast<uint32_t>(cn) + 7u) / 8u);
    if (!cache->use_full_nodes) {
      RangerPredictPerTreeKernel<false><<<grd_pt, blk_pt>>>(
          cache->d_num_nodes.ptr, nullptr, cache->d_tree_node_offsets.ptr, cache->d_impure_vals.ptr,
          nullptr, nullptr, nullptr, d_x_ptr, cn, P, T, cache->task_type, C, d_per_tree.ptr);
    } else {
      RangerPredictPerTreeKernel<true><<<grd_pt, blk_pt>>>(
          nullptr, cache->d_full_nodes.ptr, cache->d_tree_node_offsets.ptr, cache->d_impure_vals.ptr,
          cache->d_bin_offsets.ptr, cache->d_bin_bounds.ptr, cache->d_cat_bitsets.ptr,
          d_x_ptr, cn, P, T, cache->task_type, C, d_per_tree.ptr);
    }
    RF_CUDA_CHECK(cudaGetLastError());

    const uint32_t n_rd = static_cast<uint32_t>(cn) * static_cast<uint32_t>(out_dim);
    RangerSEFinalizeKernel<<<n_rd, 256>>>(
        d_per_tree.ptr, cache->d_inbag_tm.ptr, model.n_rows, T, se_mode, d_out_ptr, d_se_ptr);
    RF_CUDA_CHECK(cudaGetLastError());

    if (!pred_dev) {
      RF_CUDA_CHECK(cudaMemcpy(out_preds + static_cast<size_t>(r0) * static_cast<size_t>(out_dim), d_out_buf.ptr,
                               static_cast<size_t>(cn) * static_cast<size_t>(out_dim) * sizeof(double),
                               cudaMemcpyDeviceToHost));
    }
    if (!se_dev) {
      RF_CUDA_CHECK(cudaMemcpy(out_se + static_cast<size_t>(r0) * static_cast<size_t>(out_dim), d_se_buf.ptr,
                               static_cast<size_t>(cn) * static_cast<size_t>(out_dim) * sizeof(double),
                               cudaMemcpyDeviceToHost));
    }
  }
  if (pred_dev || se_dev) RF_CUDA_CHECK(Falcata::SynchronizeCUDADeviceNoThrow());
  return true;
}

bool RangerPredictTerminalNodesCUDA(const RangerForestModel& model,
                                    const float* x,
                                    int32_t n_test,
                                    int32_t* out_nodes) {
  bool has_cuda = false;
  const int target_dev = ValidateAndResolvePredictDevice(model, {x, out_nodes}, &has_cuda);
  if (!has_cuda) return false;

  const bool x_dev = RangerIsDevicePointer(x);
  const bool out_dev = RangerIsDevicePointer(out_nodes);

  CudaDeviceGuard guard(target_dev);
  const auto cache = GetOrBuildCUDAPredictCache(model, target_dev);
  const int32_t P = cache->n_features;
  const int32_t T = cache->num_trees;

  const size_t bytes_per_row =
      (x_dev ? 0 : static_cast<size_t>(P) * sizeof(float)) +
      (out_dev ? 0 : static_cast<size_t>(T) * sizeof(int32_t));
  const int32_t max_chunk = (bytes_per_row > 0)
      ? std::max<int32_t>(1, std::min<int32_t>(n_test, static_cast<int32_t>((256ULL << 20) / bytes_per_row)))
      : n_test;

  CudaBuf<float> d_x_buf;
  CudaBuf<int32_t> d_nodes_buf;
  if (!x_dev) d_x_buf.Alloc(static_cast<size_t>(max_chunk) * static_cast<size_t>(P));
  if (!out_dev) d_nodes_buf.Alloc(static_cast<size_t>(max_chunk) * static_cast<size_t>(T));

  for (int32_t r0 = 0; r0 < n_test; r0 += max_chunk) {
    const int32_t cn = std::min(max_chunk, n_test - r0);
    const float* d_x_ptr = x_dev ? (x + static_cast<size_t>(r0) * static_cast<size_t>(P)) : d_x_buf.ptr;
    if (!x_dev) {
      RF_CUDA_CHECK(cudaMemcpy(d_x_buf.ptr, x + static_cast<size_t>(r0) * static_cast<size_t>(P),
                               static_cast<size_t>(cn) * static_cast<size_t>(P) * sizeof(float),
                               cudaMemcpyHostToDevice));
    }
    int32_t* d_out_ptr = out_dev ? (out_nodes + static_cast<size_t>(r0) * static_cast<size_t>(T)) : d_nodes_buf.ptr;

    const dim3 blk(32, 8);
    constexpr int32_t kMaxStripe = 65535 * 8;
    for (int32_t s0 = 0; s0 < cn; s0 += kMaxStripe) {
      const int32_t sn = std::min(kMaxStripe, cn - s0);
      const dim3 grd((static_cast<uint32_t>(T) + 31u) / 32u, (static_cast<uint32_t>(sn) + 7u) / 8u);
      if (!cache->use_full_nodes) {
        RangerPredictNodesKernel<false><<<grd, blk>>>(
            cache->d_num_nodes.ptr, nullptr, cache->d_tree_node_offsets.ptr,
            nullptr, nullptr, nullptr,
            d_x_ptr + static_cast<size_t>(s0) * static_cast<size_t>(P),
            sn, P, T, d_out_ptr + static_cast<size_t>(s0) * static_cast<size_t>(T));
      } else {
        RangerPredictNodesKernel<true><<<grd, blk>>>(
            nullptr, cache->d_full_nodes.ptr, cache->d_tree_node_offsets.ptr,
            cache->d_bin_offsets.ptr, cache->d_bin_bounds.ptr, cache->d_cat_bitsets.ptr,
            d_x_ptr + static_cast<size_t>(s0) * static_cast<size_t>(P),
            sn, P, T, d_out_ptr + static_cast<size_t>(s0) * static_cast<size_t>(T));
      }
      RF_CUDA_CHECK(cudaGetLastError());
    }

    if (!out_dev) {
      RF_CUDA_CHECK(cudaMemcpy(out_nodes + static_cast<size_t>(r0) * static_cast<size_t>(T), d_nodes_buf.ptr,
                               static_cast<size_t>(cn) * static_cast<size_t>(T) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost));
    }
  }
  if (out_dev) RF_CUDA_CHECK(Falcata::SynchronizeCUDADeviceNoThrow());
  return true;
}

bool RangerPredictQuantilesCUDA(const RangerForestModel& model,
                                const float* x,
                                int32_t n_test,
                                const double* quantiles,
                                int32_t n_quantiles,
                                double* out_quantiles) {
  bool has_cuda = false;
  const int target_dev = ValidateAndResolvePredictDevice(model, {x, quantiles, out_quantiles}, &has_cuda);
  if (!has_cuda) return false;

  const bool x_dev = RangerIsDevicePointer(x);
  const bool q_dev = RangerIsDevicePointer(quantiles);
  const bool out_dev = RangerIsDevicePointer(out_quantiles);

  CudaDeviceGuard guard(target_dev);
  const auto cache = GetOrBuildCUDAPredictCache(model, target_dev);
  EnsureQuantregUploaded(model, *cache);

  const int32_t P = cache->n_features;
  const int32_t T = cache->num_trees;

  CudaBuf<double> d_q_buf;
  const double* d_q_ptr = quantiles;
  if (!q_dev) {
    d_q_buf.Upload(quantiles, static_cast<size_t>(n_quantiles));
    d_q_ptr = d_q_buf.ptr;
  }

  const size_t node_bytes_per_row =
      (x_dev ? 0 : static_cast<size_t>(P) * sizeof(float)) + static_cast<size_t>(T) * sizeof(int32_t);
  const int32_t row_batch = std::max<int32_t>(
      1, std::min<int32_t>(n_test, std::min<int32_t>(16384, static_cast<int32_t>((64ULL << 20) / std::max<size_t>(1, node_bytes_per_row)))));

  CudaBuf<float> d_x_buf;
  CudaBuf<int32_t> d_nodes;
  CudaBuf<int64_t> d_row_obs_cnt;
  CudaBuf<int64_t> d_row_obs_offsets;
  CudaBuf<int32_t> d_chunk_offsets_i32;
  CudaBuf<float> d_obs_y, d_obs_y_sorted;
  CudaBuf<double> d_obs_w, d_obs_w_sorted;
  CudaBuf<uint8_t> d_cub_temp;
  CudaBuf<double> d_out_buf;

  if (!x_dev) d_x_buf.Alloc(static_cast<size_t>(row_batch) * static_cast<size_t>(P));
  d_nodes.Alloc(static_cast<size_t>(row_batch) * static_cast<size_t>(T));
  d_row_obs_cnt.Alloc(static_cast<size_t>(row_batch) + 1);
  d_row_obs_offsets.Alloc(static_cast<size_t>(row_batch) + 1);
  d_chunk_offsets_i32.Alloc(static_cast<size_t>(row_batch) + 1);
  if (!out_dev) d_out_buf.Alloc(static_cast<size_t>(row_batch) * static_cast<size_t>(n_quantiles));

  constexpr int64_t kMaxChunkObs = 8000000LL;

  for (int32_t r0 = 0; r0 < n_test; r0 += row_batch) {
    const int32_t bn = std::min(row_batch, n_test - r0);
    const float* d_x_ptr = x_dev ? (x + static_cast<size_t>(r0) * static_cast<size_t>(P)) : d_x_buf.ptr;
    if (!x_dev) {
      RF_CUDA_CHECK(cudaMemcpy(d_x_buf.ptr, x + static_cast<size_t>(r0) * static_cast<size_t>(P),
                               static_cast<size_t>(bn) * static_cast<size_t>(P) * sizeof(float),
                               cudaMemcpyHostToDevice));
    }

    const dim3 blk(32, 8);
    const dim3 grd((static_cast<uint32_t>(T) + 31u) / 32u, (static_cast<uint32_t>(bn) + 7u) / 8u);
    if (!cache->use_full_nodes) {
      RangerPredictNodesKernel<false><<<grd, blk>>>(
          cache->d_num_nodes.ptr, nullptr, cache->d_tree_node_offsets.ptr,
          nullptr, nullptr, nullptr, d_x_ptr, bn, P, T, d_nodes.ptr);
    } else {
      RangerPredictNodesKernel<true><<<grd, blk>>>(
          nullptr, cache->d_full_nodes.ptr, cache->d_tree_node_offsets.ptr,
          cache->d_bin_offsets.ptr, cache->d_bin_bounds.ptr, cache->d_cat_bitsets.ptr,
          d_x_ptr, bn, P, T, d_nodes.ptr);
    }
    RF_CUDA_CHECK(cudaGetLastError());

    // Compute per-row observation counts and exclusive prefix offsets completely on GPU.
    RF_CUDA_CHECK(cudaMemsetAsync(d_row_obs_cnt.ptr + bn, 0, sizeof(int64_t), nullptr));
    const uint32_t grid_cnt = (static_cast<uint32_t>(bn) + 3u) / 4u;
    QuantileCountObsKernel<<<grid_cnt, 128>>>(
        d_nodes.ptr, cache->d_qr_tree_node_offsets.ptr, cache->d_qr_leaf_y_offsets.ptr,
        bn, T, d_row_obs_cnt.ptr);
    RF_CUDA_CHECK(cudaGetLastError());

    size_t scan_temp = 0;
    RF_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, scan_temp, d_row_obs_cnt.ptr, d_row_obs_offsets.ptr, bn + 1));
    d_cub_temp.Alloc(std::max<size_t>(1, scan_temp));
    RF_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        d_cub_temp.ptr, scan_temp, d_row_obs_cnt.ptr, d_row_obs_offsets.ptr, bn + 1));

    // Read back only the single scalar total observation count (8 bytes).
    int64_t batch_total_obs = 0;
    RF_CUDA_CHECK(cudaMemcpy(&batch_total_obs, d_row_obs_offsets.ptr + bn, sizeof(int64_t), cudaMemcpyDeviceToHost));

    double* batch_out_ptr = out_dev ? (out_quantiles + static_cast<size_t>(r0) * static_cast<size_t>(n_quantiles))
                                    : d_out_buf.ptr;

    auto read_offset = [&](int32_t idx) -> int64_t {
      int64_t v = 0;
      RF_CUDA_CHECK(cudaMemcpy(&v, d_row_obs_offsets.ptr + idx, sizeof(int64_t), cudaMemcpyDeviceToHost));
      return v;
    };

    int32_t c0 = 0;
    int64_t base_off = 0;
    while (c0 < bn) {
      int32_t c1 = bn;
      int64_t end_off = batch_total_obs;
      if (end_off - base_off > kMaxChunkObs) {
        // Binary search the largest c1 in (c0, bn] whose chunk_obs <= kMaxChunkObs using O(log bn) scalar reads.
        int32_t lo = c0 + 1;
        int32_t hi = bn;
        c1 = c0 + 1;
        end_off = read_offset(c1);
        while (lo <= hi) {
          const int32_t mid = lo + ((hi - lo) >> 1);
          const int64_t mid_off = read_offset(mid);
          if (mid_off - base_off <= kMaxChunkObs) {
            c1 = mid;
            end_off = mid_off;
            lo = mid + 1;
          } else {
            hi = mid - 1;
          }
        }
      }
      const int32_t cn = c1 - c0;
      const int64_t chunk_obs = end_off - base_off;
      if (chunk_obs > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        Log::Fatal("RangerForestModel::PredictQuantiles: single test row collects %lld observations (exceeds int32 limit).",
                   static_cast<long long>(chunk_obs));  // NOLINT(runtime/int)
      }

      ShiftOffsetsToInt32Kernel<<<(static_cast<uint32_t>(cn + 1) + 255u) / 256u, 256>>>(
          d_row_obs_offsets.ptr, c0, cn, base_off, d_chunk_offsets_i32.ptr);
      RF_CUDA_CHECK(cudaGetLastError());

      double* chunk_out_ptr = batch_out_ptr + static_cast<size_t>(c0) * static_cast<size_t>(n_quantiles);
      if (chunk_obs > 0) {
        const size_t obs_sz = static_cast<size_t>(chunk_obs);
        d_obs_y.Alloc(obs_sz);
        d_obs_y_sorted.Alloc(obs_sz);
        d_obs_w.Alloc(obs_sz);
        d_obs_w_sorted.Alloc(obs_sz);

        QuantileGatherObsKernel<<<static_cast<uint32_t>(cn), 256>>>(
            d_nodes.ptr, cache->d_qr_tree_node_offsets.ptr, cache->d_qr_leaf_y_offsets.ptr,
            cache->d_qr_leaf_y_vals.ptr, cache->d_qr_leaf_y_scaled_w.ptr,
            d_chunk_offsets_i32.ptr, c0, T, d_obs_y.ptr, d_obs_w.ptr);
        RF_CUDA_CHECK(cudaGetLastError());

        size_t temp_bytes = 0;
        RF_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(
            nullptr, temp_bytes,
            d_obs_y.ptr, d_obs_y_sorted.ptr,
            d_obs_w.ptr, d_obs_w_sorted.ptr,
            static_cast<int32_t>(chunk_obs), cn, d_chunk_offsets_i32.ptr, d_chunk_offsets_i32.ptr + 1));
        d_cub_temp.Alloc(std::max<size_t>(1, temp_bytes));
        RF_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(
            d_cub_temp.ptr, temp_bytes,
            d_obs_y.ptr, d_obs_y_sorted.ptr,
            d_obs_w.ptr, d_obs_w_sorted.ptr,
            static_cast<int32_t>(chunk_obs), cn, d_chunk_offsets_i32.ptr, d_chunk_offsets_i32.ptr + 1));
      }

      QuantileExtractKernel<<<static_cast<uint32_t>(cn), 256>>>(
          d_obs_y_sorted.ptr, d_obs_w_sorted.ptr, d_chunk_offsets_i32.ptr, d_q_ptr, n_quantiles, chunk_out_ptr);
      RF_CUDA_CHECK(cudaGetLastError());

      c0 = c1;
      base_off = end_off;
    }

    if (!out_dev) {
      RF_CUDA_CHECK(cudaMemcpy(out_quantiles + static_cast<size_t>(r0) * static_cast<size_t>(n_quantiles),
                               d_out_buf.ptr,
                               static_cast<size_t>(bn) * static_cast<size_t>(n_quantiles) * sizeof(double),
                               cudaMemcpyDeviceToHost));
    }
  }
  if (out_dev) RF_CUDA_CHECK(Falcata::SynchronizeCUDADeviceNoThrow());
  return true;
}

}  // namespace ranger_detail
}  // namespace Falcata

#endif  // USE_CUDA
