/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/cuda/cuda_bagging.hpp>
#include <Falcata/cuda/cuda_exact_sum.hu>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>

#include <algorithm>

#include "../../treelearner/cuda/cuda_pdl_launch.hpp"

namespace Falcata {

// Philox4x32-10, identical to the stochastic-rounding generator in
// cuda_gradient_discretizer.cu. Counter-based, so the bag for row r of
// iteration t is a pure function of (seed, t, r): no host RNG state, no
// dependence on thread or block count, and reproducible on any GPU. That is
// what lets the sampling move to the device at all -- a stateful host RNG
// walked in row order cannot be parallelized without changing its output.
__device__ __forceinline__ uint4 BagPhiloxRound(const uint4 ctr, const uint2 key) {
  const uint32_t hi0 = __umulhi(0xD2511F53u, ctr.x);
  const uint32_t lo0 = 0xD2511F53u * ctr.x;
  const uint32_t hi1 = __umulhi(0xCD9E8D57u, ctr.z);
  const uint32_t lo1 = 0xCD9E8D57u * ctr.z;
  return make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
}

__device__ __forceinline__ uint4 BagPhilox10(uint4 ctr, uint2 key) {
  #pragma unroll
  for (int r = 0; r < 10; ++r) {
    ctr = BagPhiloxRound(ctr, key);
    key.x += 0x9E3779B9u;
    key.y += 0xBB67AE85u;
  }
  return ctr;
}

// uniform in [0, 1): top 24 bits -> exact float
__device__ __forceinline__ float BagPhiloxUniform(const uint32_t x) {
  return static_cast<float>(x >> 8) * 5.9604644775390625e-08f;  // 2^-24
}

__global__ void BaggingFlagKernel(const data_size_t num_data,
                                  const data_size_t row_offset,
                                  const float bagging_fraction,
                                  const int iter,
                                  const uint32_t seed,
                                  data_size_t* flags) {
  const data_size_t i = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (i >= num_data) {
    return;
  }
  const uint4 rand = BagPhilox10(make_uint4(static_cast<uint32_t>(i + row_offset), static_cast<uint32_t>(iter), 0u, 0u),
                                 make_uint2(seed, 0x9E3779B9u));
  flags[i] = BagPhiloxUniform(rand.x) < bagging_fraction ? 1 : 0;
}

// Scatter into the [in-bag | out-of-bag] layout GBDT::UpdateScore depends on:
// it scores the first bag_cnt entries through the tree learner's partition and
// the remainder by explicit traversal.
//
// prefix holds the INCLUSIVE count of kept rows up to and including i, so a
// kept row lands at prefix[i]-1, and the d-th dropped row (d = i+1-prefix[i])
// lands at num_data-d. Deriving the dropped slot from the tail means neither
// kernel needs the final bag count, so no device->host round trip sits between
// the scan and the scatter.
__global__ void BaggingScatterKernel(const data_size_t num_data,
                                     const data_size_t* prefix,
                                     data_size_t* out_indices) {
  const data_size_t i = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (i >= num_data) {
    return;
  }
  const data_size_t kept_through_i = prefix[i];
  const data_size_t kept_before_i = (i == 0) ? 0 : prefix[i - 1];
  if (kept_through_i > kept_before_i) {
    out_indices[kept_through_i - 1] = i;
  } else {
    const data_size_t dropped_through_i = (i + 1) - kept_through_i;
    out_indices[num_data - dropped_through_i] = i;
  }
}

// cuda_plan key bagging_fused_scan: the same flags and the same [in-bag | out-of-bag] layout in three kernels without
// a 4-byte/row flag array or a second Philox4x32-10 pass: each block draws Philox once, packs its 32 warp ballots into
// an L2-resident uint32_t keep_mask (1 bit/row) and writes its kept count; one block scans the block counts into
// exclusive bases (and writes the total bag count, directly to mapped pinned host memory when available); and each
// block reads keep_mask from L2, scans the 32 warp counts in warp 0 via __shfl_up_sync, and scatters every row.
// 32-lane warp ballots and scans.
constexpr int kBagBaseBlock = GLOBAL_PREFIX_SUM_BLOCK_SIZE;
static_assert(kBagBaseBlock % 32 == 0 && kBagBaseBlock <= 1024, "whole warps, at most 32 of them");

// 512 threads/block (fits 3 blocks/SM = 1536 threads/SM on sm_120 at <=40 regs/thread; compiled count/scatter use
// 16/20 regs) x 2 rows/thread = 1024 rows/tile (= 32 warp ballots/tile, so warp 0 writes/reads all 32 uint32_t masks
// in one coalesced 128-byte L2 transaction).
constexpr int kBagThreads = 512;
constexpr int kBagItemsPerThread = 2;
constexpr int kBagTile = kBagThreads * kBagItemsPerThread;
constexpr int kBagWarpsPerBlock = kBagThreads / 32;
constexpr int kBagWarpsPerTile = kBagTile / 32;
static_assert(kBagThreads % 32 == 0, "whole warps");
static_assert(kBagWarpsPerTile == 32, "warp 0 loads/stores and scans all 32 warp masks per block");
static_assert(sizeof(data_size_t) == sizeof(uint32_t) && alignof(data_size_t) >= alignof(uint32_t),
              "keep_mask reuses data_size_t scratch storage");

__device__ __forceinline__ bool BagKeep(const data_size_t i, const float bagging_fraction, const int iter,
                                        const uint32_t seed) {
  const uint4 rand = BagPhilox10(make_uint4(static_cast<uint32_t>(i), static_cast<uint32_t>(iter), 0u, 0u),
                                 make_uint2(seed, 0x9E3779B9u));
  return BagPhiloxUniform(rand.x) < bagging_fraction;
}

__global__ void BaggingBlockCountKernel(const data_size_t num_data, const data_size_t row_offset,
                                        const float bagging_fraction, const int iter,
                                        const uint32_t seed, uint32_t* __restrict__ keep_mask,
                                        data_size_t* __restrict__ block_counts) {
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel of the chain may get resident
  __shared__ uint32_t s_masks[kBagWarpsPerTile];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kBagTile + static_cast<int64_t>(threadIdx.x);

  bool keeps[kBagItemsPerThread];
#pragma unroll
  for (int item = 0; item < kBagItemsPerThread; ++item) {
    const int64_t i64 = base + static_cast<int64_t>(item) * kBagThreads;
    keeps[item] = i64 < num_data && BagKeep(static_cast<data_size_t>(i64) + row_offset, bagging_fraction, iter, seed);
  }
#pragma unroll
  for (int item = 0; item < kBagItemsPerThread; ++item) {
    const uint32_t mask = __ballot_sync(0xffffffffu, keeps[item]);
    if (lane == 0) {
      s_masks[item * kBagWarpsPerBlock + warp] = mask;
    }
  }
  __syncthreads();
  // cuda_plan key pdl_level_chain: the draws above read no global memory, so they run while the kernel before it on
  // the stream drains; the stores below wait for that kernel's completion and memory (the same stores as an ordinary
  // launch).
  PdlWaitForProducer();
  if (warp == 0) {
    const uint32_t m = s_masks[lane];
    keep_mask[static_cast<size_t>(blockIdx.x) * kBagWarpsPerTile + static_cast<size_t>(lane)] = m;
    int sum = __popc(m);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
      block_counts[blockIdx.x] = static_cast<data_size_t>(sum);
    }
  }
}

// one block: block_counts[b] -> exclusive base of block b, in place; block_counts[num_blocks] = the bag count.
// Processes 4 contiguous block counts per thread (4096 blocks/pass) using vectorized int4 loads/stores when aligned.
// When mapped_bag_cnt != nullptr, thread 0 also writes the total directly to mapped pinned host memory so the host
// avoids a separate D2H copy launch.
__global__ void BaggingBlockBaseKernel(const int num_blocks, data_size_t* __restrict__ block_counts,
                                       data_size_t* __restrict__ mapped_bag_cnt) {
  PdlWaitForProducer();  // cuda_plan key pdl_level_chain: the kernel before it on the stream is complete and visible
  PdlLaunchDependents();  // cuda_plan key pdl_level_chain: the next kernel of the chain may get resident
  constexpr int kBaseWarps = kBagBaseBlock / 32;
  constexpr int kBaseItems = 4;
  constexpr int kBaseStep = kBagBaseBlock * kBaseItems;
  static_assert(sizeof(int4) == kBaseItems * sizeof(data_size_t), "int4 holds 4 data_size_t entries");
  __shared__ data_size_t warp_sums[2][kBaseWarps];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const bool aligned16 = (reinterpret_cast<uintptr_t>(block_counts) & 15u) == 0u;
  data_size_t carry = 0;
  int buf = 0;
  for (int start = 0; start < num_blocks; start += kBaseStep) {
    data_size_t* cur_warp_sums = warp_sums[buf];
    const int b0 = start + static_cast<int>(threadIdx.x) * kBaseItems;
    data_size_t vals[kBaseItems];
    if (aligned16 && b0 + kBaseItems <= num_blocks) {
      const int4 v4 = *reinterpret_cast<const int4*>(block_counts + b0);
      vals[0] = v4.x;
      vals[1] = v4.y;
      vals[2] = v4.z;
      vals[3] = v4.w;
    } else {
#pragma unroll
      for (int k = 0; k < kBaseItems; ++k) {
        vals[k] = (b0 + k < num_blocks) ? block_counts[b0 + k] : 0;
      }
    }
    const data_size_t v = vals[0] + vals[1] + vals[2] + vals[3];
    data_size_t incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const data_size_t n = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += n;
    }
    if (lane == 31) cur_warp_sums[warp] = incl;
    __syncthreads();
    if (warp == 0) {
      data_size_t w = lane < kBaseWarps ? cur_warp_sums[lane] : 0;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const data_size_t n = __shfl_up_sync(0xffffffffu, w, o);
        if (lane >= o) w += n;
      }
      if (lane < kBaseWarps) cur_warp_sums[lane] = w;  // inclusive warp prefix
    }
    __syncthreads();
    const data_size_t warp_base = warp > 0 ? cur_warp_sums[warp - 1] : 0;
    const data_size_t pass_total = cur_warp_sums[kBaseWarps - 1];
    const data_size_t thread_base = carry + warp_base + incl - v;
    if (aligned16 && b0 + kBaseItems <= num_blocks) {
      const data_size_t p1 = thread_base + vals[0];
      const data_size_t p2 = p1 + vals[1];
      const data_size_t p3 = p2 + vals[2];
      *reinterpret_cast<int4*>(block_counts + b0) = make_int4(thread_base, p1, p2, p3);
    } else {
      data_size_t cur = thread_base;
#pragma unroll
      for (int k = 0; k < kBaseItems; ++k) {
        if (b0 + k < num_blocks) {
          block_counts[b0 + k] = cur;
          cur += vals[k];
        }
      }
    }
    carry += pass_total;
    buf ^= 1;
  }
  if (threadIdx.x == 0) {
    block_counts[num_blocks] = carry;
    if (mapped_bag_cnt != nullptr) {
      *mapped_bag_cnt = carry;
    }
  }
}

__global__ void BaggingBlockScatterKernel(const data_size_t num_data,
                                          const uint32_t* __restrict__ keep_mask,
                                          const data_size_t* __restrict__ block_bases,
                                          data_size_t* __restrict__ out_indices) {
  // cuda_plan key pdl_level_chain: wait for BaggingBlockBaseKernel (and prior BaggingBlockCountKernel) completion
  // and memory visibility before reading keep_mask and block_bases.
  PdlWaitForProducer();
  __shared__ uint32_t s_masks[kBagWarpsPerTile];
  __shared__ data_size_t s_warp_bases[kBagWarpsPerTile];
  __shared__ data_size_t s_block_base;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;

  if (warp == 0) {
    const uint32_t m = keep_mask[static_cast<size_t>(blockIdx.x) * kBagWarpsPerTile + static_cast<size_t>(lane)];
    s_masks[lane] = m;
    const data_size_t c = static_cast<data_size_t>(__popc(m));
    data_size_t incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const data_size_t n = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += n;
    }
    s_warp_bases[lane] = incl - c;  // exclusive prefix sum over the 32 warps in this tile
    if (lane == 0) {
      s_block_base = block_bases[blockIdx.x];
    }
  }
  __syncthreads();

  const data_size_t block_base = s_block_base;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kBagTile + static_cast<int64_t>(threadIdx.x);

#pragma unroll
  for (int item = 0; item < kBagItemsPerThread; ++item) {
    const int64_t i64 = base + static_cast<int64_t>(item) * kBagThreads;
    if (i64 >= num_data) {
      return;
    }
    const int w = item * kBagWarpsPerBlock + warp;
    const uint32_t mask = s_masks[w];
    const bool keep = ((mask >> lane) & 1u) != 0u;
    const data_size_t kept_before_i =
        block_base + s_warp_bases[w] + static_cast<data_size_t>(__popc(mask & lane_mask));
    const data_size_t i = static_cast<data_size_t>(i64);
    if (keep) {
      out_indices[kept_before_i] = i;
    } else {
      const data_size_t dropped_through_i = (i + 1) - kept_before_i;
      out_indices[num_data - dropped_through_i] = i;
    }
  }
}

namespace {

data_size_t FinishFusedBagging(const data_size_t num_data,
                               const int fused_blocks,
                               uint32_t* keep_mask,
                               data_size_t* block_counts,
                               data_size_t* out_indices,
                               data_size_t* pinned_bag_cnt,
                               data_size_t* mapped_bag_cnt_device) {
  const bool use_mapped_readback =
      pinned_bag_cnt != nullptr && mapped_bag_cnt_device != nullptr && FalcataPlan::Get().readback_kernel;
  data_size_t* mapped_dst = use_mapped_readback ? mapped_bag_cnt_device : nullptr;
  const bool pdl = PdlLevelChainEnabled();
  LaunchLevelChainKernel(pdl, BaggingBlockBaseKernel, dim3(1), dim3(kBagBaseBlock), 0, nullptr, fused_blocks,
                         block_counts, mapped_dst);
  LaunchLevelChainKernel(pdl, BaggingBlockScatterKernel, dim3(fused_blocks), dim3(kBagThreads), 0, nullptr,
                         num_data, keep_mask, block_counts, out_indices);
  if (use_mapped_readback) {
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
    return *pinned_bag_cnt;
  }
  if (pinned_bag_cnt != nullptr) {
    CopyFromCUDADeviceToHostAsync<data_size_t>(pinned_bag_cnt, block_counts + fused_blocks, 1, nullptr, __FILE__,
                                               __LINE__);
    SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
    return *pinned_bag_cnt;
  }
  data_size_t fused_bag_cnt = 0;
  CopyFromCUDADeviceToHost<data_size_t>(&fused_bag_cnt, block_counts + fused_blocks, 1, __FILE__, __LINE__);
  return fused_bag_cnt;
}

data_size_t FinishUnfusedBagging(const data_size_t num_data,
                                 const int num_blocks,
                                 const size_t padded,
                                 data_size_t* flags,
                                 CUDAVector<data_size_t>* block_buffer,
                                 data_size_t* out_indices,
                                 data_size_t* pinned_bag_cnt) {
  constexpr int kBlock = GLOBAL_PREFIX_SUM_BLOCK_SIZE;
  ShufflePrefixSumGlobal<data_size_t>(flags, padded, block_buffer->RawData());
  BaggingScatterKernel<<<num_blocks, kBlock>>>(num_data, flags, out_indices);
  if (pinned_bag_cnt != nullptr) {
    CopyFromCUDADeviceToHostAsync<data_size_t>(pinned_bag_cnt, flags + (num_data - 1), 1, nullptr, __FILE__, __LINE__);
    SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
    return *pinned_bag_cnt;
  }
  data_size_t bag_cnt = 0;
  CopyFromCUDADeviceToHost<data_size_t>(&bag_cnt, flags + (num_data - 1), 1, __FILE__, __LINE__);
  return bag_cnt;
}

}  // namespace

data_size_t CUDABaggingSample(const data_size_t num_data,
                              const double bagging_fraction,
                              const int iter,
                              const int seed,
                              CUDAVector<data_size_t>* scratch,
                              CUDAVector<data_size_t>* block_buffer,
                              data_size_t* out_indices,
                              data_size_t* pinned_bag_cnt,
                              data_size_t* mapped_bag_cnt_device,
                              const data_size_t row_offset) {
  // no rows: nothing to draw, and the launches below would have an empty grid
  // and the count readback would read flags[-1]
  if (num_data <= 0) {
    return 0;
  }
  if (FalcataPlan::Get().bagging_fused_scan) {
    const int fused_blocks = CUDABlockCount(num_data, kBagTile);
    const size_t mask_words = static_cast<size_t>(fused_blocks) * kBagWarpsPerTile;
    if (scratch->Size() < mask_words) {
      scratch->ResizeDiscard(mask_words);
    }
    if (block_buffer->Size() < static_cast<size_t>(fused_blocks) + 1) {
      block_buffer->ResizeDiscard(static_cast<size_t>(fused_blocks) + 1);
    }
    uint32_t* keep_mask = reinterpret_cast<uint32_t*>(scratch->RawData());
    data_size_t* block_counts = block_buffer->RawData();
    // cuda_plan key pdl_level_chain: the count (after the gradients), the base and the scatter as programmatic
    // dependents of the kernel before each
    const bool pdl = PdlLevelChainEnabled();
    LaunchLevelChainKernel(pdl, BaggingBlockCountKernel, dim3(fused_blocks), dim3(kBagThreads), 0, nullptr, num_data,
                           row_offset, static_cast<float>(bagging_fraction), iter, static_cast<uint32_t>(seed),
                           keep_mask, block_counts);
    return FinishFusedBagging(num_data, fused_blocks, keep_mask, block_counts, out_indices,
                              pinned_bag_cnt, mapped_bag_cnt_device);
  }
  constexpr int kBlock = GLOBAL_PREFIX_SUM_BLOCK_SIZE;
  const int num_blocks = CUDABlockCount(num_data, kBlock);
  // The scan runs over a whole number of blocks: the padding flags past
  // num_data are zero, so the scan's last real entry is the in-bag count.
  const size_t padded = static_cast<size_t>(num_blocks) * kBlock;
  if (scratch->Size() < padded) {
    scratch->ResizeDiscard(padded);
  }
  if (block_buffer->Size() < static_cast<size_t>(num_blocks) + 1) {
    block_buffer->ResizeDiscard(static_cast<size_t>(num_blocks) + 1);
  }
  data_size_t* flags = scratch->RawData();
  SetCUDAMemory<data_size_t>(flags + num_data, 0, padded - num_data, __FILE__, __LINE__);

  BaggingFlagKernel<<<num_blocks, kBlock>>>(num_data, row_offset, static_cast<float>(bagging_fraction),
                                            iter, static_cast<uint32_t>(seed), flags);
  return FinishUnfusedBagging(num_data, num_blocks, padded, flags, block_buffer, out_indices, pinned_bag_cnt);
}

namespace {

__global__ void BalancedBaggingFlagKernel(const data_size_t num_data,
                                          const data_size_t row_offset,
                                          const label_t* __restrict__ labels,
                                          const float pos_fraction,
                                          const float neg_fraction,
                                          const int iter,
                                          const uint32_t seed,
                                          data_size_t* __restrict__ flags) {
  const data_size_t i = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (i >= num_data) {
    return;
  }
  const float frac = (labels[i] > 0) ? pos_fraction : neg_fraction;
  flags[i] = BagKeep(i + row_offset, frac, iter, seed) ? 1 : 0;
}

__global__ void BalancedBaggingBlockCountKernel(const data_size_t num_data,
                                                const data_size_t row_offset,
                                                const label_t* __restrict__ labels,
                                                const float pos_fraction,
                                                const float neg_fraction,
                                                const int iter,
                                                const uint32_t seed,
                                                uint32_t* __restrict__ keep_mask,
                                                data_size_t* __restrict__ block_counts) {
  // Wait for prior kernel before reading global labels memory (PDL contract).
  PdlWaitForProducer();
  PdlLaunchDependents();
  __shared__ uint32_t s_masks[kBagWarpsPerTile];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kBagTile + static_cast<int64_t>(threadIdx.x);

  bool keeps[kBagItemsPerThread];
#pragma unroll
  for (int item = 0; item < kBagItemsPerThread; ++item) {
    const int64_t i64 = base + static_cast<int64_t>(item) * kBagThreads;
    if (i64 < num_data) {
      const float frac = (labels[i64] > 0) ? pos_fraction : neg_fraction;
      keeps[item] = BagKeep(static_cast<data_size_t>(i64) + row_offset, frac, iter, seed);
    } else {
      keeps[item] = false;
    }
  }
#pragma unroll
  for (int item = 0; item < kBagItemsPerThread; ++item) {
    const uint32_t mask = __ballot_sync(0xffffffffu, keeps[item]);
    if (lane == 0) {
      s_masks[item * kBagWarpsPerBlock + warp] = mask;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t m = s_masks[lane];
    keep_mask[static_cast<size_t>(blockIdx.x) * kBagWarpsPerTile + static_cast<size_t>(lane)] = m;
    int sum = __popc(m);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
      block_counts[blockIdx.x] = static_cast<data_size_t>(sum);
    }
  }
}

// Find unique non-empty query q in [lo, hi] with query_boundaries[q] <= row < query_boundaries[q + 1].
__device__ __forceinline__ data_size_t FindQueryForRow(const data_size_t* __restrict__ query_boundaries,
                                                       data_size_t lo,
                                                       data_size_t hi,
                                                       const data_size_t row) {
  while (lo < hi) {
    const data_size_t mid = lo + ((hi - lo) >> 1);
    if (query_boundaries[mid + 1] <= row) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

__global__ void QueryBaggingFlagKernel(const data_size_t num_data,
                                       const data_size_t num_queries,
                                       const data_size_t* __restrict__ query_boundaries,
                                       const float bagging_fraction,
                                       const int iter,
                                       const uint32_t seed,
                                       data_size_t* __restrict__ flags) {
  const data_size_t i = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (i >= num_data) {
    return;
  }
  const data_size_t q = FindQueryForRow(query_boundaries, 0, num_queries - 1, i);
  flags[i] = BagKeep(q, bagging_fraction, iter, seed) ? 1 : 0;
}

__global__ void QueryBaggingBlockCountKernel(const data_size_t num_data,
                                             const data_size_t num_queries,
                                             const data_size_t* __restrict__ query_boundaries,
                                             const float bagging_fraction,
                                             const int iter,
                                             const uint32_t seed,
                                             uint32_t* __restrict__ keep_mask,
                                             data_size_t* __restrict__ block_counts) {
  // Wait for prior kernel before reading global query_boundaries memory (PDL contract).
  PdlWaitForProducer();
  PdlLaunchDependents();
  __shared__ uint32_t s_masks[kBagWarpsPerTile];
  __shared__ data_size_t s_q_lo;
  __shared__ data_size_t s_q_hi;
  __shared__ int s_single_keep;

  const int64_t tile_start64 = static_cast<int64_t>(blockIdx.x) * kBagTile;
  if (threadIdx.x == 0) {
    const data_size_t first_row = static_cast<data_size_t>(tile_start64);
    const int64_t last64 = tile_start64 + kBagTile - 1;
    const data_size_t last_row = static_cast<data_size_t>(last64 < num_data ? last64 : (num_data - 1));
    const data_size_t q_lo = FindQueryForRow(query_boundaries, 0, num_queries - 1, first_row);
    const data_size_t q_hi = FindQueryForRow(query_boundaries, q_lo, num_queries - 1, last_row);
    s_q_lo = q_lo;
    s_q_hi = q_hi;
    s_single_keep = (q_lo == q_hi) ? (BagKeep(q_lo, bagging_fraction, iter, seed) ? 1 : 0) : -1;
  }
  __syncthreads();

  const data_size_t q_lo = s_q_lo;
  const data_size_t q_hi = s_q_hi;
  const int single_keep = s_single_keep;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t base = tile_start64 + static_cast<int64_t>(threadIdx.x);

  bool keeps[kBagItemsPerThread];
#pragma unroll
  for (int item = 0; item < kBagItemsPerThread; ++item) {
    const int64_t i64 = base + static_cast<int64_t>(item) * kBagThreads;
    if (i64 < num_data) {
      if (single_keep >= 0) {
        keeps[item] = (single_keep != 0);
      } else {
        const data_size_t q = FindQueryForRow(query_boundaries, q_lo, q_hi, static_cast<data_size_t>(i64));
        keeps[item] = BagKeep(q, bagging_fraction, iter, seed);
      }
    } else {
      keeps[item] = false;
    }
  }
#pragma unroll
  for (int item = 0; item < kBagItemsPerThread; ++item) {
    const uint32_t mask = __ballot_sync(0xffffffffu, keeps[item]);
    if (lane == 0) {
      s_masks[item * kBagWarpsPerBlock + warp] = mask;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t m = s_masks[lane];
    keep_mask[static_cast<size_t>(blockIdx.x) * kBagWarpsPerTile + static_cast<size_t>(lane)] = m;
    int sum = __popc(m);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
      block_counts[blockIdx.x] = static_cast<data_size_t>(sum);
    }
  }
}

}  // namespace

data_size_t CUDABalancedBaggingSample(const data_size_t num_data,
                                      const label_t* d_labels,
                                      const double pos_bagging_fraction,
                                      const double neg_bagging_fraction,
                                      const int iter,
                                      const int seed,
                                      CUDAVector<data_size_t>* scratch,
                                      CUDAVector<data_size_t>* block_buffer,
                                      data_size_t* out_indices,
                                      data_size_t* pinned_bag_cnt,
                                      data_size_t* mapped_bag_cnt_device,
                                      const data_size_t row_offset) {
  if (num_data <= 0) {
    return 0;
  }
  CHECK_NOTNULL(d_labels);
  const float pos_f = static_cast<float>(pos_bagging_fraction);
  const float neg_f = static_cast<float>(neg_bagging_fraction);
  if (FalcataPlan::Get().bagging_fused_scan) {
    const int fused_blocks = CUDABlockCount(num_data, kBagTile);
    const size_t mask_words = static_cast<size_t>(fused_blocks) * kBagWarpsPerTile;
    if (scratch->Size() < mask_words) {
      scratch->ResizeDiscard(mask_words);
    }
    if (block_buffer->Size() < static_cast<size_t>(fused_blocks) + 1) {
      block_buffer->ResizeDiscard(static_cast<size_t>(fused_blocks) + 1);
    }
    uint32_t* keep_mask = reinterpret_cast<uint32_t*>(scratch->RawData());
    data_size_t* block_counts = block_buffer->RawData();
    const bool pdl = PdlLevelChainEnabled();
    LaunchLevelChainKernel(pdl, BalancedBaggingBlockCountKernel, dim3(fused_blocks), dim3(kBagThreads), 0, nullptr,
                           num_data, row_offset, d_labels, pos_f, neg_f, iter, static_cast<uint32_t>(seed),
                           keep_mask, block_counts);
    return FinishFusedBagging(num_data, fused_blocks, keep_mask, block_counts, out_indices,
                              pinned_bag_cnt, mapped_bag_cnt_device);
  }
  constexpr int kBlock = GLOBAL_PREFIX_SUM_BLOCK_SIZE;
  const int num_blocks = CUDABlockCount(num_data, kBlock);
  const size_t padded = static_cast<size_t>(num_blocks) * kBlock;
  if (scratch->Size() < padded) {
    scratch->ResizeDiscard(padded);
  }
  if (block_buffer->Size() < static_cast<size_t>(num_blocks) + 1) {
    block_buffer->ResizeDiscard(static_cast<size_t>(num_blocks) + 1);
  }
  data_size_t* flags = scratch->RawData();
  SetCUDAMemory<data_size_t>(flags + num_data, 0, padded - num_data, __FILE__, __LINE__);
  BalancedBaggingFlagKernel<<<num_blocks, kBlock>>>(num_data, row_offset, d_labels, pos_f, neg_f,
                                                    iter, static_cast<uint32_t>(seed), flags);
  return FinishUnfusedBagging(num_data, num_blocks, padded, flags, block_buffer, out_indices, pinned_bag_cnt);
}

data_size_t CUDABaggingByQuerySample(const data_size_t num_data,
                                     const data_size_t num_queries,
                                     const data_size_t* d_query_boundaries,
                                     const double bagging_fraction,
                                     const int iter,
                                     const int seed,
                                     CUDAVector<data_size_t>* scratch,
                                     CUDAVector<data_size_t>* block_buffer,
                                     data_size_t* out_indices,
                                     data_size_t* pinned_bag_cnt,
                                     data_size_t* mapped_bag_cnt_device) {
  if (num_data <= 0 || num_queries <= 0) {
    return 0;
  }
  CHECK_NOTNULL(d_query_boundaries);
  const float frac_f = static_cast<float>(bagging_fraction);
  if (FalcataPlan::Get().bagging_fused_scan) {
    const int fused_blocks = CUDABlockCount(num_data, kBagTile);
    const size_t mask_words = static_cast<size_t>(fused_blocks) * kBagWarpsPerTile;
    if (scratch->Size() < mask_words) {
      scratch->ResizeDiscard(mask_words);
    }
    if (block_buffer->Size() < static_cast<size_t>(fused_blocks) + 1) {
      block_buffer->ResizeDiscard(static_cast<size_t>(fused_blocks) + 1);
    }
    uint32_t* keep_mask = reinterpret_cast<uint32_t*>(scratch->RawData());
    data_size_t* block_counts = block_buffer->RawData();
    const bool pdl = PdlLevelChainEnabled();
    LaunchLevelChainKernel(pdl, QueryBaggingBlockCountKernel, dim3(fused_blocks), dim3(kBagThreads), 0, nullptr,
                           num_data, num_queries, d_query_boundaries, frac_f, iter, static_cast<uint32_t>(seed),
                           keep_mask, block_counts);
    return FinishFusedBagging(num_data, fused_blocks, keep_mask, block_counts, out_indices,
                              pinned_bag_cnt, mapped_bag_cnt_device);
  }
  constexpr int kBlock = GLOBAL_PREFIX_SUM_BLOCK_SIZE;
  const int num_blocks = CUDABlockCount(num_data, kBlock);
  const size_t padded = static_cast<size_t>(num_blocks) * kBlock;
  if (scratch->Size() < padded) {
    scratch->ResizeDiscard(padded);
  }
  if (block_buffer->Size() < static_cast<size_t>(num_blocks) + 1) {
    block_buffer->ResizeDiscard(static_cast<size_t>(num_blocks) + 1);
  }
  data_size_t* flags = scratch->RawData();
  SetCUDAMemory<data_size_t>(flags + num_data, 0, padded - num_data, __FILE__, __LINE__);
  QueryBaggingFlagKernel<<<num_blocks, kBlock>>>(num_data, num_queries, d_query_boundaries, frac_f,
                                                 iter, static_cast<uint32_t>(seed), flags);
  return FinishUnfusedBagging(num_data, num_blocks, padded, flags, block_buffer, out_indices, pinned_bag_cnt);
}

namespace {

constexpr int kMvsHistBins = 1024;

__device__ __forceinline__ void AtomicAddDouble(double* address, double val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
  atomicAdd(address, val);
#else
  unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(address);  // NOLINT(runtime/int)
  unsigned long long old = *addr_ull;  // NOLINT(runtime/int)
  unsigned long long assumed;  // NOLINT(runtime/int)
  do {
    assumed = old;
    const double sum = __longlong_as_double(static_cast<long long>(assumed)) + val;  // NOLINT(runtime/int)
    old = atomicCAS(addr_ull, assumed, static_cast<unsigned long long>(__double_as_longlong(sum)));  // NOLINT(runtime/int)
  } while (assumed != old);
#endif
}

__device__ __forceinline__ double MVSRowWeight(const data_size_t i,
                                               const data_size_t num_data,
                                               const int num_planes,
                                               const double lambda,
                                               const score_t* gradients,
                                               const score_t* hessians) {
  double w2 = 0.0;
  for (int k = 0; k < num_planes; ++k) {
    const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(i);
    const double g = static_cast<double>(gradients[idx]);
    const double h = static_cast<double>(hessians[idx]);
    w2 += g * g + lambda * h * h;
  }
  return sqrt(w2);
}

constexpr int kMvsReduceBlocks = 128;
constexpr int kMvsHistBlocks = 64;
constexpr double kMvsProbFloorRatio = 1e-4;

// Stage 1a: per-block deterministic reduction of sum(g^2), sum(h^2), and non-finite flag.
__global__ void MVSReduceG2H2PartialsKernel(const data_size_t num_data,
                                            const int num_planes,
                                            const score_t* __restrict__ gradients,
                                            const score_t* __restrict__ hessians,
                                            double* __restrict__ block_partials) {
  constexpr int kWarps = 256 / 32;
  __shared__ double s_g2[kWarps];
  __shared__ double s_h2[kWarps];
  __shared__ int s_bad[kWarps];

  double g2 = 0.0;
  double h2 = 0.0;
  int bad = 0;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_data; i += stride) {
    for (int k = 0; k < num_planes; ++k) {
      const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(i);
      const double g = static_cast<double>(gradients[idx]);
      const double h = static_cast<double>(hessians[idx]);
      if (!isfinite(g) || !isfinite(h)) {
        bad = 1;
      } else {
        g2 += g * g;
        h2 += h * h;
      }
    }
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    g2 += __shfl_down_sync(0xffffffffu, g2, offset);
    h2 += __shfl_down_sync(0xffffffffu, h2, offset);
    bad |= __shfl_down_sync(0xffffffffu, bad, offset);
  }
  if (lane == 0) {
    s_g2[warp] = g2;
    s_h2[warp] = h2;
    s_bad[warp] = bad;
  }
  __syncthreads();
  if (warp == 0) {
    double bg2 = (lane < kWarps) ? s_g2[lane] : 0.0;
    double bh2 = (lane < kWarps) ? s_h2[lane] : 0.0;
    int bbad = (lane < kWarps) ? s_bad[lane] : 0;
#pragma unroll
    for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
      bg2 += __shfl_down_sync(0xffffffffu, bg2, offset);
      bh2 += __shfl_down_sync(0xffffffffu, bh2, offset);
      bbad |= __shfl_down_sync(0xffffffffu, bbad, offset);
    }
    if (lane == 0) {
      block_partials[blockIdx.x * 3 + 0] = bg2;
      block_partials[blockIdx.x * 3 + 1] = bh2;
      block_partials[blockIdx.x * 3 + 2] = static_cast<double>(bbad);
    }
  }
}

#ifdef USE_NCCL
__global__ void MVSCollapseG2H2PartialsKernel(const int num_blocks, double* __restrict__ block_partials) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  double sum_g2 = 0.0;
  double sum_h2 = 0.0;
  double bad = 0.0;
  for (int b = 0; b < num_blocks; ++b) {
    sum_g2 += block_partials[b * 3 + 0];
    sum_h2 += block_partials[b * 3 + 1];
    if (block_partials[b * 3 + 2] > 0.5) {
      bad = 1.0;
    }
  }
  block_partials[0] = sum_g2;
  block_partials[1] = sum_h2;
  block_partials[2] = bad;
}
#endif  // USE_NCCL

// Stage 1b: fixed-order combine of g^2/h^2 partials -> lambda.
// stats layout: [0]=sum_g2, [1]=sum_h2, [2]=lambda, [3]=mu, [4]=log_min, [5]=log_max, [6]=w_max, [7]=nonfinite
__global__ void MVSFinalizeLambdaKernel(const int num_blocks,
                                        const double mvs_reg,
                                        const double* __restrict__ block_partials,
                                        double* __restrict__ stats) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  double sum_g2 = 0.0;
  double sum_h2 = 0.0;
  int bad = 0;
  for (int b = 0; b < num_blocks; ++b) {
    sum_g2 += block_partials[b * 3 + 0];
    sum_h2 += block_partials[b * 3 + 1];
    if (block_partials[b * 3 + 2] > 0.5) {
      bad = 1;
    }
  }
  if (!isfinite(sum_g2) || !isfinite(sum_h2)) {
    bad = 1;
  }
  const double lambda = (mvs_reg >= 0.0) ? mvs_reg : fmax(sum_g2 / fmax(sum_h2, 1e-12), 1e-6);
  stats[0] = sum_g2;
  stats[1] = sum_h2;
  stats[2] = lambda;
  stats[3] = -1.0;
  stats[4] = 0.0;
  stats[5] = 0.0;
  stats[6] = 0.0;
  stats[7] = static_cast<double>(bad);
}

// Stage 1c: per-block deterministic min-positive and max of w_i.
__global__ void MVSReduceMinMaxWPartialsKernel(const data_size_t num_data,
                                               const int num_planes,
                                               const score_t* __restrict__ gradients,
                                               const score_t* __restrict__ hessians,
                                               const double* __restrict__ stats,
                                               double* __restrict__ block_partials) {
  if (stats[7] > 0.5) {
    return;
  }
  constexpr int kWarps = 256 / 32;
  __shared__ double s_min[kWarps];
  __shared__ double s_max[kWarps];

  const double lambda = stats[2];
  double w_min = 1e300;
  double w_max = 0.0;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_data; i += stride) {
    const double w = MVSRowWeight(static_cast<data_size_t>(i), num_data, num_planes, lambda, gradients, hessians);
    if (w > 0.0 && w < w_min) {
      w_min = w;
    }
    if (w > w_max) {
      w_max = w;
    }
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const double o_min = __shfl_down_sync(0xffffffffu, w_min, offset);
    const double o_max = __shfl_down_sync(0xffffffffu, w_max, offset);
    if (o_min < w_min) w_min = o_min;
    if (o_max > w_max) w_max = o_max;
  }
  if (lane == 0) {
    s_min[warp] = w_min;
    s_max[warp] = w_max;
  }
  __syncthreads();
  if (warp == 0) {
    double bmin = (lane < kWarps) ? s_min[lane] : 1e300;
    double bmax = (lane < kWarps) ? s_max[lane] : 0.0;
#pragma unroll
    for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
      const double o_min = __shfl_down_sync(0xffffffffu, bmin, offset);
      const double o_max = __shfl_down_sync(0xffffffffu, bmax, offset);
      if (o_min < bmin) bmin = o_min;
      if (o_max > bmax) bmax = o_max;
    }
    if (lane == 0) {
      block_partials[blockIdx.x * 2 + 0] = bmin;
      block_partials[blockIdx.x * 2 + 1] = bmax;
    }
  }
}

#ifdef USE_NCCL
__global__ void MVSCollapseMinMaxWPartialsKernel(const int num_blocks,
                                                 const double* __restrict__ stats,
                                                 double* __restrict__ block_partials) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  if (stats[7] > 0.5) {
    block_partials[0] = 1e300;
    block_partials[1] = 0.0;
    return;
  }
  double w_min = 1e300;
  double w_max = 0.0;
  for (int b = 0; b < num_blocks; ++b) {
    const double bm = block_partials[b * 2 + 0];
    const double bx = block_partials[b * 2 + 1];
    if (bm < w_min) w_min = bm;
    if (bx > w_max) w_max = bx;
  }
  block_partials[0] = w_min;
  block_partials[1] = w_max;
}
#endif  // USE_NCCL

__global__ void MVSFinalizeBoundsKernel(const int num_blocks,
                                        const double* __restrict__ block_partials,
                                        double* __restrict__ stats) {
  if (threadIdx.x != 0 || blockIdx.x != 0 || stats[7] > 0.5) {
    return;
  }
  double w_min = 1e300;
  double w_max = 0.0;
  for (int b = 0; b < num_blocks; ++b) {
    const double bm = block_partials[b * 2 + 0];
    const double bx = block_partials[b * 2 + 1];
    if (bm < w_min) w_min = bm;
    if (bx > w_max) w_max = bx;
  }
  if (!(w_max > 1e-30) || !isfinite(w_max)) {
    stats[3] = -1.0;
    stats[6] = 0.0;
    return;
  }
  const double lo_floor = fmax(w_min, w_max * 1e-15);
  const double log_min = log(lo_floor);
  const double log_max = log(w_max * (1.0 + 1e-12));
  stats[4] = log_min;
  stats[5] = (log_max > log_min + 1e-12) ? log_max : (log_min + 1e-12);
  stats[6] = w_max;
}

// Stage 2a: per-block log-spaced histogram (fast shared FP64 atomics; non-deterministic order).
__global__ void MVSLogHistPartialsKernel(const data_size_t num_data,
                                         const int num_planes,
                                         const score_t* __restrict__ gradients,
                                         const score_t* __restrict__ hessians,
                                         const double* __restrict__ stats,
                                         uint32_t* __restrict__ block_cnt,
                                         double* __restrict__ block_sum) {
  const double w_max = stats[6];
  if (w_max <= 0.0 || stats[7] > 0.5) {
    return;
  }
  const double lambda = stats[2];
  const double log_min = stats[4];
  const double log_max = stats[5];
  const double inv_log_w = static_cast<double>(kMvsHistBins - 1) / (log_max - log_min);
  const double exp_log_min = exp(log_min);

  __shared__ uint32_t s_cnt[kMvsHistBins + 1];
  __shared__ double s_sum[kMvsHistBins + 1];
  for (int b = static_cast<int>(threadIdx.x); b <= kMvsHistBins; b += static_cast<int>(blockDim.x)) {
    s_cnt[b] = 0u;
    s_sum[b] = 0.0;
  }
  __syncthreads();

  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_data; i += stride) {
    const double w = MVSRowWeight(static_cast<data_size_t>(i), num_data, num_planes, lambda, gradients, hessians);
    int b = 0;
    if (w > exp_log_min) {
      b = 1 + static_cast<int>((log(w) - log_min) * inv_log_w);
      if (b < 1) {
        b = 1;
      } else if (b > kMvsHistBins) {
        b = kMvsHistBins;
      }
    }
    atomicAdd(&s_cnt[b], 1u);
    AtomicAddDouble(&s_sum[b], w);
  }
  __syncthreads();

  const size_t base = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kMvsHistBins + 1);
  for (int b = static_cast<int>(threadIdx.x); b <= kMvsHistBins; b += static_cast<int>(blockDim.x)) {
    block_cnt[base + static_cast<size_t>(b)] = s_cnt[b];
    block_sum[base + static_cast<size_t>(b)] = s_sum[b];
  }
}

// Stage 2a (deterministic): per-block integer counts with order-independent exact double bin sums.
__global__ void MVSLogHistPartialsDetKernel(const data_size_t num_data,
                                            const int num_planes,
                                            const score_t* __restrict__ gradients,
                                            const score_t* __restrict__ hessians,
                                            const double* __restrict__ stats,
                                            uint32_t* __restrict__ block_cnt,
                                            ExactSumDigit* __restrict__ exact_sum) {
  const double w_max = stats[6];
  if (w_max <= 0.0 || stats[7] > 0.5) {
    return;
  }
  const double lambda = stats[2];
  const double log_min = stats[4];
  const double log_max = stats[5];
  const double inv_log_w = static_cast<double>(kMvsHistBins - 1) / (log_max - log_min);
  const double exp_log_min = exp(log_min);

  __shared__ uint32_t s_cnt[kMvsHistBins + 1];
  for (int b = static_cast<int>(threadIdx.x); b <= kMvsHistBins; b += static_cast<int>(blockDim.x)) {
    s_cnt[b] = 0u;
  }
  __syncthreads();

  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_data; i += stride) {
    const double w = MVSRowWeight(static_cast<data_size_t>(i), num_data, num_planes, lambda, gradients, hessians);
    int b = 0;
    if (w > exp_log_min) {
      b = 1 + static_cast<int>((log(w) - log_min) * inv_log_w);
      if (b < 1) {
        b = 1;
      } else if (b > kMvsHistBins) {
        b = kMvsHistBins;
      }
    }
    atomicAdd(&s_cnt[b], 1u);
    AtomicAddExact<double>(exact_sum + static_cast<size_t>(b) * ExactSumTraits<double>::kDigits, w);
  }
  __syncthreads();

  const size_t base = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(kMvsHistBins + 1);
  for (int b = static_cast<int>(threadIdx.x); b <= kMvsHistBins; b += static_cast<int>(blockDim.x)) {
    block_cnt[base + static_cast<size_t>(b)] = s_cnt[b];
  }
}

__global__ void MVSFinalizeExactLogHistKernel(const int num_hist_blocks,
                                              const double* __restrict__ stats,
                                              const ExactSumDigit* __restrict__ exact_sum,
                                              uint32_t* __restrict__ block_cnt,
                                              double* __restrict__ block_sum) {
  if (stats[6] <= 0.0 || stats[7] > 0.5) {
    for (int b = static_cast<int>(threadIdx.x); b <= kMvsHistBins; b += static_cast<int>(blockDim.x)) {
      block_cnt[b] = 0u;
      block_sum[b] = 0.0;
    }
    return;
  }
  for (int b = static_cast<int>(threadIdx.x); b <= kMvsHistBins; b += static_cast<int>(blockDim.x)) {
    uint32_t c = 0u;
    for (int blk = 0; blk < num_hist_blocks; ++blk) {
      const size_t off = static_cast<size_t>(blk) * static_cast<size_t>(kMvsHistBins + 1) + static_cast<size_t>(b);
      c += block_cnt[off];
    }
    block_cnt[b] = c;
    block_sum[b] = ExactSumValue<double>(exact_sum + static_cast<size_t>(b) * ExactSumTraits<double>::kDigits);
  }
}

#ifdef USE_NCCL
__global__ void MVSCollapseLogHistPartialsKernel(const int num_hist_blocks,
                                                 const double* __restrict__ stats,
                                                 uint32_t* __restrict__ block_cnt,
                                                 double* __restrict__ block_sum) {
  if (stats[6] <= 0.0 || stats[7] > 0.5) {
    for (int b = static_cast<int>(threadIdx.x); b <= kMvsHistBins; b += static_cast<int>(blockDim.x)) {
      block_cnt[b] = 0u;
      block_sum[b] = 0.0;
    }
    return;
  }
  for (int b = static_cast<int>(threadIdx.x); b <= kMvsHistBins; b += static_cast<int>(blockDim.x)) {
    uint32_t c = 0u;
    double sw = 0.0;
    for (int blk = 0; blk < num_hist_blocks; ++blk) {
      const size_t off = static_cast<size_t>(blk) * static_cast<size_t>(kMvsHistBins + 1) + static_cast<size_t>(b);
      c += block_cnt[off];
      sw += block_sum[off];
    }
    block_cnt[b] = c;
    block_sum[b] = sw;
  }
}
#endif  // USE_NCCL

// Stage 2b: fixed-order combine of per-block histograms + 48-step bisection for mu*.
__global__ void MVSSolveLogThresholdKernel(const data_size_t num_data,
                                           const int num_hist_blocks,
                                           const double bagging_fraction,
                                           const uint32_t* __restrict__ block_cnt,
                                           const double* __restrict__ block_sum,
                                           double* __restrict__ stats) {
  const double w_max = stats[6];
  if (w_max <= 0.0 || stats[7] > 0.5) {
    if (threadIdx.x == 0) {
      stats[3] = -1.0;
    }
    return;
  }
  __shared__ uint64_t s_cnt[kMvsHistBins + 1];
  __shared__ double s_sum[kMvsHistBins + 1];
  __shared__ double s_w_rep[kMvsHistBins + 1];
  for (int b = static_cast<int>(threadIdx.x); b <= kMvsHistBins; b += static_cast<int>(blockDim.x)) {
    uint64_t c = 0;
    double sw = 0.0;
    for (int blk = 0; blk < num_hist_blocks; ++blk) {
      const size_t off = static_cast<size_t>(blk) * static_cast<size_t>(kMvsHistBins + 1) + static_cast<size_t>(b);
      c += static_cast<uint64_t>(block_cnt[off]);
      sw += block_sum[off];
    }
    s_cnt[b] = c;
    s_sum[b] = sw;
  }
  __syncthreads();

  if (threadIdx.x != 0) {
    return;
  }
  const double log_min = stats[4];
  const double log_max = stats[5];
  const double log_step = (log_max - log_min) / static_cast<double>(kMvsHistBins - 1);
  const double p_floor = kMvsProbFloorRatio * bagging_fraction;
  const double target = bagging_fraction * static_cast<double>(num_data);

  for (int b = 0; b <= kMvsHistBins; ++b) {
    if (s_cnt[b] > 0) {
      s_w_rep[b] = s_sum[b] / static_cast<double>(s_cnt[b]);
    } else {
      s_w_rep[b] = (b == 0) ? 0.0 : exp(log_min + (static_cast<double>(b) - 0.5) * log_step);
    }
  }

  auto eval_expected = [&](double mu) -> double {
    double expected = 0.0;
    for (int b = 0; b <= kMvsHistBins; ++b) {
      const uint64_t c = s_cnt[b];
      if (c == 0) continue;
      const double w_rep = s_w_rep[b];
      const double p = fmax(p_floor, fmin(1.0, w_rep / mu));
      expected += static_cast<double>(c) * p;
    }
    return expected;
  };

  double lo = 1e-30;
  double hi = w_max / fmax(bagging_fraction - p_floor, 1e-12);
  while (eval_expected(hi) > target && hi < 1e200) {
    hi *= 2.0;
  }
  for (int it = 0; it < 60; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (eval_expected(mid) > target) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  stats[3] = 0.5 * (lo + hi);
}

__global__ void MVSBlockCountAndReweightKernel(const data_size_t num_data,
                                               const int num_planes,
                                               const double bagging_fraction,
                                               const int iter,
                                               const uint32_t seed,
                                               const double* __restrict__ stats,
                                               score_t* __restrict__ gradients,
                                               score_t* __restrict__ hessians,
                                               uint32_t* __restrict__ keep_mask,
                                               data_size_t* __restrict__ block_counts,
                                               const data_size_t row_offset) {
  __shared__ uint32_t s_masks[kBagWarpsPerTile];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kBagTile + static_cast<int64_t>(threadIdx.x);
  const double lambda = stats[2];
  const double mu = stats[3];
  const double p_floor = kMvsProbFloorRatio * bagging_fraction;

  bool keeps[kBagItemsPerThread];
#pragma unroll
  for (int item = 0; item < kBagItemsPerThread; ++item) {
    const int64_t i64 = base + static_cast<int64_t>(item) * kBagThreads;
    bool keep = false;
    if (i64 < num_data) {
      const data_size_t i = static_cast<data_size_t>(i64);
      const uint4 rand = BagPhilox10(
          make_uint4(static_cast<uint32_t>(i + row_offset), static_cast<uint32_t>(iter), 0x4D565331u, 0u),
          make_uint2(seed, 0x9E3779B9u));
      const double u = static_cast<double>(BagPhiloxUniform(rand.x));
      double p = bagging_fraction;
      if (mu >= 0.0) {
        const double w = MVSRowWeight(i, num_data, num_planes, lambda, gradients, hessians);
        p = (mu > 0.0) ? fmax(p_floor, fmin(1.0, w / mu)) : 1.0;
      }
      keep = (u < p);
      if (keep && p < 1.0) {
        const double inv_p = 1.0 / p;
        for (int k = 0; k < num_planes; ++k) {
          const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(i);
          gradients[idx] = static_cast<score_t>(static_cast<double>(gradients[idx]) * inv_p);
          hessians[idx] = static_cast<score_t>(static_cast<double>(hessians[idx]) * inv_p);
        }
      }
    }
    keeps[item] = keep;
  }

#pragma unroll
  for (int item = 0; item < kBagItemsPerThread; ++item) {
    const uint32_t mask = __ballot_sync(0xffffffffu, keeps[item]);
    if (lane == 0) {
      s_masks[item * kBagWarpsPerBlock + warp] = mask;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t m = s_masks[lane];
    keep_mask[static_cast<size_t>(blockIdx.x) * kBagWarpsPerTile + static_cast<size_t>(lane)] = m;
    int sum = __popc(m);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
      block_counts[blockIdx.x] = static_cast<data_size_t>(sum);
    }
  }
}

__global__ void MVSFillIdentityIndicesKernel(const data_size_t num_data, data_size_t* __restrict__ out_indices) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_data; i += stride) {
    out_indices[i] = static_cast<data_size_t>(i);
  }
}

__global__ void LangevinAddNoiseKernel(const data_size_t num_data,
                                       const int num_planes,
                                       const double noise_std,
                                       const int iter,
                                       const uint32_t seed,
                                       const label_t* __restrict__ weights,
                                       score_t* __restrict__ gradients,
                                       const data_size_t row_offset) {
  const int64_t total = static_cast<int64_t>(num_data) * static_cast<int64_t>(num_planes);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const int plane = static_cast<int>(idx / num_data);
    const data_size_t row = static_cast<data_size_t>(idx - static_cast<int64_t>(plane) * num_data);
    if (weights != nullptr && weights[row] == static_cast<label_t>(0.0)) {
      continue;
    }
    const uint4 rand = BagPhilox10(
        make_uint4(static_cast<uint32_t>(row + row_offset), static_cast<uint32_t>(iter), static_cast<uint32_t>(plane), 0x4C414E47u),
        make_uint2(seed, 0x9E3779B9u));
    const double u1 = (static_cast<double>(rand.x >> 8) + 0.5) * 5.9604644775390625e-08;
    const double u2 = static_cast<double>(rand.y >> 8) * 5.9604644775390625e-08;
    const double z = sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
    gradients[idx] += static_cast<score_t>(noise_std * z);
  }
}

}  // namespace

data_size_t CUDAMVSSample(const data_size_t num_data,
                          const int num_planes,
                          const double bagging_fraction,
                          const double mvs_reg,
                          const int iter,
                          const int seed,
                          score_t* cuda_gradients,
                          score_t* cuda_hessians,
                          CUDAVector<data_size_t>* scratch,
                          CUDAVector<data_size_t>* block_buffer,
                          CUDAVector<double>* mvs_stats,
                          CUDAVector<uint32_t>* mvs_hist_cnt,
                          CUDAVector<double>* mvs_hist_sum,
                          data_size_t* out_indices,
                          data_size_t* pinned_bag_cnt,
                          data_size_t* mapped_bag_cnt_device,
                          const data_size_t global_num_data,
                          const data_size_t row_offset,
#ifdef USE_NCCL
                          ncclComm_t nccl_comm,
#endif
                          const bool deterministic,
                          CUDAVector<ExactSumDigit>* mvs_hist_exact_sum
) {
  if (num_data <= 0) {
    return 0;
  }
  const data_size_t eff_global_n = (global_num_data > 0) ? global_num_data : num_data;
  const int reduce_blocks = std::min<int>(kMvsReduceBlocks, CUDABlockCount(num_data, 256));
  const int hist_blocks = std::min<int>(kMvsHistBlocks, CUDABlockCount(num_data, 256));
  const size_t stats_need = 8u + static_cast<size_t>(reduce_blocks) * 3u;
  if (mvs_stats->Size() < stats_need) {
    mvs_stats->ResizeDiscard(stats_need);
  }
  const size_t hist_total = static_cast<size_t>(hist_blocks) * static_cast<size_t>(kMvsHistBins + 1);
  if (mvs_hist_cnt->Size() < hist_total) {
    mvs_hist_cnt->ResizeDiscard(hist_total);
  }
  if (mvs_hist_sum->Size() < hist_total) {
    mvs_hist_sum->ResizeDiscard(hist_total);
  }
  double* d_stats = mvs_stats->RawData();
  double* d_partials = d_stats + 8;

  MVSReduceG2H2PartialsKernel<<<reduce_blocks, 256>>>(num_data, num_planes, cuda_gradients, cuda_hessians, d_partials);
#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    MVSCollapseG2H2PartialsKernel<<<1, 1>>>(reduce_blocks, d_partials);
    NCCLAllReduce<double>(d_partials, d_partials, 3, ncclFloat64, ncclSum, nccl_comm, nullptr);
    MVSFinalizeLambdaKernel<<<1, 1>>>(1, mvs_reg, d_partials, d_stats);
  } else {
    MVSFinalizeLambdaKernel<<<1, 1>>>(reduce_blocks, mvs_reg, d_partials, d_stats);
  }
#else
  MVSFinalizeLambdaKernel<<<1, 1>>>(reduce_blocks, mvs_reg, d_partials, d_stats);
#endif  // USE_NCCL

  MVSReduceMinMaxWPartialsKernel<<<reduce_blocks, 256>>>(num_data, num_planes, cuda_gradients, cuda_hessians, d_stats,
                                                         d_partials);
#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    MVSCollapseMinMaxWPartialsKernel<<<1, 1>>>(reduce_blocks, d_stats, d_partials);
    NCCLAllReduce<double>(d_partials, d_partials, 1, ncclFloat64, ncclMin, nccl_comm, nullptr);
    NCCLAllReduce<double>(d_partials + 1, d_partials + 1, 1, ncclFloat64, ncclMax, nccl_comm, nullptr);
    MVSFinalizeBoundsKernel<<<1, 1>>>(1, d_partials, d_stats);
  } else {
    MVSFinalizeBoundsKernel<<<1, 1>>>(reduce_blocks, d_partials, d_stats);
  }
#else
  MVSFinalizeBoundsKernel<<<1, 1>>>(reduce_blocks, d_partials, d_stats);
#endif  // USE_NCCL

  if (deterministic) {
    CUDAVector<ExactSumDigit> local_exact_sum;
    CUDAVector<ExactSumDigit>* exact_buf = (mvs_hist_exact_sum != nullptr) ? mvs_hist_exact_sum : &local_exact_sum;
    const size_t exact_words = static_cast<size_t>(kMvsHistBins + 1) * static_cast<size_t>(ExactSumTraits<double>::kDigits);
    if (exact_buf->Size() < exact_words) {
      exact_buf->ResizeDiscard(exact_words);
    }
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(exact_buf->RawData(), 0, exact_words * sizeof(ExactSumDigit), nullptr));
    MVSLogHistPartialsDetKernel<<<hist_blocks, 256>>>(num_data, num_planes, cuda_gradients, cuda_hessians, d_stats,
                                                      mvs_hist_cnt->RawData(), exact_buf->RawData());
    MVSFinalizeExactLogHistKernel<<<1, 256>>>(hist_blocks, d_stats, exact_buf->RawDataReadOnly(),
                                              mvs_hist_cnt->RawData(), mvs_hist_sum->RawData());
#ifdef USE_NCCL
    if (nccl_comm != nullptr) {
      NCCLAllReduce<uint32_t>(mvs_hist_cnt->RawData(), mvs_hist_cnt->RawData(),
                              static_cast<size_t>(kMvsHistBins + 1), ncclUint32, ncclSum, nccl_comm, nullptr);
      NCCLAllReduce<double>(mvs_hist_sum->RawData(), mvs_hist_sum->RawData(),
                            static_cast<size_t>(kMvsHistBins + 1), ncclFloat64, ncclSum, nccl_comm, nullptr);
    }
#endif  // USE_NCCL
    MVSSolveLogThresholdKernel<<<1, 256>>>(eff_global_n, 1, bagging_fraction, mvs_hist_cnt->RawData(),
                                           mvs_hist_sum->RawData(), d_stats);
  } else {
    MVSLogHistPartialsKernel<<<hist_blocks, 256>>>(num_data, num_planes, cuda_gradients, cuda_hessians, d_stats,
                                                   mvs_hist_cnt->RawData(), mvs_hist_sum->RawData());
#ifdef USE_NCCL
    if (nccl_comm != nullptr) {
      MVSCollapseLogHistPartialsKernel<<<1, 256>>>(hist_blocks, d_stats, mvs_hist_cnt->RawData(), mvs_hist_sum->RawData());
      NCCLAllReduce<uint32_t>(mvs_hist_cnt->RawData(), mvs_hist_cnt->RawData(),
                              static_cast<size_t>(kMvsHistBins + 1), ncclUint32, ncclSum, nccl_comm, nullptr);
      NCCLAllReduce<double>(mvs_hist_sum->RawData(), mvs_hist_sum->RawData(),
                            static_cast<size_t>(kMvsHistBins + 1), ncclFloat64, ncclSum, nccl_comm, nullptr);
      MVSSolveLogThresholdKernel<<<1, 256>>>(eff_global_n, 1, bagging_fraction, mvs_hist_cnt->RawData(),
                                             mvs_hist_sum->RawData(), d_stats);
    } else {
      MVSSolveLogThresholdKernel<<<1, 256>>>(eff_global_n, hist_blocks, bagging_fraction, mvs_hist_cnt->RawData(),
                                             mvs_hist_sum->RawData(), d_stats);
    }
#else
    MVSSolveLogThresholdKernel<<<1, 256>>>(eff_global_n, hist_blocks, bagging_fraction, mvs_hist_cnt->RawData(),
                                           mvs_hist_sum->RawData(), d_stats);
#endif  // USE_NCCL
  }

  const int fused_blocks = CUDABlockCount(num_data, kBagTile);
  const size_t mask_words = static_cast<size_t>(fused_blocks) * kBagWarpsPerTile;
  if (scratch->Size() < mask_words) {
    scratch->ResizeDiscard(mask_words);
  }
  if (block_buffer->Size() < static_cast<size_t>(fused_blocks) + 1) {
    block_buffer->ResizeDiscard(static_cast<size_t>(fused_blocks) + 1);
  }
  uint32_t* keep_mask = reinterpret_cast<uint32_t*>(scratch->RawData());
  data_size_t* block_counts = block_buffer->RawData();
  const bool use_mapped_readback =
      pinned_bag_cnt != nullptr && mapped_bag_cnt_device != nullptr && FalcataPlan::Get().readback_kernel;
  data_size_t* mapped_dst = use_mapped_readback ? mapped_bag_cnt_device : nullptr;

  MVSBlockCountAndReweightKernel<<<fused_blocks, kBagThreads>>>(
      num_data, num_planes, bagging_fraction, iter, static_cast<uint32_t>(seed), d_stats,
      cuda_gradients, cuda_hessians, keep_mask, block_counts, row_offset);
  BaggingBlockBaseKernel<<<1, kBagBaseBlock>>>(fused_blocks, block_counts, mapped_dst);
  BaggingBlockScatterKernel<<<fused_blocks, kBagThreads>>>(num_data, keep_mask, block_counts, out_indices);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  data_size_t bag_cnt = 0;
  if (use_mapped_readback) {
    SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
    bag_cnt = *pinned_bag_cnt;
  } else if (pinned_bag_cnt != nullptr) {
    CopyFromCUDADeviceToHostAsync<data_size_t>(pinned_bag_cnt, block_counts + fused_blocks, 1, nullptr, __FILE__,
                                               __LINE__);
    SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
    bag_cnt = *pinned_bag_cnt;
  } else {
    CopyFromCUDADeviceToHost<data_size_t>(&bag_cnt, block_counts + fused_blocks, 1, __FILE__, __LINE__);
  }

  double nonfinite_flag = 0.0;
  CopyFromCUDADeviceToHost<double>(&nonfinite_flag, d_stats + 7, 1, __FILE__, __LINE__);
  if (nonfinite_flag > 0.5) {
    Log::Fatal("Non-finite gradients or hessians encountered during CUDA MVS sampling.");
  }

  data_size_t global_bag_cnt = bag_cnt;
#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    // Only fall back to keeping all rows if EVERY rank drew zero rows.
    CUDAVector<data_size_t> d_cnt_tmp(1);
    CopyFromHostToCUDADevice<data_size_t>(d_cnt_tmp.RawData(), &bag_cnt, 1, __FILE__, __LINE__);
    NCCLAllReduce<data_size_t>(d_cnt_tmp.RawDataReadOnly(), d_cnt_tmp.RawData(), 1, ncclInt32, ncclSum, nccl_comm, nullptr);
    CopyFromCUDADeviceToHost<data_size_t>(&global_bag_cnt, d_cnt_tmp.RawDataReadOnly(), 1, __FILE__, __LINE__);
  }
#endif  // USE_NCCL

  if (global_bag_cnt <= 0) {
    // Empty draw: zero rows were kept (so zero gradients/hessians were modified in place).
    // Fall back cleanly to keeping all rows with identity index permutation [0..num_data-1].
    const int id_blocks = std::min<int>(1024, CUDABlockCount(num_data, 256));
    MVSFillIdentityIndicesKernel<<<id_blocks, 256>>>(num_data, out_indices);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    bag_cnt = num_data;
  }
  return bag_cnt;
}

namespace {

constexpr int kGossHist0Bins = 2048;
constexpr int kGossHist12Bins = 1024;
constexpr int kGossSelectThreads = 256;

__device__ __forceinline__ uint32_t GOSSFloatToOrderedKey(const float val) {
  // Non-negative IEEE-754 float: sign bit is 0, so unsigned bit representation is
  // strictly monotonic from +0.0f (0x00000000) through FLT_MAX (0x7f7fffff) and
  // +Inf (0x7f800000). Map NaN and <= 0.0f to 0 so all keys lie in [0, 0x7f800000].
  if (!(val > 0.0f)) {
    return 0u;
  }
  return __float_as_uint(val);
}

__global__ void GOSSComputeKeysAndHist0Kernel(const data_size_t num_data,
                                              const int num_planes,
                                              const score_t* __restrict__ gradients,
                                              const score_t* __restrict__ hessians,
                                              uint32_t* __restrict__ keys,
                                              uint32_t* __restrict__ g_hist) {
  __shared__ uint32_t s_hist[kGossHist0Bins];
  for (int b = static_cast<int>(threadIdx.x); b < kGossHist0Bins; b += static_cast<int>(blockDim.x)) {
    s_hist[b] = 0u;
  }
  __syncthreads();

  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_data; i += stride) {
    float grad = 0.0f;
    for (int k = 0; k < num_planes; ++k) {
      const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(i);
      grad += fabsf(gradients[idx] * hessians[idx]);
    }
    const uint32_t key = GOSSFloatToOrderedKey(grad);
    keys[i] = key;
    atomicAdd(&s_hist[key >> 20], 1u);
  }
  __syncthreads();

  for (int b = static_cast<int>(threadIdx.x); b < kGossHist0Bins; b += static_cast<int>(blockDim.x)) {
    const uint32_t c = s_hist[b];
    if (c != 0u) {
      atomicAdd(&g_hist[b], c);
    }
  }
}

__global__ void GOSSHist1Kernel(const data_size_t num_data,
                                const uint32_t* __restrict__ keys,
                                const uint32_t* __restrict__ meta,
                                uint32_t* __restrict__ g_hist) {
  __shared__ uint32_t s_hist[kGossHist12Bins];
  for (int b = static_cast<int>(threadIdx.x); b < kGossHist12Bins; b += static_cast<int>(blockDim.x)) {
    s_hist[b] = 0u;
  }
  __syncthreads();

  const uint32_t prefix_hi = meta[0] >> 20;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_data; i += stride) {
    const uint32_t key = keys[i];
    if ((key >> 20) == prefix_hi) {
      atomicAdd(&s_hist[(key >> 10) & 0x3ffu], 1u);
    }
  }
  __syncthreads();

  for (int b = static_cast<int>(threadIdx.x); b < kGossHist12Bins; b += static_cast<int>(blockDim.x)) {
    const uint32_t c = s_hist[b];
    if (c != 0u) {
      atomicAdd(&g_hist[b], c);
    }
  }
}

__global__ void GOSSHist2Kernel(const data_size_t num_data,
                                const uint32_t* __restrict__ keys,
                                const uint32_t* __restrict__ meta,
                                uint32_t* __restrict__ g_hist) {
  __shared__ uint32_t s_hist[kGossHist12Bins];
  for (int b = static_cast<int>(threadIdx.x); b < kGossHist12Bins; b += static_cast<int>(blockDim.x)) {
    s_hist[b] = 0u;
  }
  __syncthreads();

  const uint32_t prefix_21 = meta[0] >> 10;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_data; i += stride) {
    const uint32_t key = keys[i];
    if ((key >> 10) == prefix_21) {
      atomicAdd(&s_hist[key & 0x3ffu], 1u);
    }
  }
  __syncthreads();

  for (int b = static_cast<int>(threadIdx.x); b < kGossHist12Bins; b += static_cast<int>(blockDim.x)) {
    const uint32_t c = s_hist[b];
    if (c != 0u) {
      atomicAdd(&g_hist[b], c);
    }
  }
}

template <int kNumBins, int kPass>
__global__ void GOSSSelectBucketKernel(const uint32_t top_k,
                                       uint32_t* __restrict__ g_hist,
                                       uint32_t* __restrict__ meta) {
  static_assert(kNumBins % kGossSelectThreads == 0, "kNumBins must divide kGossSelectThreads");
  constexpr int kPerThread = kNumBins / kGossSelectThreads;
  __shared__ uint32_t s_chunk[kGossSelectThreads];

  const int tid = static_cast<int>(threadIdx.x);
  const int base = tid * kPerThread;
  uint32_t sum = 0u;
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    sum += g_hist[base + j];
  }
  s_chunk[tid] = sum;
  __syncthreads();

  if (tid == 0) {
    const uint32_t target = (kPass == 0) ? top_k : meta[1];
    uint32_t acc = 0u;
    bool found = false;
    for (int c = kGossSelectThreads - 1; c >= 0 && !found; --c) {
      const uint32_t chunk_sum = s_chunk[c];
      if (acc + chunk_sum >= target) {
        const int hi = (c + 1) * kPerThread - 1;
        const int lo = c * kPerThread;
        for (int b = hi; b >= lo; --b) {
          const uint32_t v = g_hist[b];
          if (acc + v >= target) {
            if constexpr (kPass == 0) {
              meta[0] = static_cast<uint32_t>(b) << 20;
              meta[1] = target - acc;
              meta[2] = acc;
            } else if constexpr (kPass == 1) {
              meta[0] |= (static_cast<uint32_t>(b) << 10);
              meta[1] = target - acc;
              meta[2] += acc;
            } else {
              meta[0] |= static_cast<uint32_t>(b);
              meta[1] = target - acc;
              meta[2] += acc;
              meta[3] = v;
            }
            found = true;
            break;
          }
          acc += v;
        }
      } else {
        acc += chunk_sum;
      }
    }
    if (!found) {
      if constexpr (kPass == 0) {
        meta[0] = 0u;
        meta[1] = 1u;
        meta[2] = 0u;
      } else if constexpr (kPass == 2) {
        meta[3] = 1u;
      }
    }
  }
  __syncthreads();

  if constexpr (kPass < 2) {
    // Clear the 1024-bin histogram for the next radix pass in parallel.
    for (int b = tid; b < kGossHist12Bins; b += kGossSelectThreads) {
      g_hist[b] = 0u;
    }
  }
}

__device__ __forceinline__ double BagPhiloxUniformDouble(const uint32_t hi, const uint32_t lo) {
  // 53-bit uniform in [0, 1): top 53 bits of (hi, lo) * 2^-53
  const uint64_t u53 = (static_cast<uint64_t>(hi) << 21) | static_cast<uint64_t>(lo >> 11);
  return static_cast<double>(u53) * 1.1102230246251565e-16;  // 2^-53
}

__global__ void GOSSBlockCountAndReweightKernel(const data_size_t num_data,
                                                const data_size_t global_num_data,
                                                const int num_planes,
                                                const uint32_t other_k,
                                                const int iter,
                                                const uint32_t seed,
                                                const uint32_t* __restrict__ keys,
                                                const uint32_t* __restrict__ meta,
                                                score_t* __restrict__ gradients,
                                                score_t* __restrict__ hessians,
                                                uint32_t* __restrict__ keep_mask,
                                                data_size_t* __restrict__ block_counts,
                                                const data_size_t row_offset) {
  __shared__ uint32_t s_masks[kBagWarpsPerTile];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kBagTile + static_cast<int64_t>(threadIdx.x);

  const uint32_t threshold_key = meta[0];
  const uint32_t ge_cnt = meta[2] + meta[3];
  const uint32_t u_num_data = static_cast<uint32_t>(global_num_data);
  const uint32_t lt_cnt = (u_num_data > ge_cnt) ? (u_num_data - ge_cnt) : 0u;
  // Unbiased draw over the lt_cnt rows strictly below threshold_key.
  // When no rows tie at the boundary, lt_cnt == num_data - top_k, so
  // p_other == other_k / (num_data - top_k) and multiply == (num_data - top_k) / other_k.
  // When other_k >= lt_cnt, every below-threshold row is kept unscaled (p_other = 1, multiply = 1).
  const bool sample_lt = (lt_cnt > 0u && other_k > 0u);
  const bool keep_all_lt = (sample_lt && other_k >= lt_cnt);
  const double p_other =
      (sample_lt && !keep_all_lt) ? (static_cast<double>(other_k) / static_cast<double>(lt_cnt)) : 0.0;
  const double multiply =
      (sample_lt && !keep_all_lt) ? (static_cast<double>(lt_cnt) / static_cast<double>(other_k)) : 1.0;

  bool keeps[kBagItemsPerThread];
#pragma unroll
  for (int item = 0; item < kBagItemsPerThread; ++item) {
    const int64_t i64 = base + static_cast<int64_t>(item) * kBagThreads;
    bool keep = false;
    if (i64 < num_data) {
      const data_size_t i = static_cast<data_size_t>(i64);
      const uint32_t key = keys[i];
      if (key >= threshold_key) {
        // Keep all rows with key >= threshold_key unscaled (matches CPU GOSS parity and
        // guarantees bag_cnt >= top_k >= 1, including on all-tied / quantile / L1 objectives).
        keep = true;
      } else if (keep_all_lt) {
        keep = true;
      } else if (sample_lt) {
        const uint4 rand = BagPhilox10(
            make_uint4(static_cast<uint32_t>(i + row_offset), static_cast<uint32_t>(iter), 0x474F5353u, 0u),
            make_uint2(seed, 0x9E3779B9u));
        if (BagPhiloxUniformDouble(rand.x, rand.y) < p_other) {
          keep = true;
          for (int k = 0; k < num_planes; ++k) {
            const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(i);
            gradients[idx] = static_cast<score_t>(static_cast<double>(gradients[idx]) * multiply);
            hessians[idx] = static_cast<score_t>(static_cast<double>(hessians[idx]) * multiply);
          }
        }
      }
    }
    keeps[item] = keep;
  }

#pragma unroll
  for (int item = 0; item < kBagItemsPerThread; ++item) {
    const uint32_t mask = __ballot_sync(0xffffffffu, keeps[item]);
    if (lane == 0) {
      s_masks[item * kBagWarpsPerBlock + warp] = mask;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t m = s_masks[lane];
    keep_mask[static_cast<size_t>(blockIdx.x) * kBagWarpsPerTile + static_cast<size_t>(lane)] = m;
    int sum = __popc(m);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
      block_counts[blockIdx.x] = static_cast<data_size_t>(sum);
    }
  }
}

}  // namespace

data_size_t CUDAGOSSSample(const data_size_t num_data,
                           const int num_planes,
                           const double top_rate,
                           const double other_rate,
                           const int iter,
                           const int seed,
                           score_t* cuda_gradients,
                           score_t* cuda_hessians,
                           CUDAVector<uint32_t>* goss_keys,
                           CUDAVector<uint32_t>* goss_hist,
                           CUDAVector<uint32_t>* goss_meta,
                           CUDAVector<data_size_t>* scratch,
                           CUDAVector<data_size_t>* block_buffer,
                           data_size_t* out_indices,
                           data_size_t* pinned_bag_cnt,
                           data_size_t* mapped_bag_cnt_device,
                           const data_size_t global_num_data,
                           const data_size_t row_offset
#ifdef USE_NCCL
                           , ncclComm_t nccl_comm
#endif
) {
  if (num_data <= 0) {
    return 0;
  }
  const data_size_t eff_global_n = (global_num_data > 0) ? global_num_data : num_data;
  const data_size_t top_k = std::max<data_size_t>(1, static_cast<data_size_t>(eff_global_n * top_rate));
  const data_size_t other_k = static_cast<data_size_t>(eff_global_n * other_rate);
  if (top_k >= eff_global_n || other_k >= eff_global_n - top_k) {
    const int id_blocks = std::min<int>(1024, CUDABlockCount(num_data, 256));
    MVSFillIdentityIndicesKernel<<<id_blocks, 256>>>(num_data, out_indices);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    return num_data;
  }

  if (goss_keys->Size() < static_cast<size_t>(num_data)) {
    goss_keys->ResizeDiscard(static_cast<size_t>(num_data));
  }
  if (goss_hist->Size() < static_cast<size_t>(kGossHist0Bins)) {
    goss_hist->ResizeDiscard(static_cast<size_t>(kGossHist0Bins));
  }
  if (goss_meta->Size() < 4u) {
    goss_meta->ResizeDiscard(4u);
  }

  uint32_t* d_keys = goss_keys->RawData();
  uint32_t* d_hist = goss_hist->RawData();
  uint32_t* d_meta = goss_meta->RawData();

  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist, 0, static_cast<size_t>(kGossHist0Bins) * sizeof(uint32_t)));

  const int hist_blocks = std::min<int>(256, CUDABlockCount(num_data, 256));
  const uint32_t u_top_k = static_cast<uint32_t>(top_k);
  const uint32_t u_other_k = static_cast<uint32_t>(other_k);

  GOSSComputeKeysAndHist0Kernel<<<hist_blocks, 256>>>(
      num_data, num_planes, cuda_gradients, cuda_hessians, d_keys, d_hist);
#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    NCCLAllReduce<uint32_t>(d_hist, d_hist, static_cast<size_t>(kGossHist0Bins), ncclUint32, ncclSum, nccl_comm, nullptr);
  }
#endif  // USE_NCCL
  GOSSSelectBucketKernel<kGossHist0Bins, 0><<<1, kGossSelectThreads>>>(u_top_k, d_hist, d_meta);
  GOSSHist1Kernel<<<hist_blocks, 256>>>(num_data, d_keys, d_meta, d_hist);
#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    NCCLAllReduce<uint32_t>(d_hist, d_hist, static_cast<size_t>(kGossHist12Bins), ncclUint32, ncclSum, nccl_comm, nullptr);
  }
#endif  // USE_NCCL
  GOSSSelectBucketKernel<kGossHist12Bins, 1><<<1, kGossSelectThreads>>>(u_top_k, d_hist, d_meta);
  GOSSHist2Kernel<<<hist_blocks, 256>>>(num_data, d_keys, d_meta, d_hist);
#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    NCCLAllReduce<uint32_t>(d_hist, d_hist, static_cast<size_t>(kGossHist12Bins), ncclUint32, ncclSum, nccl_comm, nullptr);
  }
#endif  // USE_NCCL
  GOSSSelectBucketKernel<kGossHist12Bins, 2><<<1, kGossSelectThreads>>>(u_top_k, d_hist, d_meta);

  const int fused_blocks = CUDABlockCount(num_data, kBagTile);
  const size_t mask_words = static_cast<size_t>(fused_blocks) * kBagWarpsPerTile;
  if (scratch->Size() < mask_words) {
    scratch->ResizeDiscard(mask_words);
  }
  if (block_buffer->Size() < static_cast<size_t>(fused_blocks) + 1) {
    block_buffer->ResizeDiscard(static_cast<size_t>(fused_blocks) + 1);
  }
  uint32_t* keep_mask = reinterpret_cast<uint32_t*>(scratch->RawData());
  data_size_t* block_counts = block_buffer->RawData();
  const bool use_mapped_readback =
      pinned_bag_cnt != nullptr && mapped_bag_cnt_device != nullptr && FalcataPlan::Get().readback_kernel;
  data_size_t* mapped_dst = use_mapped_readback ? mapped_bag_cnt_device : nullptr;

  GOSSBlockCountAndReweightKernel<<<fused_blocks, kBagThreads>>>(
      num_data, eff_global_n, num_planes, u_other_k, iter, static_cast<uint32_t>(seed),
      d_keys, d_meta, cuda_gradients, cuda_hessians, keep_mask, block_counts, row_offset);
  BaggingBlockBaseKernel<<<1, kBagBaseBlock>>>(fused_blocks, block_counts, mapped_dst);
  BaggingBlockScatterKernel<<<fused_blocks, kBagThreads>>>(num_data, keep_mask, block_counts, out_indices);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  data_size_t bag_cnt = 0;
  if (use_mapped_readback) {
    SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
    bag_cnt = *pinned_bag_cnt;
  } else if (pinned_bag_cnt != nullptr) {
    CopyFromCUDADeviceToHostAsync<data_size_t>(pinned_bag_cnt, block_counts + fused_blocks, 1, nullptr, __FILE__,
                                               __LINE__);
    SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
    bag_cnt = *pinned_bag_cnt;
  } else {
    CopyFromCUDADeviceToHost<data_size_t>(&bag_cnt, block_counts + fused_blocks, 1, __FILE__, __LINE__);
  }

  return bag_cnt;
}

void CUDALangevinAddNoise(const data_size_t num_data,
                          const int num_planes,
                          const double noise_std,
                          const int iter,
                          const int seed,
                          const label_t* cuda_weights,
                          score_t* cuda_gradients,
                          const data_size_t row_offset) {
  if (num_data <= 0 || num_planes <= 0 || noise_std <= 0.0) {
    return;
  }
  const int64_t total = static_cast<int64_t>(num_data) * static_cast<int64_t>(num_planes);
  constexpr int kBlock = 256;
  const int64_t raw_blocks = (total + kBlock - 1) / kBlock;
  const int num_blocks = static_cast<int>(std::min<int64_t>(raw_blocks, 65535));
  LangevinAddNoiseKernel<<<num_blocks, kBlock>>>(
      num_data, num_planes, noise_std, iter, static_cast<uint32_t>(seed), cuda_weights, cuda_gradients, row_offset);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
