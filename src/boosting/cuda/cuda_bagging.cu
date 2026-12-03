/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/cuda/cuda_bagging.hpp>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>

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
                                  const float bagging_fraction,
                                  const int iter,
                                  const uint32_t seed,
                                  data_size_t* flags) {
  const data_size_t i = static_cast<data_size_t>(threadIdx.x + blockIdx.x * blockDim.x);
  if (i >= num_data) {
    return;
  }
  const uint4 rand = BagPhilox10(make_uint4(static_cast<uint32_t>(i), static_cast<uint32_t>(iter), 0u, 0u),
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
// 32-lane warp ballots and scans: CUDA only (ROCm builds keep the flag pass and the global prefix sum)
#if !defined(__HIP_PLATFORM_AMD__)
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

__global__ void BaggingBlockCountKernel(const data_size_t num_data, const float bagging_fraction, const int iter,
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
    keeps[item] = i64 < num_data && BagKeep(static_cast<data_size_t>(i64), bagging_fraction, iter, seed);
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
#endif  // !defined(__HIP_PLATFORM_AMD__)

data_size_t CUDABaggingSample(const data_size_t num_data,
                              const double bagging_fraction,
                              const int iter,
                              const int seed,
                              CUDAVector<data_size_t>* scratch,
                              CUDAVector<data_size_t>* block_buffer,
                              data_size_t* out_indices,
                              data_size_t* pinned_bag_cnt,
                              data_size_t* mapped_bag_cnt_device) {
  // no rows: nothing to draw, and the launches below would have an empty grid
  // and the count readback would read flags[-1]
  if (num_data <= 0) {
    return 0;
  }
#if !defined(__HIP_PLATFORM_AMD__)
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
    const bool use_mapped_readback =
        pinned_bag_cnt != nullptr && mapped_bag_cnt_device != nullptr && FalcataPlan::Get().readback_kernel;
    data_size_t* mapped_dst = use_mapped_readback ? mapped_bag_cnt_device : nullptr;
    // cuda_plan key pdl_level_chain: the count (after the gradients), the base and the scatter as programmatic
    // dependents of the kernel before each
    const bool pdl = PdlLevelChainEnabled();
    LaunchLevelChainKernel(pdl, BaggingBlockCountKernel, dim3(fused_blocks), dim3(kBagThreads), 0, nullptr, num_data,
                           static_cast<float>(bagging_fraction), iter, static_cast<uint32_t>(seed), keep_mask,
                           block_counts);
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
#endif  // !defined(__HIP_PLATFORM_AMD__)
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

  BaggingFlagKernel<<<num_blocks, kBlock>>>(num_data, static_cast<float>(bagging_fraction),
                                            iter, static_cast<uint32_t>(seed), flags);
  ShufflePrefixSumGlobal<data_size_t>(flags, padded, block_buffer->RawData());
  BaggingScatterKernel<<<num_blocks, kBlock>>>(num_data, flags, out_indices);

  // The only host round trip left is these 4 bytes: GBDT needs the count to
  // split the score update into its in-bag and out-of-bag halves.
  if (pinned_bag_cnt != nullptr) {
    CopyFromCUDADeviceToHostAsync<data_size_t>(pinned_bag_cnt, flags + (num_data - 1), 1, nullptr, __FILE__, __LINE__);
    SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
    return *pinned_bag_cnt;
  }
  data_size_t bag_cnt = 0;
  CopyFromCUDADeviceToHost<data_size_t>(&bag_cnt, flags + (num_data - 1), 1, __FILE__, __LINE__);
  return bag_cnt;
}

}  // namespace Falcata

#endif  // USE_CUDA
