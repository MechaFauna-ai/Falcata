/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/cuda/cuda_bagging.hpp>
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
                                               const score_t* __restrict__ gradients,
                                               const score_t* __restrict__ hessians) {
  double w2 = 0.0;
  for (int k = 0; k < num_planes; ++k) {
    const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(i);
    const double g = static_cast<double>(gradients[idx]);
    const double h = static_cast<double>(hessians[idx]);
    w2 += g * g + lambda * h * h;
  }
  return sqrt(w2);
}

__global__ void MVSReduceG2H2Kernel(const data_size_t num_data,
                                    const int num_planes,
                                    const score_t* __restrict__ gradients,
                                    const score_t* __restrict__ hessians,
                                    double* __restrict__ stats) {
  constexpr int kWarps = 256 / 32;
  __shared__ double s_g2[kWarps];
  __shared__ double s_h2[kWarps];

  double g2 = 0.0;
  double h2 = 0.0;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_data; i += stride) {
    for (int k = 0; k < num_planes; ++k) {
      const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(i);
      const double g = static_cast<double>(gradients[idx]);
      const double h = static_cast<double>(hessians[idx]);
      g2 += g * g;
      h2 += h * h;
    }
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    g2 += __shfl_down_sync(0xffffffffu, g2, offset);
    h2 += __shfl_down_sync(0xffffffffu, h2, offset);
  }
  if (lane == 0) {
    s_g2[warp] = g2;
    s_h2[warp] = h2;
  }
  __syncthreads();
  if (warp == 0) {
    double bg2 = (lane < kWarps) ? s_g2[lane] : 0.0;
    double bh2 = (lane < kWarps) ? s_h2[lane] : 0.0;
#pragma unroll
    for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
      bg2 += __shfl_down_sync(0xffffffffu, bg2, offset);
      bh2 += __shfl_down_sync(0xffffffffu, bh2, offset);
    }
    if (lane == 0) {
      AtomicAddDouble(&stats[0], bg2);
      AtomicAddDouble(&stats[1], bh2);
    }
  }
}

__global__ void MVSPrepareBoundsKernel(const data_size_t num_data,
                                       const double bagging_fraction,
                                       const double mvs_reg,
                                       double* __restrict__ stats) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  const double sum_g2 = stats[0];
  const double sum_h2 = stats[1];
  const double lambda = (mvs_reg >= 0.0) ? mvs_reg : fmax(sum_g2 / fmax(sum_h2, 1e-12), 1e-6);
  const double w_rms = sqrt((sum_g2 + lambda * sum_h2) / static_cast<double>(num_data));
  stats[2] = lambda;
  if (w_rms <= 1e-15) {
    stats[3] = -1.0;
    stats[4] = 0.0;
  } else {
    stats[3] = 0.0;
    stats[4] = w_rms / bagging_fraction;
  }
}

__global__ void MVSHistogramKernel(const data_size_t num_data,
                                   const int num_planes,
                                   const score_t* __restrict__ gradients,
                                   const score_t* __restrict__ hessians,
                                   const double* __restrict__ stats,
                                   uint32_t* __restrict__ hist_cnt,
                                   double* __restrict__ hist_sum) {
  const double mu_hi = stats[4];
  if (mu_hi <= 0.0) {
    return;
  }
  const double lambda = stats[2];
  const double inv_bin_w = static_cast<double>(kMvsHistBins) / mu_hi;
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
    int b = (w >= mu_hi) ? kMvsHistBins : static_cast<int>(w * inv_bin_w);
    if (b < 0) {
      b = 0;
    } else if (b > kMvsHistBins) {
      b = kMvsHistBins;
    }
    atomicAdd(&s_cnt[b], 1u);
    AtomicAddDouble(&s_sum[b], w);
  }
  __syncthreads();

  for (int b = static_cast<int>(threadIdx.x); b <= kMvsHistBins; b += static_cast<int>(blockDim.x)) {
    const uint32_t c = s_cnt[b];
    if (c > 0u) {
      atomicAdd(&hist_cnt[b], c);
      AtomicAddDouble(&hist_sum[b], s_sum[b]);
    }
  }
}

__global__ void MVSSolveThresholdKernel(const data_size_t num_data,
                                        const double bagging_fraction,
                                        const uint32_t* __restrict__ hist_cnt,
                                        const double* __restrict__ hist_sum,
                                        double* __restrict__ stats) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  const double mu_hi = stats[4];
  if (mu_hi <= 0.0) {
    stats[3] = -1.0;
    return;
  }
  __shared__ double prefix_w[kMvsHistBins + 1];
  __shared__ uint64_t suffix_c[kMvsHistBins + 1];

  prefix_w[0] = 0.0;
  for (int b = 0; b < kMvsHistBins; ++b) {
    prefix_w[b + 1] = prefix_w[b] + hist_sum[b];
  }
  suffix_c[kMvsHistBins] = static_cast<uint64_t>(hist_cnt[kMvsHistBins]);
  for (int b = kMvsHistBins - 1; b >= 0; --b) {
    suffix_c[b] = suffix_c[b + 1] + static_cast<uint64_t>(hist_cnt[b]);
  }

  const double target = bagging_fraction * static_cast<double>(num_data);
  const double bin_w = mu_hi / static_cast<double>(kMvsHistBins);
  const double e_top = static_cast<double>(suffix_c[kMvsHistBins]) + prefix_w[kMvsHistBins] / mu_hi;
  if (e_top >= target) {
    const double rem = target - static_cast<double>(suffix_c[kMvsHistBins]);
    stats[3] = (rem > 1e-12 && prefix_w[kMvsHistBins] > 0.0) ? (prefix_w[kMvsHistBins] / rem) : mu_hi;
    return;
  }

  double e_hi = e_top;
  for (int b = kMvsHistBins - 1; b >= 1; --b) {
    const double mu_b = static_cast<double>(b) * bin_w;
    const double e_lo = static_cast<double>(suffix_c[b]) + prefix_w[b] / mu_b;
    if (e_lo >= target) {
      const double denom = e_lo - e_hi;
      double t = (denom > 1e-12) ? ((e_lo - target) / denom) : 0.0;
      t = fmin(1.0, fmax(0.0, t));
      stats[3] = mu_b + t * bin_w;
      return;
    }
    e_hi = e_lo;
  }

  const double rem = target - static_cast<double>(suffix_c[1]);
  if (rem > 1e-12 && prefix_w[1] > 0.0) {
    stats[3] = fmin(bin_w, fmax(1e-15, prefix_w[1] / rem));
  } else {
    stats[3] = 1e-15;
  }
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
                                               data_size_t* __restrict__ block_counts) {
  __shared__ uint32_t s_masks[kBagWarpsPerTile];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kBagTile + static_cast<int64_t>(threadIdx.x);
  const double lambda = stats[2];
  const double mu = stats[3];

  bool keeps[kBagItemsPerThread];
#pragma unroll
  for (int item = 0; item < kBagItemsPerThread; ++item) {
    const int64_t i64 = base + static_cast<int64_t>(item) * kBagThreads;
    bool keep = false;
    if (i64 < num_data) {
      const data_size_t i = static_cast<data_size_t>(i64);
      const uint4 rand = BagPhilox10(make_uint4(static_cast<uint32_t>(i), static_cast<uint32_t>(iter), 0x4D565331u, 0u),
                                     make_uint2(seed, 0x9E3779B9u));
      const double u = static_cast<double>(BagPhiloxUniform(rand.x));
      if (mu < 0.0) {
        keep = (u < bagging_fraction);
      } else {
        const double w = MVSRowWeight(i, num_data, num_planes, lambda, gradients, hessians);
        const double p = (mu > 0.0) ? fmin(1.0, w / mu) : 1.0;
        keep = (u < p);
        if (keep && p < 1.0) {
          const float inv_p = static_cast<float>(1.0 / fmax(p, 1e-6));
          for (int k = 0; k < num_planes; ++k) {
            const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(i);
            gradients[idx] *= inv_p;
            hessians[idx] *= inv_p;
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

__global__ void LangevinAddNoiseKernel(const data_size_t num_data,
                                       const int num_planes,
                                       const double noise_std,
                                       const int iter,
                                       const uint32_t seed,
                                       score_t* __restrict__ gradients) {
  const int64_t total = static_cast<int64_t>(num_data) * static_cast<int64_t>(num_planes);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int plane = static_cast<int>(idx / num_data);
  const data_size_t row = static_cast<data_size_t>(idx - static_cast<int64_t>(plane) * num_data);
  const uint4 rand = BagPhilox10(
      make_uint4(static_cast<uint32_t>(row), static_cast<uint32_t>(iter), static_cast<uint32_t>(plane), 0x4C414E47u),
      make_uint2(seed, 0x9E3779B9u));
  const double u1 = (static_cast<double>(rand.x >> 8) + 0.5) * 5.9604644775390625e-08;
  const double u2 = static_cast<double>(rand.y >> 8) * 5.9604644775390625e-08;
  const double z = sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
  gradients[idx] += static_cast<score_t>(noise_std * z);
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
                          data_size_t* mapped_bag_cnt_device) {
  if (num_data <= 0) {
    return 0;
  }
  if (mvs_stats->Size() < 5) {
    mvs_stats->ResizeDiscard(5);
  }
  if (mvs_hist_cnt->Size() < static_cast<size_t>(kMvsHistBins + 1)) {
    mvs_hist_cnt->ResizeDiscard(static_cast<size_t>(kMvsHistBins + 1));
  }
  if (mvs_hist_sum->Size() < static_cast<size_t>(kMvsHistBins + 1)) {
    mvs_hist_sum->ResizeDiscard(static_cast<size_t>(kMvsHistBins + 1));
  }
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(mvs_stats->RawData(), 0, 5 * sizeof(double), nullptr));
  CUDASUCCESS_OR_FATAL(
      cudaMemsetAsync(mvs_hist_cnt->RawData(), 0, static_cast<size_t>(kMvsHistBins + 1) * sizeof(uint32_t), nullptr));
  CUDASUCCESS_OR_FATAL(
      cudaMemsetAsync(mvs_hist_sum->RawData(), 0, static_cast<size_t>(kMvsHistBins + 1) * sizeof(double), nullptr));

  const int reduce_blocks = std::min<int>(256, CUDABlockCount(num_data, 256));
  MVSReduceG2H2Kernel<<<reduce_blocks, 256>>>(num_data, num_planes, cuda_gradients, cuda_hessians, mvs_stats->RawData());
  MVSPrepareBoundsKernel<<<1, 1>>>(num_data, bagging_fraction, mvs_reg, mvs_stats->RawData());
  const int hist_blocks = std::min<int>(512, CUDABlockCount(num_data, 256));
  MVSHistogramKernel<<<hist_blocks, 256>>>(num_data, num_planes, cuda_gradients, cuda_hessians, mvs_stats->RawData(),
                                           mvs_hist_cnt->RawData(), mvs_hist_sum->RawData());
  MVSSolveThresholdKernel<<<1, 1>>>(num_data, bagging_fraction, mvs_hist_cnt->RawData(), mvs_hist_sum->RawData(),
                                    mvs_stats->RawData());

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
      num_data, num_planes, bagging_fraction, iter, static_cast<uint32_t>(seed), mvs_stats->RawData(),
      cuda_gradients, cuda_hessians, keep_mask, block_counts);
  BaggingBlockBaseKernel<<<1, kBagBaseBlock>>>(fused_blocks, block_counts, mapped_dst);
  BaggingBlockScatterKernel<<<fused_blocks, kBagThreads>>>(num_data, keep_mask, block_counts, out_indices);

  data_size_t bag_cnt = 0;
  if (use_mapped_readback) {
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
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
  if (bag_cnt <= 0) {
    // Extremely rare zero-row draw guard: keep row 0 (already placed at out_indices[num_data - 1] -> swap to 0).
    const data_size_t zero_idx = 0;
    CopyFromHostToCUDADevice<data_size_t>(out_indices, &zero_idx, 1, __FILE__, __LINE__);
    bag_cnt = 1;
  }
  return bag_cnt;
}

void CUDALangevinAddNoise(const data_size_t num_data,
                          const int num_planes,
                          const double noise_std,
                          const int iter,
                          const int seed,
                          score_t* cuda_gradients) {
  if (num_data <= 0 || num_planes <= 0 || noise_std <= 0.0) {
    return;
  }
  const int64_t total = static_cast<int64_t>(num_data) * static_cast<int64_t>(num_planes);
  constexpr int kBlock = 256;
  const int num_blocks = static_cast<int>((total + kBlock - 1) / kBlock);
  LangevinAddNoiseKernel<<<num_blocks, kBlock>>>(
      num_data, num_planes, noise_std, iter, static_cast<uint32_t>(seed), cuda_gradients);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
