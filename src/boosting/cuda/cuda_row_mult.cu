/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/cuda/cuda_row_mult.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Falcata {

namespace {

constexpr int kRowMultBaseBlock = GLOBAL_PREFIX_SUM_BLOCK_SIZE;
static_assert(kRowMultBaseBlock % 32 == 0 && kRowMultBaseBlock <= 1024, "whole warps, at most 32 of them");

constexpr int kRowMultThreads = 512;
constexpr int kRowMultItemsPerThread = 2;
constexpr int kRowMultTile = kRowMultThreads * kRowMultItemsPerThread;
constexpr int kRowMultWarpsPerBlock = kRowMultThreads / 32;
constexpr int kRowMultWarpsPerTile = kRowMultTile / 32;
static_assert(kRowMultWarpsPerTile == 32, "warp 0 loads/stores and scans all 32 warp masks per block");
static_assert(sizeof(data_size_t) == sizeof(uint32_t) && alignof(data_size_t) >= alignof(uint32_t),
              "keep_mask reuses data_size_t scratch storage");

__device__ __forceinline__ uint4 RowMultPhiloxRoundDev(const uint4 ctr, const uint2 key) {
  const uint32_t hi0 = __umulhi(0xD2511F53u, ctr.x);
  const uint32_t lo0 = 0xD2511F53u * ctr.x;
  const uint32_t hi1 = __umulhi(0xCD9E8D57u, ctr.z);
  const uint32_t lo1 = 0xCD9E8D57u * ctr.z;
  return make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
}

__device__ __forceinline__ uint4 RowMultPhilox10Dev(uint4 ctr, uint2 key) {
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    ctr = RowMultPhiloxRoundDev(ctr, key);
    key.x += 0x9E3779B9u;
    key.y += 0xBB67AE85u;
  }
  return ctr;
}

__device__ __forceinline__ float RowMultUniformDev(const uint32_t x) {
  return static_cast<float>(x >> 8) * 5.9604644775390625e-08f;
}

__device__ __forceinline__ uint8_t RowMultPoisson1Dev(const uint32_t seed, const uint32_t stream_id,
                                                      const uint32_t row) {
  constexpr float kExpNeg1 = 0.36787944117144233f;
  float prod = 1.0f;
  uint32_t k = 0;
  for (uint32_t round = 0; round < 64; ++round) {
    const uint4 r = RowMultPhilox10Dev(make_uint4(row, stream_id, round, 0xB00757A9u),
                                       make_uint2(seed, 0x9E3779B9u));
    const uint32_t words[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float u = RowMultUniformDev(words[j]);
      prod *= (u > 1e-7f) ? u : 1e-7f;
      if (prod <= kExpNeg1) {
        return static_cast<uint8_t>(k > 255u ? 255u : k);
      }
      ++k;
      if (k >= 255u) {
        return 255u;
      }
    }
  }
  return static_cast<uint8_t>(k > 255u ? 255u : k);
}

__device__ __forceinline__ uint8_t RowMultPoissonLambdaDev(const float lambda, const float exp_neg_lambda,
                                                           const uint32_t seed, const uint32_t stream_id,
                                                           const uint32_t row) {
  if (lambda <= 0.0f) {
    return 0u;
  }
  if (lambda <= 20.0f) {
    float prod = 1.0f;
    uint32_t k = 0;
    for (uint32_t round = 0; round < 64; ++round) {
      const uint4 r = RowMultPhilox10Dev(make_uint4(row, stream_id, round, 0xA05A0501u),
                                         make_uint2(seed, 0x9E3779B9u));
      const uint32_t words[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float u = RowMultUniformDev(words[j]);
        prod *= (u > 1e-7f) ? u : 1e-7f;
        if (prod <= exp_neg_lambda) {
          return static_cast<uint8_t>(k > 255u ? 255u : k);
        }
        ++k;
        if (k >= 255u) {
          return 255u;
        }
      }
    }
    return static_cast<uint8_t>(k > 255u ? 255u : k);
  }
  const uint4 r = RowMultPhilox10Dev(make_uint4(row, stream_id, 0u, 0xA05A0502u),
                                     make_uint2(seed, 0x9E3779B9u));
  const float u1 = fmaxf(RowMultUniformDev(r.x), 1e-7f);
  const float u2 = RowMultUniformDev(r.y);
  const float z = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853071795864769f * u2);
  const float val = floorf(lambda + sqrtf(lambda) * z + 0.5f);
  if (val <= 0.0f) return 0u;
  if (val >= 255.0f) return 255u;
  return static_cast<uint8_t>(val);
}

// Pass 1a: count active rows (d_row_mult[i] > 0) per 1024-row tile and pack 32 warp ballots.
__global__ void RowMultBlockCountKernel(const data_size_t num_data,
                                        const uint8_t* __restrict__ row_mult,
                                        uint32_t* __restrict__ keep_mask,
                                        data_size_t* __restrict__ block_counts) {
  __shared__ uint32_t s_masks[kRowMultWarpsPerTile];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kRowMultTile + static_cast<int64_t>(threadIdx.x);

  bool keeps[kRowMultItemsPerThread];
#pragma unroll
  for (int item = 0; item < kRowMultItemsPerThread; ++item) {
    const int64_t i64 = base + static_cast<int64_t>(item) * kRowMultThreads;
    keeps[item] = (i64 < num_data) && (row_mult[i64] > 0u);
  }
#pragma unroll
  for (int item = 0; item < kRowMultItemsPerThread; ++item) {
    const uint32_t mask = __ballot_sync(0xffffffffu, keeps[item]);
    if (lane == 0) {
      s_masks[item * kRowMultWarpsPerBlock + warp] = mask;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t m = s_masks[lane];
    keep_mask[static_cast<size_t>(blockIdx.x) * kRowMultWarpsPerTile + static_cast<size_t>(lane)] = m;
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

// Pass 1b (fused): compose base row_mult with per-iter Philox bagging, write effective_row_mult, and count tile.
__global__ void RowMultBagBlockCountKernel(const data_size_t num_data,
                                           const uint8_t* __restrict__ base_row_mult,
                                           const float bagging_fraction,
                                           const int iter,
                                           const uint32_t seed,
                                           uint8_t* __restrict__ effective_row_mult,
                                           uint32_t* __restrict__ keep_mask,
                                           data_size_t* __restrict__ block_counts) {
  __shared__ uint32_t s_masks[kRowMultWarpsPerTile];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kRowMultTile + static_cast<int64_t>(threadIdx.x);

  bool keeps[kRowMultItemsPerThread];
#pragma unroll
  for (int item = 0; item < kRowMultItemsPerThread; ++item) {
    const int64_t i64 = base + static_cast<int64_t>(item) * kRowMultThreads;
    if (i64 < num_data) {
      const uint8_t bm = (base_row_mult != nullptr) ? base_row_mult[i64] : 1u;
      uint8_t eff = 0u;
      if (bm > 0u) {
        const uint4 r = RowMultPhilox10Dev(
            make_uint4(static_cast<uint32_t>(i64), static_cast<uint32_t>(iter), 0u, 0u),
            make_uint2(seed, 0x9E3779B9u));
        if (RowMultUniformDev(r.x) < bagging_fraction) {
          eff = bm;
        }
      }
      effective_row_mult[i64] = eff;
      keeps[item] = (eff > 0u);
    } else {
      keeps[item] = false;
    }
  }
#pragma unroll
  for (int item = 0; item < kRowMultItemsPerThread; ++item) {
    const uint32_t mask = __ballot_sync(0xffffffffu, keeps[item]);
    if (lane == 0) {
      s_masks[item * kRowMultWarpsPerBlock + warp] = mask;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t m = s_masks[lane];
    keep_mask[static_cast<size_t>(blockIdx.x) * kRowMultWarpsPerTile + static_cast<size_t>(lane)] = m;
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

// Pass 1b2 (fused): compose base row_mult with per-iter class-balanced Philox bagging.
__global__ void RowMultBalancedBagBlockCountKernel(const data_size_t num_data,
                                                   const uint8_t* __restrict__ base_row_mult,
                                                   const label_t* __restrict__ labels,
                                                   const float pos_bagging_fraction,
                                                   const float neg_bagging_fraction,
                                                   const int iter,
                                                   const uint32_t seed,
                                                   uint8_t* __restrict__ effective_row_mult,
                                                   uint32_t* __restrict__ keep_mask,
                                                   data_size_t* __restrict__ block_counts) {
  __shared__ uint32_t s_masks[kRowMultWarpsPerTile];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kRowMultTile + static_cast<int64_t>(threadIdx.x);

  bool keeps[kRowMultItemsPerThread];
#pragma unroll
  for (int item = 0; item < kRowMultItemsPerThread; ++item) {
    const int64_t i64 = base + static_cast<int64_t>(item) * kRowMultThreads;
    if (i64 < num_data) {
      const uint8_t bm = (base_row_mult != nullptr) ? base_row_mult[i64] : 1u;
      uint8_t eff = 0u;
      if (bm > 0u) {
        const float frac = (labels[i64] > 0) ? pos_bagging_fraction : neg_bagging_fraction;
        // Distinct domain tag (0x42414C42u) so balanced bagging draws remain independent of
        // plain per-iteration bagging (domain 0u) even when seeds and iter coincide.
        const uint4 r = RowMultPhilox10Dev(
            make_uint4(static_cast<uint32_t>(i64), static_cast<uint32_t>(iter), 0u, 0x42414C42u),
            make_uint2(seed, 0x9E3779B9u));
        if (RowMultUniformDev(r.x) < frac) {
          eff = bm;
        }
      }
      effective_row_mult[i64] = eff;
      keeps[item] = (eff > 0u);
    } else {
      keeps[item] = false;
    }
  }
#pragma unroll
  for (int item = 0; item < kRowMultItemsPerThread; ++item) {
    const uint32_t mask = __ballot_sync(0xffffffffu, keeps[item]);
    if (lane == 0) {
      s_masks[item * kRowMultWarpsPerBlock + warp] = mask;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t m = s_masks[lane];
    keep_mask[static_cast<size_t>(blockIdx.x) * kRowMultWarpsPerTile + static_cast<size_t>(lane)] = m;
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

// Pass 1c (fused): per-iteration dynamic BalancedRUS (+ optional bagging_fraction) + count tile.
__global__ void RowMultDynamicRUSBagBlockCountKernel(const data_size_t num_data,
                                                     const uint8_t* __restrict__ base_row_mult,
                                                     const label_t* __restrict__ labels,
                                                     const int pos_is_minority,
                                                     const float p_min,
                                                     const float p_maj,
                                                     const int iter,
                                                     const uint32_t seed,
                                                     uint8_t* __restrict__ effective_row_mult,
                                                     uint32_t* __restrict__ keep_mask,
                                                     data_size_t* __restrict__ block_counts) {
  __shared__ uint32_t s_masks[kRowMultWarpsPerTile];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kRowMultTile + static_cast<int64_t>(threadIdx.x);

  bool keeps[kRowMultItemsPerThread];
#pragma unroll
  for (int item = 0; item < kRowMultItemsPerThread; ++item) {
    const int64_t i64 = base + static_cast<int64_t>(item) * kRowMultThreads;
    if (i64 < num_data) {
      const uint8_t bm = (base_row_mult != nullptr) ? base_row_mult[i64] : 1u;
      uint8_t eff = 0u;
      if (bm > 0u) {
        const int is_pos = (labels[i64] > 0.5f) ? 1 : 0;
        const float p_keep = (is_pos == pos_is_minority) ? p_min : p_maj;
        if (p_keep >= 1.0f) {
          eff = bm;
        } else {
          const uint4 r = RowMultPhilox10Dev(
              make_uint4(static_cast<uint32_t>(i64), static_cast<uint32_t>(iter), 0u, 0x52555344u),
              make_uint2(seed, 0x9E3779B9u));
          if (RowMultUniformDev(r.x) < p_keep) {
            eff = bm;
          }
        }
      }
      effective_row_mult[i64] = eff;
      keeps[item] = (eff > 0u);
    } else {
      keeps[item] = false;
    }
  }
#pragma unroll
  for (int item = 0; item < kRowMultItemsPerThread; ++item) {
    const uint32_t mask = __ballot_sync(0xffffffffu, keeps[item]);
    if (lane == 0) {
      s_masks[item * kRowMultWarpsPerBlock + warp] = mask;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t m = s_masks[lane];
    keep_mask[static_cast<size_t>(blockIdx.x) * kRowMultWarpsPerTile + static_cast<size_t>(lane)] = m;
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

// Pass 2: exclusive prefix scan over block_counts in one block.
__global__ void RowMultBlockBaseKernel(const int num_blocks,
                                       data_size_t* __restrict__ block_counts,
                                       data_size_t* __restrict__ mapped_meta) {
  constexpr int kBaseWarps = kRowMultBaseBlock / 32;
  constexpr int kBaseItems = 4;
  constexpr int kBaseStep = kRowMultBaseBlock * kBaseItems;
  __shared__ data_size_t warp_sums[2][kBaseWarps];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  data_size_t carry = 0;
  int buf = 0;
  for (int start = 0; start < num_blocks; start += kBaseStep) {
    data_size_t* cur_warp_sums = warp_sums[buf];
    const int b0 = start + static_cast<int>(threadIdx.x) * kBaseItems;
    data_size_t vals[kBaseItems];
#pragma unroll
    for (int k = 0; k < kBaseItems; ++k) {
      vals[k] = (b0 + k < num_blocks) ? block_counts[b0 + k] : 0;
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
      if (lane < kBaseWarps) cur_warp_sums[lane] = w;
    }
    __syncthreads();
    const data_size_t warp_base = warp > 0 ? cur_warp_sums[warp - 1] : 0;
    const data_size_t pass_total = cur_warp_sums[kBaseWarps - 1];
    data_size_t cur = carry + warp_base + incl - v;
#pragma unroll
    for (int k = 0; k < kBaseItems; ++k) {
      if (b0 + k < num_blocks) {
        block_counts[b0 + k] = cur;
        cur += vals[k];
      }
    }
    carry += pass_total;
    buf ^= 1;
  }
  if (threadIdx.x == 0) {
    block_counts[num_blocks] = carry;
    if (mapped_meta != nullptr) {
      mapped_meta[0] = carry;
    }
  }
}

// Pass 3: scatter rows into [active | inactive] and optionally record out_indices[0] into mapped_meta[1].
__global__ void RowMultBlockScatterKernel(const data_size_t num_data,
                                          const uint32_t* __restrict__ keep_mask,
                                          const data_size_t* __restrict__ block_bases,
                                          data_size_t* __restrict__ out_indices,
                                          data_size_t* __restrict__ mapped_meta) {
  __shared__ uint32_t s_masks[kRowMultWarpsPerTile];
  __shared__ data_size_t s_warp_bases[kRowMultWarpsPerTile];
  __shared__ data_size_t s_block_base;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;

  if (warp == 0) {
    const uint32_t m = keep_mask[static_cast<size_t>(blockIdx.x) * kRowMultWarpsPerTile + static_cast<size_t>(lane)];
    s_masks[lane] = m;
    const data_size_t c = static_cast<data_size_t>(__popc(m));
    data_size_t incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const data_size_t n = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += n;
    }
    s_warp_bases[lane] = incl - c;
    if (lane == 0) {
      s_block_base = block_bases[blockIdx.x];
    }
  }
  __syncthreads();

  const data_size_t block_base = s_block_base;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kRowMultTile + static_cast<int64_t>(threadIdx.x);

#pragma unroll
  for (int item = 0; item < kRowMultItemsPerThread; ++item) {
    const int64_t i64 = base + static_cast<int64_t>(item) * kRowMultThreads;
    if (i64 >= num_data) {
      return;
    }
    const int w = item * kRowMultWarpsPerBlock + warp;
    const uint32_t mask = s_masks[w];
    const bool keep = ((mask >> lane) & 1u) != 0u;
    const data_size_t kept_before_i =
        block_base + s_warp_bases[w] + static_cast<data_size_t>(__popc(mask & lane_mask));
    const data_size_t i = static_cast<data_size_t>(i64);
    if (keep) {
      out_indices[kept_before_i] = i;
      if (kept_before_i == 0 && mapped_meta != nullptr) {
        mapped_meta[1] = i;
      }
    } else {
      const data_size_t dropped_through_i = (i + 1) - kept_before_i;
      out_indices[num_data - dropped_through_i] = i;
    }
  }
}

__global__ void ComposeRowMultKernel(const uint8_t* __restrict__ a,
                                     const uint8_t* __restrict__ b,
                                     uint8_t* __restrict__ out,
                                     const data_size_t num_data) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= num_data) return;
  const uint32_t prod = static_cast<uint32_t>(a[i]) * static_cast<uint32_t>(b[i]);
  out[i] = static_cast<uint8_t>(prod > 255u ? 255u : prod);
}

__global__ void ApplyFoldAndBaseRowMultInPlaceKernel(uint8_t* __restrict__ row_mult,
                                                     const uint8_t* __restrict__ fold_ids,
                                                     const int holdout_fold,
                                                     const uint8_t* __restrict__ base_row_mult,
                                                     const uint8_t* __restrict__ base_exempt_fold,
                                                     const data_size_t num_data) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= num_data) return;
  const bool apply_fold = (fold_ids != nullptr && holdout_fold >= 0);
  if (apply_fold && fold_ids[i] == static_cast<uint8_t>(holdout_fold)) {
    row_mult[i] = 0u;
    return;
  }
  if (base_row_mult != nullptr) {
    uint8_t bm = base_row_mult[i];
    const bool apply_exempt = (holdout_fold >= 0 && holdout_fold < 255 && base_exempt_fold != nullptr);
    if (bm == 0u && apply_exempt && base_exempt_fold[i] == static_cast<uint8_t>(holdout_fold)) {
      bm = 1u;
    }
    const uint32_t prod = static_cast<uint32_t>(row_mult[i]) * static_cast<uint32_t>(bm);
    row_mult[i] = static_cast<uint8_t>(prod > 255u ? 255u : prod);
  }
}

__global__ void CaptureFillGradHessKernel(const uint8_t* __restrict__ row_mult,
                                          const data_size_t num_data,
                                          const data_size_t first_active,
                                          const int num_classes,
                                          const score_t* __restrict__ gradients,
                                          const score_t* __restrict__ hessians,
                                          score_t* __restrict__ fill_vals) {
  const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= num_classes) return;
  const float mf = static_cast<float>(row_mult[first_active]);
  const size_t idx = static_cast<size_t>(c) * static_cast<size_t>(num_data) + static_cast<size_t>(first_active);
  fill_vals[2 * c] = static_cast<score_t>(gradients[idx] * mf);
  fill_vals[2 * c + 1] = static_cast<score_t>(hessians[idx] * mf);
}

__global__ void ApplyRowMultToGradHessKernel(const uint8_t* __restrict__ row_mult,
                                             const data_size_t num_data,
                                             const int num_classes,
                                             const score_t* __restrict__ fill_vals,
                                             score_t* __restrict__ gradients,
                                             score_t* __restrict__ hessians) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= num_data) return;
  const uint8_t m = row_mult[i];
  if (m == 1u) {
    return;
  }
  if (m == 0u) {
    for (int c = 0; c < num_classes; ++c) {
      const size_t idx = static_cast<size_t>(c) * static_cast<size_t>(num_data) + static_cast<size_t>(i);
      gradients[idx] = fill_vals[2 * c];
      hessians[idx] = fill_vals[2 * c + 1];
    }
  } else {
    const float mf = static_cast<float>(m);
    for (int c = 0; c < num_classes; ++c) {
      const size_t idx = static_cast<size_t>(c) * static_cast<size_t>(num_data) + static_cast<size_t>(i);
      gradients[idx] = static_cast<score_t>(gradients[idx] * mf);
      hessians[idx] = static_cast<score_t>(hessians[idx] * mf);
    }
  }
}

__global__ void GenerateRowMultSubsampleKernel(uint8_t* __restrict__ out,
                                               const data_size_t num_data,
                                               const float fraction,
                                               const uint32_t seed,
                                               const uint32_t stream_id) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= num_data) return;
  // Distinct domain tag (0x53554253u, "SUBS") so Subsample draws remain independent of
  // per-iteration bagging (domain 0u) at iter == 0 even when seeds coincide.
  const uint4 r = RowMultPhilox10Dev(make_uint4(static_cast<uint32_t>(i), stream_id, 0u, 0x53554253u),
                                     make_uint2(seed, 0x9E3779B9u));
  out[i] = (RowMultUniformDev(r.x) < fraction) ? 1u : 0u;
}

__global__ void GenerateRowMultBootstrapKernel(uint8_t* __restrict__ out,
                                               const data_size_t num_data,
                                               const uint32_t seed,
                                               const uint32_t stream_id) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= num_data) return;
  out[i] = RowMultPoisson1Dev(seed, stream_id, static_cast<uint32_t>(i));
}

__global__ void GenerateRowMultFoldMaskKernel(uint8_t* __restrict__ out,
                                              const uint8_t* __restrict__ fold_ids,
                                              const data_size_t num_data,
                                              const uint8_t holdout_fold) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= num_data) return;
  out[i] = (fold_ids[i] == holdout_fold) ? 0u : 1u;
}

__global__ void GenerateRowMultBalancedRUSKernel(uint8_t* __restrict__ out,
                                                 const label_t* __restrict__ labels,
                                                 const data_size_t num_data,
                                                 const int pos_is_minority,
                                                 const float p_maj,
                                                 const uint32_t seed,
                                                 const uint32_t stream_id) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= num_data) return;
  const int is_pos = (labels[i] > 0.5f) ? 1 : 0;
  if (is_pos == pos_is_minority) {
    out[i] = 1u;
  } else {
    const uint4 r = RowMultPhilox10Dev(make_uint4(static_cast<uint32_t>(i), stream_id, 0u, 0x52555301u),
                                       make_uint2(seed, 0x9E3779B9u));
    out[i] = (RowMultUniformDev(r.x) < p_maj) ? 1u : 0u;
  }
}

__global__ void GenerateRowMultBalancedROSKernel(uint8_t* __restrict__ out,
                                                 const label_t* __restrict__ labels,
                                                 const data_size_t num_data,
                                                 const int pos_is_minority,
                                                 const uint8_t base_m,
                                                 const float frac_m,
                                                 const float extra_lambda,
                                                 const float exp_neg_lambda,
                                                 const int stochastic,
                                                 const uint32_t seed,
                                                 const uint32_t stream_id) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= num_data) return;
  const int is_pos = (labels[i] > 0.5f) ? 1 : 0;
  if (is_pos != pos_is_minority) {
    out[i] = 1u;
  } else if (stochastic != 0) {
    const uint8_t extra = RowMultPoissonLambdaDev(extra_lambda, exp_neg_lambda, seed, stream_id,
                                                  static_cast<uint32_t>(i));
    const uint32_t m = 1u + static_cast<uint32_t>(extra);
    out[i] = static_cast<uint8_t>(m > 255u ? 255u : m);
  } else {
    uint32_t m = static_cast<uint32_t>(base_m);
    if (frac_m > 0.0f) {
      const uint4 r = RowMultPhilox10Dev(make_uint4(static_cast<uint32_t>(i), stream_id, 0u, 0x524F5301u),
                                         make_uint2(seed, 0x9E3779B9u));
      if (RowMultUniformDev(r.x) < frac_m) {
        ++m;
      }
    }
    out[i] = static_cast<uint8_t>(m > 255u ? 255u : (m < 1u ? 1u : m));
  }
}

data_size_t FinishRowMultCompaction(const data_size_t num_data,
                                    const int fused_blocks,
                                    const uint32_t* keep_mask,
                                    data_size_t* block_counts,
                                    data_size_t* d_out_indices,
                                    data_size_t* pinned_meta,
                                    data_size_t* mapped_meta_device,
                                    data_size_t* out_first_active,
                                    cudaStream_t stream) {
  const bool use_mapped = (pinned_meta != nullptr && mapped_meta_device != nullptr);
  if (use_mapped) {
    pinned_meta[0] = 0;
    pinned_meta[1] = 0;
  }
  RowMultBlockBaseKernel<<<1, kRowMultBaseBlock, 0, stream>>>(
      fused_blocks, block_counts, use_mapped ? mapped_meta_device : nullptr);
  RowMultBlockScatterKernel<<<fused_blocks, kRowMultThreads, 0, stream>>>(
      num_data, keep_mask, block_counts, d_out_indices, use_mapped ? mapped_meta_device : nullptr);

  data_size_t active_cnt = 0;
  data_size_t first_active = 0;
  if (use_mapped) {
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    active_cnt = pinned_meta[0];
    first_active = (active_cnt > 0) ? pinned_meta[1] : 0;
  } else {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&active_cnt, block_counts + fused_blocks, sizeof(data_size_t),
                                         cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&first_active, d_out_indices, sizeof(data_size_t),
                                         cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    if (active_cnt <= 0) {
      first_active = 0;
    }
  }
  if (out_first_active != nullptr) {
    *out_first_active = first_active;
  }
  return active_cnt;
}

}  // namespace

data_size_t CUDACompactRowMult(const uint8_t* d_row_mult,
                               const data_size_t num_data,
                               CUDAVector<data_size_t>* scratch,
                               CUDAVector<data_size_t>* block_buffer,
                               data_size_t* d_out_indices,
                               data_size_t* pinned_meta,
                               data_size_t* mapped_meta_device,
                               data_size_t* out_first_active,
                               cudaStream_t stream) {
  if (num_data <= 0) {
    if (out_first_active != nullptr) *out_first_active = 0;
    return 0;
  }
  const int fused_blocks = CUDABlockCount(num_data, kRowMultTile);
  const size_t mask_words = static_cast<size_t>(fused_blocks) * kRowMultWarpsPerTile;
  if (scratch->Size() < mask_words) {
    scratch->ResizeDiscard(mask_words);
  }
  if (block_buffer->Size() < static_cast<size_t>(fused_blocks) + 1) {
    block_buffer->ResizeDiscard(static_cast<size_t>(fused_blocks) + 1);
  }
  uint32_t* keep_mask = reinterpret_cast<uint32_t*>(scratch->RawData());
  data_size_t* block_counts = block_buffer->RawData();

  RowMultBlockCountKernel<<<fused_blocks, kRowMultThreads, 0, stream>>>(
      num_data, d_row_mult, keep_mask, block_counts);
  return FinishRowMultCompaction(num_data, fused_blocks, keep_mask, block_counts, d_out_indices,
                                 pinned_meta, mapped_meta_device, out_first_active, stream);
}

void CUDACompactRowMultAsync(const uint8_t* d_row_mult,
                             const data_size_t num_data,
                             CUDAVector<data_size_t>* scratch,
                             CUDAVector<data_size_t>* block_buffer,
                             data_size_t* d_out_indices,
                             data_size_t* d_meta_out,
                             cudaStream_t stream) {
  CHECK_NOTNULL(d_meta_out);
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_meta_out, 0, sizeof(data_size_t) * 2, stream));
  if (num_data <= 0) {
    return;
  }
  CUDAPresizeRowMultScratch(num_data, scratch, block_buffer);
  const int fused_blocks = CUDABlockCount(num_data, kRowMultTile);
  uint32_t* keep_mask = reinterpret_cast<uint32_t*>(scratch->RawData());
  data_size_t* block_counts = block_buffer->RawData();

  RowMultBlockCountKernel<<<fused_blocks, kRowMultThreads, 0, stream>>>(
      num_data, d_row_mult, keep_mask, block_counts);
  RowMultBlockBaseKernel<<<1, kRowMultBaseBlock, 0, stream>>>(
      fused_blocks, block_counts, d_meta_out);
  RowMultBlockScatterKernel<<<fused_blocks, kRowMultThreads, 0, stream>>>(
      num_data, keep_mask, block_counts, d_out_indices, d_meta_out);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void CUDAPresizeRowMultScratch(const data_size_t num_data,
                               CUDAVector<data_size_t>* scratch,
                               CUDAVector<data_size_t>* block_buffer) {
  if (num_data <= 0) {
    return;
  }
  const int fused_blocks = CUDABlockCount(num_data, kRowMultTile);
  const size_t mask_words = static_cast<size_t>(fused_blocks) * kRowMultWarpsPerTile;
  if (scratch->Size() < mask_words) {
    scratch->ResizeDiscard(mask_words);
  }
  if (block_buffer->Size() < static_cast<size_t>(fused_blocks) + 1) {
    block_buffer->ResizeDiscard(static_cast<size_t>(fused_blocks) + 1);
  }
}

void CUDACompactRowMultWithBaggingAsync(const uint8_t* d_base_row_mult,
                                        const data_size_t num_data,
                                        const double bagging_fraction,
                                        const int iter,
                                        const int seed,
                                        uint8_t* d_effective_row_mult,
                                        CUDAVector<data_size_t>* scratch,
                                        CUDAVector<data_size_t>* block_buffer,
                                        data_size_t* d_out_indices,
                                        data_size_t* pinned_meta,
                                        data_size_t* mapped_meta_device,
                                        cudaStream_t stream) {
  CHECK_NOTNULL(pinned_meta);
  CHECK_NOTNULL(mapped_meta_device);
  pinned_meta[0] = 0;
  pinned_meta[1] = 0;
  if (num_data <= 0) {
    return;
  }
  CUDAPresizeRowMultScratch(num_data, scratch, block_buffer);
  const int fused_blocks = CUDABlockCount(num_data, kRowMultTile);
  uint32_t* keep_mask = reinterpret_cast<uint32_t*>(scratch->RawData());
  data_size_t* block_counts = block_buffer->RawData();

  RowMultBagBlockCountKernel<<<fused_blocks, kRowMultThreads, 0, stream>>>(
      num_data, d_base_row_mult, static_cast<float>(bagging_fraction), iter,
      static_cast<uint32_t>(seed), d_effective_row_mult, keep_mask, block_counts);
  RowMultBlockBaseKernel<<<1, kRowMultBaseBlock, 0, stream>>>(
      fused_blocks, block_counts, mapped_meta_device);
  RowMultBlockScatterKernel<<<fused_blocks, kRowMultThreads, 0, stream>>>(
      num_data, keep_mask, block_counts, d_out_indices, mapped_meta_device);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void CUDACompactRowMultWithDynamicRUSAsync(const uint8_t* d_base_row_mult,
                                           const label_t* d_labels,
                                           const data_size_t num_data,
                                           const bool pos_is_minority,
                                           const float p_maj,
                                           const double bagging_fraction,
                                           const int iter,
                                           const int seed,
                                           uint8_t* d_effective_row_mult,
                                           CUDAVector<data_size_t>* scratch,
                                           CUDAVector<data_size_t>* block_buffer,
                                           data_size_t* d_out_indices,
                                           data_size_t* pinned_meta,
                                           data_size_t* mapped_meta_device,
                                           cudaStream_t stream) {
  CHECK_NOTNULL(pinned_meta);
  CHECK_NOTNULL(mapped_meta_device);
  pinned_meta[0] = 0;
  pinned_meta[1] = 0;
  if (num_data <= 0) {
    return;
  }
  CUDAPresizeRowMultScratch(num_data, scratch, block_buffer);
  const int fused_blocks = CUDABlockCount(num_data, kRowMultTile);
  uint32_t* keep_mask = reinterpret_cast<uint32_t*>(scratch->RawData());
  data_size_t* block_counts = block_buffer->RawData();

  const float p_min = static_cast<float>(std::min(1.0, std::max(0.0, bagging_fraction)));
  const float eff_p_maj = static_cast<float>(std::min(1.0, std::max(0.0, static_cast<double>(p_maj) * p_min)));
  RowMultDynamicRUSBagBlockCountKernel<<<fused_blocks, kRowMultThreads, 0, stream>>>(
      num_data, d_base_row_mult, d_labels, pos_is_minority ? 1 : 0, p_min, eff_p_maj,
      iter, static_cast<uint32_t>(seed), d_effective_row_mult, keep_mask, block_counts);
  RowMultBlockBaseKernel<<<1, kRowMultBaseBlock, 0, stream>>>(
      fused_blocks, block_counts, mapped_meta_device);
  RowMultBlockScatterKernel<<<fused_blocks, kRowMultThreads, 0, stream>>>(
      num_data, keep_mask, block_counts, d_out_indices, mapped_meta_device);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

data_size_t CUDACompactRowMultWithBagging(const uint8_t* d_base_row_mult,
                                          const data_size_t num_data,
                                          const double bagging_fraction,
                                          const int iter,
                                          const int seed,
                                          uint8_t* d_effective_row_mult,
                                          CUDAVector<data_size_t>* scratch,
                                          CUDAVector<data_size_t>* block_buffer,
                                          data_size_t* d_out_indices,
                                          data_size_t* pinned_meta,
                                          data_size_t* mapped_meta_device,
                                          data_size_t* out_first_active,
                                          cudaStream_t stream) {
  if (num_data <= 0) {
    if (out_first_active != nullptr) *out_first_active = 0;
    return 0;
  }
  CUDAPresizeRowMultScratch(num_data, scratch, block_buffer);
  const int fused_blocks = CUDABlockCount(num_data, kRowMultTile);
  uint32_t* keep_mask = reinterpret_cast<uint32_t*>(scratch->RawData());
  data_size_t* block_counts = block_buffer->RawData();

  RowMultBagBlockCountKernel<<<fused_blocks, kRowMultThreads, 0, stream>>>(
      num_data, d_base_row_mult, static_cast<float>(bagging_fraction), iter,
      static_cast<uint32_t>(seed), d_effective_row_mult, keep_mask, block_counts);
  return FinishRowMultCompaction(num_data, fused_blocks, keep_mask, block_counts, d_out_indices,
                                 pinned_meta, mapped_meta_device, out_first_active, stream);
}

data_size_t CUDACompactRowMultWithBalancedBagging(const uint8_t* d_base_row_mult,
                                                  const label_t* d_labels,
                                                  const data_size_t num_data,
                                                  const double pos_bagging_fraction,
                                                  const double neg_bagging_fraction,
                                                  const int iter,
                                                  const int seed,
                                                  uint8_t* d_effective_row_mult,
                                                  CUDAVector<data_size_t>* scratch,
                                                  CUDAVector<data_size_t>* block_buffer,
                                                  data_size_t* d_out_indices,
                                                  data_size_t* pinned_meta,
                                                  data_size_t* mapped_meta_device,
                                                  data_size_t* out_first_active,
                                                  cudaStream_t stream) {
  if (num_data <= 0) {
    if (out_first_active != nullptr) *out_first_active = 0;
    return 0;
  }
  CHECK_NOTNULL(d_labels);
  CUDAPresizeRowMultScratch(num_data, scratch, block_buffer);
  const int fused_blocks = CUDABlockCount(num_data, kRowMultTile);
  uint32_t* keep_mask = reinterpret_cast<uint32_t*>(scratch->RawData());
  data_size_t* block_counts = block_buffer->RawData();

  RowMultBalancedBagBlockCountKernel<<<fused_blocks, kRowMultThreads, 0, stream>>>(
      num_data, d_base_row_mult, d_labels, static_cast<float>(pos_bagging_fraction),
      static_cast<float>(neg_bagging_fraction), iter, static_cast<uint32_t>(seed),
      d_effective_row_mult, keep_mask, block_counts);
  return FinishRowMultCompaction(num_data, fused_blocks, keep_mask, block_counts, d_out_indices,
                                 pinned_meta, mapped_meta_device, out_first_active, stream);
}

void CUDAComposeRowMult(const uint8_t* d_a,
                        const uint8_t* d_b,
                        uint8_t* d_out,
                        const data_size_t num_data,
                        cudaStream_t stream) {
  if (num_data <= 0) return;
  const int blocks = CUDABlockCount(num_data, 256);
  ComposeRowMultKernel<<<blocks, 256, 0, stream>>>(d_a, d_b, d_out, num_data);
}

void CUDAApplyFoldAndBaseRowMultInPlace(uint8_t* d_row_mult,
                                        const uint8_t* d_fold_ids,
                                        const int holdout_fold,
                                        const uint8_t* d_base_row_mult,
                                        const uint8_t* d_base_exempt_fold,
                                        const data_size_t num_data,
                                        cudaStream_t stream) {
  if (num_data <= 0) return;
  if ((d_fold_ids == nullptr || holdout_fold < 0) && d_base_row_mult == nullptr) return;
  const int blocks = CUDABlockCount(num_data, 256);
  ApplyFoldAndBaseRowMultInPlaceKernel<<<blocks, 256, 0, stream>>>(
      d_row_mult, d_fold_ids, holdout_fold, d_base_row_mult, d_base_exempt_fold, num_data);
}

void CUDAApplyRowMultToGradHess(const uint8_t* d_row_mult,
                                const data_size_t num_data,
                                const data_size_t first_active,
                                const int num_classes,
                                score_t* d_gradients,
                                score_t* d_hessians,
                                CUDAVector<score_t>* d_fill_scratch,
                                cudaStream_t stream) {
  if (num_data <= 0 || num_classes <= 0) return;
  const size_t need = static_cast<size_t>(num_classes) * 2;
  if (d_fill_scratch->Size() < need) {
    d_fill_scratch->ResizeDiscard(need);
  }
  const int c_blocks = (num_classes + 63) / 64;
  CaptureFillGradHessKernel<<<c_blocks, 64, 0, stream>>>(
      d_row_mult, num_data, first_active, num_classes, d_gradients, d_hessians,
      d_fill_scratch->RawData());
  const int blocks = CUDABlockCount(num_data, 256);
  ApplyRowMultToGradHessKernel<<<blocks, 256, 0, stream>>>(
      d_row_mult, num_data, num_classes, d_fill_scratch->RawDataReadOnly(),
      d_gradients, d_hessians);
}

void CUDAGenerateRowMultAll(uint8_t* d_out, const data_size_t num_data, cudaStream_t stream) {
  if (num_data <= 0) return;
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_out, 1, static_cast<size_t>(num_data), stream));
}

void CUDAGenerateRowMultSubsample(uint8_t* d_out, const data_size_t num_data,
                                  const float fraction, const uint32_t seed,
                                  const uint32_t stream_id, cudaStream_t stream) {
  if (num_data <= 0) return;
  const int blocks = CUDABlockCount(num_data, 256);
  GenerateRowMultSubsampleKernel<<<blocks, 256, 0, stream>>>(d_out, num_data, fraction, seed, stream_id);
}

void CUDAGenerateRowMultBootstrap(uint8_t* d_out, const data_size_t num_data,
                                  const uint32_t seed, const uint32_t stream_id,
                                  cudaStream_t stream) {
  if (num_data <= 0) return;
  const int blocks = CUDABlockCount(num_data, 256);
  GenerateRowMultBootstrapKernel<<<blocks, 256, 0, stream>>>(d_out, num_data, seed, stream_id);
}

void CUDAGenerateRowMultFoldMask(uint8_t* d_out, const uint8_t* d_fold_ids,
                                 const data_size_t num_data, const uint8_t holdout_fold,
                                 cudaStream_t stream) {
  if (num_data <= 0) return;
  const int blocks = CUDABlockCount(num_data, 256);
  GenerateRowMultFoldMaskKernel<<<blocks, 256, 0, stream>>>(d_out, d_fold_ids, num_data, holdout_fold);
}

void CUDAGenerateRowMultBalancedRUS(uint8_t* d_out, const label_t* d_labels,
                                    const data_size_t num_data, const bool pos_is_minority,
                                    const float p_maj, const uint32_t seed,
                                    const uint32_t stream_id, cudaStream_t stream) {
  if (num_data <= 0) return;
  const int blocks = CUDABlockCount(num_data, 256);
  GenerateRowMultBalancedRUSKernel<<<blocks, 256, 0, stream>>>(
      d_out, d_labels, num_data, pos_is_minority ? 1 : 0, p_maj, seed, stream_id);
}

void CUDAGenerateRowMultBalancedROS(uint8_t* d_out, const label_t* d_labels,
                                    const data_size_t num_data, const bool pos_is_minority,
                                    const double target_mult, const bool stochastic,
                                    const uint32_t seed, const uint32_t stream_id,
                                    cudaStream_t stream) {
  if (num_data <= 0) return;
  const double clamped = std::min(255.0, std::max(1.0, target_mult));
  const uint8_t base_m = static_cast<uint8_t>(std::floor(clamped));
  const float frac_m = static_cast<float>(clamped - static_cast<double>(base_m));
  const float extra_lambda = static_cast<float>(std::max(0.0, clamped - 1.0));
  const float exp_neg_lambda = static_cast<float>(std::exp(-static_cast<double>(extra_lambda)));
  const int blocks = CUDABlockCount(num_data, 256);
  GenerateRowMultBalancedROSKernel<<<blocks, 256, 0, stream>>>(
      d_out, d_labels, num_data, pos_is_minority ? 1 : 0, base_m, frac_m, extra_lambda,
      exp_neg_lambda, stochastic ? 1 : 0, seed, stream_id);
}

}  // namespace Falcata

#endif  // USE_CUDA
