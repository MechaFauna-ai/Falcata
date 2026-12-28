/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_era_tree.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/falcata_plan.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "../vector_leaf_reg.hpp"

namespace Falcata {

namespace {

constexpr int kEraBlockSize = 256;
constexpr size_t kEraMaxHistBytes = static_cast<size_t>(1024) * 1024 * 1024;        // 1 GiB cap for subtraction pool
constexpr size_t kEraMaxSingleSlotBytes = static_cast<size_t>(2048) * 1024 * 1024;  // 2 GiB cap for single-slot fallback

__device__ __forceinline__ uint32_t EraLoadBin(const EraFeatureDesc& d, const data_size_t data_idx) {
  const uint8_t* col_ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(d.col_ptr_addr));
  uint32_t bin = 0;
  if (d.bit_type == 8u) {
    bin = static_cast<uint32_t>(__ldg(col_ptr + data_idx));
  } else if (d.bit_type == kBit1ColumnBitType) {
    const uint8_t packed = __ldg(col_ptr + (data_idx >> 3));
    bin = static_cast<uint32_t>((packed >> (data_idx & 7)) & 0x1u);
  } else if (d.bit_type == kBit2ColumnBitType) {
    const uint8_t packed = __ldg(col_ptr + (data_idx >> 2));
    bin = static_cast<uint32_t>((packed >> ((data_idx & 3) << 1)) & 0x3u);
  } else if (d.bit_type == kNibbleColumnBitType) {
    const uint8_t packed = __ldg(col_ptr + (data_idx >> 1));
    bin = static_cast<uint32_t>((packed >> ((data_idx & 1) << 2)) & 0xfu);
  } else if (d.bit_type == kSparse8ColumnBitType ||
             d.bit_type == kSparse16ColumnBitType ||
             d.bit_type == kSparse32ColumnBitType) {
    bin = ReadCUDASparseColumnBinByType(col_ptr, static_cast<uint8_t>(d.bit_type), data_idx);
  } else if (d.bit_type == 4u) {
    const size_t byte_idx = static_cast<size_t>(data_idx) * static_cast<size_t>(d.col_stride);
    bin = static_cast<uint32_t>((__ldg(col_ptr + byte_idx) >> d.col_shift) & 0xfu);
  } else if (d.bit_type == kStrided8ColumnBitType) {
    const size_t byte_idx = static_cast<size_t>(data_idx) * static_cast<size_t>(d.col_stride);
    bin = static_cast<uint32_t>(__ldg(col_ptr + byte_idx));
  } else if (d.bit_type == 16u) {
    bin = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(col_ptr) + data_idx));
  } else {
    bin = __ldg(reinterpret_cast<const uint32_t*>(col_ptr) + data_idx);
  }
  bin = (bin >= d.min_bin && bin <= d.max_bin) ? (bin + d.delta) : d.most_freq_bin;
  if (bin >= static_cast<uint32_t>(d.num_bin)) {
    bin = d.most_freq_bin < static_cast<uint32_t>(d.num_bin) ? d.most_freq_bin : 0u;
  }
  return bin;
}

__device__ __forceinline__ bool EraBinGoesLeft(const uint32_t bin,
                                               const EraFeatureDesc& d,
                                               const uint32_t threshold_bin,
                                               const int8_t default_left) {
  if (d.missing_type != 0u && bin == d.missing_bin) {
    return default_left != 0;
  }
  return bin <= threshold_bin;
}

__global__ void EraMapBucketsKernel(const data_size_t* __restrict__ raw_eras,
                                    const data_size_t num_data,
                                    const int num_eras,
                                    const int num_buckets,
                                    uint16_t* __restrict__ out_buckets) {
  const data_size_t row = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row < num_data) {
    out_buckets[row] = static_cast<uint16_t>(EraToBucket(raw_eras[row], num_eras, num_buckets));
  }
}

__device__ __forceinline__ void EraUnpackGH(const uint32_t packed, int32_t* qg, int32_t* qh) {
  *qh = static_cast<int32_t>(static_cast<int16_t>(packed & 0xffffu));
  *qg = static_cast<int32_t>(static_cast<int16_t>(packed >> 16));
}

__device__ __forceinline__ void EraAtomicAddInt64(int64_t* addr, const int64_t val) {
  static_assert(sizeof(unsigned long long) == sizeof(int64_t), "64-bit ULL required");  // NOLINT(runtime/int)
  atomicAdd(reinterpret_cast<unsigned long long*>(addr),  // NOLINT(runtime/int)
            static_cast<unsigned long long>(val));  // NOLINT(runtime/int)
}

inline int EraComputeFixedExp(double absmax, int64_t num_rows) {
  if (!(absmax > 0.0) || !std::isfinite(absmax)) {
    return 0;
  }
  int e = 0;
  std::frexp(absmax, &e);
  int lg_n = 1;
  int64_t cap = 2;
  while (cap < num_rows && lg_n < 40) {
    cap <<= 1;
    ++lg_n;
  }
  return 61 - e - lg_n;
}

__global__ void EraInitRootQuantKernel(const data_size_t* __restrict__ used_indices,
                                       const data_size_t num_used,
                                       const uint32_t* __restrict__ packed_gh,
                                       data_size_t* __restrict__ out_indices,
                                       int64_t* __restrict__ out_root_igh) {
  __shared__ int64_t s_ig[kEraBlockSize];
  __shared__ int64_t s_ih[kEraBlockSize];
  int64_t lg = 0;
  int64_t lh = 0;
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<size_t>(num_used);
       i += stride) {
    const data_size_t row = (used_indices != nullptr) ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
    out_indices[i] = row;
    int32_t qg = 0;
    int32_t qh = 0;
    EraUnpackGH(__ldg(packed_gh + row), &qg, &qh);
    lg += static_cast<int64_t>(qg);
    lh += static_cast<int64_t>(qh);
  }
  s_ig[threadIdx.x] = lg;
  s_ih[threadIdx.x] = lh;
  __syncthreads();
  for (int off = kEraBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      s_ig[threadIdx.x] += s_ig[threadIdx.x + off];
      s_ih[threadIdx.x] += s_ih[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    EraAtomicAddInt64(out_root_igh, s_ig[0]);
    EraAtomicAddInt64(out_root_igh + 1, s_ih[0]);
  }
}

__global__ void EraInitRootScanDetKernel(const data_size_t* __restrict__ used_indices,
                                         const data_size_t num_used,
                                         const score_t* __restrict__ gradients,
                                         const score_t* __restrict__ hessians,
                                         const bool is_constant_hessian,
                                         data_size_t* __restrict__ out_indices,
                                         double* __restrict__ block_stats,
                                         int32_t* __restrict__ block_nonfin) {
  __shared__ double s_g[kEraBlockSize];
  __shared__ double s_h[kEraBlockSize];
  __shared__ double s_ag[kEraBlockSize];
  __shared__ double s_ah[kEraBlockSize];
  __shared__ int32_t s_nf[kEraBlockSize];

  double lg = 0.0;
  double lh = 0.0;
  double mag = 0.0;
  double mah = 0.0;
  int32_t nf = 0;
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<size_t>(num_used);
       i += stride) {
    const data_size_t row = (used_indices != nullptr) ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
    out_indices[i] = row;
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = is_constant_hessian ? 1.0 : static_cast<double>(__ldg(hessians + row));
    if (!isfinite(g) || !isfinite(h)) {
      nf = 1;
    } else {
      const double ag = fabs(g);
      const double ah = fabs(h);
      if (ag > mag) mag = ag;
      if (ah > mah) mah = ah;
    }
    lg += g;
    lh += h;
  }
  s_g[threadIdx.x] = lg;
  s_h[threadIdx.x] = lh;
  s_ag[threadIdx.x] = mag;
  s_ah[threadIdx.x] = mah;
  s_nf[threadIdx.x] = nf;
  __syncthreads();
  for (int off = kEraBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      s_g[threadIdx.x] += s_g[threadIdx.x + off];
      s_h[threadIdx.x] += s_h[threadIdx.x + off];
      if (s_ag[threadIdx.x + off] > s_ag[threadIdx.x]) s_ag[threadIdx.x] = s_ag[threadIdx.x + off];
      if (s_ah[threadIdx.x + off] > s_ah[threadIdx.x]) s_ah[threadIdx.x] = s_ah[threadIdx.x + off];
      s_nf[threadIdx.x] |= s_nf[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const size_t base = static_cast<size_t>(blockIdx.x) * 4u;
    block_stats[base + 0] = s_g[0];
    block_stats[base + 1] = s_h[0];
    block_stats[base + 2] = s_ag[0];
    block_stats[base + 3] = s_ah[0];
    block_nonfin[blockIdx.x] = s_nf[0];
  }
}

__global__ void EraReduceRootDetKernel(const int num_blocks,
                                       const double* __restrict__ block_stats,
                                       const int32_t* __restrict__ block_nonfin,
                                       double* __restrict__ out_root_gh,
                                       double* __restrict__ out_root_absmax,
                                       int32_t* __restrict__ out_root_nonfin) {
  __shared__ double s_g[kEraBlockSize];
  __shared__ double s_h[kEraBlockSize];
  __shared__ double s_ag[kEraBlockSize];
  __shared__ double s_ah[kEraBlockSize];
  __shared__ int32_t s_nf[kEraBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  double sg = 0.0;
  double sh = 0.0;
  double mag = 0.0;
  double mah = 0.0;
  int32_t nf = 0;
  for (int b = tid; b < num_blocks; b += kEraBlockSize) {
    const size_t base = static_cast<size_t>(b) * 4u;
    sg += block_stats[base + 0];
    sh += block_stats[base + 1];
    if (block_stats[base + 2] > mag) mag = block_stats[base + 2];
    if (block_stats[base + 3] > mah) mah = block_stats[base + 3];
    nf |= block_nonfin[b];
  }
  s_g[tid] = sg;
  s_h[tid] = sh;
  s_ag[tid] = mag;
  s_ah[tid] = mah;
  s_nf[tid] = nf;
  __syncthreads();
  for (int off = kEraBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_g[tid] += s_g[tid + off];
      s_h[tid] += s_h[tid + off];
      if (s_ag[tid + off] > s_ag[tid]) s_ag[tid] = s_ag[tid + off];
      if (s_ah[tid + off] > s_ah[tid]) s_ah[tid] = s_ah[tid + off];
      s_nf[tid] |= s_nf[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_root_gh[0] = s_g[0];
    out_root_gh[1] = s_h[0];
    out_root_absmax[0] = s_ag[0];
    out_root_absmax[1] = s_ah[0];
    out_root_nonfin[0] = s_nf[0];
  }
}

__global__ void EraInitRootIndicesAndSumKernel(const data_size_t* __restrict__ used_indices,
                                               const data_size_t num_used,
                                               const score_t* __restrict__ gradients,
                                               const score_t* __restrict__ hessians,
                                               const bool is_constant_hessian,
                                               data_size_t* __restrict__ out_indices,
                                               double* __restrict__ out_root_gh) {
  __shared__ double s_g[WARPSIZE];
  __shared__ double s_h[WARPSIZE];
  double lg = 0.0;
  double lh = 0.0;
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<size_t>(num_used);
       i += stride) {
    const data_size_t row = (used_indices != nullptr) ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
    out_indices[i] = row;
    lg += static_cast<double>(__ldg(gradients + row));
    lh += is_constant_hessian ? 1.0 : static_cast<double>(__ldg(hessians + row));
  }
  const double bg = ShuffleReduceSum<double>(lg, s_g, blockDim.x);
  const double bh = ShuffleReduceSum<double>(lh, s_h, blockDim.x);
  if (threadIdx.x == 0) {
    atomicAdd(out_root_gh, bg);
    atomicAdd(out_root_gh + 1, bh);
  }
}

// One (row_block, active_feature) CTA per block. Each row updates ONLY its own era bucket,
// so total atomic traffic is identical to standard pooled histogram construction (zero E-fold blowup).
template <bool CONST_HESS>
__global__ void EraBuildHistKernel(const data_size_t* __restrict__ indices,
                                   const data_size_t leaf_begin,
                                   const data_size_t leaf_count,
                                   const score_t* __restrict__ gradients,
                                   const score_t* __restrict__ hessians,
                                   const uint16_t* __restrict__ era_buckets,
                                   const EraFeatureDesc* __restrict__ feat_descs,
                                   const int num_active_feats,
                                   const int num_buckets,
                                   const size_t slot_base,
                                   double* __restrict__ hist_g,
                                   double* __restrict__ hist_h,
                                   uint32_t* __restrict__ hist_c) {
  for (int feat_slot = static_cast<int>(blockIdx.y); feat_slot < num_active_feats;
       feat_slot += static_cast<int>(gridDim.y)) {
    const EraFeatureDesc desc = feat_descs[feat_slot];
    const size_t feat_base = slot_base + static_cast<size_t>(desc.hist_bin_offset) * static_cast<size_t>(num_buckets);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<size_t>(leaf_count);
         i += stride) {
      const data_size_t row = __ldg(indices + leaf_begin + i);
      const uint32_t bin = EraLoadBin(desc, row);
      const uint32_t era = static_cast<uint32_t>(__ldg(era_buckets + row));
      const size_t cell = feat_base + static_cast<size_t>(bin) * static_cast<size_t>(num_buckets) + era;
      const double g = static_cast<double>(__ldg(gradients + row));
      const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
      atomicAdd(hist_g + cell, g);
      atomicAdd(hist_h + cell, h);
      atomicAdd(hist_c + cell, 1u);
    }
  }
}

// Quantized int64 per-era histogram build: bit-deterministic and exact under subtraction.
__global__ void EraBuildHistQuantKernel(const data_size_t* __restrict__ indices,
                                        const data_size_t leaf_begin,
                                        const data_size_t leaf_count,
                                        const uint32_t* __restrict__ packed_gh,
                                        const uint16_t* __restrict__ era_buckets,
                                        const EraFeatureDesc* __restrict__ feat_descs,
                                        const int num_active_feats,
                                        const int num_buckets,
                                        const size_t slot_base,
                                        int64_t* __restrict__ hist_ig,
                                        int64_t* __restrict__ hist_ih,
                                        uint32_t* __restrict__ hist_c) {
  for (int feat_slot = static_cast<int>(blockIdx.y); feat_slot < num_active_feats;
       feat_slot += static_cast<int>(gridDim.y)) {
    const EraFeatureDesc desc = feat_descs[feat_slot];
    const size_t feat_base = slot_base + static_cast<size_t>(desc.hist_bin_offset) * static_cast<size_t>(num_buckets);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<size_t>(leaf_count);
         i += stride) {
      const data_size_t row = __ldg(indices + leaf_begin + i);
      const uint32_t bin = EraLoadBin(desc, row);
      const uint32_t era = static_cast<uint32_t>(__ldg(era_buckets + row));
      const size_t cell = feat_base + static_cast<size_t>(bin) * static_cast<size_t>(num_buckets) + era;
      int32_t qg = 0;
      int32_t qh = 0;
      EraUnpackGH(__ldg(packed_gh + row), &qg, &qh);
      EraAtomicAddInt64(hist_ig + cell, static_cast<int64_t>(qg));
      EraAtomicAddInt64(hist_ih + cell, static_cast<int64_t>(qh));
      atomicAdd(hist_c + cell, 1u);
    }
  }
}

// Non-quantized deterministic fixed-point int64 per-era histogram build (zero FP atomics).
template <bool CONST_HESS>
__global__ void EraBuildHistFixedKernel(const data_size_t* __restrict__ indices,
                                        const data_size_t leaf_begin,
                                        const data_size_t leaf_count,
                                        const score_t* __restrict__ gradients,
                                        const score_t* __restrict__ hessians,
                                        const int exp_g,
                                        const int exp_h,
                                        const bool g_nonzero,
                                        const bool h_nonzero,
                                        const uint16_t* __restrict__ era_buckets,
                                        const EraFeatureDesc* __restrict__ feat_descs,
                                        const int num_active_feats,
                                        const int num_buckets,
                                        const size_t slot_base,
                                        int64_t* __restrict__ hist_ig,
                                        int64_t* __restrict__ hist_ih,
                                        uint32_t* __restrict__ hist_c) {
  for (int feat_slot = static_cast<int>(blockIdx.y); feat_slot < num_active_feats;
       feat_slot += static_cast<int>(gridDim.y)) {
    const EraFeatureDesc desc = feat_descs[feat_slot];
    const size_t feat_base = slot_base + static_cast<size_t>(desc.hist_bin_offset) * static_cast<size_t>(num_buckets);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<size_t>(leaf_count);
         i += stride) {
      const data_size_t row = __ldg(indices + leaf_begin + i);
      const uint32_t bin = EraLoadBin(desc, row);
      const uint32_t era = static_cast<uint32_t>(__ldg(era_buckets + row));
      const size_t cell = feat_base + static_cast<size_t>(bin) * static_cast<size_t>(num_buckets) + era;
      const double g = static_cast<double>(__ldg(gradients + row));
      const int64_t ig = g_nonzero ? static_cast<int64_t>(llrint(ldexp(g, exp_g))) : 0LL;
      const int64_t ih = CONST_HESS
                             ? 1LL
                             : (h_nonzero ? static_cast<int64_t>(llrint(ldexp(static_cast<double>(__ldg(hessians + row)), exp_h)))
                                          : 0LL);
      EraAtomicAddInt64(hist_ig + cell, ig);
      EraAtomicAddInt64(hist_ih + cell, ih);
      atomicAdd(hist_c + cell, 1u);
    }
  }
}

__global__ void EraSubtractHistIntKernel(const size_t parent_base,
                                         const size_t smaller_base,
                                         const size_t num_cells,
                                         int64_t* __restrict__ hist_ig,
                                         int64_t* __restrict__ hist_ih,
                                         uint32_t* __restrict__ hist_c) {
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_cells;
       idx += stride) {
    const uint32_t rem_c = hist_c[parent_base + idx] - hist_c[smaller_base + idx];
    hist_c[parent_base + idx] = rem_c;
    if (rem_c == 0u) {
      hist_ig[parent_base + idx] = 0LL;
      hist_ih[parent_base + idx] = 0LL;
    } else {
      hist_ig[parent_base + idx] -= hist_ig[smaller_base + idx];
      hist_ih[parent_base + idx] -= hist_ih[smaller_base + idx];
    }
  }
}

__device__ __forceinline__ int64_t EraBlockSumInt64(int64_t val, int64_t* s_buf, int64_t* s_bcast) {
  const int tid = static_cast<int>(threadIdx.x);
  s_buf[tid] = val;
  __syncthreads();
  for (int off = static_cast<int>(blockDim.x) >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_buf[tid] += s_buf[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    *s_bcast = s_buf[0];
  }
  __syncthreads();
  return *s_bcast;
}

template <bool CONST_HESS>
__global__ void EraRenewLeafExactSumsKernel(const data_size_t* __restrict__ data_indices,
                                            const data_size_t* __restrict__ leaf_starts,
                                            const data_size_t* __restrict__ leaf_counts,
                                            const score_t* __restrict__ gradients,
                                            const score_t* __restrict__ hessians,
                                            double* __restrict__ out_leaf_gh,
                                            int32_t* __restrict__ out_leaf_cnts) {
  __shared__ double s_g[kEraBlockSize];
  __shared__ double s_h[kEraBlockSize];
  const int leaf = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const data_size_t beg = leaf_starts[leaf];
  const data_size_t cnt = leaf_counts[leaf];
  double lg = 0.0;
  double lh = 0.0;
  for (data_size_t i = tid; i < cnt; i += kEraBlockSize) {
    const data_size_t row = __ldg(data_indices + beg + i);
    lg += static_cast<double>(__ldg(gradients + row));
    lh += CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
  }
  s_g[tid] = lg;
  s_h[tid] = lh;
  __syncthreads();
  for (int off = kEraBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_g[tid] += s_g[tid + off];
      s_h[tid] += s_h[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_leaf_gh[2 * leaf] = s_g[0];
    out_leaf_gh[2 * leaf + 1] = s_h[0];
    out_leaf_cnts[leaf] = static_cast<int32_t>(cnt);
  }
}

__global__ void EraFinalizeRenewLeafOutputsKernel(const int num_leaves,
                                                  const double* __restrict__ leaf_gh,
                                                  const int32_t* __restrict__ leaf_cnts,
                                                  const double* __restrict__ leaf_cmin,
                                                  const double* __restrict__ leaf_cmax,
                                                  const bool clamp_mono,
                                                  const double l1,
                                                  const double l2,
                                                  const double max_delta,
                                                  double* __restrict__ out_leaf_values) {
  const int l = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (l >= num_leaves) return;
  const data_size_t cnt = static_cast<data_size_t>(leaf_cnts[l]);
  if (cnt <= 0) {
    out_leaf_values[l] = 0.0;
    return;
  }
  double out = EraLeafOutput(leaf_gh[2 * l], leaf_gh[2 * l + 1], cnt, 0.0, l1, l2, max_delta, 0.0);
  if (clamp_mono) {
    out = fmin(fmax(out, leaf_cmin[l]), leaf_cmax[l]);
  }
  out_leaf_values[l] = out;
}

__global__ void EraSubtractHistKernel(const size_t parent_base,
                                      const size_t smaller_base,
                                      const size_t num_cells,
                                      double* __restrict__ hist_g,
                                      double* __restrict__ hist_h,
                                      uint32_t* __restrict__ hist_c) {
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_cells;
       idx += stride) {
    const uint32_t rem_c = hist_c[parent_base + idx] - hist_c[smaller_base + idx];
    hist_c[parent_base + idx] = rem_c;
    if (rem_c == 0u) {
      hist_g[parent_base + idx] = 0.0;
      hist_h[parent_base + idx] = 0.0;
    } else {
      hist_g[parent_base + idx] -= hist_g[smaller_base + idx];
      hist_h[parent_base + idx] -= hist_h[smaller_base + idx];
    }
  }
}

__device__ __forceinline__ double EraBlockSumDouble(double val, double* s_buf, double* s_bcast) {
  const double res = ShuffleReduceSum<double>(val, s_buf, blockDim.x);
  if (threadIdx.x == 0) {
    *s_bcast = res;
  }
  __syncthreads();
  return *s_bcast;
}

__device__ __forceinline__ double EraBlockMaxDouble(double val, double* s_buf, double* s_bcast) {
  const double res = ShuffleReduceMax<double>(val, s_buf, blockDim.x);
  if (threadIdx.x == 0) {
    *s_bcast = res;
  }
  __syncthreads();
  return *s_bcast;
}

__device__ __forceinline__ int EraBlockSumInt(int val, int* s_buf, int* s_bcast) {
  const int res = ShuffleReduceSum<int>(val, s_buf, blockDim.x);
  if (threadIdx.x == 0) {
    *s_bcast = res;
  }
  __syncthreads();
  return *s_bcast;
}

// Primary and secondary score of a split from its per-era gains (EraSplitScores on the host). Every thread of the block
// calls it, with its era's gain and the block-uniform statistics; false rejects the split.
__device__ __forceinline__ bool EraBlockScores(const EraSplitMode mode, const double beta, const double dir_power,
                                               const bool era_act, const double egain_norm, const int act_cnt,
                                               const double sum_gnorm, const double node_h, const double pool_gain,
                                               const double agreement, double* s_buf, double* s_bcast,
                                               double* primary_score, double* secondary_score) {
  const double mean_gnorm = sum_gnorm / static_cast<double>(act_cnt);
  const double mean_era_gain = mean_gnorm * node_h;
  if (mode == EraSplitMode::kMean) {
    *primary_score = mean_era_gain;
    *secondary_score = pool_gain;
    return true;
  }
  if (mode == EraSplitMode::kBoltzmann) {
    if (mean_gnorm > 0.0) {
      const double u = era_act ? (beta * (egain_norm / mean_gnorm)) : -INFINITY;
      const double max_u = EraBlockMaxDouble(u, s_buf, s_bcast);
      const double w = era_act ? exp(u - max_u) : 0.0;
      const double sum_w = EraBlockSumDouble(w, s_buf, s_bcast);
      const double sum_wg = EraBlockSumDouble(w * egain_norm, s_buf, s_bcast);
      *primary_score = (sum_w > 0.0) ? ((sum_wg / sum_w) * node_h) : mean_era_gain;
    } else {
      *primary_score = 0.0;
    }
    *secondary_score = pool_gain;
    return true;
  }
  // Directional / Directional-Gain
  if (!(agreement > 0.0)) {
    return false;
  }
  if (mode == EraSplitMode::kDirectional) {
    *primary_score = agreement;
    *secondary_score = mean_era_gain;
  } else {
    *primary_score = mean_era_gain * pow(agreement, dir_power);
    *secondary_score = agreement;
  }
  return true;
}

// 1 CTA per candidate feature; threads cover era buckets e = 0 .. E-1 and sweep
// bins b = 0 .. B-1 in registers with 100% coalesced reads and zero shared-memory
// dependence on B or E.
template <bool USE_INT_HIST>
__global__ void EraFindBestSplitKernel(const EraFeatureDesc* __restrict__ feat_descs,
                                       const int* __restrict__ eval_feat_slots,
                                       const int num_eval_feats,
                                       const size_t slot_base,
                                       const int num_buckets,
                                       const double* __restrict__ hist_g,
                                       const double* __restrict__ hist_h,
                                       const int64_t* __restrict__ hist_ig,
                                       const int64_t* __restrict__ hist_ih,
                                       const double g_scale,
                                       const double h_scale,
                                       const uint32_t* __restrict__ hist_c,
                                       const double parent_out,
                                       const double leaf_constraint_min,
                                       const double leaf_constraint_max,
                                       const bool has_monotone_bounds,
                                       const int mode_int,
                                       const double beta,
                                       const double dir_power,
                                       const int min_eras,
                                       const data_size_t min_data_in_leaf,
                                       const double min_sum_hessian_in_leaf,
                                       const double l1,
                                       const double l2,
                                       const double max_delta_step,
                                       const double path_smooth,
                                       const double min_gain_to_split,
                                       EraSplitCandidate* __restrict__ out_cands) {
  __shared__ double s_d[WARPSIZE];
  __shared__ int s_i[WARPSIZE];
  __shared__ int64_t s_i64[kEraBlockSize];
  __shared__ double s_bd;
  __shared__ int s_bi;
  __shared__ int64_t s_bi64;

  const int eval_idx = static_cast<int>(blockIdx.x);
  if (eval_idx >= num_eval_feats) {
    return;
  }
  const int feat_slot = eval_feat_slots[eval_idx];
  const EraFeatureDesc desc = feat_descs[feat_slot];
  const int tid = static_cast<int>(threadIdx.x);
  const bool in_era = (tid < num_buckets);
  const int B = desc.num_bin;

  EraSplitCandidate best;
  if (B < 2) {
    if (tid == 0) {
      out_cands[eval_idx] = best;
    }
    return;
  }

  const size_t feat_base = slot_base + static_cast<size_t>(desc.hist_bin_offset) * static_cast<size_t>(num_buckets);

  // Pass 0: per-era totals in registers (coalesced across adjacent era threads).
  double tot_g = 0.0;
  double tot_h = 0.0;
  int64_t tot_ig = 0LL;
  int64_t tot_ih = 0LL;
  data_size_t tot_c = 0;
  if (in_era) {
    for (int b = 0; b < B; ++b) {
      const size_t cell = feat_base + static_cast<size_t>(b) * static_cast<size_t>(num_buckets) +
                          static_cast<size_t>(tid);
      if constexpr (USE_INT_HIST) {
        tot_ig += hist_ig[cell];
        tot_ih += hist_ih[cell];
      } else {
        tot_g += hist_g[cell];
        tot_h += hist_h[cell];
      }
      tot_c += static_cast<data_size_t>(hist_c[cell]);
    }
    if constexpr (USE_INT_HIST) {
      tot_g = static_cast<double>(tot_ig) * g_scale;
      tot_h = static_cast<double>(tot_ih) * h_scale;
    }
  }

  int64_t node_ig = 0LL;
  int64_t node_ih = 0LL;
  double node_g = 0.0;
  double node_h = 0.0;
  if constexpr (USE_INT_HIST) {
    node_ig = EraBlockSumInt64(tot_ig, s_i64, &s_bi64);
    node_ih = EraBlockSumInt64(tot_ih, s_i64, &s_bi64);
    node_g = static_cast<double>(node_ig) * g_scale;
    node_h = static_cast<double>(node_ih) * h_scale;
  } else {
    node_g = EraBlockSumDouble(tot_g, s_d, &s_bd);
    node_h = EraBlockSumDouble(tot_h, s_d, &s_bd);
  }
  const data_size_t node_c = static_cast<data_size_t>(EraBlockSumInt(static_cast<int>(tot_c), s_i, &s_bi));
  const double node_gain = (node_c > 0) ? EraLeafGainGivenOutput(node_g, node_h, l1, l2, parent_out) : 0.0;
  const double era_parent_gain =
      in_era ? EraLeafGain(tot_g, tot_h, tot_c, parent_out, l1, l2, max_delta_step, path_smooth) : 0.0;

  const EraSplitMode mode = static_cast<EraSplitMode>(mode_int);
  const int num_sweeps = (desc.missing_type == 0u) ? 1 : 2;
  const int skip_bin = (desc.missing_type == 0u) ? -1 : static_cast<int>(desc.missing_bin);
  // Evaluate up to B - 2 for all missing types (including NaN: default_left==0 at b==B-2
  // splits all observed bins [0..B-2] left vs NaN-only bin B-1 right).
  const int last_bin = B - 2;

  if (last_bin < 0 || node_c < 2 * min_data_in_leaf) {
    if (tid == 0) {
      out_cands[eval_idx] = best;
    }
    return;
  }

  for (int sweep = 0; sweep < num_sweeps; ++sweep) {
    const int8_t default_left = (sweep == 0) ? 1 : 0;
    double lg = 0.0;
    double lh = 0.0;
    int64_t l_ig = 0LL;
    int64_t l_ih = 0LL;
    data_size_t lc = 0;
    if (in_era && default_left != 0 && skip_bin >= 0 && skip_bin < B) {
      const size_t cell = feat_base + static_cast<size_t>(skip_bin) * static_cast<size_t>(num_buckets) +
                          static_cast<size_t>(tid);
      if constexpr (USE_INT_HIST) {
        l_ig = hist_ig[cell];
        l_ih = hist_ih[cell];
      } else {
        lg = hist_g[cell];
        lh = hist_h[cell];
      }
      lc = static_cast<data_size_t>(hist_c[cell]);
    }

    for (int b = 0; b <= last_bin; ++b) {
      if (in_era && b != skip_bin) {
        const size_t cell = feat_base + static_cast<size_t>(b) * static_cast<size_t>(num_buckets) +
                            static_cast<size_t>(tid);
        if constexpr (USE_INT_HIST) {
          l_ig += hist_ig[cell];
          l_ih += hist_ih[cell];
        } else {
          lg += hist_g[cell];
          lh += hist_h[cell];
        }
        lc += static_cast<data_size_t>(hist_c[cell]);
      }

      double rg = 0.0;
      double rh = 0.0;
      if constexpr (USE_INT_HIST) {
        lg = static_cast<double>(l_ig) * g_scale;
        lh = static_cast<double>(l_ih) * h_scale;
        rg = static_cast<double>(tot_ig - l_ig) * g_scale;
        rh = static_cast<double>(tot_ih - l_ih) * h_scale;
      } else {
        rg = tot_g - lg;
        rh = tot_h - lh;
      }
      const data_size_t rc = tot_c - lc;

      // Pooled stats (uniform across every thread in the CTA).
      double pool_lg = 0.0;
      double pool_lh = 0.0;
      double pool_rg = 0.0;
      double pool_rh = 0.0;
      if constexpr (USE_INT_HIST) {
        const int64_t pool_l_ig = EraBlockSumInt64(l_ig, s_i64, &s_bi64);
        const int64_t pool_l_ih = EraBlockSumInt64(l_ih, s_i64, &s_bi64);
        pool_lg = static_cast<double>(pool_l_ig) * g_scale;
        pool_lh = static_cast<double>(pool_l_ih) * h_scale;
        pool_rg = static_cast<double>(node_ig - pool_l_ig) * g_scale;
        pool_rh = static_cast<double>(node_ih - pool_l_ih) * h_scale;
      } else {
        pool_lg = EraBlockSumDouble(lg, s_d, &s_bd);
        pool_lh = EraBlockSumDouble(lh, s_d, &s_bd);
        pool_rg = node_g - pool_lg;
        pool_rh = node_h - pool_lh;
      }
      const data_size_t pool_lc = static_cast<data_size_t>(EraBlockSumInt(static_cast<int>(lc), s_i, &s_bi));
      const data_size_t pool_rc = node_c - pool_lc;

      bool pool_ok = (pool_lc >= min_data_in_leaf && pool_rc >= min_data_in_leaf &&
                      pool_lh >= min_sum_hessian_in_leaf && pool_rh >= min_sum_hessian_in_leaf);
      double lout = 0.0;
      double rout = 0.0;
      double pool_gain = -INFINITY;
      if (pool_ok) {
        lout = EraLeafOutput(pool_lg, pool_lh, pool_lc, parent_out, l1, l2, max_delta_step, path_smooth);
        rout = EraLeafOutput(pool_rg, pool_rh, pool_rc, parent_out, l1, l2, max_delta_step, path_smooth);
        if (has_monotone_bounds) {
          lout = fmin(fmax(lout, leaf_constraint_min), leaf_constraint_max);
          rout = fmin(fmax(rout, leaf_constraint_min), leaf_constraint_max);
        }
        if ((desc.monotone > 0 && lout > rout) || (desc.monotone < 0 && lout < rout)) {
          pool_ok = false;
        } else {
          const double lgain = has_monotone_bounds
                                   ? EraLeafGainGivenOutput(pool_lg, pool_lh, l1, l2, lout)
                                   : EraLeafGain(pool_lg, pool_lh, pool_lc, parent_out, l1, l2, max_delta_step, path_smooth);
          const double rgain = has_monotone_bounds
                                   ? EraLeafGainGivenOutput(pool_rg, pool_rh, l1, l2, rout)
                                   : EraLeafGain(pool_rg, pool_rh, pool_rc, parent_out, l1, l2, max_delta_step, path_smooth);
          pool_gain = lgain + rgain - node_gain;
          if (!(pool_gain > min_gain_to_split) || !(pool_gain > 0.0)) {
            pool_ok = false;
          }
        }
      }
      if (!pool_ok) {
        continue;
      }

      // Per-era split statistics (strictly positive actual Hessian mass independent of lambda_l2).
      const bool era_act = in_era && (lc > 0) && (rc > 0) &&
                           (lh > static_cast<double>(kEpsilon)) &&
                           (rh > static_cast<double>(kEpsilon));
      double egain_norm = 0.0;
      int edir = 0;
      if (era_act) {
        const double elout = EraLeafOutput(lg, lh, lc, parent_out, l1, l2, max_delta_step, path_smooth);
        const double erout = EraLeafOutput(rg, rh, rc, parent_out, l1, l2, max_delta_step, path_smooth);
        const double elgain = EraLeafGain(lg, lh, lc, parent_out, l1, l2, max_delta_step, path_smooth);
        const double ergain = EraLeafGain(rg, rh, rc, parent_out, l1, l2, max_delta_step, path_smooth);
        const double egain = fmax(0.0, elgain + ergain - era_parent_gain);
        egain_norm = egain / fmax(tot_h, static_cast<double>(kEpsilon));
        const double e_dir_tol = 1e-12 * fmax(fabs(elout), fabs(erout));
        if (elout > erout + e_dir_tol) {
          edir = 1;
        } else if (elout < erout - e_dir_tol) {
          edir = -1;
        }
      }

      const int act_cnt = EraBlockSumInt(era_act ? 1 : 0, s_i, &s_bi);
      if (act_cnt < min_eras) {
        continue;
      }
      const double sum_gnorm = EraBlockSumDouble(egain_norm, s_d, &s_bd);
      const int sum_dir = EraBlockSumInt(edir, s_i, &s_bi);
      const double pool_dir_tol = 1e-12 * fmax(fabs(lout), fabs(rout));
      const int pool_dir = (lout > rout + pool_dir_tol) ? 1 : ((lout < rout - pool_dir_tol) ? -1 : 0);
      const double agreement = (pool_dir * sum_dir > 0)
                                   ? fabs(static_cast<double>(sum_dir)) / static_cast<double>(act_cnt)
                                   : 0.0;

      double primary_score = -INFINITY;
      double secondary_score = -INFINITY;
      const bool score_ok = EraBlockScores(mode, beta, dir_power, era_act, egain_norm, act_cnt, sum_gnorm, node_h,
                                           pool_gain, agreement, s_d, &s_bd, &primary_score, &secondary_score);

      if (tid == 0 && score_ok && isfinite(primary_score)) {
        EraSplitCandidate cand;
        cand.primary_score = primary_score;
        cand.secondary_score = secondary_score;
        cand.pooled_gain = pool_gain - min_gain_to_split;
        cand.left_g = pool_lg;
        cand.left_h = pool_lh;
        cand.right_g = pool_rg;
        cand.right_h = pool_rh;
        cand.left_out = lout;
        cand.right_out = rout;
        cand.left_count = pool_lc;
        cand.right_count = pool_rc;
        cand.inner_feature = desc.inner_feature;
        cand.threshold_bin = static_cast<uint32_t>(b);
        cand.default_left = default_left;
        cand.valid = 1;
        if (EraSplitIsBetter(cand, best)) {
          best = cand;
        }
      }
    }
  }

  if (tid == 0) {
    out_cands[eval_idx] = best;
  }
}

__device__ __forceinline__ void EraAtomicAdd(double* addr, const double val) { atomicAdd(addr, val); }
__device__ __forceinline__ void EraAtomicAdd(int64_t* addr, const int64_t val) { EraAtomicAddInt64(addr, val); }

enum class EraGradientKind : int { kFloat = 0, kFixedPoint = 1, kQuantized = 2 };

// Vector-leaf histogram: one gradient sum per plane (hist_g holds num_planes blocks of cells_per_slot cells per slot),
// and one Hessian sum and row count shared by the planes. Rows whose row_hessians is 0 are not counted. HIST_T is double for kFloat and int64_t otherwise.
template <EraGradientKind KIND, typename HIST_T>
__global__ void EraBuildVectorHistKernel(const data_size_t* __restrict__ indices,
                                         const data_size_t leaf_begin,
                                         const data_size_t leaf_count,
                                         const score_t* __restrict__ gradients,
                                         const score_t* __restrict__ hessians,
                                         const score_t* __restrict__ row_hessians,
                                         const uint32_t* __restrict__ packed_gh,
                                         const size_t plane_stride,
                                         const int num_planes,
                                         const int* __restrict__ plane_exp_g,
                                         const int exp_h,
                                         const uint16_t* __restrict__ era_buckets,
                                         const EraFeatureDesc* __restrict__ feat_descs,
                                         const int num_active_feats,
                                         const int num_buckets,
                                         const size_t cells_per_slot,
                                         HIST_T* __restrict__ slot_hist_g,
                                         HIST_T* __restrict__ slot_hist_h,
                                         uint32_t* __restrict__ slot_hist_c) {
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (int feat_slot = static_cast<int>(blockIdx.y); feat_slot < num_active_feats;
       feat_slot += static_cast<int>(gridDim.y)) {
    const EraFeatureDesc desc = feat_descs[feat_slot];
    const size_t feat_base = static_cast<size_t>(desc.hist_bin_offset) * static_cast<size_t>(num_buckets);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<size_t>(leaf_count);
         i += stride) {
      const data_size_t row = __ldg(indices + leaf_begin + i);
      const uint32_t bin = EraLoadBin(desc, row);
      const size_t cell = feat_base + static_cast<size_t>(bin) * static_cast<size_t>(num_buckets) +
                          static_cast<size_t>(__ldg(era_buckets + row));
      for (int k = 0; k < num_planes; ++k) {
        const size_t index = static_cast<size_t>(k) * plane_stride + static_cast<size_t>(row);
        HIST_T g;
        if constexpr (KIND == EraGradientKind::kQuantized) {
          int32_t qg = 0;
          int32_t qh = 0;
          EraUnpackGH(__ldg(packed_gh + index), &qg, &qh);
          g = static_cast<HIST_T>(qg);
        } else if constexpr (KIND == EraGradientKind::kFixedPoint) {
          g = static_cast<HIST_T>(llrint(ldexp(static_cast<double>(__ldg(gradients + index)), __ldg(plane_exp_g + k))));
        } else {
          g = static_cast<HIST_T>(__ldg(gradients + index));
        }
        EraAtomicAdd(slot_hist_g + static_cast<size_t>(k) * cells_per_slot + cell, g);
      }
      HIST_T h;
      if constexpr (KIND == EraGradientKind::kQuantized) {
        int32_t qg = 0;
        int32_t qh = 0;
        EraUnpackGH(__ldg(packed_gh + row), &qg, &qh);  // plane 0 carries the shared Hessian
        h = static_cast<HIST_T>(qh);
      } else if constexpr (KIND == EraGradientKind::kFixedPoint) {
        h = static_cast<HIST_T>(llrint(ldexp(static_cast<double>(__ldg(hessians + row)), exp_h)));
      } else {
        h = static_cast<HIST_T>(__ldg(hessians + row));
      }
      EraAtomicAdd(slot_hist_h + cell, h);
      if (row_hessians == nullptr || __ldg(row_hessians + row) != 0.0f) {
        atomicAdd(slot_hist_c + cell, 1u);
      }
    }
  }
}

template <typename HIST_T>
__global__ void EraSubtractVectorHistKernel(const size_t cells_per_slot,
                                            const int num_planes,
                                            const HIST_T* __restrict__ smaller_g,
                                            const HIST_T* __restrict__ smaller_h,
                                            const uint32_t* __restrict__ smaller_c,
                                            HIST_T* __restrict__ parent_g,
                                            HIST_T* __restrict__ parent_h,
                                            uint32_t* __restrict__ parent_c) {
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t cell = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; cell < cells_per_slot; cell += stride) {
    const uint32_t rem_c = parent_c[cell] - smaller_c[cell];
    parent_c[cell] = rem_c;
    parent_h[cell] = (rem_c == 0u) ? static_cast<HIST_T>(0) : parent_h[cell] - smaller_h[cell];
    for (int k = 0; k < num_planes; ++k) {
      const size_t index = static_cast<size_t>(k) * cells_per_slot + cell;
      parent_g[index] = (rem_c == 0u) ? static_cast<HIST_T>(0) : parent_g[index] - smaller_g[index];
    }
  }
}

// Sums values[k] over the block for every plane k, in a fixed order; s_out[k] then holds the sum for all threads.
// The block has at least kEraMaxPlanes threads.
template <typename T>
__device__ __forceinline__ void EraBlockSumPlanes(const T* values, const int num_planes, T* s_warp_sums, T* s_out) {
  constexpr int kMaxWarps = kEraBlockSize / WARPSIZE;
  const int tid = static_cast<int>(threadIdx.x);
  const int num_warps = static_cast<int>(blockDim.x) / WARPSIZE;
  __syncthreads();  // the previous sums have been read
  for (int k = 0; k < num_planes; ++k) {
    const T warp_sum = ShuffleReduceSumWarp<T>(values[k], WARPSIZE);
    if (tid % WARPSIZE == 0) {
      s_warp_sums[k * kMaxWarps + tid / WARPSIZE] = warp_sum;
    }
  }
  __syncthreads();
  if (tid < num_planes) {
    T sum = 0;
    for (int w = 0; w < num_warps; ++w) {
      sum += s_warp_sums[tid * kMaxWarps + w];
    }
    s_out[tid] = sum;
  }
  __syncthreads();
}

// EraFindBestSplitKernel for vector leaves (FindEraVectorSplit on the host): the gain of an era, and of all rows pooled,
// is the sum over the num_targets gradient planes. own_hessian[k] is the plane with the Hessians of target k, or -1 for
// the shared one. Threads cover the era buckets. HIST_T sums are exact for int64_t.
template <typename HIST_T>
__global__ void EraFindBestVectorSplitKernel(const EraFeatureDesc* __restrict__ feat_descs,
                                             const int* __restrict__ eval_feat_slots,
                                             const int num_eval_feats,
                                             const int num_buckets,
                                             const int num_planes,
                                             const int num_targets,
                                             const int* __restrict__ own_hessian,
                                             const size_t cells_per_slot,
                                             const HIST_T* __restrict__ slot_hist_g,
                                             const HIST_T* __restrict__ slot_hist_h,
                                             const uint32_t* __restrict__ slot_hist_c,
                                             const double* __restrict__ plane_g_scale,
                                             const double h_scale,
                                             const int mode_int,
                                             const double beta,
                                             const double dir_power,
                                             const int min_eras,
                                             const data_size_t min_data_in_leaf,
                                             const double min_sum_hessian_in_leaf,
                                             const double l2,
                                             const double min_gain_to_split,
                                             EraSplitCandidate* __restrict__ out_cands) {
  __shared__ double s_d[WARPSIZE];
  __shared__ int s_i[WARPSIZE];
  __shared__ double s_bd;
  __shared__ int s_bi;
  __shared__ HIST_T s_plane_sums[kEraMaxPlanes * (kEraBlockSize / WARPSIZE)];
  __shared__ HIST_T s_node_g[kEraMaxPlanes];
  __shared__ HIST_T s_pool_g[kEraMaxPlanes];
  __shared__ HIST_T s_hess[1];
  __shared__ int s_dir_sums[kEraMaxPlanes * (kEraBlockSize / WARPSIZE)];
  __shared__ int s_dir[kEraMaxPlanes];
  __shared__ int s_eras[kEraMaxPlanes];

  const int eval_idx = static_cast<int>(blockIdx.x);
  if (eval_idx >= num_eval_feats) {
    return;
  }
  const EraFeatureDesc desc = feat_descs[eval_feat_slots[eval_idx]];
  const int tid = static_cast<int>(threadIdx.x);
  const bool in_era = (tid < num_buckets);
  const int B = desc.num_bin;
  const size_t feat_base = static_cast<size_t>(desc.hist_bin_offset) * static_cast<size_t>(num_buckets);
  const auto cell_of = [=](const int bin) {
    return feat_base + static_cast<size_t>(bin) * static_cast<size_t>(num_buckets) + static_cast<size_t>(tid);
  };
  double g_scale[kEraMaxPlanes];
  for (int k = 0; k < num_planes; ++k) {
    g_scale[k] = plane_g_scale[k];
  }
  // Hessian sum of target k, given the sums of all planes and of the shared Hessian
  const auto hessian_of = [&](const HIST_T* plane_sums, const HIST_T shared, const int k) {
    const int plane = own_hessian[k];
    return plane < 0 ? static_cast<double>(shared) * h_scale : static_cast<double>(plane_sums[plane]) * g_scale[plane];
  };

  EraSplitCandidate best;
  HIST_T tot_g[kEraMaxPlanes];
  HIST_T left_g[kEraMaxPlanes];
  HIST_T tot_h_sum = 0;
  data_size_t tot_c = 0;
  for (int k = 0; k < num_planes; ++k) {
    tot_g[k] = 0;
  }
  if (in_era) {
    for (int b = 0; b < B; ++b) {
      const size_t cell = cell_of(b);
      for (int k = 0; k < num_planes; ++k) {
        tot_g[k] += slot_hist_g[static_cast<size_t>(k) * cells_per_slot + cell];
      }
      tot_h_sum += slot_hist_h[cell];
      tot_c += static_cast<data_size_t>(slot_hist_c[cell]);
    }
  }
  EraBlockSumPlanes<HIST_T>(tot_g, num_planes, s_plane_sums, s_node_g);
  EraBlockSumPlanes<HIST_T>(&tot_h_sum, 1, s_plane_sums, s_hess);
  const HIST_T node_h_sum = s_hess[0];
  const double node_h = static_cast<double>(node_h_sum) * h_scale;
  const double tot_h = static_cast<double>(tot_h_sum) * h_scale;
  const data_size_t node_c = static_cast<data_size_t>(EraBlockSumInt(static_cast<int>(tot_c), s_i, &s_bi));
  if (B < 2 || node_c < 2 * min_data_in_leaf) {
    if (tid == 0) {
      out_cands[eval_idx] = best;
    }
    return;
  }
  const double unlabelled = VectorLeafReg::UnlabelledHessian(node_h);

  const EraSplitMode mode = static_cast<EraSplitMode>(mode_int);
  const bool directional = (mode == EraSplitMode::kDirectional || mode == EraSplitMode::kDirectionalGain);
  const int num_sweeps = (desc.missing_type == 0u) ? 1 : 2;
  const int skip_bin = (desc.missing_type == 0u) ? -1 : static_cast<int>(desc.missing_bin);

  for (int sweep = 0; sweep < num_sweeps; ++sweep) {
    const int8_t default_left = (sweep == 0) ? 1 : 0;
    HIST_T left_h_sum = 0;
    data_size_t lc = 0;
    for (int k = 0; k < num_planes; ++k) {
      left_g[k] = 0;
    }
    // bin -1 stands for the missing bin, which goes left first in the default-left sweep
    for (int b = (default_left != 0 && skip_bin >= 0 && skip_bin < B) ? -1 : 0; b <= B - 2; ++b) {
      const int add_bin = (b < 0) ? skip_bin : b;
      if (in_era && (b < 0 || b != skip_bin)) {
        const size_t cell = cell_of(add_bin);
        for (int k = 0; k < num_planes; ++k) {
          left_g[k] += slot_hist_g[static_cast<size_t>(k) * cells_per_slot + cell];
        }
        left_h_sum += slot_hist_h[cell];
        lc += static_cast<data_size_t>(slot_hist_c[cell]);
      }
      if (b < 0) {
        continue;
      }

      const data_size_t pool_lc = static_cast<data_size_t>(EraBlockSumInt(static_cast<int>(lc), s_i, &s_bi));
      const data_size_t pool_rc = node_c - pool_lc;
      if (pool_lc < min_data_in_leaf || pool_rc < min_data_in_leaf) {
        continue;
      }
      EraBlockSumPlanes<HIST_T>(&left_h_sum, 1, s_plane_sums, s_hess);
      const double pool_lh = static_cast<double>(s_hess[0]) * h_scale;
      const double pool_rh = static_cast<double>(node_h_sum - s_hess[0]) * h_scale;
      if (pool_lh < min_sum_hessian_in_leaf || pool_rh < min_sum_hessian_in_leaf) {
        continue;
      }
      EraBlockSumPlanes<HIST_T>(left_g, num_planes, s_plane_sums, s_pool_g);
      double pool_gain = 0.0;
      for (int k = 0; k < num_targets; ++k) {
        const double hl = hessian_of(s_pool_g, s_hess[0], k);
        pool_gain += EraTargetGain(static_cast<double>(s_pool_g[k]) * g_scale[k], hl,
                                   static_cast<double>(s_node_g[k] - s_pool_g[k]) * g_scale[k],
                                   hessian_of(s_node_g, node_h_sum, k) - hl, l2, unlabelled);
      }
      if (!(pool_gain > min_gain_to_split) || !(pool_gain > 0.0)) {
        continue;
      }

      const data_size_t rc = tot_c - lc;
      const double lh = static_cast<double>(left_h_sum) * h_scale;
      const double rh = static_cast<double>(tot_h_sum - left_h_sum) * h_scale;
      const bool era_act = in_era && lc > 0 && rc > 0 &&
                           lh > static_cast<double>(kEpsilon) && rh > static_cast<double>(kEpsilon);
      const int act_cnt = EraBlockSumInt(era_act ? 1 : 0, s_i, &s_bi);
      if (act_cnt < min_eras) {
        continue;
      }
      double egain_norm = 0.0;
      int target_dir[kEraMaxPlanes];
      int target_act[kEraMaxPlanes];
      double era_gain = 0.0;
      for (int k = 0; k < num_targets; ++k) {
        target_dir[k] = 0;
        target_act[k] = 0;
        const double hl = era_act ? hessian_of(left_g, left_h_sum, k) : 0.0;
        const double hr = era_act ? hessian_of(tot_g, tot_h_sum, k) - hl : 0.0;
        if (hl > unlabelled && hr > unlabelled) {  // the era counts for the target: labels in both children
          const double gl = static_cast<double>(left_g[k]) * g_scale[k];
          const double gr = static_cast<double>(tot_g[k] - left_g[k]) * g_scale[k];
          era_gain += EraTargetGain(gl, hl, gr, hr, l2, unlabelled);
          if (directional) {
            const double pool_hl = hessian_of(s_pool_g, s_hess[0], k);
            const double min_gap = EraPlaneMinGap(static_cast<double>(s_pool_g[k]) * g_scale[k], pool_hl,
                                                  static_cast<double>(s_node_g[k] - s_pool_g[k]) * g_scale[k],
                                                  hessian_of(s_node_g, node_h_sum, k) - pool_hl, l2);
            target_dir[k] = EraPlaneDirection(gl, hl, gr, hr, l2, min_gap);
            target_act[k] = 1;
          }
        }
      }
      if (era_act) {
        egain_norm = fmax(0.0, era_gain) / fmax(tot_h, static_cast<double>(kEpsilon));
      }
      const double sum_gnorm = EraBlockSumDouble(egain_norm, s_d, &s_bd);
      double agreement = 0.0;
      if (directional) {
        EraBlockSumPlanes<int>(target_dir, num_targets, s_dir_sums, s_dir);
        EraBlockSumPlanes<int>(target_act, num_targets, s_dir_sums, s_eras);
        EraPlaneAgreement plane_agreement;
        for (int k = 0; k < num_targets; ++k) {
          const double gl = static_cast<double>(s_pool_g[k]) * g_scale[k];
          const double gr = static_cast<double>(s_node_g[k] - s_pool_g[k]) * g_scale[k];
          const double hl = hessian_of(s_pool_g, s_hess[0], k);
          const double hr = hessian_of(s_node_g, node_h_sum, k) - hl;
          plane_agreement.Add(EraTargetGain(gl, hl, gr, hr, l2, unlabelled), EraPlaneDirection(gl, hl, gr, hr, l2, 0.0),
                              s_dir[k], max(s_eras[k], min_eras));
        }
        agreement = plane_agreement.Value();
      }

      EraSplitCandidate cand;
      const bool score_ok = EraBlockScores(mode, beta, dir_power, era_act, egain_norm, act_cnt, sum_gnorm, node_h,
                                           pool_gain, agreement, s_d, &s_bd,
                                           &cand.primary_score, &cand.secondary_score);
      if (tid == 0 && score_ok && isfinite(cand.primary_score)) {
        // the leaf values come from the refit over every target, so the candidate carries no gradients or outputs
        cand.pooled_gain = pool_gain - min_gain_to_split;
        cand.left_h = pool_lh;
        cand.right_h = pool_rh;
        cand.left_count = pool_lc;
        cand.right_count = pool_rc;
        cand.inner_feature = desc.inner_feature;
        cand.threshold_bin = static_cast<uint32_t>(b);
        cand.default_left = default_left;
        cand.valid = 1;
        if (EraSplitIsBetter(cand, best)) {
          best = cand;
        }
      }
    }
  }

  if (tid == 0) {
    out_cands[eval_idx] = best;
  }
}

__global__ void EraPartitionCountKernel(const data_size_t* __restrict__ in_indices,
                                        const data_size_t leaf_begin,
                                        const data_size_t leaf_count,
                                        const EraFeatureDesc desc,
                                        const uint32_t threshold_bin,
                                        const int8_t default_left,
                                        uint32_t* __restrict__ block_left_counts) {
  __shared__ int s_i[WARPSIZE];
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  int is_left = 0;
  if (i < leaf_count) {
    const data_size_t row = __ldg(in_indices + leaf_begin + i);
    const uint32_t bin = EraLoadBin(desc, row);
    is_left = EraBinGoesLeft(bin, desc, threshold_bin, default_left) ? 1 : 0;
  }
  const int sum_left = ShuffleReduceSum<int>(is_left, s_i, blockDim.x);
  if (threadIdx.x == 0) {
    block_left_counts[blockIdx.x] = static_cast<uint32_t>(sum_left);
  }
}

__global__ void EraPrefixSumBlocksKernel(const uint32_t* __restrict__ block_counts,
                                         const int num_blocks,
                                         uint32_t* __restrict__ block_offsets,
                                         uint32_t* __restrict__ total_left) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    uint32_t acc = 0;
    for (int b = 0; b < num_blocks; ++b) {
      block_offsets[b] = acc;
      acc += block_counts[b];
    }
    *total_left = acc;
  }
}

__global__ void EraPartitionScatterKernel(const data_size_t* __restrict__ in_indices,
                                          const data_size_t leaf_begin,
                                          const data_size_t leaf_count,
                                          const EraFeatureDesc desc,
                                          const uint32_t threshold_bin,
                                          const int8_t default_left,
                                          const uint32_t* __restrict__ block_left_offsets,
                                          const uint32_t* __restrict__ total_left_ptr,
                                          data_size_t* __restrict__ out_indices) {
  __shared__ uint32_t s_scan[kEraBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + tid);
  const bool valid = (i < leaf_count);
  data_size_t row = 0;
  uint32_t is_left = 0;
  if (valid) {
    row = __ldg(in_indices + leaf_begin + i);
    const uint32_t bin = EraLoadBin(desc, row);
    is_left = EraBinGoesLeft(bin, desc, threshold_bin, default_left) ? 1u : 0u;
  }
  s_scan[tid] = is_left;
  __syncthreads();
  // Inclusive Hillis-Steele scan in shared memory (blockDim.x == 256).
  for (int offset = 1; offset < kEraBlockSize; offset <<= 1) {
    const uint32_t add = (tid >= offset) ? s_scan[tid - offset] : 0u;
    __syncthreads();
    s_scan[tid] += add;
    __syncthreads();
  }
  if (valid) {
    const uint32_t excl_left = (tid > 0) ? s_scan[tid - 1] : 0u;
    const uint32_t base_left = block_left_offsets[blockIdx.x];
    const uint32_t total_left = *total_left_ptr;
    if (is_left != 0u) {
      out_indices[base_left + excl_left] = row;
    } else {
      const uint32_t base_right = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(kEraBlockSize) - base_left;
      const uint32_t excl_right = static_cast<uint32_t>(tid) - excl_left;
      out_indices[total_left + base_right + excl_right] = row;
    }
  }
}

__global__ void EraCopySliceKernel(const data_size_t* __restrict__ src,
                                   data_size_t* __restrict__ dst,
                                   const data_size_t count) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < count) {
    dst[i] = src[i];
  }
}

__global__ void EraWriteLeafMapRangeKernel(const data_size_t* __restrict__ indices,
                                           const data_size_t count,
                                           const int leaf_idx,
                                           int* __restrict__ out_leaf_map) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < count) {
    out_leaf_map[indices[i]] = leaf_idx;
  }
}

int NextPow2Clamped(int n) {
  int p = 32;
  while (p < n && p < 256) {
    p <<= 1;
  }
  return p;
}

}  // namespace

void CUDAEraTreeTrainer::Train(const Dataset* train_data,
                               const Metadata& era_metadata,
                               const CUDAColumnData* column_data,
                               const Config* config,
                               ColSampler* col_sampler,
                               const score_t* gradients,
                               const score_t* hessians,
                               const int num_planes,
                               const std::vector<int>& own_hessian,
                               const score_t* row_hessians,
                               const bool is_constant_hessian,
                               const data_size_t* used_indices,
                               const data_size_t num_used_data,
                               CUDATree* tree,
                               int* cuda_data_index_to_leaf_index,
                               data_size_t* out_cuda_data_indices,
                               data_size_t* out_cuda_leaf_starts,
                               data_size_t* out_cuda_leaf_ends,
                               data_size_t* out_cuda_leaf_counts,
                               std::vector<data_size_t>* out_leaf_starts,
                               std::vector<data_size_t>* out_leaf_counts,
                               cudaStream_t stream,
                               const EraQuantizedGradInput* quant,
                               const int global_num_eras,
                               FeatureParallelMergeState* fp_merge_state,
                               const int fp_rank,
#ifdef USE_NCCL
                               const int fp_num_ranks,
                               ncclComm_t nccl_comm) {
#else
                               const int fp_num_ranks) {
#endif  // USE_NCCL
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(column_data);
  CHECK_NOTNULL(config);
  CHECK_NOTNULL(col_sampler);
  CHECK_NOTNULL(tree);
  const bool use_quant = (quant != nullptr && quant->packed_gh != nullptr &&
                          quant->grad_scale_ptr != nullptr && quant->hess_scale_ptr != nullptr);
  const bool use_det_nonquant = (!use_quant && FalcataPlan::Get().nonquant_deterministic);
#ifdef USE_NCCL
  const bool use_nccl = (nccl_comm != nullptr);
#else
  const bool use_nccl = false;
#endif  // USE_NCCL
  const bool use_fp = (fp_merge_state != nullptr && fp_num_ranks > 1);
  const bool is_vector = (num_planes > 1);
  if (is_vector) {
    CHECK_LE(num_planes, kEraMaxPlanes);
    CHECK_LE(own_hessian.size(), static_cast<size_t>(num_planes));
    CHECK(!use_nccl && !use_fp && !is_constant_hessian);  // Config allows vector leaves on a single GPU only
  }

  const Metadata& meta = era_metadata;
  const int num_eras = (global_num_eras > 0) ? global_num_eras : meta.num_eras();
  if ((meta.eras() == nullptr && train_data->num_data() > 0) || num_eras <= 0) {
    Log::Fatal("era_split_mode=%s requires per-row era metadata (pass Dataset(..., era=...)).",
               config->era_split_mode.c_str());
  }
  const CUDAMetadata* cuda_meta = meta.cuda_metadata();
  if (train_data->num_data() > 0 && (cuda_meta == nullptr || cuda_meta->cuda_eras() == nullptr)) {
    Log::Fatal("era_split_mode=%s on CUDA requires GPU era metadata (call Dataset(..., era=...) before training).",
               config->era_split_mode.c_str());
  }

  const data_size_t num_data = train_data->num_data();
  const int num_buckets = ResolveEraNumBuckets(num_eras, config->era_split_buckets);
  const int req_min_eras = config->era_split_min_eras;
  const EraSplitMode mode = ParseEraSplitMode(config->era_split_mode.c_str());
  CHECK(mode != EraSplitMode::kNone);

  // Build / refresh era -> bucket device table whenever dataset, era_version, or bucket count changes.
  if (num_data > 0 &&
      (cached_era_dataset_ != train_data || cached_era_ptr_ != cuda_meta->cuda_eras() ||
       cached_era_version_ != meta.era_version() || cached_num_eras_ != num_eras ||
       cached_num_buckets_ != num_buckets || d_era_bucket_.Size() < static_cast<size_t>(num_data))) {
    d_era_bucket_.ResizeDiscard(static_cast<size_t>(num_data));
    const int nb = CUDABlockCount(num_data, kEraBlockSize);
    EraMapBucketsKernel<<<nb, kEraBlockSize, 0, stream>>>(
        cuda_meta->cuda_eras(), num_data, num_eras, num_buckets, d_era_bucket_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    cached_era_dataset_ = train_data;
    cached_era_ptr_ = cuda_meta->cuda_eras();
    cached_era_version_ = meta.era_version();
    cached_num_eras_ = num_eras;
    cached_num_buckets_ = num_buckets;
  }

  // Build by-tree active numerical feature descriptors.
  // In feature-parallel mode, all_descs keeps every by-tree feature so any rank can partition
  // by the global winning split, while h_descs holds only this rank's feature stripe.
  const int num_features = train_data->num_features();
  const auto& bytree_mask = col_sampler->is_feature_used_bytree();
  std::vector<EraFeatureDesc> all_descs(static_cast<size_t>(num_features));
  std::vector<uint8_t> has_desc(static_cast<size_t>(num_features), 0u);
  std::vector<EraFeatureDesc> h_descs;
  h_descs.reserve(static_cast<size_t>(num_features));
  std::vector<int> inner_to_slot(static_cast<size_t>(num_features), -1);
  int total_bins = 0;
  int total_global_active_feats = 0;

  for (int f = 0; f < num_features; ++f) {
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm == nullptr) continue;
    if (bm->bin_type() == BinType::CategoricalBin) {
      Log::Fatal("era_split_mode=%s currently supports numerical features only; "
                 "encode categorical features numerically first.",
                 config->era_split_mode.c_str());
    }
    if (f < static_cast<int>(bytree_mask.size()) && bytree_mask[static_cast<size_t>(f)] == 0) {
      continue;
    }
    const int num_bin = bm->num_bin();
    if (num_bin < 2) continue;

    const int col = column_data->feature_to_column(f);
    const uint8_t* col_ptr = nullptr;
    uint8_t bit_type = 8u;
    int stride = 0;
    uint8_t shift = 0u;
    if (column_data->packed_column_view_active() && !column_data->column_is_sparse(col) &&
        column_data->packed_column_data(col) != nullptr) {
      col_ptr = column_data->packed_column_data(col);
      bit_type = column_data->packed_column_bit_type(col);
      stride = column_data->packed_column_stride(col);
      shift = column_data->packed_column_shift(col);
    } else {
      col_ptr = column_data->GetColumnData(col);
      bit_type = column_data->column_bit_type(col);
    }
    if (col_ptr == nullptr) {
      col_ptr = column_data->OriginalColumnPointer(col);
      bit_type = column_data->original_column_bit_type(col);
      stride = 0;
      shift = 0u;
    }
    if (col_ptr == nullptr) {
      Log::Fatal("era_split_mode=%s on CUDA: missing device column buffer for feature %d (col %d).",
                 config->era_split_mode.c_str(), f, col);
    }

    EraFeatureDesc desc;
    desc.col_ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(col_ptr));
    desc.col_stride = stride;
    desc.bit_type = bit_type;
    desc.col_shift = shift;
    const MissingType mt = bm->missing_type();
    desc.missing_type = (mt == MissingType::Zero) ? 1u : ((mt == MissingType::NaN) ? 2u : 0u);
    const int real_f = train_data->RealFeatureIndex(f);
    if (real_f >= 0 && real_f < static_cast<int>(config->monotone_constraints.size())) {
      desc.monotone = config->monotone_constraints[static_cast<size_t>(real_f)];
    } else {
      desc.monotone = 0;
    }
    desc.min_bin = column_data->feature_min_bin(f);
    desc.max_bin = column_data->feature_max_bin(f);
    desc.delta = column_data->feature_offset(f) - desc.min_bin;
    desc.most_freq_bin = column_data->feature_most_freq_bin(f);
    desc.missing_bin = (mt == MissingType::NaN) ? static_cast<uint32_t>(num_bin - 1) : bm->GetDefaultBin();
    desc.num_bin = num_bin;
    desc.inner_feature = f;
    desc.real_feature = real_f;
    all_descs[static_cast<size_t>(f)] = desc;
    has_desc[static_cast<size_t>(f)] = 1u;
    ++total_global_active_feats;
    if (!use_fp || (f % fp_num_ranks) == fp_rank) {
      desc.hist_bin_offset = total_bins;
      inner_to_slot[static_cast<size_t>(f)] = static_cast<int>(h_descs.size());
      h_descs.push_back(desc);
      total_bins += num_bin;
    }
  }

  const int num_active_feats = static_cast<int>(h_descs.size());
  const int max_leaves = std::max(1, config->num_leaves);
  const int max_depth = config->max_depth;
  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_delta = config->max_delta_step;
  const double ps = config->path_smooth;

  // Initialize partitioned index array and root (g, h) sum.
  const size_t min_idx_sz = static_cast<size_t>(std::max<data_size_t>(1, num_used_data));
  if (d_indices_.Size() < min_idx_sz) {
    d_indices_.ResizeDiscard(min_idx_sz);
  }
  if (d_indices_tmp_.Size() < min_idx_sz) {
    d_indices_tmp_.ResizeDiscard(min_idx_sz);
  }
  if (d_root_gh_.Size() < 2) {
    d_root_gh_.ResizeDiscard(2);
  }
  if (d_reduce_counts_.Size() < 2) {
    d_reduce_counts_.ResizeDiscard(2);
  }
  int32_t h_root_cnt = static_cast<int32_t>(num_used_data);
  double root_g = 0.0;
  double root_h = 0.0;
  bool use_int_hist = false;
  int fixed_exp_g = 0;
  int fixed_exp_h = 0;
  bool fixed_g_nonzero = false;
  bool fixed_h_nonzero = false;
  double int_g_scale = 1.0;
  double int_h_scale = 1.0;
  double l2_eff = l2;

  if (use_quant) {
    use_int_hist = true;
    if (d_root_igh_.Size() < 2) {
      d_root_igh_.ResizeDiscard(2);
    }
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_root_igh_.RawData(), 0, 2 * sizeof(int64_t), stream));
    if (num_used_data > 0) {
      const int nb = std::min(CUDABlockCount(num_used_data, kEraBlockSize), 1024);
      EraInitRootQuantKernel<<<nb, kEraBlockSize, 0, stream>>>(
          used_indices, num_used_data, quant->packed_gh,
          d_indices_.RawData(), d_root_igh_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
#ifdef USE_NCCL
    if (nccl_comm != nullptr) {
      NCCLAllReduce<int64_t>(d_root_igh_.RawDataReadOnly(), d_root_igh_.RawData(), 2,
                             ncclInt64, ncclSum, nccl_comm, stream);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_reduce_counts_.RawData(), &h_root_cnt, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));
      NCCLAllReduce<int32_t>(d_reduce_counts_.RawDataReadOnly(), d_reduce_counts_.RawData(), 1,
                             ncclInt32, ncclSum, nccl_comm, stream);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&h_root_cnt, d_reduce_counts_.RawDataReadOnly(), sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
    }
#endif  // USE_NCCL
    int64_t h_root_igh[2] = {0LL, 0LL};
    score_t h_g_scale = 0;
    score_t h_h_scale = 0;
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(h_root_igh, d_root_igh_.RawDataReadOnly(), 2 * sizeof(int64_t),
                                         cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&h_g_scale, quant->grad_scale_ptr, sizeof(score_t),
                                         cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&h_h_scale, quant->hess_scale_ptr, sizeof(score_t),
                                         cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    int_g_scale = static_cast<double>(h_g_scale);
    int_h_scale = static_cast<double>(h_h_scale);
    l2_eff = l2 + quant->hessian_ridge_quanta * int_h_scale;
    root_g = static_cast<double>(h_root_igh[0]) * int_g_scale;
    root_h = static_cast<double>(h_root_igh[1]) * int_h_scale;
  } else if (use_det_nonquant) {
    const int nb = (num_used_data > 0) ? std::min(CUDABlockCount(num_used_data, kEraBlockSize), 1024) : 0;
    if (d_root_absmax_.Size() < 2) {
      d_root_absmax_.ResizeDiscard(2);
    }
    if (d_root_nonfin_.Size() < 1) {
      d_root_nonfin_.ResizeDiscard(1);
    }
    if (nb > 0) {
      if (d_root_block_stats_.Size() < static_cast<size_t>(nb) * 4u) {
        d_root_block_stats_.ResizeDiscard(static_cast<size_t>(nb) * 4u);
      }
      if (d_root_block_nonfin_.Size() < static_cast<size_t>(nb)) {
        d_root_block_nonfin_.ResizeDiscard(static_cast<size_t>(nb));
      }
      EraInitRootScanDetKernel<<<nb, kEraBlockSize, 0, stream>>>(
          used_indices, num_used_data, gradients, hessians, is_constant_hessian,
          d_indices_.RawData(), d_root_block_stats_.RawData(), d_root_block_nonfin_.RawData());
      EraReduceRootDetKernel<<<1, kEraBlockSize, 0, stream>>>(
          nb, d_root_block_stats_.RawDataReadOnly(), d_root_block_nonfin_.RawDataReadOnly(),
          d_root_gh_.RawData(), d_root_absmax_.RawData(), d_root_nonfin_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    } else {
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_root_gh_.RawData(), 0, 2 * sizeof(double), stream));
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_root_absmax_.RawData(), 0, 2 * sizeof(double), stream));
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_root_nonfin_.RawData(), 0, sizeof(int32_t), stream));
    }
#ifdef USE_NCCL
    if (nccl_comm != nullptr) {
      NCCLAllReduce<double>(d_root_gh_.RawDataReadOnly(), d_root_gh_.RawData(), 2,
                            ncclFloat64, ncclSum, nccl_comm, stream);
      NCCLAllReduce<double>(d_root_absmax_.RawDataReadOnly(), d_root_absmax_.RawData(), 2,
                            ncclFloat64, ncclMax, nccl_comm, stream);
      NCCLAllReduce<int32_t>(d_root_nonfin_.RawDataReadOnly(), d_root_nonfin_.RawData(), 1,
                             ncclInt32, ncclMax, nccl_comm, stream);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_reduce_counts_.RawData(), &h_root_cnt, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));
      NCCLAllReduce<int32_t>(d_reduce_counts_.RawDataReadOnly(), d_reduce_counts_.RawData(), 1,
                             ncclInt32, ncclSum, nccl_comm, stream);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&h_root_cnt, d_reduce_counts_.RawDataReadOnly(), sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
    }
#endif  // USE_NCCL
    double h_root_gh[2] = {0.0, 0.0};
    double h_root_absmax[2] = {0.0, 0.0};
    int32_t h_root_nonfin = 0;
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(h_root_gh, d_root_gh_.RawDataReadOnly(), 2 * sizeof(double),
                                         cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(h_root_absmax, d_root_absmax_.RawDataReadOnly(), 2 * sizeof(double),
                                         cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&h_root_nonfin, d_root_nonfin_.RawDataReadOnly(), sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    root_g = h_root_gh[0];
    root_h = h_root_gh[1];
    if (h_root_nonfin == 0) {
      use_int_hist = true;
      const int64_t gn = std::max<int64_t>(1, static_cast<int64_t>(h_root_cnt));
      fixed_g_nonzero = (h_root_absmax[0] > 0.0);
      fixed_h_nonzero = (!is_constant_hessian && h_root_absmax[1] > 0.0);
      fixed_exp_g = fixed_g_nonzero ? EraComputeFixedExp(h_root_absmax[0], gn) : 0;
      fixed_exp_h = fixed_h_nonzero ? EraComputeFixedExp(h_root_absmax[1], gn) : 0;
      int_g_scale = fixed_g_nonzero ? std::ldexp(1.0, -fixed_exp_g) : 0.0;
      int_h_scale = is_constant_hessian ? 1.0 : (fixed_h_nonzero ? std::ldexp(1.0, -fixed_exp_h) : 0.0);
    } else {
      Log::Warning("CUDA era splitting encountered non-finite gradients/hessians under "
                   "nonquant_deterministic; falling back to FP64 histogram accumulation.");
    }
  } else {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_root_gh_.RawData(), 0, 2 * sizeof(double), stream));
    if (num_used_data > 0) {
      const int nb = std::min(CUDABlockCount(num_used_data, kEraBlockSize), 1024);
      EraInitRootIndicesAndSumKernel<<<nb, kEraBlockSize, 0, stream>>>(
          used_indices, num_used_data, gradients, hessians, is_constant_hessian,
          d_indices_.RawData(), d_root_gh_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
#ifdef USE_NCCL
    if (nccl_comm != nullptr) {
      NCCLAllReduce<double>(d_root_gh_.RawDataReadOnly(), d_root_gh_.RawData(), 2,
                            ncclFloat64, ncclSum, nccl_comm, stream);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_reduce_counts_.RawData(), &h_root_cnt, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));
      NCCLAllReduce<int32_t>(d_reduce_counts_.RawDataReadOnly(), d_reduce_counts_.RawData(), 1,
                             ncclInt32, ncclSum, nccl_comm, stream);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&h_root_cnt, d_reduce_counts_.RawDataReadOnly(), sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
    }
#endif  // USE_NCCL
    double h_root_gh[2] = {0.0, 0.0};
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(h_root_gh, d_root_gh_.RawDataReadOnly(), 2 * sizeof(double),
                                         cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    root_g = h_root_gh[0];
    root_h = h_root_gh[1];
  }

  if (is_vector) {
    PrepareVectorPlanes(gradients, hessians, num_data, num_planes, used_indices, num_used_data, quant, use_quant,
                        &use_int_hist, &fixed_exp_h, stream);
    if (d_own_hessian_.Size() < own_hessian.size()) {
      d_own_hessian_.ResizeDiscard(own_hessian.size());
    }
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_own_hessian_.RawData(), own_hessian.data(), own_hessian.size() * sizeof(int),
                                         cudaMemcpyHostToDevice, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    if (!use_quant) {
      int_h_scale = use_int_hist ? std::ldexp(1.0, -fixed_exp_h) : 1.0;
    }
  }

  const data_size_t global_num_used = static_cast<data_size_t>(h_root_cnt);
  // Root node is exempt from path smoothing (matches standard LightGBM/Falcata).
  const double root_out = EraLeafOutput(root_g, root_h, global_num_used, 0.0, l1, l2_eff, max_delta, 0.0);
  if (!is_vector) {  // the leaves of a vector tree are fitted after its splits
    tree->SetLeafOutput(0, root_out);
    tree->SyncLeafOutputFromHostToCUDA(stream);
  }

  const bool has_monotone = !config->monotone_constraints.empty();
  struct LeafState {
    data_size_t begin = 0;
    data_size_t count = 0;
    data_size_t global_count = 0;
    int depth = 0;
    int hist_slot = -1;
    double sum_g = 0.0;
    double sum_h = 0.0;
    double output = 0.0;
    double constraint_min = -std::numeric_limits<double>::infinity();
    double constraint_max = std::numeric_limits<double>::infinity();
    bool evaluated = false;
    EraSplitCandidate best;
  };

  std::vector<LeafState> leaves;
  leaves.reserve(static_cast<size_t>(max_leaves));
  leaves.push_back(LeafState{0, num_used_data, global_num_used, 0, 0, root_g, root_h, root_out,
                             -std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::infinity(),
                             false, EraSplitCandidate{}});
  std::vector<CUDATreeHostSplit> host_splits;

  if (total_global_active_feats > 0 && global_num_used >= 2 * config->min_data_in_leaf && max_leaves > 1 &&
      num_buckets >= req_min_eras) {
    if (num_active_feats > 0) {
      if (d_feat_descs_.Size() < static_cast<size_t>(num_active_feats)) {
        d_feat_descs_.ResizeDiscard(static_cast<size_t>(num_active_feats));
      }
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_feat_descs_.RawData(), h_descs.data(),
                                           static_cast<size_t>(num_active_feats) * sizeof(EraFeatureDesc),
                                           cudaMemcpyHostToDevice, stream));
      if (d_eval_feat_slots_.Size() < static_cast<size_t>(num_active_feats)) {
        d_eval_feat_slots_.ResizeDiscard(static_cast<size_t>(num_active_feats));
      }
      if (d_cand_splits_.Size() < static_cast<size_t>(num_active_feats)) {
        d_cand_splits_.ResizeDiscard(static_cast<size_t>(num_active_feats));
      }
    }

    const size_t cells_per_slot = static_cast<size_t>(total_bins) * static_cast<size_t>(num_buckets);
    const size_t bytes_per_slot =
        cells_per_slot * (static_cast<size_t>(num_planes + 1) * sizeof(double) + sizeof(uint32_t));
    if (bytes_per_slot > kEraMaxSingleSlotBytes) {
      Log::Fatal("era_split_mode=%s CUDA histogram slot requires %.2f GiB (%d total bins x %d era buckets x %d gradient "
                 "planes), exceeding the 2 GiB cap. Reduce era_split_buckets, max_bin%s.",
                 config->era_split_mode.c_str(),
                 static_cast<double>(bytes_per_slot) / (1024.0 * 1024.0 * 1024.0),
                 total_bins, num_buckets, num_planes, is_vector ? " or sketch_outputs" : "");
    }
    const bool use_subtraction = (bytes_per_slot > 0 &&
                                  static_cast<size_t>(max_leaves) <= kEraMaxHistBytes / bytes_per_slot);
    const int num_hist_slots = use_subtraction ? max_leaves : 1;
    const size_t total_cells = static_cast<size_t>(num_hist_slots) * cells_per_slot;
    const size_t planes = static_cast<size_t>(num_planes);
    if (total_cells > 0) {
      if (use_int_hist) {
        if (d_hist_ig_.Size() < total_cells * planes) {
          d_hist_ig_.ResizeDiscard(total_cells * planes);
        }
        if (d_hist_ih_.Size() < total_cells) {
          d_hist_ih_.ResizeDiscard(total_cells);
        }
      } else {
        if (d_hist_g_.Size() < total_cells * planes) {
          d_hist_g_.ResizeDiscard(total_cells * planes);
        }
        if (d_hist_h_.Size() < total_cells) {
          d_hist_h_.ResizeDiscard(total_cells);
        }
      }
      if (d_hist_c_.Size() < total_cells) {
        d_hist_c_.ResizeDiscard(total_cells);
      }
    }

    const int max_part_blocks = CUDABlockCount(std::max<data_size_t>(1, num_used_data), kEraBlockSize);
    if (d_block_left_counts_.Size() < static_cast<size_t>(max_part_blocks)) {
      d_block_left_counts_.ResizeDiscard(static_cast<size_t>(max_part_blocks));
      d_block_left_offsets_.ResizeDiscard(static_cast<size_t>(max_part_blocks));
    }
    if (d_total_left_.Size() < 1) {
      d_total_left_.ResizeDiscard(1);
    }

    std::vector<int> h_eval_slots;
    h_eval_slots.reserve(static_cast<size_t>(std::max(1, num_active_feats)));
    std::vector<EraSplitCandidate> h_cands(static_cast<size_t>(std::max(1, num_active_feats)));
    const int find_block_dim = NextPow2Clamped(num_buckets);

    auto build_hist_slot = [&](int leaf_idx, int slot) {
      if (cells_per_slot == 0) return;
      const LeafState& lf = leaves[static_cast<size_t>(leaf_idx)];
      const size_t slot_base = static_cast<size_t>(slot) * cells_per_slot;
      if (use_int_hist) {
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_ig_.RawData() + slot_base * planes, 0,
                                             cells_per_slot * planes * sizeof(int64_t), stream));
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_ih_.RawData() + slot_base, 0,
                                             cells_per_slot * sizeof(int64_t), stream));
      } else {
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_g_.RawData() + slot_base * planes, 0,
                                             cells_per_slot * planes * sizeof(double), stream));
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_h_.RawData() + slot_base, 0,
                                             cells_per_slot * sizeof(double), stream));
      }
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_hist_c_.RawData() + slot_base, 0,
                                           cells_per_slot * sizeof(uint32_t), stream));
      if (lf.count > 0 && num_active_feats > 0) {
        const int row_blocks = std::min(CUDABlockCount(lf.count, kEraBlockSize), 128);
        const unsigned int feat_grid_y = static_cast<unsigned int>(std::min(num_active_feats, 65535));
        const dim3 grid(static_cast<unsigned int>(row_blocks), feat_grid_y);
        if (is_vector && use_int_hist) {
          int64_t* slot_g = d_hist_ig_.RawData() + slot_base * planes;
          int64_t* slot_h = d_hist_ih_.RawData() + slot_base;
          uint32_t* slot_c = d_hist_c_.RawData() + slot_base;
          if (use_quant) {
            EraBuildVectorHistKernel<EraGradientKind::kQuantized, int64_t><<<grid, kEraBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly(), lf.begin, lf.count, nullptr, nullptr, row_hessians, quant->packed_gh,
                static_cast<size_t>(num_data), num_planes, nullptr, 0, d_era_bucket_.RawDataReadOnly(),
                d_feat_descs_.RawDataReadOnly(), num_active_feats, num_buckets, cells_per_slot, slot_g, slot_h, slot_c);
          } else {
            EraBuildVectorHistKernel<EraGradientKind::kFixedPoint, int64_t><<<grid, kEraBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly(), lf.begin, lf.count, gradients, hessians, row_hessians, nullptr,
                static_cast<size_t>(num_data), num_planes, d_plane_exps_.RawDataReadOnly(), fixed_exp_h,
                d_era_bucket_.RawDataReadOnly(),
                d_feat_descs_.RawDataReadOnly(), num_active_feats, num_buckets, cells_per_slot, slot_g, slot_h, slot_c);
          }
        } else if (is_vector) {
          EraBuildVectorHistKernel<EraGradientKind::kFloat, double><<<grid, kEraBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly(), lf.begin, lf.count, gradients, hessians, row_hessians, nullptr,
              static_cast<size_t>(num_data), num_planes, nullptr, 0, d_era_bucket_.RawDataReadOnly(),
              d_feat_descs_.RawDataReadOnly(), num_active_feats, num_buckets, cells_per_slot,
              d_hist_g_.RawData() + slot_base * planes, d_hist_h_.RawData() + slot_base,
              d_hist_c_.RawData() + slot_base);
        } else if (use_quant) {
          EraBuildHistQuantKernel<<<grid, kEraBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly(), lf.begin, lf.count,
              quant->packed_gh, d_era_bucket_.RawDataReadOnly(),
              d_feat_descs_.RawDataReadOnly(), num_active_feats, num_buckets, slot_base,
              d_hist_ig_.RawData(), d_hist_ih_.RawData(), d_hist_c_.RawData());
        } else if (use_int_hist) {
          if (is_constant_hessian) {
            EraBuildHistFixedKernel<true><<<grid, kEraBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly(), lf.begin, lf.count,
                gradients, hessians, fixed_exp_g, fixed_exp_h, fixed_g_nonzero, fixed_h_nonzero,
                d_era_bucket_.RawDataReadOnly(),
                d_feat_descs_.RawDataReadOnly(), num_active_feats, num_buckets, slot_base,
                d_hist_ig_.RawData(), d_hist_ih_.RawData(), d_hist_c_.RawData());
          } else {
            EraBuildHistFixedKernel<false><<<grid, kEraBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly(), lf.begin, lf.count,
                gradients, hessians, fixed_exp_g, fixed_exp_h, fixed_g_nonzero, fixed_h_nonzero,
                d_era_bucket_.RawDataReadOnly(),
                d_feat_descs_.RawDataReadOnly(), num_active_feats, num_buckets, slot_base,
                d_hist_ig_.RawData(), d_hist_ih_.RawData(), d_hist_c_.RawData());
          }
        } else if (is_constant_hessian) {
          EraBuildHistKernel<true><<<grid, kEraBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly(), lf.begin, lf.count,
              gradients, hessians, d_era_bucket_.RawDataReadOnly(),
              d_feat_descs_.RawDataReadOnly(), num_active_feats, num_buckets, slot_base,
              d_hist_g_.RawData(), d_hist_h_.RawData(), d_hist_c_.RawData());
        } else {
          EraBuildHistKernel<false><<<grid, kEraBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly(), lf.begin, lf.count,
              gradients, hessians, d_era_bucket_.RawDataReadOnly(),
              d_feat_descs_.RawDataReadOnly(), num_active_feats, num_buckets, slot_base,
              d_hist_g_.RawData(), d_hist_h_.RawData(), d_hist_c_.RawData());
        }
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      }
#ifdef USE_NCCL
      if (nccl_comm != nullptr) {
        if (use_int_hist) {
          NCCLAllReduce<int64_t>(d_hist_ig_.RawDataReadOnly() + slot_base, d_hist_ig_.RawData() + slot_base,
                                 cells_per_slot, ncclInt64, ncclSum, nccl_comm, stream);
          NCCLAllReduce<int64_t>(d_hist_ih_.RawDataReadOnly() + slot_base, d_hist_ih_.RawData() + slot_base,
                                 cells_per_slot, ncclInt64, ncclSum, nccl_comm, stream);
        } else {
          NCCLAllReduce<double>(d_hist_g_.RawDataReadOnly() + slot_base, d_hist_g_.RawData() + slot_base,
                                cells_per_slot, ncclFloat64, ncclSum, nccl_comm, stream);
          NCCLAllReduce<double>(d_hist_h_.RawDataReadOnly() + slot_base, d_hist_h_.RawData() + slot_base,
                                cells_per_slot, ncclFloat64, ncclSum, nccl_comm, stream);
        }
        NCCLAllReduce<uint32_t>(d_hist_c_.RawDataReadOnly() + slot_base, d_hist_c_.RawData() + slot_base,
                                cells_per_slot, ncclUint32, ncclSum, nccl_comm, stream);
      }
#endif  // USE_NCCL
    };

    auto eval_leaf = [&](int leaf_idx) {
      LeafState& lf = leaves[static_cast<size_t>(leaf_idx)];
      lf.evaluated = true;
      lf.best = EraSplitCandidate{};
      if (lf.global_count < 2 * config->min_data_in_leaf) return;
      if (max_depth > 0 && lf.depth >= max_depth) return;

      const int slot = use_subtraction ? lf.hist_slot : 0;
      if (!use_subtraction) {
        build_hist_slot(leaf_idx, 0);
      }

      // Resolve by-node feature subsample if configured (always advance col_sampler identically on every rank!).
      h_eval_slots.clear();
      if (col_sampler->node_sampling()) {
        const auto bynode = col_sampler->GetByNode(tree, leaf_idx);
        for (int inner_f = 0; inner_f < num_features; ++inner_f) {
          if (inner_f < static_cast<int>(bynode.size()) && bynode[static_cast<size_t>(inner_f)] != 0 &&
              inner_to_slot[static_cast<size_t>(inner_f)] >= 0) {
            h_eval_slots.push_back(inner_to_slot[static_cast<size_t>(inner_f)]);
          }
        }
      } else {
        for (int s = 0; s < num_active_feats; ++s) {
          h_eval_slots.push_back(s);
        }
      }
      const int num_eval = static_cast<int>(h_eval_slots.size());
      EraSplitCandidate best;
      if (num_eval > 0) {
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_eval_feat_slots_.RawData(), h_eval_slots.data(),
                                             static_cast<size_t>(num_eval) * sizeof(int),
                                             cudaMemcpyHostToDevice, stream));
        const size_t slot_base = static_cast<size_t>(slot) * cells_per_slot;
        const auto find_vector_split = [&](const auto* hist_g, const auto* hist_h, const double h_scale) {
          EraFindBestVectorSplitKernel<<<num_eval, find_block_dim, 0, stream>>>(
              d_feat_descs_.RawDataReadOnly(), d_eval_feat_slots_.RawDataReadOnly(), num_eval, num_buckets, num_planes,
              static_cast<int>(own_hessian.size()), d_own_hessian_.RawDataReadOnly(), cells_per_slot, hist_g + slot_base * planes, hist_h + slot_base,
              d_hist_c_.RawDataReadOnly() + slot_base, d_plane_scales_.RawDataReadOnly(), h_scale,
              static_cast<int>(mode), config->era_split_beta, config->era_split_directional_power,
              req_min_eras, config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
              l2_eff, config->min_gain_to_split, d_cand_splits_.RawData());
        };
        if (is_vector && use_int_hist) {
          find_vector_split(d_hist_ig_.RawDataReadOnly(), d_hist_ih_.RawDataReadOnly(), int_h_scale);
        } else if (is_vector) {
          find_vector_split(d_hist_g_.RawDataReadOnly(), d_hist_h_.RawDataReadOnly(), 1.0);
        } else if (use_int_hist) {
          EraFindBestSplitKernel<true><<<num_eval, find_block_dim, 0, stream>>>(
              d_feat_descs_.RawDataReadOnly(), d_eval_feat_slots_.RawDataReadOnly(), num_eval,
              slot_base, num_buckets,
              nullptr, nullptr,
              d_hist_ig_.RawDataReadOnly(), d_hist_ih_.RawDataReadOnly(),
              int_g_scale, int_h_scale, d_hist_c_.RawDataReadOnly(),
              lf.output, lf.constraint_min, lf.constraint_max, has_monotone,
              static_cast<int>(mode), config->era_split_beta, config->era_split_directional_power,
              req_min_eras, config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
              l1, l2_eff, max_delta, ps, config->min_gain_to_split,
              d_cand_splits_.RawData());
        } else {
          EraFindBestSplitKernel<false><<<num_eval, find_block_dim, 0, stream>>>(
              d_feat_descs_.RawDataReadOnly(), d_eval_feat_slots_.RawDataReadOnly(), num_eval,
              slot_base, num_buckets,
              d_hist_g_.RawDataReadOnly(), d_hist_h_.RawDataReadOnly(),
              nullptr, nullptr,
              1.0, 1.0, d_hist_c_.RawDataReadOnly(),
              lf.output, lf.constraint_min, lf.constraint_max, has_monotone,
              static_cast<int>(mode), config->era_split_beta, config->era_split_directional_power,
              req_min_eras, config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
              l1, l2_eff, max_delta, ps, config->min_gain_to_split,
              d_cand_splits_.RawData());
        }
        CUDASUCCESS_OR_FATAL(cudaGetLastError());

        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(h_cands.data(), d_cand_splits_.RawDataReadOnly(),
                                             static_cast<size_t>(num_eval) * sizeof(EraSplitCandidate),
                                             cudaMemcpyDeviceToHost, stream));
        CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
        for (int i = 0; i < num_eval; ++i) {
          if (EraSplitIsBetter(h_cands[static_cast<size_t>(i)], best)) {
            best = h_cands[static_cast<size_t>(i)];
          }
        }
      }
      if (use_fp) {
        fp_merge_state->MergeEraSplit(fp_rank, leaf_idx, &best);
      }
      lf.best = best;
    };

    // Build and evaluate root.
    if (use_subtraction) {
      build_hist_slot(0, 0);
    }
    eval_leaf(0);

    int next_hist_slot = 1;
    for (int split_step = 0; split_step < max_leaves - 1; ++split_step) {
      int best_leaf = -1;
      EraSplitCandidate best_cand;
      for (int l = 0; l < static_cast<int>(leaves.size()); ++l) {
        if (!leaves[static_cast<size_t>(l)].evaluated) continue;
        if (EraSplitIsBetter(leaves[static_cast<size_t>(l)].best, best_cand)) {
          best_cand = leaves[static_cast<size_t>(l)].best;
          best_leaf = l;
        }
      }
      if (best_leaf < 0 || !best_cand.valid) {
        break;
      }

      const LeafState cur = leaves[static_cast<size_t>(best_leaf)];
      CHECK_GE(best_cand.inner_feature, 0);
      CHECK_LT(best_cand.inner_feature, num_features);
      CHECK_NE(has_desc[static_cast<size_t>(best_cand.inner_feature)], 0u);
      const EraFeatureDesc& win_desc = all_descs[static_cast<size_t>(best_cand.inner_feature)];

      // Partition cur leaf rows on GPU (skip kernels if this rank has 0 local rows in cur).
      data_size_t lc = 0;
      if (cur.count > 0) {
        const int n_blocks = CUDABlockCount(cur.count, kEraBlockSize);
        EraPartitionCountKernel<<<n_blocks, kEraBlockSize, 0, stream>>>(
            d_indices_.RawDataReadOnly(), cur.begin, cur.count,
            win_desc, best_cand.threshold_bin, best_cand.default_left,
            d_block_left_counts_.RawData());
        EraPrefixSumBlocksKernel<<<1, 1, 0, stream>>>(
            d_block_left_counts_.RawDataReadOnly(), n_blocks,
            d_block_left_offsets_.RawData(), d_total_left_.RawData());
        EraPartitionScatterKernel<<<n_blocks, kEraBlockSize, 0, stream>>>(
            d_indices_.RawDataReadOnly(), cur.begin, cur.count,
            win_desc, best_cand.threshold_bin, best_cand.default_left,
            d_block_left_offsets_.RawDataReadOnly(), d_total_left_.RawDataReadOnly(),
            d_indices_tmp_.RawData());
        EraCopySliceKernel<<<n_blocks, kEraBlockSize, 0, stream>>>(
            d_indices_tmp_.RawDataReadOnly(), d_indices_.RawData() + cur.begin, cur.count);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());

        uint32_t h_left_cnt = 0;
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&h_left_cnt, d_total_left_.RawDataReadOnly(),
                                             sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
        lc = static_cast<data_size_t>(h_left_cnt);
      }
      const data_size_t rc = cur.count - lc;
      data_size_t global_lc = lc;
      data_size_t global_rc = rc;
#ifdef USE_NCCL
      if (nccl_comm != nullptr) {
        int32_t h_lr[2] = {static_cast<int32_t>(lc), static_cast<int32_t>(rc)};
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_reduce_counts_.RawData(), h_lr, 2 * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
        NCCLAllReduce<int32_t>(d_reduce_counts_.RawDataReadOnly(), d_reduce_counts_.RawData(), 2,
                               ncclInt32, ncclSum, nccl_comm, stream);
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(h_lr, d_reduce_counts_.RawDataReadOnly(), 2 * sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, stream));
        CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
        global_lc = static_cast<data_size_t>(h_lr[0]);
        global_rc = static_cast<data_size_t>(h_lr[1]);
      }
#endif  // USE_NCCL
      if (global_lc <= 0 || global_rc <= 0) {
        leaves[static_cast<size_t>(best_leaf)].best.valid = 0;
        continue;
      }

      CUDATreeHostSplit s;
      s.leaf_index = best_leaf;
      s.real_feature_index = win_desc.real_feature;
      s.inner_feature_index = win_desc.inner_feature;
      s.real_threshold = train_data->RealThreshold(win_desc.inner_feature, best_cand.threshold_bin);
      s.missing_type = static_cast<int>(train_data->FeatureBinMapper(win_desc.inner_feature)->missing_type());
      s.threshold_in_bin = best_cand.threshold_bin;
      s.gain = best_cand.pooled_gain;
      s.default_left = best_cand.default_left;
      s.left_sum_hessians = best_cand.left_h;
      s.right_sum_hessians = best_cand.right_h;
      s.left_count = global_lc;
      s.right_count = global_rc;
      s.left_value = best_cand.left_out;
      s.right_value = best_cand.right_out;
      host_splits.push_back(std::move(s));

      const int right_leaf = static_cast<int>(leaves.size());
      col_sampler->SplitNode(best_leaf, right_leaf);
      const int parent_slot = cur.hist_slot;
      int left_slot = 0;
      int right_slot = 0;
      const bool left_is_smaller = (global_lc <= global_rc);
      if (use_subtraction) {
        const int new_slot = next_hist_slot++;
        if (left_is_smaller) {
          left_slot = new_slot;
          right_slot = parent_slot;
        } else {
          left_slot = parent_slot;
          right_slot = new_slot;
        }
      }

      double left_cmin = cur.constraint_min;
      double left_cmax = cur.constraint_max;
      double right_cmin = cur.constraint_min;
      double right_cmax = cur.constraint_max;
      if (win_desc.monotone > 0) {
        const double mid = 0.5 * (best_cand.left_out + best_cand.right_out);
        left_cmax = std::min(left_cmax, mid);
        right_cmin = std::max(right_cmin, mid);
      } else if (win_desc.monotone < 0) {
        const double mid = 0.5 * (best_cand.left_out + best_cand.right_out);
        left_cmin = std::max(left_cmin, mid);
        right_cmax = std::min(right_cmax, mid);
      }

      leaves[static_cast<size_t>(best_leaf)] = LeafState{
          cur.begin, lc, global_lc, cur.depth + 1, left_slot,
          best_cand.left_g, best_cand.left_h, best_cand.left_out,
          left_cmin, left_cmax, false, EraSplitCandidate{}};
      leaves.push_back(LeafState{
          cur.begin + lc, rc, global_rc, cur.depth + 1, right_slot,
          best_cand.right_g, best_cand.right_h, best_cand.right_out,
          right_cmin, right_cmax, false, EraSplitCandidate{}});

      if (static_cast<int>(leaves.size()) < max_leaves) {
        if (use_subtraction) {
          const int smaller_leaf = left_is_smaller ? best_leaf : right_leaf;
          const int smaller_slot = left_is_smaller ? left_slot : right_slot;
          build_hist_slot(smaller_leaf, smaller_slot);
          if (cells_per_slot > 0) {
            const int sub_blocks = static_cast<int>(
                std::min<size_t>((cells_per_slot + kEraBlockSize - 1) / kEraBlockSize, 65535));
            const size_t parent_base = static_cast<size_t>(parent_slot) * cells_per_slot;
            const size_t smaller_base = static_cast<size_t>(smaller_slot) * cells_per_slot;
            const auto subtract_vector_hist = [&](auto* hist_g, auto* hist_h) {
              uint32_t* hist_c = d_hist_c_.RawData();
              EraSubtractVectorHistKernel<<<sub_blocks, kEraBlockSize, 0, stream>>>(
                  cells_per_slot, num_planes,
                  hist_g + smaller_base * planes, hist_h + smaller_base, hist_c + smaller_base,
                  hist_g + parent_base * planes, hist_h + parent_base, hist_c + parent_base);
            };
            if (is_vector && use_int_hist) {
              subtract_vector_hist(d_hist_ig_.RawData(), d_hist_ih_.RawData());
            } else if (is_vector) {
              subtract_vector_hist(d_hist_g_.RawData(), d_hist_h_.RawData());
            } else if (use_int_hist) {
              EraSubtractHistIntKernel<<<sub_blocks, kEraBlockSize, 0, stream>>>(
                  static_cast<size_t>(parent_slot) * cells_per_slot,
                  static_cast<size_t>(smaller_slot) * cells_per_slot,
                  cells_per_slot,
                  d_hist_ig_.RawData(), d_hist_ih_.RawData(), d_hist_c_.RawData());
            } else {
              EraSubtractHistKernel<<<sub_blocks, kEraBlockSize, 0, stream>>>(
                  static_cast<size_t>(parent_slot) * cells_per_slot,
                  static_cast<size_t>(smaller_slot) * cells_per_slot,
                  cells_per_slot,
                  d_hist_g_.RawData(), d_hist_h_.RawData(), d_hist_c_.RawData());
            }
            CUDASUCCESS_OR_FATAL(cudaGetLastError());
          }
        }
        eval_leaf(best_leaf);
        eval_leaf(right_leaf);
      }
    }
  }
  (void)use_nccl;

  tree->RebuildFromHostSplits(host_splits, stream);

  // Publish final per-row leaf map, monotone bounds, and partitioned index windows.
  const int final_num_leaves = static_cast<int>(leaves.size());
  last_leaf_cmin_.resize(static_cast<size_t>(final_num_leaves));
  last_leaf_cmax_.resize(static_cast<size_t>(final_num_leaves));
  std::vector<data_size_t> h_starts(static_cast<size_t>(final_num_leaves), 0);
  std::vector<data_size_t> h_ends(static_cast<size_t>(final_num_leaves), 0);
  std::vector<data_size_t> h_counts(static_cast<size_t>(final_num_leaves), 0);
  for (int l = 0; l < final_num_leaves; ++l) {
    last_leaf_cmin_[static_cast<size_t>(l)] = leaves[static_cast<size_t>(l)].constraint_min;
    last_leaf_cmax_[static_cast<size_t>(l)] = leaves[static_cast<size_t>(l)].constraint_max;
    const data_size_t beg = leaves[static_cast<size_t>(l)].begin;
    const data_size_t cnt = leaves[static_cast<size_t>(l)].count;
    h_starts[static_cast<size_t>(l)] = beg;
    h_ends[static_cast<size_t>(l)] = beg + cnt;
    h_counts[static_cast<size_t>(l)] = cnt;
    if (cnt <= 0) continue;
    const int nb = CUDABlockCount(cnt, kEraBlockSize);
    EraWriteLeafMapRangeKernel<<<nb, kEraBlockSize, 0, stream>>>(
        d_indices_.RawDataReadOnly() + beg, cnt, l, cuda_data_index_to_leaf_index);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  if (out_cuda_data_indices != nullptr && num_used_data > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        out_cuda_data_indices, d_indices_.RawDataReadOnly(),
        static_cast<size_t>(num_used_data) * sizeof(data_size_t),
        cudaMemcpyDeviceToDevice, stream));
  }
  if (out_cuda_leaf_starts != nullptr && final_num_leaves > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        out_cuda_leaf_starts, h_starts.data(),
        static_cast<size_t>(final_num_leaves) * sizeof(data_size_t),
        cudaMemcpyHostToDevice, stream));
  }
  if (out_cuda_leaf_ends != nullptr && final_num_leaves > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        out_cuda_leaf_ends, h_ends.data(),
        static_cast<size_t>(final_num_leaves) * sizeof(data_size_t),
        cudaMemcpyHostToDevice, stream));
  }
  if (out_cuda_leaf_counts != nullptr && final_num_leaves > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        out_cuda_leaf_counts, h_counts.data(),
        static_cast<size_t>(final_num_leaves) * sizeof(data_size_t),
        cudaMemcpyHostToDevice, stream));
  }
  if (out_cuda_leaf_starts != nullptr || out_cuda_leaf_ends != nullptr || out_cuda_leaf_counts != nullptr) {
    // Wait for stack-allocated host vectors before returning.
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  }
  if (out_leaf_starts != nullptr) {
    *out_leaf_starts = std::move(h_starts);
  }
  if (out_leaf_counts != nullptr) {
    *out_leaf_counts = std::move(h_counts);
  }
}

void CUDAEraTreeTrainer::PrepareVectorPlanes(const score_t* gradients,
                                             const score_t* hessians,
                                             const data_size_t num_data,
                                             const int num_planes,
                                             const data_size_t* used_indices,
                                             const data_size_t num_used_data,
                                             const EraQuantizedGradInput* quant,
                                             const bool use_quant,
                                             bool* use_int_hist,
                                             int* exp_h,
                                             cudaStream_t stream) {
  const size_t planes = static_cast<size_t>(num_planes);
  std::vector<double> h_scales(planes, 1.0);
  std::vector<int> h_exps(planes, 0);
  if (use_quant) {
    std::vector<score_t> plane_scales(planes);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(plane_scales.data(), quant->grad_scale_ptr, planes * sizeof(score_t),
                                         cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    std::copy(plane_scales.begin(), plane_scales.end(), h_scales.begin());
  } else if (*use_int_hist && num_used_data > 0) {
    // nonquant_deterministic: one fixed-point exponent per plane, from its largest |gradient|. Plane 0 and the Hessian
    // were found finite by the root scan, whose block buffers are reused here.
    const int nb = std::min(CUDABlockCount(num_used_data, kEraBlockSize), 1024);
    if (d_plane_root_stats_.Size() < planes * 4) {
      d_plane_root_stats_.ResizeDiscard(planes * 4);
      d_plane_nonfin_.ResizeDiscard(planes);
    }
    for (int k = 0; k < num_planes; ++k) {
      const size_t plane = static_cast<size_t>(k);
      EraInitRootScanDetKernel<<<nb, kEraBlockSize, 0, stream>>>(
          used_indices, num_used_data, gradients + plane * static_cast<size_t>(num_data), hessians, false,
          d_indices_.RawData(), d_root_block_stats_.RawData(), d_root_block_nonfin_.RawData());
      EraReduceRootDetKernel<<<1, kEraBlockSize, 0, stream>>>(
          nb, d_root_block_stats_.RawDataReadOnly(), d_root_block_nonfin_.RawDataReadOnly(),
          d_plane_root_stats_.RawData() + plane * 4, d_plane_root_stats_.RawData() + plane * 4 + 2,
          d_plane_nonfin_.RawData() + plane);
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    std::vector<double> stats(planes * 4, 0.0);
    std::vector<int32_t> nonfin(planes, 0);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(stats.data(), d_plane_root_stats_.RawDataReadOnly(),
                                         stats.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(nonfin.data(), d_plane_nonfin_.RawDataReadOnly(),
                                         nonfin.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
    if (std::count(nonfin.begin(), nonfin.end(), 0) != static_cast<int64_t>(planes)) {
      Log::Warning("CUDA era splitting encountered non-finite gradients/hessians under "
                   "nonquant_deterministic; falling back to FP64 histogram accumulation.");
      *use_int_hist = false;
    } else {
      for (size_t k = 0; k < planes; ++k) {
        h_exps[k] = EraComputeFixedExp(stats[k * 4 + 2], num_used_data);
        h_scales[k] = std::ldexp(1.0, -h_exps[k]);
      }
      *exp_h = EraComputeFixedExp(stats[3], num_used_data);
    }
  }
  if (d_plane_scales_.Size() < planes) {
    d_plane_scales_.ResizeDiscard(planes);
    d_plane_exps_.ResizeDiscard(planes);
  }
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_plane_scales_.RawData(), h_scales.data(), planes * sizeof(double),
                                       cudaMemcpyHostToDevice, stream));
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_plane_exps_.RawData(), h_exps.data(), planes * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
}

void CUDAEraTreeTrainer::RenewLeafOutputs(CUDATree* tree,
                                          const Config* config,
                                          const score_t* gradients,
                                          const score_t* hessians,
                                          const bool is_constant_hessian,
                                          const data_size_t* cuda_data_indices,
                                          const data_size_t* cuda_leaf_starts,
                                          const data_size_t* cuda_leaf_counts,
                                          const bool apply_monotone_bounds,
                                          cudaStream_t stream
#ifdef USE_NCCL
                                          , ncclComm_t nccl_comm
#endif  // USE_NCCL
                                          ) {
  CHECK_NOTNULL(tree);
  CHECK_NOTNULL(config);
  const int num_leaves = tree->num_leaves();
  if (num_leaves <= 1) {
    return;
  }
  const size_t nl = static_cast<size_t>(num_leaves);
  if (d_renew_gh_.Size() < 2 * nl) {
    d_renew_gh_.ResizeDiscard(2 * nl);
  }
  if (d_renew_cnts_.Size() < nl) {
    d_renew_cnts_.ResizeDiscard(nl);
  }
  if (is_constant_hessian) {
    EraRenewLeafExactSumsKernel<true><<<num_leaves, kEraBlockSize, 0, stream>>>(
        cuda_data_indices, cuda_leaf_starts, cuda_leaf_counts,
        gradients, hessians, d_renew_gh_.RawData(), d_renew_cnts_.RawData());
  } else {
    EraRenewLeafExactSumsKernel<false><<<num_leaves, kEraBlockSize, 0, stream>>>(
        cuda_data_indices, cuda_leaf_starts, cuda_leaf_counts,
        gradients, hessians, d_renew_gh_.RawData(), d_renew_cnts_.RawData());
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    NCCLAllReduce<double>(d_renew_gh_.RawDataReadOnly(), d_renew_gh_.RawData(),
                          2 * nl, ncclFloat64, ncclSum, nccl_comm, stream);
    NCCLAllReduce<int32_t>(d_renew_cnts_.RawDataReadOnly(), d_renew_cnts_.RawData(),
                           nl, ncclInt32, ncclSum, nccl_comm, stream);
  }
#endif  // USE_NCCL
  const bool clamp_mono = apply_monotone_bounds &&
                          last_leaf_cmin_.size() == nl &&
                          last_leaf_cmax_.size() == nl;
  if (clamp_mono) {
    if (d_renew_cmin_.Size() < nl) {
      d_renew_cmin_.ResizeDiscard(nl);
      d_renew_cmax_.ResizeDiscard(nl);
    }
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_renew_cmin_.RawData(), last_leaf_cmin_.data(),
                                         nl * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_renew_cmax_.RawData(), last_leaf_cmax_.data(),
                                         nl * sizeof(double), cudaMemcpyHostToDevice, stream));
  }
  const int fin_blocks = CUDABlockCount(num_leaves, kEraBlockSize);
  EraFinalizeRenewLeafOutputsKernel<<<fin_blocks, kEraBlockSize, 0, stream>>>(
      num_leaves, d_renew_gh_.RawDataReadOnly(), d_renew_cnts_.RawDataReadOnly(),
      clamp_mono ? d_renew_cmin_.RawDataReadOnly() : nullptr,
      clamp_mono ? d_renew_cmax_.RawDataReadOnly() : nullptr,
      clamp_mono, config->lambda_l1, config->lambda_l2, config->max_delta_step,
      tree->cuda_leaf_value_ref());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  tree->SyncLeafValuesToHostOnStream(stream);
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
}

}  // namespace Falcata

#endif  // USE_CUDA
