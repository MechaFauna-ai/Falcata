/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_cat_ctr_device.hpp"

#include <Falcata/c_api.h>
#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace Falcata {

namespace {

inline size_t AlignUp16(size_t n) {
  return (n + 15u) & ~size_t(15u);
}

__device__ __forceinline__ uint32_t EncodeCatCodeDevice(double v) {
  if (!isfinite(v) || v < 0.0) {
    return 0u;
  }
  const double r = floor(v + 0.5);
  if (r < 0.0 || r > 2147483646.0) {
    return 0u;
  }
  return static_cast<uint32_t>(static_cast<int64_t>(r)) + 1u;
}

__device__ __forceinline__ uint64_t MixRSFCDevice(uint64_t h, uint32_t code) {
  h ^= static_cast<uint64_t>(code) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
  h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
  return h ^ (h >> 31);
}

__device__ __forceinline__ uint32_t EncodeRSFCColDevice(int32_t col,
                                                        double v,
                                                        const int64_t* __restrict__ col_bin_offsets,
                                                        const double* __restrict__ col_bin_edges) {
  const int64_t blo = col_bin_offsets[col];
  const int64_t bhi = col_bin_offsets[col + 1];
  if (blo == bhi) {
    return EncodeCatCodeDevice(v);
  }
  if (!isfinite(v)) {
    return 0u;
  }
  const double qv = static_cast<double>(static_cast<float>(v));
  if (!isfinite(qv)) {
    return 0u;
  }
  int64_t l = blo;
  int64_t r = bhi;
  while (l < r) {
    const int64_t mid = l + ((r - l) >> 1);
    if (col_bin_edges[mid] < qv) {
      l = mid + 1;
    } else {
      r = mid;
    }
  }
  return static_cast<uint32_t>(l - blo + 1);
}

struct CatCTRKernelParams {
  int64_t nrow;
  int64_t row_stride;
  int64_t col_stride;
  int32_t num_raw;
  int32_t out_width;
  int32_t num_specs;
  int32_t num_priors;
  int32_t num_targets;
  int32_t feats_per_spec;
  int has_rsfc;
  const double* global_priors;
  const int32_t* spec_col0;
  const int32_t* spec_col1;
  const int64_t* rsfc_spec_offsets;
  const int32_t* rsfc_spec_cols;
  const int64_t* col_bin_offsets;
  const double* col_bin_edges;
  const int64_t* table_offsets;
  const uint64_t* table_keys;
  const float* table_counts;
  const float* table_sums;
  const double* priors;
};

__device__ __forceinline__ double ComputeSmoothedCTRDevice(double sum_y, double cnt, double a, double gp) {
  if (a <= 1e100) {
    const double num = __dadd_rn(sum_y, __dmul_rn(a, gp));
    const double den = __dadd_rn(cnt, a);
    return __ddiv_rn(num, den);
  }
  if (!(cnt > 0.0)) {
    return gp;
  }
  const double t = __ddiv_rn(cnt, a);
  if (!isfinite(t) || t <= 0.0) {
    return gp;
  }
  const double inv = __ddiv_rn(1.0, __dadd_rn(1.0, t));
  return __dadd_rn(__dmul_rn(__dmul_rn(t, inv), __ddiv_rn(sum_y, cnt)), __dmul_rn(inv, gp));
}

template <typename T>
__device__ __forceinline__ int64_t LookupSpecEntryDeviceCTR(const CatCTRKernelParams& p,
                                                            const T* __restrict__ src_row,
                                                            int32_t s) {
  uint64_t key = 0ULL;
  if (p.has_rsfc != 0 && __ldg(&p.rsfc_spec_offsets[s + 1]) > __ldg(&p.rsfc_spec_offsets[s])) {
    const int64_t rlo = __ldg(&p.rsfc_spec_offsets[s]);
    const int64_t rhi = __ldg(&p.rsfc_spec_offsets[s + 1]);
    uint64_t h = 0x243f6a8885a308d3ULL ^ static_cast<uint64_t>(rhi - rlo);
    for (int64_t pos = rlo; pos < rhi; ++pos) {
      const int32_t c = __ldg(&p.rsfc_spec_cols[pos]);
      const double vc = static_cast<double>(src_row[static_cast<int64_t>(c) * p.col_stride]);
      h = MixRSFCDevice(h, EncodeRSFCColDevice(c, vc, p.col_bin_offsets, p.col_bin_edges));
    }
    key = h;
  } else {
    const int32_t c0 = __ldg(&p.spec_col0[s]);
    const int32_t c1 = __ldg(&p.spec_col1[s]);
    const double v0 = static_cast<double>(src_row[static_cast<int64_t>(c0) * p.col_stride]);
    const uint32_t k0 = EncodeCatCodeDevice(v0);
    key = static_cast<uint64_t>(k0);
    if (c1 >= 0) {
      const double v1 = static_cast<double>(src_row[static_cast<int64_t>(c1) * p.col_stride]);
      const uint32_t k1 = EncodeCatCodeDevice(v1);
      key = (static_cast<uint64_t>(k0) << 32) | static_cast<uint64_t>(k1);
    }
  }
  const int64_t lo = __ldg(&p.table_offsets[s]);
  const int64_t hi = __ldg(&p.table_offsets[s + 1]);
  int64_t l = lo;
  int64_t h = hi;
  while (l < h) {
    const int64_t mid = l + ((h - l) >> 1);
    if (__ldg(&p.table_keys[mid]) < key) {
      l = mid + 1;
    } else {
      h = mid;
    }
  }
  return (l < hi && __ldg(&p.table_keys[l]) == key) ? l : -1;
}

// Coalesced warp-per-row raw feature copy.
template <typename T>
__global__ void EmbeddedCatCTRCopyRawWarpKernel(const T* __restrict__ src,
                                                CatCTRKernelParams p,
                                                T* __restrict__ dst) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int64_t warps_per_block = static_cast<int64_t>(blockDim.x >> 5);
  const int64_t warp_global = static_cast<int64_t>(blockIdx.x) * warps_per_block +
                              static_cast<int64_t>(threadIdx.x >> 5);
  const int64_t total_warps = static_cast<int64_t>(gridDim.x) * warps_per_block;

  for (int64_t r = warp_global; r < p.nrow; r += total_warps) {
    const T* src_row = src + r * p.row_stride;
    T* dst_row = dst + r * static_cast<int64_t>(p.out_width);
    if (p.col_stride == 1) {
      for (int64_t c = lane; c < static_cast<int64_t>(p.num_raw); c += 32) {
        dst_row[c] = src_row[c];
      }
    } else {
      for (int64_t c = lane; c < static_cast<int64_t>(p.num_raw); c += 32) {
        dst_row[c] = src_row[c * p.col_stride];
      }
    }
  }
}

// 2D 1-thread-per-(row, spec) lookup kernel for small feats_per_spec (< 8, e.g. binary/regression):
// all 32 lanes stay 100% active searching distinct rows in parallel (full memory-level parallelism
// with zero idle lanes and zero 64-bit integer divisions).
template <typename T>
__global__ void EmbeddedCatCTRLookupSmall2DKernel(const T* __restrict__ src,
                                                  CatCTRKernelParams p,
                                                  T* __restrict__ dst) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                      static_cast<int64_t>(threadIdx.x);
  const int64_t stride_r = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);

  for (int32_t s = static_cast<int32_t>(blockIdx.y); s < p.num_specs; s += static_cast<int32_t>(gridDim.y)) {
    const int64_t spec_col_off = static_cast<int64_t>(p.num_raw) +
                                 static_cast<int64_t>(s) * static_cast<int64_t>(p.feats_per_spec);
    for (int64_t r = tid; r < p.nrow; r += stride_r) {
      const T* src_row = src + r * p.row_stride;
      const int64_t eidx = LookupSpecEntryDeviceCTR(p, src_row, s);
      const bool found = (eidx >= 0);
      const double cnt = found ? static_cast<double>(__ldg(&p.table_counts[eidx])) : 0.0;
      T* dst_spec = dst + r * static_cast<int64_t>(p.out_width) + spec_col_off;
      dst_spec[0] = static_cast<T>(static_cast<float>(log1p(cnt)));
      const int64_t sum_base = found ? (eidx * static_cast<int64_t>(p.num_targets)) : 0;
      int64_t off = 1;
      for (int32_t t = 0; t < p.num_targets; ++t) {
        const double sum_y = found ? static_cast<double>(__ldg(&p.table_sums[sum_base + t])) : 0.0;
        const double gp = __ldg(&p.global_priors[t]);
        for (int32_t pi = 0; pi < p.num_priors; ++pi) {
          const double a = __ldg(&p.priors[pi]);
          dst_spec[off++] = static_cast<T>(static_cast<float>(ComputeSmoothedCTRDevice(sum_y, cnt, a, gp)));
        }
      }
    }
  }
}

// 2D 32-row-parallel warp-cooperative lookup kernel for wide feats_per_spec (>= 8, e.g. multiclass):
// Phase 1: all 32 lanes search 32 distinct rows in parallel (full 32-lane search MLP).
// Phase 2: iterate k over the active rows in the tile, broadcasting eidx_k via __shfl_sync so all
// 32 lanes cooperatively write contiguous (target, prior) slots with coalesced global stores.
template <typename T>
__global__ void EmbeddedCatCTRLookupWarp32Kernel(const T* __restrict__ src,
                                                 CatCTRKernelParams p,
                                                 T* __restrict__ dst) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int64_t warps_per_block = static_cast<int64_t>(blockDim.x >> 5);
  const int64_t warp_global = static_cast<int64_t>(blockIdx.x) * warps_per_block +
                              static_cast<int64_t>(threadIdx.x >> 5);
  const int64_t total_warps = static_cast<int64_t>(gridDim.x) * warps_per_block;
  const int64_t total_tp = static_cast<int64_t>(p.num_targets) * static_cast<int64_t>(p.num_priors);
  const int64_t tile_stride = total_warps * 32;

  for (int32_t s = static_cast<int32_t>(blockIdx.y); s < p.num_specs; s += static_cast<int32_t>(gridDim.y)) {
    const int64_t spec_col_off = static_cast<int64_t>(p.num_raw) +
                                 static_cast<int64_t>(s) * static_cast<int64_t>(p.feats_per_spec);
    for (int64_t r_base = warp_global * 32; r_base < p.nrow; r_base += tile_stride) {
      const int64_t my_r = r_base + static_cast<int64_t>(lane);
      int64_t my_eidx = -1;
      if (my_r < p.nrow) {
        const T* my_src_row = src + my_r * p.row_stride;
        my_eidx = LookupSpecEntryDeviceCTR(p, my_src_row, s);
      }
      const int32_t active_rows = static_cast<int32_t>(min(int64_t(32), p.nrow - r_base));
      for (int32_t k = 0; k < active_rows; ++k) {
        const int64_t eidx = __shfl_sync(0xffffffffu, my_eidx, k, 32);
        const bool found = (eidx >= 0);
        const double cnt = found ? static_cast<double>(__ldg(&p.table_counts[eidx])) : 0.0;
        const int64_t sum_base = found ? (eidx * static_cast<int64_t>(p.num_targets)) : 0;
        T* dst_spec = dst + (r_base + static_cast<int64_t>(k)) * static_cast<int64_t>(p.out_width) + spec_col_off;

        if (lane == 0) {
          dst_spec[0] = static_cast<T>(static_cast<float>(log1p(cnt)));
        }
        for (int64_t idx_tp = lane; idx_tp < total_tp; idx_tp += 32) {
          int32_t t = 0;
          int32_t pi = 0;
          if (p.num_priors == 1) {
            t = static_cast<int32_t>(idx_tp);
            pi = 0;
          } else if (p.num_priors == 2) {
            t = static_cast<int32_t>(idx_tp >> 1);
            pi = static_cast<int32_t>(idx_tp & 1);
          } else {
            const int32_t idx32 = static_cast<int32_t>(idx_tp);
            t = idx32 / p.num_priors;
            pi = idx32 - t * p.num_priors;
          }
          const double sum_y = found ? static_cast<double>(__ldg(&p.table_sums[sum_base + t])) : 0.0;
          const double gp = __ldg(&p.global_priors[t]);
          const double a = __ldg(&p.priors[pi]);
          dst_spec[1 + idx_tp] = static_cast<T>(static_cast<float>(ComputeSmoothedCTRDevice(sum_y, cnt, a, gp)));
        }
      }
    }
  }
}

template <typename T>
void DispatchEmbeddedCatCTRTransformCUDA(const CatCTRKernelParams& params,
                                         const void* d_src,
                                         void* d_dst,
                                         cudaStream_t stream) {
  constexpr int kBlock = 256;
  constexpr int64_t kWarpsPerBlock = kBlock >> 5;
  constexpr int64_t kMaxGridX = 65535;
  constexpr int32_t kMaxGridY = 65535;

  // Always copy raw features with warp-coalesced writes (1 warp per row).
  const unsigned int raw_grid_x =
      static_cast<unsigned int>(std::min<int64_t>(kMaxGridX, ((params.nrow - 1) / kWarpsPerBlock) + 1));
  EmbeddedCatCTRCopyRawWarpKernel<T><<<raw_grid_x, kBlock, 0, stream>>>(
      reinterpret_cast<const T*>(d_src), params, reinterpret_cast<T*>(d_dst));

  if (params.num_specs <= 0) {
    return;
  }
  const unsigned int grid_y = static_cast<unsigned int>(std::min<int32_t>(kMaxGridY, params.num_specs));
  const unsigned int lookup_grid_x =
      static_cast<unsigned int>(std::min<int64_t>(kMaxGridX, ((params.nrow - 1) / kBlock) + 1));
  const dim3 lookup_grid(lookup_grid_x, grid_y);

  if (params.feats_per_spec < 8) {
    EmbeddedCatCTRLookupSmall2DKernel<T><<<lookup_grid, kBlock, 0, stream>>>(
        reinterpret_cast<const T*>(d_src), params, reinterpret_cast<T*>(d_dst));
  } else {
    EmbeddedCatCTRLookupWarp32Kernel<T><<<lookup_grid, kBlock, 0, stream>>>(
        reinterpret_cast<const T*>(d_src), params, reinterpret_cast<T*>(d_dst));
  }
}

}  // namespace

CUDADeviceCatCTRPool::CUDADeviceCatCTRPool(const EmbeddedCatCTRPool& host_pool, int device_id)
    : device_id_(device_id),
      num_raw_features_(host_pool.num_raw_features),
      num_ctr_features_(host_pool.num_ctr_features),
      num_specs_(host_pool.num_specs),
      num_priors_(static_cast<int32_t>(host_pool.priors.size())),
      num_targets_(host_pool.num_targets),
      has_rsfc_(host_pool.HasRSFC()),
      global_prior_(host_pool.global_prior) {
  SetCUDADevice(device_id_, __FILE__, __LINE__);
  const size_t sz_c0 = AlignUp16(host_pool.spec_col0.size() * sizeof(int32_t));
  const size_t sz_c1 = AlignUp16(host_pool.spec_col1.size() * sizeof(int32_t));
  const size_t sz_off = AlignUp16(host_pool.table_offsets.size() * sizeof(int64_t));
  const size_t sz_keys = AlignUp16(host_pool.table_keys.size() * sizeof(uint64_t));
  const size_t sz_cnt = AlignUp16(host_pool.table_counts.size() * sizeof(float));
  const size_t sz_sum = AlignUp16(host_pool.table_sums.size() * sizeof(float));
  const size_t sz_pr = AlignUp16(host_pool.priors.size() * sizeof(double));
  const size_t sz_gp = AlignUp16(host_pool.global_priors.size() * sizeof(double));
  const size_t sz_roff = has_rsfc_ ? AlignUp16(host_pool.rsfc_spec_offsets.size() * sizeof(int64_t)) : 0u;
  const size_t sz_rcols = has_rsfc_ ? AlignUp16(host_pool.rsfc_spec_cols.size() * sizeof(int32_t)) : 0u;
  const size_t sz_boff = has_rsfc_ ? AlignUp16(host_pool.col_bin_offsets.size() * sizeof(int64_t)) : 0u;
  const size_t sz_bedg = has_rsfc_ ? AlignUp16(host_pool.col_bin_edges.size() * sizeof(double)) : 0u;
  const size_t total_bytes =
      sz_c0 + sz_c1 + sz_off + sz_keys + sz_cnt + sz_sum + sz_pr + sz_gp + sz_roff + sz_rcols + sz_boff + sz_bedg;

  std::vector<uint8_t> staging(total_bytes, 0u);
  size_t off = 0;
  auto pack = [&](const void* src, size_t nbytes, size_t aligned) -> size_t {
    const size_t cur = off;
    if (nbytes > 0) std::memcpy(staging.data() + cur, src, nbytes);
    off += aligned;
    return cur;
  };
  const size_t off_c0 = pack(host_pool.spec_col0.data(), host_pool.spec_col0.size() * sizeof(int32_t), sz_c0);
  const size_t off_c1 = pack(host_pool.spec_col1.data(), host_pool.spec_col1.size() * sizeof(int32_t), sz_c1);
  const size_t off_to = pack(host_pool.table_offsets.data(), host_pool.table_offsets.size() * sizeof(int64_t), sz_off);
  const size_t off_keys = pack(host_pool.table_keys.data(), host_pool.table_keys.size() * sizeof(uint64_t), sz_keys);
  const size_t off_cnt = pack(host_pool.table_counts.data(), host_pool.table_counts.size() * sizeof(float), sz_cnt);
  const size_t off_sum = pack(host_pool.table_sums.data(), host_pool.table_sums.size() * sizeof(float), sz_sum);
  const size_t off_pr = pack(host_pool.priors.data(), host_pool.priors.size() * sizeof(double), sz_pr);
  const size_t off_gp = pack(host_pool.global_priors.data(), host_pool.global_priors.size() * sizeof(double), sz_gp);
  const size_t off_roff = has_rsfc_
      ? pack(host_pool.rsfc_spec_offsets.data(), host_pool.rsfc_spec_offsets.size() * sizeof(int64_t), sz_roff)
      : 0u;
  const size_t off_rcols = has_rsfc_
      ? pack(host_pool.rsfc_spec_cols.data(), host_pool.rsfc_spec_cols.size() * sizeof(int32_t), sz_rcols)
      : 0u;
  const size_t off_boff = has_rsfc_
      ? pack(host_pool.col_bin_offsets.data(), host_pool.col_bin_offsets.size() * sizeof(int64_t), sz_boff)
      : 0u;
  const size_t off_bedg = has_rsfc_
      ? pack(host_pool.col_bin_edges.data(), host_pool.col_bin_edges.size() * sizeof(double), sz_bedg)
      : 0u;

  device_buf_.Resize(total_bytes);
  CopyFromHostToCUDADevice<uint8_t>(device_buf_.RawData(), staging.data(), total_bytes, __FILE__, __LINE__);
  const uint8_t* base = device_buf_.RawDataReadOnly();
  d_spec_col0_ = reinterpret_cast<const int32_t*>(base + off_c0);
  d_spec_col1_ = reinterpret_cast<const int32_t*>(base + off_c1);
  d_table_offsets_ = reinterpret_cast<const int64_t*>(base + off_to);
  d_table_keys_ = reinterpret_cast<const uint64_t*>(base + off_keys);
  d_table_counts_ = reinterpret_cast<const float*>(base + off_cnt);
  d_table_sums_ = reinterpret_cast<const float*>(base + off_sum);
  d_priors_ = reinterpret_cast<const double*>(base + off_pr);
  d_global_priors_ = reinterpret_cast<const double*>(base + off_gp);
  if (has_rsfc_) {
    d_rsfc_spec_offsets_ = reinterpret_cast<const int64_t*>(base + off_roff);
    d_rsfc_spec_cols_ = reinterpret_cast<const int32_t*>(base + off_rcols);
    d_col_bin_offsets_ = reinterpret_cast<const int64_t*>(base + off_boff);
    d_col_bin_edges_ = reinterpret_cast<const double*>(base + off_bedg);
  }
}

void LaunchEmbeddedCatCTRTransformCUDA(const CUDADeviceCatCTRPool& dev_pool,
                                       const void* d_src,
                                       int data_type,
                                       int64_t nrow,
                                       int64_t row_stride,
                                       int64_t col_stride,
                                       void* d_dst,
                                       cudaStream_t stream) {
  if (nrow <= 0) return;
  CatCTRKernelParams params{};
  params.nrow = nrow;
  params.row_stride = row_stride;
  params.col_stride = col_stride;
  params.num_raw = dev_pool.num_raw_features();
  params.out_width = params.num_raw + dev_pool.num_ctr_features();
  params.num_specs = dev_pool.num_specs();
  params.num_priors = dev_pool.num_priors();
  params.num_targets = dev_pool.num_targets();
  params.feats_per_spec = 1 + params.num_targets * params.num_priors;
  params.has_rsfc = dev_pool.has_rsfc() ? 1 : 0;
  params.global_priors = dev_pool.d_global_priors();
  params.spec_col0 = dev_pool.d_spec_col0();
  params.spec_col1 = dev_pool.d_spec_col1();
  params.rsfc_spec_offsets = dev_pool.d_rsfc_spec_offsets();
  params.rsfc_spec_cols = dev_pool.d_rsfc_spec_cols();
  params.col_bin_offsets = dev_pool.d_col_bin_offsets();
  params.col_bin_edges = dev_pool.d_col_bin_edges();
  params.table_offsets = dev_pool.d_table_offsets();
  params.table_keys = dev_pool.d_table_keys();
  params.table_counts = dev_pool.d_table_counts();
  params.table_sums = dev_pool.d_table_sums();
  params.priors = dev_pool.d_priors();

  if (data_type == C_API_DTYPE_FLOAT32) {
    DispatchEmbeddedCatCTRTransformCUDA<float>(params, d_src, d_dst, stream);
  } else {
    DispatchEmbeddedCatCTRTransformCUDA<double>(params, d_src, d_dst, stream);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
