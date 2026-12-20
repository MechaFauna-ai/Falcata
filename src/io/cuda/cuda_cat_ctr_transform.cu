/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_cat_ctr_device.hpp"

#include <Falcata/c_api.h>
#include <Falcata/cuda/cuda_utils.hu>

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

template <typename T>
__global__ void EmbeddedCatCTRCopyRawKernel(const T* __restrict__ src,
                                            int64_t nrow,
                                            int32_t num_raw,
                                            int32_t out_width,
                                            int64_t row_stride,
                                            int64_t col_stride,
                                            T* __restrict__ dst) {
  const int64_t total = nrow * static_cast<int64_t>(num_raw);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t r = idx / static_cast<int64_t>(num_raw);
  const int32_t c = static_cast<int32_t>(idx - r * static_cast<int64_t>(num_raw));
  dst[r * static_cast<int64_t>(out_width) + c] = src[r * row_stride + static_cast<int64_t>(c) * col_stride];
}

template <typename T>
__global__ void EmbeddedCatCTRLookupKernel(const T* __restrict__ src,
                                           int64_t nrow,
                                           int32_t num_raw,
                                           int32_t out_width,
                                           int64_t row_stride,
                                           int64_t col_stride,
                                           int32_t num_specs,
                                           int32_t num_priors,
                                           int32_t num_targets,
                                           const double* __restrict__ global_priors,
                                           const int32_t* __restrict__ spec_col0,
                                           const int32_t* __restrict__ spec_col1,
                                           const int64_t* __restrict__ table_offsets,
                                           const uint64_t* __restrict__ table_keys,
                                           const float* __restrict__ table_counts,
                                           const float* __restrict__ table_sums,
                                           const double* __restrict__ priors,
                                           T* __restrict__ dst) {
  const int64_t total = nrow * static_cast<int64_t>(num_specs);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t r = idx / static_cast<int64_t>(num_specs);
  const int32_t s = static_cast<int32_t>(idx - r * static_cast<int64_t>(num_specs));

  const int32_t c0 = spec_col0[s];
  const int32_t c1 = spec_col1[s];
  const double v0 = static_cast<double>(src[r * row_stride + static_cast<int64_t>(c0) * col_stride]);
  const uint32_t k0 = EncodeCatCodeDevice(v0);
  uint64_t key = static_cast<uint64_t>(k0);
  if (c1 >= 0) {
    const double v1 = static_cast<double>(src[r * row_stride + static_cast<int64_t>(c1) * col_stride]);
    const uint32_t k1 = EncodeCatCodeDevice(v1);
    key = (static_cast<uint64_t>(k0) << 32) | static_cast<uint64_t>(k1);
  }

  const int64_t lo = table_offsets[s];
  const int64_t hi = table_offsets[s + 1];
  int64_t l = lo;
  int64_t h = hi;
  while (l < h) {
    const int64_t mid = l + ((h - l) >> 1);
    if (table_keys[mid] < key) {
      l = mid + 1;
    } else {
      h = mid;
    }
  }
  const bool found = (l < hi && table_keys[l] == key);
  const double cnt = found ? static_cast<double>(table_counts[l]) : 0.0;

  const int32_t feats_per_spec = 1 + num_targets * num_priors;
  const int64_t out_base = r * static_cast<int64_t>(out_width) +
                           static_cast<int64_t>(num_raw) + static_cast<int64_t>(s) * feats_per_spec;
  dst[out_base] = static_cast<T>(static_cast<float>(log1p(cnt)));
  const int64_t sum_base = found ? (l * static_cast<int64_t>(num_targets)) : 0;
  int32_t off = 1;
  for (int32_t t = 0; t < num_targets; ++t) {
    const double sum_y = found ? static_cast<double>(table_sums[sum_base + t]) : 0.0;
    const double gp = global_priors[t];
    for (int32_t p = 0; p < num_priors; ++p) {
      const double a = priors[p];
      dst[out_base + off++] = static_cast<T>(static_cast<float>((sum_y + a * gp) / (cnt + a)));
    }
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
  const size_t total_bytes = sz_c0 + sz_c1 + sz_off + sz_keys + sz_cnt + sz_sum + sz_pr + sz_gp;

  std::vector<uint8_t> staging(total_bytes, 0u);
  size_t off = 0;
  const size_t off_c0 = off;
  std::memcpy(staging.data() + off, host_pool.spec_col0.data(), host_pool.spec_col0.size() * sizeof(int32_t));
  off += sz_c0;
  const size_t off_c1 = off;
  std::memcpy(staging.data() + off, host_pool.spec_col1.data(), host_pool.spec_col1.size() * sizeof(int32_t));
  off += sz_c1;
  const size_t off_to = off;
  std::memcpy(staging.data() + off, host_pool.table_offsets.data(), host_pool.table_offsets.size() * sizeof(int64_t));
  off += sz_off;
  const size_t off_keys = off;
  if (!host_pool.table_keys.empty()) {
    std::memcpy(staging.data() + off, host_pool.table_keys.data(), host_pool.table_keys.size() * sizeof(uint64_t));
  }
  off += sz_keys;
  const size_t off_cnt = off;
  if (!host_pool.table_counts.empty()) {
    std::memcpy(staging.data() + off, host_pool.table_counts.data(), host_pool.table_counts.size() * sizeof(float));
  }
  off += sz_cnt;
  const size_t off_sum = off;
  if (!host_pool.table_sums.empty()) {
    std::memcpy(staging.data() + off, host_pool.table_sums.data(), host_pool.table_sums.size() * sizeof(float));
  }
  off += sz_sum;
  const size_t off_pr = off;
  std::memcpy(staging.data() + off, host_pool.priors.data(), host_pool.priors.size() * sizeof(double));
  off += sz_pr;
  const size_t off_gp = off;
  std::memcpy(staging.data() + off, host_pool.global_priors.data(), host_pool.global_priors.size() * sizeof(double));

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
  constexpr int kBlock = 256;
  const int32_t num_raw = dev_pool.num_raw_features();
  const int32_t out_width = num_raw + dev_pool.num_ctr_features();
  const int64_t raw_total = nrow * static_cast<int64_t>(num_raw);
  const int64_t ctr_total = nrow * static_cast<int64_t>(dev_pool.num_specs());
  const dim3 raw_grid(static_cast<unsigned int>((raw_total + kBlock - 1) / kBlock));
  const dim3 ctr_grid(static_cast<unsigned int>((ctr_total + kBlock - 1) / kBlock));

  if (data_type == C_API_DTYPE_FLOAT32) {
    EmbeddedCatCTRCopyRawKernel<float><<<raw_grid, kBlock, 0, stream>>>(
        reinterpret_cast<const float*>(d_src), nrow, num_raw, out_width, row_stride, col_stride,
        reinterpret_cast<float*>(d_dst));
    EmbeddedCatCTRLookupKernel<float><<<ctr_grid, kBlock, 0, stream>>>(
        reinterpret_cast<const float*>(d_src), nrow, num_raw, out_width, row_stride, col_stride,
        dev_pool.num_specs(), dev_pool.num_priors(), dev_pool.num_targets(), dev_pool.d_global_priors(),
        dev_pool.d_spec_col0(), dev_pool.d_spec_col1(), dev_pool.d_table_offsets(),
        dev_pool.d_table_keys(), dev_pool.d_table_counts(), dev_pool.d_table_sums(),
        dev_pool.d_priors(), reinterpret_cast<float*>(d_dst));
  } else {
    EmbeddedCatCTRCopyRawKernel<double><<<raw_grid, kBlock, 0, stream>>>(
        reinterpret_cast<const double*>(d_src), nrow, num_raw, out_width, row_stride, col_stride,
        reinterpret_cast<double*>(d_dst));
    EmbeddedCatCTRLookupKernel<double><<<ctr_grid, kBlock, 0, stream>>>(
        reinterpret_cast<const double*>(d_src), nrow, num_raw, out_width, row_stride, col_stride,
        dev_pool.num_specs(), dev_pool.num_priors(), dev_pool.num_targets(), dev_pool.d_global_priors(),
        dev_pool.d_spec_col0(), dev_pool.d_spec_col1(), dev_pool.d_table_offsets(),
        dev_pool.d_table_keys(), dev_pool.d_table_counts(), dev_pool.d_table_sums(),
        dev_pool.d_priors(), reinterpret_cast<double*>(d_dst));
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
