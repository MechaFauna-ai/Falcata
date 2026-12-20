/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_feature_pool_device.hpp"

#include <Falcata/c_api.h>
#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace Falcata {

namespace {

inline size_t AlignUp16FP(size_t n) {
  return (n + 15u) & ~size_t(15u);
}

__device__ __forceinline__ uint32_t EncodeCatCodeDeviceFP(double v) {
  if (!isfinite(v) || v < 0.0) {
    return 0u;
  }
  const double r = floor(v + 0.5);
  if (r < 0.0 || r > 2147483646.0) {
    return 0u;
  }
  return static_cast<uint32_t>(static_cast<int64_t>(r)) + 1u;
}

__device__ __forceinline__ uint32_t EncodeCatCodeDeviceFP(float v) {
  if (!isfinite(v) || v < 0.0f) {
    return 0u;
  }
  const float r = floorf(v + 0.5f);
  if (r < 0.0f || r > 2147483520.0f) {
    return 0u;
  }
  return static_cast<uint32_t>(static_cast<int64_t>(r)) + 1u;
}

__device__ __forceinline__ double ClampAbsDeviceFP(double v) {
  if (isnan(v)) return v;
  if (v > EmbeddedFeaturePool::kMaxAbsValue) return EmbeddedFeaturePool::kMaxAbsValue;
  if (v < -EmbeddedFeaturePool::kMaxAbsValue) return -EmbeddedFeaturePool::kMaxAbsValue;
  return v;
}

template <typename T>
__global__ void EmbeddedFPCopyInputKernel(const T* __restrict__ src,
                                          int64_t nrow,
                                          int32_t num_in,
                                          int32_t out_width,
                                          int64_t row_stride,
                                          int64_t col_stride,
                                          T* __restrict__ dst) {
  const int64_t total = nrow * static_cast<int64_t>(num_in);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t r = idx / static_cast<int64_t>(num_in);
  const int32_t c = static_cast<int32_t>(idx - r * static_cast<int64_t>(num_in));
  dst[r * static_cast<int64_t>(out_width) + c] = src[r * row_stride + static_cast<int64_t>(c) * col_stride];
}

template <typename T>
__global__ void EmbeddedFPInteractionKernel(const T* __restrict__ src,
                                            int64_t nrow,
                                            int32_t num_in,
                                            int32_t out_width,
                                            int64_t row_stride,
                                            int64_t col_stride,
                                            int32_t num_inter,
                                            const int32_t* __restrict__ inter_col0,
                                            const int32_t* __restrict__ inter_col1,
                                            const int32_t* __restrict__ inter_op,
                                            T* __restrict__ dst) {
  const int64_t total = nrow * static_cast<int64_t>(num_inter);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t r = idx / static_cast<int64_t>(num_inter);
  const int32_t k = static_cast<int32_t>(idx - r * static_cast<int64_t>(num_inter));
  const double a = static_cast<double>(src[r * row_stride + static_cast<int64_t>(inter_col0[k]) * col_stride]);
  const double b = static_cast<double>(src[r * row_stride + static_cast<int64_t>(inter_col1[k]) * col_stride]);
  const int32_t op = inter_op[k];
  double val = nan("");
  if (isfinite(a) && isfinite(b)) {
    if (op == EmbeddedFeaturePool::kOpDiff) {
      val = a - b;
    } else if (op == EmbeddedFeaturePool::kOpSum) {
      val = a + b;
    } else if (op == EmbeddedFeaturePool::kOpProd) {
      val = a * b;
    } else {
      val = a / (fabs(b) + EmbeddedFeaturePool::kRatioEps);
    }
    if (!isfinite(val)) {
      val = nan("");
    } else {
      if (val > EmbeddedFeaturePool::kMaxAbsValue) val = EmbeddedFeaturePool::kMaxAbsValue;
      if (val < -EmbeddedFeaturePool::kMaxAbsValue) val = -EmbeddedFeaturePool::kMaxAbsValue;
    }
  }
  dst[r * static_cast<int64_t>(out_width) + static_cast<int64_t>(num_in) + k] =
      static_cast<T>(static_cast<float>(val));
}

template <typename T>
__global__ void EmbeddedFPGroupByKernel(const T* __restrict__ src,
                                        int64_t nrow,
                                        int32_t num_in,
                                        int32_t num_inter,
                                        int32_t out_width,
                                        int64_t row_stride,
                                        int64_t col_stride,
                                        int32_t num_gb,
                                        const int32_t* __restrict__ gb_cat_col,
                                        const int32_t* __restrict__ gb_num_col,
                                        const double* __restrict__ gb_global_mean,
                                        const double* __restrict__ gb_global_std,
                                        const int64_t* __restrict__ gb_table_offsets,
                                        const uint32_t* __restrict__ gb_table_keys,
                                        const double* __restrict__ gb_table_mean,
                                        const double* __restrict__ gb_table_std,
                                        T* __restrict__ dst) {
  const int64_t total = nrow * static_cast<int64_t>(num_gb);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t r = idx / static_cast<int64_t>(num_gb);
  const int32_t g = static_cast<int32_t>(idx - r * static_cast<int64_t>(num_gb));

  const T cv = src[r * row_stride + static_cast<int64_t>(gb_cat_col[g]) * col_stride];
  const double xv = static_cast<double>(src[r * row_stride + static_cast<int64_t>(gb_num_col[g]) * col_stride]);
  const uint32_t key = EncodeCatCodeDeviceFP(cv);

  const int64_t lo = gb_table_offsets[g];
  const int64_t hi = gb_table_offsets[g + 1];
  int64_t l = lo;
  int64_t h = hi;
  while (l < h) {
    const int64_t mid = l + ((h - l) >> 1);
    if (gb_table_keys[mid] < key) {
      l = mid + 1;
    } else {
      h = mid;
    }
  }
  const bool found = (l < hi && gb_table_keys[l] == key);
  const double mu = found ? gb_table_mean[l] : gb_global_mean[g];
  const double sd = found ? gb_table_std[l] : gb_global_std[g];
  double z = nan("");
  if (isfinite(xv)) {
    z = ClampAbsDeviceFP((xv - mu) / (sd + EmbeddedFeaturePool::kZScoreEps));
  }

  const int64_t out_base = r * static_cast<int64_t>(out_width) +
                           static_cast<int64_t>(num_in) + static_cast<int64_t>(num_inter) +
                           static_cast<int64_t>(g) * 3;
  dst[out_base] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(mu)));
  dst[out_base + 1] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(sd)));
  dst[out_base + 2] = static_cast<T>(static_cast<float>(z));
}

}  // namespace

CUDADeviceFeaturePool::CUDADeviceFeaturePool(const EmbeddedFeaturePool& host_pool, int device_id)
    : device_id_(device_id),
      num_input_features_(host_pool.num_input_features),
      num_generated_features_(host_pool.num_generated_features),
      num_interactions_(host_pool.num_interactions),
      num_groupby_(host_pool.num_groupby),
      groupby_prior_(host_pool.groupby_prior) {
  SetCUDADevice(device_id_, __FILE__, __LINE__);
  const size_t sz_ic0 = AlignUp16FP(host_pool.inter_col0.size() * sizeof(int32_t));
  const size_t sz_ic1 = AlignUp16FP(host_pool.inter_col1.size() * sizeof(int32_t));
  const size_t sz_iop = AlignUp16FP(host_pool.inter_op.size() * sizeof(int32_t));
  const size_t sz_gc = AlignUp16FP(host_pool.gb_cat_col.size() * sizeof(int32_t));
  const size_t sz_gn = AlignUp16FP(host_pool.gb_num_col.size() * sizeof(int32_t));
  const size_t sz_gm = AlignUp16FP(host_pool.gb_global_mean.size() * sizeof(double));
  const size_t sz_gs = AlignUp16FP(host_pool.gb_global_std.size() * sizeof(double));
  const size_t sz_off = AlignUp16FP(host_pool.gb_table_offsets.size() * sizeof(int64_t));
  const size_t sz_keys = AlignUp16FP(host_pool.gb_table_keys.size() * sizeof(uint32_t));
  const size_t sz_tm = AlignUp16FP(host_pool.gb_table_mean.size() * sizeof(double));
  const size_t sz_ts = AlignUp16FP(host_pool.gb_table_std.size() * sizeof(double));
  const size_t total_bytes =
      std::max<size_t>(16u, sz_ic0 + sz_ic1 + sz_iop + sz_gc + sz_gn + sz_gm + sz_gs + sz_off + sz_keys + sz_tm + sz_ts);

  std::vector<uint8_t> staging(total_bytes, 0u);
  size_t off = 0;
  auto pack = [&](const void* src, size_t nbytes, size_t aligned) -> size_t {
    const size_t cur = off;
    if (nbytes > 0) std::memcpy(staging.data() + cur, src, nbytes);
    off += aligned;
    return cur;
  };
  const size_t off_ic0 = pack(host_pool.inter_col0.data(), host_pool.inter_col0.size() * sizeof(int32_t), sz_ic0);
  const size_t off_ic1 = pack(host_pool.inter_col1.data(), host_pool.inter_col1.size() * sizeof(int32_t), sz_ic1);
  const size_t off_iop = pack(host_pool.inter_op.data(), host_pool.inter_op.size() * sizeof(int32_t), sz_iop);
  const size_t off_gc = pack(host_pool.gb_cat_col.data(), host_pool.gb_cat_col.size() * sizeof(int32_t), sz_gc);
  const size_t off_gn = pack(host_pool.gb_num_col.data(), host_pool.gb_num_col.size() * sizeof(int32_t), sz_gn);
  const size_t off_gm = pack(host_pool.gb_global_mean.data(), host_pool.gb_global_mean.size() * sizeof(double), sz_gm);
  const size_t off_gs = pack(host_pool.gb_global_std.data(), host_pool.gb_global_std.size() * sizeof(double), sz_gs);
  const size_t off_to =
      pack(host_pool.gb_table_offsets.data(), host_pool.gb_table_offsets.size() * sizeof(int64_t), sz_off);
  const size_t off_keys =
      pack(host_pool.gb_table_keys.data(), host_pool.gb_table_keys.size() * sizeof(uint32_t), sz_keys);
  const size_t off_tm =
      pack(host_pool.gb_table_mean.data(), host_pool.gb_table_mean.size() * sizeof(double), sz_tm);
  const size_t off_ts =
      pack(host_pool.gb_table_std.data(), host_pool.gb_table_std.size() * sizeof(double), sz_ts);

  device_buf_.Resize(total_bytes);
  CopyFromHostToCUDADevice<uint8_t>(device_buf_.RawData(), staging.data(), total_bytes, __FILE__, __LINE__);
  const uint8_t* base = device_buf_.RawDataReadOnly();
  d_inter_col0_ = reinterpret_cast<const int32_t*>(base + off_ic0);
  d_inter_col1_ = reinterpret_cast<const int32_t*>(base + off_ic1);
  d_inter_op_ = reinterpret_cast<const int32_t*>(base + off_iop);
  d_gb_cat_col_ = reinterpret_cast<const int32_t*>(base + off_gc);
  d_gb_num_col_ = reinterpret_cast<const int32_t*>(base + off_gn);
  d_gb_global_mean_ = reinterpret_cast<const double*>(base + off_gm);
  d_gb_global_std_ = reinterpret_cast<const double*>(base + off_gs);
  d_gb_table_offsets_ = reinterpret_cast<const int64_t*>(base + off_to);
  d_gb_table_keys_ = reinterpret_cast<const uint32_t*>(base + off_keys);
  d_gb_table_mean_ = reinterpret_cast<const double*>(base + off_tm);
  d_gb_table_std_ = reinterpret_cast<const double*>(base + off_ts);
}

void LaunchEmbeddedFeaturePoolTransformCUDA(const CUDADeviceFeaturePool& dev_pool,
                                            const void* d_src,
                                            int data_type,
                                            int64_t nrow,
                                            int64_t row_stride,
                                            int64_t col_stride,
                                            void* d_dst,
                                            cudaStream_t stream) {
  if (nrow <= 0) return;
  constexpr int kBlock = 256;
  const int32_t num_in = dev_pool.num_input_features();
  const int32_t out_width = dev_pool.total_augmented_features();
  const int64_t in_total = nrow * static_cast<int64_t>(num_in);
  const dim3 in_grid(static_cast<unsigned int>((in_total + kBlock - 1) / kBlock));

  if (data_type == C_API_DTYPE_FLOAT32) {
    EmbeddedFPCopyInputKernel<float><<<in_grid, kBlock, 0, stream>>>(
        reinterpret_cast<const float*>(d_src), nrow, num_in, out_width, row_stride, col_stride,
        reinterpret_cast<float*>(d_dst));
    if (dev_pool.num_interactions() > 0) {
      const int64_t tot = nrow * static_cast<int64_t>(dev_pool.num_interactions());
      const dim3 grid(static_cast<unsigned int>((tot + kBlock - 1) / kBlock));
      EmbeddedFPInteractionKernel<float><<<grid, kBlock, 0, stream>>>(
          reinterpret_cast<const float*>(d_src), nrow, num_in, out_width, row_stride, col_stride,
          dev_pool.num_interactions(), dev_pool.d_inter_col0(), dev_pool.d_inter_col1(), dev_pool.d_inter_op(),
          reinterpret_cast<float*>(d_dst));
    }
    if (dev_pool.num_groupby() > 0) {
      const int64_t tot = nrow * static_cast<int64_t>(dev_pool.num_groupby());
      const dim3 grid(static_cast<unsigned int>((tot + kBlock - 1) / kBlock));
      EmbeddedFPGroupByKernel<float><<<grid, kBlock, 0, stream>>>(
          reinterpret_cast<const float*>(d_src), nrow, num_in, dev_pool.num_interactions(), out_width, row_stride,
          col_stride, dev_pool.num_groupby(), dev_pool.d_gb_cat_col(), dev_pool.d_gb_num_col(),
          dev_pool.d_gb_global_mean(), dev_pool.d_gb_global_std(), dev_pool.d_gb_table_offsets(),
          dev_pool.d_gb_table_keys(), dev_pool.d_gb_table_mean(), dev_pool.d_gb_table_std(),
          reinterpret_cast<float*>(d_dst));
    }
  } else {
    EmbeddedFPCopyInputKernel<double><<<in_grid, kBlock, 0, stream>>>(
        reinterpret_cast<const double*>(d_src), nrow, num_in, out_width, row_stride, col_stride,
        reinterpret_cast<double*>(d_dst));
    if (dev_pool.num_interactions() > 0) {
      const int64_t tot = nrow * static_cast<int64_t>(dev_pool.num_interactions());
      const dim3 grid(static_cast<unsigned int>((tot + kBlock - 1) / kBlock));
      EmbeddedFPInteractionKernel<double><<<grid, kBlock, 0, stream>>>(
          reinterpret_cast<const double*>(d_src), nrow, num_in, out_width, row_stride, col_stride,
          dev_pool.num_interactions(), dev_pool.d_inter_col0(), dev_pool.d_inter_col1(), dev_pool.d_inter_op(),
          reinterpret_cast<double*>(d_dst));
    }
    if (dev_pool.num_groupby() > 0) {
      const int64_t tot = nrow * static_cast<int64_t>(dev_pool.num_groupby());
      const dim3 grid(static_cast<unsigned int>((tot + kBlock - 1) / kBlock));
      EmbeddedFPGroupByKernel<double><<<grid, kBlock, 0, stream>>>(
          reinterpret_cast<const double*>(d_src), nrow, num_in, dev_pool.num_interactions(), out_width, row_stride,
          col_stride, dev_pool.num_groupby(), dev_pool.d_gb_cat_col(), dev_pool.d_gb_num_col(),
          dev_pool.d_gb_global_mean(), dev_pool.d_gb_global_std(), dev_pool.d_gb_table_offsets(),
          dev_pool.d_gb_table_keys(), dev_pool.d_gb_table_mean(), dev_pool.d_gb_table_std(),
          reinterpret_cast<double*>(d_dst));
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
