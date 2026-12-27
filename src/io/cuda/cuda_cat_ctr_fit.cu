/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/c_api.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "../cat_ctr_transform.hpp"

namespace Falcata {

namespace {

constexpr int kCTRBlock = 256;

struct DoubleAdd {
  __host__ __device__ __forceinline__ double operator()(double a, double b) const {
    return a + b;
  }
};

struct Double2Add {
  __host__ __device__ __forceinline__ double2 operator()(const double2& a, const double2& b) const {
    return make_double2(a.x + b.x, a.y + b.y);
  }
};

struct ScopedCTRDeviceGuard {
  int prev_dev = -1;
  bool switched = false;
  explicit ScopedCTRDeviceGuard(int target_dev) {
    int cur = -1;
    if (cudaGetDevice(&cur) == cudaSuccess) {
      prev_dev = cur;
    }
    if (cur != target_dev) {
      CUDASUCCESS_OR_FATAL(cudaSetDevice(target_dev));
      switched = true;
    }
  }
  ~ScopedCTRDeviceGuard() noexcept {
    if (switched && prev_dev >= 0) {
      (void)cudaSetDevice(prev_dev);
    }
  }
};

__global__ void PackSpecKeysKernel(const uint32_t* __restrict__ col_a,
                                   const uint32_t* __restrict__ col_b,
                                   int32_t nrow,
                                   uint64_t* __restrict__ out_keys,
                                   int32_t* __restrict__ out_rows) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const uint64_t ka = static_cast<uint64_t>(col_a[i]);
  out_keys[i] = (col_b != nullptr) ? ((ka << 32) | static_cast<uint64_t>(col_b[i])) : ka;
  out_rows[i] = i;
}

__global__ void MarkSegmentHeadsKernel(const uint64_t* __restrict__ sorted_keys,
                                       int32_t nrow,
                                       uint32_t* __restrict__ is_head) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  is_head[i] = (i == 0 || sorted_keys[i] != sorted_keys[i - 1]) ? 1u : 0u;
}

__global__ void ScatterUIDAndKeysKernel(const uint64_t* __restrict__ sorted_keys,
                                        const int32_t* __restrict__ sorted_rows,
                                        const uint32_t* __restrict__ is_head,
                                        const uint32_t* __restrict__ inclusive_uid,
                                        int32_t nrow,
                                        uint32_t* __restrict__ row_uid,
                                        uint32_t* __restrict__ sorted_uid,
                                        uint64_t* __restrict__ uniq_keys) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const uint32_t u = inclusive_uid[i] - 1u;
  sorted_uid[i] = u;
  row_uid[sorted_rows[i]] = u;
  if (is_head[i] != 0u) {
    uniq_keys[u] = sorted_keys[i];
  }
}

__global__ void GatherScalarWAndWYKernel(const int32_t* __restrict__ sorted_rows,
                                         const double* __restrict__ y,
                                         const double* __restrict__ w,
                                         int32_t nrow,
                                         double2* __restrict__ out_pair) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const int32_t r = sorted_rows[i];
  const double wi = (w != nullptr) ? w[r] : 1.0;
  out_pair[i] = make_double2(wi, wi * y[r]);
}

__global__ void UnpackScalarUniqTableKernel(const double2* __restrict__ uniq_pair,
                                            int32_t n_uniq,
                                            float* __restrict__ out_counts,
                                            float* __restrict__ out_sums) {
  const int32_t u = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (u >= n_uniq) return;
  out_counts[u] = static_cast<float>(uniq_pair[u].x);
  out_sums[u] = static_cast<float>(uniq_pair[u].y);
}

__global__ void GatherWeightsKernel(const int32_t* __restrict__ sorted_rows,
                                    const double* __restrict__ w,
                                    int32_t nrow,
                                    double* __restrict__ out_w) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  out_w[i] = (w != nullptr) ? w[sorted_rows[i]] : 1.0;
}

__global__ void GatherClassWeightKernel(const int32_t* __restrict__ sorted_rows,
                                        const int32_t* __restrict__ y_cls,
                                        const double* __restrict__ w,
                                        int32_t target_cls,
                                        int32_t nrow,
                                        double* __restrict__ out_wy) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const int32_t r = sorted_rows[i];
  const double wi = (w != nullptr) ? w[r] : 1.0;
  out_wy[i] = (y_cls[r] == target_cls) ? wi : 0.0;
}

__global__ void DoubleToFloatKernel(const double* __restrict__ src, int32_t n, float* __restrict__ dst) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  dst[i] = static_cast<float>(src[i]);
}

__global__ void ScatterClassSumToRowMajorKernel(const double* __restrict__ src_u,
                                                int32_t n_uniq,
                                                int32_t nt,
                                                int32_t t,
                                                float* __restrict__ dst_row_major) {
  const int32_t u = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (u >= n_uniq) return;
  dst_row_major[static_cast<size_t>(u) * static_cast<size_t>(nt) + static_cast<size_t>(t)] =
      static_cast<float>(src_u[u]);
}

__global__ void PackCompositeKeyKernel(const uint32_t* __restrict__ row_uid,
                                       const uint32_t* __restrict__ inv_perm,
                                       int32_t nrow,
                                       uint64_t* __restrict__ out_comp,
                                       int32_t* __restrict__ out_rows) {
  const int32_t r = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (r >= nrow) return;
  out_comp[r] = (static_cast<uint64_t>(row_uid[r]) << 32) | static_cast<uint64_t>(inv_perm[r]);
  out_rows[r] = r;
}

__global__ void UnpackSegUIDKernel(const uint64_t* __restrict__ comp_sorted,
                                   int32_t nrow,
                                   uint32_t* __restrict__ out_seg_uid) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  out_seg_uid[i] = static_cast<uint32_t>(comp_sorted[i] >> 32);
}

__device__ __forceinline__ double ComputeSmoothedCTROTSDevice(double ps, double pc, double a, double gp) {
  if (a <= 1e100) {
    return (ps + a * gp) / (pc + a);
  }
  if (!(pc > 0.0)) {
    return gp;
  }
  const double t = pc / a;
  if (!isfinite(t) || t <= 0.0) {
    return gp;
  }
  const double inv = 1.0 / (1.0 + t);
  return (t * inv) * (ps / pc) + inv * gp;
}

template <typename OUT_T>
__global__ void WriteScalarOTSKernel(const uint32_t* __restrict__ seg_uid,
                                     const int32_t* __restrict__ perm_rows,
                                     const double2* __restrict__ prior_pair,
                                     const float* __restrict__ uniq_counts,
                                     const double* __restrict__ priors,
                                     int32_t n_priors,
                                     double global_prior,
                                     int32_t nrow,
                                     int32_t group_width,
                                     int32_t spec_col_offset,
                                     OUT_T* __restrict__ out_ctr) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const int32_t r = perm_rows[i];
  const uint32_t u = seg_uid[i];
  const double pc = prior_pair[i].x;
  const double ps = prior_pair[i].y;
  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(group_width) +
                      static_cast<size_t>(spec_col_offset);
  out_ctr[base] = static_cast<OUT_T>(log1p(static_cast<double>(uniq_counts[u])));
  for (int32_t pi = 0; pi < n_priors; ++pi) {
    const double a = priors[pi];
    out_ctr[base + 1 + static_cast<size_t>(pi)] = static_cast<OUT_T>(ComputeSmoothedCTROTSDevice(ps, pc, a, global_prior));
  }
}

template <typename OUT_T>
__global__ void WriteMulticlassFreqKernel(const uint32_t* __restrict__ seg_uid,
                                          const int32_t* __restrict__ perm_rows,
                                          const float* __restrict__ uniq_counts,
                                          int32_t nrow,
                                          int32_t group_width,
                                          int32_t spec_col_offset,
                                          OUT_T* __restrict__ out_ctr) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const int32_t r = perm_rows[i];
  const uint32_t u = seg_uid[i];
  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(group_width) +
                      static_cast<size_t>(spec_col_offset);
  out_ctr[base] = static_cast<OUT_T>(log1p(static_cast<double>(uniq_counts[u])));
}

template <typename OUT_T>
__global__ void WriteMulticlassChannelOTSKernel(const int32_t* __restrict__ perm_rows,
                                                const double* __restrict__ prior_cnt,
                                                const double* __restrict__ prior_sum_t,
                                                const double* __restrict__ causal_gp_t_by_row,
                                                const double* __restrict__ priors,
                                                int32_t n_priors,
                                                int32_t target_idx,
                                                int32_t nrow,
                                                int32_t group_width,
                                                int32_t spec_col_offset,
                                                OUT_T* __restrict__ out_ctr) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const int32_t r = perm_rows[i];
  const double pc = prior_cnt[i];
  const double ps = prior_sum_t[i];
  const double gp = causal_gp_t_by_row[r];
  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(group_width) +
                      static_cast<size_t>(spec_col_offset) + 1u +
                      static_cast<size_t>(target_idx) * static_cast<size_t>(n_priors);
  for (int32_t pi = 0; pi < n_priors; ++pi) {
    const double a = priors[pi];
    out_ctr[base + static_cast<size_t>(pi)] = static_cast<OUT_T>(ComputeSmoothedCTROTSDevice(ps, pc, a, gp));
  }
}

__global__ void ComputeCausalGlobalPriorChannelKernel(const int32_t* __restrict__ perm_order,
                                                      const double* __restrict__ prefix_global_w,
                                                      const double* __restrict__ prefix_global_s_t,
                                                      int32_t nt,
                                                      int32_t nrow,
                                                      double* __restrict__ out_gp_by_row) {
  const int32_t pos = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (pos >= nrow) return;
  const int32_t r = perm_order[pos];
  out_gp_by_row[r] = (prefix_global_s_t[pos] + 1.0) / (prefix_global_w[pos] + static_cast<double>(nt));
}

template <typename OUT_T>
void CopyGroupToHostOut(const OUT_T* host_group,
                        int64_t nrow,
                        int32_t group_width,
                        int32_t out_width,
                        int32_t col_dst_off,
                        bool average_mode,
                        int perm_idx,
                        double inv_perms,
                        int nthreads,
                        void* dst_void) {
  OUT_T* dst = reinterpret_cast<OUT_T*>(dst_void);
  const int cp_threads = (nrow >= 2048) ? nthreads : 1;
  (void)cp_threads;
  #pragma omp parallel for num_threads(cp_threads) schedule(static)
  for (int64_t r = 0; r < nrow; ++r) {
    const OUT_T* src_r = host_group + static_cast<size_t>(r) * static_cast<size_t>(group_width);
    OUT_T* dst_r = dst + static_cast<size_t>(r) * static_cast<size_t>(out_width) + static_cast<size_t>(col_dst_off);
    if (!average_mode) {
      std::memcpy(dst_r, src_r, static_cast<size_t>(group_width) * sizeof(OUT_T));
    } else if (perm_idx == 0) {
      // Feature 0 of every spec is log1p(full_count) (unscaled); target stats are averaged by inv_perms.
      // Caller handles scaling per column below.
      for (int32_t j = 0; j < group_width; ++j) {
        dst_r[j] = static_cast<OUT_T>(static_cast<double>(src_r[j]) * inv_perms);
      }
    } else {
      for (int32_t j = 0; j < group_width; ++j) {
        dst_r[j] = static_cast<OUT_T>(static_cast<double>(dst_r[j]) + static_cast<double>(src_r[j]) * inv_perms);
      }
    }
  }
}

__global__ void AccumulatePermAvgKernel(const double* __restrict__ src,
                                        size_t n_elems,
                                        int32_t g_width,
                                        int32_t feats_per_spec,
                                        int is_first_perm,
                                        double* __restrict__ acc) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                     static_cast<size_t>(threadIdx.x);
  const size_t step = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = idx; i < n_elems; i += step) {
    if (is_first_perm != 0) {
      acc[i] = src[i];
    } else {
      const int32_t col = static_cast<int32_t>(i % static_cast<size_t>(g_width));
      if (col % feats_per_spec != 0) {
        acc[i] += src[i];
      }
    }
  }
}

template <typename OUT_T>
__global__ void FinalizePermAvgKernel(const double* __restrict__ acc,
                                      size_t n_elems,
                                      int32_t g_width,
                                      int32_t feats_per_spec,
                                      double inv_perms,
                                      OUT_T* __restrict__ dst) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                     static_cast<size_t>(threadIdx.x);
  const size_t step = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = idx; i < n_elems; i += step) {
    const int32_t col = static_cast<int32_t>(i % static_cast<size_t>(g_width));
    const double val = (col % feats_per_spec == 0) ? acc[i] : (acc[i] * inv_perms);
    dst[i] = static_cast<OUT_T>(val);
  }
}

void EnsureTempStorage(CUDAVector<uint8_t>* buf, size_t needed) {
  const size_t sz = std::max<size_t>(needed, 16u);
  if (buf->Size() < sz) {
    buf->ResizeDiscard(sz);
  }
}

}  // namespace

void FitCatCTROrderedPermsCUDA(
    const std::vector<std::vector<uint32_t>>& encoded_cols,
    const std::vector<std::pair<int32_t, int32_t>>& spec_local_pairs,
    int64_t nrow_i64,
    int32_t nt,
    bool is_multiclass,
    const double* y,
    const std::vector<int32_t>& y_cls,
    const double* sample_weight,
    const std::vector<double>& global_priors,
    const std::vector<double>& eff_priors,
    const std::vector<std::vector<int64_t>>& perms,
    int gpu_device_id,
    int num_threads,
    int out_dtype,
    int32_t out_width,
    int32_t ctr_col_offset,
    bool average_into_first,
    void* const* out_perms,
    std::vector<std::vector<uint64_t>>* spec_keys,
    std::vector<std::vector<float>>* spec_counts,
    std::vector<std::vector<float>>* spec_sums) {
  if (nrow_i64 <= 0 || spec_local_pairs.empty()) {
    return;
  }
  if (nrow_i64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("GPU Ordered Target Statistics requires nrow <= INT32_MAX, got %" PRId64, nrow_i64);
  }
  const int32_t nrow = static_cast<int32_t>(nrow_i64);
  const int32_t num_specs = static_cast<int32_t>(spec_local_pairs.size());
  const int32_t n_priors = static_cast<int32_t>(eff_priors.size());
  const int32_t feats_per_spec = 1 + nt * n_priors;
  const int32_t n_perms = static_cast<int32_t>(perms.size());
  const int dev = (gpu_device_id >= 0) ? gpu_device_id : 0;
  ScopedCTRDeviceGuard dev_guard(dev);

  const int blocks_n = (nrow + kCTRBlock - 1) / kCTRBlock;

  // Upload encoded categorical columns [C * nrow] once.
  const size_t C = encoded_cols.size();
  CUDAVector<uint32_t> d_encoded_cols(C * static_cast<size_t>(nrow));
  for (size_t ci = 0; ci < C; ++ci) {
    CopyFromHostToCUDADevice<uint32_t>(
        d_encoded_cols.RawData() + ci * static_cast<size_t>(nrow),
        encoded_cols[ci].data(), static_cast<size_t>(nrow), __FILE__, __LINE__);
  }

  // Upload labels, optional weights, and priors.
  CUDAVector<double> d_y;
  CUDAVector<int32_t> d_y_cls;
  if (is_multiclass) {
    d_y_cls.InitFromHostVector(y_cls);
  } else {
    d_y.Resize(static_cast<size_t>(nrow));
    CopyFromHostToCUDADevice<double>(d_y.RawData(), y, static_cast<size_t>(nrow), __FILE__, __LINE__);
  }
  CUDAVector<double> d_w;
  if (sample_weight != nullptr) {
    d_w.Resize(static_cast<size_t>(nrow));
    CopyFromHostToCUDADevice<double>(d_w.RawData(), sample_weight, static_cast<size_t>(nrow), __FILE__, __LINE__);
  }
  CUDAVector<double> d_priors;
  d_priors.InitFromHostVector(eff_priors);

  // Reusable GPU workspaces.
  CUDAVector<uint64_t> d_keys_in(static_cast<size_t>(nrow));
  CUDAVector<uint64_t> d_keys_sorted(static_cast<size_t>(nrow));
  CUDAVector<int32_t> d_rows_in(static_cast<size_t>(nrow));
  CUDAVector<int32_t> d_rows_sorted(static_cast<size_t>(nrow));
  CUDAVector<uint32_t> d_is_head(static_cast<size_t>(nrow));
  CUDAVector<uint32_t> d_uid_incl(static_cast<size_t>(nrow));
  CUDAVector<uint32_t> d_sorted_uid(static_cast<size_t>(nrow));
  CUDAVector<uint32_t> d_uniq_uid_out(static_cast<size_t>(nrow));
  CUDAVector<uint64_t> d_uniq_keys(static_cast<size_t>(nrow));
  CUDAVector<int32_t> d_num_runs(1);
  CUDAVector<uint8_t> d_cub_temp;

  // Per-spec retained device buffers for Phase 2 (only row_uid and uniq_counts).
  const bool need_ots = (out_perms != nullptr && n_perms > 0);
  std::vector<CUDAVector<uint32_t>> d_spec_row_uid(need_ots ? static_cast<size_t>(num_specs) : 0u);
  std::vector<CUDAVector<float>> d_spec_uniq_counts(need_ots ? static_cast<size_t>(num_specs) : 0u);

  // Scalar (nt == 1) vs multiclass (nt >= 2) reduction scratch.
  CUDAVector<double2> d_pair_in;
  CUDAVector<double2> d_pair_out;
  CUDAVector<double> d_dbl_in;
  CUDAVector<double> d_dbl_out;
  CUDAVector<double> d_prior_cnt;
  CUDAVector<float> d_uniq_counts_tmp(static_cast<size_t>(nrow));
  CUDAVector<float> d_uniq_sums_tmp(static_cast<size_t>(nrow) * static_cast<size_t>(nt));
  if (!is_multiclass) {
    d_pair_in.Resize(static_cast<size_t>(nrow));
    d_pair_out.Resize(static_cast<size_t>(nrow));
  } else {
    d_dbl_in.Resize(static_cast<size_t>(nrow));
    d_dbl_out.Resize(static_cast<size_t>(nrow));
    d_prior_cnt.Resize(static_cast<size_t>(nrow));
  }

  // Phase 1: Build exact full-data sorted lookup tables + dense per-row category UIDs on GPU.
  for (int32_t s = 0; s < num_specs; ++s) {
    const int32_t la = spec_local_pairs[static_cast<size_t>(s)].first;
    const int32_t lb = spec_local_pairs[static_cast<size_t>(s)].second;
    const uint32_t* col_a = d_encoded_cols.RawDataReadOnly() + static_cast<size_t>(la) * static_cast<size_t>(nrow);
    const uint32_t* col_b =
        (lb >= 0) ? (d_encoded_cols.RawDataReadOnly() + static_cast<size_t>(lb) * static_cast<size_t>(nrow)) : nullptr;

    PackSpecKeysKernel<<<blocks_n, kCTRBlock>>>(col_a, col_b, nrow, d_keys_in.RawData(), d_rows_in.RawData());

    size_t temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        nullptr, temp_bytes, d_keys_in.RawDataReadOnly(), d_keys_sorted.RawData(),
        d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), nrow));
    EnsureTempStorage(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        d_cub_temp.RawData(), temp_bytes, d_keys_in.RawDataReadOnly(), d_keys_sorted.RawData(),
        d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), nrow));

    MarkSegmentHeadsKernel<<<blocks_n, kCTRBlock>>>(d_keys_sorted.RawDataReadOnly(), nrow, d_is_head.RawData());
    temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
        nullptr, temp_bytes, d_is_head.RawDataReadOnly(), d_uid_incl.RawData(), nrow));
    EnsureTempStorage(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
        d_cub_temp.RawData(), temp_bytes, d_is_head.RawDataReadOnly(), d_uid_incl.RawData(), nrow));

    uint32_t n_uniq_u32 = 0;
    CopyFromCUDADeviceToHost<uint32_t>(&n_uniq_u32, d_uid_incl.RawDataReadOnly() + (nrow - 1), 1, __FILE__, __LINE__);
    const int32_t n_uniq = static_cast<int32_t>(n_uniq_u32);
    const int blocks_u = (n_uniq + kCTRBlock - 1) / kCTRBlock;

    CUDAVector<uint32_t> tmp_row_uid;
    uint32_t* row_uid_ptr = nullptr;
    if (need_ots) {
      d_spec_row_uid[static_cast<size_t>(s)].Resize(static_cast<size_t>(nrow));
      row_uid_ptr = d_spec_row_uid[static_cast<size_t>(s)].RawData();
    } else {
      tmp_row_uid.Resize(static_cast<size_t>(nrow));
      row_uid_ptr = tmp_row_uid.RawData();
    }

    ScatterUIDAndKeysKernel<<<blocks_n, kCTRBlock>>>(
        d_keys_sorted.RawDataReadOnly(), d_rows_sorted.RawDataReadOnly(),
        d_is_head.RawDataReadOnly(), d_uid_incl.RawDataReadOnly(),
        nrow, row_uid_ptr, d_sorted_uid.RawData(), d_uniq_keys.RawData());

    if (!is_multiclass) {
      GatherScalarWAndWYKernel<<<blocks_n, kCTRBlock>>>(
          d_rows_sorted.RawDataReadOnly(), d_y.RawDataReadOnly(),
          (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
          nrow, d_pair_in.RawData());
      temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
          nullptr, temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
          d_pair_in.RawDataReadOnly(), d_pair_out.RawData(), d_num_runs.RawData(), Double2Add{}, nrow));
      EnsureTempStorage(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
          d_cub_temp.RawData(), temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
          d_pair_in.RawDataReadOnly(), d_pair_out.RawData(), d_num_runs.RawData(), Double2Add{}, nrow));
      UnpackScalarUniqTableKernel<<<blocks_u, kCTRBlock>>>(
          d_pair_out.RawDataReadOnly(), n_uniq, d_uniq_counts_tmp.RawData(), d_uniq_sums_tmp.RawData());
    } else {
      GatherWeightsKernel<<<blocks_n, kCTRBlock>>>(
          d_rows_sorted.RawDataReadOnly(),
          (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
          nrow, d_dbl_in.RawData());
      temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
          nullptr, temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
          d_dbl_in.RawDataReadOnly(), d_dbl_out.RawData(), d_num_runs.RawData(), DoubleAdd{}, nrow));
      EnsureTempStorage(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
          d_cub_temp.RawData(), temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
          d_dbl_in.RawDataReadOnly(), d_dbl_out.RawData(), d_num_runs.RawData(), DoubleAdd{}, nrow));
      DoubleToFloatKernel<<<blocks_u, kCTRBlock>>>(d_dbl_out.RawDataReadOnly(), n_uniq, d_uniq_counts_tmp.RawData());

      for (int32_t t = 0; t < nt; ++t) {
        GatherClassWeightKernel<<<blocks_n, kCTRBlock>>>(
            d_rows_sorted.RawDataReadOnly(), d_y_cls.RawDataReadOnly(),
            (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
            t, nrow, d_dbl_in.RawData());
        CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
            d_cub_temp.RawData(), temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
            d_dbl_in.RawDataReadOnly(), d_dbl_out.RawData(), d_num_runs.RawData(), DoubleAdd{}, nrow));
        ScatterClassSumToRowMajorKernel<<<blocks_u, kCTRBlock>>>(
            d_dbl_out.RawDataReadOnly(), n_uniq, nt, t, d_uniq_sums_tmp.RawData());
      }
    }

    auto& out_k = (*spec_keys)[static_cast<size_t>(s)];
    auto& out_c = (*spec_counts)[static_cast<size_t>(s)];
    auto& out_s = (*spec_sums)[static_cast<size_t>(s)];
    out_k.resize(static_cast<size_t>(n_uniq));
    out_c.resize(static_cast<size_t>(n_uniq));
    out_s.resize(static_cast<size_t>(n_uniq) * static_cast<size_t>(nt));
    CopyFromCUDADeviceToHost<uint64_t>(out_k.data(), d_uniq_keys.RawDataReadOnly(),
                                       static_cast<size_t>(n_uniq), __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<float>(out_c.data(), d_uniq_counts_tmp.RawDataReadOnly(),
                                    static_cast<size_t>(n_uniq), __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<float>(out_s.data(), d_uniq_sums_tmp.RawDataReadOnly(),
                                    static_cast<size_t>(n_uniq) * static_cast<size_t>(nt), __FILE__, __LINE__);

    if (need_ots) {
      d_spec_uniq_counts[static_cast<size_t>(s)].Resize(static_cast<size_t>(n_uniq));
      CopyFromCUDADeviceToCUDADevice<float>(
          d_spec_uniq_counts[static_cast<size_t>(s)].RawData(),
          d_uniq_counts_tmp.RawDataReadOnly(), static_cast<size_t>(n_uniq), __FILE__, __LINE__);
    }
  }

  if (!need_ots) {
    return;
  }

  // Phase 2: Compute strictly causal Ordered Target Statistics for every permutation p via
  // GPU radix sort on (uid << 32 | perm_rank) + CUB segmented exclusive prefix scan.
  const size_t elem_bytes = (out_dtype == C_API_DTYPE_FLOAT32) ? sizeof(float) : sizeof(double);
  const bool gpu_avg_f64 = (average_into_first && n_perms > 1);
  // Keep total GPU group scratch (d_group_out + optional d_group_avg) within 256 MiB.
  const size_t work_elem_bytes = gpu_avg_f64 ? sizeof(double) : elem_bytes;
  const size_t max_group_bytes = gpu_avg_f64 ? (size_t(128) << 20) : (size_t(256) << 20);
  const size_t spec_bytes = static_cast<size_t>(nrow) * static_cast<size_t>(feats_per_spec) * work_elem_bytes;
  const int32_t max_specs_per_group =
      std::max<int32_t>(1, static_cast<int32_t>(std::min<size_t>(
                               static_cast<size_t>(num_specs),
                               std::max<size_t>(1u, max_group_bytes / std::max<size_t>(spec_bytes, 1u)))));
  const size_t max_group_elems = static_cast<size_t>(nrow) *
                                 static_cast<size_t>(max_specs_per_group) *
                                 static_cast<size_t>(feats_per_spec);

  CUDAVector<uint32_t> d_inv_perm(static_cast<size_t>(nrow));
  CUDAVector<int32_t> d_perm_order;
  CUDAVector<double> d_prefix_gw;
  CUDAVector<double> d_prefix_gs;
  CUDAVector<double> d_causal_gp_by_row;
  if (is_multiclass) {
    d_perm_order.Resize(static_cast<size_t>(nrow));
    d_prefix_gw.Resize(static_cast<size_t>(nrow));
    d_prefix_gs.Resize(static_cast<size_t>(nrow));
    d_causal_gp_by_row.Resize(static_cast<size_t>(nrow) * static_cast<size_t>(nt));
  }

  CUDAVector<uint8_t> d_group_out(max_group_elems * work_elem_bytes);
  std::vector<uint8_t> h_group_out(max_group_elems * elem_bytes);
  CUDAVector<double> d_group_avg;
  if (gpu_avg_f64) {
    d_group_avg.ResizeDiscard(max_group_elems);
  }
  std::vector<uint32_t> h_inv_perm(static_cast<size_t>(nrow));
  std::vector<int32_t> h_perm_i32(is_multiclass ? static_cast<size_t>(nrow) : 0u);
  const double inv_perms = 1.0 / static_cast<double>(n_perms);

  auto prepare_perm = [&](int32_t p) {
    const auto& perm = perms[static_cast<size_t>(p)];
    for (int32_t pos = 0; pos < nrow; ++pos) {
      const int32_t r = static_cast<int32_t>(perm[static_cast<size_t>(pos)]);
      h_inv_perm[static_cast<size_t>(r)] = static_cast<uint32_t>(pos);
      if (is_multiclass) {
        h_perm_i32[static_cast<size_t>(pos)] = r;
      }
    }
    CopyFromHostToCUDADevice<uint32_t>(d_inv_perm.RawData(), h_inv_perm.data(),
                                       static_cast<size_t>(nrow), __FILE__, __LINE__);
    if (is_multiclass) {
      CopyFromHostToCUDADevice<int32_t>(d_perm_order.RawData(), h_perm_i32.data(),
                                        static_cast<size_t>(nrow), __FILE__, __LINE__);
      GatherWeightsKernel<<<blocks_n, kCTRBlock>>>(
          d_perm_order.RawDataReadOnly(),
          (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
          nrow, d_dbl_in.RawData());
      size_t temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveSum(
          nullptr, temp_bytes, d_dbl_in.RawDataReadOnly(), d_prefix_gw.RawData(), nrow));
      EnsureTempStorage(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveSum(
          d_cub_temp.RawData(), temp_bytes, d_dbl_in.RawDataReadOnly(), d_prefix_gw.RawData(), nrow));

      for (int32_t t = 0; t < nt; ++t) {
        GatherClassWeightKernel<<<blocks_n, kCTRBlock>>>(
            d_perm_order.RawDataReadOnly(), d_y_cls.RawDataReadOnly(),
            (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
            t, nrow, d_dbl_in.RawData());
        CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveSum(
            d_cub_temp.RawData(), temp_bytes, d_dbl_in.RawDataReadOnly(), d_prefix_gs.RawData(), nrow));
        ComputeCausalGlobalPriorChannelKernel<<<blocks_n, kCTRBlock>>>(
            d_perm_order.RawDataReadOnly(), d_prefix_gw.RawDataReadOnly(), d_prefix_gs.RawDataReadOnly(),
            nt, nrow, d_causal_gp_by_row.RawData() + static_cast<size_t>(t) * static_cast<size_t>(nrow));
      }
    }
  };

  auto compute_group_for_current_perm = [&](int32_t g0, int32_t g_specs, bool write_f64) {
    const int32_t g_width = g_specs * feats_per_spec;
    for (int32_t gs = 0; gs < g_specs; ++gs) {
      const int32_t s = g0 + gs;
      const int32_t spec_off = gs * feats_per_spec;

      PackCompositeKeyKernel<<<blocks_n, kCTRBlock>>>(
          d_spec_row_uid[static_cast<size_t>(s)].RawDataReadOnly(),
          d_inv_perm.RawDataReadOnly(), nrow, d_keys_in.RawData(), d_rows_in.RawData());

      size_t temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
          nullptr, temp_bytes, d_keys_in.RawDataReadOnly(), d_keys_sorted.RawData(),
          d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), nrow));
      EnsureTempStorage(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
          d_cub_temp.RawData(), temp_bytes, d_keys_in.RawDataReadOnly(), d_keys_sorted.RawData(),
          d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), nrow));

      UnpackSegUIDKernel<<<blocks_n, kCTRBlock>>>(d_keys_sorted.RawDataReadOnly(), nrow, d_sorted_uid.RawData());

      if (!is_multiclass) {
        GatherScalarWAndWYKernel<<<blocks_n, kCTRBlock>>>(
            d_rows_sorted.RawDataReadOnly(), d_y.RawDataReadOnly(),
            (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
            nrow, d_pair_in.RawData());
        temp_bytes = 0;
        CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveScanByKey(
            nullptr, temp_bytes, d_sorted_uid.RawDataReadOnly(), d_pair_in.RawDataReadOnly(),
            d_pair_out.RawData(), Double2Add{}, make_double2(0.0, 0.0), nrow));
        EnsureTempStorage(&d_cub_temp, temp_bytes);
        CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveScanByKey(
            d_cub_temp.RawData(), temp_bytes, d_sorted_uid.RawDataReadOnly(), d_pair_in.RawDataReadOnly(),
            d_pair_out.RawData(), Double2Add{}, make_double2(0.0, 0.0), nrow));

        if (!write_f64) {
          WriteScalarOTSKernel<float><<<blocks_n, kCTRBlock>>>(
              d_sorted_uid.RawDataReadOnly(), d_rows_sorted.RawDataReadOnly(),
              d_pair_out.RawDataReadOnly(), d_spec_uniq_counts[static_cast<size_t>(s)].RawDataReadOnly(),
              d_priors.RawDataReadOnly(), n_priors, global_priors[0],
              nrow, g_width, spec_off, reinterpret_cast<float*>(d_group_out.RawData()));
        } else {
          WriteScalarOTSKernel<double><<<blocks_n, kCTRBlock>>>(
              d_sorted_uid.RawDataReadOnly(), d_rows_sorted.RawDataReadOnly(),
              d_pair_out.RawDataReadOnly(), d_spec_uniq_counts[static_cast<size_t>(s)].RawDataReadOnly(),
              d_priors.RawDataReadOnly(), n_priors, global_priors[0],
              nrow, g_width, spec_off, reinterpret_cast<double*>(d_group_out.RawData()));
        }
      } else {
        GatherWeightsKernel<<<blocks_n, kCTRBlock>>>(
            d_rows_sorted.RawDataReadOnly(),
            (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
            nrow, d_dbl_in.RawData());
        temp_bytes = 0;
        CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveSumByKey(
            nullptr, temp_bytes, d_sorted_uid.RawDataReadOnly(),
            d_dbl_in.RawDataReadOnly(), d_prior_cnt.RawData(), nrow));
        EnsureTempStorage(&d_cub_temp, temp_bytes);
        CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveSumByKey(
            d_cub_temp.RawData(), temp_bytes, d_sorted_uid.RawDataReadOnly(),
            d_dbl_in.RawDataReadOnly(), d_prior_cnt.RawData(), nrow));

        if (!write_f64) {
          WriteMulticlassFreqKernel<float><<<blocks_n, kCTRBlock>>>(
              d_sorted_uid.RawDataReadOnly(), d_rows_sorted.RawDataReadOnly(),
              d_spec_uniq_counts[static_cast<size_t>(s)].RawDataReadOnly(),
              nrow, g_width, spec_off, reinterpret_cast<float*>(d_group_out.RawData()));
        } else {
          WriteMulticlassFreqKernel<double><<<blocks_n, kCTRBlock>>>(
              d_sorted_uid.RawDataReadOnly(), d_rows_sorted.RawDataReadOnly(),
              d_spec_uniq_counts[static_cast<size_t>(s)].RawDataReadOnly(),
              nrow, g_width, spec_off, reinterpret_cast<double*>(d_group_out.RawData()));
        }

        for (int32_t t = 0; t < nt; ++t) {
          GatherClassWeightKernel<<<blocks_n, kCTRBlock>>>(
              d_rows_sorted.RawDataReadOnly(), d_y_cls.RawDataReadOnly(),
              (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
              t, nrow, d_dbl_in.RawData());
          CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveSumByKey(
              d_cub_temp.RawData(), temp_bytes, d_sorted_uid.RawDataReadOnly(),
              d_dbl_in.RawDataReadOnly(), d_dbl_out.RawData(), nrow));
          const double* gp_t = d_causal_gp_by_row.RawDataReadOnly() +
                               static_cast<size_t>(t) * static_cast<size_t>(nrow);
          if (!write_f64) {
            WriteMulticlassChannelOTSKernel<float><<<blocks_n, kCTRBlock>>>(
                d_rows_sorted.RawDataReadOnly(), d_prior_cnt.RawDataReadOnly(),
                d_dbl_out.RawDataReadOnly(), gp_t, d_priors.RawDataReadOnly(),
                n_priors, t, nrow, g_width, spec_off, reinterpret_cast<float*>(d_group_out.RawData()));
          } else {
            WriteMulticlassChannelOTSKernel<double><<<blocks_n, kCTRBlock>>>(
                d_rows_sorted.RawDataReadOnly(), d_prior_cnt.RawDataReadOnly(),
                d_dbl_out.RawDataReadOnly(), gp_t, d_priors.RawDataReadOnly(),
                n_priors, t, nrow, g_width, spec_off, reinterpret_cast<double*>(d_group_out.RawData()));
          }
        }
      }
    }
  };

  if (gpu_avg_f64) {
    // Group-outer, perm-inner: accumulates every permutation in full float64 on GPU inside bounded
    // workspace (<= 256 MiB GPU, <= 128 MiB host) and casts to OUT_T once before a single D2H copy per group.
    for (int32_t g0 = 0; g0 < num_specs; g0 += max_specs_per_group) {
      const int32_t g_specs = std::min<int32_t>(max_specs_per_group, num_specs - g0);
      const int32_t g_width = g_specs * feats_per_spec;
      const size_t g_elems = static_cast<size_t>(nrow) * static_cast<size_t>(g_width);
      const unsigned int avg_blocks = static_cast<unsigned int>(
          std::min<size_t>((g_elems + kCTRBlock - 1) / kCTRBlock, 65535u));

      for (int32_t p = 0; p < n_perms; ++p) {
        prepare_perm(p);
        compute_group_for_current_perm(g0, g_specs, /*write_f64=*/true);
        AccumulatePermAvgKernel<<<avg_blocks, kCTRBlock>>>(
            reinterpret_cast<const double*>(d_group_out.RawDataReadOnly()),
            g_elems, g_width, feats_per_spec, (p == 0) ? 1 : 0, d_group_avg.RawData());
      }

      if (out_dtype == C_API_DTYPE_FLOAT32) {
        FinalizePermAvgKernel<float><<<avg_blocks, kCTRBlock>>>(
            d_group_avg.RawDataReadOnly(), g_elems, g_width, feats_per_spec, inv_perms,
            reinterpret_cast<float*>(d_group_out.RawData()));
      } else {
        FinalizePermAvgKernel<double><<<avg_blocks, kCTRBlock>>>(
            d_group_avg.RawDataReadOnly(), g_elems, g_width, feats_per_spec, inv_perms,
            reinterpret_cast<double*>(d_group_out.RawData()));
      }
      CopyFromCUDADeviceToHost<uint8_t>(h_group_out.data(), d_group_out.RawDataReadOnly(),
                                        g_elems * elem_bytes, __FILE__, __LINE__);
      const int32_t col_dst_off = ctr_col_offset + g0 * feats_per_spec;
      if (out_dtype == C_API_DTYPE_FLOAT32) {
        CopyGroupToHostOut<float>(reinterpret_cast<const float*>(h_group_out.data()),
                                  nrow_i64, g_width, out_width, col_dst_off,
                                  false, 0, 1.0, num_threads, out_perms[0]);
      } else {
        CopyGroupToHostOut<double>(reinterpret_cast<const double*>(h_group_out.data()),
                                   nrow_i64, g_width, out_width, col_dst_off,
                                   false, 0, 1.0, num_threads, out_perms[0]);
      }
    }
  } else {
    const bool write_f64 = (out_dtype == C_API_DTYPE_FLOAT64);
    for (int32_t p = 0; p < n_perms; ++p) {
      prepare_perm(p);
      void* dst_buf = average_into_first ? out_perms[0] : out_perms[p];
      for (int32_t g0 = 0; g0 < num_specs; g0 += max_specs_per_group) {
        const int32_t g_specs = std::min<int32_t>(max_specs_per_group, num_specs - g0);
        const int32_t g_width = g_specs * feats_per_spec;
        const size_t g_elems = static_cast<size_t>(nrow) * static_cast<size_t>(g_width);
        compute_group_for_current_perm(g0, g_specs, write_f64);
        CopyFromCUDADeviceToHost<uint8_t>(h_group_out.data(), d_group_out.RawDataReadOnly(),
                                          g_elems * elem_bytes, __FILE__, __LINE__);
        const int32_t col_dst_off = ctr_col_offset + g0 * feats_per_spec;
        if (!write_f64) {
          CopyGroupToHostOut<float>(reinterpret_cast<const float*>(h_group_out.data()),
                                    nrow_i64, g_width, out_width, col_dst_off,
                                    false, 0, 1.0, num_threads, dst_buf);
        } else {
          CopyGroupToHostOut<double>(reinterpret_cast<const double*>(h_group_out.data()),
                                     nrow_i64, g_width, out_width, col_dst_off,
                                     false, 0, 1.0, num_threads, dst_buf);
        }
      }
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
