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
  return EncodeCatCodeDeviceFP(static_cast<double>(v));
}

__device__ __forceinline__ double ClampAbsDeviceFP(double v) {
  if (isnan(v)) return v;
  if (v > EmbeddedFeaturePool::kMaxAbsValue) return EmbeddedFeaturePool::kMaxAbsValue;
  if (v < -EmbeddedFeaturePool::kMaxAbsValue) return -EmbeddedFeaturePool::kMaxAbsValue;
  return v;
}

__device__ __forceinline__ double SignedLog1pDeviceFP(double u) {
  return (u < 0.0) ? -log1p(-u) : log1p(u);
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
    } else if (op == EmbeddedFeaturePool::kOpSignedRatio) {
      const double denom = b + ((b < 0.0) ? -EmbeddedFeaturePool::kRatioEps : EmbeddedFeaturePool::kRatioEps);
      val = a / denom;
    } else if (op == EmbeddedFeaturePool::kOpNormDiff) {
      val = (a - b) / (fabs(a) + fabs(b) + EmbeddedFeaturePool::kRatioEps);
    } else if (op == EmbeddedFeaturePool::kOpLogRatio) {
      val = SignedLog1pDeviceFP(a) - SignedLog1pDeviceFP(b);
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
                                        int32_t gb_feat_per_spec,
                                        const int32_t* __restrict__ gb_cat_col,
                                        const int32_t* __restrict__ gb_num_col,
                                        const double* __restrict__ gb_global_mean,
                                        const double* __restrict__ gb_global_std,
                                        const int64_t* __restrict__ gb_table_offsets,
                                        const uint32_t* __restrict__ gb_table_keys,
                                        const double* __restrict__ gb_table_mean,
                                        const double* __restrict__ gb_table_std,
                                        const int64_t* __restrict__ gb_bin_offsets,
                                        const double* __restrict__ gb_bin_edges,
                                        T* __restrict__ dst) {
  const int64_t total = nrow * static_cast<int64_t>(num_gb);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t r = idx / static_cast<int64_t>(num_gb);
  const int32_t g = static_cast<int32_t>(idx - r * static_cast<int64_t>(num_gb));

  const T cv = src[r * row_stride + static_cast<int64_t>(gb_cat_col[g]) * col_stride];
  const double xv = static_cast<double>(src[r * row_stride + static_cast<int64_t>(gb_num_col[g]) * col_stride]);

  const int64_t blo = gb_bin_offsets[g];
  const int64_t bhi = gb_bin_offsets[g + 1];
  uint32_t key = 0u;
  if (blo == bhi) {
    key = EncodeCatCodeDeviceFP(cv);
  } else {
    const double raw_dv = static_cast<double>(cv);
    if (isfinite(raw_dv)) {
      const double dv = static_cast<double>(static_cast<float>(raw_dv));
      if (isfinite(dv)) {
        int64_t bl = blo;
        int64_t bh = bhi;
        while (bl < bh) {
          const int64_t bmid = bl + ((bh - bl) >> 1);
          if (gb_bin_edges[bmid] < dv) {
            bl = bmid + 1;
          } else {
            bh = bmid;
          }
        }
        key = static_cast<uint32_t>(bl - blo + 1);
      }
    }
  }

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
  const bool x_fin = isfinite(xv);
  const double z = x_fin ? ClampAbsDeviceFP((xv - mu) / (sd + EmbeddedFeaturePool::kZScoreEps)) : nan("");

  const int64_t out_base = r * static_cast<int64_t>(out_width) +
                           static_cast<int64_t>(num_in) + static_cast<int64_t>(num_inter) +
                           static_cast<int64_t>(g) * static_cast<int64_t>(gb_feat_per_spec);
  dst[out_base] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(mu)));
  dst[out_base + 1] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(sd)));
  dst[out_base + 2] = static_cast<T>(static_cast<float>(z));
  if (gb_feat_per_spec == EmbeddedFeaturePool::kGroupByFeaturesV2) {
    const double rdiff = x_fin ? ClampAbsDeviceFP(xv - mu) : nan("");
    const double rratio = x_fin ? ClampAbsDeviceFP(xv / (fabs(mu) + sd + EmbeddedFeaturePool::kRatioEps)) : nan("");
    dst[out_base + 3] = static_cast<T>(static_cast<float>(rdiff));
    dst[out_base + 4] = static_cast<T>(static_cast<float>(rratio));
  }
}

template <typename T>
__global__ void EmbeddedFPFreqKernel(const T* __restrict__ src,
                                     int64_t nrow,
                                     int32_t out_col_offset,
                                     int32_t out_width,
                                     int64_t row_stride,
                                     int64_t col_stride,
                                     int32_t num_freq,
                                     const int32_t* __restrict__ freq_col,
                                     const int64_t* __restrict__ freq_offsets,
                                     const uint32_t* __restrict__ freq_keys,
                                     const double* __restrict__ freq_vals,
                                     T* __restrict__ dst) {
  const int64_t total = nrow * static_cast<int64_t>(num_freq);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t r = idx / static_cast<int64_t>(num_freq);
  const int32_t f = static_cast<int32_t>(idx - r * static_cast<int64_t>(num_freq));
  const T cv = src[r * row_stride + static_cast<int64_t>(freq_col[f]) * col_stride];
  const uint32_t key = EncodeCatCodeDeviceFP(cv);
  const int64_t lo = freq_offsets[f];
  const int64_t hi = freq_offsets[f + 1];
  int64_t l = lo;
  int64_t h = hi;
  while (l < h) {
    const int64_t mid = l + ((h - l) >> 1);
    if (freq_keys[mid] < key) {
      l = mid + 1;
    } else {
      h = mid;
    }
  }
  const double fv = (l < hi && freq_keys[l] == key) ? freq_vals[l] : 0.0;
  dst[r * static_cast<int64_t>(out_width) + static_cast<int64_t>(out_col_offset) + f] =
      static_cast<T>(static_cast<float>(ClampAbsDeviceFP(fv)));
}

template <typename T>
__global__ void EmbeddedFPRowStatsKernel(const T* __restrict__ src,
                                         int64_t nrow,
                                         int32_t out_col_offset,
                                         int32_t out_width,
                                         int64_t row_stride,
                                         int64_t col_stride,
                                         int32_t num_bin_cols,
                                         const int32_t* __restrict__ row_bin_cols,
                                         const double* __restrict__ row_bin_idf,
                                         int32_t num_num_cols,
                                         const int32_t* __restrict__ row_num_cols,
                                         const double* __restrict__ row_num_mean,
                                         const double* __restrict__ row_num_inv_std,
                                         T* __restrict__ dst) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= nrow) return;
  int64_t out_pos = r * static_cast<int64_t>(out_width) + static_cast<int64_t>(out_col_offset);
  if (num_bin_cols > 0) {
    int32_t n_fin = 0;
    int32_t n_pos = 0;
    double idf_sum = 0.0;
    double idf_max = 0.0;
    for (int32_t j = 0; j < num_bin_cols; ++j) {
      const double x = static_cast<double>(src[r * row_stride + static_cast<int64_t>(row_bin_cols[j]) * col_stride]);
      if (isfinite(x)) {
        ++n_fin;
        if (x > 0.5) {
          ++n_pos;
          const double w = row_bin_idf[j];
          idf_sum += w;
          if (w > idf_max) idf_max = w;
        }
      }
    }
    if (n_fin > 0) {
      dst[out_pos++] = static_cast<T>(static_cast<float>(static_cast<double>(n_pos)));
      dst[out_pos++] = static_cast<T>(static_cast<float>(static_cast<double>(n_pos) / static_cast<double>(n_fin)));
      dst[out_pos++] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(idf_sum)));
      dst[out_pos++] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(idf_max)));
    } else {
      const T qnan = static_cast<T>(nan(""));
      dst[out_pos++] = qnan;
      dst[out_pos++] = qnan;
      dst[out_pos++] = qnan;
      dst[out_pos++] = qnan;
    }
  }
  if (num_num_cols > 0) {
    int32_t n_fin = 0;
    int32_t n_nz = 0;
    double mean = 0.0;
    double m2 = 0.0;
    double sum_sq = 0.0;
    double z_min = INFINITY;
    double z_max = -INFINITY;
    for (int32_t j = 0; j < num_num_cols; ++j) {
      const double x = static_cast<double>(src[r * row_stride + static_cast<int64_t>(row_num_cols[j]) * col_stride]);
      if (isfinite(x)) {
        if (x != 0.0) ++n_nz;
        double z = (x - row_num_mean[j]) * row_num_inv_std[j];
        if (z > EmbeddedFeaturePool::kRowZClamp) z = EmbeddedFeaturePool::kRowZClamp;
        if (z < -EmbeddedFeaturePool::kRowZClamp) z = -EmbeddedFeaturePool::kRowZClamp;
        ++n_fin;
        const double delta = z - mean;
        mean += delta / static_cast<double>(n_fin);
        m2 += delta * (z - mean);
        sum_sq += z * z;
        if (z < z_min) z_min = z;
        if (z > z_max) z_max = z;
      }
    }
    if (n_fin > 0) {
      const double dn = static_cast<double>(n_fin);
      const double var = (m2 > 0.0) ? (m2 / dn) : 0.0;
      const double l2 = (sum_sq > 0.0) ? sqrt(sum_sq / dn) : 0.0;
      dst[out_pos++] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(mean)));
      dst[out_pos++] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(sqrt(var))));
      dst[out_pos++] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(z_min)));
      dst[out_pos++] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(z_max)));
      dst[out_pos++] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(l2)));
      dst[out_pos++] = static_cast<T>(static_cast<float>(static_cast<double>(n_nz) / dn));
    } else {
      const T qnan = static_cast<T>(nan(""));
      for (int32_t k = 0; k < EmbeddedFeaturePool::kRowNumFeatures; ++k) dst[out_pos++] = qnan;
    }
  }
}

template <typename T>
__global__ void EmbeddedFPSVDKernel(const T* __restrict__ src,
                                    int64_t nrow,
                                    int32_t out_col_offset,
                                    int32_t out_width,
                                    int64_t row_stride,
                                    int64_t col_stride,
                                    int32_t svd_rank,
                                    int32_t n_na,
                                    const int32_t* __restrict__ svd_na_cols,
                                    int32_t n_bin,
                                    const int32_t* __restrict__ svd_bin_cols,
                                    int32_t n_cat,
                                    const int32_t* __restrict__ svd_cat_cols,
                                    const int64_t* __restrict__ svd_cat_offsets,
                                    const uint32_t* __restrict__ svd_cat_keys,
                                    const int32_t* __restrict__ svd_cat_term_ids,
                                    const double* __restrict__ svd_weights,
                                    const double* __restrict__ svd_V,
                                    T* __restrict__ dst) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= nrow) return;
  double acc[EmbeddedFeaturePool::kMaxSVDRank];
  for (int32_t k = 0; k < svd_rank; ++k) acc[k] = 0.0;
  double norm_sq = 0.0;
  for (int32_t j = 0; j < n_na; ++j) {
    const double x = static_cast<double>(src[r * row_stride + static_cast<int64_t>(svd_na_cols[j]) * col_stride]);
    if (!isfinite(x)) {
      const double w = svd_weights[j];
      norm_sq += w * w;
      const double* vr = svd_V + static_cast<int64_t>(j) * static_cast<int64_t>(svd_rank);
      for (int32_t k = 0; k < svd_rank; ++k) acc[k] += w * vr[k];
    }
  }
  for (int32_t j = 0; j < n_bin; ++j) {
    const double x = static_cast<double>(src[r * row_stride + static_cast<int64_t>(svd_bin_cols[j]) * col_stride]);
    if (isfinite(x) && x > 0.5) {
      const int32_t tid = n_na + j;
      const double w = svd_weights[tid];
      norm_sq += w * w;
      const double* vr = svd_V + static_cast<int64_t>(tid) * static_cast<int64_t>(svd_rank);
      for (int32_t k = 0; k < svd_rank; ++k) acc[k] += w * vr[k];
    }
  }
  for (int32_t ci = 0; ci < n_cat; ++ci) {
    const T cv = src[r * row_stride + static_cast<int64_t>(svd_cat_cols[ci]) * col_stride];
    const uint32_t key = EncodeCatCodeDeviceFP(cv);
    const int64_t lo = svd_cat_offsets[ci];
    const int64_t hi = svd_cat_offsets[ci + 1];
    int64_t l = lo;
    int64_t h = hi;
    while (l < h) {
      const int64_t mid = l + ((h - l) >> 1);
      if (svd_cat_keys[mid] < key) {
        l = mid + 1;
      } else {
        h = mid;
      }
    }
    if (l < hi && svd_cat_keys[l] == key) {
      const int32_t tid = svd_cat_term_ids[l];
      const double w = svd_weights[tid];
      norm_sq += w * w;
      const double* vr = svd_V + static_cast<int64_t>(tid) * static_cast<int64_t>(svd_rank);
      for (int32_t k = 0; k < svd_rank; ++k) acc[k] += w * vr[k];
    }
  }
  const double inv_n = (norm_sq > 0.0) ? (1.0 / sqrt(norm_sq)) : 0.0;
  int64_t out_pos = r * static_cast<int64_t>(out_width) + static_cast<int64_t>(out_col_offset);
  for (int32_t k = 0; k < svd_rank; ++k) {
    dst[out_pos++] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(acc[k] * inv_n)));
  }
}

}  // namespace

CUDADeviceFeaturePool::CUDADeviceFeaturePool(const EmbeddedFeaturePool& host_pool, int device_id)
    : device_id_(device_id),
      num_input_features_(host_pool.num_input_features),
      num_generated_features_(host_pool.num_generated_features),
      num_interactions_(host_pool.num_interactions),
      num_groupby_(host_pool.num_groupby),
      gb_features_per_spec_(host_pool.gb_features_per_spec),
      num_freq_(host_pool.num_freq),
      num_row_bin_cols_(static_cast<int32_t>(host_pool.row_bin_cols.size())),
      num_row_num_cols_(static_cast<int32_t>(host_pool.row_num_cols.size())),
      num_row_stats_(host_pool.num_row_stats),
      svd_rank_(host_pool.svd_rank),
      svd_num_na_cols_(static_cast<int32_t>(host_pool.svd_na_cols.size())),
      svd_num_bin_cols_(static_cast<int32_t>(host_pool.svd_bin_cols.size())),
      svd_num_cat_cols_(static_cast<int32_t>(host_pool.svd_cat_cols.size())),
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
  const size_t sz_boff = AlignUp16FP(host_pool.gb_bin_offsets.size() * sizeof(int64_t));
  const size_t sz_bedg = AlignUp16FP(host_pool.gb_bin_edges.size() * sizeof(double));
  const size_t sz_fc = AlignUp16FP(host_pool.freq_col.size() * sizeof(int32_t));
  const size_t sz_foff = AlignUp16FP(host_pool.freq_offsets.size() * sizeof(int64_t));
  const size_t sz_fk = AlignUp16FP(host_pool.freq_keys.size() * sizeof(uint32_t));
  const size_t sz_fv = AlignUp16FP(host_pool.freq_vals.size() * sizeof(double));
  const size_t sz_rbc = AlignUp16FP(host_pool.row_bin_cols.size() * sizeof(int32_t));
  const size_t sz_rbi = AlignUp16FP(host_pool.row_bin_idf.size() * sizeof(double));
  const size_t sz_rnc = AlignUp16FP(host_pool.row_num_cols.size() * sizeof(int32_t));
  const size_t sz_rnm = AlignUp16FP(host_pool.row_num_mean.size() * sizeof(double));
  const size_t sz_rns = AlignUp16FP(host_pool.row_num_inv_std.size() * sizeof(double));
  const size_t sz_sna = AlignUp16FP(host_pool.svd_na_cols.size() * sizeof(int32_t));
  const size_t sz_sbin = AlignUp16FP(host_pool.svd_bin_cols.size() * sizeof(int32_t));
  const size_t sz_scat = AlignUp16FP(host_pool.svd_cat_cols.size() * sizeof(int32_t));
  const size_t sz_soff = AlignUp16FP(host_pool.svd_cat_offsets.size() * sizeof(int64_t));
  const size_t sz_skeys = AlignUp16FP(host_pool.svd_cat_keys.size() * sizeof(uint32_t));
  const size_t sz_stids = AlignUp16FP(host_pool.svd_cat_term_ids.size() * sizeof(int32_t));
  const size_t sz_sw = AlignUp16FP(host_pool.svd_weights.size() * sizeof(double));
  const size_t sz_sv = AlignUp16FP(host_pool.svd_V.size() * sizeof(double));
  const size_t total_bytes =
      std::max<size_t>(16u, sz_ic0 + sz_ic1 + sz_iop + sz_gc + sz_gn + sz_gm + sz_gs +
                            sz_off + sz_keys + sz_tm + sz_ts + sz_boff + sz_bedg +
                            sz_fc + sz_foff + sz_fk + sz_fv + sz_rbc + sz_rbi + sz_rnc + sz_rnm + sz_rns +
                            sz_sna + sz_sbin + sz_scat + sz_soff + sz_skeys + sz_stids + sz_sw + sz_sv);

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
  const size_t off_bo =
      pack(host_pool.gb_bin_offsets.data(), host_pool.gb_bin_offsets.size() * sizeof(int64_t), sz_boff);
  const size_t off_be =
      pack(host_pool.gb_bin_edges.data(), host_pool.gb_bin_edges.size() * sizeof(double), sz_bedg);
  const size_t off_fc = pack(host_pool.freq_col.data(), host_pool.freq_col.size() * sizeof(int32_t), sz_fc);
  const size_t off_foff =
      pack(host_pool.freq_offsets.data(), host_pool.freq_offsets.size() * sizeof(int64_t), sz_foff);
  const size_t off_fk = pack(host_pool.freq_keys.data(), host_pool.freq_keys.size() * sizeof(uint32_t), sz_fk);
  const size_t off_fv = pack(host_pool.freq_vals.data(), host_pool.freq_vals.size() * sizeof(double), sz_fv);
  const size_t off_rbc = pack(host_pool.row_bin_cols.data(), host_pool.row_bin_cols.size() * sizeof(int32_t), sz_rbc);
  const size_t off_rbi = pack(host_pool.row_bin_idf.data(), host_pool.row_bin_idf.size() * sizeof(double), sz_rbi);
  const size_t off_rnc = pack(host_pool.row_num_cols.data(), host_pool.row_num_cols.size() * sizeof(int32_t), sz_rnc);
  const size_t off_rnm = pack(host_pool.row_num_mean.data(), host_pool.row_num_mean.size() * sizeof(double), sz_rnm);
  const size_t off_rns =
      pack(host_pool.row_num_inv_std.data(), host_pool.row_num_inv_std.size() * sizeof(double), sz_rns);
  const size_t off_sna = pack(host_pool.svd_na_cols.data(), host_pool.svd_na_cols.size() * sizeof(int32_t), sz_sna);
  const size_t off_sbin = pack(host_pool.svd_bin_cols.data(), host_pool.svd_bin_cols.size() * sizeof(int32_t), sz_sbin);
  const size_t off_scat = pack(host_pool.svd_cat_cols.data(), host_pool.svd_cat_cols.size() * sizeof(int32_t), sz_scat);
  const size_t off_soff =
      pack(host_pool.svd_cat_offsets.data(), host_pool.svd_cat_offsets.size() * sizeof(int64_t), sz_soff);
  const size_t off_skeys =
      pack(host_pool.svd_cat_keys.data(), host_pool.svd_cat_keys.size() * sizeof(uint32_t), sz_skeys);
  const size_t off_stids =
      pack(host_pool.svd_cat_term_ids.data(), host_pool.svd_cat_term_ids.size() * sizeof(int32_t), sz_stids);
  const size_t off_sw = pack(host_pool.svd_weights.data(), host_pool.svd_weights.size() * sizeof(double), sz_sw);
  const size_t off_sv = pack(host_pool.svd_V.data(), host_pool.svd_V.size() * sizeof(double), sz_sv);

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
  d_gb_bin_offsets_ = reinterpret_cast<const int64_t*>(base + off_bo);
  d_gb_bin_edges_ = reinterpret_cast<const double*>(base + off_be);
  d_freq_col_ = reinterpret_cast<const int32_t*>(base + off_fc);
  d_freq_offsets_ = reinterpret_cast<const int64_t*>(base + off_foff);
  d_freq_keys_ = reinterpret_cast<const uint32_t*>(base + off_fk);
  d_freq_vals_ = reinterpret_cast<const double*>(base + off_fv);
  d_row_bin_cols_ = reinterpret_cast<const int32_t*>(base + off_rbc);
  d_row_bin_idf_ = reinterpret_cast<const double*>(base + off_rbi);
  d_row_num_cols_ = reinterpret_cast<const int32_t*>(base + off_rnc);
  d_row_num_mean_ = reinterpret_cast<const double*>(base + off_rnm);
  d_row_num_inv_std_ = reinterpret_cast<const double*>(base + off_rns);
  d_svd_na_cols_ = reinterpret_cast<const int32_t*>(base + off_sna);
  d_svd_bin_cols_ = reinterpret_cast<const int32_t*>(base + off_sbin);
  d_svd_cat_cols_ = reinterpret_cast<const int32_t*>(base + off_scat);
  d_svd_cat_offsets_ = reinterpret_cast<const int64_t*>(base + off_soff);
  d_svd_cat_keys_ = reinterpret_cast<const uint32_t*>(base + off_skeys);
  d_svd_cat_term_ids_ = reinterpret_cast<const int32_t*>(base + off_stids);
  d_svd_weights_ = reinterpret_cast<const double*>(base + off_sw);
  d_svd_V_ = reinterpret_cast<const double*>(base + off_sv);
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
  const int32_t freq_col_off = num_in + dev_pool.num_interactions() +
                               dev_pool.num_groupby() * dev_pool.gb_features_per_spec();
  const int32_t row_stats_col_off = freq_col_off + dev_pool.num_freq();
  const int32_t svd_col_off = row_stats_col_off + dev_pool.num_row_stats();
  const bool has_row_stats = (dev_pool.num_row_bin_cols() > 0 || dev_pool.num_row_num_cols() > 0);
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
          col_stride, dev_pool.num_groupby(), dev_pool.gb_features_per_spec(), dev_pool.d_gb_cat_col(),
          dev_pool.d_gb_num_col(), dev_pool.d_gb_global_mean(), dev_pool.d_gb_global_std(),
          dev_pool.d_gb_table_offsets(), dev_pool.d_gb_table_keys(), dev_pool.d_gb_table_mean(),
          dev_pool.d_gb_table_std(), dev_pool.d_gb_bin_offsets(), dev_pool.d_gb_bin_edges(),
          reinterpret_cast<float*>(d_dst));
    }
    if (dev_pool.num_freq() > 0) {
      const int64_t tot = nrow * static_cast<int64_t>(dev_pool.num_freq());
      const dim3 grid(static_cast<unsigned int>((tot + kBlock - 1) / kBlock));
      EmbeddedFPFreqKernel<float><<<grid, kBlock, 0, stream>>>(
          reinterpret_cast<const float*>(d_src), nrow, freq_col_off, out_width, row_stride, col_stride,
          dev_pool.num_freq(), dev_pool.d_freq_col(), dev_pool.d_freq_offsets(), dev_pool.d_freq_keys(),
          dev_pool.d_freq_vals(), reinterpret_cast<float*>(d_dst));
    }
    if (has_row_stats) {
      const dim3 grid(static_cast<unsigned int>((nrow + kBlock - 1) / kBlock));
      EmbeddedFPRowStatsKernel<float><<<grid, kBlock, 0, stream>>>(
          reinterpret_cast<const float*>(d_src), nrow, row_stats_col_off, out_width, row_stride, col_stride,
          dev_pool.num_row_bin_cols(), dev_pool.d_row_bin_cols(), dev_pool.d_row_bin_idf(),
          dev_pool.num_row_num_cols(), dev_pool.d_row_num_cols(), dev_pool.d_row_num_mean(),
          dev_pool.d_row_num_inv_std(), reinterpret_cast<float*>(d_dst));
    }
    if (dev_pool.svd_rank() > 0) {
      const dim3 grid(static_cast<unsigned int>((nrow + kBlock - 1) / kBlock));
      EmbeddedFPSVDKernel<float><<<grid, kBlock, 0, stream>>>(
          reinterpret_cast<const float*>(d_src), nrow, svd_col_off, out_width, row_stride, col_stride,
          dev_pool.svd_rank(), dev_pool.svd_num_na_cols(), dev_pool.d_svd_na_cols(),
          dev_pool.svd_num_bin_cols(), dev_pool.d_svd_bin_cols(), dev_pool.svd_num_cat_cols(),
          dev_pool.d_svd_cat_cols(), dev_pool.d_svd_cat_offsets(), dev_pool.d_svd_cat_keys(),
          dev_pool.d_svd_cat_term_ids(), dev_pool.d_svd_weights(), dev_pool.d_svd_V(),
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
          col_stride, dev_pool.num_groupby(), dev_pool.gb_features_per_spec(), dev_pool.d_gb_cat_col(),
          dev_pool.d_gb_num_col(), dev_pool.d_gb_global_mean(), dev_pool.d_gb_global_std(),
          dev_pool.d_gb_table_offsets(), dev_pool.d_gb_table_keys(), dev_pool.d_gb_table_mean(),
          dev_pool.d_gb_table_std(), dev_pool.d_gb_bin_offsets(), dev_pool.d_gb_bin_edges(),
          reinterpret_cast<double*>(d_dst));
    }
    if (dev_pool.num_freq() > 0) {
      const int64_t tot = nrow * static_cast<int64_t>(dev_pool.num_freq());
      const dim3 grid(static_cast<unsigned int>((tot + kBlock - 1) / kBlock));
      EmbeddedFPFreqKernel<double><<<grid, kBlock, 0, stream>>>(
          reinterpret_cast<const double*>(d_src), nrow, freq_col_off, out_width, row_stride, col_stride,
          dev_pool.num_freq(), dev_pool.d_freq_col(), dev_pool.d_freq_offsets(), dev_pool.d_freq_keys(),
          dev_pool.d_freq_vals(), reinterpret_cast<double*>(d_dst));
    }
    if (has_row_stats) {
      const dim3 grid(static_cast<unsigned int>((nrow + kBlock - 1) / kBlock));
      EmbeddedFPRowStatsKernel<double><<<grid, kBlock, 0, stream>>>(
          reinterpret_cast<const double*>(d_src), nrow, row_stats_col_off, out_width, row_stride, col_stride,
          dev_pool.num_row_bin_cols(), dev_pool.d_row_bin_cols(), dev_pool.d_row_bin_idf(),
          dev_pool.num_row_num_cols(), dev_pool.d_row_num_cols(), dev_pool.d_row_num_mean(),
          dev_pool.d_row_num_inv_std(), reinterpret_cast<double*>(d_dst));
    }
    if (dev_pool.svd_rank() > 0) {
      const dim3 grid(static_cast<unsigned int>((nrow + kBlock - 1) / kBlock));
      EmbeddedFPSVDKernel<double><<<grid, kBlock, 0, stream>>>(
          reinterpret_cast<const double*>(d_src), nrow, svd_col_off, out_width, row_stride, col_stride,
          dev_pool.svd_rank(), dev_pool.svd_num_na_cols(), dev_pool.d_svd_na_cols(),
          dev_pool.svd_num_bin_cols(), dev_pool.d_svd_bin_cols(), dev_pool.svd_num_cat_cols(),
          dev_pool.d_svd_cat_cols(), dev_pool.d_svd_cat_offsets(), dev_pool.d_svd_cat_keys(),
          dev_pool.d_svd_cat_term_ids(), dev_pool.d_svd_weights(), dev_pool.d_svd_V(),
          reinterpret_cast<double*>(d_dst));
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
