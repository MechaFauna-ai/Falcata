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

struct FusedFPParams {
  int64_t nrow;
  int64_t row_stride;
  int64_t col_stride;
  int32_t num_in;
  int32_t out_width;
  int32_t num_inter;
  int32_t num_gb;
  int32_t gb_feat_per_spec;
  int32_t gb_col_off;
  int32_t num_freq;
  int32_t freq_col_off;
  int32_t num_row_bin_cols;
  int32_t num_row_num_cols;
  int32_t row_stats_col_off;
  int32_t svd_rank;
  int32_t svd_num_na_cols;
  int32_t svd_num_bin_cols;
  int32_t svd_num_cat_cols;
  int32_t svd_col_off;
  const int32_t* inter_col0;
  const int32_t* inter_col1;
  const int32_t* inter_op;
  const int32_t* gb_cat_col;
  const int32_t* gb_num_col;
  const double* gb_global_mean;
  const double* gb_global_std;
  const int64_t* gb_table_offsets;
  const uint32_t* gb_table_keys;
  const double* gb_table_mean;
  const double* gb_table_std;
  const int64_t* gb_bin_offsets;
  const double* gb_bin_edges;
  const int32_t* freq_col;
  const int64_t* freq_offsets;
  const uint32_t* freq_keys;
  const double* freq_vals;
  const int32_t* row_bin_cols;
  const double* row_bin_idf;
  const int32_t* row_num_cols;
  const double* row_num_mean;
  const double* row_num_inv_std;
  const int32_t* svd_na_cols;
  const int32_t* svd_bin_cols;
  const int32_t* svd_cat_cols;
  const int64_t* svd_cat_offsets;
  const uint32_t* svd_cat_keys;
  const int32_t* svd_cat_term_ids;
  const double* svd_weights;
  const double* svd_V;
};

template <typename T>
__device__ __forceinline__ T EvalInteractionDeviceFP(const T* __restrict__ src_row,
                                                     int64_t col_stride,
                                                     int32_t c0,
                                                     int32_t c1,
                                                     int32_t op) {
  const double a = static_cast<double>(src_row[static_cast<int64_t>(c0) * col_stride]);
  const double b = static_cast<double>(src_row[static_cast<int64_t>(c1) * col_stride]);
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
      val = ClampAbsDeviceFP(val);
    }
  }
  return static_cast<T>(static_cast<float>(val));
}

template <typename T>
__device__ __forceinline__ void EvalGroupBySpecDeviceFP(const FusedFPParams& p,
                                                        const T* __restrict__ src_row,
                                                        int32_t g,
                                                        T* __restrict__ dst_row) {
  const T cv = src_row[static_cast<int64_t>(p.gb_cat_col[g]) * p.col_stride];
  const double xv = static_cast<double>(src_row[static_cast<int64_t>(p.gb_num_col[g]) * p.col_stride]);

  const int64_t blo = p.gb_bin_offsets[g];
  const int64_t bhi = p.gb_bin_offsets[g + 1];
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
          if (p.gb_bin_edges[bmid] < dv) {
            bl = bmid + 1;
          } else {
            bh = bmid;
          }
        }
        key = static_cast<uint32_t>(bl - blo + 1);
      }
    }
  }

  const int64_t lo = p.gb_table_offsets[g];
  const int64_t hi = p.gb_table_offsets[g + 1];
  int64_t l = lo;
  int64_t h = hi;
  while (l < h) {
    const int64_t mid = l + ((h - l) >> 1);
    if (p.gb_table_keys[mid] < key) {
      l = mid + 1;
    } else {
      h = mid;
    }
  }
  const bool found = (l < hi && p.gb_table_keys[l] == key);
  const double mu = found ? p.gb_table_mean[l] : p.gb_global_mean[g];
  const double sd = found ? p.gb_table_std[l] : p.gb_global_std[g];
  const bool x_fin = isfinite(xv);
  const double z = x_fin ? ClampAbsDeviceFP((xv - mu) / (sd + EmbeddedFeaturePool::kZScoreEps)) : nan("");

  const int32_t out_off = p.gb_col_off + g * p.gb_feat_per_spec;
  dst_row[out_off] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(mu)));
  dst_row[out_off + 1] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(sd)));
  dst_row[out_off + 2] = static_cast<T>(static_cast<float>(z));
  if (p.gb_feat_per_spec == EmbeddedFeaturePool::kGroupByFeaturesV2) {
    const double rdiff = x_fin ? ClampAbsDeviceFP(xv - mu) : nan("");
    const double rratio = x_fin ? ClampAbsDeviceFP(xv / (fabs(mu) + sd + EmbeddedFeaturePool::kRatioEps)) : nan("");
    dst_row[out_off + 3] = static_cast<T>(static_cast<float>(rdiff));
    dst_row[out_off + 4] = static_cast<T>(static_cast<float>(rratio));
  }
}

template <typename T>
__device__ __forceinline__ T EvalFreqSpecDeviceFP(const FusedFPParams& p,
                                                  const T* __restrict__ src_row,
                                                  int32_t f) {
  const T cv = src_row[static_cast<int64_t>(p.freq_col[f]) * p.col_stride];
  const uint32_t key = EncodeCatCodeDeviceFP(cv);
  const int64_t lo = p.freq_offsets[f];
  const int64_t hi = p.freq_offsets[f + 1];
  int64_t l = lo;
  int64_t h = hi;
  while (l < h) {
    const int64_t mid = l + ((h - l) >> 1);
    if (p.freq_keys[mid] < key) {
      l = mid + 1;
    } else {
      h = mid;
    }
  }
  const double fv = (l < hi && p.freq_keys[l] == key) ? p.freq_vals[l] : 0.0;
  return static_cast<T>(static_cast<float>(ClampAbsDeviceFP(fv)));
}

// Single-launch fused warp-per-row kernel: zero 64-bit integer divisions, coalesced
// contiguous row writes, sequential exact-order row stats on lane 0, and register-lean
// warp-cooperative ballot-filtered SVD accumulation (bit-identical order to CPU).
template <typename T>
__global__ void EmbeddedFPFusedWarpKernel(const T* __restrict__ src,
                                          FusedFPParams p,
                                          T* __restrict__ dst) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int64_t warps_per_block = static_cast<int64_t>(blockDim.x >> 5);
  const int64_t warp_global = static_cast<int64_t>(blockIdx.x) * warps_per_block +
                              static_cast<int64_t>(threadIdx.x >> 5);
  const int64_t total_warps = static_cast<int64_t>(gridDim.x) * warps_per_block;

  for (int64_t r = warp_global; r < p.nrow; r += total_warps) {
    const T* src_row = src + r * p.row_stride;
    T* dst_row = dst + r * static_cast<int64_t>(p.out_width);

    // 1) Coalesced raw input copy.
    if (p.col_stride == 1) {
      for (int64_t c = lane; c < static_cast<int64_t>(p.num_in); c += 32) {
        dst_row[c] = src_row[c];
      }
    } else {
      for (int64_t c = lane; c < static_cast<int64_t>(p.num_in); c += 32) {
        dst_row[c] = src_row[c * p.col_stride];
      }
    }

    // 2) Pairwise numeric interactions (coalesced contiguous writes).
    for (int64_t k = lane; k < static_cast<int64_t>(p.num_inter); k += 32) {
      dst_row[static_cast<int64_t>(p.num_in) + k] =
          EvalInteractionDeviceFP(src_row, p.col_stride, p.inter_col0[k], p.inter_col1[k], p.inter_op[k]);
    }

    // 3) Empirical-Bayes group-by aggregations (warp-parallel across specs).
    for (int64_t g = lane; g < static_cast<int64_t>(p.num_gb); g += 32) {
      EvalGroupBySpecDeviceFP(p, src_row, static_cast<int32_t>(g), dst_row);
    }

    // 4) Frequency encodings (coalesced contiguous writes).
    for (int64_t f = lane; f < static_cast<int64_t>(p.num_freq); f += 32) {
      dst_row[static_cast<int64_t>(p.freq_col_off) + f] =
          EvalFreqSpecDeviceFP(p, src_row, static_cast<int32_t>(f));
    }

    // 5) Row-wise binary + continuous statistical summaries (lane 0 in exact CPU column order
    //    with non-contracted FP ops so CPU, GPU C-order, and GPU F-order stay bit-identical).
    if (lane == 0 && (p.num_row_bin_cols > 0 || p.num_row_num_cols > 0)) {
      int64_t rs_off = static_cast<int64_t>(p.row_stats_col_off);
      if (p.num_row_bin_cols > 0) {
        int32_t n_fin = 0;
        int32_t n_pos = 0;
        double idf_sum = 0.0;
        double idf_max = 0.0;
        for (int32_t j = 0; j < p.num_row_bin_cols; ++j) {
          const double x = static_cast<double>(src_row[static_cast<int64_t>(p.row_bin_cols[j]) * p.col_stride]);
          if (isfinite(x)) {
            ++n_fin;
            if (x > 0.5) {
              ++n_pos;
              const double w = p.row_bin_idf[j];
              idf_sum = __dadd_rn(idf_sum, w);
              if (w > idf_max) idf_max = w;
            }
          }
        }
        if (n_fin > 0) {
          dst_row[rs_off] = static_cast<T>(static_cast<float>(static_cast<double>(n_pos)));
          dst_row[rs_off + 1] =
              static_cast<T>(static_cast<float>(__ddiv_rn(static_cast<double>(n_pos), static_cast<double>(n_fin))));
          dst_row[rs_off + 2] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(idf_sum)));
          dst_row[rs_off + 3] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(idf_max)));
        } else {
          const T qnan = static_cast<T>(nan(""));
          dst_row[rs_off] = qnan;
          dst_row[rs_off + 1] = qnan;
          dst_row[rs_off + 2] = qnan;
          dst_row[rs_off + 3] = qnan;
        }
        rs_off += EmbeddedFeaturePool::kRowBinFeatures;
      }

      if (p.num_row_num_cols > 0) {
        int32_t n_fin = 0;
        int32_t n_nz = 0;
        double mean = 0.0;
        double m2 = 0.0;
        double sum_sq = 0.0;
        double z_min = INFINITY;
        double z_max = -INFINITY;
        for (int32_t j = 0; j < p.num_row_num_cols; ++j) {
          const double x = static_cast<double>(src_row[static_cast<int64_t>(p.row_num_cols[j]) * p.col_stride]);
          if (isfinite(x)) {
            if (x != 0.0) ++n_nz;
            double z = __dmul_rn(__dsub_rn(x, p.row_num_mean[j]), p.row_num_inv_std[j]);
            if (z > EmbeddedFeaturePool::kRowZClamp) z = EmbeddedFeaturePool::kRowZClamp;
            if (z < -EmbeddedFeaturePool::kRowZClamp) z = -EmbeddedFeaturePool::kRowZClamp;
            ++n_fin;
            const double delta = __dsub_rn(z, mean);
            mean = __dadd_rn(mean, __ddiv_rn(delta, static_cast<double>(n_fin)));
            m2 = __dadd_rn(m2, __dmul_rn(delta, __dsub_rn(z, mean)));
            sum_sq = __dadd_rn(sum_sq, __dmul_rn(z, z));
            if (z < z_min) z_min = z;
            if (z > z_max) z_max = z;
          }
        }
        if (n_fin > 0) {
          const double dn = static_cast<double>(n_fin);
          const double var = (m2 > 0.0) ? __ddiv_rn(m2, dn) : 0.0;
          const double l2 = (sum_sq > 0.0) ? sqrt(__ddiv_rn(sum_sq, dn)) : 0.0;
          dst_row[rs_off] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(mean)));
          dst_row[rs_off + 1] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(sqrt(var))));
          dst_row[rs_off + 2] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(z_min)));
          dst_row[rs_off + 3] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(z_max)));
          dst_row[rs_off + 4] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(l2)));
          dst_row[rs_off + 5] = static_cast<T>(static_cast<float>(__ddiv_rn(static_cast<double>(n_nz), dn)));
        } else {
          const T qnan = static_cast<T>(nan(""));
          for (int32_t k = 0; k < EmbeddedFeaturePool::kRowNumFeatures; ++k) {
            dst_row[rs_off + k] = qnan;
          }
        }
      }
    }

    // 6) Warp-cooperative ballot-filtered sparse Truncated SVD (svd_rank <= 32).
    if (p.svd_rank > 0) {
      static_assert(EmbeddedFeaturePool::kMaxSVDRank <= 32,
                    "Warp SVD requires at most one component per warp lane");
      double my_acc = 0.0;
      double norm_sq = 0.0;
      auto accum_ballot = [&](int32_t active_tid) {
        uint32_t mask = __ballot_sync(0xffffffffu, active_tid >= 0);
        while (mask != 0u) {
          const int src_lane = __ffs(static_cast<int>(mask)) - 1;
          mask &= (mask - 1u);
          const int32_t tid = __shfl_sync(0xffffffffu, active_tid, src_lane);
          const double w = p.svd_weights[tid];
          norm_sq = __dadd_rn(norm_sq, __dmul_rn(w, w));
          if (lane < p.svd_rank) {
            my_acc = __dadd_rn(
                my_acc, __dmul_rn(w, p.svd_V[static_cast<int64_t>(tid) * static_cast<int64_t>(p.svd_rank) + lane]));
          }
        }
      };
      for (int64_t base = 0; base < static_cast<int64_t>(p.svd_num_na_cols); base += 32) {
        const int64_t j = base + lane;
        int32_t active_tid = -1;
        if (j < static_cast<int64_t>(p.svd_num_na_cols)) {
          const double x = static_cast<double>(src_row[static_cast<int64_t>(p.svd_na_cols[j]) * p.col_stride]);
          if (!isfinite(x)) active_tid = static_cast<int32_t>(j);
        }
        accum_ballot(active_tid);
      }
      for (int64_t base = 0; base < static_cast<int64_t>(p.svd_num_bin_cols); base += 32) {
        const int64_t j = base + lane;
        int32_t active_tid = -1;
        if (j < static_cast<int64_t>(p.svd_num_bin_cols)) {
          const double x = static_cast<double>(src_row[static_cast<int64_t>(p.svd_bin_cols[j]) * p.col_stride]);
          if (isfinite(x) && x > 0.5) active_tid = static_cast<int32_t>(static_cast<int64_t>(p.svd_num_na_cols) + j);
        }
        accum_ballot(active_tid);
      }
      for (int64_t base = 0; base < static_cast<int64_t>(p.svd_num_cat_cols); base += 32) {
        const int64_t ci = base + lane;
        int32_t active_tid = -1;
        if (ci < static_cast<int64_t>(p.svd_num_cat_cols)) {
          const T cv = src_row[static_cast<int64_t>(p.svd_cat_cols[ci]) * p.col_stride];
          const uint32_t key = EncodeCatCodeDeviceFP(cv);
          const int64_t lo = p.svd_cat_offsets[ci];
          const int64_t hi = p.svd_cat_offsets[ci + 1];
          int64_t l = lo;
          int64_t h = hi;
          while (l < h) {
            const int64_t mid = l + ((h - l) >> 1);
            if (p.svd_cat_keys[mid] < key) {
              l = mid + 1;
            } else {
              h = mid;
            }
          }
          if (l < hi && p.svd_cat_keys[l] == key) {
            active_tid = p.svd_cat_term_ids[l];
          }
        }
        accum_ballot(active_tid);
      }
      const double inv_n = (norm_sq > 0.0) ? __ddiv_rn(1.0, sqrt(norm_sq)) : 0.0;
      if (lane < p.svd_rank) {
        dst_row[static_cast<int64_t>(p.svd_col_off) + lane] =
            static_cast<T>(static_cast<float>(ClampAbsDeviceFP(__dmul_rn(my_acc, inv_n))));
      }
    }
  }
}

// Single-launch fused thread-per-row kernel for large column-major inputs (col_stride != 1),
// where adjacent threads read contiguous source rows with coalesced global loads.
template <typename T>
__global__ void EmbeddedFPFusedRowKernel(const T* __restrict__ src,
                                         FusedFPParams p,
                                         T* __restrict__ dst) {
  const int64_t tid0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t r = tid0; r < p.nrow; r += stride) {
    const T* src_row = src + r * p.row_stride;
    T* dst_row = dst + r * static_cast<int64_t>(p.out_width);
    for (int32_t c = 0; c < p.num_in; ++c) {
      dst_row[c] = src_row[static_cast<int64_t>(c) * p.col_stride];
    }
    for (int32_t k = 0; k < p.num_inter; ++k) {
      dst_row[p.num_in + k] =
          EvalInteractionDeviceFP(src_row, p.col_stride, p.inter_col0[k], p.inter_col1[k], p.inter_op[k]);
    }
    for (int32_t g = 0; g < p.num_gb; ++g) {
      EvalGroupBySpecDeviceFP(p, src_row, g, dst_row);
    }
    for (int32_t f = 0; f < p.num_freq; ++f) {
      dst_row[p.freq_col_off + f] = EvalFreqSpecDeviceFP(p, src_row, f);
    }
    int32_t rs_off = p.row_stats_col_off;
    if (p.num_row_bin_cols > 0) {
      int32_t n_fin = 0;
      int32_t n_pos = 0;
      double idf_sum = 0.0;
      double idf_max = 0.0;
      for (int32_t j = 0; j < p.num_row_bin_cols; ++j) {
        const double x = static_cast<double>(src_row[static_cast<int64_t>(p.row_bin_cols[j]) * p.col_stride]);
        if (isfinite(x)) {
          ++n_fin;
          if (x > 0.5) {
            ++n_pos;
            const double w = p.row_bin_idf[j];
            idf_sum = __dadd_rn(idf_sum, w);
            if (w > idf_max) idf_max = w;
          }
        }
      }
      if (n_fin > 0) {
        dst_row[rs_off] = static_cast<T>(static_cast<float>(static_cast<double>(n_pos)));
        dst_row[rs_off + 1] =
            static_cast<T>(static_cast<float>(__ddiv_rn(static_cast<double>(n_pos), static_cast<double>(n_fin))));
        dst_row[rs_off + 2] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(idf_sum)));
        dst_row[rs_off + 3] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(idf_max)));
      } else {
        const T qnan = static_cast<T>(nan(""));
        dst_row[rs_off] = qnan;
        dst_row[rs_off + 1] = qnan;
        dst_row[rs_off + 2] = qnan;
        dst_row[rs_off + 3] = qnan;
      }
      rs_off += EmbeddedFeaturePool::kRowBinFeatures;
    }
    if (p.num_row_num_cols > 0) {
      int32_t n_fin = 0;
      int32_t n_nz = 0;
      double mean = 0.0;
      double m2 = 0.0;
      double sum_sq = 0.0;
      double z_min = INFINITY;
      double z_max = -INFINITY;
      for (int32_t j = 0; j < p.num_row_num_cols; ++j) {
        const double x = static_cast<double>(src_row[static_cast<int64_t>(p.row_num_cols[j]) * p.col_stride]);
        if (isfinite(x)) {
          if (x != 0.0) ++n_nz;
          double z = __dmul_rn(__dsub_rn(x, p.row_num_mean[j]), p.row_num_inv_std[j]);
          if (z > EmbeddedFeaturePool::kRowZClamp) z = EmbeddedFeaturePool::kRowZClamp;
          if (z < -EmbeddedFeaturePool::kRowZClamp) z = -EmbeddedFeaturePool::kRowZClamp;
          ++n_fin;
          const double delta = __dsub_rn(z, mean);
          mean = __dadd_rn(mean, __ddiv_rn(delta, static_cast<double>(n_fin)));
          m2 = __dadd_rn(m2, __dmul_rn(delta, __dsub_rn(z, mean)));
          sum_sq = __dadd_rn(sum_sq, __dmul_rn(z, z));
          if (z < z_min) z_min = z;
          if (z > z_max) z_max = z;
        }
      }
      if (n_fin > 0) {
        const double dn = static_cast<double>(n_fin);
        const double var = (m2 > 0.0) ? __ddiv_rn(m2, dn) : 0.0;
        const double l2 = (sum_sq > 0.0) ? sqrt(__ddiv_rn(sum_sq, dn)) : 0.0;
        dst_row[rs_off] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(mean)));
        dst_row[rs_off + 1] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(sqrt(var))));
        dst_row[rs_off + 2] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(z_min)));
        dst_row[rs_off + 3] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(z_max)));
        dst_row[rs_off + 4] = static_cast<T>(static_cast<float>(ClampAbsDeviceFP(l2)));
        dst_row[rs_off + 5] = static_cast<T>(static_cast<float>(__ddiv_rn(static_cast<double>(n_nz), dn)));
      } else {
        const T qnan = static_cast<T>(nan(""));
        for (int32_t k = 0; k < EmbeddedFeaturePool::kRowNumFeatures; ++k) dst_row[rs_off + k] = qnan;
      }
    }
    if (p.svd_rank > 0) {
      double acc[EmbeddedFeaturePool::kMaxSVDRank];
      for (int32_t k = 0; k < p.svd_rank; ++k) acc[k] = 0.0;
      double norm_sq = 0.0;
      for (int32_t j = 0; j < p.svd_num_na_cols; ++j) {
        const double x = static_cast<double>(src_row[static_cast<int64_t>(p.svd_na_cols[j]) * p.col_stride]);
        if (!isfinite(x)) {
          const double w = p.svd_weights[j];
          norm_sq = __dadd_rn(norm_sq, __dmul_rn(w, w));
          const double* vr = p.svd_V + static_cast<int64_t>(j) * static_cast<int64_t>(p.svd_rank);
          for (int32_t k = 0; k < p.svd_rank; ++k) acc[k] = __dadd_rn(acc[k], __dmul_rn(w, vr[k]));
        }
      }
      for (int32_t j = 0; j < p.svd_num_bin_cols; ++j) {
        const double x = static_cast<double>(src_row[static_cast<int64_t>(p.svd_bin_cols[j]) * p.col_stride]);
        if (isfinite(x) && x > 0.5) {
          const int32_t tid = p.svd_num_na_cols + j;
          const double w = p.svd_weights[tid];
          norm_sq = __dadd_rn(norm_sq, __dmul_rn(w, w));
          const double* vr = p.svd_V + static_cast<int64_t>(tid) * static_cast<int64_t>(p.svd_rank);
          for (int32_t k = 0; k < p.svd_rank; ++k) acc[k] = __dadd_rn(acc[k], __dmul_rn(w, vr[k]));
        }
      }
      for (int32_t ci = 0; ci < p.svd_num_cat_cols; ++ci) {
        const T cv = src_row[static_cast<int64_t>(p.svd_cat_cols[ci]) * p.col_stride];
        const uint32_t key = EncodeCatCodeDeviceFP(cv);
        const int64_t lo = p.svd_cat_offsets[ci];
        const int64_t hi = p.svd_cat_offsets[ci + 1];
        int64_t l = lo;
        int64_t h = hi;
        while (l < h) {
          const int64_t mid = l + ((h - l) >> 1);
          if (p.svd_cat_keys[mid] < key) {
            l = mid + 1;
          } else {
            h = mid;
          }
        }
        if (l < hi && p.svd_cat_keys[l] == key) {
          const int32_t tid = p.svd_cat_term_ids[l];
          const double w = p.svd_weights[tid];
          norm_sq = __dadd_rn(norm_sq, __dmul_rn(w, w));
          const double* vr = p.svd_V + static_cast<int64_t>(tid) * static_cast<int64_t>(p.svd_rank);
          for (int32_t k = 0; k < p.svd_rank; ++k) acc[k] = __dadd_rn(acc[k], __dmul_rn(w, vr[k]));
        }
      }
      const double inv_n = (norm_sq > 0.0) ? __ddiv_rn(1.0, sqrt(norm_sq)) : 0.0;
      for (int32_t k = 0; k < p.svd_rank; ++k) {
        dst_row[static_cast<int64_t>(p.svd_col_off) + k] =
            static_cast<T>(static_cast<float>(ClampAbsDeviceFP(__dmul_rn(acc[k], inv_n))));
      }
    }
  }
}

template <typename T>
void DispatchFusedFPTransformCUDA(const FusedFPParams& params,
                                  const void* d_src,
                                  void* d_dst,
                                  cudaStream_t stream) {
  constexpr int kBlock = 256;
  constexpr int64_t kMaxGrid = 65535;
  const bool use_warp_per_row = (params.col_stride == 1) || (params.nrow < 4096);
  if (use_warp_per_row) {
    constexpr int64_t kWarpsPerBlock = kBlock >> 5;
    const int64_t blocks = std::min<int64_t>(kMaxGrid, ((params.nrow - 1) / kWarpsPerBlock) + 1);
    EmbeddedFPFusedWarpKernel<T><<<static_cast<unsigned int>(blocks), kBlock, 0, stream>>>(
        reinterpret_cast<const T*>(d_src), params, reinterpret_cast<T*>(d_dst));
  } else {
    const int64_t blocks = std::min<int64_t>(kMaxGrid, ((params.nrow - 1) / kBlock) + 1);
    EmbeddedFPFusedRowKernel<T><<<static_cast<unsigned int>(blocks), kBlock, 0, stream>>>(
        reinterpret_cast<const T*>(d_src), params, reinterpret_cast<T*>(d_dst));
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
  FusedFPParams params{};
  params.nrow = nrow;
  params.row_stride = row_stride;
  params.col_stride = col_stride;
  params.num_in = dev_pool.num_input_features();
  params.out_width = dev_pool.total_augmented_features();
  params.num_inter = dev_pool.num_interactions();
  params.num_gb = dev_pool.num_groupby();
  params.gb_feat_per_spec = dev_pool.gb_features_per_spec();
  params.gb_col_off = params.num_in + params.num_inter;
  params.num_freq = dev_pool.num_freq();
  params.freq_col_off = params.gb_col_off + params.num_gb * params.gb_feat_per_spec;
  params.num_row_bin_cols = dev_pool.num_row_bin_cols();
  params.num_row_num_cols = dev_pool.num_row_num_cols();
  params.row_stats_col_off = params.freq_col_off + params.num_freq;
  params.svd_rank = dev_pool.svd_rank();
  params.svd_num_na_cols = dev_pool.svd_num_na_cols();
  params.svd_num_bin_cols = dev_pool.svd_num_bin_cols();
  params.svd_num_cat_cols = dev_pool.svd_num_cat_cols();
  params.svd_col_off = params.row_stats_col_off + dev_pool.num_row_stats();
  params.inter_col0 = dev_pool.d_inter_col0();
  params.inter_col1 = dev_pool.d_inter_col1();
  params.inter_op = dev_pool.d_inter_op();
  params.gb_cat_col = dev_pool.d_gb_cat_col();
  params.gb_num_col = dev_pool.d_gb_num_col();
  params.gb_global_mean = dev_pool.d_gb_global_mean();
  params.gb_global_std = dev_pool.d_gb_global_std();
  params.gb_table_offsets = dev_pool.d_gb_table_offsets();
  params.gb_table_keys = dev_pool.d_gb_table_keys();
  params.gb_table_mean = dev_pool.d_gb_table_mean();
  params.gb_table_std = dev_pool.d_gb_table_std();
  params.gb_bin_offsets = dev_pool.d_gb_bin_offsets();
  params.gb_bin_edges = dev_pool.d_gb_bin_edges();
  params.freq_col = dev_pool.d_freq_col();
  params.freq_offsets = dev_pool.d_freq_offsets();
  params.freq_keys = dev_pool.d_freq_keys();
  params.freq_vals = dev_pool.d_freq_vals();
  params.row_bin_cols = dev_pool.d_row_bin_cols();
  params.row_bin_idf = dev_pool.d_row_bin_idf();
  params.row_num_cols = dev_pool.d_row_num_cols();
  params.row_num_mean = dev_pool.d_row_num_mean();
  params.row_num_inv_std = dev_pool.d_row_num_inv_std();
  params.svd_na_cols = dev_pool.d_svd_na_cols();
  params.svd_bin_cols = dev_pool.d_svd_bin_cols();
  params.svd_cat_cols = dev_pool.d_svd_cat_cols();
  params.svd_cat_offsets = dev_pool.d_svd_cat_offsets();
  params.svd_cat_keys = dev_pool.d_svd_cat_keys();
  params.svd_cat_term_ids = dev_pool.d_svd_cat_term_ids();
  params.svd_weights = dev_pool.d_svd_weights();
  params.svd_V = dev_pool.d_svd_V();

  if (data_type == C_API_DTYPE_FLOAT32) {
    DispatchFusedFPTransformCUDA<float>(params, d_src, d_dst, stream);
  } else {
    DispatchFusedFPTransformCUDA<double>(params, d_src, d_dst, stream);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
