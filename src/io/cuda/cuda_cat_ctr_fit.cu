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
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../cat_ctr_transform.hpp"

namespace Falcata {

namespace {

constexpr int kCTRBlock = 256;
constexpr size_t kRSFCBinsDev = 4;

inline int DivUpCTR(int64_t n) {
  return static_cast<int>((n + kCTRBlock - 1) / kCTRBlock);
}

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

inline double ReadInputScalarHostCTR(const void* data, int data_type, int64_t nrow, int32_t ncol,
                                     int is_row_major, int64_t row, int32_t col) {
  const size_t idx = (is_row_major != 0)
                         ? (static_cast<size_t>(row) * static_cast<size_t>(ncol) + static_cast<size_t>(col))
                         : (static_cast<size_t>(col) * static_cast<size_t>(nrow) + static_cast<size_t>(row));
  if (data_type == C_API_DTYPE_FLOAT32) {
    return static_cast<double>(reinterpret_cast<const float*>(data)[idx]);
  }
  return reinterpret_cast<const double*>(data)[idx];
}

__device__ __forceinline__ uint32_t EncodeCatCodeDevCTR(double v) {
  if (!isfinite(v) || v < 0.0) {
    return 0u;
  }
  const double r = floor(v + 0.5);
  if (r < 0.0 || r > 2147483646.0) {
    return 0u;
  }
  return static_cast<uint32_t>(static_cast<int64_t>(r)) + 1u;
}

__device__ __forceinline__ uint32_t EncodeRSFCValDevCTR(double v,
                                                        uint8_t is_binned,
                                                        const double* __restrict__ edges,
                                                        int32_t n_edges) {
  if (is_binned == 0u) {
    return EncodeCatCodeDevCTR(v);
  }
  if (!isfinite(v)) {
    return 0u;
  }
  const double qv = static_cast<double>(static_cast<float>(v));
  if (!isfinite(qv)) {
    return 0u;
  }
  if (n_edges <= 0) {
    return 1u;
  }
  int32_t l = 0;
  int32_t r = n_edges;
  while (l < r) {
    const int32_t mid = l + ((r - l) >> 1);
    if (edges[mid] < qv) {
      l = mid + 1;
    } else {
      r = mid;
    }
  }
  return static_cast<uint32_t>(l + 1);
}

__device__ __forceinline__ uint64_t RSFCInitHashDevCTR(int64_t k) {
  return 0x243f6a8885a308d3ULL ^ static_cast<uint64_t>(k);
}

__device__ __forceinline__ uint64_t MixRSFCDevCTR(uint64_t h, uint32_t code) {
  h ^= static_cast<uint64_t>(code) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
  h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
  return h ^ (h >> 31);
}

__device__ __forceinline__ uint64_t HashRSFCRowDevCTR(const double* __restrict__ rsfc_cols,
                                                      int32_t nrow,
                                                      int32_t row,
                                                      int32_t k,
                                                      const int32_t* __restrict__ lcols,
                                                      const uint8_t* __restrict__ is_binned,
                                                      const int32_t* __restrict__ edge_off,
                                                      const double* __restrict__ edges) {
  uint64_t h = RSFCInitHashDevCTR(static_cast<int64_t>(k));
  for (int32_t m = 0; m < k; ++m) {
    const int32_t lc = lcols[m];
    const double v = rsfc_cols[static_cast<size_t>(lc) * static_cast<size_t>(nrow) + static_cast<size_t>(row)];
    const int32_t eo = edge_off[m];
    const int32_t ne = edge_off[m + 1] - eo;
    const uint32_t code = EncodeRSFCValDevCTR(v, is_binned[m], edges + eo, ne);
    h = MixRSFCDevCTR(h, code);
  }
  return h;
}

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

__global__ void HashRSFCFullKeysKernel(const double* __restrict__ rsfc_cols,
                                       int32_t nrow,
                                       int32_t k,
                                       const int32_t* __restrict__ lcols,
                                       const uint8_t* __restrict__ is_binned,
                                       const int32_t* __restrict__ edge_off,
                                       const double* __restrict__ edges,
                                       uint64_t* __restrict__ out_keys,
                                       int32_t* __restrict__ out_rows) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  out_keys[i] = HashRSFCRowDevCTR(rsfc_cols, nrow, i, k, lcols, is_binned, edge_off, edges);
  out_rows[i] = i;
}

__global__ void HashRSFCSubsetKeysKernel(const double* __restrict__ rsfc_cols,
                                         int32_t nrow,
                                         const int32_t* __restrict__ row_list,
                                         int32_t n_sub,
                                         int32_t k,
                                         const int32_t* __restrict__ lcols,
                                         const uint8_t* __restrict__ is_binned,
                                         const int32_t* __restrict__ edge_off,
                                         const double* __restrict__ edges,
                                         uint64_t* __restrict__ out_keys,
                                         int32_t* __restrict__ out_rows) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (idx >= n_sub) return;
  const int32_t r = row_list[idx];
  out_keys[idx] = HashRSFCRowDevCTR(rsfc_cols, nrow, r, k, lcols, is_binned, edge_off, edges);
  out_rows[idx] = r;
}

__global__ void FillIotaI32Kernel(int32_t n, int32_t* __restrict__ dst) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  dst[i] = i;
}

__global__ void MarkFoldSplitFlagsKernel(const uint8_t* __restrict__ row_fold,
                                         uint8_t target_fold,
                                         int32_t nrow,
                                         uint8_t* __restrict__ is_comp,
                                         uint8_t* __restrict__ is_val) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const uint8_t eq = (row_fold[i] == target_fold) ? 1u : 0u;
  is_val[i] = eq;
  is_comp[i] = 1u - eq;
}

__global__ void MarkValidFoldCompNumKernel(const double* __restrict__ col,
                                           const uint8_t* __restrict__ row_fold,
                                           const double* __restrict__ w,
                                           uint8_t target_fold,
                                           int32_t nrow,
                                           uint8_t* __restrict__ flags) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const bool ok = (row_fold[i] != target_fold) && (w == nullptr || w[i] > 0.0) && isfinite(col[i]);
  flags[i] = ok ? 1u : 0u;
}

__global__ void ClassifySortedFinColKernel(const double* __restrict__ sorted_fin,
                                           int32_t n_fin,
                                           int32_t* __restrict__ out_non_small_int,
                                           int32_t* __restrict__ out_n_uniq) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  const bool in_bounds = (i < n_fin);
  int bad = 0;
  int uniq = 0;
  if (in_bounds) {
    const double v = sorted_fin[i];
    if (v < 0.0 || v > 1000.0 || trunc(v) != v) {
      bad = 1;
    }
    if (i == 0 || v != sorted_fin[i - 1]) {
      uniq = 1;
    }
  }
  const unsigned int bad_mask = __ballot_sync(0xFFFFFFFFu, bad != 0);
  const unsigned int uniq_mask = __ballot_sync(0xFFFFFFFFu, uniq != 0);
  if ((threadIdx.x & 31) == 0) {
    if (bad_mask != 0u) {
      atomicExch(out_non_small_int, 1);
    }
    const int u_cnt = __popc(uniq_mask);
    if (u_cnt > 0) {
      atomicAdd(out_n_uniq, u_cnt);
    }
  }
}

__global__ void ExtractQuantileSamplesKernel(const double* __restrict__ sorted_fin,
                                             int32_t n_fin,
                                             double* __restrict__ out_samples) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    out_samples[0] = sorted_fin[0];
    out_samples[1] = sorted_fin[n_fin - 1];
    for (int32_t b = 1; b < static_cast<int32_t>(kRSFCBinsDev); ++b) {
      const int64_t pos = (static_cast<int64_t>(b) * static_cast<int64_t>(n_fin)) / static_cast<int64_t>(kRSFCBinsDev);
      const int32_t idx = (pos >= static_cast<int64_t>(n_fin)) ? (n_fin - 1) : static_cast<int32_t>(pos);
      out_samples[1 + b] = sorted_fin[idx];
    }
  }
}

__global__ void MarkSegmentHeadsKernel(const uint64_t* __restrict__ sorted_keys,
                                       int32_t n,
                                       uint32_t* __restrict__ is_head) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  is_head[i] = (i == 0 || sorted_keys[i] != sorted_keys[i - 1]) ? 1u : 0u;
}

__global__ void ScatterUIDAndKeysKernel(const uint64_t* __restrict__ sorted_keys,
                                        const int32_t* __restrict__ sorted_rows,
                                        const uint32_t* __restrict__ is_head,
                                        const uint32_t* __restrict__ inclusive_uid,
                                        int32_t n,
                                        uint32_t* __restrict__ row_uid,
                                        uint32_t* __restrict__ sorted_uid,
                                        uint64_t* __restrict__ uniq_keys) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  const uint32_t u = inclusive_uid[i] - 1u;
  sorted_uid[i] = u;
  if (row_uid != nullptr) {
    row_uid[sorted_rows[i]] = u;
  }
  if (is_head[i] != 0u) {
    uniq_keys[u] = sorted_keys[i];
  }
}

__global__ void GatherScalarWAndWYKernel(const int32_t* __restrict__ sorted_rows,
                                         const double* __restrict__ y,
                                         const double* __restrict__ w,
                                         int32_t n,
                                         double2* __restrict__ out_pair) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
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
                                    int32_t n,
                                    double* __restrict__ out_w) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
  out_w[i] = (w != nullptr) ? w[sorted_rows[i]] : 1.0;
}

__global__ void GatherClassWeightKernel(const int32_t* __restrict__ sorted_rows,
                                        const int32_t* __restrict__ y_cls,
                                        const double* __restrict__ w,
                                        int32_t target_cls,
                                        int32_t n,
                                        double* __restrict__ out_wy) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= n) return;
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

__global__ void PackFoldCompositeKeyKernel(const uint32_t* __restrict__ row_uid,
                                           const uint8_t* __restrict__ row_fold,
                                           int32_t nrow,
                                           uint64_t* __restrict__ out_comp,
                                           int32_t* __restrict__ out_rows) {
  const int32_t r = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (r >= nrow) return;
  out_comp[r] = (static_cast<uint64_t>(row_uid[r]) << 8) | static_cast<uint64_t>(row_fold[r]);
  out_rows[r] = r;
}

__global__ void ScatterUFMetaKernel(const uint64_t* __restrict__ comp_sorted,
                                    const uint32_t* __restrict__ is_head,
                                    const uint32_t* __restrict__ incl_uf,
                                    int32_t nrow,
                                    uint32_t* __restrict__ sorted_uf,
                                    uint32_t* __restrict__ uf_uid,
                                    uint8_t* __restrict__ uf_fold) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const uint32_t m = incl_uf[i] - 1u;
  sorted_uf[i] = m;
  if (is_head[i] != 0u) {
    const uint64_t ck = comp_sorted[i];
    uf_uid[m] = static_cast<uint32_t>(ck >> 8);
    uf_fold[m] = static_cast<uint8_t>(ck & 0xFFu);
  }
}

__global__ void BuildUIDSegBoundsKernel(const uint32_t* __restrict__ uf_uid,
                                        int32_t n_uf,
                                        int32_t* __restrict__ seg_lo,
                                        int32_t* __restrict__ seg_hi) {
  const int32_t m = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (m >= n_uf) return;
  const uint32_t u = uf_uid[m];
  if (m == 0 || uf_uid[m - 1] != u) {
    seg_lo[u] = m;
  }
  if (m == n_uf - 1 || uf_uid[m + 1] != u) {
    seg_hi[u] = m + 1;
  }
}

__device__ __forceinline__ void NeumaierAddCTR(double x, double* sum, double* comp) {
  const double t = *sum + x;
  if (fabs(*sum) >= fabs(x)) {
    *comp += (*sum - t) + x;
  } else {
    *comp += (x - t) + *sum;
  }
  *sum = t;
}

// Exact complement sum_{g != fi} with ascending fold summation for <= 16 folds (bit-identical to CPU
// even under signed cancellation like [0, 1e16, -1e16, 1]) and Neumaier-compensated prefix+suffix above 16.
__global__ void ComputeFoldComplementPairKernel(const int32_t* __restrict__ seg_lo,
                                                const int32_t* __restrict__ seg_hi,
                                                const double2* __restrict__ uf_pair,
                                                int32_t n_uniq,
                                                double2* __restrict__ out_other_pair) {
  const int32_t u = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (u >= n_uniq) return;
  const int32_t lo = seg_lo[u];
  const int32_t hi = seg_hi[u];
  if (hi - lo <= 16) {
    for (int32_t m = lo; m < hi; ++m) {
      double oc = 0.0;
      double os = 0.0;
      for (int32_t g = lo; g < hi; ++g) {
        if (g != m) {
          oc += uf_pair[g].x;
          os += uf_pair[g].y;
        }
      }
      out_other_pair[m] = make_double2(oc, os);
    }
    return;
  }
  double pc = 0.0, pc_c = 0.0;
  double ps = 0.0, ps_c = 0.0;
  for (int32_t m = lo; m < hi; ++m) {
    out_other_pair[m] = make_double2(pc + pc_c, ps + ps_c);
    NeumaierAddCTR(uf_pair[m].x, &pc, &pc_c);
    NeumaierAddCTR(uf_pair[m].y, &ps, &ps_c);
  }
  double sc = 0.0, sc_c = 0.0;
  double ss = 0.0, ss_c = 0.0;
  for (int32_t m = hi - 1; m >= lo; --m) {
    out_other_pair[m].x += (sc + sc_c);
    out_other_pair[m].y += (ss + ss_c);
    NeumaierAddCTR(uf_pair[m].x, &sc, &sc_c);
    NeumaierAddCTR(uf_pair[m].y, &ss, &ss_c);
  }
}

__global__ void ComputeFoldComplementDblKernel(const int32_t* __restrict__ seg_lo,
                                               const int32_t* __restrict__ seg_hi,
                                               const double* __restrict__ uf_val,
                                               int32_t n_uniq,
                                               double* __restrict__ out_other_val) {
  const int32_t u = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (u >= n_uniq) return;
  const int32_t lo = seg_lo[u];
  const int32_t hi = seg_hi[u];
  if (hi - lo <= 16) {
    for (int32_t m = lo; m < hi; ++m) {
      double os = 0.0;
      for (int32_t g = lo; g < hi; ++g) {
        if (g != m) {
          os += uf_val[g];
        }
      }
      out_other_val[m] = os;
    }
    return;
  }
  double p = 0.0, p_c = 0.0;
  for (int32_t m = lo; m < hi; ++m) {
    out_other_val[m] = p + p_c;
    NeumaierAddCTR(uf_val[m], &p, &p_c);
  }
  double s = 0.0, s_c = 0.0;
  for (int32_t m = hi - 1; m >= lo; --m) {
    out_other_val[m] += (s + s_c);
    NeumaierAddCTR(uf_val[m], &s, &s_c);
  }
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
__global__ void WriteScalarFoldOOFKernel(const int32_t* __restrict__ sorted_rows,
                                         const uint32_t* __restrict__ sorted_uf,
                                         const uint8_t* __restrict__ uf_fold,
                                         const double2* __restrict__ other_pair,
                                         const double* __restrict__ fold_count_scale,
                                         const double* __restrict__ fold_prior_other,
                                         const double* __restrict__ priors,
                                         int32_t n_priors,
                                         int32_t nrow,
                                         int32_t group_width,
                                         int32_t spec_col_offset,
                                         OUT_T* __restrict__ out_ctr) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const int32_t r = sorted_rows[i];
  const uint32_t m = sorted_uf[i];
  const int32_t fi = static_cast<int32_t>(uf_fold[m]);
  const double tr_c = other_pair[m].x;
  const double tr_s = other_pair[m].y;
  const double scale = fold_count_scale[fi];
  const double pf = fold_prior_other[fi];
  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(group_width) +
                      static_cast<size_t>(spec_col_offset);
  out_ctr[base] = static_cast<OUT_T>(log1p(tr_c * scale));
  for (int32_t pi = 0; pi < n_priors; ++pi) {
    out_ctr[base + 1u + static_cast<size_t>(pi)] =
        static_cast<OUT_T>(ComputeSmoothedCTROTSDevice(tr_s, tr_c, priors[pi], pf));
  }
}

template <typename OUT_T>
__global__ void WriteMulticlassFoldFreqKernel(const int32_t* __restrict__ sorted_rows,
                                              const uint32_t* __restrict__ sorted_uf,
                                              const uint8_t* __restrict__ uf_fold,
                                              const double* __restrict__ other_cnt,
                                              const double* __restrict__ fold_count_scale,
                                              int32_t nrow,
                                              int32_t group_width,
                                              int32_t spec_col_offset,
                                              OUT_T* __restrict__ out_ctr) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const int32_t r = sorted_rows[i];
  const uint32_t m = sorted_uf[i];
  const int32_t fi = static_cast<int32_t>(uf_fold[m]);
  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(group_width) +
                      static_cast<size_t>(spec_col_offset);
  out_ctr[base] = static_cast<OUT_T>(log1p(other_cnt[m] * fold_count_scale[fi]));
}

template <typename OUT_T>
__global__ void WriteMulticlassFoldChannelKernel(const int32_t* __restrict__ sorted_rows,
                                                 const uint32_t* __restrict__ sorted_uf,
                                                 const uint8_t* __restrict__ uf_fold,
                                                 const double* __restrict__ other_cnt,
                                                 const double* __restrict__ other_sum_t,
                                                 const double* __restrict__ fold_prior_other,
                                                 const double* __restrict__ priors,
                                                 int32_t n_priors,
                                                 int32_t nt,
                                                 int32_t target_idx,
                                                 int32_t nrow,
                                                 int32_t group_width,
                                                 int32_t spec_col_offset,
                                                 OUT_T* __restrict__ out_ctr) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (i >= nrow) return;
  const int32_t r = sorted_rows[i];
  const uint32_t m = sorted_uf[i];
  const int32_t fi = static_cast<int32_t>(uf_fold[m]);
  const double tr_c = other_cnt[m];
  const double tr_s = other_sum_t[m];
  const double pf = fold_prior_other[static_cast<size_t>(fi) * static_cast<size_t>(nt) +
                                     static_cast<size_t>(target_idx)];
  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(group_width) +
                      static_cast<size_t>(spec_col_offset) + 1u +
                      static_cast<size_t>(target_idx) * static_cast<size_t>(n_priors);
  for (int32_t pi = 0; pi < n_priors; ++pi) {
    out_ctr[base + static_cast<size_t>(pi)] =
        static_cast<OUT_T>(ComputeSmoothedCTROTSDevice(tr_s, tr_c, priors[pi], pf));
  }
}

template <typename OUT_T>
__global__ void LookupAndWriteRSFCFoldCompScalarKernel(const double* __restrict__ rsfc_cols,
                                                       int32_t nrow,
                                                       const int32_t* __restrict__ val_rows,
                                                       int32_t n_val,
                                                       int32_t k,
                                                       const int32_t* __restrict__ lcols,
                                                       const uint8_t* __restrict__ is_binned,
                                                       const int32_t* __restrict__ edge_off,
                                                       const double* __restrict__ edges,
                                                       const uint64_t* __restrict__ c_keys,
                                                       const double2* __restrict__ c_pair,
                                                       int32_t n_cuniq,
                                                       double scale,
                                                       double pf,
                                                       const double* __restrict__ priors,
                                                       int32_t n_priors,
                                                       int32_t group_width,
                                                       int32_t spec_col_offset,
                                                       OUT_T* __restrict__ out_ctr) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (idx >= n_val) return;
  const int32_t r = val_rows[idx];
  const uint64_t h = HashRSFCRowDevCTR(rsfc_cols, nrow, r, k, lcols, is_binned, edge_off, edges);
  int32_t l = 0;
  int32_t hi = n_cuniq;
  while (l < hi) {
    const int32_t mid = l + ((hi - l) >> 1);
    if (c_keys[mid] < h) {
      l = mid + 1;
    } else {
      hi = mid;
    }
  }
  const bool found = (l < n_cuniq && c_keys[l] == h);
  const double tr_c = found ? c_pair[l].x : 0.0;
  const double tr_s = found ? c_pair[l].y : 0.0;
  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(group_width) +
                      static_cast<size_t>(spec_col_offset);
  out_ctr[base] = static_cast<OUT_T>(log1p(tr_c * scale));
  for (int32_t pi = 0; pi < n_priors; ++pi) {
    out_ctr[base + 1u + static_cast<size_t>(pi)] =
        static_cast<OUT_T>(ComputeSmoothedCTROTSDevice(tr_s, tr_c, priors[pi], pf));
  }
}

template <typename OUT_T>
__global__ void LookupAndWriteRSFCFoldCompMulticlassKernel(const double* __restrict__ rsfc_cols,
                                                           int32_t nrow,
                                                           const int32_t* __restrict__ val_rows,
                                                           int32_t n_val,
                                                           int32_t k,
                                                           const int32_t* __restrict__ lcols,
                                                           const uint8_t* __restrict__ is_binned,
                                                           const int32_t* __restrict__ edge_off,
                                                           const double* __restrict__ edges,
                                                           const uint64_t* __restrict__ c_keys,
                                                           const double* __restrict__ c_cnt,
                                                           const double* __restrict__ c_sums_by_t,
                                                           int32_t n_cuniq,
                                                           int32_t nt,
                                                           double scale,
                                                           const double* __restrict__ fold_prior_fi,
                                                           const double* __restrict__ priors,
                                                           int32_t n_priors,
                                                           int32_t group_width,
                                                           int32_t spec_col_offset,
                                                           OUT_T* __restrict__ out_ctr) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (idx >= n_val) return;
  const int32_t r = val_rows[idx];
  const uint64_t h = HashRSFCRowDevCTR(rsfc_cols, nrow, r, k, lcols, is_binned, edge_off, edges);
  int32_t l = 0;
  int32_t hi = n_cuniq;
  while (l < hi) {
    const int32_t mid = l + ((hi - l) >> 1);
    if (c_keys[mid] < h) {
      l = mid + 1;
    } else {
      hi = mid;
    }
  }
  const bool found = (l < n_cuniq && c_keys[l] == h);
  const double tr_c = found ? c_cnt[l] : 0.0;
  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(group_width) +
                      static_cast<size_t>(spec_col_offset);
  out_ctr[base] = static_cast<OUT_T>(log1p(tr_c * scale));
  size_t off = 1u;
  for (int32_t t = 0; t < nt; ++t) {
    const double tr_s = found ? c_sums_by_t[static_cast<size_t>(t) * static_cast<size_t>(n_cuniq) +
                                            static_cast<size_t>(l)]
                              : 0.0;
    const double pf = fold_prior_fi[t];
    for (int32_t pi = 0; pi < n_priors; ++pi) {
      out_ctr[base + off++] = static_cast<OUT_T>(ComputeSmoothedCTROTSDevice(tr_s, tr_c, priors[pi], pf));
    }
  }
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
                        int nthreads,
                        void* dst_void) {
  OUT_T* dst = reinterpret_cast<OUT_T*>(dst_void);
  const int cp_threads = (nrow >= 2048) ? nthreads : 1;
  (void)cp_threads;
  #pragma omp parallel for num_threads(cp_threads) schedule(static)
  for (int64_t r = 0; r < nrow; ++r) {
    const OUT_T* src_r = host_group + static_cast<size_t>(r) * static_cast<size_t>(group_width);
    OUT_T* dst_r = dst + static_cast<size_t>(r) * static_cast<size_t>(out_width) + static_cast<size_t>(col_dst_off);
    std::memcpy(dst_r, src_r, static_cast<size_t>(group_width) * sizeof(OUT_T));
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

struct CachedFoldColBin {
  bool computed = false;
  uint8_t is_binned = 0;
  std::vector<double> edges;
};

}  // namespace

void ValidateCatCTRCUDADevice(int gpu_device_id) {
  int dev_count = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDeviceCount(&dev_count));
  const int dev = (gpu_device_id >= 0) ? gpu_device_id : 0;
  if (dev_count <= 0 || dev >= dev_count) {
    Log::Fatal("GPU CatCTRPool fit: invalid gpu_device_id %d (available CUDA devices: %d).", dev, dev_count);
  }
  ScopedCTRDeviceGuard dev_guard(dev);
}

void FitCatCTRCUDA(
    const void* data,
    int data_type,
    int64_t nrow_i64,
    int32_t ncol,
    int is_row_major,
    const std::vector<std::vector<uint32_t>>& encoded_cols,
    const std::vector<std::pair<int32_t, int32_t>>& spec_local_pairs,
    const std::vector<std::vector<int32_t>>& rsfc_raw_cols,
    const std::vector<uint8_t>& col_is_num_rsfc,
    const std::vector<uint8_t>& col_is_binned_full,
    const std::vector<std::vector<double>>& col_bin_edges_by_raw,
    int32_t nt,
    bool is_multiclass,
    const double* y,
    const std::vector<int32_t>& y_cls,
    const double* sample_weight,
    const std::vector<double>& global_priors,
    const std::vector<double>& eff_priors,
    bool use_fold_oof,
    int F,
    const uint8_t* fold_ids,
    const int fold_to_idx[256],
    const std::vector<double>& fold_prior_other,
    const std::vector<double>& fold_count_scale,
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
  const int32_t num_cat_specs = static_cast<int32_t>(spec_local_pairs.size());
  const int32_t num_rsfc_specs = static_cast<int32_t>(rsfc_raw_cols.size());
  const int32_t num_specs = num_cat_specs + num_rsfc_specs;
  if (nrow_i64 <= 0 || num_specs == 0) {
    return;
  }
  if (nrow_i64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - kCTRBlock) {
    Log::Fatal("GPU CatCTRPool fit requires nrow <= INT32_MAX - %d, got %" PRId64, kCTRBlock, nrow_i64);
  }
  const int32_t nrow = static_cast<int32_t>(nrow_i64);
  const int32_t n_priors = static_cast<int32_t>(eff_priors.size());
  const int32_t feats_per_spec = 1 + nt * n_priors;
  const int32_t n_perms = static_cast<int32_t>(perms.size());
  const int dev = (gpu_device_id >= 0) ? gpu_device_id : 0;
  ScopedCTRDeviceGuard dev_guard(dev);

  const int blocks_n = DivUpCTR(nrow_i64);

  // Upload encoded categorical columns [C * nrow] once (may be empty for RSFC-only numeric mode).
  const size_t C = encoded_cols.size();
  CUDAVector<uint32_t> d_encoded_cols;
  if (C > 0 && num_cat_specs > 0) {
    d_encoded_cols.Resize(C * static_cast<size_t>(nrow));
    for (size_t ci = 0; ci < C; ++ci) {
      CopyFromHostToCUDADevice<uint32_t>(
          d_encoded_cols.RawData() + ci * static_cast<size_t>(nrow),
          encoded_cols[ci].data(), static_cast<size_t>(nrow), __FILE__, __LINE__);
    }
  }

  // Upload unique raw columns referenced by RSFC specs (when num_rsfc_specs > 0).
  std::vector<int32_t> rsfc_unique_cols;
  std::unordered_map<int32_t, int32_t> raw_to_rsfc_local;
  CUDAVector<double> d_rsfc_cols;
  if (num_rsfc_specs > 0) {
    for (const auto& rcols : rsfc_raw_cols) {
      for (int32_t rc : rcols) {
        rsfc_unique_cols.push_back(rc);
      }
    }
    std::sort(rsfc_unique_cols.begin(), rsfc_unique_cols.end());
    rsfc_unique_cols.erase(std::unique(rsfc_unique_cols.begin(), rsfc_unique_cols.end()), rsfc_unique_cols.end());
    const size_t n_ucols = rsfc_unique_cols.size();
    for (size_t i = 0; i < n_ucols; ++i) {
      raw_to_rsfc_local[rsfc_unique_cols[i]] = static_cast<int32_t>(i);
    }
    if (n_ucols > 0) {
      d_rsfc_cols.Resize(n_ucols * static_cast<size_t>(nrow));
      std::vector<double> h_col(static_cast<size_t>(nrow));
      for (size_t ui = 0; ui < n_ucols; ++ui) {
        const int32_t rc = rsfc_unique_cols[ui];
        for (int64_t r = 0; r < nrow_i64; ++r) {
          h_col[static_cast<size_t>(r)] = ReadInputScalarHostCTR(data, data_type, nrow_i64, ncol, is_row_major, r, rc);
        }
        CopyFromHostToCUDADevice<double>(
            d_rsfc_cols.RawData() + ui * static_cast<size_t>(nrow),
            h_col.data(), static_cast<size_t>(nrow), __FILE__, __LINE__);
      }
    }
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

  CUDAVector<int32_t> d_rsfc_lcols_dev;
  CUDAVector<uint8_t> d_rsfc_is_binned_dev;
  CUDAVector<int32_t> d_rsfc_edge_off_dev;
  CUDAVector<double> d_rsfc_edges_dev;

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

  auto launch_full_spec_keys = [&](int32_t s) {
    if (s < num_cat_specs) {
      const int32_t la = spec_local_pairs[static_cast<size_t>(s)].first;
      const int32_t lb = spec_local_pairs[static_cast<size_t>(s)].second;
      const uint32_t* col_a = d_encoded_cols.RawDataReadOnly() + static_cast<size_t>(la) * static_cast<size_t>(nrow);
      const uint32_t* col_b =
          (lb >= 0) ? (d_encoded_cols.RawDataReadOnly() + static_cast<size_t>(lb) * static_cast<size_t>(nrow))
                    : nullptr;
      PackSpecKeysKernel<<<blocks_n, kCTRBlock>>>(col_a, col_b, nrow, d_keys_in.RawData(), d_rows_in.RawData());
    } else {
      const auto& rcols = rsfc_raw_cols[static_cast<size_t>(s - num_cat_specs)];
      const int32_t k = static_cast<int32_t>(rcols.size());
      std::vector<int32_t> h_lcols(static_cast<size_t>(k));
      std::vector<uint8_t> h_is_b(static_cast<size_t>(k), 0u);
      std::vector<int32_t> h_eoff(static_cast<size_t>(k) + 1u, 0);
      std::vector<double> h_edges;
      for (int32_t m = 0; m < k; ++m) {
        const int32_t rc = rcols[static_cast<size_t>(m)];
        h_lcols[static_cast<size_t>(m)] = raw_to_rsfc_local.at(rc);
        h_is_b[static_cast<size_t>(m)] = col_is_binned_full[static_cast<size_t>(rc)];
        const auto& be = col_bin_edges_by_raw[static_cast<size_t>(rc)];
        h_edges.insert(h_edges.end(), be.begin(), be.end());
        h_eoff[static_cast<size_t>(m + 1)] = static_cast<int32_t>(h_edges.size());
      }
      d_rsfc_lcols_dev.InitFromHostVector(h_lcols);
      d_rsfc_is_binned_dev.InitFromHostVector(h_is_b);
      d_rsfc_edge_off_dev.InitFromHostVector(h_eoff);
      if (h_edges.empty()) {
        h_edges.push_back(0.0);
      }
      d_rsfc_edges_dev.InitFromHostVector(h_edges);
      HashRSFCFullKeysKernel<<<blocks_n, kCTRBlock>>>(
          d_rsfc_cols.RawDataReadOnly(), nrow, k,
          d_rsfc_lcols_dev.RawDataReadOnly(), d_rsfc_is_binned_dev.RawDataReadOnly(),
          d_rsfc_edge_off_dev.RawDataReadOnly(), d_rsfc_edges_dev.RawDataReadOnly(),
          d_keys_in.RawData(), d_rows_in.RawData());
    }
  };

  auto build_full_table_for_spec = [&](int32_t s, uint32_t* out_row_uid_ptr, int32_t* out_n_uniq) {
    launch_full_spec_keys(s);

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
    *out_n_uniq = n_uniq;
    const int blocks_u = DivUpCTR(n_uniq);

    ScatterUIDAndKeysKernel<<<blocks_n, kCTRBlock>>>(
        d_keys_sorted.RawDataReadOnly(), d_rows_sorted.RawDataReadOnly(),
        d_is_head.RawDataReadOnly(), d_uid_incl.RawDataReadOnly(),
        nrow, out_row_uid_ptr, d_sorted_uid.RawData(), d_uniq_keys.RawData());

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
  };

  const bool need_out = (out_perms != nullptr);

  // =========================================================================
  // Path A: Fold-clean Out-of-Fold (use_fold_oof == true)
  // =========================================================================
  if (use_fold_oof) {
    if (!need_out) {
      for (int32_t s = 0; s < num_specs; ++s) {
        int32_t n_uniq = 0;
        build_full_table_for_spec(s, nullptr, &n_uniq);
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      return;
    }

    const bool write_f64 = (out_dtype == C_API_DTYPE_FLOAT64);
    const size_t elem_bytes = write_f64 ? sizeof(double) : sizeof(float);
    const size_t max_group_bytes = size_t(256) << 20;
    const size_t spec_bytes = static_cast<size_t>(nrow) * static_cast<size_t>(feats_per_spec) * elem_bytes;
    const int32_t max_specs_per_group =
        std::max<int32_t>(1, static_cast<int32_t>(std::min<size_t>(
                                 static_cast<size_t>(num_specs),
                                 std::max<size_t>(1u, max_group_bytes / std::max<size_t>(spec_bytes, 1u)))));
    const size_t max_group_elems = static_cast<size_t>(nrow) *
                                   static_cast<size_t>(max_specs_per_group) *
                                   static_cast<size_t>(feats_per_spec);

    // Dense fold index [0, F) per row uploaded once.
    std::vector<uint8_t> h_row_fold(static_cast<size_t>(nrow));
    for (int32_t r = 0; r < nrow; ++r) {
      h_row_fold[static_cast<size_t>(r)] = static_cast<uint8_t>(fold_to_idx[fold_ids[r]]);
    }
    CUDAVector<uint8_t> d_row_fold;
    d_row_fold.InitFromHostVector(h_row_fold);
    CUDAVector<double> d_fold_prior_other;
    d_fold_prior_other.InitFromHostVector(fold_prior_other);
    CUDAVector<double> d_fold_count_scale;
    d_fold_count_scale.InitFromHostVector(fold_count_scale);

    // Shared fold-OOF workspaces.
    CUDAVector<uint32_t> d_row_uid(static_cast<size_t>(nrow));
    CUDAVector<uint32_t> d_uf_uid(static_cast<size_t>(nrow));
    CUDAVector<uint8_t> d_uf_fold(static_cast<size_t>(nrow));
    CUDAVector<int32_t> d_seg_lo(static_cast<size_t>(nrow));
    CUDAVector<int32_t> d_seg_hi(static_cast<size_t>(nrow));
    CUDAVector<double2> d_other_pair;
    CUDAVector<double> d_other_sum;
    if (!is_multiclass) {
      d_other_pair.Resize(static_cast<size_t>(nrow));
    } else {
      d_other_sum.Resize(static_cast<size_t>(nrow));
    }

    // Check if any RSFC spec references a numeric column (requires fold-complement re-binning).
    bool any_rsfc_num = false;
    std::vector<uint8_t> spec_needs_fold_comp(static_cast<size_t>(num_specs), 0u);
    for (int32_t rs = 0; rs < num_rsfc_specs; ++rs) {
      for (int32_t rc : rsfc_raw_cols[static_cast<size_t>(rs)]) {
        if (col_is_num_rsfc[static_cast<size_t>(rc)] != 0u) {
          spec_needs_fold_comp[static_cast<size_t>(num_cat_specs + rs)] = 1u;
          any_rsfc_num = true;
          break;
        }
      }
    }

    // Optional workspaces for fold-complement numeric RSFC OOF.
    CUDAVector<int32_t> d_all_rows_iota;
    CUDAVector<uint8_t> d_is_comp_flag;
    CUDAVector<uint8_t> d_is_val_flag;
    CUDAVector<int32_t> d_comp_rows;
    CUDAVector<int32_t> d_val_rows;
    CUDAVector<double> d_fin_in;
    CUDAVector<double> d_fin_sorted;
    CUDAVector<int32_t> d_cls_flags;
    CUDAVector<double> d_q_samples;
    CUDAVector<double> d_comp_sums_by_t;
    std::vector<CachedFoldColBin> fold_col_bin_cache;
    if (any_rsfc_num) {
      d_all_rows_iota.Resize(static_cast<size_t>(nrow));
      FillIotaI32Kernel<<<blocks_n, kCTRBlock>>>(nrow, d_all_rows_iota.RawData());
      d_is_comp_flag.Resize(static_cast<size_t>(nrow));
      d_is_val_flag.Resize(static_cast<size_t>(nrow));
      d_comp_rows.Resize(static_cast<size_t>(nrow));
      d_val_rows.Resize(static_cast<size_t>(nrow));
      d_fin_in.Resize(static_cast<size_t>(nrow));
      d_fin_sorted.Resize(static_cast<size_t>(nrow));
      d_cls_flags.Resize(2);
      d_q_samples.Resize(1 + kRSFCBinsDev);
      fold_col_bin_cache.resize(rsfc_unique_cols.size() * static_cast<size_t>(F));
    }

    auto get_fold_comp_col_bin = [&](int32_t local_col, int fi) -> const CachedFoldColBin& {
      auto& entry = fold_col_bin_cache[static_cast<size_t>(local_col) * static_cast<size_t>(F) +
                                       static_cast<size_t>(fi)];
      if (entry.computed) {
        return entry;
      }
      entry.computed = true;
      const double* col_ptr = d_rsfc_cols.RawDataReadOnly() + static_cast<size_t>(local_col) * static_cast<size_t>(nrow);
      MarkValidFoldCompNumKernel<<<blocks_n, kCTRBlock>>>(
          col_ptr, d_row_fold.RawDataReadOnly(),
          (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
          static_cast<uint8_t>(fi), nrow, d_is_comp_flag.RawData());
      size_t temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
          nullptr, temp_bytes, col_ptr, d_is_comp_flag.RawDataReadOnly(),
          d_fin_in.RawData(), d_num_runs.RawData(), nrow));
      EnsureTempStorage(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
          d_cub_temp.RawData(), temp_bytes, col_ptr, d_is_comp_flag.RawDataReadOnly(),
          d_fin_in.RawData(), d_num_runs.RawData(), nrow));
      int32_t n_fin = 0;
      CopyFromCUDADeviceToHost<int32_t>(&n_fin, d_num_runs.RawDataReadOnly(), 1, __FILE__, __LINE__);
      if (n_fin < 32) {
        entry.is_binned = 1u;
        entry.edges.clear();
        return entry;
      }
      temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortKeys(
          nullptr, temp_bytes, d_fin_in.RawDataReadOnly(), d_fin_sorted.RawData(), n_fin));
      EnsureTempStorage(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortKeys(
          d_cub_temp.RawData(), temp_bytes, d_fin_in.RawDataReadOnly(), d_fin_sorted.RawData(), n_fin));

      const int32_t zero_flags[2] = {0, 0};
      CopyFromHostToCUDADevice<int32_t>(d_cls_flags.RawData(), zero_flags, 2, __FILE__, __LINE__);
      const int blocks_fin = DivUpCTR(n_fin);
      ClassifySortedFinColKernel<<<blocks_fin, kCTRBlock>>>(
          d_fin_sorted.RawDataReadOnly(), n_fin, d_cls_flags.RawData(), d_cls_flags.RawData() + 1);
      ExtractQuantileSamplesKernel<<<1, 1>>>(d_fin_sorted.RawDataReadOnly(), n_fin, d_q_samples.RawData());
      int32_t h_flags[2] = {0, 0};
      double h_q[1 + kRSFCBinsDev] = {};
      CopyFromCUDADeviceToHost<int32_t>(h_flags, d_cls_flags.RawDataReadOnly(), 2, __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<double>(h_q, d_q_samples.RawDataReadOnly(), 1 + kRSFCBinsDev, __FILE__, __LINE__);
      if (h_q[0] == h_q[1]) {
        entry.is_binned = 1u;
        entry.edges.clear();
      } else if (h_flags[0] == 0 && h_flags[1] >= 2 && h_flags[1] <= 8) {
        entry.is_binned = 0u;
        entry.edges.clear();
      } else {
        entry.is_binned = 1u;
        entry.edges.clear();
        for (size_t b = 1; b < kRSFCBinsDev; ++b) {
          const double e = static_cast<double>(static_cast<float>(h_q[1 + b]));
          if (std::isfinite(e) && (entry.edges.empty() || e > entry.edges.back())) {
            entry.edges.push_back(e);
          }
        }
      }
      return entry;
    };

    CUDAVector<uint8_t> d_group_out(max_group_elems * elem_bytes);
    std::vector<uint8_t> h_group_out(max_group_elems * elem_bytes);

    for (int32_t g0 = 0; g0 < num_specs; g0 += max_specs_per_group) {
      const int32_t g_specs = std::min<int32_t>(max_specs_per_group, num_specs - g0);
      const int32_t g_width = g_specs * feats_per_spec;
      const size_t g_elems = static_cast<size_t>(nrow) * static_cast<size_t>(g_width);

      for (int32_t gs = 0; gs < g_specs; ++gs) {
        const int32_t s = g0 + gs;
        const int32_t spec_off = gs * feats_per_spec;
        int32_t n_uniq = 0;
        const bool is_fold_comp_rsfc = (spec_needs_fold_comp[static_cast<size_t>(s)] != 0u);
        build_full_table_for_spec(s, is_fold_comp_rsfc ? nullptr : d_row_uid.RawData(), &n_uniq);

        if (!is_fold_comp_rsfc) {
          // Regular fold-OOF via (uid << 8 | fold) sort + ReduceByKey + prefix/suffix complement.
          PackFoldCompositeKeyKernel<<<blocks_n, kCTRBlock>>>(
              d_row_uid.RawDataReadOnly(), d_row_fold.RawDataReadOnly(),
              nrow, d_keys_in.RawData(), d_rows_in.RawData());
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

          uint32_t n_uf_u32 = 0;
          CopyFromCUDADeviceToHost<uint32_t>(
              &n_uf_u32, d_uid_incl.RawDataReadOnly() + (nrow - 1), 1, __FILE__, __LINE__);
          const int32_t n_uf = static_cast<int32_t>(n_uf_u32);
          const int blocks_uf = DivUpCTR(n_uf);
          const int blocks_u = DivUpCTR(n_uniq);

          ScatterUFMetaKernel<<<blocks_n, kCTRBlock>>>(
              d_keys_sorted.RawDataReadOnly(), d_is_head.RawDataReadOnly(), d_uid_incl.RawDataReadOnly(),
              nrow, d_sorted_uid.RawData(), d_uf_uid.RawData(), d_uf_fold.RawData());
          BuildUIDSegBoundsKernel<<<blocks_uf, kCTRBlock>>>(
              d_uf_uid.RawDataReadOnly(), n_uf, d_seg_lo.RawData(), d_seg_hi.RawData());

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
            ComputeFoldComplementPairKernel<<<blocks_u, kCTRBlock>>>(
                d_seg_lo.RawDataReadOnly(), d_seg_hi.RawDataReadOnly(),
                d_pair_out.RawDataReadOnly(), n_uniq, d_other_pair.RawData());
            if (!write_f64) {
              WriteScalarFoldOOFKernel<float><<<blocks_n, kCTRBlock>>>(
                  d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(), d_uf_fold.RawDataReadOnly(),
                  d_other_pair.RawDataReadOnly(), d_fold_count_scale.RawDataReadOnly(),
                  d_fold_prior_other.RawDataReadOnly(), d_priors.RawDataReadOnly(),
                  n_priors, nrow, g_width, spec_off, reinterpret_cast<float*>(d_group_out.RawData()));
            } else {
              WriteScalarFoldOOFKernel<double><<<blocks_n, kCTRBlock>>>(
                  d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(), d_uf_fold.RawDataReadOnly(),
                  d_other_pair.RawDataReadOnly(), d_fold_count_scale.RawDataReadOnly(),
                  d_fold_prior_other.RawDataReadOnly(), d_priors.RawDataReadOnly(),
                  n_priors, nrow, g_width, spec_off, reinterpret_cast<double*>(d_group_out.RawData()));
            }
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
            ComputeFoldComplementDblKernel<<<blocks_u, kCTRBlock>>>(
                d_seg_lo.RawDataReadOnly(), d_seg_hi.RawDataReadOnly(),
                d_dbl_out.RawDataReadOnly(), n_uniq, d_prior_cnt.RawData());
            if (!write_f64) {
              WriteMulticlassFoldFreqKernel<float><<<blocks_n, kCTRBlock>>>(
                  d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(), d_uf_fold.RawDataReadOnly(),
                  d_prior_cnt.RawDataReadOnly(), d_fold_count_scale.RawDataReadOnly(),
                  nrow, g_width, spec_off, reinterpret_cast<float*>(d_group_out.RawData()));
            } else {
              WriteMulticlassFoldFreqKernel<double><<<blocks_n, kCTRBlock>>>(
                  d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(), d_uf_fold.RawDataReadOnly(),
                  d_prior_cnt.RawDataReadOnly(), d_fold_count_scale.RawDataReadOnly(),
                  nrow, g_width, spec_off, reinterpret_cast<double*>(d_group_out.RawData()));
            }
            for (int32_t t = 0; t < nt; ++t) {
              GatherClassWeightKernel<<<blocks_n, kCTRBlock>>>(
                  d_rows_sorted.RawDataReadOnly(), d_y_cls.RawDataReadOnly(),
                  (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
                  t, nrow, d_dbl_in.RawData());
              CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
                  d_cub_temp.RawData(), temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
                  d_dbl_in.RawDataReadOnly(), d_dbl_out.RawData(), d_num_runs.RawData(), DoubleAdd{}, nrow));
              ComputeFoldComplementDblKernel<<<blocks_u, kCTRBlock>>>(
                  d_seg_lo.RawDataReadOnly(), d_seg_hi.RawDataReadOnly(),
                  d_dbl_out.RawDataReadOnly(), n_uniq, d_other_sum.RawData());
              if (!write_f64) {
                WriteMulticlassFoldChannelKernel<float><<<blocks_n, kCTRBlock>>>(
                    d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(), d_uf_fold.RawDataReadOnly(),
                    d_prior_cnt.RawDataReadOnly(), d_other_sum.RawDataReadOnly(),
                    d_fold_prior_other.RawDataReadOnly(), d_priors.RawDataReadOnly(),
                    n_priors, nt, t, nrow, g_width, spec_off, reinterpret_cast<float*>(d_group_out.RawData()));
              } else {
                WriteMulticlassFoldChannelKernel<double><<<blocks_n, kCTRBlock>>>(
                    d_rows_sorted.RawDataReadOnly(), d_sorted_uid.RawDataReadOnly(), d_uf_fold.RawDataReadOnly(),
                    d_prior_cnt.RawDataReadOnly(), d_other_sum.RawDataReadOnly(),
                    d_fold_prior_other.RawDataReadOnly(), d_priors.RawDataReadOnly(),
                    n_priors, nt, t, nrow, g_width, spec_off, reinterpret_cast<double*>(d_group_out.RawData()));
              }
            }
          }
        } else {
          // Fold-complement numeric RSFC OOF: per-fold re-binning + complement hash table on GPU.
          const auto& rcols = rsfc_raw_cols[static_cast<size_t>(s - num_cat_specs)];
          const int32_t k = static_cast<int32_t>(rcols.size());
          std::vector<int32_t> h_lcols(static_cast<size_t>(k));
          for (int32_t m = 0; m < k; ++m) {
            h_lcols[static_cast<size_t>(m)] = raw_to_rsfc_local.at(rcols[static_cast<size_t>(m)]);
          }
          d_rsfc_lcols_dev.InitFromHostVector(h_lcols);

          for (int fi = 0; fi < F; ++fi) {
            std::vector<uint8_t> h_f_binned(static_cast<size_t>(k), 0u);
            std::vector<int32_t> h_f_eoff(static_cast<size_t>(k) + 1u, 0);
            std::vector<double> h_f_edges;
            for (int32_t m = 0; m < k; ++m) {
              const int32_t rc = rcols[static_cast<size_t>(m)];
              if (col_is_num_rsfc[static_cast<size_t>(rc)] != 0u) {
                const auto& info = get_fold_comp_col_bin(h_lcols[static_cast<size_t>(m)], fi);
                h_f_binned[static_cast<size_t>(m)] = info.is_binned;
                h_f_edges.insert(h_f_edges.end(), info.edges.begin(), info.edges.end());
              }
              h_f_eoff[static_cast<size_t>(m + 1)] = static_cast<int32_t>(h_f_edges.size());
            }
            d_rsfc_is_binned_dev.InitFromHostVector(h_f_binned);
            d_rsfc_edge_off_dev.InitFromHostVector(h_f_eoff);
            if (h_f_edges.empty()) {
              h_f_edges.push_back(0.0);
            }
            d_rsfc_edges_dev.InitFromHostVector(h_f_edges);

            MarkFoldSplitFlagsKernel<<<blocks_n, kCTRBlock>>>(
                d_row_fold.RawDataReadOnly(), static_cast<uint8_t>(fi), nrow,
                d_is_comp_flag.RawData(), d_is_val_flag.RawData());

            size_t temp_bytes = 0;
            CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
                nullptr, temp_bytes, d_all_rows_iota.RawDataReadOnly(), d_is_comp_flag.RawDataReadOnly(),
                d_comp_rows.RawData(), d_num_runs.RawData(), nrow));
            EnsureTempStorage(&d_cub_temp, temp_bytes);
            CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
                d_cub_temp.RawData(), temp_bytes, d_all_rows_iota.RawDataReadOnly(), d_is_comp_flag.RawDataReadOnly(),
                d_comp_rows.RawData(), d_num_runs.RawData(), nrow));
            int32_t n_comp = 0;
            CopyFromCUDADeviceToHost<int32_t>(&n_comp, d_num_runs.RawDataReadOnly(), 1, __FILE__, __LINE__);

            CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
                d_cub_temp.RawData(), temp_bytes, d_all_rows_iota.RawDataReadOnly(), d_is_val_flag.RawDataReadOnly(),
                d_val_rows.RawData(), d_num_runs.RawData(), nrow));
            int32_t n_val = 0;
            CopyFromCUDADeviceToHost<int32_t>(&n_val, d_num_runs.RawDataReadOnly(), 1, __FILE__, __LINE__);
            if (n_val <= 0) continue;

            int32_t n_cuniq = 0;
            if (n_comp > 0) {
              const int blocks_c = DivUpCTR(n_comp);
              HashRSFCSubsetKeysKernel<<<blocks_c, kCTRBlock>>>(
                  d_rsfc_cols.RawDataReadOnly(), nrow, d_comp_rows.RawDataReadOnly(), n_comp, k,
                  d_rsfc_lcols_dev.RawDataReadOnly(), d_rsfc_is_binned_dev.RawDataReadOnly(),
                  d_rsfc_edge_off_dev.RawDataReadOnly(), d_rsfc_edges_dev.RawDataReadOnly(),
                  d_keys_in.RawData(), d_rows_in.RawData());
              temp_bytes = 0;
              CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
                  nullptr, temp_bytes, d_keys_in.RawDataReadOnly(), d_keys_sorted.RawData(),
                  d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), n_comp));
              EnsureTempStorage(&d_cub_temp, temp_bytes);
              CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
                  d_cub_temp.RawData(), temp_bytes, d_keys_in.RawDataReadOnly(), d_keys_sorted.RawData(),
                  d_rows_in.RawDataReadOnly(), d_rows_sorted.RawData(), n_comp));

              MarkSegmentHeadsKernel<<<blocks_c, kCTRBlock>>>(
                  d_keys_sorted.RawDataReadOnly(), n_comp, d_is_head.RawData());
              temp_bytes = 0;
              CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
                  nullptr, temp_bytes, d_is_head.RawDataReadOnly(), d_uid_incl.RawData(), n_comp));
              EnsureTempStorage(&d_cub_temp, temp_bytes);
              CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
                  d_cub_temp.RawData(), temp_bytes, d_is_head.RawDataReadOnly(), d_uid_incl.RawData(), n_comp));

              uint32_t n_cuniq_u32 = 0;
              CopyFromCUDADeviceToHost<uint32_t>(
                  &n_cuniq_u32, d_uid_incl.RawDataReadOnly() + (n_comp - 1), 1, __FILE__, __LINE__);
              n_cuniq = static_cast<int32_t>(n_cuniq_u32);

              ScatterUIDAndKeysKernel<<<blocks_c, kCTRBlock>>>(
                  d_keys_sorted.RawDataReadOnly(), d_rows_sorted.RawDataReadOnly(),
                  d_is_head.RawDataReadOnly(), d_uid_incl.RawDataReadOnly(),
                  n_comp, nullptr, d_sorted_uid.RawData(), d_uniq_keys.RawData());

              if (!is_multiclass) {
                GatherScalarWAndWYKernel<<<blocks_c, kCTRBlock>>>(
                    d_rows_sorted.RawDataReadOnly(), d_y.RawDataReadOnly(),
                    (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
                    n_comp, d_pair_in.RawData());
                temp_bytes = 0;
                CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
                    nullptr, temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
                    d_pair_in.RawDataReadOnly(), d_pair_out.RawData(), d_num_runs.RawData(), Double2Add{}, n_comp));
                EnsureTempStorage(&d_cub_temp, temp_bytes);
                CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
                    d_cub_temp.RawData(), temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
                    d_pair_in.RawDataReadOnly(), d_pair_out.RawData(), d_num_runs.RawData(), Double2Add{}, n_comp));
              } else {
                const size_t needed_c = static_cast<size_t>(n_cuniq) * static_cast<size_t>(nt);
                if (d_comp_sums_by_t.Size() < needed_c) {
                  d_comp_sums_by_t.ResizeDiscard(needed_c);
                }
                GatherWeightsKernel<<<blocks_c, kCTRBlock>>>(
                    d_rows_sorted.RawDataReadOnly(),
                    (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
                    n_comp, d_dbl_in.RawData());
                temp_bytes = 0;
                CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
                    nullptr, temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
                    d_dbl_in.RawDataReadOnly(), d_prior_cnt.RawData(), d_num_runs.RawData(), DoubleAdd{}, n_comp));
                EnsureTempStorage(&d_cub_temp, temp_bytes);
                CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
                    d_cub_temp.RawData(), temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
                    d_dbl_in.RawDataReadOnly(), d_prior_cnt.RawData(), d_num_runs.RawData(), DoubleAdd{}, n_comp));
                for (int32_t t = 0; t < nt; ++t) {
                  GatherClassWeightKernel<<<blocks_c, kCTRBlock>>>(
                      d_rows_sorted.RawDataReadOnly(), d_y_cls.RawDataReadOnly(),
                      (sample_weight != nullptr) ? d_w.RawDataReadOnly() : nullptr,
                      t, n_comp, d_dbl_in.RawData());
                  CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
                      d_cub_temp.RawData(), temp_bytes, d_sorted_uid.RawDataReadOnly(), d_uniq_uid_out.RawData(),
                      d_dbl_in.RawDataReadOnly(),
                      d_comp_sums_by_t.RawData() + static_cast<size_t>(t) * static_cast<size_t>(n_cuniq),
                      d_num_runs.RawData(), DoubleAdd{}, n_comp));
                }
              }
            }

            const int blocks_v = DivUpCTR(n_val);
            const double scale = fold_count_scale[static_cast<size_t>(fi)];
            if (!is_multiclass) {
              const double pf = fold_prior_other[static_cast<size_t>(fi)];
              if (!write_f64) {
                LookupAndWriteRSFCFoldCompScalarKernel<float><<<blocks_v, kCTRBlock>>>(
                    d_rsfc_cols.RawDataReadOnly(), nrow, d_val_rows.RawDataReadOnly(), n_val, k,
                    d_rsfc_lcols_dev.RawDataReadOnly(), d_rsfc_is_binned_dev.RawDataReadOnly(),
                    d_rsfc_edge_off_dev.RawDataReadOnly(), d_rsfc_edges_dev.RawDataReadOnly(),
                    d_uniq_keys.RawDataReadOnly(), d_pair_out.RawDataReadOnly(), n_cuniq,
                    scale, pf, d_priors.RawDataReadOnly(), n_priors, g_width, spec_off,
                    reinterpret_cast<float*>(d_group_out.RawData()));
              } else {
                LookupAndWriteRSFCFoldCompScalarKernel<double><<<blocks_v, kCTRBlock>>>(
                    d_rsfc_cols.RawDataReadOnly(), nrow, d_val_rows.RawDataReadOnly(), n_val, k,
                    d_rsfc_lcols_dev.RawDataReadOnly(), d_rsfc_is_binned_dev.RawDataReadOnly(),
                    d_rsfc_edge_off_dev.RawDataReadOnly(), d_rsfc_edges_dev.RawDataReadOnly(),
                    d_uniq_keys.RawDataReadOnly(), d_pair_out.RawDataReadOnly(), n_cuniq,
                    scale, pf, d_priors.RawDataReadOnly(), n_priors, g_width, spec_off,
                    reinterpret_cast<double*>(d_group_out.RawData()));
              }
            } else {
              const double* fold_prior_fi = d_fold_prior_other.RawDataReadOnly() +
                                            static_cast<size_t>(fi) * static_cast<size_t>(nt);
              if (!write_f64) {
                LookupAndWriteRSFCFoldCompMulticlassKernel<float><<<blocks_v, kCTRBlock>>>(
                    d_rsfc_cols.RawDataReadOnly(), nrow, d_val_rows.RawDataReadOnly(), n_val, k,
                    d_rsfc_lcols_dev.RawDataReadOnly(), d_rsfc_is_binned_dev.RawDataReadOnly(),
                    d_rsfc_edge_off_dev.RawDataReadOnly(), d_rsfc_edges_dev.RawDataReadOnly(),
                    d_uniq_keys.RawDataReadOnly(), d_prior_cnt.RawDataReadOnly(),
                    d_comp_sums_by_t.RawDataReadOnly(), n_cuniq, nt, scale, fold_prior_fi,
                    d_priors.RawDataReadOnly(), n_priors, g_width, spec_off,
                    reinterpret_cast<float*>(d_group_out.RawData()));
              } else {
                LookupAndWriteRSFCFoldCompMulticlassKernel<double><<<blocks_v, kCTRBlock>>>(
                    d_rsfc_cols.RawDataReadOnly(), nrow, d_val_rows.RawDataReadOnly(), n_val, k,
                    d_rsfc_lcols_dev.RawDataReadOnly(), d_rsfc_is_binned_dev.RawDataReadOnly(),
                    d_rsfc_edge_off_dev.RawDataReadOnly(), d_rsfc_edges_dev.RawDataReadOnly(),
                    d_uniq_keys.RawDataReadOnly(), d_prior_cnt.RawDataReadOnly(),
                    d_comp_sums_by_t.RawDataReadOnly(), n_cuniq, nt, scale, fold_prior_fi,
                    d_priors.RawDataReadOnly(), n_priors, g_width, spec_off,
                    reinterpret_cast<double*>(d_group_out.RawData()));
              }
            }
          }
        }
      }

      CopyFromCUDADeviceToHost<uint8_t>(h_group_out.data(), d_group_out.RawDataReadOnly(),
                                        g_elems * elem_bytes, __FILE__, __LINE__);
      const int32_t col_dst_off = ctr_col_offset + g0 * feats_per_spec;
      if (!write_f64) {
        CopyGroupToHostOut<float>(reinterpret_cast<const float*>(h_group_out.data()),
                                  nrow_i64, g_width, out_width, col_dst_off,
                                  num_threads, out_perms[0]);
      } else {
        CopyGroupToHostOut<double>(reinterpret_cast<const double*>(h_group_out.data()),
                                   nrow_i64, g_width, out_width, col_dst_off,
                                   num_threads, out_perms[0]);
      }
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    return;
  }

  // =========================================================================
  // Path B: Ordered Target Statistics (use_fold_oof == false)
  // =========================================================================
  const bool need_ots = (need_out && n_perms > 0);
  std::vector<CUDAVector<uint32_t>> d_spec_row_uid(need_ots ? static_cast<size_t>(num_specs) : 0u);
  std::vector<CUDAVector<float>> d_spec_uniq_counts(need_ots ? static_cast<size_t>(num_specs) : 0u);

  for (int32_t s = 0; s < num_specs; ++s) {
    int32_t n_uniq = 0;
    uint32_t* row_uid_ptr = nullptr;
    if (need_ots) {
      d_spec_row_uid[static_cast<size_t>(s)].Resize(static_cast<size_t>(nrow));
      row_uid_ptr = d_spec_row_uid[static_cast<size_t>(s)].RawData();
    }
    build_full_table_for_spec(s, row_uid_ptr, &n_uniq);
    if (need_ots) {
      d_spec_uniq_counts[static_cast<size_t>(s)].Resize(static_cast<size_t>(n_uniq));
      CopyFromCUDADeviceToCUDADevice<float>(
          d_spec_uniq_counts[static_cast<size_t>(s)].RawData(),
          d_uniq_counts_tmp.RawDataReadOnly(), static_cast<size_t>(n_uniq), __FILE__, __LINE__);
    }
  }

  if (!need_ots) {
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    return;
  }

  // Phase 2: Compute strictly causal Ordered Target Statistics for every permutation p via
  // GPU radix sort on (uid << 32 | perm_rank) + CUB segmented exclusive prefix scan.
  const size_t elem_bytes = (out_dtype == C_API_DTYPE_FLOAT32) ? sizeof(float) : sizeof(double);
  const bool gpu_avg_f64 = (average_into_first && n_perms > 1);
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
                                  num_threads, out_perms[0]);
      } else {
        CopyGroupToHostOut<double>(reinterpret_cast<const double*>(h_group_out.data()),
                                   nrow_i64, g_width, out_width, col_dst_off,
                                   num_threads, out_perms[0]);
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
                                    num_threads, dst_buf);
        } else {
          CopyGroupToHostOut<double>(reinterpret_cast<const double*>(h_group_out.data()),
                                     nrow_i64, g_width, out_width, col_dst_off,
                                     num_threads, dst_buf);
        }
      }
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
