/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_sparse_oblique.hpp"

#include <cub/device/device_segmented_radix_sort.cuh>
#include <math_constants.h>

#include <Falcata/tree_split_math.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "../oblique_mhld_math.hpp"

namespace Falcata {

namespace {

constexpr int kObBlockSize = 256;
constexpr int kObHistBins = 128;
constexpr int kObSmallExactMax = 512;

__host__ __device__ inline uint64_t ObliqueMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double ObliqueRandUniform(uint64_t* state) {
  *state = ObliqueMix64(*state);
  return static_cast<double>((*state >> 11) & ((1ULL << 53) - 1)) * (1.0 / static_cast<double>(1ULL << 53));
}

__host__ __device__ inline double ObLeafOutput(
    double sum_g, double sum_h, int32_t cnt, double parent_out,
    double l1, double l2, double max_delta, double ps, bool use_smoothing) {
  if (cnt <= 0) return parent_out;
  const double eff_ps = use_smoothing ? ps : 0.0;
  if (!(sum_h + l2 > kEpsilon)) {
    return (eff_ps > kEpsilon)
               ? SplitGainMath::ApplyPathSmoothing(0.0, eff_ps, static_cast<data_size_t>(cnt), parent_out)
               : 0.0;
  }
  if (eff_ps > kEpsilon) {
    return SplitGainMath::CalculateLeafOutput<true, true, true>(
        sum_g, sum_h, l1, l2, max_delta, eff_ps, static_cast<data_size_t>(cnt), parent_out);
  }
  return SplitGainMath::CalculateLeafOutput<true, true, false>(
      sum_g, sum_h, l1, l2, max_delta, 0.0, static_cast<data_size_t>(cnt), parent_out);
}

__host__ __device__ inline double ObLeafGain(
    double sum_g, double sum_h, int32_t cnt, double parent_out,
    double l1, double l2, double max_delta, double ps, bool use_smoothing) {
  if (cnt <= 0 || !(sum_h + l2 > kEpsilon)) return 0.0;
  const double eff_ps = use_smoothing ? ps : 0.0;
  if (eff_ps > kEpsilon) {
    return SplitGainMath::LeafGain<true, true, true>(
        sum_g, sum_h, l1, l2, max_delta, eff_ps, static_cast<data_size_t>(cnt), parent_out);
  }
  if (max_delta > 0.0) {
    return SplitGainMath::LeafGain<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta, 0.0, static_cast<data_size_t>(cnt), parent_out);
  }
  return SplitGainMath::LeafGain<true, false, false>(
      sum_g, sum_h, l1, l2, 0.0, 0.0, static_cast<data_size_t>(cnt), parent_out);
}

__device__ __forceinline__ double ObLoadRawVal(const ObliqueColDesc& d, const data_size_t row) {
  const double* ptr = reinterpret_cast<const double*>(static_cast<uintptr_t>(d.raw_ptr_addr));
  double v = __ldg(ptr + row);
  if (isnan(v)) {
    v = d.impute;
  }
  return v;
}

__device__ __forceinline__ double ObLoadNormVal(const ObliqueColDesc& d, const data_size_t row) {
  const double* ptr = reinterpret_cast<const double*>(static_cast<uintptr_t>(d.raw_ptr_addr));
  const double v = __ldg(ptr + row);
  if (isnan(v)) return 0.0;
  return (v - d.center) / d.scale;
}

template <bool USE_INDICES, bool CONST_HESS>
__global__ void ObInitIndicesAndRootKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    data_size_t* __restrict__ out_indices,
    double* __restrict__ root_stats,
    int32_t* __restrict__ root_cnt) {
  __shared__ double sg[kObBlockSize];
  __shared__ double sh[kObBlockSize];
  __shared__ int32_t sc[kObBlockSize];
  double lg = 0.0, lh = 0.0;
  int32_t lc = 0;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<size_t>(num_used_data);
       i += stride) {
    const data_size_t row = USE_INDICES ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
    out_indices[i] = row;
    lg += static_cast<double>(__ldg(gradients + row));
    lh += CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    ++lc;
  }
  sg[threadIdx.x] = lg;
  sh[threadIdx.x] = lh;
  sc[threadIdx.x] = lc;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      sg[threadIdx.x] += sg[threadIdx.x + off];
      sh[threadIdx.x] += sh[threadIdx.x + off];
      sc[threadIdx.x] += sc[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    atomicAdd(&root_stats[0], sg[0]);
    atomicAdd(&root_stats[1], sh[0]);
    atomicAdd(&root_cnt[0], sc[0]);
  }
}

__device__ __forceinline__ uint64_t ObDoubleToOrderedU64(double val) {
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(val));
  return (bits & 0x8000000000000000ULL) ? ~bits : (bits | 0x8000000000000000ULL);
}

__device__ __forceinline__ double ObOrderedU64ToDouble(uint64_t u) {
  const uint64_t bits = (u & 0x8000000000000000ULL) ? (u & ~0x8000000000000000ULL) : ~u;
  return __longlong_as_double(static_cast<int64_t>(bits));
}

// Batched 1-block-per-projection 128-bin histogram split kernel across one or more leaves.
template <bool CONST_HESS>
__global__ void ObFindBestProjHistKernel(
    const data_size_t* __restrict__ all_indices,
    const ObliqueLeafJob* __restrict__ leaf_jobs,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const ObliqueColDesc* __restrict__ cols,
    const ObliqueProjSpec* __restrict__ projs,
    const int32_t* __restrict__ term_col,
    const double* __restrict__ term_weight,
    const int32_t min_data_in_leaf,
    const double min_sum_hess,
    const double lambda_l1,
    const double lambda_l2,
    const double max_delta,
    const double path_smooth,
    const double min_gain_to_split,
    ObliqueProjBest* __restrict__ out_best) {
  const int p_idx = blockIdx.x;
  const ObliqueProjSpec spec = projs[p_idx];
  const ObliqueLeafJob job = leaf_jobs[spec.leaf_job_idx];
  const data_size_t* leaf_indices = all_indices + job.begin;
  const data_size_t leaf_cnt = job.count;
  const int t0 = spec.term_begin;
  const int t1 = spec.term_end;

  __shared__ double s_min[kObBlockSize];
  __shared__ double s_max[kObBlockSize];
  __shared__ int32_t s_nonfinite[kObBlockSize];
  __shared__ double s_g[kObHistBins];
  __shared__ double s_h[kObHistBins];
  __shared__ int32_t s_c[kObHistBins];

  // Pass 1: find z_min and z_max across leaf rows in raw feature space.
  double local_min = 1e300;
  double local_max = -1e300;
  int32_t local_nonfinite = 0;
  for (data_size_t i = threadIdx.x; i < leaf_cnt; i += blockDim.x) {
    const data_size_t row = __ldg(leaf_indices + i);
    double z = 0.0;
    for (int t = t0; t < t1; ++t) {
      const int c_slot = __ldg(term_col + t);
      const double w = __ldg(term_weight + t);
      z += w * ObLoadRawVal(cols[c_slot], row);
    }
    if (!isfinite(z)) {
      local_nonfinite = 1;
    } else {
      if (z < local_min) local_min = z;
      if (z > local_max) local_max = z;
    }
  }
  s_min[threadIdx.x] = local_min;
  s_max[threadIdx.x] = local_max;
  s_nonfinite[threadIdx.x] = local_nonfinite;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      if (s_min[threadIdx.x + off] < s_min[threadIdx.x]) s_min[threadIdx.x] = s_min[threadIdx.x + off];
      if (s_max[threadIdx.x + off] > s_max[threadIdx.x]) s_max[threadIdx.x] = s_max[threadIdx.x + off];
      s_nonfinite[threadIdx.x] |= s_nonfinite[threadIdx.x + off];
    }
    __syncthreads();
  }
  const double z_min = s_min[0];
  const double z_max = s_max[0];
  const double span = z_max - z_min;
  const double inv_span = (span > 0.0) ? (static_cast<double>(kObHistBins - 1) / span) : 0.0;
  if (s_nonfinite[0] != 0 || !isfinite(span) || !(span > 0.0) || !isfinite(inv_span)) {
    if (threadIdx.x == 0) {
      out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
    }
    return;
  }

  // Pass 2: build 128-bin shared-memory histogram plus exact per-bin min/max z.
  using CudaU64 = unsigned long long;  // NOLINT(runtime/int)
  __shared__ CudaU64 s_bin_max_u64[kObHistBins];
  __shared__ CudaU64 s_bin_min_u64[kObHistBins];
  if (threadIdx.x < kObHistBins) {
    s_g[threadIdx.x] = 0.0;
    s_h[threadIdx.x] = 0.0;
    s_c[threadIdx.x] = 0;
    s_bin_max_u64[threadIdx.x] = 0ULL;
    s_bin_min_u64[threadIdx.x] = 0xffffffffffffffffULL;
  }
  __syncthreads();

  for (data_size_t i = threadIdx.x; i < leaf_cnt; i += blockDim.x) {
    const data_size_t row = __ldg(leaf_indices + i);
    double z = 0.0;
    for (int t = t0; t < t1; ++t) {
      const int c_slot = __ldg(term_col + t);
      const double w = __ldg(term_weight + t);
      z += w * ObLoadRawVal(cols[c_slot], row);
    }
    int b = static_cast<int>((z - z_min) * inv_span);
    if (b < 0) b = 0;
    if (b >= kObHistBins) b = kObHistBins - 1;
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    atomicAdd(&s_g[b], g);
    atomicAdd(&s_h[b], h);
    atomicAdd(&s_c[b], 1);
    const CudaU64 zu = static_cast<CudaU64>(ObDoubleToOrderedU64(z));
    atomicMax(&s_bin_max_u64[b], zu);
    atomicMin(&s_bin_min_u64[b], zu);
  }
  __syncthreads();

  // Pass 3: scan 128 bins on thread 0.
  if (threadIdx.x == 0) {
    double lg = 0.0, lh = 0.0;
    int32_t lc = 0;
    double best_gain = kMinScore;
    int best_b = -1;
    double best_lg = 0.0, best_lh = 0.0;
    int32_t best_lc = 0;
    for (int b = 0; b < kObHistBins - 1; ++b) {
      lg += s_g[b];
      lh += s_h[b];
      lc += s_c[b];
      const int32_t rc = leaf_cnt - lc;
      const double rh = job.parent_h - lh;
      if (lc < min_data_in_leaf || rc < min_data_in_leaf ||
          lh < min_sum_hess || rh < min_sum_hess) {
        continue;
      }
      const double rg = job.parent_g - lg;
      const double delta =
          ObLeafGain(lg, lh, lc, job.parent_out, lambda_l1, lambda_l2, max_delta, path_smooth, /*use_smoothing=*/true) +
          ObLeafGain(rg, rh, rc, job.parent_out, lambda_l1, lambda_l2, max_delta, path_smooth, /*use_smoothing=*/true) -
          job.parent_gain;
      if (delta > min_gain_to_split && delta > best_gain) {
        best_gain = delta;
        best_b = b;
        best_lg = lg;
        best_lh = lh;
        best_lc = lc;
      }
    }
    if (best_b >= 0) {
      uint64_t left_max_u = 0ULL;
      for (int b = 0; b <= best_b; ++b) {
        if (s_c[b] > 0 && static_cast<uint64_t>(s_bin_max_u64[b]) > left_max_u) {
          left_max_u = static_cast<uint64_t>(s_bin_max_u64[b]);
        }
      }
      uint64_t right_min_u = 0xffffffffffffffffULL;
      for (int b = best_b + 1; b < kObHistBins; ++b) {
        if (s_c[b] > 0 && static_cast<uint64_t>(s_bin_min_u64[b]) < right_min_u) {
          right_min_u = static_cast<uint64_t>(s_bin_min_u64[b]);
        }
      }
      const double left_max = ObOrderedU64ToDouble(left_max_u);
      const double right_min = ObOrderedU64ToDouble(right_min_u);
      double thr = 0.5 * left_max + 0.5 * right_min;
      if (!isfinite(thr) || !(thr >= left_max && thr < right_min)) {
        thr = left_max;
      }
      out_best[p_idx] = ObliqueProjBest{best_gain, thr, best_lg, best_lh, best_lc, 1};
    } else {
      out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
    }
  }
}

// Single-pass shared-memory bitonic-sort exact split kernel for small nodes (count <= kMaxExact).
// Batches projections across multiple small child leaves in a single GPU launch (arXiv:2603.00326).
template <bool CONST_HESS, int kMaxExact>
__global__ void ObFindBestProjExactSmallKernel(
    const data_size_t* __restrict__ all_indices,
    const ObliqueLeafJob* __restrict__ leaf_jobs,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const ObliqueColDesc* __restrict__ cols,
    const ObliqueProjSpec* __restrict__ projs,
    const int32_t* __restrict__ term_col,
    const double* __restrict__ term_weight,
    const int32_t min_data_in_leaf,
    const double min_sum_hess,
    const double lambda_l1,
    const double lambda_l2,
    const double max_delta,
    const double path_smooth,
    const double min_gain_to_split,
    ObliqueProjBest* __restrict__ out_best) {
  const int p_idx = blockIdx.x;
  const ObliqueProjSpec spec = projs[p_idx];
  const ObliqueLeafJob job = leaf_jobs[spec.leaf_job_idx];
  const data_size_t* leaf_indices = all_indices + job.begin;
  const int32_t leaf_cnt = static_cast<int32_t>(job.count);
  const int t0 = spec.term_begin;
  const int t1 = spec.term_end;
  const int tid = static_cast<int>(threadIdx.x);

  // Smallest power of 2 >= leaf_cnt (capped by kMaxExact).
  int P2 = 1;
  while (P2 < leaf_cnt) P2 <<= 1;

  __shared__ double s_z[kMaxExact];
  __shared__ double s_g[kMaxExact];
  __shared__ double s_h[kMaxExact];
  __shared__ int32_t s_nonfinite;

  if (tid == 0) s_nonfinite = 0;
  __syncthreads();

  // Single global read pass: project z and load (g, h) into shared memory.
  for (int i = tid; i < P2; i += kObBlockSize) {
    if (i < leaf_cnt) {
      const data_size_t row = __ldg(leaf_indices + i);
      double z = 0.0;
      for (int t = t0; t < t1; ++t) {
        const int c_slot = __ldg(term_col + t);
        const double w = __ldg(term_weight + t);
        z += w * ObLoadRawVal(cols[c_slot], row);
      }
      if (!isfinite(z)) {
        atomicExch(&s_nonfinite, 1);
        z = 0.0;
      }
      s_z[i] = z;
      s_g[i] = static_cast<double>(__ldg(gradients + row));
      s_h[i] = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    } else {
      s_z[i] = CUDART_INF;
      s_g[i] = 0.0;
      s_h[i] = 0.0;
    }
  }
  __syncthreads();

  if (s_nonfinite != 0) {
    if (tid == 0) out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
    return;
  }

  // Exact in-shared-memory bitonic sort ascending on s_z (P2 <= 512, disjoint index pairs).
  for (int k = 2; k <= P2; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int idx = tid; idx < P2; idx += kObBlockSize) {
        const int ixj = idx ^ j;
        if (ixj > idx) {
          const bool asc = ((idx & k) == 0);
          const double zi = s_z[idx];
          const double zj = s_z[ixj];
          if (asc ? (zi > zj) : (zi < zj)) {
            s_z[idx] = zj;
            s_z[ixj] = zi;
            const double tg = s_g[idx];
            s_g[idx] = s_g[ixj];
            s_g[ixj] = tg;
            const double th = s_h[idx];
            s_h[idx] = s_h[ixj];
            s_h[ixj] = th;
          }
        }
      }
      __syncthreads();
    }
  }

  // Exact tie-skipping prefix scan on thread 0.
  if (tid == 0) {
    double lg = 0.0, lh = 0.0;
    double best_gain = kMinScore;
    double best_thr = 0.0;
    double best_lg = 0.0, best_lh = 0.0;
    int32_t best_lc = 0;
    for (int32_t i = 0; i + 1 < leaf_cnt; ++i) {
      lg += s_g[i];
      lh += s_h[i];
      const double zi = s_z[i];
      const double znext = s_z[i + 1];
      if (zi == znext) continue;
      const int32_t lc = i + 1;
      const int32_t rc = leaf_cnt - lc;
      const double rh = job.parent_h - lh;
      if (lc < min_data_in_leaf || rc < min_data_in_leaf ||
          lh < min_sum_hess || rh < min_sum_hess) {
        continue;
      }
      const double rg = job.parent_g - lg;
      const double delta =
          ObLeafGain(lg, lh, lc, job.parent_out, lambda_l1, lambda_l2, max_delta, path_smooth, /*use_smoothing=*/true) +
          ObLeafGain(rg, rh, rc, job.parent_out, lambda_l1, lambda_l2, max_delta, path_smooth, /*use_smoothing=*/true) -
          job.parent_gain;
      if (delta > min_gain_to_split && delta > best_gain) {
        best_gain = delta;
        double thr = 0.5 * zi + 0.5 * znext;
        if (!isfinite(thr) || !(thr >= zi && thr < znext)) thr = zi;
        best_thr = thr;
        best_lg = lg;
        best_lh = lh;
        best_lc = lc;
      }
    }
    if (best_gain > kMinScore) {
      out_best[p_idx] = ObliqueProjBest{best_gain, best_thr, best_lg, best_lh, best_lc, 1};
    } else {
      out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
    }
  }
}

// Large-node exact path (count > 512 when sparse_oblique_split_mode="exact" or threshold > 512):
// Step 1: project z values and copy row IDs into segmented arrays [p * leaf_cnt + i].
__global__ void ObProjectForExactLargeKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t leaf_cnt,
    const ObliqueColDesc* __restrict__ cols,
    const ObliqueProjSpec* __restrict__ projs,
    const int32_t* __restrict__ term_col,
    const double* __restrict__ term_weight,
    double* __restrict__ out_z,
    data_size_t* __restrict__ out_rows,
    int32_t* __restrict__ out_nonfinite) {
  const int p_idx = static_cast<int>(blockIdx.y);
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= leaf_cnt) return;
  const ObliqueProjSpec spec = projs[p_idx];
  const data_size_t row = __ldg(leaf_indices + i);
  double z = 0.0;
  for (int t = spec.term_begin; t < spec.term_end; ++t) {
    z += __ldg(term_weight + t) * ObLoadRawVal(cols[__ldg(term_col + t)], row);
  }
  const size_t dst = static_cast<size_t>(p_idx) * static_cast<size_t>(leaf_cnt) + static_cast<size_t>(i);
  if (!isfinite(z)) {
    atomicExch(&out_nonfinite[p_idx], 1);
    out_z[dst] = 0.0;
  } else {
    out_z[dst] = z;
  }
  out_rows[dst] = row;
}

// Step 2: scan CUB-sorted (z, row) segments per projection (1 thread per projection).
template <bool CONST_HESS>
__global__ void ObScanSortedLargeExactKernel(
    const int n_proj,
    const data_size_t leaf_cnt,
    const double parent_g,
    const double parent_h,
    const double parent_out,
    const double parent_gain,
    const double* __restrict__ sorted_z,
    const data_size_t* __restrict__ sorted_rows,
    const int32_t* __restrict__ nonfinite,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const int32_t min_data_in_leaf,
    const double min_sum_hess,
    const double lambda_l1,
    const double lambda_l2,
    const double max_delta,
    const double path_smooth,
    const double min_gain_to_split,
    ObliqueProjBest* __restrict__ out_best) {
  const int p_idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (p_idx >= n_proj) return;
  if (nonfinite[p_idx] != 0) {
    out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
    return;
  }
  const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(leaf_cnt);
  double lg = 0.0, lh = 0.0;
  double best_gain = kMinScore;
  double best_thr = 0.0;
  double best_lg = 0.0, best_lh = 0.0;
  int32_t best_lc = 0;
  for (data_size_t i = 0; i + 1 < leaf_cnt; ++i) {
    const data_size_t row = __ldg(sorted_rows + base + i);
    lg += static_cast<double>(__ldg(gradients + row));
    lh += CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    const double zi = sorted_z[base + i];
    const double znext = sorted_z[base + i + 1];
    if (zi == znext) continue;
    const int32_t lc = static_cast<int32_t>(i + 1);
    const int32_t rc = static_cast<int32_t>(leaf_cnt - lc);
    const double rh = parent_h - lh;
    if (lc < min_data_in_leaf || rc < min_data_in_leaf ||
        lh < min_sum_hess || rh < min_sum_hess) {
      continue;
    }
    const double rg = parent_g - lg;
    const double delta =
        ObLeafGain(lg, lh, lc, parent_out, lambda_l1, lambda_l2, max_delta, path_smooth, /*use_smoothing=*/true) +
        ObLeafGain(rg, rh, rc, parent_out, lambda_l1, lambda_l2, max_delta, path_smooth, /*use_smoothing=*/true) -
        parent_gain;
    if (delta > min_gain_to_split && delta > best_gain) {
      best_gain = delta;
      double thr = 0.5 * zi + 0.5 * znext;
      if (!isfinite(thr) || !(thr >= zi && thr < znext)) thr = zi;
      best_thr = thr;
      best_lg = lg;
      best_lh = lh;
      best_lc = lc;
    }
  }
  if (best_gain > kMinScore) {
    out_best[p_idx] = ObliqueProjBest{best_gain, best_thr, best_lg, best_lh, best_lc, 1};
  } else {
    out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
  }
}

// GPU MHLD Step 1: compute pseudo-residual sum_r and sum_r2 for stratum thresholds (1 block).
template <bool CONST_HESS>
__global__ void ObMhldResidualStatsKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t leaf_cnt,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    double* __restrict__ out_r_stats) {
  __shared__ double s_r[kObBlockSize];
  __shared__ double s_r2[kObBlockSize];
  double lr = 0.0, lr2 = 0.0;
  for (data_size_t i = threadIdx.x; i < leaf_cnt; i += blockDim.x) {
    const data_size_t row = __ldg(leaf_indices + i);
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : fmax(1e-12, static_cast<double>(__ldg(hessians + row)));
    const double r = -g / h;
    lr += r;
    lr2 += r * r;
  }
  s_r[threadIdx.x] = lr;
  s_r2[threadIdx.x] = lr2;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      s_r[threadIdx.x] += s_r[threadIdx.x + off];
      s_r2[threadIdx.x] += s_r2[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out_r_stats[0] = s_r[0];
    out_r_stats[1] = s_r2[0];
  }
}

// GPU MHLD Step 2 (only when P > mhld_max_feats): score each active feature by |Cov(x, g)| / std(x).
__global__ void ObMhldFeatureScreenKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t leaf_cnt,
    const double g_mean,
    const score_t* __restrict__ gradients,
    const ObliqueColDesc* __restrict__ cols,
    const int32_t* __restrict__ active_slots,
    double* __restrict__ out_scores) {
  const int s_idx = static_cast<int>(blockIdx.x);
  const int32_t slot = active_slots[s_idx];
  const ObliqueColDesc cd = cols[slot];
  __shared__ double s_x[kObBlockSize];
  __shared__ double s_x2[kObBlockSize];
  __shared__ double s_xg[kObBlockSize];
  double lx = 0.0, lx2 = 0.0, lxg = 0.0;
  for (data_size_t i = threadIdx.x; i < leaf_cnt; i += blockDim.x) {
    const data_size_t row = __ldg(leaf_indices + i);
    const double xn = ObLoadNormVal(cd, row);
    const double g = static_cast<double>(__ldg(gradients + row));
    lx += xn;
    lx2 += xn * xn;
    lxg += xn * g;
  }
  s_x[threadIdx.x] = lx;
  s_x2[threadIdx.x] = lx2;
  s_xg[threadIdx.x] = lxg;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      s_x[threadIdx.x] += s_x[threadIdx.x + off];
      s_x2[threadIdx.x] += s_x2[threadIdx.x + off];
      s_xg[threadIdx.x] += s_xg[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double inv_n = 1.0 / static_cast<double>(leaf_cnt);
    const double mx = s_x[0] * inv_n;
    const double vx = fmax(1e-12, s_x2[0] * inv_n - mx * mx);
    const double cov = s_xg[0] * inv_n - mx * g_mean;
    out_scores[s_idx] = fabs(cov) / sqrt(vx);
  }
}

// GPU MHLD Step 3: accumulate sufficient stats over K <= 32 selected features into flat buffer:
//   [0..3]               = strata_counts[4]
//   [4 .. 4+4*K-1]       = strata_sums[4 * K]
//   [4+4*K .. 4+5*K-1]   = sum_x[K]
//   [4+5*K .. 4+6*K-1]   = sum_gx[K]
//   [4+6*K .. 4+6*K+K*K-1] = sum_xx[K * K]
template <bool CONST_HESS>
__global__ void ObMhldNodeStatsKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t leaf_cnt,
    const double r_mean,
    const double r_std,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const ObliqueColDesc* __restrict__ cols,
    const int32_t* __restrict__ sel_slots,
    const int K,
    double* __restrict__ out_flat) {
  const int tid = static_cast<int>(threadIdx.x);
  const int flat_len = 4 + 6 * K + K * K;

  // Use shared memory (max 4 + 192 + 1024 = 1220 doubles = 9.76 KB) for warp/block accumulation.
  __shared__ double s_buf[4 + 6 * ObliqueMHLD::kMaxMhldFeatures +
                          ObliqueMHLD::kMaxMhldFeatures * ObliqueMHLD::kMaxMhldFeatures];
  for (int idx = tid; idx < flat_len; idx += kObBlockSize) {
    s_buf[idx] = 0.0;
  }
  __syncthreads();

  double x_local[ObliqueMHLD::kMaxMhldFeatures];
  const int off_strata_sum = 4;
  const int off_sum_x = 4 + 4 * K;
  const int off_sum_gx = 4 + 5 * K;
  const int off_sum_xx = 4 + 6 * K;

  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
       i < static_cast<size_t>(leaf_cnt);
       i += stride) {
    const data_size_t row = __ldg(leaf_indices + i);
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : fmax(1e-12, static_cast<double>(__ldg(hessians + row)));
    const double r = -g / h;
    int c = 1;
    if (!(r_std > 1e-12)) {
      c = (r >= r_mean) ? 2 : 1;
    } else {
      const double z = (r - r_mean) / r_std;
      if (z < -0.5) c = 0;
      else if (z < 0.0) c = 1;
      else if (z < 0.5) c = 2;
      else c = 3;
    }
    atomicAdd(&s_buf[c], 1.0);
    for (int j = 0; j < K; ++j) {
      const double xn = ObLoadNormVal(cols[sel_slots[j]], row);
      x_local[j] = xn;
      atomicAdd(&s_buf[off_strata_sum + c * K + j], xn);
      atomicAdd(&s_buf[off_sum_x + j], xn);
      atomicAdd(&s_buf[off_sum_gx + j], g * xn);
    }
    for (int j = 0; j < K; ++j) {
      const double xj = x_local[j];
      for (int l = j; l < K; ++l) {
        atomicAdd(&s_buf[off_sum_xx + j * K + l], xj * x_local[l]);
      }
    }
  }
  __syncthreads();

  for (int idx = tid; idx < flat_len; idx += kObBlockSize) {
    const double v = s_buf[idx];
    if (v != 0.0) atomicAdd(&out_flat[idx], v);
  }
}

// Partition a leaf's indices [0, leaf_cnt) into left and right contiguous slices using the winning oblique split.
template <bool CONST_HESS>
__global__ void ObEvalSplitMaskKernel(
    const data_size_t* __restrict__ in_indices,
    const data_size_t leaf_cnt,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const ObliqueColDesc* __restrict__ cols,
    const int32_t* __restrict__ term_col,
    const double* __restrict__ term_weight,
    const int num_terms,
    const double threshold,
    uint8_t* __restrict__ go_left,
    int32_t* __restrict__ block_left_cnt,
    int32_t* __restrict__ block_right_cnt,
    double* __restrict__ child_stats,
    int32_t* __restrict__ child_counts) {
  __shared__ int32_t s_lc[kObBlockSize];
  __shared__ int32_t s_rc[kObBlockSize];
  __shared__ double s_lg[kObBlockSize];
  __shared__ double s_lh[kObBlockSize];
  __shared__ double s_rg[kObBlockSize];
  __shared__ double s_rh[kObBlockSize];

  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int32_t lc = 0, rc = 0;
  double lg = 0.0, lh = 0.0, rg = 0.0, rh = 0.0;
  if (i < leaf_cnt) {
    const data_size_t row = __ldg(in_indices + i);
    double z = 0.0;
    for (int t = 0; t < num_terms; ++t) {
      z += term_weight[t] * ObLoadRawVal(cols[term_col[t]], row);
    }
    const bool is_left = (z <= threshold);
    go_left[i] = is_left ? 1u : 0u;
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    if (is_left) {
      lc = 1;
      lg = g;
      lh = h;
    } else {
      rc = 1;
      rg = g;
      rh = h;
    }
  }
  s_lc[threadIdx.x] = lc;
  s_rc[threadIdx.x] = rc;
  s_lg[threadIdx.x] = lg;
  s_lh[threadIdx.x] = lh;
  s_rg[threadIdx.x] = rg;
  s_rh[threadIdx.x] = rh;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      s_lc[threadIdx.x] += s_lc[threadIdx.x + off];
      s_rc[threadIdx.x] += s_rc[threadIdx.x + off];
      s_lg[threadIdx.x] += s_lg[threadIdx.x + off];
      s_lh[threadIdx.x] += s_lh[threadIdx.x + off];
      s_rg[threadIdx.x] += s_rg[threadIdx.x + off];
      s_rh[threadIdx.x] += s_rh[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_left_cnt[blockIdx.x] = s_lc[0];
    block_right_cnt[blockIdx.x] = s_rc[0];
    atomicAdd(&child_stats[0], s_lg[0]);
    atomicAdd(&child_stats[1], s_lh[0]);
    atomicAdd(&child_stats[2], s_rg[0]);
    atomicAdd(&child_stats[3], s_rh[0]);
    atomicAdd(&child_counts[0], s_lc[0]);
    atomicAdd(&child_counts[1], s_rc[0]);
  }
}

__global__ void ObScatterPartitionKernel(
    const data_size_t* __restrict__ in_indices,
    const data_size_t leaf_cnt,
    const uint8_t* __restrict__ go_left,
    const int32_t* __restrict__ block_left_off,
    const int32_t* __restrict__ block_right_off,
    const int32_t total_left,
    data_size_t* __restrict__ out_indices) {
  __shared__ int32_t s_lscan[kObBlockSize];
  __shared__ int32_t s_rscan[kObBlockSize];

  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool valid = (i < leaf_cnt);
  const bool is_left = valid && (go_left[i] != 0u);
  s_lscan[threadIdx.x] = is_left ? 1 : 0;
  s_rscan[threadIdx.x] = (valid && !is_left) ? 1 : 0;
  __syncthreads();

  for (int off = 1; off < kObBlockSize; off <<= 1) {
    int32_t lv = (threadIdx.x >= off) ? s_lscan[threadIdx.x - off] : 0;
    int32_t rv = (threadIdx.x >= off) ? s_rscan[threadIdx.x - off] : 0;
    __syncthreads();
    s_lscan[threadIdx.x] += lv;
    s_rscan[threadIdx.x] += rv;
    __syncthreads();
  }

  if (valid) {
    const data_size_t row = in_indices[i];
    if (is_left) {
      const int32_t pos = block_left_off[blockIdx.x] + s_lscan[threadIdx.x] - 1;
      out_indices[pos] = row;
    } else {
      const int32_t pos = total_left + block_right_off[blockIdx.x] + s_rscan[threadIdx.x] - 1;
      out_indices[pos] = row;
    }
  }
}

__global__ void ObCopySliceKernel(
    const data_size_t* __restrict__ src,
    data_size_t* __restrict__ dst,
    const data_size_t count) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = src[i];
  }
}

__global__ void ObWriteLeafMapRangeKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t count,
    const int leaf_id,
    int* __restrict__ leaf_map) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    leaf_map[leaf_indices[i]] = leaf_id;
  }
}

}  // namespace

void CUDASparseObliqueTrainer::Train(
    const Dataset* train_data,
    const double* cuda_raw_data,
    const std::vector<int>& inner_feature_to_numeric_col,
    const Config* config,
    ColSampler* col_sampler,
    const score_t* gradients,
    const score_t* hessians,
    const bool is_constant_hessian,
    const data_size_t* used_indices,
    const data_size_t num_used_data,
    const uint64_t tree_counter,
    CUDATree* tree,
    int* cuda_data_index_to_leaf_index,
    data_size_t* out_cuda_data_indices,
    data_size_t* out_cuda_leaf_data_start,
    data_size_t* out_cuda_leaf_data_end,
    data_size_t* out_cuda_leaf_num_data,
    std::vector<data_size_t>* out_host_leaf_data_start,
    std::vector<data_size_t>* out_host_leaf_num_data,
    cudaStream_t stream) {
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(config);
  CHECK_NOTNULL(col_sampler);
  CHECK_NOTNULL(tree);
  if (cuda_raw_data == nullptr) {
    Log::Fatal("split_axis=sparse_oblique needs a Dataset constructed with split_axis=sparse_oblique "
               "(or linear_tree=true) so raw numerical feature values are retained on GPU.");
  }

  const data_size_t num_data = train_data->num_data();
  const int num_features = train_data->num_features();
  const int max_leaves = std::max(1, config->num_leaves);
  const int max_depth = (config->max_depth > 0) ? config->max_depth : 1024;
  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_delta = config->max_delta_step;
  const double ps = config->path_smooth;

  if (num_used_data <= 0) {
    tree->SetLeafOutput(0, 0.0);
    return;
  }

  // Ensure scratch buffers have sufficient capacity.
  const size_t n_u = static_cast<size_t>(num_used_data);
  const int max_blocks = std::max<int>(1, static_cast<int>((n_u + kObBlockSize - 1) / kObBlockSize));
  if (d_indices_.Size() < n_u) {
    d_indices_.Resize(n_u);
    d_indices_tmp_.Resize(n_u);
    d_go_left_.Resize(n_u);
  }
  if (d_block_left_cnt_.Size() < static_cast<size_t>(max_blocks)) {
    d_block_left_cnt_.Resize(static_cast<size_t>(max_blocks));
    d_block_right_cnt_.Resize(static_cast<size_t>(max_blocks));
  }
  if (d_child_stats_.Size() < 4) d_child_stats_.Resize(4);
  if (d_child_counts_.Size() < 2) d_child_counts_.Resize(2);

  // Initialize d_indices_ and root gradient/hessian sums on GPU.
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_stats_.RawData(), 0, 4 * sizeof(double), stream));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_counts_.RawData(), 0, 2 * sizeof(int32_t), stream));
  const int init_blocks = std::min<int>(max_blocks, 256);
  if (used_indices != nullptr) {
    if (is_constant_hessian) {
      ObInitIndicesAndRootKernel<true, true><<<init_blocks, kObBlockSize, 0, stream>>>(
          num_used_data, used_indices, gradients, hessians,
          d_indices_.RawData(), d_child_stats_.RawData(), d_child_counts_.RawData());
    } else {
      ObInitIndicesAndRootKernel<true, false><<<init_blocks, kObBlockSize, 0, stream>>>(
          num_used_data, used_indices, gradients, hessians,
          d_indices_.RawData(), d_child_stats_.RawData(), d_child_counts_.RawData());
    }
  } else {
    if (is_constant_hessian) {
      ObInitIndicesAndRootKernel<false, true><<<init_blocks, kObBlockSize, 0, stream>>>(
          num_used_data, nullptr, gradients, hessians,
          d_indices_.RawData(), d_child_stats_.RawData(), d_child_counts_.RawData());
    } else {
      ObInitIndicesAndRootKernel<false, false><<<init_blocks, kObBlockSize, 0, stream>>>(
          num_used_data, nullptr, gradients, hessians,
          d_indices_.RawData(), d_child_stats_.RawData(), d_child_counts_.RawData());
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  double root_gh[2] = {0.0, 0.0};
  int32_t root_c = 0;
  CopyFromCUDADeviceToHostAsync<double>(root_gh, d_child_stats_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
  CopyFromCUDADeviceToHostAsync<int32_t>(&root_c, d_child_counts_.RawDataReadOnly(), 1, stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);

  // Build active numerical column descriptors for this tree (honoring feature_fraction).
  const std::vector<int8_t>& is_feat_used = col_sampler->is_feature_used_bytree();
  std::vector<ObliqueColDesc> h_cols;
  h_cols.reserve(static_cast<size_t>(num_features));

  for (int f = 0; f < num_features; ++f) {
    const BinMapper* bm = train_data->FeatureBinMapper(f);
    if (bm != nullptr && bm->bin_type() == BinType::CategoricalBin) {
      Log::Fatal("split_axis=sparse_oblique does not support categorical features.");
    }
    if (!is_feat_used[static_cast<size_t>(f)]) continue;
    if (bm == nullptr || bm->bin_type() != BinType::NumericalBin || bm->num_bin() <= 1) continue;
    const int num_col = (f < static_cast<int>(inner_feature_to_numeric_col.size()))
                            ? inner_feature_to_numeric_col[static_cast<size_t>(f)]
                            : -1;
    if (num_col < 0 || cuda_raw_data == nullptr) continue;
    const double* raw_d = train_data->raw_index_double(f);
    const float* raw_f = train_data->raw_index(f);
    if (raw_d == nullptr && raw_f == nullptr) continue;

    // Compute normalization center/scale and finite imputation mean from host raw feature values.
    double vmin = std::numeric_limits<double>::infinity();
    double vmax = -std::numeric_limits<double>::infinity();
    double mean = 0.0;
    double m2 = 0.0;
    int64_t finite_cnt = 0;
    for (data_size_t i = 0; i < num_data; ++i) {
      const double v = (raw_d != nullptr) ? raw_d[i] : static_cast<double>(raw_f[i]);
      if (std::isinf(v)) {
        Log::Fatal("split_axis=sparse_oblique does not support infinite feature values "
                   "(found +/-inf in feature %d). Replace infinities or use split_axis=axis_aligned.",
                   train_data->RealFeatureIndex(f));
      }
      if (std::isnan(v)) continue;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
      ++finite_cnt;
      const double delta = v - mean;
      mean += delta / static_cast<double>(finite_cnt);
      m2 += delta * (v - mean);
    }
    if (finite_cnt <= 1 || !(vmax > vmin)) continue;

    double center = 0.0;
    double scale = 1.0;
    if (config->sparse_oblique_normalization == "min_max") {
      center = vmin;
      scale = std::max(vmax - vmin, 1e-300);
    } else if (config->sparse_oblique_normalization == "standard_deviation") {
      const double var = std::max(0.0, m2 / static_cast<double>(finite_cnt));
      center = mean;
      scale = std::max(std::sqrt(var), 1e-300);
    }

    ObliqueColDesc cd;
    const double* col_dev_ptr = cuda_raw_data + static_cast<size_t>(num_col) * static_cast<size_t>(num_data);
    cd.raw_ptr_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(col_dev_ptr));
    cd.impute = center;
    cd.inner_feature = f;
    cd.real_feature = train_data->RealFeatureIndex(f);
    cd.center = center;
    cd.scale = scale;
    h_cols.push_back(cd);
  }

  const int num_num_cols = static_cast<int>(h_cols.size());
  struct LeafState {
    data_size_t begin = 0;
    data_size_t count = 0;
    int depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    double output = 0.0;
    double gain = 0.0;
    bool evaluated = false;
    bool has_split = false;
    double split_gain = kMinScore;
    double threshold = 0.0;
    std::vector<int32_t> split_col_slots;
    std::vector<double> split_weights_eff;
    std::vector<double> split_weights_norm;
  };

  std::vector<LeafState> leaves(1);
  leaves[0].begin = 0;
  leaves[0].count = root_c;
  leaves[0].depth = 0;
  leaves[0].sum_g = root_gh[0];
  leaves[0].sum_h = root_gh[1];
  leaves[0].output = ObLeafOutput(root_gh[0], root_gh[1], root_c, 0.0, l1, l2, max_delta, ps, /*use_smoothing=*/false);
  leaves[0].gain = ObLeafGain(root_gh[0], root_gh[1], root_c, 0.0, l1, l2, max_delta, ps, /*use_smoothing=*/false);
  tree->SetLeafOutput(0, leaves[0].output);

  std::vector<CUDATreeHostSplit> host_splits;
  if (num_num_cols > 0 && root_c >= 2 * config->min_data_in_leaf) {
    if (d_cols_.Size() < h_cols.size()) d_cols_.Resize(h_cols.size());
    CopyFromHostToCUDADeviceAsync<ObliqueColDesc>(
        d_cols_.RawData(), h_cols.data(), h_cols.size(), stream, __FILE__, __LINE__);

    const bool binary_weights = (config->sparse_oblique_weights == "binary");
    const bool mhld_only = (config->sparse_oblique_weights == "mhld");
    const bool use_mhld = (config->sparse_oblique_mhld || mhld_only);
    const int mhld_max_feats = std::max<int>(2, std::min<int>(ObliqueMHLD::kMaxMhldFeatures,
                                                              config->sparse_oblique_mhld_max_features));
    const double mhld_reg = std::max<double>(1e-12, config->sparse_oblique_mhld_reg);
    const bool split_exact_all = (config->sparse_oblique_split_mode == "exact");
    const bool split_adaptive = (config->sparse_oblique_split_mode == "adaptive");
    const data_size_t exact_threshold = static_cast<data_size_t>(
        std::max<int>(2, config->sparse_oblique_exact_threshold));
    const double density = std::max(1.0, config->sparse_oblique_projection_density_factor);
    std::vector<int8_t> bynode_scratch;

    if (use_mhld) {
      if (d_mhld_r_stats_.Size() < 2) d_mhld_r_stats_.Resize(2);
      const size_t max_flat = 4 + 6 * ObliqueMHLD::kMaxMhldFeatures +
                              ObliqueMHLD::kMaxMhldFeatures * ObliqueMHLD::kMaxMhldFeatures;
      if (d_mhld_node_stats_.Size() < max_flat) d_mhld_node_stats_.Resize(max_flat);
      if (d_mhld_slots_.Size() < static_cast<size_t>(num_num_cols)) {
        d_mhld_slots_.Resize(static_cast<size_t>(num_num_cols));
        d_mhld_screen_scores_.Resize(static_cast<size_t>(num_num_cols));
      }
    }

    // Compute GPU MHLD supervised projections for one leaf.
    auto compute_mhld_for_leaf = [&](const LeafState& ls,
                                     const std::vector<int32_t>& active_slots,
                                     std::vector<ObliqueMHLD::MhldDirection>* out_dirs) {
      out_dirs->clear();
      const int P = static_cast<int>(active_slots.size());
      if (P < 2 || ls.count < 4) return;

      // Step 1: residual mean & std on GPU.
      if (is_constant_hessian) {
        ObMhldResidualStatsKernel<true><<<1, kObBlockSize, 0, stream>>>(
            d_indices_.RawDataReadOnly() + ls.begin, ls.count,
            gradients, hessians, d_mhld_r_stats_.RawData());
      } else {
        ObMhldResidualStatsKernel<false><<<1, kObBlockSize, 0, stream>>>(
            d_indices_.RawDataReadOnly() + ls.begin, ls.count,
            gradients, hessians, d_mhld_r_stats_.RawData());
      }

      // Step 2: select up to mhld_max_feats features on GPU if P > mhld_max_feats.
      std::vector<int32_t> sel_slots;
      double r_stats[2] = {0.0, 0.0};
      if (P <= mhld_max_feats) {
        CopyFromCUDADeviceToHostAsync<double>(r_stats, d_mhld_r_stats_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
        sel_slots = active_slots;
      } else {
        CopyFromHostToCUDADeviceAsync<int32_t>(
            d_mhld_slots_.RawData(), active_slots.data(), static_cast<size_t>(P), stream, __FILE__, __LINE__);
        const double g_mean = ls.sum_g / static_cast<double>(ls.count);
        ObMhldFeatureScreenKernel<<<P, kObBlockSize, 0, stream>>>(
            d_indices_.RawDataReadOnly() + ls.begin, ls.count, g_mean,
            gradients, d_cols_.RawDataReadOnly(), d_mhld_slots_.RawDataReadOnly(),
            d_mhld_screen_scores_.RawData());
        std::vector<double> h_scores(static_cast<size_t>(P));
        CopyFromCUDADeviceToHostAsync<double>(r_stats, d_mhld_r_stats_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<double>(h_scores.data(), d_mhld_screen_scores_.RawDataReadOnly(),
                                              static_cast<size_t>(P), stream, __FILE__, __LINE__);
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
        std::vector<std::pair<double, int32_t>> ranked(static_cast<size_t>(P));
        for (int s = 0; s < P; ++s) ranked[static_cast<size_t>(s)] = {-h_scores[static_cast<size_t>(s)], active_slots[static_cast<size_t>(s)]};
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
                           if (a.first != b.first) return a.first < b.first;
                           return a.second < b.second;
                         });
        sel_slots.reserve(static_cast<size_t>(mhld_max_feats));
        for (int k = 0; k < mhld_max_feats; ++k) sel_slots.push_back(ranked[static_cast<size_t>(k)].second);
        std::sort(sel_slots.begin(), sel_slots.end());
      }

      const double inv_n = 1.0 / static_cast<double>(ls.count);
      const double r_mean = r_stats[0] * inv_n;
      const double r_std = std::sqrt(std::max<double>(0.0, r_stats[1] * inv_n - r_mean * r_mean));
      const int K = static_cast<int>(sel_slots.size());
      const int flat_len = 4 + 6 * K + K * K;

      CopyFromHostToCUDADeviceAsync<int32_t>(
          d_mhld_slots_.RawData(), sel_slots.data(), static_cast<size_t>(K), stream, __FILE__, __LINE__);
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_mhld_node_stats_.RawData(), 0,
                                           static_cast<size_t>(flat_len) * sizeof(double), stream));
      const int stats_blocks = std::min<int>(64, std::max<int>(1, (ls.count + kObBlockSize - 1) / kObBlockSize));
      if (is_constant_hessian) {
        ObMhldNodeStatsKernel<true><<<stats_blocks, kObBlockSize, 0, stream>>>(
            d_indices_.RawDataReadOnly() + ls.begin, ls.count, r_mean, r_std,
            gradients, hessians, d_cols_.RawDataReadOnly(), d_mhld_slots_.RawDataReadOnly(),
            K, d_mhld_node_stats_.RawData());
      } else {
        ObMhldNodeStatsKernel<false><<<stats_blocks, kObBlockSize, 0, stream>>>(
            d_indices_.RawDataReadOnly() + ls.begin, ls.count, r_mean, r_std,
            gradients, hessians, d_cols_.RawDataReadOnly(), d_mhld_slots_.RawDataReadOnly(),
            K, d_mhld_node_stats_.RawData());
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      std::vector<double> h_flat(static_cast<size_t>(flat_len));
      CopyFromCUDADeviceToHostAsync<double>(h_flat.data(), d_mhld_node_stats_.RawDataReadOnly(),
                                            static_cast<size_t>(flat_len), stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);

      ObliqueMHLD::MhldNodeStats st;
      st.K = K;
      st.total_count = static_cast<double>(ls.count);
      const int off_strata_sum = 4;
      const int off_sum_x = 4 + 4 * K;
      const int off_sum_gx = 4 + 5 * K;
      const int off_sum_xx = 4 + 6 * K;
      const double g_mean = ls.sum_g * inv_n;

      for (int c = 0; c < ObliqueMHLD::kNumMhldStrata; ++c) {
        st.strata_counts[c] = h_flat[static_cast<size_t>(c)];
        if (st.strata_counts[c] > 0.0) {
          const double inv_sc = 1.0 / st.strata_counts[c];
          for (int j = 0; j < K; ++j) {
            st.strata_means[c * K + j] = h_flat[static_cast<size_t>(off_strata_sum + c * K + j)] * inv_sc;
          }
        }
      }
      for (int j = 0; j < K; ++j) {
        st.node_mean[j] = h_flat[static_cast<size_t>(off_sum_x + j)] * inv_n;
        st.grad_cov[j] = -(h_flat[static_cast<size_t>(off_sum_gx + j)] * inv_n - g_mean * st.node_mean[j]);
      }
      for (int j = 0; j < K; ++j) {
        for (int l = j; l < K; ++l) {
          const double cov = h_flat[static_cast<size_t>(off_sum_xx + j * K + l)] * inv_n -
                             st.node_mean[j] * st.node_mean[l];
          st.cov_total[j * K + l] = cov;
          st.cov_total[l * K + j] = cov;
        }
      }

      std::vector<double> sel_scales(static_cast<size_t>(K));
      for (int j = 0; j < K; ++j) sel_scales[static_cast<size_t>(j)] = h_cols[static_cast<size_t>(sel_slots[static_cast<size_t>(j)])].scale;
      ObliqueMHLD::SolveMhldProjections(st, sel_slots, sel_scales, mhld_reg, out_dirs);
    };

    // Build candidate projections for a leaf and append into a batched projection buffer.
    struct BuiltLeafProjs {
      int leaf_id = -1;
      int proj_begin = 0;
      int proj_end = 0;
      int mode = 0;  // 0=hist, 1=exact<=256, 2=exact<=512, 3=exact_large
    };

    auto eval_leaves_batched = [&](const std::vector<int>& leaf_ids) {
      std::vector<ObliqueLeafJob> h_jobs;
      std::vector<ObliqueProjSpec> h_projs;
      std::vector<int32_t> h_term_col;
      std::vector<double> h_term_w_eff;
      std::vector<double> h_term_w_norm;
      std::vector<BuiltLeafProjs> built;

      for (int leaf_id : leaf_ids) {
        LeafState& ls = leaves[static_cast<size_t>(leaf_id)];
        ls.evaluated = true;
        ls.has_split = false;
        ls.split_gain = kMinScore;
        if (ls.depth >= max_depth || ls.count < 2 * config->min_data_in_leaf) {
          continue;
        }

        std::vector<int32_t> active_slots;
        if (config->feature_fraction_bynode < 1.0 - kEpsilon) {
          const std::vector<int8_t>& mask = col_sampler->GetByNode(tree, leaf_id, &bynode_scratch);
          active_slots.reserve(static_cast<size_t>(num_num_cols));
          for (int s = 0; s < num_num_cols; ++s) {
            if (mask[static_cast<size_t>(h_cols[static_cast<size_t>(s)].inner_feature)]) {
              active_slots.push_back(s);
            }
          }
        } else {
          active_slots.resize(static_cast<size_t>(num_num_cols));
          for (int s = 0; s < num_num_cols; ++s) active_slots[static_cast<size_t>(s)] = s;
        }
        const int P = static_cast<int>(active_slots.size());
        if (P == 0) continue;

        const int32_t job_idx = static_cast<int32_t>(h_jobs.size());
        h_jobs.push_back(ObliqueLeafJob{ls.begin, ls.count, ls.sum_g, ls.sum_h, ls.output, ls.gain});

        const int proj_begin = static_cast<int>(h_projs.size());
        const int max_ob_proj = std::max(1, config->sparse_oblique_max_num_projections);
        const double raw_ob_proj = std::pow(static_cast<double>(P), config->sparse_oblique_num_projections_exponent);
        const int n_ob_proj = mhld_only
                                  ? 0
                                  : ((!std::isfinite(raw_ob_proj) || raw_ob_proj >= static_cast<double>(max_ob_proj))
                                         ? max_ob_proj
                                         : std::max(1, static_cast<int>(std::ceil(raw_ob_proj))));
        const int n_axis_proj = std::min<int>(P, 64);

        uint64_t rng = ObliqueMix64(
            (static_cast<uint64_t>(config->sparse_oblique_seed) << 32) ^
            (tree_counter * 0x9e3779b97f4a7c15ULL) ^
            (static_cast<uint64_t>(leaf_id) << 16) ^
            static_cast<uint64_t>(ls.depth));

        // 1. Axis-aligned 1-term projections.
        for (int a = 0; a < n_axis_proj; ++a) {
          const int idx = (n_axis_proj == P) ? a : static_cast<int>(ObliqueMix64(++rng) % static_cast<uint64_t>(P));
          const int32_t b0 = static_cast<int32_t>(h_term_col.size());
          h_term_col.push_back(active_slots[static_cast<size_t>(idx)]);
          h_term_w_norm.push_back(1.0);
          h_term_w_eff.push_back(1.0);
          h_projs.push_back(ObliqueProjSpec{b0, b0 + 1, job_idx});
        }

        // 2. Random sparse oblique projections (unless weights == "mhld").
        std::vector<int32_t> perm = active_slots;
        const int max_k = std::min<int>(P, std::max<int>(2, static_cast<int>(std::ceil(density * 2.0))));
        const int min_k = std::min<int>(P, 2);
        for (int m = 0; m < n_ob_proj; ++m) {
          int k = min_k;
          if (max_k > min_k) {
            const double u = ObliqueRandUniform(&rng);
            k = min_k + static_cast<int>(u * static_cast<double>(max_k - min_k + 1));
            if (k > max_k) k = max_k;
          }
          const int32_t b0 = static_cast<int32_t>(h_term_col.size());
          for (int j = 0; j < k; ++j) {
            const int swap_i = j + static_cast<int>(ObliqueMix64(++rng) % static_cast<uint64_t>(P - j));
            std::swap(perm[static_cast<size_t>(j)], perm[static_cast<size_t>(swap_i)]);
            const int32_t slot = perm[static_cast<size_t>(j)];
            h_term_col.push_back(slot);
            double w = 1.0;
            if (binary_weights) {
              w = ((ObliqueMix64(++rng) & 1ULL) != 0ULL) ? 1.0 : -1.0;
            } else {
              const double mag = 0.05 + 0.95 * ObliqueRandUniform(&rng);
              w = ((ObliqueMix64(++rng) & 1ULL) != 0ULL) ? mag : -mag;
            }
            h_term_w_norm.push_back(w);
            h_term_w_eff.push_back(k == 1 ? 1.0 : (w / h_cols[static_cast<size_t>(slot)].scale));
          }
          h_projs.push_back(ObliqueProjSpec{b0, b0 + k, job_idx});
        }

        // 3. Supervised MHLD oblique projections on GPU.
        if (use_mhld && P >= 2 && ls.count >= 4) {
          std::vector<ObliqueMHLD::MhldDirection> mhld_dirs;
          compute_mhld_for_leaf(ls, active_slots, &mhld_dirs);
          for (const auto& md : mhld_dirs) {
            const int32_t b0 = static_cast<int32_t>(h_term_col.size());
            const int k = static_cast<int>(md.col_slots.size());
            for (int j = 0; j < k; ++j) {
              h_term_col.push_back(md.col_slots[static_cast<size_t>(j)]);
              h_term_w_norm.push_back(md.weights_norm[static_cast<size_t>(j)]);
              h_term_w_eff.push_back(md.weights_eff[static_cast<size_t>(j)]);
            }
            h_projs.push_back(ObliqueProjSpec{b0, b0 + k, job_idx});
          }
        }

        const int proj_end = static_cast<int>(h_projs.size());
        const bool use_exact_node = split_exact_all || (split_adaptive && ls.count <= exact_threshold);
        int mode = 0;
        if (use_exact_node) {
          if (ls.count <= 256) mode = 1;
          else if (ls.count <= kObSmallExactMax) mode = 2;
          else mode = 3;
        }
        built.push_back(BuiltLeafProjs{leaf_id, proj_begin, proj_end, mode});
      }

      if (built.empty()) return;

      const int n_total_proj = static_cast<int>(h_projs.size());
      if (d_leaf_jobs_.Size() < h_jobs.size()) d_leaf_jobs_.Resize(h_jobs.size());
      if (d_projs_.Size() < h_projs.size()) {
        d_projs_.Resize(h_projs.size());
        d_proj_best_.Resize(h_projs.size());
      }
      if (d_term_col_.Size() < h_term_col.size()) {
        d_term_col_.Resize(h_term_col.size());
        d_term_weight_.Resize(h_term_w_eff.size());
      }
      CopyFromHostToCUDADeviceAsync<ObliqueLeafJob>(
          d_leaf_jobs_.RawData(), h_jobs.data(), h_jobs.size(), stream, __FILE__, __LINE__);
      CopyFromHostToCUDADeviceAsync<ObliqueProjSpec>(
          d_projs_.RawData(), h_projs.data(), h_projs.size(), stream, __FILE__, __LINE__);
      CopyFromHostToCUDADeviceAsync<int32_t>(
          d_term_col_.RawData(), h_term_col.data(), h_term_col.size(), stream, __FILE__, __LINE__);
      CopyFromHostToCUDADeviceAsync<double>(
          d_term_weight_.RawData(), h_term_w_eff.data(), h_term_w_eff.size(), stream, __FILE__, __LINE__);

      // Fast path: if all leaves in this batch share the same mode (0, 1, or 2), launch ONE batched kernel!
      bool all_same_fast = (built[0].mode <= 2);
      for (size_t i = 1; i < built.size() && all_same_fast; ++i) {
        if (built[i].mode != built[0].mode) all_same_fast = false;
      }

      auto launch_range = [&](int p_beg, int p_cnt, int mode, int job_idx_for_large) {
        if (p_cnt <= 0) return;
        if (mode == 0) {
          if (is_constant_hessian) {
            ObFindBestProjHistKernel<true><<<p_cnt, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                gradients, hessians, d_cols_.RawDataReadOnly(),
                d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                l1, l2, max_delta, ps, config->min_gain_to_split,
                d_proj_best_.RawData() + p_beg);
          } else {
            ObFindBestProjHistKernel<false><<<p_cnt, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                gradients, hessians, d_cols_.RawDataReadOnly(),
                d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                l1, l2, max_delta, ps, config->min_gain_to_split,
                d_proj_best_.RawData() + p_beg);
          }
        } else if (mode == 1) {
          if (is_constant_hessian) {
            ObFindBestProjExactSmallKernel<true, 256><<<p_cnt, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                gradients, hessians, d_cols_.RawDataReadOnly(),
                d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                l1, l2, max_delta, ps, config->min_gain_to_split,
                d_proj_best_.RawData() + p_beg);
          } else {
            ObFindBestProjExactSmallKernel<false, 256><<<p_cnt, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                gradients, hessians, d_cols_.RawDataReadOnly(),
                d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                l1, l2, max_delta, ps, config->min_gain_to_split,
                d_proj_best_.RawData() + p_beg);
          }
        } else if (mode == 2) {
          if (is_constant_hessian) {
            ObFindBestProjExactSmallKernel<true, kObSmallExactMax><<<p_cnt, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                gradients, hessians, d_cols_.RawDataReadOnly(),
                d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                l1, l2, max_delta, ps, config->min_gain_to_split,
                d_proj_best_.RawData() + p_beg);
          } else {
            ObFindBestProjExactSmallKernel<false, kObSmallExactMax><<<p_cnt, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                gradients, hessians, d_cols_.RawDataReadOnly(),
                d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                l1, l2, max_delta, ps, config->min_gain_to_split,
                d_proj_best_.RawData() + p_beg);
          }
        } else {
          // Mode 3: exact large-node CUB segmented radix sort (chunked to bound VRAM <= 64 MiB).
          const ObliqueLeafJob& jb = h_jobs[static_cast<size_t>(job_idx_for_large)];
          const int64_t lcnt = static_cast<int64_t>(jb.count);
          const int max_chunk_p = std::max<int>(
              1, std::min<int>(p_cnt, static_cast<int>((64LL << 20) /
                                                       std::max<int64_t>(1, lcnt * 24LL))));
          for (int off_p = 0; off_p < p_cnt; off_p += max_chunk_p) {
            const int cp = std::min<int>(max_chunk_p, p_cnt - off_p);
            const size_t total_elems = static_cast<size_t>(cp) * static_cast<size_t>(lcnt);
            if (d_exact_z_in_.Size() < total_elems) {
              d_exact_z_in_.Resize(total_elems);
              d_exact_z_out_.Resize(total_elems);
              d_exact_row_in_.Resize(total_elems);
              d_exact_row_out_.Resize(total_elems);
            }
            if (d_exact_offsets_.Size() < static_cast<size_t>(cp + 1)) {
              d_exact_offsets_.Resize(static_cast<size_t>(cp + 1));
              d_exact_nonfinite_.Resize(static_cast<size_t>(cp));
            }
            std::vector<int32_t> h_offs(static_cast<size_t>(cp + 1));
            for (int k = 0; k <= cp; ++k) h_offs[static_cast<size_t>(k)] = static_cast<int32_t>(k * lcnt);
            CopyFromHostToCUDADeviceAsync<int32_t>(
                d_exact_offsets_.RawData(), h_offs.data(), h_offs.size(), stream, __FILE__, __LINE__);
            CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
                d_exact_nonfinite_.RawData(), 0, static_cast<size_t>(cp) * sizeof(int32_t), stream));

            const dim3 proj_grid(CUDABlockCount(lcnt, kObBlockSize), static_cast<unsigned>(cp));
            ObProjectForExactLargeKernel<<<proj_grid, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly() + jb.begin, jb.count,
                d_cols_.RawDataReadOnly(), d_projs_.RawDataReadOnly() + p_beg + off_p,
                d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                d_exact_z_in_.RawData(), d_exact_row_in_.RawData(), d_exact_nonfinite_.RawData());

            size_t temp_bytes = 0;
            CUDASUCCESS_OR_FATAL(cub::DeviceSegmentedRadixSort::SortPairs(
                nullptr, temp_bytes,
                d_exact_z_in_.RawData(), d_exact_z_out_.RawData(),
                d_exact_row_in_.RawData(), d_exact_row_out_.RawData(),
                static_cast<int>(total_elems), cp,
                d_exact_offsets_.RawDataReadOnly(), d_exact_offsets_.RawDataReadOnly() + 1,
                0, sizeof(double) * 8, stream));
            if (d_cub_temp_.Size() < temp_bytes) d_cub_temp_.Resize(temp_bytes);
            CUDASUCCESS_OR_FATAL(cub::DeviceSegmentedRadixSort::SortPairs(
                d_cub_temp_.RawData(), temp_bytes,
                d_exact_z_in_.RawData(), d_exact_z_out_.RawData(),
                d_exact_row_in_.RawData(), d_exact_row_out_.RawData(),
                static_cast<int>(total_elems), cp,
                d_exact_offsets_.RawDataReadOnly(), d_exact_offsets_.RawDataReadOnly() + 1,
                0, sizeof(double) * 8, stream));

            const uint32_t scan_blocks = CUDABlockCount(cp, kObBlockSize);
            if (is_constant_hessian) {
              ObScanSortedLargeExactKernel<true><<<scan_blocks, kObBlockSize, 0, stream>>>(
                  cp, jb.count, jb.parent_g, jb.parent_h, jb.parent_out, jb.parent_gain,
                  d_exact_z_out_.RawDataReadOnly(), d_exact_row_out_.RawDataReadOnly(),
                  d_exact_nonfinite_.RawDataReadOnly(), gradients, hessians,
                  config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                  l1, l2, max_delta, ps, config->min_gain_to_split,
                  d_proj_best_.RawData() + p_beg + off_p);
            } else {
              ObScanSortedLargeExactKernel<false><<<scan_blocks, kObBlockSize, 0, stream>>>(
                  cp, jb.count, jb.parent_g, jb.parent_h, jb.parent_out, jb.parent_gain,
                  d_exact_z_out_.RawDataReadOnly(), d_exact_row_out_.RawDataReadOnly(),
                  d_exact_nonfinite_.RawDataReadOnly(), gradients, hessians,
                  config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                  l1, l2, max_delta, ps, config->min_gain_to_split,
                  d_proj_best_.RawData() + p_beg + off_p);
            }
          }
        }
      };

      if (all_same_fast) {
        launch_range(0, n_total_proj, built[0].mode, 0);
      } else {
        for (size_t i = 0; i < built.size(); ++i) {
          launch_range(built[i].proj_begin, built[i].proj_end - built[i].proj_begin,
                       built[i].mode, static_cast<int>(i));
        }
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      std::vector<ObliqueProjBest> h_best(static_cast<size_t>(n_total_proj));
      CopyFromCUDADeviceToHostAsync<ObliqueProjBest>(
          h_best.data(), d_proj_best_.RawDataReadOnly(), static_cast<size_t>(n_total_proj), stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);

      for (const auto& bl : built) {
        LeafState& ls = leaves[static_cast<size_t>(bl.leaf_id)];
        int best_p = -1;
        double best_g = kMinScore;
        for (int p = bl.proj_begin; p < bl.proj_end; ++p) {
          if (h_best[static_cast<size_t>(p)].valid != 0 && h_best[static_cast<size_t>(p)].gain > best_g) {
            best_g = h_best[static_cast<size_t>(p)].gain;
            best_p = p;
          }
        }
        if (best_p >= 0 && best_g > config->min_gain_to_split) {
          ls.has_split = true;
          ls.split_gain = best_g;
          ls.threshold = h_best[static_cast<size_t>(best_p)].threshold;
          const ObliqueProjSpec sp = h_projs[static_cast<size_t>(best_p)];
          ls.split_col_slots.assign(h_term_col.begin() + sp.term_begin, h_term_col.begin() + sp.term_end);
          ls.split_weights_eff.assign(h_term_w_eff.begin() + sp.term_begin, h_term_w_eff.begin() + sp.term_end);
          ls.split_weights_norm.assign(h_term_w_norm.begin() + sp.term_begin, h_term_w_norm.begin() + sp.term_end);
        }
      }
    };

    eval_leaves_batched({0});

    // Leaf-wise best-first loop up to max_leaves - 1 splits.
    for (int split_idx = 0; split_idx < max_leaves - 1; ++split_idx) {
      int best_leaf = -1;
      double best_gain = kMinScore;
      for (int l = 0; l < static_cast<int>(leaves.size()); ++l) {
        const LeafState& ls = leaves[static_cast<size_t>(l)];
        if (ls.has_split && ls.split_gain > best_gain) {
          best_gain = ls.split_gain;
          best_leaf = l;
        }
      }
      if (best_leaf < 0 || !(best_gain > config->min_gain_to_split)) {
        break;
      }

      LeafState cur = leaves[static_cast<size_t>(best_leaf)];
      const int n_terms = static_cast<int>(cur.split_col_slots.size());
      CopyFromHostToCUDADeviceAsync<int32_t>(
          d_term_col_.RawData(), cur.split_col_slots.data(), static_cast<size_t>(n_terms), stream, __FILE__, __LINE__);
      CopyFromHostToCUDADeviceAsync<double>(
          d_term_weight_.RawData(), cur.split_weights_eff.data(), static_cast<size_t>(n_terms), stream, __FILE__, __LINE__);

      const int n_blocks = std::max<int>(1, (cur.count + kObBlockSize - 1) / kObBlockSize);
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_stats_.RawData(), 0, 4 * sizeof(double), stream));
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_counts_.RawData(), 0, 2 * sizeof(int32_t), stream));

      if (is_constant_hessian) {
        ObEvalSplitMaskKernel<true><<<n_blocks, kObBlockSize, 0, stream>>>(
            d_indices_.RawDataReadOnly() + cur.begin, cur.count,
            gradients, hessians,
            d_cols_.RawDataReadOnly(),
            d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
            n_terms, cur.threshold,
            d_go_left_.RawData(), d_block_left_cnt_.RawData(), d_block_right_cnt_.RawData(),
            d_child_stats_.RawData(), d_child_counts_.RawData());
      } else {
        ObEvalSplitMaskKernel<false><<<n_blocks, kObBlockSize, 0, stream>>>(
            d_indices_.RawDataReadOnly() + cur.begin, cur.count,
            gradients, hessians,
            d_cols_.RawDataReadOnly(),
            d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
            n_terms, cur.threshold,
            d_go_left_.RawData(), d_block_left_cnt_.RawData(), d_block_right_cnt_.RawData(),
            d_child_stats_.RawData(), d_child_counts_.RawData());
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      double c_stats[4] = {0, 0, 0, 0};
      int32_t c_cnts[2] = {0, 0};
      std::vector<int32_t> h_bl(static_cast<size_t>(n_blocks)), h_br(static_cast<size_t>(n_blocks));
      CopyFromCUDADeviceToHostAsync<double>(c_stats, d_child_stats_.RawDataReadOnly(), 4, stream, __FILE__, __LINE__);
      CopyFromCUDADeviceToHostAsync<int32_t>(c_cnts, d_child_counts_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
      CopyFromCUDADeviceToHostAsync<int32_t>(h_bl.data(), d_block_left_cnt_.RawDataReadOnly(), static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
      CopyFromCUDADeviceToHostAsync<int32_t>(h_br.data(), d_block_right_cnt_.RawDataReadOnly(), static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);

      const int32_t lc = c_cnts[0];
      const int32_t rc = c_cnts[1];
      if (lc < config->min_data_in_leaf || rc < config->min_data_in_leaf ||
          c_stats[1] < config->min_sum_hessian_in_leaf || c_stats[3] < config->min_sum_hessian_in_leaf) {
        leaves[static_cast<size_t>(best_leaf)].has_split = false;
        continue;
      }

      int32_t l_off = 0, r_off = 0;
      for (int b = 0; b < n_blocks; ++b) {
        const int32_t cl = h_bl[static_cast<size_t>(b)];
        const int32_t cr = h_br[static_cast<size_t>(b)];
        h_bl[static_cast<size_t>(b)] = l_off;
        h_br[static_cast<size_t>(b)] = r_off;
        l_off += cl;
        r_off += cr;
      }
      CopyFromHostToCUDADeviceAsync<int32_t>(d_block_left_cnt_.RawData(), h_bl.data(), static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
      CopyFromHostToCUDADeviceAsync<int32_t>(d_block_right_cnt_.RawData(), h_br.data(), static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
      ObScatterPartitionKernel<<<n_blocks, kObBlockSize, 0, stream>>>(
          d_indices_.RawDataReadOnly() + cur.begin, cur.count,
          d_go_left_.RawDataReadOnly(),
          d_block_left_cnt_.RawDataReadOnly(), d_block_right_cnt_.RawDataReadOnly(),
          lc, d_indices_tmp_.RawData());
      ObCopySliceKernel<<<n_blocks, kObBlockSize, 0, stream>>>(
          d_indices_tmp_.RawDataReadOnly(), d_indices_.RawData() + cur.begin, cur.count);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      std::vector<int> ob_real_feats(static_cast<size_t>(n_terms));
      std::vector<double> ob_eff_weights(static_cast<size_t>(n_terms));
      std::vector<double> ob_imputes(static_cast<size_t>(n_terms));
      int primary_slot = cur.split_col_slots[0];
      double max_abs_w = -1.0;
      for (int t = 0; t < n_terms; ++t) {
        const ObliqueColDesc& cd = h_cols[static_cast<size_t>(cur.split_col_slots[static_cast<size_t>(t)])];
        const double w_norm = cur.split_weights_norm[static_cast<size_t>(t)];
        ob_real_feats[static_cast<size_t>(t)] = cd.real_feature;
        ob_eff_weights[static_cast<size_t>(t)] = cur.split_weights_eff[static_cast<size_t>(t)];
        ob_imputes[static_cast<size_t>(t)] = cd.impute;
        if (std::fabs(w_norm) > max_abs_w) {
          max_abs_w = std::fabs(w_norm);
          primary_slot = cur.split_col_slots[static_cast<size_t>(t)];
        }
      }

      const double lout = ObLeafOutput(c_stats[0], c_stats[1], lc, cur.output, l1, l2, max_delta, ps, /*use_smoothing=*/true);
      const double rout = ObLeafOutput(c_stats[2], c_stats[3], rc, cur.output, l1, l2, max_delta, ps, /*use_smoothing=*/true);
      const double lgain = ObLeafGain(c_stats[0], c_stats[1], lc, cur.output, l1, l2, max_delta, ps, /*use_smoothing=*/true);
      const double rgain = ObLeafGain(c_stats[2], c_stats[3], rc, cur.output, l1, l2, max_delta, ps, /*use_smoothing=*/true);

      CUDATreeHostSplit s;
      s.leaf_index = best_leaf;
      s.real_feature_index = h_cols[static_cast<size_t>(primary_slot)].real_feature;
      s.inner_feature_index = h_cols[static_cast<size_t>(primary_slot)].inner_feature;
      s.real_threshold = cur.threshold;
      s.missing_type = static_cast<int>(MissingType::None);
      s.threshold_in_bin = 0;
      s.gain = std::max(0.0, lgain + rgain - cur.gain);
      s.default_left = 1;
      s.left_sum_hessians = c_stats[1];
      s.right_sum_hessians = c_stats[3];
      s.left_count = lc;
      s.right_count = rc;
      s.left_value = lout;
      s.right_value = rout;
      s.oblique_features = std::move(ob_real_feats);
      s.oblique_weights = std::move(ob_eff_weights);
      s.oblique_imputes = std::move(ob_imputes);
      host_splits.push_back(std::move(s));

      const int right_leaf = static_cast<int>(leaves.size());
      leaves[static_cast<size_t>(best_leaf)] = LeafState{
          cur.begin, lc, cur.depth + 1, c_stats[0], c_stats[1], lout, lgain, false, false, kMinScore, 0.0, {}, {}, {}};
      leaves.push_back(LeafState{
          cur.begin + lc, rc, cur.depth + 1, c_stats[2], c_stats[3], rout, rgain, false, false, kMinScore, 0.0, {}, {}, {}});

      if (static_cast<int>(leaves.size()) < max_leaves) {
        eval_leaves_batched({best_leaf, right_leaf});
      }
    }
  }

  tree->RebuildFromHostSplits(host_splits, stream);

  const int final_num_leaves = static_cast<int>(leaves.size());
  std::vector<data_size_t> h_starts(static_cast<size_t>(final_num_leaves), 0);
  std::vector<data_size_t> h_ends(static_cast<size_t>(final_num_leaves), 0);
  std::vector<data_size_t> h_counts(static_cast<size_t>(final_num_leaves), 0);
  for (int l = 0; l < final_num_leaves; ++l) {
    const data_size_t beg = leaves[static_cast<size_t>(l)].begin;
    const data_size_t cnt = leaves[static_cast<size_t>(l)].count;
    h_starts[static_cast<size_t>(l)] = beg;
    h_ends[static_cast<size_t>(l)] = beg + cnt;
    h_counts[static_cast<size_t>(l)] = cnt;
    if (cnt <= 0) continue;
    const int nb = std::max<int>(1, (cnt + kObBlockSize - 1) / kObBlockSize);
    ObWriteLeafMapRangeKernel<<<nb, kObBlockSize, 0, stream>>>(
        d_indices_.RawDataReadOnly() + beg,
        cnt, l, cuda_data_index_to_leaf_index);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  if (out_cuda_data_indices != nullptr && num_used_data > 0) {
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
        out_cuda_data_indices, d_indices_.RawDataReadOnly(),
        sizeof(data_size_t) * static_cast<size_t>(num_used_data),
        cudaMemcpyDeviceToDevice, stream));
  }
  if (out_cuda_leaf_data_start != nullptr && final_num_leaves > 0) {
    CopyFromHostToCUDADeviceAsync<data_size_t>(
        out_cuda_leaf_data_start, h_starts.data(), static_cast<size_t>(final_num_leaves),
        stream, __FILE__, __LINE__);
  }
  if (out_cuda_leaf_data_end != nullptr && final_num_leaves > 0) {
    CopyFromHostToCUDADeviceAsync<data_size_t>(
        out_cuda_leaf_data_end, h_ends.data(), static_cast<size_t>(final_num_leaves),
        stream, __FILE__, __LINE__);
  }
  if (out_cuda_leaf_num_data != nullptr && final_num_leaves > 0) {
    CopyFromHostToCUDADeviceAsync<data_size_t>(
        out_cuda_leaf_num_data, h_counts.data(), static_cast<size_t>(final_num_leaves),
        stream, __FILE__, __LINE__);
  }
  if (out_cuda_leaf_data_start != nullptr || out_cuda_leaf_data_end != nullptr ||
      out_cuda_leaf_num_data != nullptr) {
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  }
  if (out_host_leaf_data_start != nullptr) {
    *out_host_leaf_data_start = std::move(h_starts);
  }
  if (out_host_leaf_num_data != nullptr) {
    *out_host_leaf_num_data = std::move(h_counts);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
