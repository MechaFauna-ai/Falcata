/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_sparse_oblique.hpp"

#include <cub/device/device_segmented_radix_sort.cuh>
#include <math_constants.h>

#include <Falcata/falcata_plan.h>
#include <Falcata/tree_split_math.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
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

// Match host -ffp-contract=off IEEE-754 rounding in Tree::ObliqueDecision() so
// NVCC FMA contraction cannot introduce phantom rounding differences on exact splits.
__device__ __forceinline__ double ObFmaFreeMac(double acc, double w, double v) {
  return __dadd_rn(acc, __dmul_rn(w, v));
}

__device__ __forceinline__ double ObClippedPseudoResidual(double g, double h) {
  const double denom = fmax(1e-12, h);
  double r = -g / denom;
  if (!isfinite(r)) return 0.0;
  if (r > ObliqueMHLD::kMaxPseudoResidualAbs) return ObliqueMHLD::kMaxPseudoResidualAbs;
  if (r < -ObliqueMHLD::kMaxPseudoResidualAbs) return -ObliqueMHLD::kMaxPseudoResidualAbs;
  return r;
}

__device__ __forceinline__ int ObAssignMhldStratum(double r, double r_mean, double r_std) {
  if (!(r_std > 1e-12)) {
    return (r >= r_mean) ? 2 : 1;
  }
  const double z = (r - r_mean) / r_std;
  if (z < -0.5) return 0;
  if (z < 0.0) return 1;
  if (z < 0.5) return 2;
  return 3;
}

inline int ObComputeFixedExp(double absmax, int64_t num_rows) {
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

template <bool USE_INDICES, bool CONST_HESS>
__global__ void ObInitIndicesAndRootKernel(
    const data_size_t num_used_data,
    const data_size_t* __restrict__ used_indices,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    data_size_t* __restrict__ out_indices,
    double* __restrict__ block_stats,
    int32_t* __restrict__ block_nonfin,
    int32_t* __restrict__ root_cnt) {
  __shared__ double sg[kObBlockSize];
  __shared__ double sh[kObBlockSize];
  __shared__ double sag[kObBlockSize];
  __shared__ double sah[kObBlockSize];
  __shared__ int32_t snf[kObBlockSize];
  __shared__ int32_t sc[kObBlockSize];
  double lg = 0.0, lh = 0.0, mag = 0.0, mah = 0.0;
  int32_t nf = 0;
  int32_t lc = 0;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<size_t>(num_used_data);
       i += stride) {
    const data_size_t row = USE_INDICES ? __ldg(used_indices + i) : static_cast<data_size_t>(i);
    out_indices[i] = row;
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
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
    ++lc;
  }
  sg[threadIdx.x] = lg;
  sh[threadIdx.x] = lh;
  sag[threadIdx.x] = mag;
  sah[threadIdx.x] = mah;
  snf[threadIdx.x] = nf;
  sc[threadIdx.x] = lc;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      sg[threadIdx.x] += sg[threadIdx.x + off];
      sh[threadIdx.x] += sh[threadIdx.x + off];
      if (sag[threadIdx.x + off] > sag[threadIdx.x]) sag[threadIdx.x] = sag[threadIdx.x + off];
      if (sah[threadIdx.x + off] > sah[threadIdx.x]) sah[threadIdx.x] = sah[threadIdx.x + off];
      snf[threadIdx.x] |= snf[threadIdx.x + off];
      sc[threadIdx.x] += sc[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const size_t base = static_cast<size_t>(blockIdx.x) * 4u;
    block_stats[base + 0] = sg[0];
    block_stats[base + 1] = sh[0];
    block_stats[base + 2] = sag[0];
    block_stats[base + 3] = sah[0];
    block_nonfin[blockIdx.x] = snf[0];
    atomicAdd(&root_cnt[0], sc[0]);
  }
}

__global__ void ObReduceRootBlocksKernel(
    const int num_blocks,
    const double* __restrict__ block_stats,
    const int32_t* __restrict__ block_nonfin,
    double* __restrict__ root_stats,
    double* __restrict__ root_absmax,
    int32_t* __restrict__ root_nonfin) {
  __shared__ double s_g[kObBlockSize];
  __shared__ double s_h[kObBlockSize];
  __shared__ double s_ag[kObBlockSize];
  __shared__ double s_ah[kObBlockSize];
  __shared__ int32_t s_nf[kObBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  double sg = 0.0, sh = 0.0, mag = 0.0, mah = 0.0;
  int32_t nf = 0;
  for (int b = tid; b < num_blocks; b += kObBlockSize) {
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
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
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
    root_stats[0] = s_g[0];
    root_stats[1] = s_h[0];
    root_absmax[0] = s_ag[0];
    root_absmax[1] = s_ah[0];
    root_nonfin[0] = s_nf[0];
  }
}

__global__ void ObReduceChildStatsKernel(
    const int num_blocks,
    const double* __restrict__ block_stats,
    double* __restrict__ child_stats) {
  __shared__ double s0[kObBlockSize];
  __shared__ double s1[kObBlockSize];
  __shared__ double s2[kObBlockSize];
  __shared__ double s3[kObBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0;
  for (int b = tid; b < num_blocks; b += kObBlockSize) {
    const size_t base = static_cast<size_t>(b) * 4u;
    v0 += block_stats[base + 0];
    v1 += block_stats[base + 1];
    v2 += block_stats[base + 2];
    v3 += block_stats[base + 3];
  }
  s0[tid] = v0;
  s1[tid] = v1;
  s2[tid] = v2;
  s3[tid] = v3;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s0[tid] += s0[tid + off];
      s1[tid] += s1[tid + off];
      s2[tid] += s2[tid + off];
      s3[tid] += s3[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    child_stats[0] = s0[0];
    child_stats[1] = s1[0];
    child_stats[2] = s2[0];
    child_stats[3] = s3[0];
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
// When DET_FIXED is true, accumulates bin (g, h) sums in exact 64-bit fixed-point integer
// arithmetic (zero FP atomics) for bit-exact determinism across runs and GPU models.
template <bool CONST_HESS, bool DET_FIXED>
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
    const int exp_g,
    const int exp_h,
    const bool g_nonzero,
    const bool h_nonzero,
    const double inv_scale_g,
    const double inv_scale_h,
    ObliqueProjBest* __restrict__ out_best) {
  const int p_idx = blockIdx.x;
  const ObliqueProjSpec spec = projs[p_idx];
  const ObliqueLeafJob job = leaf_jobs[spec.leaf_job_idx];
  const data_size_t* leaf_indices = all_indices + job.begin;
  const data_size_t leaf_cnt = job.count;
  const int t0 = spec.term_begin;
  const int t1 = spec.term_end;

  using CudaU64 = unsigned long long;  // NOLINT(runtime/int)
  __shared__ double s_min[kObBlockSize];
  __shared__ double s_max[kObBlockSize];
  __shared__ int32_t s_nonfinite[kObBlockSize];
  __shared__ double s_g[kObHistBins];
  __shared__ double s_h[kObHistBins];
  __shared__ CudaU64 s_ig[kObHistBins];
  __shared__ CudaU64 s_ih[kObHistBins];
  __shared__ int32_t s_c[kObHistBins];

  // Pass 1: find z_min and z_max across leaf rows in raw feature space.
  double local_min = CUDART_INF;
  double local_max = -CUDART_INF;
  int32_t local_nonfinite = 0;
  for (data_size_t i = threadIdx.x; i < leaf_cnt; i += blockDim.x) {
    const data_size_t row = __ldg(leaf_indices + i);
    double z = 0.0;
    for (int t = t0; t < t1; ++t) {
      const int c_slot = __ldg(term_col + t);
      const double w = __ldg(term_weight + t);
      z = ObFmaFreeMac(z, w, ObLoadRawVal(cols[c_slot], row));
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
  __shared__ CudaU64 s_bin_max_u64[kObHistBins];
  __shared__ CudaU64 s_bin_min_u64[kObHistBins];
  if (threadIdx.x < kObHistBins) {
    if constexpr (DET_FIXED) {
      s_ig[threadIdx.x] = 0ULL;
      s_ih[threadIdx.x] = 0ULL;
    } else {
      s_g[threadIdx.x] = 0.0;
      s_h[threadIdx.x] = 0.0;
    }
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
      z = ObFmaFreeMac(z, w, ObLoadRawVal(cols[c_slot], row));
    }
    int b = static_cast<int>((z - z_min) * inv_span);
    if (b < 0) b = 0;
    if (b >= kObHistBins) b = kObHistBins - 1;
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    if constexpr (DET_FIXED) {
      static_assert(sizeof(CudaU64) == sizeof(int64_t), "64-bit ULL required");
      if (g_nonzero) {
        const int64_t ig = static_cast<int64_t>(llrint(ldexp(g, exp_g)));
        atomicAdd(&s_ig[b], static_cast<CudaU64>(ig));
      }
      if (!CONST_HESS && h_nonzero) {
        const int64_t ih = static_cast<int64_t>(llrint(ldexp(h, exp_h)));
        atomicAdd(&s_ih[b], static_cast<CudaU64>(ih));
      }
    } else {
      atomicAdd(&s_g[b], g);
      atomicAdd(&s_h[b], h);
    }
    atomicAdd(&s_c[b], 1);
    const CudaU64 zu = static_cast<CudaU64>(ObDoubleToOrderedU64(z));
    atomicMax(&s_bin_max_u64[b], zu);
    atomicMin(&s_bin_min_u64[b], zu);
  }
  __syncthreads();

  // Pass 3: scan 128 bins on thread 0.
  if (threadIdx.x == 0) {
    int64_t tot_ig = 0LL;
    int64_t tot_ih = 0LL;
    if constexpr (DET_FIXED) {
      for (int b = 0; b < kObHistBins; ++b) {
        tot_ig += static_cast<int64_t>(s_ig[b]);
        if (!CONST_HESS) {
          tot_ih += static_cast<int64_t>(s_ih[b]);
        }
      }
    }
    double lg = 0.0, lh = 0.0;
    int64_t lig = 0LL, lih = 0LL;
    int32_t lc = 0;
    double best_gain = kMinScore;
    int best_b = -1;
    double best_lg = 0.0, best_lh = 0.0;
    int32_t best_lc = 0;
    for (int b = 0; b < kObHistBins - 1; ++b) {
      lc += s_c[b];
      const int32_t rc = leaf_cnt - lc;
      double rg = 0.0;
      double rh = 0.0;
      if constexpr (DET_FIXED) {
        lig += static_cast<int64_t>(s_ig[b]);
        lg = static_cast<double>(lig) * inv_scale_g;
        rg = static_cast<double>(tot_ig - lig) * inv_scale_g;
        if constexpr (CONST_HESS) {
          lh = static_cast<double>(lc);
          rh = static_cast<double>(rc);
        } else {
          lih += static_cast<int64_t>(s_ih[b]);
          lh = static_cast<double>(lih) * inv_scale_h;
          rh = static_cast<double>(tot_ih - lih) * inv_scale_h;
        }
      } else {
        lg += s_g[b];
        lh += s_h[b];
        rg = job.parent_g - lg;
        rh = job.parent_h - lh;
      }
      if (lc < min_data_in_leaf || rc < min_data_in_leaf ||
          lh < min_sum_hess || rh < min_sum_hess) {
        continue;
      }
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
        z = ObFmaFreeMac(z, w, ObLoadRawVal(cols[c_slot], row));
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
    z = ObFmaFreeMac(z, __ldg(term_weight + t), ObLoadRawVal(cols[__ldg(term_col + t)], row));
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

// Step 2: block-parallel tiled prefix scan over CUB-sorted (z, row) segments
// (1 block of 256 threads per projection; exact first-max tie breaking).
template <bool CONST_HESS>
__global__ void ObScanSortedLargeExactKernel(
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
  const int p_idx = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (nonfinite[p_idx] != 0) {
    if (tid == 0) out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
    return;
  }

  __shared__ double s_g[kObBlockSize];
  __shared__ double s_h[kObBlockSize];
  __shared__ double s_best_gain[kObBlockSize];
  __shared__ double s_best_thr[kObBlockSize];
  __shared__ double s_best_lg[kObBlockSize];
  __shared__ double s_best_lh[kObBlockSize];
  __shared__ int32_t s_best_idx[kObBlockSize];

  const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(leaf_cnt);
  double run_g = 0.0;
  double run_h = 0.0;
  double best_gain = kMinScore;
  double best_thr = 0.0;
  double best_lg = 0.0;
  double best_lh = 0.0;
  int32_t best_idx = static_cast<int32_t>(leaf_cnt);

  for (data_size_t tile = 0; tile < leaf_cnt; tile += kObBlockSize) {
    const data_size_t i = tile + tid;
    double gi = 0.0;
    double hi = 0.0;
    if (i < leaf_cnt) {
      const data_size_t row = __ldg(sorted_rows + base + i);
      gi = static_cast<double>(__ldg(gradients + row));
      hi = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    }
    s_g[tid] = gi;
    s_h[tid] = hi;
    __syncthreads();

    // Deterministic Hillis-Steele inclusive scan across the 256-element tile.
    for (int off = 1; off < kObBlockSize; off <<= 1) {
      const double ag = (tid >= off) ? s_g[tid - off] : 0.0;
      const double ah = (tid >= off) ? s_h[tid - off] : 0.0;
      __syncthreads();
      s_g[tid] += ag;
      s_h[tid] += ah;
      __syncthreads();
    }

    if (i + 1 < leaf_cnt) {
      const double zi = sorted_z[base + i];
      const double znext = sorted_z[base + i + 1];
      if (zi != znext) {
        const int32_t lc = static_cast<int32_t>(i + 1);
        const int32_t rc = static_cast<int32_t>(leaf_cnt - lc);
        const double lg = run_g + s_g[tid];
        const double lh = run_h + s_h[tid];
        const double rh = parent_h - lh;
        if (lc >= min_data_in_leaf && rc >= min_data_in_leaf &&
            lh >= min_sum_hess && rh >= min_sum_hess) {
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
            best_idx = static_cast<int32_t>(i);
          }
        }
      }
    }
    run_g += s_g[kObBlockSize - 1];
    run_h += s_h[kObBlockSize - 1];
    __syncthreads();
  }

  s_best_gain[tid] = best_gain;
  s_best_thr[tid] = best_thr;
  s_best_lg[tid] = best_lg;
  s_best_lh[tid] = best_lh;
  s_best_idx[tid] = best_idx;
  __syncthreads();

  // Deterministic reduction matching sequential first-max tie breaking (smallest index wins).
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      const double og = s_best_gain[tid + off];
      const int32_t oi = s_best_idx[tid + off];
      if (og > s_best_gain[tid] || (og == s_best_gain[tid] && oi < s_best_idx[tid])) {
        s_best_gain[tid] = og;
        s_best_thr[tid] = s_best_thr[tid + off];
        s_best_lg[tid] = s_best_lg[tid + off];
        s_best_lh[tid] = s_best_lh[tid + off];
        s_best_idx[tid] = oi;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    if (s_best_gain[0] > kMinScore) {
      out_best[p_idx] = ObliqueProjBest{
          s_best_gain[0], s_best_thr[0], s_best_lg[0], s_best_lh[0], s_best_idx[0] + 1, 1};
    } else {
      out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
    }
  }
}

// GPU MHLD Step 1: two-pass exact mean & centered std of clipped Newton pseudo-residuals (1 block).
template <bool CONST_HESS>
__global__ void ObMhldResidualStatsKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t leaf_cnt,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    double* __restrict__ out_r_stats) {
  __shared__ double s_buf[kObBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  double lr = 0.0;
  for (data_size_t i = tid; i < leaf_cnt; i += kObBlockSize) {
    const data_size_t row = __ldg(leaf_indices + i);
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    lr += ObClippedPseudoResidual(g, h);
  }
  s_buf[tid] = lr;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) s_buf[tid] += s_buf[tid + off];
    __syncthreads();
  }
  const double inv_n = 1.0 / static_cast<double>(leaf_cnt);
  const double r_mean = s_buf[0] * inv_n;
  __syncthreads();

  double ldr2 = 0.0;
  for (data_size_t i = tid; i < leaf_cnt; i += kObBlockSize) {
    const data_size_t row = __ldg(leaf_indices + i);
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    const double dr = ObClippedPseudoResidual(g, h) - r_mean;
    ldr2 += dr * dr;
  }
  s_buf[tid] = ldr2;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) s_buf[tid] += s_buf[tid + off];
    __syncthreads();
  }
  if (tid == 0) {
    out_r_stats[0] = r_mean;
    out_r_stats[1] = sqrt(fmax(0.0, s_buf[0] * inv_n));
  }
}

// GPU MHLD Step 2: two-pass centered per-feature node mean & univariate gradient-correlation score.
// Always runs across all P active features (1 block per feature): computes exact node_mean[s]
// for centered Step-3 covariance AND flags within-node constant features with score = -1.0.
__global__ void ObMhldFeatureScreenKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t leaf_cnt,
    const double g_mean,
    const score_t* __restrict__ gradients,
    const ObliqueColDesc* __restrict__ cols,
    const int32_t* __restrict__ active_slots,
    double* __restrict__ out_means,
    double* __restrict__ out_scores) {
  const int s_idx = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t slot = active_slots[s_idx];
  const ObliqueColDesc cd = cols[slot];
  __shared__ double s_a[kObBlockSize];
  __shared__ double s_b[kObBlockSize];

  double lx = 0.0;
  for (data_size_t i = tid; i < leaf_cnt; i += kObBlockSize) {
    const data_size_t row = __ldg(leaf_indices + i);
    lx += ObLoadNormVal(cd, row);
  }
  s_a[tid] = lx;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) s_a[tid] += s_a[tid + off];
    __syncthreads();
  }
  const double inv_n = 1.0 / static_cast<double>(leaf_cnt);
  const double mx = s_a[0] * inv_n;
  __syncthreads();

  double lx2 = 0.0;
  double lxg = 0.0;
  for (data_size_t i = tid; i < leaf_cnt; i += kObBlockSize) {
    const data_size_t row = __ldg(leaf_indices + i);
    const double dx = ObLoadNormVal(cd, row) - mx;
    const double dg = static_cast<double>(__ldg(gradients + row)) - g_mean;
    lx2 += dx * dx;
    lxg += dx * dg;
  }
  s_a[tid] = lx2;
  s_b[tid] = lxg;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_a[tid] += s_a[tid + off];
      s_b[tid] += s_b[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_means[s_idx] = mx;
    const double vx = s_a[0] * inv_n;
    const double cov = s_b[0] * inv_n;
    if (vx > 0.0 && isfinite(vx) && isfinite(cov)) {
      out_scores[s_idx] = fabs(cov) / sqrt(vx);
    } else {
      out_scores[s_idx] = -1.0;
    }
  }
}

// GPU MHLD Step 3a: atomic-free, tiled, register-accumulated, bit-deterministic centered
// sufficient-statistics kernel over K <= 32 selected features.
// Per-block flat layout (flat_len = 4 + 5 * K + M, where M = K * (K + 1) / 2 <= 528):
//   [0 .. 3]                 = strata_counts[4]
//   [4 .. 4 + 4*K - 1]       = strata_dx_sums[4 * K]
//   [4 + 4*K .. 4 + 5*K - 1] = sum_dg_dx[K]
//   [4 + 5*K .. flat_len - 1]= upper-triangle sum_dx_dx[M]
constexpr int kMhldTileRows = 64;
constexpr int kMhldMaxPairs = (ObliqueMHLD::kMaxMhldFeatures * (ObliqueMHLD::kMaxMhldFeatures + 1)) / 2;

template <bool CONST_HESS>
__global__ void ObMhldNodeStatsKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t leaf_cnt,
    const double g_mean,
    const double r_mean,
    const double r_std,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const ObliqueColDesc* __restrict__ cols,
    const int32_t* __restrict__ sel_slots,
    const double* __restrict__ sel_means,
    const int K,
    double* __restrict__ out_block_flat) {
  const int tid = static_cast<int>(threadIdx.x);
  const int M = (K * (K + 1)) / 2;
  const int flat_len = 4 + 5 * K + M;

  // Stride-33 padding eliminates shared-memory bank conflicts across rows.
  __shared__ double s_x[kMhldTileRows][ObliqueMHLD::kMaxMhldFeatures + 1];
  __shared__ double s_dg[kMhldTileRows];
  __shared__ int32_t s_st[kMhldTileRows];
  __shared__ int16_t s_pair_a[kMhldMaxPairs];
  __shared__ int16_t s_pair_b[kMhldMaxPairs];

  if (tid == 0) {
    int p = 0;
    for (int a = 0; a < K; ++a) {
      for (int b = a; b < K; ++b) {
        s_pair_a[p] = static_cast<int16_t>(a);
        s_pair_b[p] = static_cast<int16_t>(b);
        ++p;
      }
    }
  }
  __syncthreads();

  // Each thread owns up to 3 upper-triangle covariance entries (ceil(528 / 256) == 3)
  // in private registers — zero shared-memory or global-memory atomics!
  int a_reg[3];
  int b_reg[3];
  double acc_cov[3] = {0.0, 0.0, 0.0};
  for (int u = 0; u < 3; ++u) {
    const int p = tid + u * kObBlockSize;
    if (p < M) {
      a_reg[u] = static_cast<int>(s_pair_a[p]);
      b_reg[u] = static_cast<int>(s_pair_b[p]);
    } else {
      a_reg[u] = -1;
      b_reg[u] = -1;
    }
  }
  double acc_scnt = 0.0;
  double acc_smean = 0.0;
  double acc_gx = 0.0;
  const int sm_c = (tid < 4 * K) ? (tid / K) : -1;
  const int sm_j = (tid < 4 * K) ? (tid % K) : -1;

  // Contiguous row slice per block so order is deterministic and cache-friendly.
  const int64_t n_tot = static_cast<int64_t>(leaf_cnt);
  const int64_t blk_beg = (n_tot * static_cast<int64_t>(blockIdx.x)) / static_cast<int64_t>(gridDim.x);
  const int64_t blk_end = (n_tot * static_cast<int64_t>(blockIdx.x + 1)) / static_cast<int64_t>(gridDim.x);

  for (int64_t tile_base = blk_beg; tile_base < blk_end; tile_base += kMhldTileRows) {
    const int tile_n = static_cast<int>(
        (blk_end - tile_base < kMhldTileRows) ? (blk_end - tile_base) : kMhldTileRows);

    // Phase 1: cooperatively load tile_n centered rows, dg, and stratum into shared memory.
    if (tid < tile_n) {
      const data_size_t row = __ldg(leaf_indices + tile_base + tid);
      const double g = static_cast<double>(__ldg(gradients + row));
      const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
      s_dg[tid] = g - g_mean;
      s_st[tid] = ObAssignMhldStratum(ObClippedPseudoResidual(g, h), r_mean, r_std);
    }
    const int total_elems = tile_n * K;
    for (int elem = tid; elem < total_elems; elem += kObBlockSize) {
      const int t = elem / K;
      const int j = elem % K;
      const data_size_t row = __ldg(leaf_indices + tile_base + t);
      s_x[t][j] = ObLoadNormVal(cols[sel_slots[j]], row) - sel_means[j];
    }
    __syncthreads();

    // Phase 2: pure register accumulation in deterministic row order (zero atomics).
    for (int u = 0; u < 3; ++u) {
      const int a = a_reg[u];
      if (a >= 0) {
        const int b = b_reg[u];
        double s = 0.0;
        for (int t = 0; t < tile_n; ++t) {
          s += s_x[t][a] * s_x[t][b];
        }
        acc_cov[u] += s;
      }
    }
    if (tid < ObliqueMHLD::kNumMhldStrata) {
      double s = 0.0;
      for (int t = 0; t < tile_n; ++t) {
        if (s_st[t] == tid) s += 1.0;
      }
      acc_scnt += s;
    }
    if (sm_c >= 0) {
      double s = 0.0;
      for (int t = 0; t < tile_n; ++t) {
        if (s_st[t] == sm_c) s += s_x[t][sm_j];
      }
      acc_smean += s;
    }
    if (tid < K) {
      double s = 0.0;
      for (int t = 0; t < tile_n; ++t) {
        s += s_dg[t] * s_x[t][tid];
      }
      acc_gx += s;
    }
    __syncthreads();
  }

  double* dst = out_block_flat + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(flat_len);
  if (tid < ObliqueMHLD::kNumMhldStrata) dst[tid] = acc_scnt;
  if (sm_c >= 0) dst[4 + tid] = acc_smean;
  if (tid < K) dst[4 + 4 * K + tid] = acc_gx;
  for (int u = 0; u < 3; ++u) {
    const int p = tid + u * kObBlockSize;
    if (p < M) dst[4 + 5 * K + p] = acc_cov[u];
  }
}

// GPU MHLD Step 3b: deterministic ordered reduction across block partial sums (1 block).
__global__ void ObMhldReduceBlocksKernel(
    const double* __restrict__ block_flat,
    const int num_blocks,
    const int flat_len,
    double* __restrict__ out_flat) {
  for (int idx = static_cast<int>(threadIdx.x); idx < flat_len; idx += kObBlockSize) {
    double sum = 0.0;
    for (int b = 0; b < num_blocks; ++b) {
      sum += block_flat[static_cast<size_t>(b) * static_cast<size_t>(flat_len) + static_cast<size_t>(idx)];
    }
    out_flat[idx] = sum;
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
    double* __restrict__ block_child_stats,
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
      z = ObFmaFreeMac(z, term_weight[t], ObLoadRawVal(cols[term_col[t]], row));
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
    const size_t base = static_cast<size_t>(blockIdx.x) * 4u;
    block_child_stats[base + 0] = s_lg[0];
    block_child_stats[base + 1] = s_lh[0];
    block_child_stats[base + 2] = s_rg[0];
    block_child_stats[base + 3] = s_rh[0];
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

#ifdef USE_NCCL
// ---- Data-parallel NCCL split-search & MHLD kernels for sparse oblique ----

__global__ void ObNCCLProjMinMaxKernel(
    const data_size_t* __restrict__ all_indices,
    const ObliqueLeafJob* __restrict__ leaf_jobs,
    const ObliqueColDesc* __restrict__ cols,
    const ObliqueProjSpec* __restrict__ projs,
    const int32_t* __restrict__ term_col,
    const double* __restrict__ term_weight,
    double* __restrict__ out_zmin,
    double* __restrict__ out_zmax,
    int32_t* __restrict__ out_nonfin) {
  const int p_idx = static_cast<int>(blockIdx.x);
  const ObliqueProjSpec spec = projs[p_idx];
  const ObliqueLeafJob job = leaf_jobs[spec.leaf_job_idx];
  const data_size_t* leaf_indices = all_indices + job.begin;
  const data_size_t leaf_cnt = job.count;
  __shared__ double s_min[kObBlockSize];
  __shared__ double s_max[kObBlockSize];
  __shared__ int32_t s_nf[kObBlockSize];
  double local_min = CUDART_INF;
  double local_max = -CUDART_INF;
  int32_t local_nf = 0;
  for (data_size_t i = threadIdx.x; i < leaf_cnt; i += blockDim.x) {
    const data_size_t row = __ldg(leaf_indices + i);
    double z = 0.0;
    for (int t = spec.term_begin; t < spec.term_end; ++t) {
      z = ObFmaFreeMac(z, __ldg(term_weight + t), ObLoadRawVal(cols[__ldg(term_col + t)], row));
    }
    if (!isfinite(z)) {
      local_nf = 1;
    } else {
      if (z < local_min) local_min = z;
      if (z > local_max) local_max = z;
    }
  }
  s_min[threadIdx.x] = local_min;
  s_max[threadIdx.x] = local_max;
  s_nf[threadIdx.x] = local_nf;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      if (s_min[threadIdx.x + off] < s_min[threadIdx.x]) s_min[threadIdx.x] = s_min[threadIdx.x + off];
      if (s_max[threadIdx.x + off] > s_max[threadIdx.x]) s_max[threadIdx.x] = s_max[threadIdx.x + off];
      s_nf[threadIdx.x] |= s_nf[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out_zmin[p_idx] = s_min[0];
    out_zmax[p_idx] = s_max[0];
    out_nonfin[p_idx] = s_nf[0];
  }
}

template <bool CONST_HESS, bool DET_FIXED>
__global__ void ObNCCLProjBuildHistKernel(
    const data_size_t* __restrict__ all_indices,
    const ObliqueLeafJob* __restrict__ leaf_jobs,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const ObliqueColDesc* __restrict__ cols,
    const ObliqueProjSpec* __restrict__ projs,
    const int32_t* __restrict__ term_col,
    const double* __restrict__ term_weight,
    const double* __restrict__ global_zmin,
    const double* __restrict__ global_zmax,
    const int32_t* __restrict__ global_nonfin,
    const int exp_g,
    const int exp_h,
    const bool g_nonzero,
    const bool h_nonzero,
    double* __restrict__ out_gh,
    int64_t* __restrict__ out_igh,
    int32_t* __restrict__ out_c,
    double* __restrict__ out_bmin,
    double* __restrict__ out_bmax) {
  const int p_idx = static_cast<int>(blockIdx.x);
  const ObliqueProjSpec spec = projs[p_idx];
  const ObliqueLeafJob job = leaf_jobs[spec.leaf_job_idx];
  const data_size_t* leaf_indices = all_indices + job.begin;
  const data_size_t leaf_cnt = job.count;
  using CudaU64 = unsigned long long;  // NOLINT(runtime/int)
  __shared__ double s_g[kObHistBins];
  __shared__ double s_h[kObHistBins];
  __shared__ CudaU64 s_ig[kObHistBins];
  __shared__ CudaU64 s_ih[kObHistBins];
  __shared__ int32_t s_c[kObHistBins];
  __shared__ CudaU64 s_bin_max_u64[kObHistBins];
  __shared__ CudaU64 s_bin_min_u64[kObHistBins];

  if (threadIdx.x < kObHistBins) {
    if constexpr (DET_FIXED) {
      s_ig[threadIdx.x] = 0ULL;
      s_ih[threadIdx.x] = 0ULL;
    } else {
      s_g[threadIdx.x] = 0.0;
      s_h[threadIdx.x] = 0.0;
    }
    s_c[threadIdx.x] = 0;
    s_bin_max_u64[threadIdx.x] = 0ULL;
    s_bin_min_u64[threadIdx.x] = 0xffffffffffffffffULL;
  }
  __syncthreads();

  const double z_min = global_zmin[p_idx];
  const double z_max = global_zmax[p_idx];
  const double span = z_max - z_min;
  const double inv_span = (span > 0.0) ? (static_cast<double>(kObHistBins - 1) / span) : 0.0;
  const bool valid_proj = (global_nonfin[p_idx] == 0 && isfinite(span) && span > 0.0 && isfinite(inv_span));

  if (valid_proj) {
    for (data_size_t i = threadIdx.x; i < leaf_cnt; i += blockDim.x) {
      const data_size_t row = __ldg(leaf_indices + i);
      double z = 0.0;
      for (int t = spec.term_begin; t < spec.term_end; ++t) {
        z = ObFmaFreeMac(z, __ldg(term_weight + t), ObLoadRawVal(cols[__ldg(term_col + t)], row));
      }
      int b = static_cast<int>((z - z_min) * inv_span);
      if (b < 0) b = 0;
      if (b >= kObHistBins) b = kObHistBins - 1;
      const double g = static_cast<double>(__ldg(gradients + row));
      const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
      if constexpr (DET_FIXED) {
        static_assert(sizeof(CudaU64) == sizeof(int64_t), "64-bit ULL required");
        if (g_nonzero) {
          const int64_t ig = static_cast<int64_t>(llrint(ldexp(g, exp_g)));
          atomicAdd(&s_ig[b], static_cast<CudaU64>(ig));
        }
        if (!CONST_HESS && h_nonzero) {
          const int64_t ih = static_cast<int64_t>(llrint(ldexp(h, exp_h)));
          atomicAdd(&s_ih[b], static_cast<CudaU64>(ih));
        }
      } else {
        atomicAdd(&s_g[b], g);
        atomicAdd(&s_h[b], h);
      }
      atomicAdd(&s_c[b], 1);
      const CudaU64 zu = static_cast<CudaU64>(ObDoubleToOrderedU64(z));
      atomicMax(&s_bin_max_u64[b], zu);
      atomicMin(&s_bin_min_u64[b], zu);
    }
  }
  __syncthreads();

  if (threadIdx.x < kObHistBins) {
    const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(kObHistBins) + static_cast<size_t>(threadIdx.x);
    if constexpr (DET_FIXED) {
      out_igh[2 * base] = static_cast<int64_t>(s_ig[threadIdx.x]);
      out_igh[2 * base + 1] = CONST_HESS ? static_cast<int64_t>(s_c[threadIdx.x])
                                         : static_cast<int64_t>(s_ih[threadIdx.x]);
    } else {
      out_gh[2 * base] = s_g[threadIdx.x];
      out_gh[2 * base + 1] = s_h[threadIdx.x];
    }
    out_c[base] = s_c[threadIdx.x];
    if (s_c[threadIdx.x] > 0) {
      out_bmin[base] = ObOrderedU64ToDouble(static_cast<uint64_t>(s_bin_min_u64[threadIdx.x]));
      out_bmax[base] = ObOrderedU64ToDouble(static_cast<uint64_t>(s_bin_max_u64[threadIdx.x]));
    } else {
      out_bmin[base] = CUDART_INF;
      out_bmax[base] = -CUDART_INF;
    }
  }
}

template <bool DET_FIXED>
__global__ void ObNCCLProjScanHistKernel(
    const ObliqueLeafJob* __restrict__ leaf_jobs,
    const ObliqueProjSpec* __restrict__ projs,
    const double* __restrict__ global_zmin,
    const double* __restrict__ global_zmax,
    const int32_t* __restrict__ global_nonfin,
    const double* __restrict__ hist_gh,
    const int64_t* __restrict__ hist_igh,
    const double inv_scale_g,
    const double inv_scale_h,
    const int32_t* __restrict__ hist_c,
    const double* __restrict__ hist_bmin,
    const double* __restrict__ hist_bmax,
    const int32_t min_data_in_leaf,
    const double min_sum_hess,
    const double lambda_l1,
    const double lambda_l2,
    const double max_delta,
    const double path_smooth,
    const double min_gain_to_split,
    ObliqueProjBest* __restrict__ out_best) {
  const int p_idx = static_cast<int>(blockIdx.x);
  if (threadIdx.x != 0) return;
  const double span = global_zmax[p_idx] - global_zmin[p_idx];
  const double inv_span = (span > 0.0) ? (static_cast<double>(kObHistBins - 1) / span) : 0.0;
  if (global_nonfin[p_idx] != 0 || !isfinite(span) || !(span > 0.0) || !isfinite(inv_span)) {
    out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
    return;
  }
  const ObliqueProjSpec spec = projs[p_idx];
  const ObliqueLeafJob job = leaf_jobs[spec.leaf_job_idx];
  const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(kObHistBins);
  int64_t tot_ig = 0LL, tot_ih = 0LL;
  if constexpr (DET_FIXED) {
    for (int b = 0; b < kObHistBins; ++b) {
      tot_ig += hist_igh[2 * (base + b)];
      tot_ih += hist_igh[2 * (base + b) + 1];
    }
  }
  double lg = 0.0, lh = 0.0;
  int64_t lig = 0LL, lih = 0LL;
  int32_t lc = 0;
  double best_gain = kMinScore;
  int best_b = -1;
  double best_lg = 0.0, best_lh = 0.0;
  int32_t best_lc = 0;
  for (int b = 0; b < kObHistBins - 1; ++b) {
    lc += hist_c[base + b];
    const int32_t rc = job.count - lc;
    double rg = 0.0, rh = 0.0;
    if constexpr (DET_FIXED) {
      lig += hist_igh[2 * (base + b)];
      lih += hist_igh[2 * (base + b) + 1];
      lg = static_cast<double>(lig) * inv_scale_g;
      lh = static_cast<double>(lih) * inv_scale_h;
      rg = static_cast<double>(tot_ig - lig) * inv_scale_g;
      rh = static_cast<double>(tot_ih - lih) * inv_scale_h;
    } else {
      lg += hist_gh[2 * (base + b)];
      lh += hist_gh[2 * (base + b) + 1];
      rg = job.parent_g - lg;
      rh = job.parent_h - lh;
    }
    if (lc < min_data_in_leaf || rc < min_data_in_leaf ||
        lh < min_sum_hess || rh < min_sum_hess) {
      continue;
    }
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
    double left_max = -CUDART_INF;
    for (int b = 0; b <= best_b; ++b) {
      if (hist_c[base + b] > 0 && hist_bmax[base + b] > left_max) {
        left_max = hist_bmax[base + b];
      }
    }
    double right_min = CUDART_INF;
    for (int b = best_b + 1; b < kObHistBins; ++b) {
      if (hist_c[base + b] > 0 && hist_bmin[base + b] < right_min) {
        right_min = hist_bmin[base + b];
      }
    }
    double thr = 0.5 * left_max + 0.5 * right_min;
    if (!isfinite(thr) || !(thr >= left_max && thr < right_min)) {
      thr = left_max;
    }
    out_best[p_idx] = ObliqueProjBest{best_gain, thr, best_lg, best_lh, best_lc, 1};
  } else {
    out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
  }
}

template <bool CONST_HESS>
__global__ void ObNCCLProjectPadExactKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t local_cnt,
    const data_size_t pad_cnt,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    const ObliqueColDesc* __restrict__ cols,
    const ObliqueProjSpec* __restrict__ projs,
    const int32_t* __restrict__ term_col,
    const double* __restrict__ term_weight,
    double* __restrict__ out_z,
    double* __restrict__ out_g,
    double* __restrict__ out_h,
    int32_t* __restrict__ out_nonfinite) {
  const int p_idx = static_cast<int>(blockIdx.y);
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= pad_cnt) return;
  const size_t dst = static_cast<size_t>(p_idx) * static_cast<size_t>(pad_cnt) + static_cast<size_t>(i);
  if (i >= local_cnt) {
    out_z[dst] = CUDART_INF;
    out_g[dst] = 0.0;
    out_h[dst] = 0.0;
    return;
  }
  const ObliqueProjSpec spec = projs[p_idx];
  const data_size_t row = __ldg(leaf_indices + i);
  double z = 0.0;
  for (int t = spec.term_begin; t < spec.term_end; ++t) {
    z = ObFmaFreeMac(z, __ldg(term_weight + t), ObLoadRawVal(cols[__ldg(term_col + t)], row));
  }
  if (!isfinite(z)) {
    atomicExch(&out_nonfinite[p_idx], 1);
    out_z[dst] = 0.0;
  } else {
    out_z[dst] = z;
  }
  out_g[dst] = static_cast<double>(__ldg(gradients + row));
  out_h[dst] = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
}

__global__ void ObNCCLTransposeGatheredExactKernel(
    const double* __restrict__ gather_z,
    const double* __restrict__ gather_g,
    const double* __restrict__ gather_h,
    const int cp,
    const int num_ranks,
    const data_size_t pad_cnt,
    double* __restrict__ out_z,
    double* __restrict__ out_g,
    double* __restrict__ out_h,
    data_size_t* __restrict__ out_idx) {
  const int p_idx = static_cast<int>(blockIdx.y);
  const data_size_t stride_p = static_cast<data_size_t>(num_ranks) * pad_cnt;
  const data_size_t j = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= stride_p) return;
  const int r = static_cast<int>(j / pad_cnt);
  const data_size_t i = j - static_cast<data_size_t>(r) * pad_cnt;
  const size_t src = (static_cast<size_t>(r) * static_cast<size_t>(cp) + static_cast<size_t>(p_idx)) *
                     static_cast<size_t>(pad_cnt) + static_cast<size_t>(i);
  const size_t dst = static_cast<size_t>(p_idx) * static_cast<size_t>(stride_p) + static_cast<size_t>(j);
  out_z[dst] = gather_z[src];
  out_g[dst] = gather_g[src];
  out_h[dst] = gather_h[src];
  out_idx[dst] = j;
}

__global__ void ObNCCLScanSortedExactKernel(
    const data_size_t global_cnt,
    const data_size_t seg_len,
    const double parent_g,
    const double parent_h,
    const double parent_out,
    const double parent_gain,
    const double* __restrict__ sorted_z,
    const data_size_t* __restrict__ sorted_idx,
    const double* __restrict__ trans_g,
    const double* __restrict__ trans_h,
    const int32_t* __restrict__ nonfinite,
    const int32_t min_data_in_leaf,
    const double min_sum_hess,
    const double lambda_l1,
    const double lambda_l2,
    const double max_delta,
    const double path_smooth,
    const double min_gain_to_split,
    ObliqueProjBest* __restrict__ out_best) {
  const int p_idx = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (nonfinite[p_idx] != 0) {
    if (tid == 0) out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
    return;
  }
  __shared__ double s_g[kObBlockSize];
  __shared__ double s_h[kObBlockSize];
  __shared__ double s_best_gain[kObBlockSize];
  __shared__ double s_best_thr[kObBlockSize];
  __shared__ double s_best_lg[kObBlockSize];
  __shared__ double s_best_lh[kObBlockSize];
  __shared__ int32_t s_best_idx[kObBlockSize];

  const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(seg_len);
  double run_g = 0.0;
  double run_h = 0.0;
  double best_gain = kMinScore;
  double best_thr = 0.0;
  double best_lg = 0.0;
  double best_lh = 0.0;
  int32_t best_idx = static_cast<int32_t>(global_cnt);

  for (data_size_t tile = 0; tile < global_cnt; tile += kObBlockSize) {
    const data_size_t i = tile + tid;
    double gi = 0.0;
    double hi = 0.0;
    if (i < global_cnt) {
      const data_size_t src_j = sorted_idx[base + i];
      gi = trans_g[base + src_j];
      hi = trans_h[base + src_j];
    }
    s_g[tid] = gi;
    s_h[tid] = hi;
    __syncthreads();
    for (int off = 1; off < kObBlockSize; off <<= 1) {
      const double ag = (tid >= off) ? s_g[tid - off] : 0.0;
      const double ah = (tid >= off) ? s_h[tid - off] : 0.0;
      __syncthreads();
      s_g[tid] += ag;
      s_h[tid] += ah;
      __syncthreads();
    }
    if (i + 1 < global_cnt) {
      const double zi = sorted_z[base + i];
      const double znext = sorted_z[base + i + 1];
      if (zi != znext) {
        const int32_t lc = static_cast<int32_t>(i + 1);
        const int32_t rc = static_cast<int32_t>(global_cnt - lc);
        const double lg = run_g + s_g[tid];
        const double lh = run_h + s_h[tid];
        const double rh = parent_h - lh;
        if (lc >= min_data_in_leaf && rc >= min_data_in_leaf &&
            lh >= min_sum_hess && rh >= min_sum_hess) {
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
            best_idx = static_cast<int32_t>(i);
          }
        }
      }
    }
    run_g += s_g[kObBlockSize - 1];
    run_h += s_h[kObBlockSize - 1];
    __syncthreads();
  }
  s_best_gain[tid] = best_gain;
  s_best_thr[tid] = best_thr;
  s_best_lg[tid] = best_lg;
  s_best_lh[tid] = best_lh;
  s_best_idx[tid] = best_idx;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      const double og = s_best_gain[tid + off];
      const int32_t oi = s_best_idx[tid + off];
      if (og > s_best_gain[tid] || (og == s_best_gain[tid] && oi < s_best_idx[tid])) {
        s_best_gain[tid] = og;
        s_best_thr[tid] = s_best_thr[tid + off];
        s_best_lg[tid] = s_best_lg[tid + off];
        s_best_lh[tid] = s_best_lh[tid + off];
        s_best_idx[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (s_best_gain[0] > kMinScore) {
      out_best[p_idx] = ObliqueProjBest{
          s_best_gain[0], s_best_thr[0], s_best_lg[0], s_best_lh[0], s_best_idx[0] + 1, 1};
    } else {
      out_best[p_idx] = ObliqueProjBest{kMinScore, 0.0, 0.0, 0.0, 0, 0};
    }
  }
}

template <bool CONST_HESS>
__global__ void ObNCCLMhldResidualSumKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t leaf_cnt,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    double* __restrict__ out_sum) {
  __shared__ double s_buf[kObBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  double lr = 0.0;
  for (data_size_t i = tid; i < leaf_cnt; i += kObBlockSize) {
    const data_size_t row = __ldg(leaf_indices + i);
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    lr += ObClippedPseudoResidual(g, h);
  }
  s_buf[tid] = lr;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) s_buf[tid] += s_buf[tid + off];
    __syncthreads();
  }
  if (tid == 0) out_sum[0] = s_buf[0];
}

template <bool CONST_HESS>
__global__ void ObNCCLMhldResidualVarKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t leaf_cnt,
    const double r_mean,
    const score_t* __restrict__ gradients,
    const score_t* __restrict__ hessians,
    double* __restrict__ out_sum_dr2) {
  __shared__ double s_buf[kObBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  double ldr2 = 0.0;
  for (data_size_t i = tid; i < leaf_cnt; i += kObBlockSize) {
    const data_size_t row = __ldg(leaf_indices + i);
    const double g = static_cast<double>(__ldg(gradients + row));
    const double h = CONST_HESS ? 1.0 : static_cast<double>(__ldg(hessians + row));
    const double dr = ObClippedPseudoResidual(g, h) - r_mean;
    ldr2 += dr * dr;
  }
  s_buf[tid] = ldr2;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) s_buf[tid] += s_buf[tid + off];
    __syncthreads();
  }
  if (tid == 0) out_sum_dr2[0] = s_buf[0];
}

__global__ void ObNCCLMhldFeatureSumKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t leaf_cnt,
    const ObliqueColDesc* __restrict__ cols,
    const int32_t* __restrict__ active_slots,
    double* __restrict__ out_sum_x) {
  const int s_idx = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const ObliqueColDesc cd = cols[active_slots[s_idx]];
  __shared__ double s_a[kObBlockSize];
  double lx = 0.0;
  for (data_size_t i = tid; i < leaf_cnt; i += kObBlockSize) {
    lx += ObLoadNormVal(cd, __ldg(leaf_indices + i));
  }
  s_a[tid] = lx;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) s_a[tid] += s_a[tid + off];
    __syncthreads();
  }
  if (tid == 0) out_sum_x[s_idx] = s_a[0];
}

__global__ void ObNCCLMhldFeatureCovKernel(
    const data_size_t* __restrict__ leaf_indices,
    const data_size_t leaf_cnt,
    const double g_mean,
    const score_t* __restrict__ gradients,
    const ObliqueColDesc* __restrict__ cols,
    const int32_t* __restrict__ active_slots,
    const double* __restrict__ global_means,
    double* __restrict__ out_sums_2p) {
  const int s_idx = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const ObliqueColDesc cd = cols[active_slots[s_idx]];
  const double mx = global_means[s_idx];
  __shared__ double s_a[kObBlockSize];
  __shared__ double s_b[kObBlockSize];
  double lx2 = 0.0, lxg = 0.0;
  for (data_size_t i = tid; i < leaf_cnt; i += kObBlockSize) {
    const data_size_t row = __ldg(leaf_indices + i);
    const double dx = ObLoadNormVal(cd, row) - mx;
    const double dg = static_cast<double>(__ldg(gradients + row)) - g_mean;
    lx2 += dx * dx;
    lxg += dx * dg;
  }
  s_a[tid] = lx2;
  s_b[tid] = lxg;
  __syncthreads();
  for (int off = kObBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_a[tid] += s_a[tid + off];
      s_b[tid] += s_b[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_sums_2p[2 * s_idx] = s_a[0];
    out_sums_2p[2 * s_idx + 1] = s_b[0];
  }
}
#endif  // USE_NCCL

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
    cudaStream_t stream,
    FeatureParallelMergeState* fp_merge_state,
    const int fp_rank,
    const int fp_num_ranks
#ifdef USE_NCCL
    , ncclComm_t nccl_comm
#endif
    ) {
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(config);
  CHECK_NOTNULL(col_sampler);
  CHECK_NOTNULL(tree);
  if (!train_data->has_raw() || cuda_raw_data == nullptr) {
    Log::Fatal("split_axis=sparse_oblique requires raw numerical feature values on GPU; "
               "construct the Dataset with split_axis=sparse_oblique.");
  }

  const data_size_t num_data = train_data->num_data();
  const int num_features = train_data->num_features();
  const int max_leaves = std::max(1, config->num_leaves);
  const int max_depth = (config->max_depth > 0) ? config->max_depth : max_leaves;
  const double l1 = config->lambda_l1;
  const double l2 = config->lambda_l2;
  const double max_delta = config->max_delta_step;
  const double ps = config->path_smooth;

#ifdef USE_NCCL
  const bool use_nccl = (nccl_comm != nullptr);
#else
  const bool use_nccl = false;
#endif
  if (!use_nccl && num_used_data <= 0) {
    tree->SetLeafOutput(0, 0.0);
    tree->SyncLeafOutputFromHostToCUDA(stream);
    return;
  }

  // Ensure scratch buffers have sufficient capacity.
  const size_t n_u = static_cast<size_t>(std::max<data_size_t>(1, num_used_data));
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
  if (d_block_gh_stats_.Size() < static_cast<size_t>(max_blocks) * 4u) {
    d_block_gh_stats_.ResizeDiscard(static_cast<size_t>(max_blocks) * 4u);
  }
  if (d_block_nonfin_.Size() < static_cast<size_t>(max_blocks)) {
    d_block_nonfin_.ResizeDiscard(static_cast<size_t>(max_blocks));
  }
  if (d_child_stats_.Size() < 4) d_child_stats_.Resize(4);
  if (d_child_counts_.Size() < 2) d_child_counts_.Resize(2);
  if (d_root_absmax_.Size() < 2) d_root_absmax_.Resize(2);
  if (d_root_nonfin_.Size() < 1) d_root_nonfin_.Resize(1);

  // Initialize d_indices_ and root gradient/hessian sums deterministically (zero FP atomics).
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_stats_.RawData(), 0, 4 * sizeof(double), stream));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_counts_.RawData(), 0, 2 * sizeof(int32_t), stream));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_root_absmax_.RawData(), 0, 2 * sizeof(double), stream));
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_root_nonfin_.RawData(), 0, sizeof(int32_t), stream));
  if (num_used_data > 0) {
    const int init_blocks = std::min<int>(max_blocks, 256);
    if (used_indices != nullptr) {
      if (is_constant_hessian) {
        ObInitIndicesAndRootKernel<true, true><<<init_blocks, kObBlockSize, 0, stream>>>(
            num_used_data, used_indices, gradients, hessians,
            d_indices_.RawData(), d_block_gh_stats_.RawData(), d_block_nonfin_.RawData(),
            d_child_counts_.RawData());
      } else {
        ObInitIndicesAndRootKernel<true, false><<<init_blocks, kObBlockSize, 0, stream>>>(
            num_used_data, used_indices, gradients, hessians,
            d_indices_.RawData(), d_block_gh_stats_.RawData(), d_block_nonfin_.RawData(),
            d_child_counts_.RawData());
      }
    } else {
      if (is_constant_hessian) {
        ObInitIndicesAndRootKernel<false, true><<<init_blocks, kObBlockSize, 0, stream>>>(
            num_used_data, nullptr, gradients, hessians,
            d_indices_.RawData(), d_block_gh_stats_.RawData(), d_block_nonfin_.RawData(),
            d_child_counts_.RawData());
      } else {
        ObInitIndicesAndRootKernel<false, false><<<init_blocks, kObBlockSize, 0, stream>>>(
            num_used_data, nullptr, gradients, hessians,
            d_indices_.RawData(), d_block_gh_stats_.RawData(), d_block_nonfin_.RawData(),
            d_child_counts_.RawData());
      }
    }
    ObReduceRootBlocksKernel<<<1, kObBlockSize, 0, stream>>>(
        init_blocks, d_block_gh_stats_.RawDataReadOnly(), d_block_nonfin_.RawDataReadOnly(),
        d_child_stats_.RawData(), d_root_absmax_.RawData(), d_root_nonfin_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  const bool want_det_fixed_hist =
      FalcataPlan::Get().nonquant_deterministic &&
      config->sparse_oblique_split_mode != std::string("exact");

#ifdef USE_NCCL
  if (nccl_comm != nullptr) {
    NCCLGroupStart();
    NCCLAllReduce<double>(d_child_stats_.RawDataReadOnly(), d_child_stats_.RawData(),
                          2, ncclFloat64, ncclSum, nccl_comm, stream);
    if (want_det_fixed_hist) {
      NCCLAllReduce<double>(d_root_absmax_.RawDataReadOnly(), d_root_absmax_.RawData(),
                            2, ncclFloat64, ncclMax, nccl_comm, stream);
      NCCLAllReduce<int32_t>(d_root_nonfin_.RawDataReadOnly(), d_root_nonfin_.RawData(),
                             1, ncclInt32, ncclMax, nccl_comm, stream);
    }
    NCCLAllReduce<int32_t>(d_child_counts_.RawDataReadOnly(), d_child_counts_.RawData(),
                           1, ncclInt32, ncclSum, nccl_comm, stream);
    NCCLGroupEnd();
  }
#endif

  double root_gh[2] = {0.0, 0.0};
  double root_absmax[2] = {0.0, 0.0};
  int32_t root_nonfin = 0;
  int32_t global_root_c = 0;
  CopyFromCUDADeviceToHostAsync<double>(root_gh, d_child_stats_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
  if (want_det_fixed_hist) {
    CopyFromCUDADeviceToHostAsync<double>(root_absmax, d_root_absmax_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<int32_t>(&root_nonfin, d_root_nonfin_.RawDataReadOnly(), 1, stream, __FILE__, __LINE__);
  }
  CopyFromCUDADeviceToHostAsync<int32_t>(&global_root_c, d_child_counts_.RawDataReadOnly(), 1, stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  if (global_root_c <= 0) {
    tree->SetLeafOutput(0, 0.0);
    tree->SyncLeafOutputFromHostToCUDA(stream);
    return;
  }
  if (want_det_fixed_hist && root_nonfin != 0) {
    Log::Warning("CUDA sparse_oblique encountered non-finite gradients/hessians under "
                 "nonquant_deterministic; falling back to FP64 histogram accumulation.");
  }
  const bool det_fixed_hist = (want_det_fixed_hist && root_nonfin == 0);
  const bool det_g_nonzero = (root_absmax[0] > 0.0);
  const bool det_h_nonzero = (!is_constant_hessian && root_absmax[1] > 0.0);
  const int det_exp_g = (det_fixed_hist && det_g_nonzero)
                            ? ObComputeFixedExp(root_absmax[0], static_cast<int64_t>(global_root_c))
                            : 0;
  const int det_exp_h = (det_fixed_hist && det_h_nonzero)
                            ? ObComputeFixedExp(root_absmax[1], static_cast<int64_t>(global_root_c))
                            : 0;
  const double det_inv_scale_g = (det_fixed_hist && det_g_nonzero) ? std::ldexp(1.0, -det_exp_g) : 0.0;
  const double det_inv_scale_h =
      is_constant_hessian ? 1.0 : ((det_fixed_hist && det_h_nonzero) ? std::ldexp(1.0, -det_exp_h) : 0.0);

  // Build active numerical column descriptors for this tree (honoring feature_fraction).
  // Under NCCL, synchronize global min/max/mean/var across ranks so every rank sees the exact
  // same active column list, normalization center/scale, and imputation constants as single-GPU.
  const std::vector<int8_t>& is_feat_used = col_sampler->is_feature_used_bytree();
  std::vector<int> cand_feats;
  std::vector<int> cand_num_cols;
  cand_feats.reserve(static_cast<size_t>(num_features));
  cand_num_cols.reserve(static_cast<size_t>(num_features));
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
    if (train_data->raw_index_double(f) == nullptr && train_data->raw_index(f) == nullptr) continue;
    cand_feats.push_back(f);
    cand_num_cols.push_back(num_col);
  }

  std::vector<ObliqueColDesc> h_cols;
  h_cols.reserve(cand_feats.size());
  const size_t n_cand = cand_feats.size();
  bool nccl_cols_done = false;
#ifdef USE_NCCL
  if (nccl_comm != nullptr && n_cand > 0) {
    nccl_cols_done = true;
    std::vector<double> c_min(n_cand, std::numeric_limits<double>::infinity());
    std::vector<double> c_max(n_cand, -std::numeric_limits<double>::infinity());
    std::vector<double> c_cnt(n_cand, 0.0);
    double local_inf_feat = std::numeric_limits<double>::infinity();
    for (size_t ci = 0; ci < n_cand; ++ci) {
      const int f = cand_feats[ci];
      const double* raw_d = train_data->raw_index_double(f);
      const float* raw_f = train_data->raw_index(f);
      double vmin = std::numeric_limits<double>::infinity();
      double vmax = -std::numeric_limits<double>::infinity();
      int64_t fcnt = 0;
      for (data_size_t i = 0; i < num_data; ++i) {
        const double v = (raw_d != nullptr) ? raw_d[i] : static_cast<double>(raw_f[i]);
        if (std::isinf(v)) {
          const double rf = static_cast<double>(train_data->RealFeatureIndex(f));
          if (rf < local_inf_feat) local_inf_feat = rf;
          continue;
        }
        if (std::isnan(v)) continue;
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
        ++fcnt;
      }
      c_min[ci] = vmin;
      c_max[ci] = vmax;
      c_cnt[ci] = static_cast<double>(fcnt);
    }
    if (d_nccl_col_stats_.Size() < 3 * n_cand + 1) d_nccl_col_stats_.ResizeDiscard(3 * n_cand + 1);
    CopyFromHostToCUDADeviceAsync<double>(d_nccl_col_stats_.RawData(), c_min.data(), n_cand, stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<double>(d_nccl_col_stats_.RawData() + n_cand, c_max.data(), n_cand, stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<double>(d_nccl_col_stats_.RawData() + 2 * n_cand, c_cnt.data(), n_cand, stream, __FILE__, __LINE__);
    CopyFromHostToCUDADeviceAsync<double>(d_nccl_col_stats_.RawData() + 3 * n_cand, &local_inf_feat, 1, stream, __FILE__, __LINE__);
    NCCLGroupStart();
    NCCLAllReduce<double>(d_nccl_col_stats_.RawDataReadOnly(), d_nccl_col_stats_.RawData(),
                          n_cand, ncclFloat64, ncclMin, nccl_comm, stream);
    NCCLAllReduce<double>(d_nccl_col_stats_.RawDataReadOnly() + n_cand, d_nccl_col_stats_.RawData() + n_cand,
                          n_cand, ncclFloat64, ncclMax, nccl_comm, stream);
    NCCLAllReduce<double>(d_nccl_col_stats_.RawDataReadOnly() + 2 * n_cand, d_nccl_col_stats_.RawData() + 2 * n_cand,
                          n_cand, ncclFloat64, ncclSum, nccl_comm, stream);
    NCCLAllReduce<double>(d_nccl_col_stats_.RawDataReadOnly() + 3 * n_cand, d_nccl_col_stats_.RawData() + 3 * n_cand,
                          1, ncclFloat64, ncclMin, nccl_comm, stream);
    NCCLGroupEnd();
    double global_inf_feat = std::numeric_limits<double>::infinity();
    CopyFromCUDADeviceToHostAsync<double>(c_min.data(), d_nccl_col_stats_.RawDataReadOnly(), n_cand, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<double>(c_max.data(), d_nccl_col_stats_.RawDataReadOnly() + n_cand, n_cand, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<double>(c_cnt.data(), d_nccl_col_stats_.RawDataReadOnly() + 2 * n_cand, n_cand, stream, __FILE__, __LINE__);
    CopyFromCUDADeviceToHostAsync<double>(&global_inf_feat, d_nccl_col_stats_.RawDataReadOnly() + 3 * n_cand, 1, stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
    if (std::isfinite(global_inf_feat)) {
      Log::Fatal("split_axis=sparse_oblique does not support infinite feature values "
                 "(found +/-inf in feature %d). Replace infinities or use split_axis=axis_aligned.",
                 static_cast<int>(global_inf_feat));
    }

    std::vector<double> c_ref(n_cand, 0.0);
    std::vector<double> c_sum(n_cand, 0.0);
    std::vector<double> c_mean(n_cand, 0.0);
    std::vector<double> c_m2(n_cand, 0.0);
    if (config->sparse_oblique_normalization == "standard_deviation") {
      for (size_t ci = 0; ci < n_cand; ++ci) {
        if (c_cnt[ci] > 1.0 && c_max[ci] > c_min[ci]) {
          c_ref[ci] = 0.5 * c_min[ci] + 0.5 * c_max[ci];
          const int f = cand_feats[ci];
          const double* raw_d = train_data->raw_index_double(f);
          const float* raw_f = train_data->raw_index(f);
          double s = 0.0;
          for (data_size_t i = 0; i < num_data; ++i) {
            const double v = (raw_d != nullptr) ? raw_d[i] : static_cast<double>(raw_f[i]);
            if (!std::isnan(v)) s += (v - c_ref[ci]);
          }
          c_sum[ci] = s;
        }
      }
      CopyFromHostToCUDADeviceAsync<double>(d_nccl_col_stats_.RawData(), c_sum.data(), n_cand, stream, __FILE__, __LINE__);
      NCCLAllReduce<double>(d_nccl_col_stats_.RawDataReadOnly(), d_nccl_col_stats_.RawData(),
                            n_cand, ncclFloat64, ncclSum, nccl_comm, stream);
      CopyFromCUDADeviceToHostAsync<double>(c_sum.data(), d_nccl_col_stats_.RawDataReadOnly(), n_cand, stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);
      for (size_t ci = 0; ci < n_cand; ++ci) {
        if (c_cnt[ci] > 1.0 && c_max[ci] > c_min[ci]) {
          c_mean[ci] = c_ref[ci] + c_sum[ci] / c_cnt[ci];
          const int f = cand_feats[ci];
          const double* raw_d = train_data->raw_index_double(f);
          const float* raw_f = train_data->raw_index(f);
          double m2 = 0.0;
          for (data_size_t i = 0; i < num_data; ++i) {
            const double v = (raw_d != nullptr) ? raw_d[i] : static_cast<double>(raw_f[i]);
            if (!std::isnan(v)) {
              const double d = v - c_mean[ci];
              m2 += d * d;
            }
          }
          c_m2[ci] = m2;
        }
      }
      CopyFromHostToCUDADeviceAsync<double>(d_nccl_col_stats_.RawData(), c_m2.data(), n_cand, stream, __FILE__, __LINE__);
      NCCLAllReduce<double>(d_nccl_col_stats_.RawDataReadOnly(), d_nccl_col_stats_.RawData(),
                            n_cand, ncclFloat64, ncclSum, nccl_comm, stream);
      CopyFromCUDADeviceToHostAsync<double>(c_m2.data(), d_nccl_col_stats_.RawDataReadOnly(), n_cand, stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);
    }
    for (size_t ci = 0; ci < n_cand; ++ci) {
      if (c_cnt[ci] <= 1.0 || !(c_max[ci] > c_min[ci])) continue;
      double center = 0.0;
      double scale = 1.0;
      if (config->sparse_oblique_normalization == "min_max") {
        center = c_min[ci];
        scale = std::max(c_max[ci] - c_min[ci], 1e-300);
      } else if (config->sparse_oblique_normalization == "standard_deviation") {
        const double var = std::max(0.0, c_m2[ci] / c_cnt[ci]);
        center = c_mean[ci];
        scale = std::max(std::sqrt(var), 1e-300);
      }
      const int f = cand_feats[ci];
      const int num_col = cand_num_cols[ci];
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
  }
#endif  // USE_NCCL
  if (!nccl_cols_done) {
    for (size_t ci = 0; ci < n_cand; ++ci) {
      const int f = cand_feats[ci];
      const int num_col = cand_num_cols[ci];
      const double* raw_d = train_data->raw_index_double(f);
      const float* raw_f = train_data->raw_index(f);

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
  }

  if (fp_merge_state != nullptr) {
    fp_merge_state->BroadcastRank0Doubles(fp_rank, /*tag=*/0, root_gh, 2);
  }
  const int num_num_cols = static_cast<int>(h_cols.size());
  struct LeafState {
    data_size_t begin = 0;
    data_size_t count = 0;
    data_size_t global_count = 0;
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
  leaves[0].count = num_used_data;
  leaves[0].global_count = global_root_c;
  leaves[0].depth = 0;
  leaves[0].sum_g = root_gh[0];
  leaves[0].sum_h = root_gh[1];
  leaves[0].output = ObLeafOutput(root_gh[0], root_gh[1], global_root_c, 0.0, l1, l2, max_delta, ps, /*use_smoothing=*/false);
  leaves[0].gain = ObLeafGain(root_gh[0], root_gh[1], global_root_c, 0.0, l1, l2, max_delta, ps, /*use_smoothing=*/false);
  tree->SetLeafOutput(0, leaves[0].output);

  std::vector<CUDATreeHostSplit> host_splits;
  if (num_num_cols > 0 && global_root_c >= 2 * config->min_data_in_leaf) {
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

    constexpr int kMhldMaxBlocks = 64;
    if (use_mhld) {
      if (d_mhld_r_stats_.Size() < 2) d_mhld_r_stats_.Resize(2);
      const size_t max_flat = 4 + 5 * ObliqueMHLD::kMaxMhldFeatures + kMhldMaxPairs;
      if (d_mhld_node_stats_.Size() < max_flat) d_mhld_node_stats_.Resize(max_flat);
      if (d_mhld_block_stats_.Size() < static_cast<size_t>(kMhldMaxBlocks) * max_flat) {
        d_mhld_block_stats_.Resize(static_cast<size_t>(kMhldMaxBlocks) * max_flat);
      }
      if (d_mhld_slots_.Size() < static_cast<size_t>(num_num_cols)) {
        d_mhld_slots_.Resize(static_cast<size_t>(num_num_cols));
        d_mhld_screen_scores_.Resize(static_cast<size_t>(num_num_cols));
        d_mhld_node_means_.Resize(static_cast<size_t>(num_num_cols));
      }
    }

    // Compute GPU MHLD supervised projections for one leaf (centered, atomic-free, bit-deterministic).
    auto compute_mhld_for_leaf = [&](const LeafState& ls,
                                     const std::vector<int32_t>& active_slots,
                                     std::vector<ObliqueMHLD::MhldDirection>* out_dirs) {
      out_dirs->clear();
      const int P = static_cast<int>(active_slots.size());
      if (P < 1 || ls.global_count < 4) return;
      const double inv_n = 1.0 / static_cast<double>(ls.global_count);
      const double g_mean = ls.sum_g * inv_n;

      double r_stats[2] = {0.0, 0.0};
      std::vector<double> h_means(static_cast<size_t>(P), 0.0);
      std::vector<double> h_scores(static_cast<size_t>(P), -1.0);
      CopyFromHostToCUDADeviceAsync<int32_t>(
          d_mhld_slots_.RawData(), active_slots.data(), static_cast<size_t>(P), stream, __FILE__, __LINE__);

      bool nccl_mhld_done = false;
#ifdef USE_NCCL
      if (nccl_comm != nullptr) {
        nccl_mhld_done = true;
        if (d_nccl_mhld_tmp_.Size() < static_cast<size_t>(2 * P)) {
          d_nccl_mhld_tmp_.ResizeDiscard(static_cast<size_t>(2 * P));
        }
        // Step 1a: global residual mean.
        if (ls.count > 0) {
          if (is_constant_hessian) {
            ObNCCLMhldResidualSumKernel<true><<<1, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly() + ls.begin, ls.count,
                gradients, hessians, d_mhld_r_stats_.RawData());
          } else {
            ObNCCLMhldResidualSumKernel<false><<<1, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly() + ls.begin, ls.count,
                gradients, hessians, d_mhld_r_stats_.RawData());
          }
        } else {
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_mhld_r_stats_.RawData(), 0, sizeof(double), stream));
        }
        // Step 2a: global feature sums (overlap with residual sum in one NCCLGroup!).
        if (ls.count > 0) {
          ObNCCLMhldFeatureSumKernel<<<P, kObBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly() + ls.begin, ls.count,
              d_cols_.RawDataReadOnly(), d_mhld_slots_.RawDataReadOnly(),
              d_mhld_node_means_.RawData());
        } else {
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
              d_mhld_node_means_.RawData(), 0, static_cast<size_t>(P) * sizeof(double), stream));
        }
        NCCLGroupStart();
        NCCLAllReduce<double>(d_mhld_r_stats_.RawDataReadOnly(), d_mhld_r_stats_.RawData(),
                              1, ncclFloat64, ncclSum, nccl_comm, stream);
        NCCLAllReduce<double>(d_mhld_node_means_.RawDataReadOnly(), d_mhld_node_means_.RawData(),
                              static_cast<size_t>(P), ncclFloat64, ncclSum, nccl_comm, stream);
        NCCLGroupEnd();
        double r_sum = 0.0;
        CopyFromCUDADeviceToHostAsync<double>(&r_sum, d_mhld_r_stats_.RawDataReadOnly(), 1, stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<double>(h_means.data(), d_mhld_node_means_.RawDataReadOnly(),
                                              static_cast<size_t>(P), stream, __FILE__, __LINE__);
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
        const double r_mean_g = r_sum * inv_n;
        for (int s = 0; s < P; ++s) h_means[static_cast<size_t>(s)] *= inv_n;
        CopyFromHostToCUDADeviceAsync<double>(
            d_mhld_node_means_.RawData(), h_means.data(), static_cast<size_t>(P), stream, __FILE__, __LINE__);

        // Step 1b + 2b: global residual variance + per-feature variance & gradient covariance.
        if (ls.count > 0) {
          if (is_constant_hessian) {
            ObNCCLMhldResidualVarKernel<true><<<1, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly() + ls.begin, ls.count, r_mean_g,
                gradients, hessians, d_mhld_r_stats_.RawData() + 1);
          } else {
            ObNCCLMhldResidualVarKernel<false><<<1, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly() + ls.begin, ls.count, r_mean_g,
                gradients, hessians, d_mhld_r_stats_.RawData() + 1);
          }
          ObNCCLMhldFeatureCovKernel<<<P, kObBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly() + ls.begin, ls.count, g_mean,
              gradients, d_cols_.RawDataReadOnly(), d_mhld_slots_.RawDataReadOnly(),
              d_mhld_node_means_.RawDataReadOnly(), d_nccl_mhld_tmp_.RawData());
        } else {
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_mhld_r_stats_.RawData() + 1, 0, sizeof(double), stream));
          CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
              d_nccl_mhld_tmp_.RawData(), 0, static_cast<size_t>(2 * P) * sizeof(double), stream));
        }
        NCCLGroupStart();
        NCCLAllReduce<double>(d_mhld_r_stats_.RawDataReadOnly() + 1, d_mhld_r_stats_.RawData() + 1,
                              1, ncclFloat64, ncclSum, nccl_comm, stream);
        NCCLAllReduce<double>(d_nccl_mhld_tmp_.RawDataReadOnly(), d_nccl_mhld_tmp_.RawData(),
                              static_cast<size_t>(2 * P), ncclFloat64, ncclSum, nccl_comm, stream);
        NCCLGroupEnd();
        double r_dr2 = 0.0;
        std::vector<double> h_cov2p(static_cast<size_t>(2 * P), 0.0);
        CopyFromCUDADeviceToHostAsync<double>(&r_dr2, d_mhld_r_stats_.RawDataReadOnly() + 1, 1, stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<double>(h_cov2p.data(), d_nccl_mhld_tmp_.RawDataReadOnly(),
                                              static_cast<size_t>(2 * P), stream, __FILE__, __LINE__);
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
        r_stats[0] = r_mean_g;
        r_stats[1] = std::sqrt(std::max(0.0, r_dr2 * inv_n));
        for (int s = 0; s < P; ++s) {
          const double vx = h_cov2p[static_cast<size_t>(2 * s)] * inv_n;
          const double cov = h_cov2p[static_cast<size_t>(2 * s + 1)] * inv_n;
          if (vx > 0.0 && std::isfinite(vx) && std::isfinite(cov)) {
            h_scores[static_cast<size_t>(s)] = std::fabs(cov) / std::sqrt(vx);
          } else {
            h_scores[static_cast<size_t>(s)] = -1.0;
          }
        }
      }
#endif  // USE_NCCL
      if (!nccl_mhld_done) {
        // Step 1: two-pass clipped residual mean & centered std on GPU.
        if (is_constant_hessian) {
          ObMhldResidualStatsKernel<true><<<1, kObBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly() + ls.begin, ls.count,
              gradients, hessians, d_mhld_r_stats_.RawData());
        } else {
          ObMhldResidualStatsKernel<false><<<1, kObBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly() + ls.begin, ls.count,
              gradients, hessians, d_mhld_r_stats_.RawData());
        }
        // Step 2: two-pass centered per-feature node mean & gradient-correlation screening on GPU.
        ObMhldFeatureScreenKernel<<<P, kObBlockSize, 0, stream>>>(
            d_indices_.RawDataReadOnly() + ls.begin, ls.count, g_mean,
            gradients, d_cols_.RawDataReadOnly(), d_mhld_slots_.RawDataReadOnly(),
            d_mhld_node_means_.RawData(), d_mhld_screen_scores_.RawData());
        CopyFromCUDADeviceToHostAsync<double>(r_stats, d_mhld_r_stats_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<double>(h_means.data(), d_mhld_node_means_.RawDataReadOnly(),
                                              static_cast<size_t>(P), stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<double>(h_scores.data(), d_mhld_screen_scores_.RawDataReadOnly(),
                                              static_cast<size_t>(P), stream, __FILE__, __LINE__);
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
      }

      // Exclude within-node constant features (score < 0).
      std::vector<std::pair<double, int>> ranked;
      ranked.reserve(static_cast<size_t>(P));
      for (int s = 0; s < P; ++s) {
        if (h_scores[static_cast<size_t>(s)] >= 0.0) {
          ranked.emplace_back(-h_scores[static_cast<size_t>(s)], s);
        }
      }
      if (ranked.empty()) return;

      std::vector<int> sel_active_idx;
      if (static_cast<int>(ranked.size()) <= mhld_max_feats) {
        sel_active_idx.reserve(ranked.size());
        for (const auto& kv : ranked) sel_active_idx.push_back(kv.second);
      } else {
        std::stable_sort(ranked.begin(), ranked.end(),
                         [&](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                           if (a.first != b.first) return a.first < b.first;
                           return active_slots[static_cast<size_t>(a.second)] <
                                  active_slots[static_cast<size_t>(b.second)];
                         });
        sel_active_idx.reserve(static_cast<size_t>(mhld_max_feats));
        for (int k = 0; k < mhld_max_feats; ++k) sel_active_idx.push_back(ranked[static_cast<size_t>(k)].second);
        std::sort(sel_active_idx.begin(), sel_active_idx.end());
      }

      const int K = static_cast<int>(sel_active_idx.size());
      std::vector<int32_t> sel_slots(static_cast<size_t>(K));
      std::vector<double> sel_scales(static_cast<size_t>(K));
      std::vector<double> sel_means(static_cast<size_t>(K));
      for (int j = 0; j < K; ++j) {
        const int s = sel_active_idx[static_cast<size_t>(j)];
        sel_slots[static_cast<size_t>(j)] = active_slots[static_cast<size_t>(s)];
        sel_scales[static_cast<size_t>(j)] = h_cols[static_cast<size_t>(sel_slots[static_cast<size_t>(j)])].scale;
        sel_means[static_cast<size_t>(j)] = h_means[static_cast<size_t>(s)];
      }

      if (K == 1) {
        ObliqueMHLD::MhldNodeStats st1;
        st1.K = 1;
        st1.total_count = static_cast<double>(ls.global_count);
        ObliqueMHLD::SolveMhldProjections(st1, sel_slots, sel_scales, mhld_reg, out_dirs);
        return;
      }

      const double r_mean = r_stats[0];
      const double r_std = r_stats[1];
      const int M = (K * (K + 1)) / 2;
      const int flat_len = 4 + 5 * K + M;

      if (ls.count > 0) {
        CopyFromHostToCUDADeviceAsync<int32_t>(
            d_mhld_slots_.RawData(), sel_slots.data(), static_cast<size_t>(K), stream, __FILE__, __LINE__);
        CopyFromHostToCUDADeviceAsync<double>(
            d_mhld_node_means_.RawData(), sel_means.data(), static_cast<size_t>(K), stream, __FILE__, __LINE__);

        const int stats_blocks = std::min<int>(
            kMhldMaxBlocks,
            std::max<int>(1, static_cast<int>((ls.count + kMhldTileRows - 1) / kMhldTileRows)));
        if (is_constant_hessian) {
          ObMhldNodeStatsKernel<true><<<stats_blocks, kObBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly() + ls.begin, ls.count, g_mean, r_mean, r_std,
              gradients, hessians, d_cols_.RawDataReadOnly(),
              d_mhld_slots_.RawDataReadOnly(), d_mhld_node_means_.RawDataReadOnly(),
              K, d_mhld_block_stats_.RawData());
        } else {
          ObMhldNodeStatsKernel<false><<<stats_blocks, kObBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly() + ls.begin, ls.count, g_mean, r_mean, r_std,
              gradients, hessians, d_cols_.RawDataReadOnly(),
              d_mhld_slots_.RawDataReadOnly(), d_mhld_node_means_.RawDataReadOnly(),
              K, d_mhld_block_stats_.RawData());
        }
        ObMhldReduceBlocksKernel<<<1, kObBlockSize, 0, stream>>>(
            d_mhld_block_stats_.RawDataReadOnly(), stats_blocks, flat_len,
            d_mhld_node_stats_.RawData());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      } else {
        CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
            d_mhld_node_stats_.RawData(), 0, static_cast<size_t>(flat_len) * sizeof(double), stream));
      }
#ifdef USE_NCCL
      if (nccl_comm != nullptr) {
        NCCLAllReduce<double>(d_mhld_node_stats_.RawDataReadOnly(), d_mhld_node_stats_.RawData(),
                              static_cast<size_t>(flat_len), ncclFloat64, ncclSum, nccl_comm, stream);
      }
#endif

      std::vector<double> h_flat(static_cast<size_t>(flat_len));
      CopyFromCUDADeviceToHostAsync<double>(h_flat.data(), d_mhld_node_stats_.RawDataReadOnly(),
                                            static_cast<size_t>(flat_len), stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);

      ObliqueMHLD::MhldNodeStats st;
      st.K = K;
      st.total_count = static_cast<double>(ls.global_count);
      const int off_strata_dx = 4;
      const int off_sum_dg_dx = 4 + 4 * K;
      const int off_sum_dx_dx = 4 + 5 * K;

      for (int c = 0; c < ObliqueMHLD::kNumMhldStrata; ++c) {
        st.strata_counts[c] = h_flat[static_cast<size_t>(c)];
        if (st.strata_counts[c] > 0.0) {
          const double inv_sc = 1.0 / st.strata_counts[c];
          for (int j = 0; j < K; ++j) {
            st.strata_means_centered[c * K + j] =
                h_flat[static_cast<size_t>(off_strata_dx + c * K + j)] * inv_sc;
          }
        }
      }
      for (int j = 0; j < K; ++j) {
        st.grad_cov[j] = -(h_flat[static_cast<size_t>(off_sum_dg_dx + j)] * inv_n);
      }
      int p = 0;
      for (int j = 0; j < K; ++j) {
        for (int l = j; l < K; ++l) {
          const double cov = h_flat[static_cast<size_t>(off_sum_dx_dx + p)] * inv_n;
          st.cov_total[j * K + l] = cov;
          st.cov_total[l * K + j] = cov;
          ++p;
        }
      }

      ObliqueMHLD::SolveMhldProjections(st, sel_slots, sel_scales, mhld_reg, out_dirs);
    };

    // Build candidate projections for a leaf and append into a batched projection buffer.
    struct BuiltLeafProjs {
      int leaf_id = -1;
      int proj_begin = 0;
      int proj_end = 0;
      int mode = 0;  // 0=hist, 1=exact<=256, 2=exact<=512, 3=exact_large
    };

    int fp_batch_tag = 0;
    auto eval_leaves_batched = [&](const std::vector<int>& leaf_ids) {
      std::vector<ObliqueLeafJob> h_jobs;
      std::vector<ObliqueLeafJob> h_global_jobs;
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
        if (ls.depth >= max_depth || ls.global_count < 2 * config->min_data_in_leaf) {
          continue;
        }

        std::vector<int32_t> active_slots;
        if (col_sampler->node_sampling()) {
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
        h_global_jobs.push_back(ObliqueLeafJob{ls.begin, ls.global_count, ls.sum_g, ls.sum_h, ls.output, ls.gain});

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
        if (use_mhld && P >= 1 && ls.global_count >= 4) {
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
        const bool use_exact_node = split_exact_all || (split_adaptive && ls.global_count <= exact_threshold);
        int mode = 0;
        if (use_exact_node) {
          if (ls.global_count <= 256) mode = 1;
          else if (ls.global_count <= kObSmallExactMax) mode = 2;
          else mode = 3;
        }
        built.push_back(BuiltLeafProjs{leaf_id, proj_begin, proj_end, mode});
      }

      if (built.empty()) return;

      // Feature-parallel: stripe candidate projections across ranks while preserving original h_projs indices.
      std::vector<ObliqueProjSpec> eval_projs;
      std::vector<int> eval_orig_p;
      std::vector<BuiltLeafProjs> eval_built;
      if (fp_merge_state != nullptr) {
        eval_projs.reserve(h_projs.size() / static_cast<size_t>(std::max(1, fp_num_ranks)) + built.size());
        eval_orig_p.reserve(eval_projs.capacity());
        eval_built.reserve(built.size());
        for (const auto& bl : built) {
          const int eb = static_cast<int>(eval_projs.size());
          for (int p = bl.proj_begin; p < bl.proj_end; ++p) {
            if (((p - bl.proj_begin) % fp_num_ranks) == fp_rank) {
              eval_projs.push_back(h_projs[static_cast<size_t>(p)]);
              eval_orig_p.push_back(p);
            }
          }
          eval_built.push_back(BuiltLeafProjs{bl.leaf_id, eb, static_cast<int>(eval_projs.size()), bl.mode});
        }
      } else {
        eval_projs = h_projs;
        eval_built = built;
      }

      const int n_total_proj = static_cast<int>(eval_projs.size());
      if (d_leaf_jobs_.Size() < h_jobs.size()) d_leaf_jobs_.Resize(h_jobs.size());
      if (n_total_proj > 0 && d_projs_.Size() < static_cast<size_t>(n_total_proj)) {
        d_projs_.Resize(static_cast<size_t>(n_total_proj));
        d_proj_best_.Resize(static_cast<size_t>(n_total_proj));
      }
      if (!h_term_col.empty() && d_term_col_.Size() < h_term_col.size()) {
        d_term_col_.Resize(h_term_col.size());
        d_term_weight_.Resize(h_term_w_eff.size());
      }
      CopyFromHostToCUDADeviceAsync<ObliqueLeafJob>(
          d_leaf_jobs_.RawData(), h_jobs.data(), h_jobs.size(), stream, __FILE__, __LINE__);
      if (n_total_proj > 0) {
        CopyFromHostToCUDADeviceAsync<ObliqueProjSpec>(
            d_projs_.RawData(), eval_projs.data(), static_cast<size_t>(n_total_proj), stream, __FILE__, __LINE__);
      }
      if (!h_term_col.empty()) {
        CopyFromHostToCUDADeviceAsync<int32_t>(
            d_term_col_.RawData(), h_term_col.data(), h_term_col.size(), stream, __FILE__, __LINE__);
        CopyFromHostToCUDADeviceAsync<double>(
            d_term_weight_.RawData(), h_term_w_eff.data(), h_term_w_eff.size(), stream, __FILE__, __LINE__);
      }

      bool nccl_eval_done = false;
#ifdef USE_NCCL
      if (nccl_comm != nullptr) {
        nccl_eval_done = true;
        int nccl_num_ranks = 1;
        NCCLCHECK(ncclCommCount(nccl_comm, &nccl_num_ranks));
        // Upload global leaf jobs into second half of d_leaf_jobs_ for histogram scan kernels.
        if (d_leaf_jobs_.Size() < 2 * h_jobs.size()) {
          d_leaf_jobs_.Resize(2 * h_jobs.size());
          CopyFromHostToCUDADeviceAsync<ObliqueLeafJob>(
              d_leaf_jobs_.RawData(), h_jobs.data(), h_jobs.size(), stream, __FILE__, __LINE__);
        }
        CopyFromHostToCUDADeviceAsync<ObliqueLeafJob>(
            d_leaf_jobs_.RawData() + h_jobs.size(), h_global_jobs.data(), h_global_jobs.size(),
            stream, __FILE__, __LINE__);

        auto launch_nccl_hist = [&](int p_beg, int p_cnt) {
          if (p_cnt <= 0) return;
          const size_t pc = static_cast<size_t>(p_cnt);
          const size_t hbins = pc * static_cast<size_t>(kObHistBins);
          if (d_nccl_zmin_.Size() < pc) {
            d_nccl_zmin_.ResizeDiscard(pc);
            d_nccl_zmax_.ResizeDiscard(pc);
            d_nccl_nonfin_.ResizeDiscard(pc);
            d_nccl_hist_c_.ResizeDiscard(hbins);
            d_nccl_hist_bmin_.ResizeDiscard(hbins);
            d_nccl_hist_bmax_.ResizeDiscard(hbins);
          }
          if (det_fixed_hist) {
            if (d_nccl_hist_igh_.Size() < 2 * hbins) {
              d_nccl_hist_igh_.ResizeDiscard(2 * hbins);
            }
          } else {
            if (d_nccl_hist_gh_.Size() < 2 * hbins) {
              d_nccl_hist_gh_.ResizeDiscard(2 * hbins);
            }
          }
          ObNCCLProjMinMaxKernel<<<p_cnt, kObBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
              d_cols_.RawDataReadOnly(), d_projs_.RawDataReadOnly() + p_beg,
              d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
              d_nccl_zmin_.RawData(), d_nccl_zmax_.RawData(), d_nccl_nonfin_.RawData());
          NCCLGroupStart();
          NCCLAllReduce<double>(d_nccl_zmin_.RawDataReadOnly(), d_nccl_zmin_.RawData(),
                                pc, ncclFloat64, ncclMin, nccl_comm, stream);
          NCCLAllReduce<double>(d_nccl_zmax_.RawDataReadOnly(), d_nccl_zmax_.RawData(),
                                pc, ncclFloat64, ncclMax, nccl_comm, stream);
          NCCLAllReduce<int32_t>(d_nccl_nonfin_.RawDataReadOnly(), d_nccl_nonfin_.RawData(),
                                 pc, ncclInt32, ncclMax, nccl_comm, stream);
          NCCLGroupEnd();
          if (det_fixed_hist) {
            if (is_constant_hessian) {
              ObNCCLProjBuildHistKernel<true, true><<<p_cnt, kObBlockSize, 0, stream>>>(
                  d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                  gradients, hessians, d_cols_.RawDataReadOnly(),
                  d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                  d_nccl_zmin_.RawDataReadOnly(), d_nccl_zmax_.RawDataReadOnly(), d_nccl_nonfin_.RawDataReadOnly(),
                  det_exp_g, det_exp_h, det_g_nonzero, det_h_nonzero,
                  nullptr, d_nccl_hist_igh_.RawData(), d_nccl_hist_c_.RawData(),
                  d_nccl_hist_bmin_.RawData(), d_nccl_hist_bmax_.RawData());
            } else {
              ObNCCLProjBuildHistKernel<false, true><<<p_cnt, kObBlockSize, 0, stream>>>(
                  d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                  gradients, hessians, d_cols_.RawDataReadOnly(),
                  d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                  d_nccl_zmin_.RawDataReadOnly(), d_nccl_zmax_.RawDataReadOnly(), d_nccl_nonfin_.RawDataReadOnly(),
                  det_exp_g, det_exp_h, det_g_nonzero, det_h_nonzero,
                  nullptr, d_nccl_hist_igh_.RawData(), d_nccl_hist_c_.RawData(),
                  d_nccl_hist_bmin_.RawData(), d_nccl_hist_bmax_.RawData());
            }
          } else if (is_constant_hessian) {
            ObNCCLProjBuildHistKernel<true, false><<<p_cnt, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                gradients, hessians, d_cols_.RawDataReadOnly(),
                d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                d_nccl_zmin_.RawDataReadOnly(), d_nccl_zmax_.RawDataReadOnly(), d_nccl_nonfin_.RawDataReadOnly(),
                0, 0, false, false,
                d_nccl_hist_gh_.RawData(), nullptr, d_nccl_hist_c_.RawData(),
                d_nccl_hist_bmin_.RawData(), d_nccl_hist_bmax_.RawData());
          } else {
            ObNCCLProjBuildHistKernel<false, false><<<p_cnt, kObBlockSize, 0, stream>>>(
                d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                gradients, hessians, d_cols_.RawDataReadOnly(),
                d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                d_nccl_zmin_.RawDataReadOnly(), d_nccl_zmax_.RawDataReadOnly(), d_nccl_nonfin_.RawDataReadOnly(),
                0, 0, false, false,
                d_nccl_hist_gh_.RawData(), nullptr, d_nccl_hist_c_.RawData(),
                d_nccl_hist_bmin_.RawData(), d_nccl_hist_bmax_.RawData());
          }
          NCCLGroupStart();
          if (det_fixed_hist) {
            NCCLAllReduce<int64_t>(d_nccl_hist_igh_.RawDataReadOnly(), d_nccl_hist_igh_.RawData(),
                                   2 * hbins, ncclInt64, ncclSum, nccl_comm, stream);
          } else {
            NCCLAllReduce<double>(d_nccl_hist_gh_.RawDataReadOnly(), d_nccl_hist_gh_.RawData(),
                                  2 * hbins, ncclFloat64, ncclSum, nccl_comm, stream);
          }
          NCCLAllReduce<int32_t>(d_nccl_hist_c_.RawDataReadOnly(), d_nccl_hist_c_.RawData(),
                                 hbins, ncclInt32, ncclSum, nccl_comm, stream);
          NCCLAllReduce<double>(d_nccl_hist_bmin_.RawDataReadOnly(), d_nccl_hist_bmin_.RawData(),
                                hbins, ncclFloat64, ncclMin, nccl_comm, stream);
          NCCLAllReduce<double>(d_nccl_hist_bmax_.RawDataReadOnly(), d_nccl_hist_bmax_.RawData(),
                                hbins, ncclFloat64, ncclMax, nccl_comm, stream);
          NCCLGroupEnd();
          if (det_fixed_hist) {
            ObNCCLProjScanHistKernel<true><<<p_cnt, 1, 0, stream>>>(
                d_leaf_jobs_.RawDataReadOnly() + h_jobs.size(),
                d_projs_.RawDataReadOnly() + p_beg,
                d_nccl_zmin_.RawDataReadOnly(), d_nccl_zmax_.RawDataReadOnly(), d_nccl_nonfin_.RawDataReadOnly(),
                nullptr, d_nccl_hist_igh_.RawDataReadOnly(), det_inv_scale_g, det_inv_scale_h,
                d_nccl_hist_c_.RawDataReadOnly(),
                d_nccl_hist_bmin_.RawDataReadOnly(), d_nccl_hist_bmax_.RawDataReadOnly(),
                config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                l1, l2, max_delta, ps, config->min_gain_to_split,
                d_proj_best_.RawData() + p_beg);
          } else {
            ObNCCLProjScanHistKernel<false><<<p_cnt, 1, 0, stream>>>(
                d_leaf_jobs_.RawDataReadOnly() + h_jobs.size(),
                d_projs_.RawDataReadOnly() + p_beg,
                d_nccl_zmin_.RawDataReadOnly(), d_nccl_zmax_.RawDataReadOnly(), d_nccl_nonfin_.RawDataReadOnly(),
                d_nccl_hist_gh_.RawDataReadOnly(), nullptr, 1.0, 1.0,
                d_nccl_hist_c_.RawDataReadOnly(),
                d_nccl_hist_bmin_.RawDataReadOnly(), d_nccl_hist_bmax_.RawDataReadOnly(),
                config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                l1, l2, max_delta, ps, config->min_gain_to_split,
                d_proj_best_.RawData() + p_beg);
          }
        };

        auto launch_nccl_exact = [&](int p_beg, int p_cnt, int job_idx) {
          if (p_cnt <= 0) return;
          const ObliqueLeafJob& loc_jb = h_jobs[static_cast<size_t>(job_idx)];
          const ObliqueLeafJob& glb_jb = h_global_jobs[static_cast<size_t>(job_idx)];
          int32_t local_cnt_i32 = static_cast<int32_t>(loc_jb.count);
          CopyFromHostToCUDADeviceAsync<int32_t>(
              d_child_counts_.RawData(), &local_cnt_i32, 1, stream, __FILE__, __LINE__);
          NCCLAllReduce<int32_t>(d_child_counts_.RawDataReadOnly(), d_child_counts_.RawData(),
                                 1, ncclInt32, ncclMax, nccl_comm, stream);
          int32_t pad_cnt = 0;
          CopyFromCUDADeviceToHostAsync<int32_t>(&pad_cnt, d_child_counts_.RawDataReadOnly(), 1, stream, __FILE__, __LINE__);
          SynchronizeCUDAStream(stream, __FILE__, __LINE__);
          if (pad_cnt <= 0) return;
          const int64_t seg_len = static_cast<int64_t>(nccl_num_ranks) * static_cast<int64_t>(pad_cnt);
          const int max_chunk_p = std::max<int>(
              1, std::min<int>({p_cnt, 65535,
                                static_cast<int>((64LL << 20) / std::max<int64_t>(1, seg_len * 48LL))}));
          std::vector<int32_t> h_offs(static_cast<size_t>(max_chunk_p + 1));
          for (int off_p = 0; off_p < p_cnt; off_p += max_chunk_p) {
            const int cp = std::min<int>(max_chunk_p, p_cnt - off_p);
            const size_t local_elems = static_cast<size_t>(cp) * static_cast<size_t>(pad_cnt);
            const size_t total_elems = static_cast<size_t>(cp) * static_cast<size_t>(seg_len);
            if (d_nccl_exact_local_z_.Size() < local_elems) {
              d_nccl_exact_local_z_.ResizeDiscard(local_elems);
              d_nccl_exact_local_g_.ResizeDiscard(local_elems);
              d_nccl_exact_local_h_.ResizeDiscard(local_elems);
            }
            if (d_nccl_exact_gather_z_.Size() < total_elems) {
              d_nccl_exact_gather_z_.ResizeDiscard(total_elems);
              d_nccl_exact_gather_g_.ResizeDiscard(total_elems);
              d_nccl_exact_gather_h_.ResizeDiscard(total_elems);
              d_nccl_exact_trans_g_.ResizeDiscard(total_elems);
              d_nccl_exact_trans_h_.ResizeDiscard(total_elems);
            }
            if (d_exact_z_in_.Size() < total_elems) {
              d_exact_z_in_.ResizeDiscard(total_elems);
              d_exact_z_out_.ResizeDiscard(total_elems);
              d_exact_row_in_.ResizeDiscard(total_elems);
              d_exact_row_out_.ResizeDiscard(total_elems);
            }
            if (d_exact_offsets_.Size() < static_cast<size_t>(cp + 1)) {
              d_exact_offsets_.ResizeDiscard(static_cast<size_t>(cp + 1));
              d_exact_nonfinite_.ResizeDiscard(static_cast<size_t>(cp));
            }
            for (int k = 0; k <= cp; ++k) h_offs[static_cast<size_t>(k)] = static_cast<int32_t>(k * seg_len);
            CopyFromHostToCUDADeviceAsync<int32_t>(
                d_exact_offsets_.RawData(), h_offs.data(), static_cast<size_t>(cp + 1), stream, __FILE__, __LINE__);
            CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
                d_exact_nonfinite_.RawData(), 0, static_cast<size_t>(cp) * sizeof(int32_t), stream));
            const dim3 pgrid(CUDABlockCount(pad_cnt, kObBlockSize), static_cast<unsigned>(cp));
            if (is_constant_hessian) {
              ObNCCLProjectPadExactKernel<true><<<pgrid, kObBlockSize, 0, stream>>>(
                  d_indices_.RawDataReadOnly() + loc_jb.begin, loc_jb.count, pad_cnt,
                  gradients, hessians, d_cols_.RawDataReadOnly(),
                  d_projs_.RawDataReadOnly() + p_beg + off_p,
                  d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                  d_nccl_exact_local_z_.RawData(), d_nccl_exact_local_g_.RawData(),
                  d_nccl_exact_local_h_.RawData(), d_exact_nonfinite_.RawData());
            } else {
              ObNCCLProjectPadExactKernel<false><<<pgrid, kObBlockSize, 0, stream>>>(
                  d_indices_.RawDataReadOnly() + loc_jb.begin, loc_jb.count, pad_cnt,
                  gradients, hessians, d_cols_.RawDataReadOnly(),
                  d_projs_.RawDataReadOnly() + p_beg + off_p,
                  d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                  d_nccl_exact_local_z_.RawData(), d_nccl_exact_local_g_.RawData(),
                  d_nccl_exact_local_h_.RawData(), d_exact_nonfinite_.RawData());
            }
            NCCLGroupStart();
            NCCLAllReduce<int32_t>(d_exact_nonfinite_.RawDataReadOnly(), d_exact_nonfinite_.RawData(),
                                   static_cast<size_t>(cp), ncclInt32, ncclMax, nccl_comm, stream);
            NCCLAllGather<double>(d_nccl_exact_local_z_.RawDataReadOnly(), d_nccl_exact_gather_z_.RawData(),
                                  local_elems, ncclFloat64, nccl_comm, stream);
            NCCLAllGather<double>(d_nccl_exact_local_g_.RawDataReadOnly(), d_nccl_exact_gather_g_.RawData(),
                                  local_elems, ncclFloat64, nccl_comm, stream);
            NCCLAllGather<double>(d_nccl_exact_local_h_.RawDataReadOnly(), d_nccl_exact_gather_h_.RawData(),
                                  local_elems, ncclFloat64, nccl_comm, stream);
            NCCLGroupEnd();

            const dim3 tgrid(CUDABlockCount(seg_len, kObBlockSize), static_cast<unsigned>(cp));
            ObNCCLTransposeGatheredExactKernel<<<tgrid, kObBlockSize, 0, stream>>>(
                d_nccl_exact_gather_z_.RawDataReadOnly(),
                d_nccl_exact_gather_g_.RawDataReadOnly(),
                d_nccl_exact_gather_h_.RawDataReadOnly(),
                cp, nccl_num_ranks, pad_cnt,
                d_exact_z_in_.RawData(), d_nccl_exact_trans_g_.RawData(),
                d_nccl_exact_trans_h_.RawData(), d_exact_row_in_.RawData());

            size_t temp_bytes = 0;
            CUDASUCCESS_OR_FATAL(cub::DeviceSegmentedRadixSort::SortPairs(
                nullptr, temp_bytes,
                d_exact_z_in_.RawData(), d_exact_z_out_.RawData(),
                d_exact_row_in_.RawData(), d_exact_row_out_.RawData(),
                static_cast<int>(total_elems), cp,
                d_exact_offsets_.RawDataReadOnly(), d_exact_offsets_.RawDataReadOnly() + 1,
                0, sizeof(double) * 8, stream));
            if (d_cub_temp_.Size() < temp_bytes) d_cub_temp_.ResizeDiscard(temp_bytes);
            CUDASUCCESS_OR_FATAL(cub::DeviceSegmentedRadixSort::SortPairs(
                d_cub_temp_.RawData(), temp_bytes,
                d_exact_z_in_.RawData(), d_exact_z_out_.RawData(),
                d_exact_row_in_.RawData(), d_exact_row_out_.RawData(),
                static_cast<int>(total_elems), cp,
                d_exact_offsets_.RawDataReadOnly(), d_exact_offsets_.RawDataReadOnly() + 1,
                0, sizeof(double) * 8, stream));

            ObNCCLScanSortedExactKernel<<<cp, kObBlockSize, 0, stream>>>(
                glb_jb.count, static_cast<data_size_t>(seg_len),
                glb_jb.parent_g, glb_jb.parent_h, glb_jb.parent_out, glb_jb.parent_gain,
                d_exact_z_out_.RawDataReadOnly(), d_exact_row_out_.RawDataReadOnly(),
                d_nccl_exact_trans_g_.RawDataReadOnly(), d_nccl_exact_trans_h_.RawDataReadOnly(),
                d_exact_nonfinite_.RawDataReadOnly(),
                config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                l1, l2, max_delta, ps, config->min_gain_to_split,
                d_proj_best_.RawData() + p_beg + off_p);
          }
        };

        bool all_hist = true;
        for (const auto& bl : eval_built) {
          if (bl.mode != 0) all_hist = false;
        }
        if (all_hist) {
          launch_nccl_hist(0, n_total_proj);
        } else {
          for (size_t i = 0; i < eval_built.size(); ++i) {
            const int p_cnt = eval_built[i].proj_end - eval_built[i].proj_begin;
            if (eval_built[i].mode == 0) {
              launch_nccl_hist(eval_built[i].proj_begin, p_cnt);
            } else {
              launch_nccl_exact(eval_built[i].proj_begin, p_cnt, static_cast<int>(i));
            }
          }
        }
      }
#endif  // USE_NCCL
      if (!nccl_eval_done && n_total_proj > 0) {
        // Fast path: if all leaves in this batch share the same mode (0, 1, or 2), launch ONE batched kernel!
        bool all_same_fast = (eval_built[0].mode <= 2);
        for (size_t i = 1; i < eval_built.size() && all_same_fast; ++i) {
          if (eval_built[i].mode != eval_built[0].mode) all_same_fast = false;
        }

        auto launch_range = [&](int p_beg, int p_cnt, int mode, int job_idx_for_large) {
          if (p_cnt <= 0) return;
          if (mode == 0) {
            if (det_fixed_hist) {
              if (is_constant_hessian) {
                ObFindBestProjHistKernel<true, true><<<p_cnt, kObBlockSize, 0, stream>>>(
                    d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                    gradients, hessians, d_cols_.RawDataReadOnly(),
                    d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                    config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                    l1, l2, max_delta, ps, config->min_gain_to_split,
                    det_exp_g, det_exp_h, det_g_nonzero, det_h_nonzero, det_inv_scale_g, det_inv_scale_h,
                    d_proj_best_.RawData() + p_beg);
              } else {
                ObFindBestProjHistKernel<false, true><<<p_cnt, kObBlockSize, 0, stream>>>(
                    d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                    gradients, hessians, d_cols_.RawDataReadOnly(),
                    d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                    config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                    l1, l2, max_delta, ps, config->min_gain_to_split,
                    det_exp_g, det_exp_h, det_g_nonzero, det_h_nonzero, det_inv_scale_g, det_inv_scale_h,
                    d_proj_best_.RawData() + p_beg);
              }
            } else if (is_constant_hessian) {
              ObFindBestProjHistKernel<true, false><<<p_cnt, kObBlockSize, 0, stream>>>(
                  d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                  gradients, hessians, d_cols_.RawDataReadOnly(),
                  d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                  config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                  l1, l2, max_delta, ps, config->min_gain_to_split,
                  0, 0, false, false, 1.0, 1.0,
                  d_proj_best_.RawData() + p_beg);
            } else {
              ObFindBestProjHistKernel<false, false><<<p_cnt, kObBlockSize, 0, stream>>>(
                  d_indices_.RawDataReadOnly(), d_leaf_jobs_.RawDataReadOnly(),
                  gradients, hessians, d_cols_.RawDataReadOnly(),
                  d_projs_.RawDataReadOnly() + p_beg, d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
                  config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                  l1, l2, max_delta, ps, config->min_gain_to_split,
                  0, 0, false, false, 1.0, 1.0,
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
            // Mode 3: exact large-node CUB segmented radix sort + block-parallel tiled prefix scan
            // (chunked to bound VRAM <= 128 MiB).
            const ObliqueLeafJob& jb = h_jobs[static_cast<size_t>(job_idx_for_large)];
            const int64_t lcnt = static_cast<int64_t>(jb.count);
            const int max_chunk_p = std::max<int>(
                1, std::min<int>(p_cnt, static_cast<int>((128LL << 20) /
                                                         std::max<int64_t>(1, lcnt * 24LL))));
            std::vector<int32_t> h_offs(static_cast<size_t>(max_chunk_p + 1));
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
              for (int k = 0; k <= cp; ++k) h_offs[static_cast<size_t>(k)] = static_cast<int32_t>(k * lcnt);
              CopyFromHostToCUDADeviceAsync<int32_t>(
                  d_exact_offsets_.RawData(), h_offs.data(), static_cast<size_t>(cp + 1), stream, __FILE__, __LINE__);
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

              // 1 block of 256 threads per projection for block-parallel tiled prefix scan.
              if (is_constant_hessian) {
                ObScanSortedLargeExactKernel<true><<<cp, kObBlockSize, 0, stream>>>(
                    jb.count, jb.parent_g, jb.parent_h, jb.parent_out, jb.parent_gain,
                    d_exact_z_out_.RawDataReadOnly(), d_exact_row_out_.RawDataReadOnly(),
                    d_exact_nonfinite_.RawDataReadOnly(), gradients, hessians,
                    config->min_data_in_leaf, config->min_sum_hessian_in_leaf,
                    l1, l2, max_delta, ps, config->min_gain_to_split,
                    d_proj_best_.RawData() + p_beg + off_p);
              } else {
                ObScanSortedLargeExactKernel<false><<<cp, kObBlockSize, 0, stream>>>(
                    jb.count, jb.parent_g, jb.parent_h, jb.parent_out, jb.parent_gain,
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
          launch_range(0, n_total_proj, eval_built[0].mode, 0);
        } else {
          for (size_t i = 0; i < eval_built.size(); ++i) {
            launch_range(eval_built[i].proj_begin, eval_built[i].proj_end - eval_built[i].proj_begin,
                         eval_built[i].mode, static_cast<int>(i));
          }
        }
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      std::vector<ObliqueProjBest> h_best(static_cast<size_t>(n_total_proj));
      if (n_total_proj > 0) {
        CopyFromCUDADeviceToHostAsync<ObliqueProjBest>(
            h_best.data(), d_proj_best_.RawDataReadOnly(), static_cast<size_t>(n_total_proj), stream, __FILE__, __LINE__);
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
      }

      std::vector<FeatureParallelMergeState::ObliqueLeafWinner> leaf_winners(eval_built.size());
      for (size_t bi = 0; bi < eval_built.size(); ++bi) {
        const auto& bl = eval_built[bi];
        int best_ep = -1;
        double best_g = kMinScore;
        for (int p = bl.proj_begin; p < bl.proj_end; ++p) {
          if (h_best[static_cast<size_t>(p)].valid != 0 && h_best[static_cast<size_t>(p)].gain > best_g) {
            best_g = h_best[static_cast<size_t>(p)].gain;
            best_ep = p;
          }
        }
        if (best_ep >= 0 && best_g > config->min_gain_to_split) {
          leaf_winners[bi].best_proj =
              (fp_merge_state != nullptr) ? eval_orig_p[static_cast<size_t>(best_ep)] : best_ep;
          leaf_winners[bi].gain = best_g;
          leaf_winners[bi].threshold = h_best[static_cast<size_t>(best_ep)].threshold;
        }
      }
      if (fp_merge_state != nullptr) {
        fp_merge_state->MergeObliqueBatch(fp_rank, fp_batch_tag++, &leaf_winners);
      }

      for (size_t bi = 0; bi < built.size(); ++bi) {
        const auto& w = leaf_winners[bi];
        if (w.best_proj >= 0 && w.gain > config->min_gain_to_split) {
          LeafState& ls = leaves[static_cast<size_t>(built[bi].leaf_id)];
          ls.has_split = true;
          ls.split_gain = w.gain;
          ls.threshold = w.threshold;
          const ObliqueProjSpec sp = h_projs[static_cast<size_t>(w.best_proj)];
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

      const int n_blocks = (cur.count > 0) ? std::max<int>(1, (cur.count + kObBlockSize - 1) / kObBlockSize) : 0;
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_stats_.RawData(), 0, 4 * sizeof(double), stream));
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(d_child_counts_.RawData(), 0, 2 * sizeof(int32_t), stream));

      if (cur.count > 0) {
        if (is_constant_hessian) {
          ObEvalSplitMaskKernel<true><<<n_blocks, kObBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly() + cur.begin, cur.count,
              gradients, hessians,
              d_cols_.RawDataReadOnly(),
              d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
              n_terms, cur.threshold,
              d_go_left_.RawData(), d_block_left_cnt_.RawData(), d_block_right_cnt_.RawData(),
              d_block_gh_stats_.RawData(), d_child_counts_.RawData());
        } else {
          ObEvalSplitMaskKernel<false><<<n_blocks, kObBlockSize, 0, stream>>>(
              d_indices_.RawDataReadOnly() + cur.begin, cur.count,
              gradients, hessians,
              d_cols_.RawDataReadOnly(),
              d_term_col_.RawDataReadOnly(), d_term_weight_.RawDataReadOnly(),
              n_terms, cur.threshold,
              d_go_left_.RawData(), d_block_left_cnt_.RawData(), d_block_right_cnt_.RawData(),
              d_block_gh_stats_.RawData(), d_child_counts_.RawData());
        }
        ObReduceChildStatsKernel<<<1, kObBlockSize, 0, stream>>>(
            n_blocks, d_block_gh_stats_.RawDataReadOnly(), d_child_stats_.RawData());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      }

      int32_t local_cnts[2] = {0, 0};
      std::vector<int32_t> h_bl(static_cast<size_t>(n_blocks)), h_br(static_cast<size_t>(n_blocks));
      if (cur.count > 0) {
        CopyFromCUDADeviceToHostAsync<int32_t>(local_cnts, d_child_counts_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<int32_t>(h_bl.data(), d_block_left_cnt_.RawDataReadOnly(), static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
        CopyFromCUDADeviceToHostAsync<int32_t>(h_br.data(), d_block_right_cnt_.RawDataReadOnly(), static_cast<size_t>(n_blocks), stream, __FILE__, __LINE__);
      }
#ifdef USE_NCCL
      if (nccl_comm != nullptr) {
        NCCLGroupStart();
        NCCLAllReduce<double>(d_child_stats_.RawDataReadOnly(), d_child_stats_.RawData(),
                              4, ncclFloat64, ncclSum, nccl_comm, stream);
        NCCLAllReduce<int32_t>(d_child_counts_.RawDataReadOnly(), d_child_counts_.RawData(),
                               2, ncclInt32, ncclSum, nccl_comm, stream);
        NCCLGroupEnd();
      }
#endif
      double c_stats[4] = {0, 0, 0, 0};
      int32_t c_cnts[2] = {0, 0};
      CopyFromCUDADeviceToHostAsync<double>(c_stats, d_child_stats_.RawDataReadOnly(), 4, stream, __FILE__, __LINE__);
      CopyFromCUDADeviceToHostAsync<int32_t>(c_cnts, d_child_counts_.RawDataReadOnly(), 2, stream, __FILE__, __LINE__);
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);
      if (fp_merge_state != nullptr) {
        fp_merge_state->BroadcastRank0Doubles(fp_rank, /*tag=*/1 + fp_batch_tag++, c_stats, 4);
      }

      const int32_t glc = c_cnts[0];
      const int32_t grc = c_cnts[1];
      const int32_t local_lc = use_nccl ? local_cnts[0] : glc;
      const int32_t local_rc = use_nccl ? local_cnts[1] : grc;
      if (glc < config->min_data_in_leaf || grc < config->min_data_in_leaf ||
          c_stats[1] < config->min_sum_hessian_in_leaf || c_stats[3] < config->min_sum_hessian_in_leaf) {
        leaves[static_cast<size_t>(best_leaf)].has_split = false;
        continue;
      }

      if (cur.count > 0) {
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
            local_lc, d_indices_tmp_.RawData());
        ObCopySliceKernel<<<n_blocks, kObBlockSize, 0, stream>>>(
            d_indices_tmp_.RawDataReadOnly(), d_indices_.RawData() + cur.begin, cur.count);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      }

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

      const double lout = ObLeafOutput(c_stats[0], c_stats[1], glc, cur.output, l1, l2, max_delta, ps, /*use_smoothing=*/true);
      const double rout = ObLeafOutput(c_stats[2], c_stats[3], grc, cur.output, l1, l2, max_delta, ps, /*use_smoothing=*/true);
      const double lgain = ObLeafGain(c_stats[0], c_stats[1], glc, cur.output, l1, l2, max_delta, ps, /*use_smoothing=*/true);
      const double rgain = ObLeafGain(c_stats[2], c_stats[3], grc, cur.output, l1, l2, max_delta, ps, /*use_smoothing=*/true);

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
      s.left_count = glc;
      s.right_count = grc;
      s.left_value = lout;
      s.right_value = rout;
      s.oblique_features = std::move(ob_real_feats);
      s.oblique_weights = std::move(ob_eff_weights);
      s.oblique_imputes = std::move(ob_imputes);
      host_splits.push_back(std::move(s));

      const int right_leaf = static_cast<int>(leaves.size());
      col_sampler->SplitNode(best_leaf, right_leaf);
      leaves[static_cast<size_t>(best_leaf)] = LeafState{
          cur.begin, local_lc, glc, cur.depth + 1, c_stats[0], c_stats[1], lout, lgain, false, false, kMinScore, 0.0, {}, {}, {}};
      leaves.push_back(LeafState{
          cur.begin + local_lc, local_rc, grc, cur.depth + 1, c_stats[2], c_stats[3], rout, rgain, false, false, kMinScore, 0.0, {}, {}, {}});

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
