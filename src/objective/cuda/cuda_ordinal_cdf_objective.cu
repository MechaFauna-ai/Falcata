/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_ordinal_cdf_objective.hpp"

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

constexpr int kOrdinalBlockSize = 256;
constexpr int kOrdinalBinBlockSize = 128;
constexpr int kOrdinalBinTile = 18;
constexpr data_size_t kOrdinalBinBlockRows = 1 << 16;

struct RestoreCUDADevice {
  explicit RestoreCUDADevice(int device) {
    CUDASUCCESS_OR_FATAL(cudaGetDevice(&previous));
    if (previous != device) {
      CUDASUCCESS_OR_FATAL(cudaSetDevice(device));
      switched = true;
    }
  }
  ~RestoreCUDADevice() {
    if (switched) {
      cudaSetDevice(previous);
    }
  }
  int previous = 0;
  bool switched = false;
};

struct DoubleAddOp {
  __host__ __device__ __forceinline__ double operator()(double a, double b) const { return a + b; }
};

__host__ __device__ __forceinline__ double2 TwoSumDev(double a, double b) {
#ifdef __CUDA_ARCH__
  const double s = __dadd_rn(a, b);
  const double bb = __dsub_rn(s, a);
  const double e = __dadd_rn(__dsub_rn(a, __dsub_rn(s, bb)), __dsub_rn(b, bb));
  return make_double2(s, e);
#else
  const double s = a + b;
  const double bb = s - a;
  const double e = (a - (s - bb)) + (b - bb);
  return make_double2(s, e);
#endif
}

__host__ __device__ __forceinline__ double2 DDAddDev(double2 a, double b) {
  const double2 s = TwoSumDev(a.x, b);
#ifdef __CUDA_ARCH__
  return TwoSumDev(s.x, __dadd_rn(s.y, a.y));
#else
  return TwoSumDev(s.x, s.y + a.y);
#endif
}

__host__ __device__ __forceinline__ double2 DDAddDDDev(double2 a, double2 b) {
  const double2 s = TwoSumDev(a.x, b.x);
#ifdef __CUDA_ARCH__
  return TwoSumDev(s.x, __dadd_rn(__dadd_rn(s.y, a.y), b.y));
#else
  return TwoSumDev(s.x, s.y + a.y + b.y);
#endif
}

void EnsureTempBytes(CUDAVector<uint8_t>* buf, size_t bytes) {
  const size_t need = std::max<size_t>(1, bytes);
  if (buf->Size() < need) {
    buf->Resize(need);
  }
}

__host__ __device__ __forceinline__ double OrdinalMidpoint(const label_t* unique_labels, size_t gap) {
  const double lower = static_cast<double>(unique_labels[gap]);
  const double upper = static_cast<double>(unique_labels[gap + 1]);
  const double mid = static_cast<double>(static_cast<label_t>(lower + (upper - lower) / 2.0));
  if (mid > 0.0) {
    return mid > lower ? mid : upper;
  }
  return mid < upper ? mid : lower;
}

__device__ __forceinline__ int OrdinalBinOfDevice(const double y, const double* __restrict__ thresholds,
                                                  const int num_thresholds) {
  int lo = 0;
  int hi = num_thresholds;
  while (lo < hi) {
    const int mid = lo + ((hi - lo) >> 1);
    if (thresholds[mid] <= y) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo > 0 && thresholds[lo - 1] == y && y <= 0.0) {
    --lo;
  }
  return lo;
}

__global__ void CanonicalizeLabelsKernel(const label_t* __restrict__ labels, const data_size_t num_data,
                                         label_t* __restrict__ out) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_data; i += stride) {
    const label_t y = labels[i];
    out[i] = (y == static_cast<label_t>(0)) ? static_cast<label_t>(0) : y;
  }
}

__global__ void CountsToDoubleKernel(const int32_t* __restrict__ counts, const int32_t n,
                                     double* __restrict__ out) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    out[i] = static_cast<double>(counts[i]);
  }
}

__global__ void FlagPositiveWeightsKernel(const label_t* __restrict__ weights, const data_size_t num_data,
                                          data_size_t* __restrict__ all_idx, uint8_t* __restrict__ flags,
                                          int32_t* __restrict__ first_neg_row) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_data; i += stride) {
    const label_t w = weights[i];
    if (w < static_cast<label_t>(0)) {
      atomicMin(first_neg_row, static_cast<int32_t>(i));
    }
    all_idx[i] = static_cast<data_size_t>(i);
    flags[i] = (w > static_cast<label_t>(0)) ? uint8_t(1) : uint8_t(0);
  }
}

__global__ void GatherCanonicalLabelWeightKernel(const label_t* __restrict__ labels,
                                                 const label_t* __restrict__ weights,
                                                 const data_size_t* __restrict__ pos_idx,
                                                 const data_size_t num_pos,
                                                 label_t* __restrict__ out_labels,
                                                 double* __restrict__ out_weights) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; k < num_pos; k += stride) {
    const data_size_t idx = pos_idx[k];
    const label_t y = labels[idx];
    out_labels[k] = (y == static_cast<label_t>(0)) ? static_cast<label_t>(0) : y;
    out_weights[k] = static_cast<double>(weights[idx]);
  }
}

__global__ void FindZeroBoundsKernel(const label_t* __restrict__ unique_labels, const int64_t num_values,
                                     int64_t* __restrict__ out_bounds) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  int64_t lo = 0;
  int64_t hi = num_values;
  while (lo < hi) {
    const int64_t mid = lo + ((hi - lo) >> 1);
    if (static_cast<double>(unique_labels[mid]) < 0.0) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  out_bounds[0] = lo;  // num_negative
  lo = 0;
  hi = num_values;
  while (lo < hi) {
    const int64_t mid = lo + ((hi - lo) >> 1);
    if (static_cast<double>(unique_labels[mid]) <= 0.0) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  out_bounds[1] = lo;  // first_positive
}

// mode: 0 = all non-zero [0, num_neg) U [first_pos, num_values), 1 = negative [0, num_neg), 2 = positive [first_pos, num_values)
__device__ __forceinline__ int64_t ActiveSubsetIndex(int64_t idx, int mode, int64_t num_neg, int64_t first_pos) {
  if (mode == 0) {
    return (idx < num_neg) ? idx : (first_pos + (idx - num_neg));
  }
  if (mode == 1) {
    return idx;
  }
  return first_pos + idx;
}

__global__ void ReduceBoundedWeightKernel(const double* __restrict__ unique_weights,
                                          const int64_t subset_len,
                                          const int mode,
                                          const int64_t num_neg,
                                          const int64_t first_pos,
                                          const double upper_bound,
                                          double2* __restrict__ block_sum_neg,
                                          double2* __restrict__ block_sum_pos,
                                          double* __restrict__ block_max) {
  __shared__ double2 s_neg[kOrdinalBlockSize];
  __shared__ double2 s_pos[kOrdinalBlockSize];
  __shared__ double s_max[kOrdinalBlockSize];

  double2 local_neg = make_double2(0.0, 0.0);
  double2 local_pos = make_double2(0.0, 0.0);
  double local_max = 0.0;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < subset_len; idx += stride) {
    const int64_t u = ActiveSubsetIndex(idx, mode, num_neg, first_pos);
    const double w = unique_weights[u];
    if (w < upper_bound) {
      if (mode == 0) {
        if (idx < num_neg) {
          local_neg = DDAddDev(local_neg, w);
        } else {
          local_pos = DDAddDev(local_pos, w);
        }
      } else {
        local_neg = DDAddDev(local_neg, w);
      }
      if (w > local_max) {
        local_max = w;
      }
    }
  }
  s_neg[threadIdx.x] = local_neg;
  s_pos[threadIdx.x] = local_pos;
  s_max[threadIdx.x] = local_max;
  __syncthreads();
  for (int off = kOrdinalBlockSize / 2; off > 0; off >>= 1) {
    if (threadIdx.x < static_cast<unsigned int>(off)) {
      s_neg[threadIdx.x] = DDAddDDDev(s_neg[threadIdx.x], s_neg[threadIdx.x + off]);
      s_pos[threadIdx.x] = DDAddDDDev(s_pos[threadIdx.x], s_pos[threadIdx.x + off]);
      if (s_max[threadIdx.x + off] > s_max[threadIdx.x]) {
        s_max[threadIdx.x] = s_max[threadIdx.x + off];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_sum_neg[blockIdx.x] = s_neg[0];
    block_sum_pos[blockIdx.x] = s_pos[0];
    block_max[blockIdx.x] = s_max[0];
  }
}

__global__ void CountPeelHeavyKernel(const double* __restrict__ unique_weights,
                                     const int64_t subset_len,
                                     const int mode,
                                     const int64_t num_neg,
                                     const int64_t first_pos,
                                     const double upper_bound,
                                     const double rem_steps,
                                     const double sum_rem,
                                     int64_t* __restrict__ block_count,
                                     double* __restrict__ block_min_peeled) {
  __shared__ int64_t s_cnt[kOrdinalBlockSize];
  __shared__ double s_min[kOrdinalBlockSize];

  int64_t local_cnt = 0;
  double local_min = INFINITY;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < subset_len; idx += stride) {
    const int64_t u = ActiveSubsetIndex(idx, mode, num_neg, first_pos);
    const double w = unique_weights[u];
    if (w < upper_bound && w * rem_steps > sum_rem) {
      ++local_cnt;
      if (w < local_min) {
        local_min = w;
      }
    }
  }
  s_cnt[threadIdx.x] = local_cnt;
  s_min[threadIdx.x] = local_min;
  __syncthreads();
  for (int off = kOrdinalBlockSize / 2; off > 0; off >>= 1) {
    if (threadIdx.x < static_cast<unsigned int>(off)) {
      s_cnt[threadIdx.x] += s_cnt[threadIdx.x + off];
      if (s_min[threadIdx.x + off] < s_min[threadIdx.x]) {
        s_min[threadIdx.x] = s_min[threadIdx.x + off];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_count[blockIdx.x] = s_cnt[0];
    block_min_peeled[blockIdx.x] = s_min[0];
  }
}

__global__ void ReduceCappedWeightKernel(const double* __restrict__ unique_weights,
                                         const int64_t subset_len,
                                         const int mode,
                                         const int64_t num_neg,
                                         const int64_t first_pos,
                                         const double cap,
                                         double2* __restrict__ block_sum_neg,
                                         double2* __restrict__ block_sum_pos) {
  __shared__ double2 s_neg[kOrdinalBlockSize];
  __shared__ double2 s_pos[kOrdinalBlockSize];

  double2 local_neg = make_double2(0.0, 0.0);
  double2 local_pos = make_double2(0.0, 0.0);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < subset_len; idx += stride) {
    const int64_t u = ActiveSubsetIndex(idx, mode, num_neg, first_pos);
    const double w = fmin(unique_weights[u], cap);
    if (mode == 0) {
      if (idx < num_neg) {
        local_neg = DDAddDev(local_neg, w);
      } else {
        local_pos = DDAddDev(local_pos, w);
      }
    } else {
      local_neg = DDAddDev(local_neg, w);
    }
  }
  s_neg[threadIdx.x] = local_neg;
  s_pos[threadIdx.x] = local_pos;
  __syncthreads();
  for (int off = kOrdinalBlockSize / 2; off > 0; off >>= 1) {
    if (threadIdx.x < static_cast<unsigned int>(off)) {
      s_neg[threadIdx.x] = DDAddDDDev(s_neg[threadIdx.x], s_neg[threadIdx.x + off]);
      s_pos[threadIdx.x] = DDAddDDDev(s_pos[threadIdx.x], s_pos[threadIdx.x + off]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_sum_neg[blockIdx.x] = s_neg[0];
    block_sum_pos[blockIdx.x] = s_pos[0];
  }
}

__global__ void BuildSideWeightsKernel(const double* __restrict__ unique_weights,
                                       const int64_t num_side,
                                       const bool is_lower,
                                       const int64_t num_neg,
                                       const int64_t first_pos,
                                       const bool fill_ones,
                                       const double cap,
                                       double* __restrict__ side_weights) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_side; i += stride) {
    if (fill_ones) {
      side_weights[i] = 1.0;
    } else {
      const int64_t u = is_lower ? (num_neg - 1 - i) : (first_pos + i);
      side_weights[i] = fmin(unique_weights[u], cap);
    }
  }
}

__global__ void SelectSideThresholdsKernel(const label_t* __restrict__ unique_labels,
                                           const double* __restrict__ seen,
                                           const int64_t num_side,
                                           const int64_t num_gaps,
                                           const bool is_lower,
                                           const int64_t num_neg,
                                           const int64_t first_pos,
                                           const int count,
                                           const bool has_inner_gap,
                                           const double side_weight,
                                           double* __restrict__ out_mid,
                                           uint8_t* __restrict__ out_valid) {
  const int s = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (s >= count) {
    return;
  }
  const double target =
      side_weight * (has_inner_gap ? (static_cast<double>(s) / static_cast<double>(count))
                                   : ((static_cast<double>(s) + 1.0) / static_cast<double>(count + 1)));
  const double thresh = target * (1.0 - 1e-12);
  // First index i in [0, num_side) with seen[i] >= thresh
  int64_t lo = 0;
  int64_t hi = num_side;
  while (lo < hi) {
    const int64_t mid = lo + ((hi - lo) >> 1);
    if (seen[mid] < thresh) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo >= num_side) {
    out_valid[s] = 0;
    out_mid[s] = 0.0;
    return;
  }
  const int64_t gap = is_lower ? (num_neg - 1 - lo) : (first_pos + lo - 1);
  if (gap >= 0 && gap < num_gaps) {
    out_valid[s] = 1;
    out_mid[s] = OrdinalMidpoint(unique_labels, static_cast<size_t>(gap));
  } else {
    out_valid[s] = 0;
    out_mid[s] = 0.0;
  }
}

__global__ void BestBalanceGapKernel(const label_t* __restrict__ unique_labels,
                                     const double* __restrict__ below,
                                     const int64_t num_gaps,
                                     const double total,
                                     const bool has_existing,
                                     const double existing_threshold,
                                     double* __restrict__ block_best_bal,
                                     int64_t* __restrict__ block_best_gap,
                                     double* __restrict__ block_best_mid) {
  __shared__ double s_bal[kOrdinalBlockSize];
  __shared__ int64_t s_gap[kOrdinalBlockSize];
  __shared__ double s_mid[kOrdinalBlockSize];

  double best_bal = -1.0;
  int64_t best_gap = -1;
  double best_mid = 0.0;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t gap = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; gap < num_gaps; gap += stride) {
    const double cand = OrdinalMidpoint(unique_labels, static_cast<size_t>(gap));
    if (has_existing && cand == existing_threshold) {
      continue;
    }
    const double b = below[gap];
    const double bal = fmin(b, total - b);
    if (bal > best_bal || (bal == best_bal && (best_gap < 0 || gap < best_gap))) {
      best_bal = bal;
      best_gap = gap;
      best_mid = cand;
    }
  }
  s_bal[threadIdx.x] = best_bal;
  s_gap[threadIdx.x] = best_gap;
  s_mid[threadIdx.x] = best_mid;
  __syncthreads();
  for (int off = kOrdinalBlockSize / 2; off > 0; off >>= 1) {
    if (threadIdx.x < static_cast<unsigned int>(off)) {
      const double ob = s_bal[threadIdx.x + off];
      const int64_t og = s_gap[threadIdx.x + off];
      const double om = s_mid[threadIdx.x + off];
      if (ob > s_bal[threadIdx.x] ||
          (ob == s_bal[threadIdx.x] && og >= 0 && (s_gap[threadIdx.x] < 0 || og < s_gap[threadIdx.x]))) {
        s_bal[threadIdx.x] = ob;
        s_gap[threadIdx.x] = og;
        s_mid[threadIdx.x] = om;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_best_bal[blockIdx.x] = s_bal[0];
    block_best_gap[blockIdx.x] = s_gap[0];
    block_best_mid[blockIdx.x] = s_mid[0];
  }
}

struct GPUCapScratch {
  CUDAVector<double2> block_neg;
  CUDAVector<double2> block_pos;
  CUDAVector<double> block_max;
  CUDAVector<int64_t> block_cnt;
  CUDAVector<double> block_min;
  std::vector<double2> h_neg;
  std::vector<double2> h_pos;
  std::vector<double> h_max;
  std::vector<int64_t> h_cnt;
  std::vector<double> h_min;

  void Ensure(int blocks) {
    const size_t n = static_cast<size_t>(blocks);
    if (block_neg.Size() < n) {
      block_neg.Resize(n);
      block_pos.Resize(n);
      block_max.Resize(n);
      block_cnt.Resize(n);
      block_min.Resize(n);
      h_neg.resize(n);
      h_pos.resize(n);
      h_max.resize(n);
      h_cnt.resize(n);
      h_min.resize(n);
    }
  }
};

void GPUCapLabelWeights(const double* d_unique_weights,
                        const int64_t subset_len,
                        const int mode,
                        const int64_t num_neg,
                        const int64_t first_pos,
                        const size_t num_steps,
                        GPUCapScratch* scratch,
                        bool* out_fill_ones,
                        double* out_cap,
                        double* out_sum_neg,
                        double* out_sum_pos) {
  if (subset_len <= static_cast<int64_t>(num_steps)) {
    *out_fill_ones = true;
    *out_cap = 1.0;
    if (mode == 0) {
      *out_sum_neg = static_cast<double>(num_neg);
      *out_sum_pos = static_cast<double>(subset_len - num_neg);
    } else {
      *out_sum_neg = static_cast<double>(subset_len);
      *out_sum_pos = 0.0;
    }
    return;
  }
  *out_fill_ones = false;
  const int blocks = static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>((subset_len + kOrdinalBlockSize - 1) / kOrdinalBlockSize, 256)));
  scratch->Ensure(blocks);

  double upper_bound = std::numeric_limits<double>::infinity();
  size_t num_heavy = 0;
  double sum_rem = 0.0;
  double sum_neg = 0.0;
  double sum_pos = 0.0;

  for (size_t iter = 0; iter <= num_steps; ++iter) {
    ReduceBoundedWeightKernel<<<static_cast<unsigned int>(blocks), kOrdinalBlockSize>>>(
        d_unique_weights, subset_len, mode, num_neg, first_pos, upper_bound,
        scratch->block_neg.RawData(), scratch->block_pos.RawData(), scratch->block_max.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CopyFromCUDADeviceToHost<double2>(scratch->h_neg.data(), scratch->block_neg.RawDataReadOnly(), blocks, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<double2>(scratch->h_pos.data(), scratch->block_pos.RawDataReadOnly(), blocks, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<double>(scratch->h_max.data(), scratch->block_max.RawDataReadOnly(), blocks, __FILE__, __LINE__);

    double2 dd_neg = make_double2(0.0, 0.0);
    double2 dd_pos = make_double2(0.0, 0.0);
    double max_w = 0.0;
    for (int b = 0; b < blocks; ++b) {
      dd_neg = DDAddDDDev(dd_neg, scratch->h_neg[static_cast<size_t>(b)]);
      dd_pos = DDAddDDDev(dd_pos, scratch->h_pos[static_cast<size_t>(b)]);
      if (scratch->h_max[static_cast<size_t>(b)] > max_w) {
        max_w = scratch->h_max[static_cast<size_t>(b)];
      }
    }
    sum_neg = dd_neg.x + dd_neg.y;
    sum_pos = dd_pos.x + dd_pos.y;
    const double2 dd_tot = (mode == 0) ? DDAddDDDev(dd_neg, dd_pos) : dd_neg;
    sum_rem = dd_tot.x + dd_tot.y;
    const size_t rem_steps = num_steps - num_heavy;
    if (num_heavy + 1 >= num_steps || !(max_w * static_cast<double>(rem_steps) > sum_rem)) {
      break;
    }

    CountPeelHeavyKernel<<<static_cast<unsigned int>(blocks), kOrdinalBlockSize>>>(
        d_unique_weights, subset_len, mode, num_neg, first_pos, upper_bound,
        static_cast<double>(rem_steps), sum_rem,
        scratch->block_cnt.RawData(), scratch->block_min.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CopyFromCUDADeviceToHost<int64_t>(scratch->h_cnt.data(), scratch->block_cnt.RawDataReadOnly(), blocks, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<double>(scratch->h_min.data(), scratch->block_min.RawDataReadOnly(), blocks, __FILE__, __LINE__);

    int64_t peeled = 0;
    double min_peeled = std::numeric_limits<double>::infinity();
    for (int b = 0; b < blocks; ++b) {
      peeled += scratch->h_cnt[static_cast<size_t>(b)];
      if (scratch->h_min[static_cast<size_t>(b)] < min_peeled) {
        min_peeled = scratch->h_min[static_cast<size_t>(b)];
      }
    }
    if (peeled <= 0 || num_heavy + static_cast<size_t>(peeled) >= num_steps) {
      break;
    }
    num_heavy += static_cast<size_t>(peeled);
    upper_bound = min_peeled;
  }

  if (num_heavy == 0) {
    *out_cap = std::numeric_limits<double>::infinity();
    *out_sum_neg = sum_neg;
    *out_sum_pos = sum_pos;
    return;
  }
  const double step = sum_rem / static_cast<double>(num_steps - num_heavy);
  *out_cap = step;
  ReduceCappedWeightKernel<<<static_cast<unsigned int>(blocks), kOrdinalBlockSize>>>(
      d_unique_weights, subset_len, mode, num_neg, first_pos, step,
      scratch->block_neg.RawData(), scratch->block_pos.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CopyFromCUDADeviceToHost<double2>(scratch->h_neg.data(), scratch->block_neg.RawDataReadOnly(), blocks, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<double2>(scratch->h_pos.data(), scratch->block_pos.RawDataReadOnly(), blocks, __FILE__, __LINE__);
  double2 capped_neg = make_double2(0.0, 0.0);
  double2 capped_pos = make_double2(0.0, 0.0);
  for (int b = 0; b < blocks; ++b) {
    capped_neg = DDAddDDDev(capped_neg, scratch->h_neg[static_cast<size_t>(b)]);
    capped_pos = DDAddDDDev(capped_pos, scratch->h_pos[static_cast<size_t>(b)]);
  }
  *out_sum_neg = capped_neg.x + capped_neg.y;
  *out_sum_pos = capped_pos.x + capped_pos.y;
}

template <bool USE_WEIGHT>
__global__ void OrdinalBinStatsTiledKernel(const label_t* __restrict__ labels,
                                           const label_t* __restrict__ weights,
                                           const double* __restrict__ thresholds,
                                           const data_size_t num_data,
                                           const int num_thresholds,
                                           const int num_bins,
                                           int32_t* __restrict__ first_neg_row,
                                           double2* __restrict__ block_sums) {
  constexpr int kWarps = kOrdinalBinBlockSize / 32;
  __shared__ double2 s_warp_y[kWarps];
  __shared__ double2 s_warp_w[kWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int64_t begin = static_cast<int64_t>(blockIdx.x) * kOrdinalBinBlockRows;
  const int64_t end = (begin + kOrdinalBinBlockRows < static_cast<int64_t>(num_data))
                          ? (begin + kOrdinalBinBlockRows)
                          : static_cast<int64_t>(num_data);
  double2* out_block = block_sums + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(2 * num_bins);

  for (int b0 = 0; b0 < num_bins; b0 += kOrdinalBinTile) {
    const int b_count = (b0 + kOrdinalBinTile <= num_bins) ? kOrdinalBinTile : (num_bins - b0);
    double2 acc_y[kOrdinalBinTile];
    double2 acc_w[kOrdinalBinTile];
    #pragma unroll
    for (int t = 0; t < kOrdinalBinTile; ++t) {
      acc_y[t] = make_double2(0.0, 0.0);
      acc_w[t] = make_double2(0.0, 0.0);
    }
    for (int64_t i = begin + tid; i < end; i += kOrdinalBinBlockSize) {
      const double y = static_cast<double>(labels[i]);
      const double w = USE_WEIGHT ? static_cast<double>(weights[i]) : 1.0;
      if (USE_WEIGHT && b0 == 0 && w < 0.0) {
        atomicMin(first_neg_row, static_cast<int32_t>(i));
      }
      const int b = OrdinalBinOfDevice(y, thresholds, num_thresholds);
      const int rel = b - b0;
      if (rel >= 0 && rel < b_count) {
        acc_y[rel] = DDAddDev(acc_y[rel], __dmul_rn(w, y));
        acc_w[rel] = DDAddDev(acc_w[rel], w);
      }
    }
    for (int t = 0; t < b_count; ++t) {
      double2 vy = acc_y[t];
      double2 vw = acc_w[t];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const double2 oy = make_double2(__shfl_down_sync(0xffffffffu, vy.x, off),
                                        __shfl_down_sync(0xffffffffu, vy.y, off));
        const double2 ow = make_double2(__shfl_down_sync(0xffffffffu, vw.x, off),
                                        __shfl_down_sync(0xffffffffu, vw.y, off));
        vy = DDAddDDDev(vy, oy);
        vw = DDAddDDDev(vw, ow);
      }
      if (lane == 0) {
        s_warp_y[warp] = vy;
        s_warp_w[warp] = vw;
      }
      __syncthreads();
      if (tid == 0) {
        double2 tot_y = make_double2(0.0, 0.0);
        double2 tot_w = make_double2(0.0, 0.0);
        for (int wp = 0; wp < kWarps; ++wp) {
          tot_y = DDAddDDDev(tot_y, s_warp_y[wp]);
          tot_w = DDAddDDDev(tot_w, s_warp_w[wp]);
        }
        out_block[b0 + t] = tot_y;
        out_block[num_bins + b0 + t] = tot_w;
      }
      __syncthreads();
    }
  }
}

template <bool USE_WEIGHT>
__global__ void GetGradientsKernel_OrdinalCDF(const double* __restrict__ score,
                                              const label_t* __restrict__ labels,
                                              const label_t* __restrict__ weights,
                                              const double* __restrict__ thresholds,
                                              const data_size_t num_data,
                                              const int num_outputs,
                                              score_t* __restrict__ gradients,
                                              score_t* __restrict__ hessians) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= static_cast<int64_t>(num_data)) {
    return;
  }
  const double y = static_cast<double>(labels[row]);
  const double w = USE_WEIGHT ? static_cast<double>(weights[row]) : 1.0;
  for (int k = static_cast<int>(blockIdx.y); k < num_outputs; k += static_cast<int>(gridDim.y)) {
    const size_t pos = static_cast<size_t>(k) * static_cast<size_t>(num_data) + static_cast<size_t>(row);
    OrdinalGradHess(score[pos], OrdinalTarget(y, thresholds[k]), w, gradients + pos, hessians + pos);
  }
}

__global__ void ConvertOutputKernel_OrdinalCDF(const double* __restrict__ input,
                                               const data_size_t num_data,
                                               const int num_outputs,
                                               const int num_lower,
                                               double* __restrict__ output) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= static_cast<int64_t>(num_data)) {
    return;
  }
  const size_t n = static_cast<size_t>(num_data);
  OrdinalConvertRow(input + row, n, output + row, n, num_outputs, num_lower);
}

__global__ void OrdinalExpectedValueKernel(const double* __restrict__ probabilities,
                                           const int64_t num_rows,
                                           const int num_outputs,
                                           const double* __restrict__ coef,
                                           const double center,
                                           double* __restrict__ out) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < num_rows; row += stride) {
    out[row] = OrdinalExpectedValue(probabilities + row * num_outputs, 1, coef, num_outputs, center);
  }
}

}  // namespace

std::vector<double> ChooseOrdinalThresholdsCUDA(const Metadata& metadata, data_size_t num_data,
                                                const std::string& method, int max_thresholds, int gpu_device_id) {
  if (metadata.has_non_finite_label()) {
    Log::Fatal("objective=ordinal_cdf requires finite labels, got NaN or infinity");
  }
  if (metadata.has_non_finite_weight()) {
    Log::Fatal("objective=ordinal_cdf requires finite weights, got NaN or infinity");
  }
  if (metadata.label_size() != static_cast<size_t>(num_data)) {
    Log::Fatal("objective=ordinal_cdf requires one label per row, got %zu labels for %d rows",
               metadata.label_size(), num_data);
  }
  if (num_data <= 0) {
    Log::Fatal("objective=ordinal_cdf needs at least 3 distinct labels to choose ordinal_thresholds, got 0. "
               "Use objective=binary for a two-valued target.");
  }

  const bool has_cuda_meta =
      (metadata.cuda_metadata() != nullptr && metadata.cuda_metadata()->cuda_label() != nullptr);
  int target_dev = (gpu_device_id >= 0) ? gpu_device_id : 0;
  if (has_cuda_meta) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, metadata.cuda_metadata()->cuda_label()) == cudaSuccess &&
        (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged)) {
      target_dev = attr.device;
    } else {
      cudaGetLastError();
    }
  }
  RestoreCUDADevice restore(target_dev);

  CUDAVector<label_t> tmp_labels;
  CUDAVector<label_t> tmp_weights;
  const label_t* d_labels = nullptr;
  const label_t* d_weights = nullptr;
  if (has_cuda_meta) {
    d_labels = metadata.cuda_metadata()->cuda_label();
    d_weights = metadata.cuda_metadata()->cuda_weights();
  } else {
    tmp_labels.Resize(static_cast<size_t>(num_data));
    CopyFromHostToCUDADevice<label_t>(tmp_labels.RawData(), metadata.label(), static_cast<size_t>(num_data),
                                      __FILE__, __LINE__);
    d_labels = tmp_labels.RawDataReadOnly();
    if (metadata.weights() != nullptr) {
      tmp_weights.Resize(static_cast<size_t>(num_data));
      CopyFromHostToCUDADevice<label_t>(tmp_weights.RawData(), metadata.weights(), static_cast<size_t>(num_data),
                                        __FILE__, __LINE__);
      d_weights = tmp_weights.RawDataReadOnly();
    }
  }

  CUDAVector<uint8_t> d_cub_temp;
  CUDAVector<label_t> d_unique_labels;
  CUDAVector<double> d_unique_weights;
  CUDAVector<int32_t> d_num_runs(1);
  int32_t h_num_values = 0;

  const unsigned int row_blocks = static_cast<unsigned int>(
      std::min<int64_t>((static_cast<int64_t>(num_data) + kOrdinalBlockSize - 1) / kOrdinalBlockSize, 1 << 20));

  if (d_weights == nullptr) {
    CUDAVector<label_t> d_keys_in(static_cast<size_t>(num_data));
    CUDAVector<label_t> d_keys_out(static_cast<size_t>(num_data));
    CanonicalizeLabelsKernel<<<row_blocks, kOrdinalBlockSize>>>(d_labels, num_data, d_keys_in.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    size_t temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortKeys(
        nullptr, temp_bytes, d_keys_in.RawDataReadOnly(), d_keys_out.RawData(), num_data));
    EnsureTempBytes(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortKeys(
        d_cub_temp.RawData(), temp_bytes, d_keys_in.RawDataReadOnly(), d_keys_out.RawData(), num_data));

    d_unique_labels.Resize(static_cast<size_t>(num_data));
    CUDAVector<int32_t> d_counts(static_cast<size_t>(num_data));
    temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceRunLengthEncode::Encode(
        nullptr, temp_bytes, d_keys_out.RawDataReadOnly(), d_unique_labels.RawData(),
        d_counts.RawData(), d_num_runs.RawData(), num_data));
    EnsureTempBytes(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceRunLengthEncode::Encode(
        d_cub_temp.RawData(), temp_bytes, d_keys_out.RawDataReadOnly(), d_unique_labels.RawData(),
        d_counts.RawData(), d_num_runs.RawData(), num_data));

    CopyFromCUDADeviceToHost<int32_t>(&h_num_values, d_num_runs.RawDataReadOnly(), 1, __FILE__, __LINE__);
    if (h_num_values > 0) {
      d_unique_weights.Resize(static_cast<size_t>(h_num_values));
      const unsigned int u_blocks = static_cast<unsigned int>(
          std::min<int64_t>((static_cast<int64_t>(h_num_values) + kOrdinalBlockSize - 1) / kOrdinalBlockSize,
                            1 << 20));
      CountsToDoubleKernel<<<u_blocks, kOrdinalBlockSize>>>(
          d_counts.RawDataReadOnly(), h_num_values, d_unique_weights.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
  } else {
    CUDAVector<data_size_t> d_all_idx(static_cast<size_t>(num_data));
    CUDAVector<uint8_t> d_flags(static_cast<size_t>(num_data));
    CUDAVector<int32_t> d_first_neg(1);
    const int32_t init_neg = std::numeric_limits<int32_t>::max();
    CopyFromHostToCUDADevice<int32_t>(d_first_neg.RawData(), &init_neg, 1, __FILE__, __LINE__);
    FlagPositiveWeightsKernel<<<row_blocks, kOrdinalBlockSize>>>(
        d_weights, num_data, d_all_idx.RawData(), d_flags.RawData(), d_first_neg.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    int32_t h_first_neg = init_neg;
    CopyFromCUDADeviceToHost<int32_t>(&h_first_neg, d_first_neg.RawDataReadOnly(), 1, __FILE__, __LINE__);
    if (h_first_neg < num_data) {
      label_t bad_w = 0;
      CopyFromCUDADeviceToHost<label_t>(&bad_w, d_weights + h_first_neg, 1, __FILE__, __LINE__);
      Log::Fatal("objective=ordinal_cdf requires non-negative weights, got %g at row %d",
                 static_cast<double>(bad_w), h_first_neg);
    }

    CUDAVector<data_size_t> d_pos_idx(static_cast<size_t>(num_data));
    CUDAVector<data_size_t> d_num_pos(1);
    size_t temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
        nullptr, temp_bytes, d_all_idx.RawDataReadOnly(), d_flags.RawDataReadOnly(), d_pos_idx.RawData(),
        d_num_pos.RawData(), num_data));
    EnsureTempBytes(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
        d_cub_temp.RawData(), temp_bytes, d_all_idx.RawDataReadOnly(), d_flags.RawDataReadOnly(), d_pos_idx.RawData(),
        d_num_pos.RawData(), num_data));

    data_size_t h_num_pos = 0;
    CopyFromCUDADeviceToHost<data_size_t>(&h_num_pos, d_num_pos.RawDataReadOnly(), 1, __FILE__, __LINE__);
    if (h_num_pos > 0) {
      CUDAVector<label_t> d_keys_in(static_cast<size_t>(h_num_pos));
      CUDAVector<label_t> d_keys_out(static_cast<size_t>(h_num_pos));
      CUDAVector<double> d_vals_in(static_cast<size_t>(h_num_pos));
      CUDAVector<double> d_vals_out(static_cast<size_t>(h_num_pos));
      const unsigned int pos_blocks = static_cast<unsigned int>(
          std::min<int64_t>((static_cast<int64_t>(h_num_pos) + kOrdinalBlockSize - 1) / kOrdinalBlockSize, 1 << 20));
      GatherCanonicalLabelWeightKernel<<<pos_blocks, kOrdinalBlockSize>>>(
          d_labels, d_weights, d_pos_idx.RawDataReadOnly(), h_num_pos,
          d_keys_in.RawData(), d_vals_in.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
          nullptr, temp_bytes, d_keys_in.RawDataReadOnly(), d_keys_out.RawData(),
          d_vals_in.RawDataReadOnly(), d_vals_out.RawData(), h_num_pos));
      EnsureTempBytes(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
          d_cub_temp.RawData(), temp_bytes, d_keys_in.RawDataReadOnly(), d_keys_out.RawData(),
          d_vals_in.RawDataReadOnly(), d_vals_out.RawData(), h_num_pos));

      d_unique_labels.Resize(static_cast<size_t>(h_num_pos));
      d_unique_weights.Resize(static_cast<size_t>(h_num_pos));
      temp_bytes = 0;
      CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
          nullptr, temp_bytes, d_keys_out.RawDataReadOnly(), d_unique_labels.RawData(),
          d_vals_out.RawDataReadOnly(), d_unique_weights.RawData(), d_num_runs.RawData(),
          DoubleAddOp{}, h_num_pos));
      EnsureTempBytes(&d_cub_temp, temp_bytes);
      CUDASUCCESS_OR_FATAL(cub::DeviceReduce::ReduceByKey(
          d_cub_temp.RawData(), temp_bytes, d_keys_out.RawDataReadOnly(), d_unique_labels.RawData(),
          d_vals_out.RawDataReadOnly(), d_unique_weights.RawData(), d_num_runs.RawData(),
          DoubleAddOp{}, h_num_pos));

      CopyFromCUDADeviceToHost<int32_t>(&h_num_values, d_num_runs.RawDataReadOnly(), 1, __FILE__, __LINE__);
    }
  }

  const size_t num_values = static_cast<size_t>(h_num_values);
  if (num_values < 3) {
    Log::Fatal("objective=ordinal_cdf needs at least 3 distinct labels to choose ordinal_thresholds, got %zu. "
               "Use objective=binary for a two-valued target.", num_values);
  }
  const size_t num_gaps = num_values - 1;
  const size_t limit = static_cast<size_t>(max_thresholds);
  if (method == std::string("tick") || (method == std::string("auto") && num_gaps <= limit)) {
    if (num_gaps > limit) {
      Log::Fatal("ordinal_threshold_method=tick needs %zu thresholds for %zu distinct labels, more than "
                 "ordinal_num_thresholds=%d. Raise ordinal_num_thresholds or use ordinal_threshold_method=quantile.",
                 num_gaps, num_values, max_thresholds);
    }
    std::vector<label_t> h_unique(num_values);
    CopyFromCUDADeviceToHost<label_t>(h_unique.data(), d_unique_labels.RawDataReadOnly(), num_values, __FILE__,
                                      __LINE__);
    std::vector<double> thresholds;
    thresholds.reserve(num_gaps);
    for (size_t gap = 0; gap < num_gaps; ++gap) {
      thresholds.push_back(OrdinalMidpoint(h_unique.data(), gap));
    }
    return thresholds;
  }

  // Quantile method on GPU
  CUDAVector<int64_t> d_bounds(2);
  FindZeroBoundsKernel<<<1, 1>>>(d_unique_labels.RawDataReadOnly(), static_cast<int64_t>(num_values),
                                 d_bounds.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  int64_t h_bounds[2] = {0, 0};
  CopyFromCUDADeviceToHost<int64_t>(h_bounds, d_bounds.RawDataReadOnly(), 2, __FILE__, __LINE__);
  const int64_t num_negative = h_bounds[0];
  const int64_t first_positive = h_bounds[1];
  const int64_t num_positive = static_cast<int64_t>(num_values) - first_positive;
  const int64_t num_nonzero = num_negative + num_positive;

  GPUCapScratch cap_scratch;
  bool unused_fill = false;
  double unused_cap = 0.0;
  double negative_weight = 0.0;
  double positive_weight = 0.0;
  GPUCapLabelWeights(d_unique_weights.RawDataReadOnly(), num_nonzero, /*mode=*/0, num_negative, first_positive,
                     limit, &cap_scratch, &unused_fill, &unused_cap, &negative_weight, &positive_weight);

  int num_lower = static_cast<int>(std::lround(
      static_cast<double>(max_thresholds) * negative_weight / (negative_weight + positive_weight)));
  if (negative_weight > 0.0 && positive_weight > 0.0) {
    num_lower = std::min(std::max(num_lower, 1), max_thresholds - 1);
  }
  const int num_upper = max_thresholds - num_lower;

  std::vector<double> thresholds;
  const auto add_side = [&](int count, int64_t num_side, bool is_lower) {
    if (count <= 0 || num_side <= 0) {
      return;
    }
    const int64_t inner_gap0 = is_lower ? (num_negative - 1) : (first_positive - 1);
    const bool has_inner_gap = (inner_gap0 >= 0 && inner_gap0 < static_cast<int64_t>(num_gaps));
    bool fill_ones = false;
    double cap = 0.0;
    double side_weight = 0.0;
    double unused_pos = 0.0;
    GPUCapLabelWeights(d_unique_weights.RawDataReadOnly(), num_side, is_lower ? 1 : 2, num_negative, first_positive,
                       static_cast<size_t>(has_inner_gap ? count : count + 1), &cap_scratch, &fill_ones, &cap,
                       &side_weight, &unused_pos);

    CUDAVector<double> d_side_w(static_cast<size_t>(num_side));
    CUDAVector<double> d_seen(static_cast<size_t>(num_side));
    const unsigned int side_blocks = static_cast<unsigned int>(
        std::min<int64_t>((num_side + kOrdinalBlockSize - 1) / kOrdinalBlockSize, 1 << 20));
    BuildSideWeightsKernel<<<side_blocks, kOrdinalBlockSize>>>(
        d_unique_weights.RawDataReadOnly(), num_side, is_lower, num_negative, first_positive, fill_ones, cap,
        d_side_w.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    size_t temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveSum(
        nullptr, temp_bytes, d_side_w.RawDataReadOnly(), d_seen.RawData(), num_side));
    EnsureTempBytes(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::ExclusiveSum(
        d_cub_temp.RawData(), temp_bytes, d_side_w.RawDataReadOnly(), d_seen.RawData(), num_side));

    CUDAVector<double> d_out_mid(static_cast<size_t>(count));
    CUDAVector<uint8_t> d_out_valid(static_cast<size_t>(count));
    const unsigned int step_blocks = static_cast<unsigned int>((count + kOrdinalBlockSize - 1) / kOrdinalBlockSize);
    SelectSideThresholdsKernel<<<step_blocks, kOrdinalBlockSize>>>(
        d_unique_labels.RawDataReadOnly(), d_seen.RawDataReadOnly(), num_side, static_cast<int64_t>(num_gaps),
        is_lower, num_negative, first_positive, count, has_inner_gap, side_weight,
        d_out_mid.RawData(), d_out_valid.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    std::vector<double> h_mid(static_cast<size_t>(count));
    std::vector<uint8_t> h_valid(static_cast<size_t>(count));
    CopyFromCUDADeviceToHost<double>(h_mid.data(), d_out_mid.RawDataReadOnly(), static_cast<size_t>(count), __FILE__,
                                     __LINE__);
    CopyFromCUDADeviceToHost<uint8_t>(h_valid.data(), d_out_valid.RawDataReadOnly(), static_cast<size_t>(count),
                                      __FILE__, __LINE__);
    for (int s = 0; s < count; ++s) {
      if (h_valid[static_cast<size_t>(s)]) {
        thresholds.push_back(h_mid[static_cast<size_t>(s)]);
      }
    }
  };

  add_side(num_lower, num_negative, true);
  add_side(num_upper, num_positive, false);
  std::sort(thresholds.begin(), thresholds.end());
  thresholds.erase(std::unique(thresholds.begin(), thresholds.end()), thresholds.end());

  if (thresholds.size() < 2) {
    CUDAVector<double> d_below(num_values);
    size_t temp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
        nullptr, temp_bytes, d_unique_weights.RawDataReadOnly(), d_below.RawData(), num_values));
    EnsureTempBytes(&d_cub_temp, temp_bytes);
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
        d_cub_temp.RawData(), temp_bytes, d_unique_weights.RawDataReadOnly(), d_below.RawData(), num_values));
    double total = 0.0;
    CopyFromCUDADeviceToHost<double>(&total, d_below.RawDataReadOnly() + (num_values - 1), 1, __FILE__, __LINE__);

    const int gap_blocks = static_cast<int>(std::max<int64_t>(
        1, std::min<int64_t>((static_cast<int64_t>(num_gaps) + kOrdinalBlockSize - 1) / kOrdinalBlockSize, 256)));
    CUDAVector<double> d_best_bal(static_cast<size_t>(gap_blocks));
    CUDAVector<int64_t> d_best_gap(static_cast<size_t>(gap_blocks));
    CUDAVector<double> d_best_mid(static_cast<size_t>(gap_blocks));
    std::vector<double> h_bal(static_cast<size_t>(gap_blocks));
    std::vector<int64_t> h_gap(static_cast<size_t>(gap_blocks));
    std::vector<double> h_mid(static_cast<size_t>(gap_blocks));

    while (thresholds.size() < 2) {
      const bool has_existing = !thresholds.empty();
      const double existing = has_existing ? thresholds[0] : 0.0;
      BestBalanceGapKernel<<<static_cast<unsigned int>(gap_blocks), kOrdinalBlockSize>>>(
          d_unique_labels.RawDataReadOnly(), d_below.RawDataReadOnly(), static_cast<int64_t>(num_gaps), total,
          has_existing, existing, d_best_bal.RawData(), d_best_gap.RawData(), d_best_mid.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      CopyFromCUDADeviceToHost<double>(h_bal.data(), d_best_bal.RawDataReadOnly(), gap_blocks, __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<int64_t>(h_gap.data(), d_best_gap.RawDataReadOnly(), gap_blocks, __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<double>(h_mid.data(), d_best_mid.RawDataReadOnly(), gap_blocks, __FILE__, __LINE__);

      double best_bal = -1.0;
      int64_t best_gap = -1;
      double best_mid = 0.0;
      for (int b = 0; b < gap_blocks; ++b) {
        const size_t idx = static_cast<size_t>(b);
        if (h_bal[idx] > best_bal ||
            (h_bal[idx] == best_bal && h_gap[idx] >= 0 && (best_gap < 0 || h_gap[idx] < best_gap))) {
          best_bal = h_bal[idx];
          best_gap = h_gap[idx];
          best_mid = h_mid[idx];
        }
      }
      thresholds.insert(std::upper_bound(thresholds.begin(), thresholds.end(), best_mid), best_mid);
    }
  }
  return thresholds;
}

void CUDAOrdinalCDFLoss::InitLabelsAndBinStatistics(const Metadata& metadata, data_size_t num_data) {
  if (metadata.has_non_finite_label()) {
    Log::Fatal("objective=ordinal_cdf requires finite labels, got NaN or infinity");
  }
  if (metadata.has_non_finite_weight()) {
    Log::Fatal("objective=ordinal_cdf requires finite weights, got NaN or infinity");
  }
  if (metadata.label_size() != static_cast<size_t>(num_data)) {
    Log::Fatal("objective=ordinal_cdf requires one label per row, got %zu labels for %d rows",
               metadata.label_size(), num_data);
  }
  if (metadata.cuda_metadata() == nullptr) {
    Log::Fatal(
        "CUDA objective requires a Dataset constructed with device_type=\"cuda\". "
        "Pass device=\"cuda\" in the Dataset's params (e.g. flc.Dataset(X, y, params={\"device\": \"cuda\"})).");
  }
  const label_t* d_labels = metadata.cuda_metadata()->cuda_label();
  const label_t* d_weights = metadata.cuda_metadata()->cuda_weights();
  int target_dev = -1;
  if (d_labels != nullptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, d_labels) == cudaSuccess &&
        (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged)) {
      target_dev = attr.device;
    } else {
      cudaGetLastError();
    }
  }
  if (target_dev < 0) {
    CUDASUCCESS_OR_FATAL(cudaGetDevice(&target_dev));
  }
  RestoreCUDADevice restore(target_dev);

  cuda_thresholds_.InitFromHostVector(thresholds_);

  const size_t num_bins = thresholds_.size() + 1;
  std::vector<double> sums(2 * num_bins, 0.0);
  if (num_data <= 0) {
    FinalizeBinStatistics(std::move(sums));
    return;
  }

  CUDAVector<int32_t> d_first_neg(1);
  const int32_t init_neg = std::numeric_limits<int32_t>::max();
  if (d_weights != nullptr) {
    CopyFromHostToCUDADevice<int32_t>(d_first_neg.RawData(), &init_neg, 1, __FILE__, __LINE__);
  }

  // Fixed-order compensated reduction for all bin counts: bit-deterministic across runs and cancellation-resistant.
  const int num_blocks = static_cast<int>(
      (static_cast<int64_t>(num_data) + kOrdinalBinBlockRows - 1) / kOrdinalBinBlockRows);
  CUDAVector<double2> d_block_sums(static_cast<size_t>(num_blocks) * 2 * num_bins);
  if (d_weights == nullptr) {
    OrdinalBinStatsTiledKernel<false><<<static_cast<unsigned int>(num_blocks), kOrdinalBinBlockSize>>>(
        d_labels, nullptr, cuda_thresholds_.RawDataReadOnly(), num_data, num_outputs(),
        static_cast<int>(num_bins), nullptr, d_block_sums.RawData());
  } else {
    OrdinalBinStatsTiledKernel<true><<<static_cast<unsigned int>(num_blocks), kOrdinalBinBlockSize>>>(
        d_labels, d_weights, cuda_thresholds_.RawDataReadOnly(), num_data, num_outputs(),
        static_cast<int>(num_bins), d_first_neg.RawData(), d_block_sums.RawData());
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  if (d_weights != nullptr) {
    int32_t h_first_neg = init_neg;
    CopyFromCUDADeviceToHost<int32_t>(&h_first_neg, d_first_neg.RawDataReadOnly(), 1, __FILE__, __LINE__);
    if (h_first_neg < num_data) {
      label_t bad_w = 0;
      CopyFromCUDADeviceToHost<label_t>(&bad_w, d_weights + h_first_neg, 1, __FILE__, __LINE__);
      Log::Fatal("objective=ordinal_cdf requires non-negative weights, got %g at row %d",
                 static_cast<double>(bad_w), h_first_neg);
    }
  }

  std::vector<double2> h_block_sums(static_cast<size_t>(num_blocks) * 2 * num_bins);
  CopyFromCUDADeviceToHost<double2>(h_block_sums.data(), d_block_sums.RawDataReadOnly(), h_block_sums.size(),
                                    __FILE__, __LINE__);
  std::vector<double2> dd_sums(2 * num_bins, make_double2(0.0, 0.0));
  for (int blk = 0; blk < num_blocks; ++blk) {
    const double2* src = h_block_sums.data() + static_cast<size_t>(blk) * 2 * num_bins;
    for (size_t i = 0; i < 2 * num_bins; ++i) {
      dd_sums[i] = DDAddDDDev(dd_sums[i], src[i]);
    }
  }
  for (size_t i = 0; i < 2 * num_bins; ++i) {
    sums[i] = dd_sums[i].x + dd_sums[i].y;
  }

  FinalizeBinStatistics(std::move(sums));
}

void CUDAOrdinalCDFLoss::LaunchGetGradientsKernel(const double* scores, score_t* gradients,
                                                  score_t* hessians) const {
  if (num_data_ <= 0) {
    return;
  }
  const dim3 grid(static_cast<unsigned int>(CUDABlockCount(num_data_, kOrdinalBlockSize)),
                  static_cast<unsigned int>(std::min(num_outputs(), 65535)));
  if (cuda_weights_ == nullptr) {
    GetGradientsKernel_OrdinalCDF<false><<<grid, kOrdinalBlockSize>>>(
        scores, cuda_labels_, nullptr, cuda_thresholds_.RawDataReadOnly(), num_data_, num_outputs(),
        gradients, hessians);
  } else {
    GetGradientsKernel_OrdinalCDF<true><<<grid, kOrdinalBlockSize>>>(
        scores, cuda_labels_, cuda_weights_, cuda_thresholds_.RawDataReadOnly(), num_data_, num_outputs(),
        gradients, hessians);
  }
}

const double* CUDAOrdinalCDFLoss::LaunchConvertOutputCUDAKernel(const data_size_t num_data, const double* input,
                                                                double* output) const {
  if (num_data > 0) {
    ConvertOutputKernel_OrdinalCDF<<<CUDABlockCount(num_data, kOrdinalBlockSize), kOrdinalBlockSize>>>(
        input, num_data, num_outputs(), num_lower_, output);
  }
  return output;
}

void OrdinalExpectedValueCUDA(const OrdinalCDFLoss& objective, const double* probabilities, int64_t num_rows,
                              double* out, cudaStream_t stream) {
  if (num_rows <= 0) {
    return;
  }
  cudaPointerAttributes attr;
  if (cudaPointerGetAttributes(&attr, probabilities) != cudaSuccess || attr.type != cudaMemoryTypeDevice) {
    cudaGetLastError();
    Log::Fatal("The ordinal_cdf expected value got a pointer that is not CUDA device memory");
  }
  RestoreCUDADevice restore(attr.device);
  CUDAVector<double> coef;
  coef.Resize(objective.coefficients().size());
  // on the caller's stream, so that the kernel sees the coefficients
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(coef.RawData(), objective.coefficients().data(),
                                       objective.coefficients().size() * sizeof(double), cudaMemcpyHostToDevice,
                                       stream));
  const int64_t blocks = std::min<int64_t>((num_rows + kOrdinalBlockSize - 1) / kOrdinalBlockSize, 1 << 20);
  OrdinalExpectedValueKernel<<<static_cast<unsigned int>(blocks), kOrdinalBlockSize, 0, stream>>>(
      probabilities, num_rows, objective.num_outputs(), coef.RawDataReadOnly(), objective.center(), out);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
}

}  // namespace Falcata

#endif  // USE_CUDA
