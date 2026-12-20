/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include "cuda_survival_metric.hpp"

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

constexpr int kSurvMetricBlock = 256;
constexpr int kSurvMaxReduceBlocks = 512;
using CudaAtomicU64 = unsigned long long;  // NOLINT(runtime/int)

__global__ void SurvivalDeterministicSumKernel(const double* __restrict__ block_vals,
                                               const int num_blocks,
                                               double* __restrict__ out_sum) {
  static_assert(kSurvMetricBlock == 256, "Final reduction assumes 8 warps.");
  __shared__ double s_warp[kSurvMetricBlock / 32];
  double acc = 0.0;
  for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += kSurvMetricBlock) {
    acc += block_vals[i];
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    s_warp[warp] = acc;
  }
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (kSurvMetricBlock / 32)) ? s_warp[lane] : 0.0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      *out_sum = v;
    }
  }
}

__global__ void SurvivalDeterministicMaxKernel(const double* __restrict__ block_vals,
                                               const int num_blocks,
                                               double* __restrict__ out_max) {
  static_assert(kSurvMetricBlock == 256, "Final reduction assumes 8 warps.");
  __shared__ double s_warp[kSurvMetricBlock / 32];
  double mx = -1.7976931348623157e308;
  bool has_any = false;
  for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += kSurvMetricBlock) {
    const double v = block_vals[i];
    if (!has_any || v > mx) {
      mx = v;
      has_any = true;
    }
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double ov = __shfl_down_sync(0xffffffffu, mx, off);
    const int oany = __shfl_down_sync(0xffffffffu, has_any ? 1 : 0, off);
    if (oany && (!has_any || ov > mx)) {
      mx = ov;
      has_any = true;
    }
  }
  if (lane == 0) {
    s_warp[warp] = has_any ? mx : -1.7976931348623157e308;
  }
  __syncthreads();
  if (warp == 0) {
    const int kWarps = kSurvMetricBlock / 32;
    double v = (lane < kWarps) ? s_warp[lane] : -1.7976931348623157e308;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const double ov = __shfl_down_sync(0xffffffffu, v, off);
      if (ov > v) {
        v = ov;
      }
    }
    if (lane == 0) {
      *out_max = v;
    }
  }
}

__global__ void AFTNLLBlockKernel(const double* __restrict__ scores,
                                  const label_t* __restrict__ labels,
                                  const label_t* __restrict__ label_upper_bound,
                                  const label_t* __restrict__ weights,
                                  const data_size_t num_data,
                                  const AFTDistType dist,
                                  const double scale,
                                  double* __restrict__ block_sums,
                                  int* __restrict__ has_nonfinite) {
  __shared__ double s_warp[kSurvMetricBlock / 32];
  double acc = 0.0;
  int loc_nf = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<int64_t>(num_data);
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const data_size_t row = static_cast<data_size_t>(i);
    const double w = (weights != nullptr) ? static_cast<double>(weights[row]) : 1.0;
    if (w == 0.0) {
      continue;
    }
    const double s = scores[row];
    if (!isfinite(s)) {
      loc_nf = 1;
      continue;
    }
    double y_lo = 0.0;
    double y_hi = 0.0;
    ResolveAFTBounds(labels, label_upper_bound, row, &y_lo, &y_hi);
    acc += w * AFTLossValue(dist, scale, y_lo, y_hi, s);
  }
  if (loc_nf != 0) {
    atomicOr(has_nonfinite, 1);
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    s_warp[warp] = acc;
  }
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (kSurvMetricBlock / 32)) ? s_warp[lane] : 0.0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      block_sums[blockIdx.x] = v;
    }
  }
}

__global__ void CoxMaxAndFiniteBlockKernel(const double* __restrict__ scores,
                                           const label_t* __restrict__ weights,
                                           const data_size_t num_data,
                                           double* __restrict__ block_max,
                                           int* __restrict__ has_nonfinite) {
  __shared__ double s_warp[kSurvMetricBlock / 32];
  double mx = -1.7976931348623157e308;
  bool has_any = false;
  int loc_nf = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<int64_t>(num_data);
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const double s = scores[i];
    if (!isfinite(s)) {
      loc_nf = 1;
    } else {
      const double w = (weights != nullptr) ? static_cast<double>(weights[i]) : 1.0;
      if (w > 0.0 && (!has_any || s > mx)) {
        mx = s;
        has_any = true;
      }
    }
  }
  if (loc_nf != 0) {
    atomicOr(has_nonfinite, 1);
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double ov = __shfl_down_sync(0xffffffffu, mx, off);
    const int oany = __shfl_down_sync(0xffffffffu, has_any ? 1 : 0, off);
    if (oany && (!has_any || ov > mx)) {
      mx = ov;
      has_any = true;
    }
  }
  if (lane == 0) {
    s_warp[warp] = has_any ? mx : -1.7976931348623157e308;
  }
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (kSurvMetricBlock / 32)) ? s_warp[lane] : -1.7976931348623157e308;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const double ov = __shfl_down_sync(0xffffffffu, v, off);
      if (ov > v) {
        v = ov;
      }
    }
    if (lane == 0) {
      block_max[blockIdx.x] = v;
    }
  }
}

__global__ void CoxRevExpKernel(const double* __restrict__ scores,
                                const double* __restrict__ d_s_max,
                                const int* __restrict__ d_has_nonfinite,
                                const data_size_t* __restrict__ sort_order,
                                const double* __restrict__ sorted_w,
                                const data_size_t num_data,
                                double* __restrict__ rev_exp_s) {
  const data_size_t r = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_data) {
    return;
  }
  if (*d_has_nonfinite != 0) {
    rev_exp_s[num_data - 1 - r] = 0.0;
    return;
  }
  const double w = sorted_w[r];
  if (w == 0.0) {
    rev_exp_s[num_data - 1 - r] = 0.0;
    return;
  }
  const data_size_t row = sort_order[r];
  const double shifted = scores[row] - *d_s_max;
  const double es = (shifted < -745.0) ? 0.0 : (w * exp(shifted));
  rev_exp_s[num_data - 1 - r] = es;
}

__global__ void CoxNLLBlockKernel(const double* __restrict__ scores,
                                  const double* __restrict__ d_s_max,
                                  const int* __restrict__ d_has_nonfinite,
                                  const data_size_t* __restrict__ sort_order,
                                  const data_size_t* __restrict__ tie_first,
                                  const double* __restrict__ sorted_event_w,
                                  const double* __restrict__ rev_risk_sum,
                                  const data_size_t num_data,
                                  double* __restrict__ block_sums) {
  __shared__ double s_warp[kSurvMetricBlock / 32];
  double acc = 0.0;
  if (*d_has_nonfinite == 0) {
    const double s_max = *d_s_max;
    for (int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         r < static_cast<int64_t>(num_data);
         r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      const double ev_w = sorted_event_w[r];
      if (ev_w > 0.0) {
        const data_size_t row = sort_order[r];
        const double s = scores[row];
        const double risk = rev_risk_sum[num_data - 1 - tie_first[r]];
        const double denom = (risk > 1e-300) ? risk : 1e-300;
        acc += ev_w * (log(denom) + s_max - s);
      }
    }
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    s_warp[warp] = acc;
  }
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (kSurvMetricBlock / 32)) ? s_warp[lane] : 0.0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      block_sums[blockIdx.x] = v;
    }
  }
}

__device__ __forceinline__ uint64_t DoubleToSortableU64(double x) {
  if (x == 0.0) {
    x = 0.0;  // normalize -0.0 to +0.0 so ties match CPU exactly
  }
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
  const uint64_t mask = (bits >> 63) ? 0xffffffffffffffffULL : 0x8000000000000000ULL;
  return bits ^ mask;
}

__global__ void CheckAllScoresFiniteKernel(const double* __restrict__ scores,
                                           const data_size_t num_data,
                                           int* __restrict__ out_nonfinite) {
  int nf = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < static_cast<int64_t>(num_data);
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (!isfinite(scores[i])) {
      nf = 1;
    }
  }
  if (nf != 0) {
    atomicOr(out_nonfinite, 1);
  }
}

__global__ void CIndexBuildRiskKeysKernel(const double* __restrict__ scores,
                                          const data_size_t* __restrict__ rows,
                                          const data_size_t active_n,
                                          const int is_risk,
                                          uint64_t* __restrict__ out_keys) {
  const data_size_t p = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= active_n) {
    return;
  }
  const double s = scores[rows[p]];
  const double r = (is_risk != 0) ? s : -s;
  out_keys[p] = isfinite(r) ? DoubleToSortableU64(r) : 0ULL;
}

__global__ void CIndexCheckTieKernel(const uint64_t* __restrict__ sorted_keys,
                                     const data_size_t active_n,
                                     int* __restrict__ out_has_tie) {
  const int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x + 1;
  if (p < static_cast<int64_t>(active_n) && sorted_keys[p] == sorted_keys[p - 1]) {
    atomicOr(out_has_tie, 1);
  }
}

struct CIndexSegCountsAdd {
  __host__ __device__ __forceinline__ CIndexSegCounts operator()(
      const CIndexSegCounts& a, const CIndexSegCounts& b) const {
    return {a.c0 + b.c0, a.c1 + b.c1, a.lg1 + b.lg1};
  }
};

__global__ void CIndexBitFlagsKernel(const uint64_t* __restrict__ cur_meta,
                                     const data_size_t active_n,
                                     const int bit_pos,
                                     CIndexSegCounts* __restrict__ out_counts) {
  const data_size_t p = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= active_n) {
    return;
  }
  const uint64_t meta = cur_meta[p];
  const uint32_t bit = static_cast<uint32_t>((meta >> (2 + bit_pos)) & 1ULL);
  const uint32_t lg = static_cast<uint32_t>(meta & 1ULL);
  out_counts[p] = {1u - bit, bit, (bit != 0u && lg != 0u) ? 1u : 0u};
}

__global__ void CIndexSegZerosKernel(const uint32_t* __restrict__ cur_seg,
                                     const CIndexSegCounts* __restrict__ scan_out,
                                     const data_size_t active_n,
                                     uint32_t* __restrict__ seg_zeros) {
  const data_size_t p = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= active_n) {
    return;
  }
  const uint32_t s0 = cur_seg[p];
  if (p == active_n - 1 || cur_seg[p + 1] != s0) {
    seg_zeros[s0] = scan_out[p].c0;
  }
}

template <bool kScatterNext>
__global__ void CIndexScatterAndCountKernel(const uint64_t* __restrict__ cur_meta,
                                            const uint32_t* __restrict__ cur_seg,
                                            const CIndexSegCounts* __restrict__ scan_out,
                                            const uint32_t* __restrict__ seg_zeros,
                                            const data_size_t active_n,
                                            const int bit_pos,
                                            uint64_t* __restrict__ next_meta,
                                            uint32_t* __restrict__ next_seg,
                                            CudaAtomicU64* __restrict__ out_pair_count) {
  static_assert(kSurvMetricBlock == 256, "Block reduction assumes 8 warps.");
  __shared__ CudaAtomicU64 s_warp[kSurvMetricBlock / 32];
  CudaAtomicU64 loc_cnt = 0ULL;

  const data_size_t p = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p < active_n) {
    const uint64_t meta = cur_meta[p];
    const uint32_t bit = static_cast<uint32_t>((meta >> (2 + bit_pos)) & 1ULL);
    const uint32_t ev = static_cast<uint32_t>((meta >> 1) & 1ULL);
    const CIndexSegCounts sc = scan_out[p];
    if (bit == 0u) {
      if (ev != 0u) {
        loc_cnt = static_cast<CudaAtomicU64>(sc.lg1);
      }
      if (kScatterNext) {
        const uint32_t s0 = cur_seg[p];
        const uint32_t dst = s0 + (sc.c0 - 1u);
        next_meta[dst] = meta;
        next_seg[dst] = s0;
      }
    } else if (kScatterNext) {
      const uint32_t s0 = cur_seg[p];
      const uint32_t z = seg_zeros[s0];
      const uint32_t dst = s0 + z + (sc.c1 - 1u);
      next_meta[dst] = meta;
      next_seg[dst] = s0 + z;
    }
  }

  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    loc_cnt += __shfl_down_sync(0xffffffffu, loc_cnt, off);
  }
  if (lane == 0) {
    s_warp[warp] = loc_cnt;
  }
  __syncthreads();
  if (warp == 0) {
    CudaAtomicU64 v = (lane < (kSurvMetricBlock / 32)) ? s_warp[lane] : 0ULL;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0 && v > 0ULL) {
      atomicAdd(out_pair_count, v);
    }
  }
}

}  // namespace

void CUDAAFTNLLMetric::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<AFTNLLMetric>::Init(metadata, num_data);
  cuda_label_upper_bound_ = metadata.cuda_metadata()->cuda_label_upper_bound();
  CHECK((metadata.label_upper_bound() == nullptr) == (cuda_label_upper_bound_ == nullptr));
  const int blocks = std::max(1, std::min(kSurvMaxReduceBlocks, CUDABlockCount(num_data_, kSurvMetricBlock)));
  cuda_block_sums_.ResizeDiscard(static_cast<size_t>(blocks));
  cuda_result_.ResizeDiscard(1);
  cuda_has_nonfinite_.ResizeDiscard(1);
}

std::vector<double> CUDAAFTNLLMetric::Eval(const double* score, const ObjectiveFunction*) const {
  if (num_data_ <= 0 || sum_weights_ <= 0.0) {
    return {0.0};
  }
  SetCUDAMemory<int>(cuda_has_nonfinite_.RawData(), 0, 1, __FILE__, __LINE__);
  const int blocks = std::min(kSurvMaxReduceBlocks, CUDABlockCount(num_data_, kSurvMetricBlock));
  AFTNLLBlockKernel<<<blocks, kSurvMetricBlock>>>(
      score, cuda_labels_, cuda_label_upper_bound_, cuda_weights_, num_data_,
      dist_, scale_, cuda_block_sums_.RawData(), cuda_has_nonfinite_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  SurvivalDeterministicSumKernel<<<1, kSurvMetricBlock>>>(
      cuda_block_sums_.RawDataReadOnly(), blocks, cuda_result_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  int has_nf = 0;
  double sum_loss = 0.0;
  CopyFromCUDADeviceToHost<int>(&has_nf, cuda_has_nonfinite_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<double>(&sum_loss, cuda_result_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  if (has_nf != 0) {
    return {std::numeric_limits<double>::quiet_NaN()};
  }
  return {sum_loss / sum_weights_};
}

void CUDACoxNLLMetric::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<CoxNLLMetric>::Init(metadata, num_data);
  if (num_data_ <= 0) {
    return;
  }
  cuda_sort_order_.InitFromHostVector(sort_order_);
  cuda_tie_first_.InitFromHostVector(tie_first_);
  cuda_sorted_w_.InitFromHostVector(sorted_w_);
  cuda_sorted_event_w_.InitFromHostVector(sorted_event_w_);

  const int blocks = std::max(1, std::min(kSurvMaxReduceBlocks, CUDABlockCount(num_data_, kSurvMetricBlock)));
  cuda_block_buf_.ResizeDiscard(static_cast<size_t>(blocks));
  cuda_s_max_.ResizeDiscard(1);
  cuda_rev_exp_s_.ResizeDiscard(static_cast<size_t>(num_data_));
  cuda_rev_risk_sum_.ResizeDiscard(static_cast<size_t>(num_data_));
  cuda_nll_sum_.ResizeDiscard(1);
  cuda_has_nonfinite_.ResizeDiscard(1);

  size_t bytes = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
      nullptr, bytes, cuda_rev_exp_s_.RawData(), cuda_rev_risk_sum_.RawData(), num_data_));
  cub_tmp_bytes_ = std::max<size_t>(1, bytes);
  cuda_cub_tmp_.ResizeDiscard(cub_tmp_bytes_);
}

std::vector<double> CUDACoxNLLMetric::Eval(const double* score, const ObjectiveFunction*) const {
  if (num_data_ <= 0 || sum_event_w_ <= 0.0) {
    return {0.0};
  }
  SetCUDAMemory<int>(cuda_has_nonfinite_.RawData(), 0, 1, __FILE__, __LINE__);
  const int red_blocks = std::min(kSurvMaxReduceBlocks, CUDABlockCount(num_data_, kSurvMetricBlock));
  CoxMaxAndFiniteBlockKernel<<<red_blocks, kSurvMetricBlock>>>(
      score, cuda_weights_, num_data_, cuda_block_buf_.RawData(), cuda_has_nonfinite_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  SurvivalDeterministicMaxKernel<<<1, kSurvMetricBlock>>>(
      cuda_block_buf_.RawDataReadOnly(), red_blocks, cuda_s_max_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  const int row_blocks = CUDABlockCount(num_data_, kSurvMetricBlock);
  CoxRevExpKernel<<<row_blocks, kSurvMetricBlock>>>(
      score, cuda_s_max_.RawDataReadOnly(), cuda_has_nonfinite_.RawDataReadOnly(),
      cuda_sort_order_.RawDataReadOnly(), cuda_sorted_w_.RawDataReadOnly(),
      num_data_, cuda_rev_exp_s_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  size_t tmp_bytes = cub_tmp_bytes_;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
      cuda_cub_tmp_.RawData(), tmp_bytes,
      cuda_rev_exp_s_.RawData(), cuda_rev_risk_sum_.RawData(), num_data_));

  CoxNLLBlockKernel<<<red_blocks, kSurvMetricBlock>>>(
      score, cuda_s_max_.RawDataReadOnly(), cuda_has_nonfinite_.RawDataReadOnly(),
      cuda_sort_order_.RawDataReadOnly(), cuda_tie_first_.RawDataReadOnly(),
      cuda_sorted_event_w_.RawDataReadOnly(), cuda_rev_risk_sum_.RawDataReadOnly(),
      num_data_, cuda_block_buf_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  SurvivalDeterministicSumKernel<<<1, kSurvMetricBlock>>>(
      cuda_block_buf_.RawDataReadOnly(), red_blocks, cuda_nll_sum_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  int has_nf = 0;
  double nll = 0.0;
  CopyFromCUDADeviceToHost<int>(&has_nf, cuda_has_nonfinite_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<double>(&nll, cuda_nll_sum_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  if (has_nf != 0) {
    return {std::numeric_limits<double>::quiet_NaN()};
  }
  return {nll / sum_event_w_};
}

void CUDACIndexMetric::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<CIndexMetric>::Init(metadata, num_data);
  active_n_ = 0;
  num_time_bits_ = 0;
  total_comparable_ = 0;
  cuda_flags_.ResizeDiscard(2);
  if (num_data_ <= 1) {
    return;
  }

  // Collect active rows (event or positive survival lower bound) and compress distinct times into 0..T-1.
  std::vector<double> uniq_times;
  uniq_times.reserve(static_cast<size_t>(num_data_));
  std::vector<data_size_t> active_rows;
  active_rows.reserve(static_cast<size_t>(num_data_));
  for (data_size_t i = 0; i < num_data_; ++i) {
    if (event_[static_cast<size_t>(i)] != 0 || can_be_longer_[static_cast<size_t>(i)] != 0) {
      active_rows.push_back(i);
      uniq_times.push_back(time_[static_cast<size_t>(i)]);
    }
  }
  active_n_ = static_cast<data_size_t>(active_rows.size());
  if (active_n_ <= 1) {
    return;
  }

  std::sort(uniq_times.begin(), uniq_times.end());
  uniq_times.erase(std::unique(uniq_times.begin(), uniq_times.end()), uniq_times.end());
  const size_t num_times = uniq_times.size();
  if (num_times <= 1) {
    return;  // all observations have identical time -> zero comparable pairs
  }

  std::vector<uint32_t> row_tr(static_cast<size_t>(active_n_), 0u);
  std::vector<int64_t> longer_at_tr(num_times, 0);
  std::vector<int64_t> events_at_tr(num_times, 0);
  for (data_size_t p = 0; p < active_n_; ++p) {
    const data_size_t row = active_rows[static_cast<size_t>(p)];
    const uint32_t tr = static_cast<uint32_t>(
        std::lower_bound(uniq_times.begin(), uniq_times.end(), time_[static_cast<size_t>(row)]) -
        uniq_times.begin());
    row_tr[static_cast<size_t>(p)] = tr;
    if (can_be_longer_[static_cast<size_t>(row)] != 0) {
      ++longer_at_tr[static_cast<size_t>(tr)];
    }
    if (event_[static_cast<size_t>(row)] != 0) {
      ++events_at_tr[static_cast<size_t>(tr)];
    }
  }

  int64_t suffix_longer = 0;
  for (size_t tr = num_times; tr-- > 0;) {
    total_comparable_ += events_at_tr[tr] * suffix_longer;
    suffix_longer += longer_at_tr[tr];
  }
  if (total_comparable_ <= 0) {
    return;
  }

  uint32_t max_tr = static_cast<uint32_t>(num_times - 1);
  num_time_bits_ = 0;
  while (max_tr > 0u) {
    ++num_time_bits_;
    max_tr >>= 1;
  }

  // Pre-sort active rows by time_rank ASC and DESC once so stable CUB radix sort on risk_key yields
  // exact (risk ASC, time ASC) for strict concordant pairs and (risk ASC, time DESC) for concordant + tied!
  std::vector<data_size_t> perm(static_cast<size_t>(active_n_));
  for (data_size_t p = 0; p < active_n_; ++p) {
    perm[static_cast<size_t>(p)] = p;
  }
  std::stable_sort(perm.begin(), perm.end(), [&row_tr](data_size_t a, data_size_t b) {
    return row_tr[static_cast<size_t>(a)] < row_tr[static_cast<size_t>(b)];
  });
  std::vector<data_size_t> h_asc_rows(static_cast<size_t>(active_n_));
  std::vector<uint64_t> h_asc_meta(static_cast<size_t>(active_n_));
  std::vector<data_size_t> h_desc_rows(static_cast<size_t>(active_n_));
  std::vector<uint64_t> h_desc_meta(static_cast<size_t>(active_n_));
  for (data_size_t p = 0; p < active_n_; ++p) {
    const data_size_t idx_asc = perm[static_cast<size_t>(p)];
    const data_size_t row_a = active_rows[static_cast<size_t>(idx_asc)];
    h_asc_rows[static_cast<size_t>(p)] = row_a;
    h_asc_meta[static_cast<size_t>(p)] =
        (static_cast<uint64_t>(row_tr[static_cast<size_t>(idx_asc)]) << 2) |
        (static_cast<uint64_t>(event_[static_cast<size_t>(row_a)] != 0 ? 1u : 0u) << 1) |
        static_cast<uint64_t>(can_be_longer_[static_cast<size_t>(row_a)] != 0 ? 1u : 0u);

    const data_size_t idx_desc = perm[static_cast<size_t>(active_n_ - 1 - p)];
    const data_size_t row_d = active_rows[static_cast<size_t>(idx_desc)];
    h_desc_rows[static_cast<size_t>(p)] = row_d;
    h_desc_meta[static_cast<size_t>(p)] =
        (static_cast<uint64_t>(row_tr[static_cast<size_t>(idx_desc)]) << 2) |
        (static_cast<uint64_t>(event_[static_cast<size_t>(row_d)] != 0 ? 1u : 0u) << 1) |
        static_cast<uint64_t>(can_be_longer_[static_cast<size_t>(row_d)] != 0 ? 1u : 0u);
  }

  cuda_asc_rows_.InitFromHostVector(h_asc_rows);
  cuda_asc_meta_.InitFromHostVector(h_asc_meta);
  cuda_desc_rows_.InitFromHostVector(h_desc_rows);
  cuda_desc_meta_.InitFromHostVector(h_desc_meta);

  const size_t an = static_cast<size_t>(active_n_);
  cuda_keys_in_.ResizeDiscard(an);
  cuda_keys_out_.ResizeDiscard(an);
  cuda_vals_out_.ResizeDiscard(an);
  cuda_meta_buf_a_.ResizeDiscard(an);
  cuda_meta_buf_b_.ResizeDiscard(an);
  cuda_seg_a_.ResizeDiscard(an);
  cuda_seg_b_.ResizeDiscard(an);
  cuda_seg_zeros_.ResizeDiscard(an);
  cuda_counts_in_.ResizeDiscard(an);
  cuda_counts_out_.ResizeDiscard(an);
  cuda_pair_count_.ResizeDiscard(1);

  size_t sort_bytes = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
      nullptr, sort_bytes,
      cuda_keys_in_.RawData(), cuda_keys_out_.RawData(),
      cuda_asc_meta_.RawDataReadOnly(), cuda_vals_out_.RawData(), active_n_));
  size_t scan_bytes = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScanByKey(
      nullptr, scan_bytes,
      cuda_seg_a_.RawDataReadOnly(), cuda_counts_in_.RawDataReadOnly(), cuda_counts_out_.RawData(),
      CIndexSegCountsAdd(), active_n_));
  cub_tmp_bytes_ = std::max<size_t>(1, std::max(sort_bytes, scan_bytes));
  cuda_cub_tmp_.ResizeDiscard(cub_tmp_bytes_);
}

uint64_t CUDACIndexMetric::CountDominatedGPU(const uint64_t* sorted_meta) const {
  if (active_n_ <= 1 || num_time_bits_ <= 0) {
    return 0ULL;
  }
  const size_t an = static_cast<size_t>(active_n_);
  CopyFromCUDADeviceToCUDADevice<uint64_t>(cuda_meta_buf_a_.RawData(), sorted_meta, an, __FILE__, __LINE__);
  SetCUDAMemory<uint32_t>(cuda_seg_a_.RawData(), 0, an, __FILE__, __LINE__);
  SetCUDAMemory<uint64_t>(cuda_pair_count_.RawData(), 0, 1, __FILE__, __LINE__);

  uint64_t* cur_meta = cuda_meta_buf_a_.RawData();
  uint64_t* next_meta = cuda_meta_buf_b_.RawData();
  uint32_t* cur_seg = cuda_seg_a_.RawData();
  uint32_t* next_seg = cuda_seg_b_.RawData();
  const int blocks = CUDABlockCount(active_n_, kSurvMetricBlock);

  for (int b = num_time_bits_ - 1; b >= 0; --b) {
    CIndexBitFlagsKernel<<<blocks, kSurvMetricBlock>>>(cur_meta, active_n_, b, cuda_counts_in_.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    size_t tmp_bytes = cub_tmp_bytes_;
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScanByKey(
        cuda_cub_tmp_.RawData(), tmp_bytes,
        cur_seg, cuda_counts_in_.RawDataReadOnly(), cuda_counts_out_.RawData(),
        CIndexSegCountsAdd(), active_n_));

    if (b > 0) {
      CIndexSegZerosKernel<<<blocks, kSurvMetricBlock>>>(
          cur_seg, cuda_counts_out_.RawDataReadOnly(), active_n_, cuda_seg_zeros_.RawData());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      CIndexScatterAndCountKernel<true><<<blocks, kSurvMetricBlock>>>(
          cur_meta, cur_seg, cuda_counts_out_.RawDataReadOnly(), cuda_seg_zeros_.RawDataReadOnly(),
          active_n_, b, next_meta, next_seg,
          reinterpret_cast<CudaAtomicU64*>(cuda_pair_count_.RawData()));
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      std::swap(cur_meta, next_meta);
      std::swap(cur_seg, next_seg);
    } else {
      CIndexScatterAndCountKernel<false><<<blocks, kSurvMetricBlock>>>(
          cur_meta, cur_seg, cuda_counts_out_.RawDataReadOnly(), nullptr,
          active_n_, b, nullptr, nullptr,
          reinterpret_cast<CudaAtomicU64*>(cuda_pair_count_.RawData()));
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
    }
  }

  uint64_t h_count = 0ULL;
  CopyFromCUDADeviceToHost<uint64_t>(&h_count, cuda_pair_count_.RawDataReadOnly(), 1, __FILE__, __LINE__);
  return h_count;
}

std::vector<double> CUDACIndexMetric::Eval(const double* score, const ObjectiveFunction* objective) const {
  if (num_data_ <= 1) {
    return {0.5};
  }
  SetCUDAMemory<int>(cuda_flags_.RawData(), 0, 2, __FILE__, __LINE__);
  const int all_blocks = std::min(kSurvMaxReduceBlocks, CUDABlockCount(num_data_, kSurvMetricBlock));
  CheckAllScoresFiniteKernel<<<all_blocks, kSurvMetricBlock>>>(score, num_data_, cuda_flags_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  if (total_comparable_ <= 0 || active_n_ <= 1) {
    int has_nf = 0;
    CopyFromCUDADeviceToHost<int>(&has_nf, cuda_flags_.RawDataReadOnly(), 1, __FILE__, __LINE__);
    if (has_nf != 0) {
      return {std::numeric_limits<double>::quiet_NaN()};
    }
    return {0.5};
  }

  const bool is_risk = (objective != nullptr)
                           ? (std::string(objective->GetName()) == std::string("survival_cox"))
                           : higher_score_is_higher_risk_;
  const int act_blocks = CUDABlockCount(active_n_, kSurvMetricBlock);

  // Pass 1: stable sort by (risk ASC, time_rank ASC) -> exact strictly-concordant pair count.
  CIndexBuildRiskKeysKernel<<<act_blocks, kSurvMetricBlock>>>(
      score, cuda_asc_rows_.RawDataReadOnly(), active_n_, is_risk ? 1 : 0, cuda_keys_in_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  size_t tmp_bytes = cub_tmp_bytes_;
  CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
      cuda_cub_tmp_.RawData(), tmp_bytes,
      cuda_keys_in_.RawDataReadOnly(), cuda_keys_out_.RawData(),
      cuda_asc_meta_.RawDataReadOnly(), cuda_vals_out_.RawData(), active_n_));

  CIndexCheckTieKernel<<<act_blocks, kSurvMetricBlock>>>(
      cuda_keys_out_.RawDataReadOnly(), active_n_, cuda_flags_.RawData() + 1);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  int flags[2] = {0, 0};
  CopyFromCUDADeviceToHost<int>(flags, cuda_flags_.RawDataReadOnly(), 2, __FILE__, __LINE__);
  if (flags[0] != 0) {
    return {std::numeric_limits<double>::quiet_NaN()};
  }

  const uint64_t concordant = CountDominatedGPU(cuda_vals_out_.RawDataReadOnly());
  if (flags[1] == 0) {
    return {static_cast<double>(concordant) / static_cast<double>(total_comparable_)};
  }

  // Pass 2 (only when risk ties exist): stable sort by (risk ASC, time_rank DESC) -> concordant + tied_risk.
  CIndexBuildRiskKeysKernel<<<act_blocks, kSurvMetricBlock>>>(
      score, cuda_desc_rows_.RawDataReadOnly(), active_n_, is_risk ? 1 : 0, cuda_keys_in_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  tmp_bytes = cub_tmp_bytes_;
  CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
      cuda_cub_tmp_.RawData(), tmp_bytes,
      cuda_keys_in_.RawDataReadOnly(), cuda_keys_out_.RawData(),
      cuda_desc_meta_.RawDataReadOnly(), cuda_vals_out_.RawData(), active_n_));

  const uint64_t concordant_plus_tied = CountDominatedGPU(cuda_vals_out_.RawDataReadOnly());
  return {0.5 * (static_cast<double>(concordant) + static_cast<double>(concordant_plus_tied)) /
          static_cast<double>(total_comparable_)};
}

}  // namespace Falcata

#endif  // USE_CUDA
