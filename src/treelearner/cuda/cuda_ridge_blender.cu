/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <Falcata/utils/ridge_blender.hpp>

namespace Falcata {

namespace {

constexpr int kRidgeBlockSize = 256;
constexpr int kRidgeSmemMaxK = 48;  // 48 * 49 / 2 = 1176 doubles (~9.4 KB smem)

inline bool IsDevicePointer(const void* ptr) {
  if (ptr == nullptr) {
    return false;
  }
  cudaPointerAttributes attr{};
  const cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged;
}

inline __device__ double WarpReduceSum(double val) {
  for (int mask = 16; mask > 0; mask >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, mask);
  }
  return val;
}

// Fast shared-memory block-reduced sufficient-statistics kernel for K <= kRidgeSmemMaxK.
// Grid: (num_blocks_x, num_folds). Each block handles strided rows r = f + (bx * blockDim.x + tid) * n_folds,
// so all threads in a block accumulate into the SAME fold f with zero inter-fold traffic.
// Uses warp-shuffle pre-reduction so only lane 0 updates shared memory (32x fewer FP64 atomics).
__global__ void RidgeFoldStatsSmemKernel(const double* __restrict__ member_preds,
                                         const double* __restrict__ y,
                                         const double* __restrict__ sample_weight,
                                         const double* __restrict__ p_ref,
                                         const double y_ref,
                                         const int64_t num_rows,
                                         const int k,
                                         const int n_folds,
                                         double* __restrict__ out_ws,
                                         double* __restrict__ out_ys,
                                         double* __restrict__ out_ysq,
                                         double* __restrict__ out_ps,
                                         double* __restrict__ out_rhs,
                                         double* __restrict__ out_gram,
                                         int* __restrict__ out_err) {
  extern __shared__ double smem[];
  const int num_pairs = (k * (k + 1)) / 2;
  // Shared memory layout: [s_ps: k][s_rhs: k][s_gram_tri: num_pairs][s_red: 3 * kRidgeBlockSize]
  double* s_ps = smem;
  double* s_rhs = s_ps + k;
  double* s_tri = s_rhs + k;
  double* s_red_ws = s_tri + num_pairs;
  double* s_red_ys = s_red_ws + kRidgeBlockSize;
  double* s_red_ysq = s_red_ys + kRidgeBlockSize;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int f = static_cast<int>(blockIdx.y);
  for (int idx = tid; idx < k; idx += kRidgeBlockSize) {
    s_ps[idx] = 0.0;
    s_rhs[idx] = 0.0;
  }
  for (int idx = tid; idx < num_pairs; idx += kRidgeBlockSize) {
    s_tri[idx] = 0.0;
  }
  __syncthreads();

  double l_ws = 0.0;
  double l_ys = 0.0;
  double l_ysq = 0.0;
  int l_err = 0;

  const int64_t fold_rows = (num_rows > f) ? ((num_rows - 1 - f) / n_folds + 1) : 0;
  const int64_t step = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const int64_t start = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + tid;
  const int64_t num_iters = (fold_rows > static_cast<int64_t>(blockIdx.x) * blockDim.x)
                                ? ((fold_rows - static_cast<int64_t>(blockIdx.x) * blockDim.x + step - 1) / step)
                                : 0;
  for (int64_t iter = 0; iter < num_iters; ++iter) {
    const int64_t idx = start + iter * step;
    const int64_t r = static_cast<int64_t>(f) + idx * static_cast<int64_t>(n_folds);
    bool valid = (r < num_rows);
    double yr = 0.0;
    double wr = 0.0;
    const double* row = nullptr;
    if (valid) {
      yr = __ldg(y + r);
      if (!isfinite(yr)) {
        l_err |= 2;
        valid = false;
      }
    }
    if (valid) {
      wr = (sample_weight != nullptr) ? __ldg(sample_weight + r) : 1.0;
      if (!isfinite(wr) || wr < 0.0) {
        l_err |= 4;
        valid = false;
      }
    }
    if (valid) {
      row = member_preds + static_cast<size_t>(r) * static_cast<size_t>(k);
      for (int j = 0; j < k; ++j) {
        if (!isfinite(__ldg(row + j))) {
          l_err |= 1;
          valid = false;
          break;
        }
      }
    }
    if (!valid || wr == 0.0) {
      wr = 0.0;
      yr = 0.0;
      valid = false;
    } else {
      yr -= y_ref;
      l_ws += wr;
      const double wyr = wr * yr;
      l_ys += wyr;
      l_ysq += wyr * yr;
    }

    int pair_idx = 0;
    for (int i = 0; i < k; ++i) {
      const double pri = (p_ref != nullptr) ? __ldg(p_ref + i) : 0.0;
      const double pi = valid ? (__ldg(row + i) - pri) : 0.0;
      const double wpi = wr * pi;
      const double sum_ps = WarpReduceSum(wpi);
      const double sum_rhs = WarpReduceSum(wpi * yr);
      if (lane == 0) {
        if (sum_ps != 0.0) atomicAdd(&s_ps[i], sum_ps);
        if (sum_rhs != 0.0) atomicAdd(&s_rhs[i], sum_rhs);
      }
      for (int j = i; j < k; ++j) {
        const double pj = (j == i) ? pi : (valid ? (__ldg(row + j) - ((p_ref != nullptr) ? __ldg(p_ref + j) : 0.0)) : 0.0);
        const double sum_g = WarpReduceSum(wpi * pj);
        if (lane == 0 && sum_g != 0.0) {
          atomicAdd(&s_tri[pair_idx], sum_g);
        }
        ++pair_idx;
      }
    }
  }

  if (l_err != 0) {
    atomicOr(out_err, l_err);
  }
  s_red_ws[tid] = l_ws;
  s_red_ys[tid] = l_ys;
  s_red_ysq[tid] = l_ysq;
  __syncthreads();

  for (int off = kRidgeBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_red_ws[tid] += s_red_ws[tid + off];
      s_red_ys[tid] += s_red_ys[tid + off];
      s_red_ysq[tid] += s_red_ysq[tid + off];
    }
    __syncthreads();
  }

  if (tid == 0) {
    atomicAdd(&out_ws[f], s_red_ws[0]);
    atomicAdd(&out_ys[f], s_red_ys[0]);
    atomicAdd(&out_ysq[f], s_red_ysq[0]);
  }
  double* g_ps = out_ps + static_cast<size_t>(f) * static_cast<size_t>(k);
  double* g_rhs = out_rhs + static_cast<size_t>(f) * static_cast<size_t>(k);
  for (int i = tid; i < k; i += kRidgeBlockSize) {
    atomicAdd(&g_ps[i], s_ps[i]);
    atomicAdd(&g_rhs[i], s_rhs[i]);
  }
  double* g_gram = out_gram + static_cast<size_t>(f) * static_cast<size_t>(k) * static_cast<size_t>(k);
  for (int idx = tid; idx < num_pairs; idx += kRidgeBlockSize) {
    // Decode upper-triangle pair index -> (i, j)
    // Using exact triangular root: i = floor((2k + 1 - sqrt((2k + 1)^2 - 8 * idx)) / 2)
    const double b = static_cast<double>(2 * k + 1);
    int i = static_cast<int>(floor((b - sqrt(b * b - 8.0 * static_cast<double>(idx))) * 0.5));
    while (i > 0 && (i * (2 * k - i + 1)) / 2 > idx) {
      --i;
    }
    while (i + 1 < k && ((i + 1) * (2 * k - i)) / 2 <= idx) {
      ++i;
    }
    const int row_start = (i * (2 * k - i + 1)) / 2;
    const int j = i + (idx - row_start);
    atomicAdd(&g_gram[static_cast<size_t>(i) * k + j], s_tri[idx]);
  }
}

// Arbitrary-K fallback kernel (no shared-memory K limit):
// Pass A: scalars + p_sum + rhs + finiteness check, Grid (num_blocks_x, n_folds).
__global__ void RidgeFoldLinearStatsKernel(const double* __restrict__ member_preds,
                                           const double* __restrict__ y,
                                           const double* __restrict__ sample_weight,
                                           const double* __restrict__ p_ref,
                                           const double y_ref,
                                           const int64_t num_rows,
                                           const int k,
                                           const int n_folds,
                                           double* __restrict__ out_ws,
                                           double* __restrict__ out_ys,
                                           double* __restrict__ out_ysq,
                                           double* __restrict__ out_ps,
                                           double* __restrict__ out_rhs,
                                           int* __restrict__ out_err) {
  __shared__ double s_ws[kRidgeBlockSize];
  __shared__ double s_ys[kRidgeBlockSize];
  __shared__ double s_ysq[kRidgeBlockSize];
  const int tid = static_cast<int>(threadIdx.x);
  const int f = static_cast<int>(blockIdx.y);
  double l_ws = 0.0;
  double l_ys = 0.0;
  double l_ysq = 0.0;
  int l_err = 0;

  double* g_ps = out_ps + static_cast<size_t>(f) * static_cast<size_t>(k);
  double* g_rhs = out_rhs + static_cast<size_t>(f) * static_cast<size_t>(k);

  const int64_t step = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const int64_t start = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + tid;
  for (int64_t idx = start;; idx += step) {
    const int64_t r = static_cast<int64_t>(f) + idx * static_cast<int64_t>(n_folds);
    if (r >= num_rows) {
      break;
    }
    const double yr_raw = __ldg(y + r);
    if (!isfinite(yr_raw)) {
      l_err |= 2;
      continue;
    }
    const double wr = (sample_weight != nullptr) ? __ldg(sample_weight + r) : 1.0;
    if (!isfinite(wr) || wr < 0.0) {
      l_err |= 4;
      continue;
    }
    const double* row = member_preds + static_cast<size_t>(r) * static_cast<size_t>(k);
    bool bad_p = false;
    for (int j = 0; j < k; ++j) {
      if (!isfinite(__ldg(row + j))) {
        bad_p = true;
        break;
      }
    }
    if (bad_p) {
      l_err |= 1;
      continue;
    }
    if (wr == 0.0) {
      continue;
    }
    const double yr = yr_raw - y_ref;
    l_ws += wr;
    const double wyr = wr * yr;
    l_ys += wyr;
    l_ysq += wyr * yr;
    for (int j = 0; j < k; ++j) {
      const double pj = __ldg(row + j) - ((p_ref != nullptr) ? __ldg(p_ref + j) : 0.0);
      atomicAdd(&g_ps[j], wr * pj);
      atomicAdd(&g_rhs[j], wyr * pj);
    }
  }
  if (l_err != 0) {
    atomicOr(out_err, l_err);
  }
  s_ws[tid] = l_ws;
  s_ys[tid] = l_ys;
  s_ysq[tid] = l_ysq;
  __syncthreads();
  for (int off = kRidgeBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_ws[tid] += s_ws[tid + off];
      s_ys[tid] += s_ys[tid + off];
      s_ysq[tid] += s_ysq[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    atomicAdd(&out_ws[f], s_ws[0]);
    atomicAdd(&out_ys[f], s_ys[0]);
    atomicAdd(&out_ysq[f], s_ysq[0]);
  }
}

// Pass B for K > kRidgeSmemMaxK: one block per upper-triangle pair (i, j) and fold f.
__global__ void RidgeFoldGramPairKernel(const double* __restrict__ member_preds,
                                        const double* __restrict__ sample_weight,
                                        const double* __restrict__ p_ref,
                                        const int64_t num_rows,
                                        const int k,
                                        const int n_folds,
                                        double* __restrict__ out_gram) {
  __shared__ double s_acc[kRidgeBlockSize];
  const int pair_idx = static_cast<int>(blockIdx.x);
  const int f = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const double b = static_cast<double>(2 * k + 1);
  int i = static_cast<int>(floor((b - sqrt(b * b - 8.0 * static_cast<double>(pair_idx))) * 0.5));
  while (i > 0 && (i * (2 * k - i + 1)) / 2 > pair_idx) {
    --i;
  }
  while (i + 1 < k && ((i + 1) * (2 * k - i)) / 2 <= pair_idx) {
    ++i;
  }
  const int row_start = (i * (2 * k - i + 1)) / 2;
  const int j = i + (pair_idx - row_start);

  const double pri = (p_ref != nullptr) ? __ldg(p_ref + i) : 0.0;
  const double prj = (p_ref != nullptr) ? __ldg(p_ref + j) : 0.0;
  double acc = 0.0;
  for (int64_t idx = tid;; idx += kRidgeBlockSize) {
    const int64_t r = static_cast<int64_t>(f) + idx * static_cast<int64_t>(n_folds);
    if (r >= num_rows) {
      break;
    }
    const double wr = (sample_weight != nullptr) ? __ldg(sample_weight + r) : 1.0;
    if (wr == 0.0) {
      continue;
    }
    const double* row = member_preds + static_cast<size_t>(r) * static_cast<size_t>(k);
    acc += wr * (__ldg(row + i) - pri) * (__ldg(row + j) - prj);
  }
  s_acc[tid] = acc;
  __syncthreads();
  for (int off = kRidgeBlockSize >> 1; off > 0; off >>= 1) {
    if (tid < off) {
      s_acc[tid] += s_acc[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_gram[static_cast<size_t>(f) * k * k + static_cast<size_t>(i) * k + j] = s_acc[0];
  }
}

__global__ void RidgeBlendPredictKernel(const double* __restrict__ member_preds,
                                        const int64_t num_rows,
                                        const int k,
                                        const double* __restrict__ weights,
                                        const double intercept,
                                        double* __restrict__ out_preds) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t r = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       r < num_rows; r += stride) {
    const double* row = member_preds + static_cast<size_t>(r) * static_cast<size_t>(k);
    double acc = intercept;
    for (int j = 0; j < k; ++j) {
      acc += __ldg(row + j) * __ldg(weights + j);
    }
    out_preds[r] = acc;
  }
}

}  // namespace

void RidgeBlendComputeFoldStatsCUDA(const double* member_preds,
                                    const double* y,
                                    const double* sample_weight,
                                    const double* p_ref,
                                    const double y_ref,
                                    const int64_t num_rows,
                                    const int num_members,
                                    const int num_folds,
                                    RidgeFoldStats* out_stats) {
  CHECK_NOTNULL(member_preds);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_stats);
  CHECK_GT(num_rows, 0);
  CHECK_GT(num_members, 0);
  CHECK_GT(num_folds, 0);

  const int k = num_members;
  const size_t kk = static_cast<size_t>(k) * static_cast<size_t>(k);
  const size_t total_p = static_cast<size_t>(num_rows) * static_cast<size_t>(k);

  CUDAVector<double> d_preds_buf;
  CUDAVector<double> d_y_buf;
  CUDAVector<double> d_sw_buf;
  CUDAVector<double> d_pref_buf;
  const double* d_preds = member_preds;
  const double* d_y = y;
  const double* d_sw = sample_weight;
  const double* d_pref = nullptr;

  if (!IsDevicePointer(member_preds)) {
    d_preds_buf.Resize(total_p);
    CopyFromHostToCUDADevice<double>(d_preds_buf.RawData(), member_preds, total_p, __FILE__, __LINE__);
    d_preds = d_preds_buf.RawDataReadOnly();
  }
  if (!IsDevicePointer(y)) {
    d_y_buf.Resize(static_cast<size_t>(num_rows));
    CopyFromHostToCUDADevice<double>(d_y_buf.RawData(), y, static_cast<size_t>(num_rows), __FILE__, __LINE__);
    d_y = d_y_buf.RawDataReadOnly();
  }
  if (sample_weight != nullptr && !IsDevicePointer(sample_weight)) {
    d_sw_buf.Resize(static_cast<size_t>(num_rows));
    CopyFromHostToCUDADevice<double>(d_sw_buf.RawData(), sample_weight, static_cast<size_t>(num_rows), __FILE__, __LINE__);
    d_sw = d_sw_buf.RawDataReadOnly();
  }
  if (p_ref != nullptr) {
    if (!IsDevicePointer(p_ref)) {
      d_pref_buf.Resize(static_cast<size_t>(k));
      CopyFromHostToCUDADevice<double>(d_pref_buf.RawData(), p_ref, static_cast<size_t>(k), __FILE__, __LINE__);
      d_pref = d_pref_buf.RawDataReadOnly();
    } else {
      d_pref = p_ref;
    }
  }

  CUDAVector<double> d_ws(static_cast<size_t>(num_folds));
  CUDAVector<double> d_ys(static_cast<size_t>(num_folds));
  CUDAVector<double> d_ysq(static_cast<size_t>(num_folds));
  CUDAVector<double> d_ps(static_cast<size_t>(num_folds) * static_cast<size_t>(k));
  CUDAVector<double> d_rhs(static_cast<size_t>(num_folds) * static_cast<size_t>(k));
  CUDAVector<double> d_gram(static_cast<size_t>(num_folds) * kk);
  CUDAVector<int> d_err(1);

  d_ws.SetValue(0);
  d_ys.SetValue(0);
  d_ysq.SetValue(0);
  d_ps.SetValue(0);
  d_rhs.SetValue(0);
  d_gram.SetValue(0);
  d_err.SetValue(0);

  const int64_t max_fold_rows = (num_rows + num_folds - 1) / num_folds;
  const int blocks_x = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(1, (max_fold_rows + kRidgeBlockSize - 1) / kRidgeBlockSize)));
  const dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(num_folds), 1u);

  if (k <= kRidgeSmemMaxK) {
    const int num_pairs = (k * (k + 1)) / 2;
    const size_t smem_bytes =
        (static_cast<size_t>(2 * k + num_pairs) + 3u * static_cast<size_t>(kRidgeBlockSize)) * sizeof(double);
    RidgeFoldStatsSmemKernel<<<grid, kRidgeBlockSize, smem_bytes>>>(
        d_preds, d_y, d_sw, d_pref, y_ref, num_rows, k, num_folds,
        d_ws.RawData(), d_ys.RawData(), d_ysq.RawData(),
        d_ps.RawData(), d_rhs.RawData(), d_gram.RawData(), d_err.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  } else {
    RidgeFoldLinearStatsKernel<<<grid, kRidgeBlockSize>>>(
        d_preds, d_y, d_sw, d_pref, y_ref, num_rows, k, num_folds,
        d_ws.RawData(), d_ys.RawData(), d_ysq.RawData(),
        d_ps.RawData(), d_rhs.RawData(), d_err.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    const int num_pairs = (k * (k + 1)) / 2;
    const dim3 pair_grid(static_cast<unsigned int>(num_pairs), static_cast<unsigned int>(num_folds), 1u);
    RidgeFoldGramPairKernel<<<pair_grid, kRidgeBlockSize>>>(
        d_preds, d_sw, d_pref, num_rows, k, num_folds, d_gram.RawData());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  int h_err = 0;
  CopyFromCUDADeviceToHost<int>(&h_err, d_err.RawDataReadOnly(), 1, __FILE__, __LINE__);
  if ((h_err & 1) != 0) {
    Log::Fatal("RidgeBlendFit: member_predictions must contain only finite values.");
  }
  if ((h_err & 2) != 0) {
    Log::Fatal("RidgeBlendFit: y must contain only finite values.");
  }
  if ((h_err & 4) != 0) {
    Log::Fatal("RidgeBlendFit: sample_weight must be finite and non-negative.");
  }

  out_stats->num_folds = num_folds;
  out_stats->num_members = k;
  out_stats->w_sum.resize(static_cast<size_t>(num_folds));
  out_stats->y_sum.resize(static_cast<size_t>(num_folds));
  out_stats->y_sq.resize(static_cast<size_t>(num_folds));
  out_stats->p_sum.resize(static_cast<size_t>(num_folds) * static_cast<size_t>(k));
  out_stats->rhs.resize(static_cast<size_t>(num_folds) * static_cast<size_t>(k));
  out_stats->gram.resize(static_cast<size_t>(num_folds) * kk);

  CopyFromCUDADeviceToHost<double>(out_stats->w_sum.data(), d_ws.RawDataReadOnly(), out_stats->w_sum.size(), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<double>(out_stats->y_sum.data(), d_ys.RawDataReadOnly(), out_stats->y_sum.size(), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<double>(out_stats->y_sq.data(), d_ysq.RawDataReadOnly(), out_stats->y_sq.size(), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<double>(out_stats->p_sum.data(), d_ps.RawDataReadOnly(), out_stats->p_sum.size(), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<double>(out_stats->rhs.data(), d_rhs.RawDataReadOnly(), out_stats->rhs.size(), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<double>(out_stats->gram.data(), d_gram.RawDataReadOnly(), out_stats->gram.size(), __FILE__, __LINE__);

  // Mirror upper triangle to lower triangle.
  for (int f = 0; f < num_folds; ++f) {
    double* g_f = out_stats->gram.data() + static_cast<size_t>(f) * kk;
    for (int i = 0; i < k; ++i) {
      for (int j = i + 1; j < k; ++j) {
        g_f[static_cast<size_t>(j) * k + i] = g_f[static_cast<size_t>(i) * k + j];
      }
    }
  }
}

void RidgeBlendPredictCUDA(const double* member_preds,
                           const int64_t num_rows,
                           const int num_members,
                           const double* weights,
                           const double intercept,
                           double* out_preds) {
  CHECK_NOTNULL(member_preds);
  CHECK_NOTNULL(weights);
  CHECK_NOTNULL(out_preds);
  if (num_rows <= 0 || num_members <= 0) {
    return;
  }
  const size_t total_p = static_cast<size_t>(num_rows) * static_cast<size_t>(num_members);
  CUDAVector<double> d_preds_buf;
  CUDAVector<double> d_weights_buf;
  CUDAVector<double> d_out_buf;

  const double* d_preds = member_preds;
  const double* d_weights = weights;
  double* d_out = out_preds;
  const bool out_on_device = IsDevicePointer(out_preds);

  if (!IsDevicePointer(member_preds)) {
    d_preds_buf.Resize(total_p);
    CopyFromHostToCUDADevice<double>(d_preds_buf.RawData(), member_preds, total_p, __FILE__, __LINE__);
    d_preds = d_preds_buf.RawDataReadOnly();
  }
  if (!IsDevicePointer(weights)) {
    d_weights_buf.Resize(static_cast<size_t>(num_members));
    CopyFromHostToCUDADevice<double>(d_weights_buf.RawData(), weights, static_cast<size_t>(num_members), __FILE__, __LINE__);
    d_weights = d_weights_buf.RawDataReadOnly();
  }
  if (!out_on_device) {
    d_out_buf.Resize(static_cast<size_t>(num_rows));
    d_out = d_out_buf.RawData();
  }

  const int n_blocks = static_cast<int>(
      std::min<int64_t>(65535, std::max<int64_t>(1, (num_rows + kRidgeBlockSize - 1) / kRidgeBlockSize)));
  RidgeBlendPredictKernel<<<n_blocks, kRidgeBlockSize>>>(
      d_preds, num_rows, num_members, d_weights, intercept, d_out);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  if (!out_on_device) {
    CopyFromCUDADeviceToHost<double>(out_preds, d_out_buf.RawDataReadOnly(), static_cast<size_t>(num_rows), __FILE__, __LINE__);
  } else {
    SynchronizeCUDADevice(__FILE__, __LINE__);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
