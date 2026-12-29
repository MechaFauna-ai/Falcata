/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "../../metric/pooled_pearson.hpp"
#include "../ensemble_pearson_selector.hpp"
#include "../ensemble_selector.hpp"
#include "cuda_ensemble_common.cuh"
#include "cuda_ensemble_selector.hpp"

namespace Falcata {
namespace cuda_ensemble_detail {

namespace {

__global__ void CheckFiniteMatrixKernel(const double* __restrict__ X,
                                        int64_t total_elems,
                                        CudaUll* __restrict__ out_bad_idx) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  CudaUll local_bad = ULLONG_MAX;
  for (int64_t idx = tid; idx < total_elems; idx += stride) {
    if (!isfinite(X[idx])) {
      local_bad = static_cast<CudaUll>(idx);
      break;
    }
  }
  if (local_bad != ULLONG_MAX) {
    atomicMin(out_bad_idx, local_bad);
  }
}

__global__ void ValidateRowsAndFoldsKernel(
    const double* __restrict__ y,
    const double* __restrict__ sw,
    const uint8_t* __restrict__ fold_ids,
    int64_t n_rows,
    int check_soft,
    int n_classes,
    int* __restrict__ out_y_cls,
    ValidationStatsDev* __restrict__ stats) {
  __shared__ double s_sum_w[8];
  __shared__ double s_max_w[8];
  __shared__ unsigned int s_seen[256];
  __shared__ double s_fw[256];
  __shared__ double s_fmax[256];
  __shared__ CudaUll s_fcount[256];
  __shared__ CudaUll s_ffirst[256];

  if (fold_ids != nullptr) {
    s_seen[threadIdx.x] = 0u;
    s_fw[threadIdx.x] = 0.0;
    s_fmax[threadIdx.x] = 0.0;
    s_fcount[threadIdx.x] = 0ULL;
    s_ffirst[threadIdx.x] = ULLONG_MAX;
    __syncthreads();
  }

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  double local_sum_w = 0.0;
  double local_max_w = 0.0;
  CudaUll local_first_pos = ULLONG_MAX;
  CudaUll local_bad_sw = ULLONG_MAX;
  CudaUll local_bad_y = ULLONG_MAX;
  CudaUll local_bad_soft = ULLONG_MAX;
  CudaUll local_bad_cls = ULLONG_MAX;

  for (int64_t i = tid; i < n_rows; i += stride) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    const bool w_ok = isfinite(wi) && wi >= 0.0;
    if (!w_ok) {
      if (local_bad_sw == ULLONG_MAX) local_bad_sw = static_cast<CudaUll>(i);
    } else {
      local_sum_w += wi;
      if (wi > local_max_w) local_max_w = wi;
      if (wi > 0.0 && local_first_pos == ULLONG_MAX) {
        local_first_pos = static_cast<CudaUll>(i);
      }
    }
    if (y != nullptr) {
      const double yi = y[i];
      if (!isfinite(yi)) {
        if (local_bad_y == ULLONG_MAX) local_bad_y = static_cast<CudaUll>(i);
      } else {
        if (check_soft != 0 && (yi < 0.0 || yi > 1.0)) {
          if (local_bad_soft == ULLONG_MAX) local_bad_soft = static_cast<CudaUll>(i);
        }
        if (n_classes >= 2) {
          const double r = rint(yi);
          if (yi < -1e-6 || yi > static_cast<double>(n_classes - 1) + 1e-6 || fabs(yi - r) > 1e-6) {
            if (local_bad_cls == ULLONG_MAX) local_bad_cls = static_cast<CudaUll>(i);
          } else if (out_y_cls != nullptr) {
            out_y_cls[i] = static_cast<int>(llround(yi));
          }
        }
      }
    }
    if (fold_ids != nullptr) {
      const int f = static_cast<int>(fold_ids[i]);
      s_seen[f] = 1u;
      atomicAdd(&s_fcount[f], 1ULL);
      if (w_ok && wi > 0.0) {
        AtomicAddDouble(&s_fw[f], wi);
        AtomicMaxNonNegDouble(&s_fmax[f], wi);
        atomicMin(&s_ffirst[f], static_cast<CudaUll>(i));
      }
    }
  }

  const double b_sum = BlockReduceSum(local_sum_w, s_sum_w);
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  double wmax = WarpReduceMax(local_max_w);
  if (lane == 0) s_max_w[wid] = wmax;
  __syncthreads();
  if (wid == 0) {
    double v = (lane < (blockDim.x >> 5)) ? s_max_w[lane] : 0.0;
    v = WarpReduceMax(v);
    if (lane == 0) {
      AtomicAddDouble(&stats->sum_w, b_sum);
      AtomicMaxNonNegDouble(&stats->max_w, v);
      if (fold_ids == nullptr) {
        stats->seen_folds[0] = 1u;
        AtomicAddDouble(&stats->fold_weight[0], b_sum);
        AtomicMaxNonNegDouble(&stats->fold_max_w[0], v);
        stats->fold_count[0] = static_cast<CudaUll>(n_rows);
      }
    }
  }
  if (fold_ids == nullptr && local_first_pos != ULLONG_MAX) {
    atomicMin(&stats->fold_first_row[0], local_first_pos);
  }
  if (fold_ids != nullptr) {
    __syncthreads();
    const int f = threadIdx.x;
    if (s_seen[f] != 0u) {
      stats->seen_folds[f] = 1u;
      atomicAdd(&stats->fold_count[f], s_fcount[f]);
      if (s_fw[f] > 0.0) {
        AtomicAddDouble(&stats->fold_weight[f], s_fw[f]);
        AtomicMaxNonNegDouble(&stats->fold_max_w[f], s_fmax[f]);
      }
      if (s_ffirst[f] != ULLONG_MAX) {
        atomicMin(&stats->fold_first_row[f], s_ffirst[f]);
      }
    }
  }

  if (local_bad_sw != ULLONG_MAX) atomicMin(&stats->bad_sw_row, local_bad_sw);
  if (local_bad_y != ULLONG_MAX) atomicMin(&stats->bad_y_row, local_bad_y);
  if (local_bad_soft != ULLONG_MAX) atomicMin(&stats->bad_soft_row, local_bad_soft);
  if (local_bad_cls != ULLONG_MAX) atomicMin(&stats->bad_cls_row, local_bad_cls);
}

}  // namespace

ValidationStatsDev RunValidationGPU(const char* api_name,
                                    const double* d_X,
                                    const double* d_y,
                                    const double* d_sw,
                                    const uint8_t* d_fids,
                                    int64_t n_rows,
                                    int64_t row_stride,
                                    bool check_x,
                                    bool check_soft,
                                    int n_classes,
                                    int* d_y_cls,
                                    cudaStream_t stream,
                                    bool allow_weight_sum_overflow) {
  ValidationStatsDev h_init{};
  h_init.bad_sw_row = ULLONG_MAX;
  h_init.bad_y_row = ULLONG_MAX;
  h_init.bad_x_idx = ULLONG_MAX;
  h_init.bad_soft_row = ULLONG_MAX;
  h_init.bad_cls_row = ULLONG_MAX;
  h_init.sum_w = 0.0;
  h_init.max_w = 0.0;
  for (int f = 0; f < 256; ++f) {
    h_init.seen_folds[f] = 0u;
    h_init.fold_weight[f] = 0.0;
    h_init.fold_max_w[f] = 0.0;
    h_init.fold_first_row[f] = ULLONG_MAX;
    h_init.fold_count[f] = 0ULL;
  }
  ScopedDeviceBuf d_stats;
  d_stats.Allocate(sizeof(ValidationStatsDev));
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_stats.ptr, &h_init, sizeof(h_init), cudaMemcpyHostToDevice, stream));

  const unsigned int row_grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 2048LL));
  ValidateRowsAndFoldsKernel<<<row_grid, kBlockThreads, 0, stream>>>(
      d_y, d_sw, d_fids, n_rows, check_soft ? 1 : 0, n_classes, d_y_cls,
      d_stats.As<ValidationStatsDev>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  if (check_x && d_X != nullptr && row_stride > 0) {
    const int64_t total_elems = n_rows * row_stride;
    const unsigned int x_grid = static_cast<unsigned int>(
        std::min<int64_t>((total_elems + kBlockThreads - 1) / kBlockThreads, 4096LL));
    CheckFiniteMatrixKernel<<<x_grid, kBlockThreads, 0, stream>>>(
        d_X, total_elems, &d_stats.As<ValidationStatsDev>()->bad_x_idx);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }

  ValidationStatsDev h_out{};
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&h_out, d_stats.ptr, sizeof(h_out), cudaMemcpyDeviceToHost, stream));
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));

  if (h_out.bad_sw_row != ULLONG_MAX) {
    Log::Fatal("%s: sample_weight[%" PRId64 "] must be finite and >= 0",
               api_name, static_cast<int64_t>(h_out.bad_sw_row));
  }
  if (h_out.bad_y_row != ULLONG_MAX) {
    Log::Fatal("%s: y[%" PRId64 "] must be finite",
               api_name, static_cast<int64_t>(h_out.bad_y_row));
  }
  if (h_out.bad_soft_row != ULLONG_MAX) {
    Log::Fatal("%s: soft label y[%" PRId64 "] must be in [0, 1]",
               api_name, static_cast<int64_t>(h_out.bad_soft_row));
  }
  if (h_out.bad_cls_row != ULLONG_MAX) {
    Log::Fatal("%s: y[%" PRId64 "] must be an integer in [0, %d)",
               api_name, static_cast<int64_t>(h_out.bad_cls_row), n_classes);
  }
  if (h_out.bad_x_idx != ULLONG_MAX && row_stride > 0) {
    const int64_t bad_r = static_cast<int64_t>(h_out.bad_x_idx) / row_stride;
    const int64_t bad_c = static_cast<int64_t>(h_out.bad_x_idx) % row_stride;
    Log::Fatal("%s: X[%" PRId64 ", %" PRId64 "] must be finite", api_name, bad_r, bad_c);
  }
  if (allow_weight_sum_overflow) {
    if (!std::isfinite(h_out.max_w) || !(h_out.max_w > 0.0)) {
      Log::Fatal("%s: sum of sample weights must be finite and > 0", api_name);
    }
  } else {
    if (!std::isfinite(h_out.sum_w) || !(h_out.sum_w > 0.0)) {
      Log::Fatal("%s: sum of sample weights must be finite and > 0", api_name);
    }
  }
  return h_out;
}

bool CheckVecFiniteOnDevice(const double* d_v, int64_t n_elems, cudaStream_t stream) {
  ScopedDeviceBuf d_bad;
  d_bad.Allocate(sizeof(CudaUll));
  const CudaUll init = ULLONG_MAX;
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_bad.ptr, &init, sizeof(init), cudaMemcpyHostToDevice, stream));
  const unsigned int grid = static_cast<unsigned int>(
      std::min<int64_t>((n_elems + kBlockThreads - 1) / kBlockThreads, 2048LL));
  CheckFiniteMatrixKernel<<<grid, kBlockThreads, 0, stream>>>(d_v, n_elems, d_bad.As<CudaUll>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CudaUll out = ULLONG_MAX;
  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(&out, d_bad.ptr, sizeof(out), cudaMemcpyDeviceToHost, stream));
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  return out == ULLONG_MAX;
}

}  // namespace cuda_ensemble_detail

namespace {

using cuda_ensemble_detail::AtomicAddDouble;
using cuda_ensemble_detail::AtomicMaxDouble;
using cuda_ensemble_detail::AtomicMinDouble;
using cuda_ensemble_detail::BinaryLoglossTargetDev;
using cuda_ensemble_detail::BlockReduceSum;
using cuda_ensemble_detail::CudaUll;
using cuda_ensemble_detail::DeviceInputView;
using cuda_ensemble_detail::DoubleToAscSortKeyDev;
using cuda_ensemble_detail::DoubleToDescSortKeyDev;
using cuda_ensemble_detail::InspectPointer;
using cuda_ensemble_detail::kBlockThreads;
using cuda_ensemble_detail::PtrLoc;
using cuda_ensemble_detail::ResolveEnsembleCudaDevice;
using cuda_ensemble_detail::RunValidationGPU;
using cuda_ensemble_detail::ScopedCudaDevice;
using cuda_ensemble_detail::ScopedDeviceBuf;
using cuda_ensemble_detail::SoftplusDev;
using cuda_ensemble_detail::StableSigmoidDev;
using cuda_ensemble_detail::ValidationStatsDev;

// ============================================================================
// Column / Matrix Utility Kernels
// ============================================================================

__global__ void ExtractColumnKernel(const double* __restrict__ mat,
                                    int64_t n_rows,
                                    int64_t n_cols,
                                    int col,
                                    double* __restrict__ out) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_rows; i += stride) {
    out[i] = mat[i * n_cols + col];
  }
}

__global__ void WriteColumnKernel(double* __restrict__ mat,
                                  int64_t n_rows,
                                  int64_t n_cols,
                                  int col,
                                  const double* __restrict__ in_col) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_rows; i += stride) {
    mat[i * n_cols + col] = in_col[i];
  }
}

__global__ void ScaleMatrixKernel(const double* __restrict__ src,
                                  int64_t total,
                                  double scale,
                                  double* __restrict__ dst) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < total; i += stride) {
    dst[i] = src[i] * scale;
  }
}

__global__ void SigmoidMatrixAndBinYKernel(const double* __restrict__ X_in,
                                           const double* __restrict__ y_in,
                                           int64_t n_rows,
                                           int64_t M,
                                           int soft_labels,
                                           double* __restrict__ X_prob,
                                           double* __restrict__ y_bin) {
  const int64_t total = n_rows * M;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = tid; idx < total; idx += stride) {
    X_prob[idx] = StableSigmoidDev(X_in[idx]);
  }
  for (int64_t i = tid; i < n_rows; i += stride) {
    y_bin[i] = BinaryLoglossTargetDev(y_in[i], soft_labels);
  }
}

__global__ void GatherColsKernel(const double* __restrict__ src,
                                 int64_t n_rows,
                                 int64_t M_in,
                                 const int* __restrict__ cols,
                                 int64_t M_out,
                                 double* __restrict__ dst) {
  const int64_t total = n_rows * M_out;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = tid; idx < total; idx += stride) {
    const int64_t i = idx / M_out;
    const int64_t k = idx - i * M_out;
    dst[idx] = src[i * M_in + cols[k]];
  }
}

// Coalesced tiled transpose: (n_rows, M) row-major -> (M, n_rows) row-major.
// Put row tiles on grid.x (limit 2^31 - 1) and col tiles on grid.y so n_rows > 2,097,120 works seamlessly.
__global__ void TransposeRowToColMajorKernel(const double* __restrict__ src,
                                             int64_t n_rows,
                                             int64_t M,
                                             double* __restrict__ dst) {
  __shared__ double tile[32][33];
  const int64_t r0 = static_cast<int64_t>(blockIdx.x) * 32;
  const int64_t c0 = static_cast<int64_t>(blockIdx.y) * 32;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  for (int dr = ty; dr < 32; dr += blockDim.y) {
    const int64_t r = r0 + dr;
    const int64_t c = c0 + tx;
    if (r < n_rows && c < M) {
      tile[dr][tx] = src[r * M + c];
    }
  }
  __syncthreads();
  for (int dc = ty; dc < 32; dc += blockDim.y) {
    const int64_t c = c0 + dc;
    const int64_t r = r0 + tx;
    if (r < n_rows && c < M) {
      dst[c * n_rows + r] = tile[tx][dc];
    }
  }
}

void TransposeToColMajorGPU(const double* d_X, int64_t n_rows, int M, double* d_X_col) {
  const dim3 block(32, 8);
  const dim3 grid(static_cast<unsigned int>((n_rows + 31) / 32),
                  static_cast<unsigned int>((M + 31) / 32));
  TransposeRowToColMajorKernel<<<grid, block>>>(d_X, n_rows, static_cast<int64_t>(M), d_X_col);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

// ============================================================================
// Weighted Means & Tiled Gram Matrix Kernels (Ridge / CV Ridge / Caruana MSE)
// ============================================================================

__global__ void WeightedMeansKernel(const double* __restrict__ X,
                                    const double* __restrict__ y,
                                    const double* __restrict__ sw,
                                    int64_t n_rows,
                                    int64_t M,
                                    double* __restrict__ out_x_sum,
                                    double* __restrict__ out_y_sum) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  const int c = static_cast<int>(blockIdx.y) * 32 + lane;
  double acc_x = 0.0;
  double acc_y = 0.0;
  const int64_t r_start = static_cast<int64_t>(blockIdx.x) * num_warps + wid;
  const int64_t r_step = static_cast<int64_t>(gridDim.x) * num_warps;
  for (int64_t i = r_start; i < n_rows; i += r_step) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (wi == 0.0) continue;
    if (c < M) acc_x += wi * X[i * M + c];
    if (blockIdx.y == 0 && lane == 0 && y != nullptr) acc_y += wi * y[i];
  }
  __shared__ double s_x[8][32];
  __shared__ double s_y[8];
  s_x[wid][lane] = acc_x;
  if (lane == 0) s_y[wid] = acc_y;
  __syncthreads();
  if (wid == 0) {
    if (c < M) {
      double tot = 0.0;
      for (int w = 0; w < num_warps; ++w) tot += s_x[w][lane];
      AtomicAddDouble(&out_x_sum[c], tot);
    }
    if (blockIdx.y == 0 && lane == 0 && y != nullptr && out_y_sum != nullptr) {
      double toty = 0.0;
      for (int w = 0; w < num_warps; ++w) toty += s_y[w];
      AtomicAddDouble(out_y_sum, toty);
    }
  }
}

// Shared-memory tiled SYRK for G = X_c^T W X_c (upper triangle tiles) and c = X_c^T W y_c.
// Also supports residual_mode != 0: X_c[i, j] = X[i, j] - y[i] (for exact Caruana MSE Gram!).
// Block: 16x16 = 256 threads. Grid: (num_row_blocks, num_m_tiles, num_m_tiles).
__global__ void WeightedGramSYRKKernel(const double* __restrict__ X,
                                       const double* __restrict__ y,
                                       const double* __restrict__ sw,
                                       const double* __restrict__ x_mean,
                                       double y_mean,
                                       int64_t n_rows,
                                       int64_t M,
                                       int residual_mode,
                                       double* __restrict__ out_G,
                                       double* __restrict__ out_c) {
  constexpr int kTileM = 16;
  constexpr int kTileR = 32;
  const int tj = static_cast<int>(blockIdx.y);
  const int tk = static_cast<int>(blockIdx.z);
  if (tk < tj) return;

  const int j0 = tj * kTileM;
  const int k0 = tk * kTileM;
  const int lx = threadIdx.x;  // 0..15 -> k offset
  const int ly = threadIdx.y;  // 0..15 -> j offset
  const int tid = ly * kTileM + lx;
  const int j = j0 + ly;
  const int k = k0 + lx;

  __shared__ double sA[kTileR][kTileM + 1];
  __shared__ double sB[kTileR][kTileM + 1];
  __shared__ double sW[kTileR];
  __shared__ double sY[kTileR];

  const double xm_j = (x_mean != nullptr && j < M) ? x_mean[j] : 0.0;
  const double xm_k = (x_mean != nullptr && k < M) ? x_mean[k] : 0.0;

  double acc_g = 0.0;
  double acc_c = 0.0;

  const int64_t rows_per_block = (n_rows + gridDim.x - 1) / gridDim.x;
  const int64_t r_begin = static_cast<int64_t>(blockIdx.x) * rows_per_block;
  const int64_t r_end = (r_begin + rows_per_block < n_rows) ? (r_begin + rows_per_block) : n_rows;

  for (int64_t r_base = r_begin; r_base < r_end; r_base += kTileR) {
    const int r_cnt = static_cast<int>((r_base + kTileR <= r_end) ? kTileR : (r_end - r_base));
    if (tid < r_cnt) {
      const int64_t row_id = r_base + tid;
      sW[tid] = (sw != nullptr) ? sw[row_id] : 1.0;
      sY[tid] = (y != nullptr) ? (y[row_id] - y_mean) : 0.0;
    }
    __syncthreads();

    // Load tile A [r_cnt, kTileM] for columns [j0..j0+15] and tile B for [k0..k0+15].
    for (int idx = tid; idx < r_cnt * kTileM; idx += blockDim.x * blockDim.y) {
      const int rr = idx / kTileM;
      const int cc = idx - rr * kTileM;
      const int64_t row_id = r_base + rr;
      const double yv = (residual_mode != 0 && y != nullptr) ? y[row_id] : 0.0;
      const int colA = j0 + cc;
      if (colA < M) {
        const double xmA = (x_mean != nullptr && residual_mode == 0) ? x_mean[colA] : 0.0;
        sA[rr][cc] = X[row_id * M + colA] - (residual_mode != 0 ? yv : xmA);
      } else {
        sA[rr][cc] = 0.0;
      }
      if (tk != tj) {
        const int colB = k0 + cc;
        if (colB < M) {
          const double xmB = (x_mean != nullptr && residual_mode == 0) ? x_mean[colB] : 0.0;
          sB[rr][cc] = X[row_id * M + colB] - (residual_mode != 0 ? yv : xmB);
        } else {
          sB[rr][cc] = 0.0;
        }
      }
    }
    __syncthreads();

    if (j < M && k < M && k >= j) {
      for (int rr = 0; rr < r_cnt; ++rr) {
        const double wi = sW[rr];
        if (wi == 0.0) continue;
        const double aj = sA[rr][ly];
        const double bk = (tk == tj) ? sA[rr][lx] : sB[rr][lx];
        acc_g += wi * aj * bk;
      }
    }
    if (tk == tj && lx == 0 && j < M && out_c != nullptr && residual_mode == 0) {
      for (int rr = 0; rr < r_cnt; ++rr) {
        const double wi = sW[rr];
        if (wi == 0.0) continue;
        acc_c += wi * sA[rr][ly] * sY[rr];
      }
    }
    __syncthreads();
  }
  (void)xm_j;
  (void)xm_k;

  if (j < M && k < M && k >= j && acc_g != 0.0) {
    AtomicAddDouble(&out_G[j * M + k], acc_g);
  }
  if (tk == tj && lx == 0 && j < M && out_c != nullptr && residual_mode == 0 && acc_c != 0.0) {
    AtomicAddDouble(&out_c[j], acc_c);
  }
}

// Per-fold Gram accumulation for Ridge CV: accumulates G_f[F, M, M], c_f[F, M], dx_f[F, M], dy_f[F], w_f[F].
// Grid: (num_row_blocks, num_m_tiles, num_m_tiles).
__global__ void PerFoldGramSYRKKernel(const double* __restrict__ X,
                                      const double* __restrict__ y,
                                      const double* __restrict__ sw,
                                      const uint8_t* __restrict__ fids,
                                      const int* __restrict__ fold_slot,
                                      const double* __restrict__ g_x_mean,
                                      double g_y_mean,
                                      int64_t n_rows,
                                      int64_t M,
                                      int F,
                                      double* __restrict__ out_Gf,
                                      double* __restrict__ out_cf,
                                      double* __restrict__ out_dxf,
                                      double* __restrict__ out_dyf,
                                      double* __restrict__ out_wf) {
  constexpr int kTileM = 16;
  constexpr int kTileR = 32;
  const int tj = static_cast<int>(blockIdx.y);
  const int tk = static_cast<int>(blockIdx.z);
  if (tk < tj) return;

  const int j0 = tj * kTileM;
  const int k0 = tk * kTileM;
  const int lx = threadIdx.x;
  const int ly = threadIdx.y;
  const int tid = ly * kTileM + lx;
  const int j = j0 + ly;
  const int k = k0 + lx;

  __shared__ double sA[kTileR][kTileM + 1];
  __shared__ double sB[kTileR][kTileM + 1];
  __shared__ double sW[kTileR];
  __shared__ double sY[kTileR];
  __shared__ int sF[kTileR];

  // Register accumulation for common F <= 10; direct atomic fallback for F > 10.
  constexpr int kFastF = 10;
  double reg_g[kFastF];
  double reg_c[kFastF];
  double reg_dx[kFastF];
  double reg_dy[kFastF];
  double reg_w[kFastF];
  const bool fast_f = (F <= kFastF);
  if (fast_f) {
    for (int f = 0; f < F; ++f) {
      reg_g[f] = 0.0;
      reg_c[f] = 0.0;
      reg_dx[f] = 0.0;
      reg_dy[f] = 0.0;
      reg_w[f] = 0.0;
    }
  }

  const int64_t rows_per_block = (n_rows + gridDim.x - 1) / gridDim.x;
  const int64_t r_begin = static_cast<int64_t>(blockIdx.x) * rows_per_block;
  const int64_t r_end = (r_begin + rows_per_block < n_rows) ? (r_begin + rows_per_block) : n_rows;
  const bool do_diag_vecs = (tk == tj && lx == 0 && j < M);
  const bool do_scalar_vecs = (tj == 0 && tk == 0 && lx == 0 && ly == 0);

  for (int64_t r_base = r_begin; r_base < r_end; r_base += kTileR) {
    const int r_cnt = static_cast<int>((r_base + kTileR <= r_end) ? kTileR : (r_end - r_base));
    if (tid < r_cnt) {
      const int64_t row_id = r_base + tid;
      sW[tid] = (sw != nullptr) ? sw[row_id] : 1.0;
      sY[tid] = y[row_id] - g_y_mean;
      sF[tid] = fold_slot[fids[row_id]];
    }
    __syncthreads();

    for (int idx = tid; idx < r_cnt * kTileM; idx += blockDim.x * blockDim.y) {
      const int rr = idx / kTileM;
      const int cc = idx - rr * kTileM;
      const int64_t row_id = r_base + rr;
      const int colA = j0 + cc;
      if (colA < M) {
        const double xmA = (g_x_mean != nullptr) ? g_x_mean[colA] : 0.0;
        sA[rr][cc] = X[row_id * M + colA] - xmA;
      } else {
        sA[rr][cc] = 0.0;
      }
      if (tk != tj) {
        const int colB = k0 + cc;
        if (colB < M) {
          const double xmB = (g_x_mean != nullptr) ? g_x_mean[colB] : 0.0;
          sB[rr][cc] = X[row_id * M + colB] - xmB;
        } else {
          sB[rr][cc] = 0.0;
        }
      }
    }
    __syncthreads();

    if (j < M && k < M && k >= j) {
      for (int rr = 0; rr < r_cnt; ++rr) {
        const double wi = sW[rr];
        if (wi == 0.0) continue;
        const int fi = sF[rr];
        const double aj = sA[rr][ly];
        const double bk = (tk == tj) ? sA[rr][lx] : sB[rr][lx];
        const double prod = wi * aj * bk;
        if (fast_f) {
          reg_g[fi] += prod;
        } else {
          AtomicAddDouble(&out_Gf[(static_cast<int64_t>(fi) * M + j) * M + k], prod);
        }
      }
    }
    if (do_diag_vecs) {
      for (int rr = 0; rr < r_cnt; ++rr) {
        const double wi = sW[rr];
        if (wi == 0.0) continue;
        const int fi = sF[rr];
        const double w_aj = wi * sA[rr][ly];
        if (fast_f) {
          reg_c[fi] += w_aj * sY[rr];
          reg_dx[fi] += w_aj;
        } else {
          AtomicAddDouble(&out_cf[static_cast<int64_t>(fi) * M + j], w_aj * sY[rr]);
          AtomicAddDouble(&out_dxf[static_cast<int64_t>(fi) * M + j], w_aj);
        }
      }
    }
    if (do_scalar_vecs) {
      for (int rr = 0; rr < r_cnt; ++rr) {
        const double wi = sW[rr];
        if (wi == 0.0) continue;
        const int fi = sF[rr];
        if (fast_f) {
          reg_dy[fi] += wi * sY[rr];
          reg_w[fi] += wi;
        } else {
          AtomicAddDouble(&out_dyf[fi], wi * sY[rr]);
          AtomicAddDouble(&out_wf[fi], wi);
        }
      }
    }
    __syncthreads();
  }

  if (fast_f) {
    if (j < M && k < M && k >= j) {
      for (int fi = 0; fi < F; ++fi) {
        if (reg_g[fi] != 0.0) {
          AtomicAddDouble(&out_Gf[(static_cast<int64_t>(fi) * M + j) * M + k], reg_g[fi]);
        }
      }
    }
    if (do_diag_vecs) {
      for (int fi = 0; fi < F; ++fi) {
        if (reg_c[fi] != 0.0) AtomicAddDouble(&out_cf[static_cast<int64_t>(fi) * M + j], reg_c[fi]);
        if (reg_dx[fi] != 0.0) AtomicAddDouble(&out_dxf[static_cast<int64_t>(fi) * M + j], reg_dx[fi]);
      }
    }
    if (do_scalar_vecs) {
      for (int fi = 0; fi < F; ++fi) {
        if (reg_dy[fi] != 0.0) AtomicAddDouble(&out_dyf[fi], reg_dy[fi]);
        if (reg_w[fi] != 0.0) AtomicAddDouble(&out_wf[fi], reg_w[fi]);
      }
    }
  }
}

// Evaluate all (F, num_alphas) held-out validation losses in ONE pass over N rows.
__global__ void BatchValLossKernel(const double* __restrict__ X,
                                   const double* __restrict__ y,
                                   const double* __restrict__ sw,
                                   const uint8_t* __restrict__ fids,
                                   const int* __restrict__ fold_slot,
                                   int64_t n_rows,
                                   int M,
                                   int F,
                                   int num_alphas,
                                   int eval_space,
                                   int soft_labels,
                                   const double* __restrict__ W_fam,
                                   const double* __restrict__ b_fa,
                                   double* __restrict__ out_loss_fa,
                                   double* __restrict__ out_w_fa) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int fa_cnt = F * num_alphas;
  extern __shared__ double smem[];
  const bool use_smem = (fa_cnt <= 512);
  double* sm_l = smem;
  double* sm_w = smem + fa_cnt;
  if (use_smem) {
    for (int k = threadIdx.x; k < fa_cnt; k += blockDim.x) {
      sm_l[k] = 0.0;
      sm_w[k] = 0.0;
    }
    __syncthreads();
  }

  for (int64_t i = tid; i < n_rows; i += stride) {
    const int fi = fold_slot[fids[i]];
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    const double* row = X + i * static_cast<int64_t>(M);
    const double yi_raw = y[i];
    const double yi_bin = BinaryLoglossTargetDev(yi_raw, soft_labels);
    for (int ai = 0; ai < num_alphas; ++ai) {
      const int fa = fi * num_alphas + ai;
      const double* wm = W_fam + static_cast<int64_t>(fa) * M;
      double pred = b_fa[fa];
      for (int j = 0; j < M; ++j) pred += row[j] * wm[j];
      double lval = 0.0;
      if (eval_space == 2) {
        lval = wi * (SoftplusDev(pred) - yi_bin * pred);
      } else if (eval_space == 1) {
        const double p = fmin(1.0 - 1e-15, fmax(1e-15, pred));
        lval = wi * (-(yi_bin * log(p) + (1.0 - yi_bin) * log(1.0 - p)));
      } else {
        const double d = pred - yi_raw;
        lval = wi * d * d;
      }
      if (use_smem) {
        AtomicAddDouble(&sm_l[fa], lval);
        AtomicAddDouble(&sm_w[fa], wi);
      } else {
        AtomicAddDouble(&out_loss_fa[fa], lval);
        AtomicAddDouble(&out_w_fa[fa], wi);
      }
    }
  }
  if (use_smem) {
    __syncthreads();
    for (int k = threadIdx.x; k < fa_cnt; k += blockDim.x) {
      if (sm_l[k] != 0.0) AtomicAddDouble(&out_loss_fa[k], sm_l[k]);
      if (sm_w[k] != 0.0) AtomicAddDouble(&out_w_fa[k], sm_w[k]);
    }
  }
}

// ============================================================================
// Binary Logistic Loss / Gradient / Active-Set Hessian Kernels
// ============================================================================

__global__ void BinaryLogisticLossGradKernel(const double* __restrict__ X,
                                             const double* __restrict__ y,
                                             const double* __restrict__ sw,
                                             const uint8_t* __restrict__ fids,
                                             int64_t n_rows,
                                             int M,
                                             int skip_fold,
                                             int fit_intercept,
                                             int soft_labels,
                                             int compute_grad,
                                             const double* __restrict__ w,
                                             double b,
                                             double* __restrict__ out_loss,
                                             double* __restrict__ out_g) {
  __shared__ double s_loss[8];
  const int D = (fit_intercept != 0) ? (M + 1) : M;
  extern __shared__ double sm_g[];
  const bool use_sm_g = (compute_grad != 0 && D <= 512);
  if (use_sm_g) {
    for (int j = threadIdx.x; j < D; j += blockDim.x) sm_g[j] = 0.0;
    __syncthreads();
  }

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double loc_loss = 0.0;
  for (int64_t i = tid; i < n_rows; i += stride) {
    if (skip_fold >= 0 && fids != nullptr && static_cast<int>(fids[i]) == skip_fold) continue;
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (wi == 0.0) continue;
    const double* row = X + i * static_cast<int64_t>(M);
    double z = b;
    for (int j = 0; j < M; ++j) z += row[j] * w[j];
    const double yi = BinaryLoglossTargetDev(y[i], soft_labels);
    double p = 0.0, sp = 0.0;
    if (z >= 0.0) {
      const double emz = exp(-z);
      p = 1.0 / (1.0 + emz);
      sp = z + log1p(emz);
    } else {
      const double ez = exp(z);
      p = ez / (1.0 + ez);
      sp = log1p(ez);
    }
    loc_loss += wi * (sp - yi * z);
    if (compute_grad != 0) {
      const double diff = wi * (p - yi);
      double* g_dst = use_sm_g ? sm_g : out_g;
      for (int j = 0; j < M; ++j) AtomicAddDouble(&g_dst[j], diff * row[j]);
      if (fit_intercept != 0) AtomicAddDouble(&g_dst[M], diff);
    }
  }
  const double bl = BlockReduceSum(loc_loss, s_loss);
  if (threadIdx.x == 0) AtomicAddDouble(out_loss, bl);
  if (use_sm_g) {
    __syncthreads();
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
      if (sm_g[j] != 0.0) AtomicAddDouble(&out_g[j], sm_g[j]);
    }
  }
}

// Compute per-row IRLS Hessian weight hv[i] = wi * max(1e-8, p*(1-p)) (0 for skipped fold rows).
__global__ void BinaryLogisticIRLSWeightsKernel(const double* __restrict__ X,
                                                const double* __restrict__ sw,
                                                const uint8_t* __restrict__ fids,
                                                int64_t n_rows,
                                                int M,
                                                int skip_fold,
                                                const double* __restrict__ w,
                                                double b,
                                                double* __restrict__ out_hv) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_rows; i += stride) {
    if (skip_fold >= 0 && fids != nullptr && static_cast<int>(fids[i]) == skip_fold) {
      out_hv[i] = 0.0;
      continue;
    }
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (wi == 0.0) {
      out_hv[i] = 0.0;
      continue;
    }
    const double* row = X + i * static_cast<int64_t>(M);
    double z = b;
    for (int j = 0; j < M; ++j) z += row[j] * w[j];
    const double p = StableSigmoidDev(z);
    const double pv = p * (1.0 - p);
    out_hv[i] = wi * (pv > 1e-8 ? pv : 1e-8);
  }
}

// Shared-memory tiled active-set Hessian H_act[Da, Da] using precomputed hv[n_rows].
__global__ void ActiveHessianSYRKKernel(const double* __restrict__ X,
                                        const double* __restrict__ hv,
                                        const int* __restrict__ act_cols,
                                        int64_t n_rows,
                                        int64_t M,
                                        int Ma,
                                        int fit_intercept,
                                        double* __restrict__ out_H) {
  constexpr int kTileM = 16;
  constexpr int kTileR = 32;
  const int Da = (fit_intercept != 0) ? (Ma + 1) : Ma;
  const int tj = static_cast<int>(blockIdx.y);
  const int tk = static_cast<int>(blockIdx.z);
  if (tk < tj) return;

  const int j0 = tj * kTileM;
  const int k0 = tk * kTileM;
  const int lx = threadIdx.x;
  const int ly = threadIdx.y;
  const int tid = ly * kTileM + lx;
  const int a = j0 + ly;
  const int c = k0 + lx;

  __shared__ double sA[kTileR][kTileM + 1];
  __shared__ double sB[kTileR][kTileM + 1];
  __shared__ double sW[kTileR];

  double acc = 0.0;
  const int64_t rows_per_block = (n_rows + gridDim.x - 1) / gridDim.x;
  const int64_t r_begin = static_cast<int64_t>(blockIdx.x) * rows_per_block;
  const int64_t r_end = (r_begin + rows_per_block < n_rows) ? (r_begin + rows_per_block) : n_rows;

  for (int64_t r_base = r_begin; r_base < r_end; r_base += kTileR) {
    const int r_cnt = static_cast<int>((r_base + kTileR <= r_end) ? kTileR : (r_end - r_base));
    if (tid < r_cnt) sW[tid] = hv[r_base + tid];
    __syncthreads();

    for (int idx = tid; idx < r_cnt * kTileM; idx += blockDim.x * blockDim.y) {
      const int rr = idx / kTileM;
      const int cc = idx - rr * kTileM;
      const int64_t row_id = r_base + rr;
      const int idxA = j0 + cc;
      if (idxA < Ma) {
        sA[rr][cc] = X[row_id * M + act_cols[idxA]];
      } else if (fit_intercept != 0 && idxA == Ma) {
        sA[rr][cc] = 1.0;
      } else {
        sA[rr][cc] = 0.0;
      }
      if (tk != tj) {
        const int idxB = k0 + cc;
        if (idxB < Ma) {
          sB[rr][cc] = X[row_id * M + act_cols[idxB]];
        } else if (fit_intercept != 0 && idxB == Ma) {
          sB[rr][cc] = 1.0;
        } else {
          sB[rr][cc] = 0.0;
        }
      }
    }
    __syncthreads();

    if (a < Da && c < Da && c >= a) {
      for (int rr = 0; rr < r_cnt; ++rr) {
        const double hvi = sW[rr];
        if (hvi == 0.0) continue;
        const double va = sA[rr][ly];
        const double vc = (tk == tj) ? sA[rr][lx] : sB[rr][lx];
        acc += hvi * va * vc;
      }
    }
    __syncthreads();
  }
  if (a < Da && c < Da && c >= a && acc != 0.0) {
    AtomicAddDouble(&out_H[a * Da + c], acc);
  }
}

void FitNonNegativeLogisticCoreCUDA(const double* d_X,
                                    const double* d_y,
                                    const double* d_sw,
                                    const uint8_t* d_fids,
                                    int64_t n_rows,
                                    int64_t n_train_rows,
                                    int skip_fold,
                                    double sum_w,
                                    int n_models,
                                    double alpha,
                                    bool fit_intercept,
                                    bool simplex,
                                    int max_iter,
                                    double tol,
                                    const double* init_w,
                                    double init_b,
                                    double* out_weights,
                                    double* out_intercept,
                                    bool soft_labels = false) {
  const size_t M = static_cast<size_t>(n_models);
  const double inv_w = 1.0 / sum_w;
  const size_t D = fit_intercept ? (M + 1) : M;

  std::vector<double> w(M, 1.0 / static_cast<double>(M));
  double b = fit_intercept ? init_b : 0.0;
  if (init_w != nullptr) {
    for (size_t j = 0; j < M; ++j) w[j] = std::max(0.0, init_w[j]);
    if (simplex) detail::ProjectSimplex(&w);
  }

  ScopedDeviceBuf d_w, d_loss, d_g, d_hv, d_act, d_H;
  d_w.Allocate(M * sizeof(double));
  d_loss.Allocate(sizeof(double));
  d_g.Allocate(D * sizeof(double));
  d_hv.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
  d_act.Allocate(M * sizeof(int));
  d_H.Allocate(D * D * sizeof(double));

  const unsigned int row_grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
  const size_t smem_g = (D <= 512) ? (D * sizeof(double)) : 0;

  auto eval_loss_only = [&](const std::vector<double>& cur_w, double cur_b) -> double {
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w.ptr, cur_w.data(), M * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_loss.ptr, 0, sizeof(double)));
    BinaryLogisticLossGradKernel<<<row_grid, kBlockThreads>>>(
        d_X, d_y, d_sw, d_fids, n_rows, n_models, skip_fold, fit_intercept ? 1 : 0,
        soft_labels ? 1 : 0, /*compute_grad=*/0, d_w.As<double>(), cur_b,
        d_loss.As<double>(), nullptr);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    double h_loss = 0.0;
    CUDASUCCESS_OR_FATAL(cudaMemcpy(&h_loss, d_loss.ptr, sizeof(double), cudaMemcpyDeviceToHost));
    h_loss *= inv_w;
    double reg = 0.0;
    for (size_t j = 0; j < M; ++j) reg += cur_w[j] * cur_w[j];
    return h_loss + 0.5 * alpha * reg;
  };

  auto eval_loss_and_grad = [&](const std::vector<double>& cur_w, double cur_b,
                                double* out_f, std::vector<double>* out_g) {
    out_g->assign(D, 0.0);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w.ptr, cur_w.data(), M * sizeof(double), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_loss.ptr, 0, sizeof(double)));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_g.ptr, 0, D * sizeof(double)));
    BinaryLogisticLossGradKernel<<<row_grid, kBlockThreads, smem_g>>>(
        d_X, d_y, d_sw, d_fids, n_rows, n_models, skip_fold, fit_intercept ? 1 : 0,
        soft_labels ? 1 : 0, /*compute_grad=*/1, d_w.As<double>(), cur_b,
        d_loss.As<double>(), d_g.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    double h_loss = 0.0;
    CUDASUCCESS_OR_FATAL(cudaMemcpy(&h_loss, d_loss.ptr, sizeof(double), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(out_g->data(), d_g.ptr, D * sizeof(double), cudaMemcpyDeviceToHost));
    h_loss *= inv_w;
    double reg = 0.0;
    for (size_t j = 0; j < M; ++j) {
      (*out_g)[j] = (*out_g)[j] * inv_w + alpha * cur_w[j];
      reg += cur_w[j] * cur_w[j];
    }
    if (fit_intercept) (*out_g)[M] *= inv_w;
    *out_f = h_loss + 0.5 * alpha * reg;
  };

  std::vector<double> g(D, 0.0), w_target(M), w_cand(M);
  double f_val = 0.0;
  bool have_fg = false;

  // Stage 1: Cheap O(N*M) BB-SPG warm-up for cold-started large non-simplex problems (matching CPU training-row gate).
  if (!simplex && init_w == nullptr && M >= 8 && n_train_rows >= 4096) {
    eval_loss_and_grad(w, b, &f_val, &g);
    have_fg = true;
    const double bb_stop_tol = std::max(5e-4, 100.0 * tol);
    double bb_step = 1.0;
    std::vector<double> g_cand(D, 0.0);
    std::vector<double> f_hist;
    f_hist.reserve(8);
    f_hist.push_back(f_val);
    const int bb_iters = std::min(max_iter, 25);
    for (int bit = 0; bit < bb_iters; ++bit) {
      double pg_inf = fit_intercept ? std::fabs(g[M]) : 0.0;
      for (size_t j = 0; j < M; ++j) {
        pg_inf = std::max(pg_inf, std::fabs(w[j] - std::max(0.0, w[j] - g[j])));
      }
      if (pg_inf <= bb_stop_tol) break;
      double f_ref = f_hist[0];
      for (double fv : f_hist) f_ref = std::max(f_ref, fv);
      double step = bb_step;
      double f_next = f_val;
      double b_cand = b;
      bool accepted = false;
      for (int ls = 0; ls < 12; ++ls) {
        double d_dot_g = 0.0;
        for (size_t j = 0; j < M; ++j) {
          w_cand[j] = std::max(0.0, w[j] - step * g[j]);
          d_dot_g += (w_cand[j] - w[j]) * g[j];
        }
        b_cand = fit_intercept ? (b - step * g[M]) : 0.0;
        if (fit_intercept) d_dot_g += (b_cand - b) * g[M];
        if (ls == 0) {
          eval_loss_and_grad(w_cand, b_cand, &f_next, &g_cand);
        } else {
          f_next = eval_loss_only(w_cand, b_cand);
        }
        if (f_next <= f_ref + 1e-4 * d_dot_g) {
          if (ls > 0) eval_loss_and_grad(w_cand, b_cand, &f_next, &g_cand);
          accepted = true;
          break;
        }
        step *= 0.5;
      }
      if (!accepted) break;
      double s_dot_s = 0.0, s_dot_y = 0.0, y_dot_y = 0.0;
      for (size_t j = 0; j < M; ++j) {
        const double sj = w_cand[j] - w[j];
        const double yj = g_cand[j] - g[j];
        s_dot_s += sj * sj;
        s_dot_y += sj * yj;
        y_dot_y += yj * yj;
      }
      if (fit_intercept) {
        const double sb = b_cand - b;
        const double yb = g_cand[M] - g[M];
        s_dot_s += sb * sb;
        s_dot_y += sb * yb;
        y_dot_y += yb * yb;
      }
      w.swap(w_cand);
      b = b_cand;
      f_val = f_next;
      g.swap(g_cand);
      if (f_hist.size() >= 6) f_hist.erase(f_hist.begin());
      f_hist.push_back(f_val);
      if (s_dot_y > 1e-18 && s_dot_s > 1e-24) {
        const double raw_bb = ((bit & 1) == 0) ? (s_dot_s / s_dot_y) : (s_dot_y / std::max(y_dot_y, 1e-24));
        bb_step = std::min(1e4, std::max(1e-4, raw_bb));
      } else {
        bb_step = 1.0;
      }
    }
  }

  // Stage 2: Exact Active-Set Damped Newton with GPU tiled Hessian.
  const int newton_iters = std::min(max_iter, 60);
  std::vector<int> act_cols;
  act_cols.reserve(M);
  std::vector<double> H_act, g_act, lb_act, step_act, d(D, 0.0);

  for (int it = 0; it < newton_iters; ++it) {
    if (!have_fg) {
      eval_loss_and_grad(w, b, &f_val, &g);
      have_fg = true;
    }
    if (!simplex) {
      double pg_inf = fit_intercept ? std::fabs(g[M]) : 0.0;
      for (size_t j = 0; j < M; ++j) {
        pg_inf = std::max(pg_inf, std::fabs(w[j] - std::max(0.0, w[j] - g[j])));
      }
      if (pg_inf <= tol) break;
    }

    act_cols.clear();
    if (!simplex) {
      for (size_t j = 0; j < M; ++j) {
        if (w[j] > 0.0 || g[j] < -1e-12) act_cols.push_back(static_cast<int>(j));
      }
    } else {
      for (size_t j = 0; j < M; ++j) act_cols.push_back(static_cast<int>(j));
    }
    const size_t Ma = act_cols.size();
    const size_t Da = fit_intercept ? (Ma + 1) : Ma;
    if (Da == 0) break;

    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w.ptr, w.data(), M * sizeof(double), cudaMemcpyHostToDevice));
    BinaryLogisticIRLSWeightsKernel<<<row_grid, kBlockThreads>>>(
        d_X, d_sw, d_fids, n_rows, n_models, skip_fold, d_w.As<double>(), b, d_hv.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    if (Ma > 0) {
      CUDASUCCESS_OR_FATAL(cudaMemcpy(d_act.ptr, act_cols.data(), Ma * sizeof(int), cudaMemcpyHostToDevice));
    }
    CUDASUCCESS_OR_FATAL(cudaMemset(d_H.ptr, 0, Da * Da * sizeof(double)));
    const unsigned int tiles = static_cast<unsigned int>((Da + 15) / 16);
    const unsigned int r_blocks = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + 1023) / 1024, std::max<int64_t>(1, 128 / std::max<unsigned int>(1u, tiles))));
    ActiveHessianSYRKKernel<<<dim3(r_blocks, tiles, tiles), dim3(16, 16)>>>(
        d_X, d_hv.As<double>(), d_act.As<int>(), n_rows, static_cast<int64_t>(M),
        static_cast<int>(Ma), fit_intercept ? 1 : 0, d_H.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    H_act.assign(Da * Da, 0.0);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(H_act.data(), d_H.ptr, Da * Da * sizeof(double), cudaMemcpyDeviceToHost));
    for (size_t a = 0; a < Da; ++a) {
      for (size_t c = a; c < Da; ++c) {
        const double val = H_act[a * Da + c] * inv_w;
        H_act[a * Da + c] = val;
        H_act[c * Da + a] = val;
      }
      H_act[a * Da + a] += (a < Ma ? alpha : 0.0) + 1e-10;
    }

    std::fill(d.begin(), d.end(), 0.0);
    if (!simplex) {
      g_act.resize(Da);
      lb_act.resize(Da);
      for (size_t a = 0; a < Ma; ++a) {
        const size_t col = static_cast<size_t>(act_cols[a]);
        g_act[a] = g[col];
        lb_act[a] = -w[col];
      }
      if (fit_intercept) {
        g_act[Ma] = g[M];
        lb_act[Ma] = -std::numeric_limits<double>::infinity();
      }
      detail::SolveBoxConstrainedQP(H_act, g_act, lb_act, Da, &step_act);
      for (size_t a = 0; a < Ma; ++a) d[static_cast<size_t>(act_cols[a])] = step_act[a];
      if (fit_intercept) d[M] = step_act[Ma];
    } else {
      const std::vector<double>& H = H_act;
      std::vector<double> H_eff(M * M, 0.0);
      std::vector<double> g_eff(M, 0.0);
      const double inv_hbb = fit_intercept ? (1.0 / H[M * D + M]) : 0.0;
      for (size_t j = 0; j < M; ++j) {
        g_eff[j] = g[j] - (fit_intercept ? (H[j * D + M] * inv_hbb * g[M]) : 0.0);
        for (size_t k = 0; k < M; ++k) {
          H_eff[j * M + k] = H[j * D + k] - (fit_intercept ? (H[j * D + M] * inv_hbb * H[k * D + M]) : 0.0);
        }
      }
      double frob2 = 0.0, max_row_sum = 0.0;
      for (size_t j = 0; j < M; ++j) {
        double row_sum = 0.0;
        for (size_t k = 0; k < M; ++k) {
          const double v_jk = H_eff[j * M + k];
          frob2 += v_jk * v_jk;
          row_sum += std::fabs(v_jk);
        }
        max_row_sum = std::max(max_row_sum, row_sum);
      }
      const double L = std::min(std::sqrt(frob2), max_row_sum);
      const double step_f = 1.0 / std::max(L, 1e-8);
      w_target = w;
      std::vector<double> y_acc = w, w_next(M);
      double tk = 1.0;
      for (int fi = 0; fi < 250; ++fi) {
        for (size_t j = 0; j < M; ++j) {
          double gr = g_eff[j];
          for (size_t k = 0; k < M; ++k) gr += H_eff[j * M + k] * (y_acc[k] - w[k]);
          w_next[j] = y_acc[j] - step_f * gr;
        }
        detail::ProjectSimplex(&w_next);
        double max_mv = 0.0, rdot = 0.0;
        for (size_t j = 0; j < M; ++j) {
          const double mv = w_next[j] - w_target[j];
          max_mv = std::max(max_mv, std::fabs(mv));
          rdot += (y_acc[j] - w_next[j]) * mv;
        }
        if (rdot > 0.0) {
          tk = 1.0;
          y_acc = w_next;
        } else {
          const double t_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * tk * tk));
          const double beta = (tk - 1.0) / t_next;
          for (size_t j = 0; j < M; ++j) y_acc[j] = w_next[j] + beta * (w_next[j] - w_target[j]);
          tk = t_next;
        }
        w_target.swap(w_next);
        if (max_mv <= 1e-11) break;
      }
      for (size_t j = 0; j < M; ++j) d[j] = w_target[j] - w[j];
      if (fit_intercept) {
        double hbd = 0.0;
        for (size_t j = 0; j < M; ++j) hbd += H[M * D + j] * d[j];
        d[M] = -(g[M] + hbd) * inv_hbb;
      }
    }

    double dir_deriv = 0.0, max_d = 0.0;
    for (size_t j = 0; j < D; ++j) {
      dir_deriv += g[j] * d[j];
      max_d = std::max(max_d, std::fabs(d[j]));
    }
    if (max_d <= tol || dir_deriv >= -1e-15) break;

    double t_ls = 1.0, b_cand = b, f_next = f_val;
    std::vector<double> g_next;
    bool accepted = false, have_next_fg = false;
    for (int ls = 0; ls < 25; ++ls) {
      for (size_t j = 0; j < M; ++j) w_cand[j] = std::max(0.0, w[j] + t_ls * d[j]);
      b_cand = fit_intercept ? (b + t_ls * d[M]) : 0.0;
      if (ls == 0) {
        eval_loss_and_grad(w_cand, b_cand, &f_next, &g_next);
        have_next_fg = true;
      } else {
        f_next = eval_loss_only(w_cand, b_cand);
        have_next_fg = false;
      }
      if (f_next <= f_val + 1e-4 * t_ls * dir_deriv) {
        accepted = true;
        break;
      }
      t_ls *= 0.5;
    }
    if (!accepted) break;
    double max_step = fit_intercept ? std::fabs(b_cand - b) : 0.0;
    for (size_t j = 0; j < M; ++j) max_step = std::max(max_step, std::fabs(w_cand[j] - w[j]));
    w.swap(w_cand);
    b = b_cand;
    f_val = f_next;
    if (have_next_fg) {
      g.swap(g_next);
      have_fg = true;
    } else {
      have_fg = false;
    }
    if (max_step <= tol) break;
  }

  double w_sum = 0.0;
  for (size_t j = 0; j < M; ++j) {
    if (w[j] < 1e-12) w[j] = 0.0;
    w_sum += w[j];
  }
  if (simplex && w_sum > 0.0) {
    for (size_t j = 0; j < M; ++j) w[j] /= w_sum;
  }
  for (size_t j = 0; j < M; ++j) out_weights[j] = w[j];
  if (out_intercept != nullptr) *out_intercept = fit_intercept ? b : 0.0;
}

// ============================================================================
// Exact Tie-Aware CUB Ranking Metrics (ROC-AUC, PR-AUC, Threshold, Rank-Mean)
// ============================================================================

struct IntMaxOp {
  __device__ __forceinline__ int32_t operator()(int32_t a, int32_t b) const { return a > b ? a : b; }
};

struct RankingScratchCUDA {
  int64_t cap = 0;
  ScopedDeviceBuf keys_in, keys_out, idx_in, idx_out;
  ScopedDeviceBuf pos_w, neg_w, cum_pos, cum_neg;
  ScopedDeviceBuf start_in, start_out;
  ScopedDeviceBuf temp_buf;
  ScopedDeviceBuf scalars;
  ScopedDeviceBuf bad_row;
  size_t sort_bytes = 0, scan_d_bytes = 0, scan_i_bytes = 0, reduce_bytes = 0;

  void Ensure(int64_t n) {
    if (n <= cap && cap > 0) return;
    cap = n;
    const size_t nu = static_cast<size_t>(n);
    keys_in.Allocate(nu * sizeof(uint64_t));
    keys_out.Allocate(nu * sizeof(uint64_t));
    idx_in.Allocate(nu * sizeof(int32_t));
    idx_out.Allocate(nu * sizeof(int32_t));
    pos_w.Allocate(nu * sizeof(double));
    neg_w.Allocate(nu * sizeof(double));
    cum_pos.Allocate(nu * sizeof(double));
    cum_neg.Allocate(nu * sizeof(double));
    start_in.Allocate(nu * sizeof(int32_t));
    start_out.Allocate(nu * sizeof(int32_t));
    scalars.Allocate(8 * sizeof(double));
    bad_row.Allocate(sizeof(CudaUll));

    sort_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        nullptr, sort_bytes, keys_in.As<uint64_t>(), keys_out.As<uint64_t>(),
        idx_in.As<int32_t>(), idx_out.As<int32_t>(), static_cast<int>(n)));
    scan_d_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
        nullptr, scan_d_bytes, pos_w.As<double>(), cum_pos.As<double>(), static_cast<int>(n)));
    scan_i_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
        nullptr, scan_i_bytes, start_in.As<int32_t>(), start_out.As<int32_t>(), IntMaxOp{}, static_cast<int>(n)));
    reduce_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceReduce::Sum(
        nullptr, reduce_bytes, pos_w.As<double>(), scalars.As<double>(), static_cast<int>(n)));
    temp_buf.Allocate(std::max({sort_bytes, scan_d_bytes, scan_i_bytes, reduce_bytes, size_t{1}}));
  }
};

__global__ void PrepDescKeysKernel(const double* __restrict__ scores,
                                   int64_t n,
                                   uint64_t* __restrict__ out_keys,
                                   int32_t* __restrict__ out_idx,
                                   CudaUll* __restrict__ out_bad_row) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n; i += stride) {
    const double s = scores[i];
    if (!isfinite(s)) {
      atomicMin(out_bad_row, static_cast<CudaUll>(i));
      out_keys[i] = 0ULL;
    } else {
      out_keys[i] = DoubleToDescSortKeyDev(s);
    }
    out_idx[i] = static_cast<int32_t>(i);
  }
}

__global__ void BuildSortedWeightsAndStartsKernel(const uint64_t* __restrict__ keys_sorted,
                                                  const int32_t* __restrict__ idx_sorted,
                                                  const double* __restrict__ y,
                                                  const double* __restrict__ sw,
                                                  int64_t n,
                                                  double* __restrict__ pos_w,
                                                  double* __restrict__ neg_w,
                                                  int32_t* __restrict__ start_marker) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t t = tid; t < n; t += stride) {
    const int32_t orig = idx_sorted[t];
    const double wi = (sw != nullptr) ? sw[orig] : 1.0;
    const bool is_pos = (y[orig] > 0.0);
    pos_w[t] = is_pos ? wi : 0.0;
    neg_w[t] = is_pos ? 0.0 : wi;
    const bool is_start = (t == 0) || (keys_sorted[t] != keys_sorted[t - 1]);
    start_marker[t] = is_start ? static_cast<int32_t>(t) : -1;
  }
}

__global__ void ComputeAUCOrAPContribKernel(const uint64_t* __restrict__ keys_sorted,
                                            const double* __restrict__ cum_pos,
                                            const double* __restrict__ cum_neg,
                                            const int32_t* __restrict__ group_start,
                                            int64_t n,
                                            int is_ap,
                                            double* __restrict__ out_contrib) {
  const double total_pos = cum_pos[n - 1];
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t t = tid; t < n; t += stride) {
    const bool is_end = (t == n - 1) || (keys_sorted[t] != keys_sorted[t + 1]);
    double c = 0.0;
    if (is_end) {
      const int32_t lo = group_start[t];
      const double prev_p = (lo > 0) ? cum_pos[lo - 1] : 0.0;
      const double prev_n = (lo > 0) ? cum_neg[lo - 1] : 0.0;
      const double tp = cum_pos[t];
      const double fp = cum_neg[t];
      const double g_pos = tp - prev_p;
      const double g_neg = fp - prev_n;
      if (is_ap == 0) {
        c = g_neg * (prev_p + 0.5 * g_pos);
      } else {
        if (g_pos > 0.0 && (tp + fp) > 0.0 && total_pos > 0.0) {
          c = (g_pos / total_pos) * (tp / (tp + fp));
        }
      }
    }
    out_contrib[t] = c;
  }
}

// metric_kind: 2 = NegROCAUC (1 - AUC), 3 = NegPRAUC (1 - AP).
double ComputeRankingMetricOnDevice(const double* d_scores,
                                    const double* d_y,
                                    const double* d_sw,
                                    int64_t n_rows,
                                    int metric_kind,
                                    RankingScratchCUDA* sc) {
  if (n_rows <= 0) return 1.0;
  if (n_rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("ComputeRankingMetricOnDevice: n_rows (%" PRId64 ") exceeds int32 limit", n_rows);
  }
  sc->Ensure(n_rows);
  const CudaUll ull_max = ULLONG_MAX;
  CUDASUCCESS_OR_FATAL(cudaMemcpy(sc->bad_row.ptr, &ull_max, sizeof(ull_max), cudaMemcpyHostToDevice));
  const unsigned int grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 2048LL));
  PrepDescKeysKernel<<<grid, kBlockThreads>>>(
      d_scores, n_rows, sc->keys_in.As<uint64_t>(), sc->idx_in.As<int32_t>(),
      sc->bad_row.As<CudaUll>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CudaUll h_bad = ULLONG_MAX;
  CUDASUCCESS_OR_FATAL(cudaMemcpy(&h_bad, sc->bad_row.ptr, sizeof(h_bad), cudaMemcpyDeviceToHost));
  if (h_bad != ULLONG_MAX) {
    if (metric_kind == 2) return 1.0;
    Log::Fatal("ComputeNegPRAUC: scores[%" PRId64 "] must be finite", static_cast<int64_t>(h_bad));
  }

  CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
      sc->temp_buf.ptr, sc->sort_bytes,
      sc->keys_in.As<uint64_t>(), sc->keys_out.As<uint64_t>(),
      sc->idx_in.As<int32_t>(), sc->idx_out.As<int32_t>(), static_cast<int>(n_rows)));
  BuildSortedWeightsAndStartsKernel<<<grid, kBlockThreads>>>(
      sc->keys_out.As<uint64_t>(), sc->idx_out.As<int32_t>(), d_y, d_sw, n_rows,
      sc->pos_w.As<double>(), sc->neg_w.As<double>(), sc->start_in.As<int32_t>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
      sc->temp_buf.ptr, sc->scan_d_bytes, sc->pos_w.As<double>(), sc->cum_pos.As<double>(), static_cast<int>(n_rows)));
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
      sc->temp_buf.ptr, sc->scan_d_bytes, sc->neg_w.As<double>(), sc->cum_neg.As<double>(), static_cast<int>(n_rows)));
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
      sc->temp_buf.ptr, sc->scan_i_bytes, sc->start_in.As<int32_t>(), sc->start_out.As<int32_t>(),
      IntMaxOp{}, static_cast<int>(n_rows)));

  double total_pos = 0.0, total_neg = 0.0;
  CUDASUCCESS_OR_FATAL(cudaMemcpy(&total_pos, sc->cum_pos.As<double>() + (n_rows - 1), sizeof(double), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(&total_neg, sc->cum_neg.As<double>() + (n_rows - 1), sizeof(double), cudaMemcpyDeviceToHost));
  if (metric_kind == 2) {
    if (total_pos <= 0.0 || total_neg <= 0.0) return 0.5;
  } else {
    if (total_pos <= 0.0) return 1.0;
  }

  // Deterministic CUB reduction (reusing pos_w buffer) eliminates cross-block atomic races across runs.
  ComputeAUCOrAPContribKernel<<<grid, kBlockThreads>>>(
      sc->keys_out.As<uint64_t>(), sc->cum_pos.As<double>(), sc->cum_neg.As<double>(),
      sc->start_out.As<int32_t>(), n_rows, (metric_kind == 3) ? 1 : 0, sc->pos_w.As<double>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CUDASUCCESS_OR_FATAL(cub::DeviceReduce::Sum(
      sc->temp_buf.ptr, sc->reduce_bytes,
      sc->pos_w.As<double>(), sc->scalars.As<double>(), static_cast<int>(n_rows)));
  double num = 0.0;
  CUDASUCCESS_OR_FATAL(cudaMemcpy(&num, sc->scalars.ptr, sizeof(double), cudaMemcpyDeviceToHost));
  if (metric_kind == 2) {
    return 1.0 - (num / (total_pos * total_neg));
  }
  return 1.0 - num;
}

struct ThresholdCand {
  double score;
  double thr;
  double prec;
  double rec;
  int64_t pos;
};

__global__ void FindBestThresholdBlockKernel(const double* __restrict__ scores,
                                             const uint64_t* __restrict__ keys_sorted,
                                             const int32_t* __restrict__ idx_sorted,
                                             const double* __restrict__ cum_pos,
                                             const double* __restrict__ cum_neg,
                                             int64_t n,
                                             int metric_kind,
                                             double beta2,
                                             ThresholdCand* __restrict__ block_best) {
  __shared__ ThresholdCand s_cand[kBlockThreads];
  const double total_pos = cum_pos[n - 1];
  const double total_neg = cum_neg[n - 1];
  ThresholdCand best{-1e308, 0.5, 0.0, 0.0, n};

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t t = tid; t < n; t += stride) {
    const bool is_end = (t == n - 1) || (keys_sorted[t] != keys_sorted[t + 1]);
    if (!is_end) continue;
    const double tp = cum_pos[t];
    const double fp = cum_neg[t];
    const double fn = (t + 1 < n) ? fmax(0.0, total_pos - tp) : 0.0;
    const double tn = (t + 1 < n) ? fmax(0.0, total_neg - fp) : 0.0;
    const double prec = (tp + fp > 0.0) ? (tp / (tp + fp)) : 0.0;
    const double rec = tp / total_pos;
    double sv = 0.0;
    if (metric_kind == 0 || metric_kind == 1) {
      const double denom = (1.0 + beta2) * tp + beta2 * fn + fp;
      sv = (denom > 0.0) ? ((1.0 + beta2) * tp / denom) : 0.0;
    } else if (metric_kind == 2) {
      sv = rec - (fp / total_neg);
    } else {
      const double d = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn);
      sv = (d > 0.0) ? ((tp * tn - fp * fn) / sqrt(d)) : 0.0;
    }
    if (sv > best.score || (sv == best.score && t < best.pos)) {
      const double cur_s = scores[idx_sorted[t]];
      const double thr = (t + 1 < n) ? (0.5 * (cur_s + scores[idx_sorted[t + 1]])) : cur_s;
      best = {sv, thr, prec, rec, t};
    }
  }
  s_cand[threadIdx.x] = best;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      const ThresholdCand& o = s_cand[threadIdx.x + s];
      ThresholdCand& c = s_cand[threadIdx.x];
      if (o.score > c.score || (o.score == c.score && o.pos < c.pos)) c = o;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) block_best[blockIdx.x] = s_cand[0];
}

void OptimizeBinaryThresholdOnDevice(const double* d_scores,
                                     const double* d_y,
                                     const double* d_sw,
                                     int64_t n_rows,
                                     int metric_kind,
                                     double beta,
                                     RankingScratchCUDA* sc,
                                     double* out_stats) {
  if (metric_kind < 0 || metric_kind > 3) {
    Log::Fatal("FLC_OptimizeBinaryThreshold: invalid metric_kind %d", metric_kind);
  }
  if (metric_kind == 1 && !(std::isfinite(beta) && beta > 0.0)) {
    Log::Fatal("FLC_OptimizeBinaryThreshold: beta (%g) must be finite and > 0", beta);
  }
  if (n_rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("FLC_OptimizeBinaryThreshold: n_rows (%" PRId64 ") exceeds int32 limit", n_rows);
  }
  sc->Ensure(n_rows);
  const CudaUll ull_max = ULLONG_MAX;
  CUDASUCCESS_OR_FATAL(cudaMemcpy(sc->bad_row.ptr, &ull_max, sizeof(ull_max), cudaMemcpyHostToDevice));
  const unsigned int grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
  PrepDescKeysKernel<<<grid, kBlockThreads>>>(
      d_scores, n_rows, sc->keys_in.As<uint64_t>(), sc->idx_in.As<int32_t>(),
      sc->bad_row.As<CudaUll>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CudaUll h_bad = ULLONG_MAX;
  CUDASUCCESS_OR_FATAL(cudaMemcpy(&h_bad, sc->bad_row.ptr, sizeof(h_bad), cudaMemcpyDeviceToHost));
  if (h_bad != ULLONG_MAX) {
    Log::Fatal("FLC_OptimizeBinaryThreshold: scores[%" PRId64 "] must be finite", static_cast<int64_t>(h_bad));
  }

  CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
      sc->temp_buf.ptr, sc->sort_bytes,
      sc->keys_in.As<uint64_t>(), sc->keys_out.As<uint64_t>(),
      sc->idx_in.As<int32_t>(), sc->idx_out.As<int32_t>(), static_cast<int>(n_rows)));
  BuildSortedWeightsAndStartsKernel<<<grid, kBlockThreads>>>(
      sc->keys_out.As<uint64_t>(), sc->idx_out.As<int32_t>(), d_y, d_sw, n_rows,
      sc->pos_w.As<double>(), sc->neg_w.As<double>(), sc->start_in.As<int32_t>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
      sc->temp_buf.ptr, sc->scan_d_bytes, sc->pos_w.As<double>(), sc->cum_pos.As<double>(), static_cast<int>(n_rows)));
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveSum(
      sc->temp_buf.ptr, sc->scan_d_bytes, sc->neg_w.As<double>(), sc->cum_neg.As<double>(), static_cast<int>(n_rows)));

  double total_pos = 0.0, total_neg = 0.0;
  CUDASUCCESS_OR_FATAL(cudaMemcpy(&total_pos, sc->cum_pos.As<double>() + (n_rows - 1), sizeof(double), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(&total_neg, sc->cum_neg.As<double>() + (n_rows - 1), sizeof(double), cudaMemcpyDeviceToHost));
  if (total_pos <= 0.0 || total_neg <= 0.0) {
    out_stats[0] = 0.5;
    out_stats[1] = 0.0;
    out_stats[2] = 0.0;
    out_stats[3] = 0.0;
    return;
  }

  ScopedDeviceBuf d_bb;
  d_bb.Allocate(static_cast<size_t>(grid) * sizeof(ThresholdCand));
  const double beta2 = (metric_kind == 1) ? (beta * beta) : 1.0;
  FindBestThresholdBlockKernel<<<grid, kBlockThreads>>>(
      d_scores, sc->keys_out.As<uint64_t>(), sc->idx_out.As<int32_t>(),
      sc->cum_pos.As<double>(), sc->cum_neg.As<double>(), n_rows, metric_kind, beta2,
      d_bb.As<ThresholdCand>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  std::vector<ThresholdCand> h_bb(grid);
  CUDASUCCESS_OR_FATAL(cudaMemcpy(h_bb.data(), d_bb.ptr, h_bb.size() * sizeof(ThresholdCand), cudaMemcpyDeviceToHost));
  ThresholdCand best{-std::numeric_limits<double>::infinity(), 0.5, 0.0, 0.0, n_rows};
  for (const auto& c : h_bb) {
    if (c.score > best.score || (c.score == best.score && c.pos < best.pos)) best = c;
  }
  out_stats[0] = best.thr;
  out_stats[1] = best.score;
  out_stats[2] = best.prec;
  out_stats[3] = best.rec;
}

// ============================================================================
// Caruana Greedy Kernels & Helper
// ============================================================================

__global__ void SingleColLossKernel(const double* __restrict__ X,
                                    const double* __restrict__ y,
                                    const double* __restrict__ sw,
                                    int64_t n_rows,
                                    int M,
                                    int is_binary,
                                    int soft_labels,
                                    double* __restrict__ out_sum_l,
                                    double* __restrict__ out_sum_w) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  const int j = static_cast<int>(blockIdx.y) * 32 + lane;
  double acc_l = 0.0;
  double acc_w = 0.0;
  const int64_t r_start = static_cast<int64_t>(blockIdx.x) * num_warps + wid;
  const int64_t r_step = static_cast<int64_t>(gridDim.x) * num_warps;
  for (int64_t i = r_start; i < n_rows; i += r_step) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (j < M) {
      const double s = X[i * static_cast<int64_t>(M) + j];
      if (is_binary != 0) {
        const double yi = BinaryLoglossTargetDev(y[i], soft_labels);
        acc_l += wi * (SoftplusDev(s) - yi * s);
      } else {
        const double d = s - y[i];
        acc_l += wi * d * d;
      }
      acc_w += wi;
    }
  }
  __shared__ double s_l[8][32];
  __shared__ double s_w[8][32];
  s_l[wid][lane] = acc_l;
  s_w[wid][lane] = acc_w;
  __syncthreads();
  if (wid == 0 && j < M) {
    double tl = 0.0, tw = 0.0;
    for (int w = 0; w < num_warps; ++w) {
      tl += s_l[w][lane];
      tw += s_w[w][lane];
    }
    AtomicAddDouble(&out_sum_l[j], tl);
    if (out_sum_w != nullptr) AtomicAddDouble(&out_sum_w[j], tw);
  }
}

__global__ void CaruanaLoglossStepKernel(const double* __restrict__ X,
                                         const double* __restrict__ running_mean,
                                         const double* __restrict__ y,
                                         const double* __restrict__ sw,
                                         const int* __restrict__ active_models,
                                         int64_t n_rows,
                                         int M,
                                         int n_active,
                                         double w_old,
                                         double w_new,
                                         int soft_labels,
                                         double* __restrict__ out_losses) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  const int ai = static_cast<int>(blockIdx.y) * 32 + lane;
  const int j = (ai < n_active) ? active_models[ai] : 0;
  double acc = 0.0;
  const int64_t r_start = static_cast<int64_t>(blockIdx.x) * num_warps + wid;
  const int64_t r_step = static_cast<int64_t>(gridDim.x) * num_warps;
  for (int64_t i = r_start; i < n_rows; i += r_step) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (wi == 0.0) continue;
    if (ai < n_active) {
      const double z = running_mean[i] * w_old + X[i * static_cast<int64_t>(M) + j] * w_new;
      const double yi = BinaryLoglossTargetDev(y[i], soft_labels);
      acc += wi * (SoftplusDev(z) - yi * z);
    }
  }
  __shared__ double s_l[8][32];
  s_l[wid][lane] = acc;
  __syncthreads();
  if (wid == 0 && ai < n_active) {
    double tot = 0.0;
    for (int w = 0; w < num_warps; ++w) tot += s_l[w][lane];
    AtomicAddDouble(&out_losses[ai], tot);
  }
}

__global__ void BlendColIntoRunningKernel(double* __restrict__ dst,
                                          const double* __restrict__ running,
                                          const double* __restrict__ col_vec,
                                          int64_t n_rows,
                                          double w_old,
                                          double w_new) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_rows; i += stride) {
    dst[i] = __dadd_rn(__dmul_rn(running[i], w_old), __dmul_rn(col_vec[i], w_new));
  }
}

__global__ void UpdateRunningFromRowMajorKernel(double* __restrict__ running,
                                                const double* __restrict__ X,
                                                int64_t n_rows,
                                                int M,
                                                int col_j,
                                                double w_old,
                                                double w_new) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_rows; i += stride) {
    running[i] = __dadd_rn(__dmul_rn(running[i], w_old), __dmul_rn(X[i * static_cast<int64_t>(M) + col_j], w_new));
  }
}

__global__ void CaruanaExactMSECandidateKernel(const double* __restrict__ X,
                                               const double* __restrict__ y,
                                               const double* __restrict__ sw,
                                               const double* __restrict__ weights,
                                               int64_t n_rows,
                                               int M,
                                               double* __restrict__ out_mse_num) {
  __shared__ double s_val[8];
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double loc = 0.0;
  for (int64_t i = tid; i < n_rows; i += stride) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (wi == 0.0) continue;
    const double* row = X + i * static_cast<int64_t>(M);
    double pred = 0.0;
    for (int j = 0; j < M; ++j) {
      const double wj = weights[j];
      if (wj != 0.0) pred += row[j] * wj;
    }
    const double d = pred - y[i];
    loc += wi * d * d;
  }
  const double b = BlockReduceSum(loc, s_val);
  if (threadIdx.x == 0 && b != 0.0) AtomicAddDouble(out_mse_num, b);
}

void FitCaruanaGreedyOnDevice(const double* d_X,
                              const double* d_y,
                              const double* d_sw,
                              int64_t n_rows,
                              int n_models,
                              double sum_w,
                              int metric_kind,
                              int max_steps,
                              int init_top_k,
                              double* out_weights,
                              double* out_best_loss,
                              bool allow_large_n_approx,
                              bool soft_labels) {
  const size_t M = static_cast<size_t>(n_models);
  const double inv_w = 1.0 / sum_w;

  // Fast exact path for metric_kind == 0 (MSE):
  // Since sum(u) == 1, MSE(u) = (1/W) sum_i w_i (sum_j u_j (X_ij - y_i))^2 = u^T R u
  // where R[j, k] = (1/W) sum_i w_i (X_ij - y_i)(X_ik - y_i). ONE GPU pass, O(M^2) total!
  if (metric_kind == 0) {
    ScopedDeviceBuf d_R;
    d_R.Allocate(M * M * sizeof(double));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_R.ptr, 0, M * M * sizeof(double)));
    const unsigned int tiles = static_cast<unsigned int>((M + 15) / 16);
    const unsigned int r_blocks = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + 1023) / 1024, std::max<int64_t>(1, 128 / std::max<unsigned int>(1u, tiles))));
    WeightedGramSYRKKernel<<<dim3(r_blocks, tiles, tiles), dim3(16, 16)>>>(
        d_X, d_y, d_sw, nullptr, 0.0, n_rows, static_cast<int64_t>(M),
        /*residual_mode=*/1, d_R.As<double>(), nullptr);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    std::vector<double> R(M * M, 0.0);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(R.data(), d_R.ptr, M * M * sizeof(double), cudaMemcpyDeviceToHost));
    for (size_t j = 0; j < M; ++j) {
      for (size_t k = j; k < M; ++k) {
        const double v = R[j * M + k] * inv_w;
        R[j * M + k] = v;
        R[k * M + j] = v;
      }
    }

    std::vector<int> counts(M, 0), best_counts(M, 0);
    std::vector<double> Rc(M, 0.0);  // R * counts
    double cRc = 0.0;
    int current_steps = 0, best_steps = 0;
    double best_loss = std::numeric_limits<double>::infinity();

    ScopedDeviceBuf d_eval_w, d_eval_mse;
    const unsigned int mse_grid = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
    auto eval_exact_mse_gpu = [&](const std::vector<int>& cur_counts, int add_j, int total_steps) -> double {
      std::vector<double> w_eval(M, 0.0);
      const double inv_s = 1.0 / static_cast<double>(total_steps);
      for (size_t k = 0; k < M; ++k) {
        const int ck = cur_counts[k] + (static_cast<int>(k) == add_j ? 1 : 0);
        w_eval[k] = static_cast<double>(ck) * inv_s;
      }
      d_eval_w.Allocate(M * sizeof(double));
      d_eval_mse.Allocate(sizeof(double));
      CUDASUCCESS_OR_FATAL(cudaMemcpy(d_eval_w.ptr, w_eval.data(), M * sizeof(double), cudaMemcpyHostToDevice));
      CUDASUCCESS_OR_FATAL(cudaMemset(d_eval_mse.ptr, 0, sizeof(double)));
      CaruanaExactMSECandidateKernel<<<mse_grid, kBlockThreads>>>(
          d_X, d_y, d_sw, d_eval_w.As<double>(), n_rows, n_models, d_eval_mse.As<double>());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      double h_num = 0.0;
      CUDASUCCESS_OR_FATAL(cudaMemcpy(&h_num, d_eval_mse.ptr, sizeof(double), cudaMemcpyDeviceToHost));
      return h_num * inv_w;
    };

    if (init_top_k > 0) {
      std::vector<int> idx(M);
      std::iota(idx.begin(), idx.end(), 0);
      std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        return R[static_cast<size_t>(a) * M + static_cast<size_t>(a)] <
               R[static_cast<size_t>(b) * M + static_cast<size_t>(b)];
      });
      const int k_init = std::min(init_top_k, max_steps);
      double init_diag_sum = 0.0;
      for (int t = 0; t < k_init; ++t) {
        const size_t m = static_cast<size_t>(idx[static_cast<size_t>(t)]);
        cRc += 2.0 * Rc[m] + R[m * M + m];
        init_diag_sum += R[m * M + m];
        for (size_t k = 0; k < M; ++k) Rc[k] += R[m * M + k];
        counts[m] += 1;
        ++current_steps;
      }
      const double raw_init = cRc / (static_cast<double>(current_steps) * static_cast<double>(current_steps));
      best_loss = (raw_init < 1e-9 * init_diag_sum)
                      ? eval_exact_mse_gpu(counts, -1, current_steps)
                      : std::max(0.0, raw_init);
      best_counts = counts;
      best_steps = current_steps;
    }

    while (current_steps < max_steps) {
      const double denom2 = static_cast<double>(current_steps + 1) * static_cast<double>(current_steps + 1);
      size_t best_j = 0;
      double step_best = std::numeric_limits<double>::infinity();
      for (size_t j = 0; j < M; ++j) {
        const double raw_num = cRc + 2.0 * Rc[j] + R[j * M + j];
        const double mag = std::fabs(cRc) + 2.0 * std::fabs(Rc[j]) + R[j * M + j];
        double cand_loss;
        if (mag > 0.0 && raw_num < 1e-9 * mag) {
          cand_loss = eval_exact_mse_gpu(counts, static_cast<int>(j), current_steps + 1);
        } else {
          cand_loss = std::max(0.0, raw_num / denom2);
        }
        if (cand_loss < step_best) {
          step_best = cand_loss;
          best_j = j;
        }
      }
      cRc += 2.0 * Rc[best_j] + R[best_j * M + best_j];
      for (size_t k = 0; k < M; ++k) Rc[k] += R[best_j * M + k];
      counts[best_j] += 1;
      ++current_steps;
      if (step_best < best_loss) {
        best_loss = step_best;
        best_counts = counts;
        best_steps = current_steps;
      }
    }

    const double denom = static_cast<double>(std::max(1, best_steps));
    for (size_t j = 0; j < M; ++j) out_weights[j] = static_cast<double>(best_counts[j]) / denom;
    if (out_best_loss != nullptr) *out_best_loss = best_loss;
    return;
  }

  // metric_kind == 1 (Binary Logloss) or 2/3 (ROC-AUC / PR-AUC) on GPU.
  ScopedDeviceBuf d_running;
  d_running.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_running.ptr, 0, static_cast<size_t>(n_rows) * sizeof(double)));

  const unsigned int row_grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 2048LL));
  const bool large_n_rank = (allow_large_n_approx && metric_kind >= 2);
  std::vector<int> active_models(M);
  std::iota(active_models.begin(), active_models.end(), 0);
  const bool need_single_losses = (init_top_k > 0) || (large_n_rank && n_models > 20);

  ScopedDeviceBuf d_X_col, d_cand;
  RankingScratchCUDA rank_sc;
  if (metric_kind >= 2) {
    d_X_col.Allocate(M * static_cast<size_t>(n_rows) * sizeof(double));
    d_cand.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
    TransposeToColMajorGPU(d_X, n_rows, n_models, d_X_col.As<double>());
  }

  std::vector<int> counts(M, 0), best_counts(M, 0);
  int current_steps = 0, best_steps = 0;
  double best_loss = std::numeric_limits<double>::infinity();

  if (need_single_losses) {
    std::vector<double> single_losses(M, std::numeric_limits<double>::infinity());
    if (metric_kind == 1) {
      ScopedDeviceBuf d_sl;
      d_sl.Allocate(M * sizeof(double));
      CUDASUCCESS_OR_FATAL(cudaMemset(d_sl.ptr, 0, M * sizeof(double)));
      const unsigned int ct = static_cast<unsigned int>((M + 31) / 32);
      const unsigned int rb = static_cast<unsigned int>(
          std::min<int64_t>((n_rows + 7) / 8, std::max<int64_t>(1, 512 / std::max<unsigned int>(1u, ct))));
      SingleColLossKernel<<<dim3(rb, ct), kBlockThreads>>>(
          d_X, d_y, d_sw, n_rows, n_models, /*is_binary=*/1, soft_labels ? 1 : 0, d_sl.As<double>(), nullptr);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      CUDASUCCESS_OR_FATAL(cudaMemcpy(single_losses.data(), d_sl.ptr, M * sizeof(double), cudaMemcpyDeviceToHost));
      for (double& v : single_losses) v *= inv_w;
    } else {
      for (int j = 0; j < n_models; ++j) {
        single_losses[static_cast<size_t>(j)] = ComputeRankingMetricOnDevice(
            d_X_col.As<double>() + static_cast<size_t>(j) * static_cast<size_t>(n_rows),
            d_y, d_sw, n_rows, metric_kind, &rank_sc);
      }
    }
    std::vector<int> idx(M);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
      return single_losses[static_cast<size_t>(a)] < single_losses[static_cast<size_t>(b)];
    });
    if (large_n_rank && n_models > 20) {
      active_models.assign(idx.begin(), idx.begin() + 20);
    }
    if (init_top_k > 0) {
      const int k_init = std::min(init_top_k, max_steps);
      for (int t = 0; t < k_init; ++t) {
        const int m = idx[static_cast<size_t>(t)];
        counts[static_cast<size_t>(m)] += 1;
        const double w_old = static_cast<double>(current_steps) / static_cast<double>(current_steps + 1);
        const double w_new = 1.0 / static_cast<double>(current_steps + 1);
        ++current_steps;
        if (metric_kind >= 2) {
          BlendColIntoRunningKernel<<<row_grid, kBlockThreads>>>(
              d_running.As<double>(), d_running.As<double>(),
              d_X_col.As<double>() + static_cast<size_t>(m) * static_cast<size_t>(n_rows),
              n_rows, w_old, w_new);
        } else {
          UpdateRunningFromRowMajorKernel<<<row_grid, kBlockThreads>>>(
              d_running.As<double>(), d_X, n_rows, n_models, m, w_old, w_new);
        }
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      }
      if (metric_kind == 1) {
        ScopedDeviceBuf d_one;
        d_one.Allocate(sizeof(double));
        CUDASUCCESS_OR_FATAL(cudaMemset(d_one.ptr, 0, sizeof(double)));
        SingleColLossKernel<<<dim3(std::min<unsigned int>(512u, static_cast<unsigned int>((n_rows + 7) / 8)), 1), kBlockThreads>>>(
            d_running.As<double>(), d_y, d_sw, n_rows, 1, 1, soft_labels ? 1 : 0, d_one.As<double>(), nullptr);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        CUDASUCCESS_OR_FATAL(cudaMemcpy(&best_loss, d_one.ptr, sizeof(double), cudaMemcpyDeviceToHost));
        best_loss *= inv_w;
      } else {
        best_loss = ComputeRankingMetricOnDevice(d_running.As<double>(), d_y, d_sw, n_rows, metric_kind, &rank_sc);
      }
      best_counts = counts;
      best_steps = current_steps;
    }
  }

  const int n_active = static_cast<int>(active_models.size());
  ScopedDeviceBuf d_active, d_step_losses;
  if (metric_kind == 1 && current_steps < max_steps) {
    d_active.Allocate(static_cast<size_t>(n_active) * sizeof(int));
    d_step_losses.Allocate(static_cast<size_t>(n_active) * sizeof(double));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_active.ptr, active_models.data(),
                                    static_cast<size_t>(n_active) * sizeof(int), cudaMemcpyHostToDevice));
  }
  std::vector<double> step_losses(static_cast<size_t>(n_active), 0.0);
  int no_improve_steps = 0;

  while (current_steps < max_steps) {
    const double w_old = static_cast<double>(current_steps) / static_cast<double>(current_steps + 1);
    const double w_new = 1.0 / static_cast<double>(current_steps + 1);
    if (metric_kind == 1) {
      CUDASUCCESS_OR_FATAL(cudaMemset(d_step_losses.ptr, 0, static_cast<size_t>(n_active) * sizeof(double)));
      const unsigned int ct = static_cast<unsigned int>((n_active + 31) / 32);
      const unsigned int rb = static_cast<unsigned int>(
          std::min<int64_t>((n_rows + 7) / 8, std::max<int64_t>(1, 512 / std::max<unsigned int>(1u, ct))));
      CaruanaLoglossStepKernel<<<dim3(rb, ct), kBlockThreads>>>(
          d_X, d_running.As<double>(), d_y, d_sw, d_active.As<int>(), n_rows, n_models, n_active,
          w_old, w_new, soft_labels ? 1 : 0, d_step_losses.As<double>());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      CUDASUCCESS_OR_FATAL(cudaMemcpy(step_losses.data(), d_step_losses.ptr,
                                      static_cast<size_t>(n_active) * sizeof(double), cudaMemcpyDeviceToHost));
      for (double& v : step_losses) v *= inv_w;
    } else {
      for (int ai = 0; ai < n_active; ++ai) {
        const int j = active_models[static_cast<size_t>(ai)];
        BlendColIntoRunningKernel<<<row_grid, kBlockThreads>>>(
            d_cand.As<double>(), d_running.As<double>(),
            d_X_col.As<double>() + static_cast<size_t>(j) * static_cast<size_t>(n_rows),
            n_rows, w_old, w_new);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        step_losses[static_cast<size_t>(ai)] =
            ComputeRankingMetricOnDevice(d_cand.As<double>(), d_y, d_sw, n_rows, metric_kind, &rank_sc);
      }
    }

    int best_ai = 0;
    double step_best = step_losses[0];
    for (int ai = 1; ai < n_active; ++ai) {
      if (step_losses[static_cast<size_t>(ai)] < step_best) {
        step_best = step_losses[static_cast<size_t>(ai)];
        best_ai = ai;
      }
    }
    const int best_j = active_models[static_cast<size_t>(best_ai)];
    counts[static_cast<size_t>(best_j)] += 1;
    ++current_steps;
    if (metric_kind >= 2) {
      BlendColIntoRunningKernel<<<row_grid, kBlockThreads>>>(
          d_running.As<double>(), d_running.As<double>(),
          d_X_col.As<double>() + static_cast<size_t>(best_j) * static_cast<size_t>(n_rows),
          n_rows, w_old, w_new);
    } else {
      UpdateRunningFromRowMajorKernel<<<row_grid, kBlockThreads>>>(
          d_running.As<double>(), d_X, n_rows, n_models, best_j, w_old, w_new);
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    if (step_best < best_loss) {
      const double gain = best_loss - step_best;
      best_loss = step_best;
      best_counts = counts;
      best_steps = current_steps;
      no_improve_steps = (gain > 1e-7) ? 0 : (no_improve_steps + 1);
    } else {
      ++no_improve_steps;
    }
    if (large_n_rank && current_steps >= 15 && no_improve_steps >= 10) break;
  }

  const double denom = static_cast<double>(std::max(1, best_steps));
  for (size_t j = 0; j < M; ++j) out_weights[j] = static_cast<double>(best_counts[j]) / denom;
  if (out_best_loss != nullptr) *out_best_loss = best_loss;
}

// ============================================================================
// Platt Calibration & Per-Family Platt Alignment on GPU
// ============================================================================

__global__ void PlattPosNegWeightKernel(const double* __restrict__ y,
                                        const double* __restrict__ sw,
                                        int64_t n_rows,
                                        double* __restrict__ out_pos_neg) {
  __shared__ double sp[8], sn[8];
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double lp = 0.0, ln = 0.0;
  for (int64_t i = tid; i < n_rows; i += stride) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (y[i] > 0.0) lp += wi;
    else ln += wi;
  }
  const double bp = BlockReduceSum(lp, sp);
  const double bn = BlockReduceSum(ln, sn);
  if (threadIdx.x == 0) {
    AtomicAddDouble(&out_pos_neg[0], bp);
    AtomicAddDouble(&out_pos_neg[1], bn);
  }
}

__global__ void PlattLossKernel(const double* __restrict__ z,
                                const double* __restrict__ y,
                                const double* __restrict__ sw,
                                int64_t n_rows,
                                double ca,
                                double cb,
                                double* __restrict__ out_lw) {
  __shared__ double sl[8], sw_s[8];
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double ll = 0.0, lw = 0.0;
  for (int64_t i = tid; i < n_rows; i += stride) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
    const double s = ca * z[i] + cb;
    ll += wi * (SoftplusDev(s) - yi * s);
    lw += wi;
  }
  const double bl = BlockReduceSum(ll, sl);
  const double bw = BlockReduceSum(lw, sw_s);
  if (threadIdx.x == 0) {
    AtomicAddDouble(&out_lw[0], bl);
    AtomicAddDouble(&out_lw[1], bw);
  }
}

__global__ void PlattGradHessKernel(const double* __restrict__ z,
                                    const double* __restrict__ y,
                                    const double* __restrict__ sw,
                                    int64_t n_rows,
                                    double a,
                                    double b,
                                    double* __restrict__ out_gh) {
  __shared__ double sbuf[8];
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double g0 = 0.0, g1 = 0.0, h00 = 0.0, h01 = 0.0, h11 = 0.0, wsum = 0.0;
  for (int64_t i = tid; i < n_rows; i += stride) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    const double yi = (y[i] > 0.0) ? 1.0 : 0.0;
    const double zi = z[i];
    const double s = a * zi + b;
    const double p = StableSigmoidDev(s);
    const double r = p - yi;
    const double pv = p * (1.0 - p);
    const double v = pv > 1e-12 ? pv : 1e-12;
    g0 += wi * r * zi;
    g1 += wi * r;
    h00 += wi * v * zi * zi;
    h01 += wi * v * zi;
    h11 += wi * v;
    wsum += wi;
  }
  const double vals[6] = {g0, g1, h00, h01, h11, wsum};
  for (int k = 0; k < 6; ++k) {
    const double red = BlockReduceSum(vals[k], sbuf);
    if (threadIdx.x == 0) AtomicAddDouble(&out_gh[k], red);
    __syncthreads();
  }
}

void FitPlattCalibrationOnDevice(const double* d_z,
                                 const double* d_y,
                                 const double* d_sw,
                                 int64_t n_rows,
                                 double* out_scale,
                                 double* out_bias,
                                 bool fit_bias) {
  double a = 1.0, b = 0.0;
  ScopedDeviceBuf d_buf;
  d_buf.Allocate(6 * sizeof(double));
  const unsigned int grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));

  CUDASUCCESS_OR_FATAL(cudaMemset(d_buf.ptr, 0, 2 * sizeof(double)));
  PlattPosNegWeightKernel<<<grid, kBlockThreads>>>(d_y, d_sw, n_rows, d_buf.As<double>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  double pos_neg[2] = {0.0, 0.0};
  CUDASUCCESS_OR_FATAL(cudaMemcpy(pos_neg, d_buf.ptr, sizeof(pos_neg), cudaMemcpyDeviceToHost));
  if (!(pos_neg[0] > 0.0) || !(pos_neg[1] > 0.0)) {
    *out_scale = a;
    *out_bias = 0.0;
    return;
  }

  auto eval_loss = [&](double ca, double cb) -> double {
    CUDASUCCESS_OR_FATAL(cudaMemset(d_buf.ptr, 0, 2 * sizeof(double)));
    PlattLossKernel<<<grid, kBlockThreads>>>(d_z, d_y, d_sw, n_rows, ca, cb, d_buf.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    double lw[2] = {0.0, 0.0};
    CUDASUCCESS_OR_FATAL(cudaMemcpy(lw, d_buf.ptr, sizeof(lw), cudaMemcpyDeviceToHost));
    return (lw[1] > 0.0) ? (lw[0] / lw[1]) : 0.0;
  };

  double cur_loss = eval_loss(a, b);
  constexpr double kMinScale = 1e-4;
  constexpr double kMaxBias = 50.0;
  constexpr double kReg = 1e-8;
  for (int it = 0; it < 60; ++it) {
    CUDASUCCESS_OR_FATAL(cudaMemset(d_buf.ptr, 0, 6 * sizeof(double)));
    PlattGradHessKernel<<<grid, kBlockThreads>>>(d_z, d_y, d_sw, n_rows, a, b, d_buf.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    double gh[6] = {};
    CUDASUCCESS_OR_FATAL(cudaMemcpy(gh, d_buf.ptr, sizeof(gh), cudaMemcpyDeviceToHost));
    if (!(gh[5] > 0.0)) break;
    const double inv_w = 1.0 / gh[5];
    const double g0 = gh[0] * inv_w;
    const double g1 = gh[1] * inv_w;
    const double h00 = gh[2] * inv_w + kReg;
    const double h01 = gh[3] * inv_w;
    const double h11 = gh[4] * inv_w + kReg;

    double da = 0.0, db = 0.0;
    if (!fit_bias) {
      da = -g0 / h00;
      if (a <= kMinScale + 1e-12 && da < 0.0) break;
    } else {
      const double det = h00 * h11 - h01 * h01;
      if (!(det > 1e-18)) break;
      da = -(h11 * g0 - h01 * g1) / det;
      db = -(-h01 * g0 + h00 * g1) / det;
      if (a <= kMinScale + 1e-12 && da < 0.0) {
        da = 0.0;
        db = -g1 / h11;
      }
    }
    if (std::max(std::fabs(da), std::fabs(db)) < 1e-10) break;
    double step = 1.0;
    bool accepted = false;
    for (int ls = 0; ls < 20; ++ls) {
      const double na = std::max(kMinScale, a + step * da);
      const double nb = fit_bias ? std::max(-kMaxBias, std::min(kMaxBias, b + step * db)) : 0.0;
      const double nl = eval_loss(na, nb);
      if (nl <= cur_loss + 1e-12) {
        a = na;
        b = nb;
        cur_loss = nl;
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted) break;
  }
  *out_scale = a;
  *out_bias = fit_bias ? b : 0.0;
}

__global__ void LinearCombineKernel(const double* __restrict__ X,
                                    int64_t n_rows,
                                    int M,
                                    const double* __restrict__ w,
                                    double b,
                                    double* __restrict__ out_z) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_rows; i += stride) {
    const double* row = X + i * static_cast<int64_t>(M);
    double acc = b;
    for (int j = 0; j < M; ++j) {
      if (w[j] != 0.0) acc += row[j] * w[j];
    }
    out_z[i] = acc;
  }
}

__global__ void ApplyAffineColsKernel(const double* __restrict__ X_in,
                                      int64_t n_rows,
                                      int M,
                                      const double* __restrict__ fam_a,
                                      const double* __restrict__ fam_b,
                                      double* __restrict__ X_out) {
  const int64_t total = n_rows * static_cast<int64_t>(M);
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = tid; idx < total; idx += stride) {
    const int j = static_cast<int>(idx % M);
    X_out[idx] = fam_a[j] * X_in[idx] + fam_b[j];
  }
}

__global__ void ColMeanVarKernel(const double* __restrict__ X,
                                 const double* __restrict__ sw,
                                 int64_t n_rows,
                                 int M,
                                 const double* __restrict__ means,
                                 double* __restrict__ out_var) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  const int j = static_cast<int>(blockIdx.y) * 32 + lane;
  const double mj = (means != nullptr && j < M) ? means[j] : 0.0;
  double acc = 0.0;
  const int64_t r_start = static_cast<int64_t>(blockIdx.x) * num_warps + wid;
  const int64_t r_step = static_cast<int64_t>(gridDim.x) * num_warps;
  for (int64_t i = r_start; i < n_rows; i += r_step) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (j < M) {
      const double d = X[i * static_cast<int64_t>(M) + j] - mj;
      acc += wi * d * d;
    }
  }
  __shared__ double s_v[8][32];
  s_v[wid][lane] = acc;
  __syncthreads();
  if (wid == 0 && j < M) {
    double tot = 0.0;
    for (int w = 0; w < num_warps; ++w) tot += s_v[w][lane];
    AtomicAddDouble(&out_var[j], tot);
  }
}

__global__ void ExtractStdColKernel(const double* __restrict__ X,
                                    int64_t n_rows,
                                    int M,
                                    int col,
                                    double mean_j,
                                    double inv_sd,
                                    double* __restrict__ out_col) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_rows; i += stride) {
    out_col[i] = (X[i * static_cast<int64_t>(M) + col] - mean_j) * inv_sd;
  }
}

void AlignFamiliesPlattOnDevice(const double* d_X,
                                const double* d_y,
                                const double* d_sw,
                                int64_t n_rows,
                                int n_sel,
                                double sum_w,
                                bool align_bias,
                                std::vector<double>* fam_a,
                                std::vector<double>* fam_b,
                                double* d_X_aligned) {
  const size_t Ms = static_cast<size_t>(n_sel);
  fam_a->assign(Ms, 1.0);
  fam_b->assign(Ms, 0.0);
  const double inv_w = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
  std::vector<double> mean_j(Ms, 0.0), var_j(Ms, 0.0);
  ScopedDeviceBuf d_mean, d_var, d_col_buf, d_fa, d_fb;
  d_mean.Allocate(Ms * sizeof(double));
  d_var.Allocate(Ms * sizeof(double));
  d_col_buf.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
  const unsigned int ct = static_cast<unsigned int>((Ms + 31) / 32);
  const unsigned int rb = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + 7) / 8, std::max<int64_t>(1, 512 / std::max<unsigned int>(1u, ct))));
  if (align_bias) {
    CUDASUCCESS_OR_FATAL(cudaMemset(d_mean.ptr, 0, Ms * sizeof(double)));
    WeightedMeansKernel<<<dim3(rb, ct), kBlockThreads>>>(
        d_X, nullptr, d_sw, n_rows, static_cast<int64_t>(Ms), d_mean.As<double>(), nullptr);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CUDASUCCESS_OR_FATAL(cudaMemcpy(mean_j.data(), d_mean.ptr, Ms * sizeof(double), cudaMemcpyDeviceToHost));
    for (double& v : mean_j) v *= inv_w;
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_mean.ptr, mean_j.data(), Ms * sizeof(double), cudaMemcpyHostToDevice));
  } else {
    CUDASUCCESS_OR_FATAL(cudaMemset(d_mean.ptr, 0, Ms * sizeof(double)));
  }
  CUDASUCCESS_OR_FATAL(cudaMemset(d_var.ptr, 0, Ms * sizeof(double)));
  ColMeanVarKernel<<<dim3(rb, ct), kBlockThreads>>>(
      d_X, d_sw, n_rows, n_sel, d_mean.As<double>(), d_var.As<double>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CUDASUCCESS_OR_FATAL(cudaMemcpy(var_j.data(), d_var.ptr, Ms * sizeof(double), cudaMemcpyDeviceToHost));

  const unsigned int row_grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
  for (int j = 0; j < n_sel; ++j) {
    const double sd = (sum_w > 0.0 && var_j[static_cast<size_t>(j)] > 0.0)
                          ? std::sqrt(var_j[static_cast<size_t>(j)] * inv_w) : 0.0;
    if (!(sd > 1e-12)) {
      (*fam_a)[static_cast<size_t>(j)] = 1.0;
      (*fam_b)[static_cast<size_t>(j)] = align_bias ? (-mean_j[static_cast<size_t>(j)]) : 0.0;
      continue;
    }
    const double inv_sd = 1.0 / sd;
    ExtractStdColKernel<<<row_grid, kBlockThreads>>>(
        d_X, n_rows, n_sel, j, mean_j[static_cast<size_t>(j)], inv_sd, d_col_buf.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    double a_std = 1.0, b_std = 0.0;
    FitPlattCalibrationOnDevice(d_col_buf.As<double>(), d_y, d_sw, n_rows, &a_std, &b_std, align_bias);
    a_std = std::min(50.0, std::max(1e-4, a_std));
    const double aj = a_std * inv_sd;
    (*fam_a)[static_cast<size_t>(j)] = aj;
    (*fam_b)[static_cast<size_t>(j)] = align_bias ? (b_std - aj * mean_j[static_cast<size_t>(j)]) : 0.0;
  }
  d_fa.Allocate(Ms * sizeof(double));
  d_fb.Allocate(Ms * sizeof(double));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_fa.ptr, fam_a->data(), Ms * sizeof(double), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_fb.ptr, fam_b->data(), Ms * sizeof(double), cudaMemcpyHostToDevice));
  const int64_t total = n_rows * static_cast<int64_t>(n_sel);
  const unsigned int tg = static_cast<unsigned int>(
      std::min<int64_t>((total + kBlockThreads - 1) / kBlockThreads, 4096LL));
  ApplyAffineColsKernel<<<tg, kBlockThreads>>>(d_X, n_rows, n_sel, d_fa.As<double>(), d_fb.As<double>(), d_X_aligned);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

// ============================================================================
// Exact Tie-Preserving Uniform Rank-Mean on GPU (method_kind == 16)
// ============================================================================

struct IntMinOp {
  __device__ __forceinline__ int32_t operator()(int32_t a, int32_t b) const { return a < b ? a : b; }
};

__global__ void PrepAscRankKeysKernel(const double* __restrict__ col_vec,
                                      int64_t n,
                                      uint64_t* __restrict__ keys,
                                      int32_t* __restrict__ rows,
                                      int* __restrict__ out_nan_count) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n; i += stride) {
    const double v = col_vec[i];
    if (isnan(v)) {
      // Place NaNs strictly after +Inf, preserving original row order via a sentinel key.
      keys[i] = ULLONG_MAX;
      atomicAdd(out_nan_count, 1);
    } else {
      // Shift finite/inf keys down by 1 if needed? DoubleToAscSortKeyDev(+Inf) is 0xFFF0000000000000 < ULLONG_MAX!
      keys[i] = DoubleToAscSortKeyDev(v);
    }
    rows[i] = static_cast<int32_t>(i);
  }
}

__global__ void RankTieMarkersKernel(const uint64_t* __restrict__ sorted_keys,
                                     int64_t n,
                                     int32_t* __restrict__ start_in,
                                     int32_t* __restrict__ rev_end_in) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t t = tid; t < n; t += stride) {
    const uint64_t cur = sorted_keys[t];
    const bool is_nan = (cur == ULLONG_MAX);
    // NaNs are NOT tie-grouped with each other (matching CPU ComputeColumnDoubledRanks).
    const bool is_start = is_nan || (t == 0) || (cur != sorted_keys[t - 1]);
    const bool is_end = is_nan || (t == n - 1) || (cur != sorted_keys[t + 1]);
    start_in[t] = is_start ? static_cast<int32_t>(t) : -1;
    rev_end_in[(n - 1) - t] = is_end ? static_cast<int32_t>(t) : static_cast<int32_t>(n);
  }
}

__global__ void AccumulateDoubledRanksKernel(const int32_t* __restrict__ starts,
                                             const int32_t* __restrict__ rev_ends,
                                             const int32_t* __restrict__ sorted_rows,
                                             int64_t n,
                                             CudaUll* __restrict__ acc_doubled) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t t = tid; t < n; t += stride) {
    const int32_t r = sorted_rows[t];
    const int32_t lo = starts[t];
    const int32_t hi = rev_ends[(n - 1) - t];
    acc_doubled[r] += static_cast<CudaUll>(lo) + static_cast<CudaUll>(hi);
  }
}

__global__ void FinalizeRankMeanKernel(const CudaUll* __restrict__ acc_doubled,
                                       int64_t n,
                                       double inv_denom,
                                       double* __restrict__ out_scores) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n; i += stride) {
    out_scores[i] = static_cast<double>(acc_doubled[i]) * inv_denom;
  }
}

void ComputeUniformRankMeanOnDevice(const double* d_X, int64_t n_rows, int n_cols, double* d_out_scores) {
  if (n_rows <= 0 || n_cols <= 0) return;
  if (n_rows == 1) {
    CUDASUCCESS_OR_FATAL(cudaMemset(d_out_scores, 0, sizeof(double)));
    return;
  }
  if (n_rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: rank_mean n_rows (%" PRId64 ") exceeds int32 limit", n_rows);
  }
  const size_t nu = static_cast<size_t>(n_rows);
  ScopedDeviceBuf d_X_col, d_keys_in, d_keys_out, d_rows_in, d_rows_out;
  ScopedDeviceBuf d_start_in, d_start_out, d_rend_in, d_rend_out, d_acc, d_nan_cnt, d_temp;
  d_X_col.Allocate(static_cast<size_t>(n_cols) * nu * sizeof(double));
  TransposeToColMajorGPU(d_X, n_rows, n_cols, d_X_col.As<double>());

  d_keys_in.Allocate(nu * sizeof(uint64_t));
  d_keys_out.Allocate(nu * sizeof(uint64_t));
  d_rows_in.Allocate(nu * sizeof(int32_t));
  d_rows_out.Allocate(nu * sizeof(int32_t));
  d_start_in.Allocate(nu * sizeof(int32_t));
  d_start_out.Allocate(nu * sizeof(int32_t));
  d_rend_in.Allocate(nu * sizeof(int32_t));
  d_rend_out.Allocate(nu * sizeof(int32_t));
  d_acc.Allocate(nu * sizeof(CudaUll));
  d_nan_cnt.Allocate(sizeof(int));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_acc.ptr, 0, nu * sizeof(CudaUll)));

  size_t sb = 0, sc1 = 0, sc2 = 0;
  CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
      nullptr, sb, d_keys_in.As<uint64_t>(), d_keys_out.As<uint64_t>(),
      d_rows_in.As<int32_t>(), d_rows_out.As<int32_t>(), static_cast<int>(n_rows)));
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
      nullptr, sc1, d_start_in.As<int32_t>(), d_start_out.As<int32_t>(), IntMaxOp{}, static_cast<int>(n_rows)));
  CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
      nullptr, sc2, d_rend_in.As<int32_t>(), d_rend_out.As<int32_t>(), IntMinOp{}, static_cast<int>(n_rows)));
  d_temp.Allocate(std::max({sb, sc1, sc2, size_t{1}}));

  const unsigned int grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 2048LL));
  for (int j = 0; j < n_cols; ++j) {
    CUDASUCCESS_OR_FATAL(cudaMemset(d_nan_cnt.ptr, 0, sizeof(int)));
    PrepAscRankKeysKernel<<<grid, kBlockThreads>>>(
        d_X_col.As<double>() + static_cast<size_t>(j) * nu, n_rows,
        d_keys_in.As<uint64_t>(), d_rows_in.As<int32_t>(), d_nan_cnt.As<int>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CUDASUCCESS_OR_FATAL(cub::DeviceRadixSort::SortPairs(
        d_temp.ptr, sb, d_keys_in.As<uint64_t>(), d_keys_out.As<uint64_t>(),
        d_rows_in.As<int32_t>(), d_rows_out.As<int32_t>(), static_cast<int>(n_rows)));
    RankTieMarkersKernel<<<grid, kBlockThreads>>>(
        d_keys_out.As<uint64_t>(), n_rows, d_start_in.As<int32_t>(), d_rend_in.As<int32_t>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
        d_temp.ptr, sc1, d_start_in.As<int32_t>(), d_start_out.As<int32_t>(), IntMaxOp{}, static_cast<int>(n_rows)));
    CUDASUCCESS_OR_FATAL(cub::DeviceScan::InclusiveScan(
        d_temp.ptr, sc2, d_rend_in.As<int32_t>(), d_rend_out.As<int32_t>(), IntMinOp{}, static_cast<int>(n_rows)));
    AccumulateDoubledRanksKernel<<<grid, kBlockThreads>>>(
        d_start_out.As<int32_t>(), d_rend_out.As<int32_t>(), d_rows_out.As<int32_t>(),
        n_rows, d_acc.As<CudaUll>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
  const double inv_denom = 1.0 / (2.0 * static_cast<double>(n_rows - 1) * static_cast<double>(n_cols));
  FinalizeRankMeanKernel<<<grid, kBlockThreads>>>(d_acc.As<CudaUll>(), n_rows, inv_denom, d_out_scores);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

// ============================================================================
// Pearson Fold Moments on GPU
// ============================================================================

__global__ void PearsonMinMaxKernel(const double* __restrict__ X,
                                    const double* __restrict__ y,
                                    const double* __restrict__ sw,
                                    int64_t n_rows,
                                    int M,
                                    double* __restrict__ lowest,
                                    double* __restrict__ highest) {
  const int size = M + 1;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  // Use column-strided warp access when M is modest; per-thread local min/max for y and weight.
  double lo_y = INFINITY, hi_y = -INFINITY, lo_w = INFINITY, hi_w = -INFINITY;
  bool any_pos = false;
  for (int64_t i = tid; i < n_rows; i += stride) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (!(wi > 0.0)) continue;
    any_pos = true;
    const double yi = y[i];
    if (yi < lo_y) lo_y = yi;
    if (yi > hi_y) hi_y = yi;
    if (wi < lo_w) lo_w = wi;
    if (wi > hi_w) hi_w = wi;
  }
  if (any_pos) {
    AtomicMinDouble(&lowest[M], lo_y);
    AtomicMaxDouble(&highest[M], hi_y);
    AtomicMinDouble(&lowest[size], lo_w);
    AtomicMaxDouble(&highest[size], hi_w);
  }
}

__global__ void PearsonColMinMaxTiledKernel(const double* __restrict__ X,
                                            const double* __restrict__ sw,
                                            int64_t n_rows,
                                            int M,
                                            double* __restrict__ lowest,
                                            double* __restrict__ highest) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  const int j = static_cast<int>(blockIdx.y) * 32 + lane;
  double lo = INFINITY, hi = -INFINITY;
  bool any = false;
  const int64_t r_start = static_cast<int64_t>(blockIdx.x) * num_warps + wid;
  const int64_t r_step = static_cast<int64_t>(gridDim.x) * num_warps;
  for (int64_t i = r_start; i < n_rows; i += r_step) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    if (!(wi > 0.0)) continue;
    if (j < M) {
      const double v = X[i * static_cast<int64_t>(M) + j];
      if (!any) {
        lo = hi = v;
        any = true;
      } else {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
  }
  __shared__ double s_lo[8][32], s_hi[8][32];
  __shared__ int s_any[8][32];
  s_lo[wid][lane] = lo;
  s_hi[wid][lane] = hi;
  s_any[wid][lane] = any ? 1 : 0;
  __syncthreads();
  if (wid == 0 && j < M) {
    bool ha = false;
    double blo = INFINITY, bhi = -INFINITY;
    for (int w = 0; w < num_warps; ++w) {
      if (s_any[w][lane] != 0) {
        if (!ha) {
          blo = s_lo[w][lane];
          bhi = s_hi[w][lane];
          ha = true;
        } else {
          if (s_lo[w][lane] < blo) blo = s_lo[w][lane];
          if (s_hi[w][lane] > bhi) bhi = s_hi[w][lane];
        }
      }
    }
    if (ha) {
      AtomicMinDouble(&lowest[j], blo);
      AtomicMaxDouble(&highest[j], bhi);
    }
  }
}

__global__ void GatherPearsonFoldFirstValsKernel(const double* __restrict__ X,
                                                 const double* __restrict__ y,
                                                 int M,
                                                 const double* __restrict__ shift,
                                                 const double* __restrict__ scale,
                                                 const int64_t* __restrict__ first_row,
                                                 int F,
                                                 double* __restrict__ ref_fs) {
  const int S = M + 1;
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= F * S) return;
  const int f = idx / S;
  const int j = idx - f * S;
  const int64_t r = first_row[f];
  const double raw = (j == M) ? y[r] : X[r * static_cast<int64_t>(M) + j];
  ref_fs[idx] = (raw - shift[j]) * scale[j];
}

__global__ void PearsonFoldMeansKernel(const double* __restrict__ X,
                                       const double* __restrict__ y,
                                       const double* __restrict__ sw,
                                       const uint8_t* __restrict__ fids,
                                       const int* __restrict__ fold_slot,
                                       int64_t n_rows,
                                       int M,
                                       int F,
                                       const double* __restrict__ shift,
                                       const double* __restrict__ scale,
                                       double weight_scale,
                                       const double* __restrict__ ref_fs,
                                       double* __restrict__ out_sum_fs,
                                       double* __restrict__ out_w_f) {
  const int S = M + 1;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  const int j = static_cast<int>(blockIdx.y) * 32 + lane;
  const int64_t r_start = static_cast<int64_t>(blockIdx.x) * num_warps + wid;
  const int64_t r_step = static_cast<int64_t>(gridDim.x) * num_warps;
  for (int64_t i = r_start; i < n_rows; i += r_step) {
    const double wi_raw = (sw != nullptr) ? sw[i] : 1.0;
    if (!(wi_raw > 0.0)) continue;
    const double w = wi_raw * weight_scale;
    const int f = (fids != nullptr) ? fold_slot[fids[i]] : 0;
    if (blockIdx.y == 0 && lane == 0) {
      AtomicAddDouble(&out_w_f[f], w);
    }
    if (j < S) {
      const double raw = (j == M) ? y[i] : X[i * static_cast<int64_t>(M) + j];
      const double v = (raw - shift[j]) * scale[j];
      AtomicAddDouble(&out_sum_fs[f * S + j], w * (v - ref_fs[f * S + j]));
    }
  }
}

__global__ void PearsonFoldCrossNoPairsKernel(const double* __restrict__ X,
                                              const double* __restrict__ y,
                                              const double* __restrict__ sw,
                                              const uint8_t* __restrict__ fids,
                                              const int* __restrict__ fold_slot,
                                              int64_t n_rows,
                                              int M,
                                              int F,
                                              const double* __restrict__ shift,
                                              const double* __restrict__ scale,
                                              double weight_scale,
                                              const double* __restrict__ mean_fs,
                                              double* __restrict__ out_cross_f2s,
                                              double* __restrict__ out_res_fs) {
  const int S = M + 1;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  const int j = static_cast<int>(blockIdx.y) * 32 + lane;
  const int64_t r_start = static_cast<int64_t>(blockIdx.x) * num_warps + wid;
  const int64_t r_step = static_cast<int64_t>(gridDim.x) * num_warps;
  for (int64_t i = r_start; i < n_rows; i += r_step) {
    const double wi_raw = (sw != nullptr) ? sw[i] : 1.0;
    if (!(wi_raw > 0.0)) continue;
    const double w = wi_raw * weight_scale;
    const int f = (fids != nullptr) ? fold_slot[fids[i]] : 0;
    if (j < S) {
      const double dy = ((y[i] - shift[M]) * scale[M]) - mean_fs[f * S + M];
      const double raw = (j == M) ? y[i] : X[i * static_cast<int64_t>(M) + j];
      const double dj = ((raw - shift[j]) * scale[j]) - mean_fs[f * S + j];
      const double wd = w * dj;
      AtomicAddDouble(&out_res_fs[f * S + j], wd);
      AtomicAddDouble(&out_cross_f2s[f * (2 * S) + j], wd * dj);
      AtomicAddDouble(&out_cross_f2s[f * (2 * S) + S + j], wd * dy);
    }
  }
}

// Tiled upper-triangle per-fold centered covariance matrix (S x S, where S = M + 1) for Pearson pairs=true.
__global__ void PearsonFoldCrossPairsSYRKKernel(const double* __restrict__ X,
                                                const double* __restrict__ y,
                                                const double* __restrict__ sw,
                                                const uint8_t* __restrict__ fids,
                                                const int* __restrict__ fold_slot,
                                                int64_t n_rows,
                                                int M,
                                                int F,
                                                const double* __restrict__ shift,
                                                const double* __restrict__ scale,
                                                double weight_scale,
                                                const double* __restrict__ mean_fs,
                                                double* __restrict__ out_cross_fss,
                                                double* __restrict__ out_res_fs) {
  constexpr int kTileM = 16;
  constexpr int kTileR = 32;
  const int S = M + 1;
  const int tj = static_cast<int>(blockIdx.y);
  const int tk = static_cast<int>(blockIdx.z);
  if (tk < tj) return;
  const int a0 = tj * kTileM;
  const int b0 = tk * kTileM;
  const int lx = threadIdx.x;
  const int ly = threadIdx.y;
  const int tid = ly * kTileM + lx;
  const int a = a0 + ly;
  const int b = b0 + lx;

  __shared__ double sA[kTileR][kTileM + 1];
  __shared__ double sB[kTileR][kTileM + 1];
  __shared__ double sW[kTileR];
  __shared__ int sF[kTileR];

  constexpr int kFastF = 10;
  double reg_c[kFastF], reg_r[kFastF];
  const bool fast_f = (F <= kFastF);
  if (fast_f) {
    for (int f = 0; f < F; ++f) {
      reg_c[f] = 0.0;
      reg_r[f] = 0.0;
    }
  }

  const int64_t rows_per_block = (n_rows + gridDim.x - 1) / gridDim.x;
  const int64_t r_begin = static_cast<int64_t>(blockIdx.x) * rows_per_block;
  const int64_t r_end = (r_begin + rows_per_block < n_rows) ? (r_begin + rows_per_block) : n_rows;
  const bool do_res = (tk == tj && lx == 0 && a < S);

  for (int64_t r_base = r_begin; r_base < r_end; r_base += kTileR) {
    const int r_cnt = static_cast<int>((r_base + kTileR <= r_end) ? kTileR : (r_end - r_base));
    if (tid < r_cnt) {
      const int64_t row_id = r_base + tid;
      const double wi_raw = (sw != nullptr) ? sw[row_id] : 1.0;
      sW[tid] = (wi_raw > 0.0) ? (wi_raw * weight_scale) : 0.0;
      sF[tid] = (fids != nullptr) ? fold_slot[fids[row_id]] : 0;
    }
    __syncthreads();

    for (int idx = tid; idx < r_cnt * kTileM; idx += blockDim.x * blockDim.y) {
      const int rr = idx / kTileM;
      const int cc = idx - rr * kTileM;
      const int64_t row_id = r_base + rr;
      const int fi = sF[rr];
      const int colA = a0 + cc;
      if (colA < S && sW[rr] > 0.0) {
        const double rawA = (colA == M) ? y[row_id] : X[row_id * static_cast<int64_t>(M) + colA];
        sA[rr][cc] = (rawA - shift[colA]) * scale[colA] - mean_fs[fi * S + colA];
      } else {
        sA[rr][cc] = 0.0;
      }
      if (tk != tj) {
        const int colB = b0 + cc;
        if (colB < S && sW[rr] > 0.0) {
          const double rawB = (colB == M) ? y[row_id] : X[row_id * static_cast<int64_t>(M) + colB];
          sB[rr][cc] = (rawB - shift[colB]) * scale[colB] - mean_fs[fi * S + colB];
        } else {
          sB[rr][cc] = 0.0;
        }
      }
    }
    __syncthreads();

    if (a < S && b < S && b >= a) {
      for (int rr = 0; rr < r_cnt; ++rr) {
        const double wi = sW[rr];
        if (wi == 0.0) continue;
        const int fi = sF[rr];
        const double va = sA[rr][ly];
        const double vb = (tk == tj) ? sA[rr][lx] : sB[rr][lx];
        const double prod = wi * va * vb;
        if (fast_f) {
          reg_c[fi] += prod;
        } else {
          AtomicAddDouble(&out_cross_fss[(static_cast<int64_t>(fi) * S + a) * S + b], prod);
        }
      }
    }
    if (do_res) {
      for (int rr = 0; rr < r_cnt; ++rr) {
        const double wi = sW[rr];
        if (wi == 0.0) continue;
        const int fi = sF[rr];
        const double vr = wi * sA[rr][ly];
        if (fast_f) {
          reg_r[fi] += vr;
        } else {
          AtomicAddDouble(&out_res_fs[fi * S + a], vr);
        }
      }
    }
    __syncthreads();
  }

  if (fast_f) {
    if (a < S && b < S && b >= a) {
      for (int fi = 0; fi < F; ++fi) {
        if (reg_c[fi] != 0.0) {
          AtomicAddDouble(&out_cross_fss[(static_cast<int64_t>(fi) * S + a) * S + b], reg_c[fi]);
        }
      }
    }
    if (do_res) {
      for (int fi = 0; fi < F; ++fi) {
        if (reg_r[fi] != 0.0) AtomicAddDouble(&out_res_fs[fi * S + a], reg_r[fi]);
      }
    }
  }
}

// ============================================================================
// Regression Extrapolation Guard & Combined OOF Evaluation Kernels
// ============================================================================

__global__ void PositiveWeightYMinMaxKernel(const double* __restrict__ y,
                                            const double* __restrict__ sw,
                                            int64_t n_rows,
                                            double* __restrict__ out_minmax,
                                            int* __restrict__ out_has_pos) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double lo = INFINITY, hi = -INFINITY;
  bool any = false;
  for (int64_t i = tid; i < n_rows; i += stride) {
    if (sw != nullptr && sw[i] <= 0.0) continue;
    const double yi = y[i];
    if (!any) {
      lo = hi = yi;
      any = true;
    } else {
      if (yi < lo) lo = yi;
      if (yi > hi) hi = yi;
    }
  }
  if (any) {
    AtomicMinDouble(&out_minmax[0], lo);
    AtomicMaxDouble(&out_minmax[1], hi);
    atomicExch(out_has_pos, 1);
  }
}

__global__ void RegressionGuardCheckKernel(const double* __restrict__ X,
                                           const double* __restrict__ sw,
                                           int64_t n_rows,
                                           int M,
                                           double safe_lo,
                                           double safe_hi,
                                           int* __restrict__ is_safe) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  const int j = static_cast<int>(blockIdx.y) * 32 + lane;
  if (j >= M) return;
  const int64_t r_start = static_cast<int64_t>(blockIdx.x) * num_warps + wid;
  const int64_t r_step = static_cast<int64_t>(gridDim.x) * num_warps;
  for (int64_t i = r_start; i < n_rows; i += r_step) {
    if (sw != nullptr && sw[i] <= 0.0) continue;
    const double v = X[i * static_cast<int64_t>(M) + j];
    if (!(v >= safe_lo && v <= safe_hi)) {
      atomicExch(&is_safe[j], 0);
      return;
    }
  }
}

__global__ void CombineAndEvalOOFLossKernel(const double* __restrict__ X_raw,
                                            const double* __restrict__ y,
                                            const double* __restrict__ sw,
                                            int64_t n_rows,
                                            int M,
                                            const double* __restrict__ w,
                                            double intercept,
                                            int is_binary,
                                            int pred_space,
                                            int soft_labels,
                                            double* __restrict__ out_probs,
                                            double* __restrict__ out_lw,
                                            int* __restrict__ out_probs_nonfinite) {
  __shared__ double sl[8], sw_s[8];
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double ll = 0.0, lw = 0.0;
  int nf = 0;
  for (int64_t i = tid; i < n_rows; i += stride) {
    const double* row = X_raw + i * static_cast<int64_t>(M);
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    double acc = intercept;
    if (pred_space == 1) {
      for (int j = 0; j < M; ++j) {
        if (w[j] == 0.0) continue;
        acc += StableSigmoidDev(row[j]) * w[j];
      }
      const double p = isnan(acc) ? acc : fmin(1.0 - 1e-15, fmax(1e-15, acc));
      if (out_probs != nullptr) {
        out_probs[i] = p;
        if (!isfinite(p)) nf = 1;
      }
      const double yi = BinaryLoglossTargetDev(y[i], soft_labels);
      ll += wi * (-(yi * log(p) + (1.0 - yi) * log(1.0 - p)));
      lw += wi;
    } else {
      for (int j = 0; j < M; ++j) {
        if (w[j] != 0.0) acc += row[j] * w[j];
      }
      if (is_binary != 0) {
        const double yi = BinaryLoglossTargetDev(y[i], soft_labels);
        ll += wi * (SoftplusDev(acc) - yi * acc);
        if (out_probs != nullptr) {
          const double p = StableSigmoidDev(acc);
          out_probs[i] = p;
          if (!isfinite(p)) nf = 1;
        }
      } else {
        const double d = acc - y[i];
        ll += wi * d * d;
      }
      lw += wi;
    }
  }
  const double bl = BlockReduceSum(ll, sl);
  const double bw = BlockReduceSum(lw, sw_s);
  if (threadIdx.x == 0) {
    AtomicAddDouble(&out_lw[0], bl);
    AtomicAddDouble(&out_lw[1], bw);
  }
  if (nf != 0 && out_probs_nonfinite != nullptr) atomicExch(out_probs_nonfinite, 1);
}

// ============================================================================
// Core Ridge & CV Selector Helpers on Device
// ============================================================================

void FitNonNegativeRidgeOnDevice(const double* d_X,
                                 const double* d_y,
                                 const double* d_sw,
                                 int64_t n_rows,
                                 int n_models,
                                 double sum_w,
                                 double alpha,
                                 bool fit_intercept,
                                 bool simplex,
                                 int max_iter,
                                 double tol,
                                 double* out_weights,
                                 double* out_intercept) {
  const size_t M = static_cast<size_t>(n_models);
  const double inv_w = 1.0 / sum_w;
  double y_mean = 0.0;
  std::vector<double> x_mean(M, 0.0);
  ScopedDeviceBuf d_x_mean, d_y_sum, d_G, d_c;

  if (fit_intercept) {
    d_x_mean.Allocate(M * sizeof(double));
    d_y_sum.Allocate(sizeof(double));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_x_mean.ptr, 0, M * sizeof(double)));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_y_sum.ptr, 0, sizeof(double)));
    const unsigned int ct = static_cast<unsigned int>((M + 31) / 32);
    const unsigned int rb = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + 7) / 8, std::max<int64_t>(1, 512 / std::max<unsigned int>(1u, ct))));
    WeightedMeansKernel<<<dim3(rb, ct), kBlockThreads>>>(
        d_X, d_y, d_sw, n_rows, static_cast<int64_t>(M), d_x_mean.As<double>(), d_y_sum.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CUDASUCCESS_OR_FATAL(cudaMemcpy(x_mean.data(), d_x_mean.ptr, M * sizeof(double), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(&y_mean, d_y_sum.ptr, sizeof(double), cudaMemcpyDeviceToHost));
    y_mean *= inv_w;
    for (double& v : x_mean) v *= inv_w;
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_x_mean.ptr, x_mean.data(), M * sizeof(double), cudaMemcpyHostToDevice));
  }

  d_G.Allocate(M * M * sizeof(double));
  d_c.Allocate(M * sizeof(double));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_G.ptr, 0, M * M * sizeof(double)));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_c.ptr, 0, M * sizeof(double)));
  const unsigned int tiles = static_cast<unsigned int>((M + 15) / 16);
  const unsigned int r_blocks = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + 1023) / 1024, std::max<int64_t>(1, 128 / std::max<unsigned int>(1u, tiles))));
  WeightedGramSYRKKernel<<<dim3(r_blocks, tiles, tiles), dim3(16, 16)>>>(
      d_X, d_y, d_sw, fit_intercept ? d_x_mean.As<double>() : nullptr, y_mean,
      n_rows, static_cast<int64_t>(M), /*residual_mode=*/0, d_G.As<double>(), d_c.As<double>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  std::vector<double> G(M * M, 0.0), c(M, 0.0);
  CUDASUCCESS_OR_FATAL(cudaMemcpy(G.data(), d_G.ptr, M * M * sizeof(double), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(c.data(), d_c.ptr, M * sizeof(double), cudaMemcpyDeviceToHost));
  for (size_t j = 0; j < M; ++j) {
    c[j] *= inv_w;
    for (size_t k = j; k < M; ++k) {
      const double v = G[j * M + k] * inv_w;
      G[j * M + k] = v;
      G[k * M + j] = v;
    }
  }
  detail::SolveNonNegativeRidgeFromGram(
      G, c, x_mean, y_mean, M, alpha, fit_intercept, simplex, max_iter, tol, out_weights, out_intercept);
}

void SelectEnsembleWeightsCVOnDevice(const double* d_X,
                                     const double* d_y,
                                     const double* d_sw,
                                     const uint8_t* d_fids,
                                     const ValidationStatsDev& stats,
                                     int64_t n_rows,
                                     int n_models,
                                     int solver_kind,
                                     int eval_space,
                                     const double* alphas,
                                     int num_alphas,
                                     bool fit_intercept,
                                     int max_iter,
                                     double tol,
                                     double* out_weights,
                                     double* out_intercept,
                                     double* out_best_alpha,
                                     double* out_cv_loss,
                                     bool soft_labels) {
  const bool is_logistic = (solver_kind >= 2);
  const bool simplex = (solver_kind == 1 || solver_kind == 3);
  const size_t M = static_cast<size_t>(n_models);
  const int eff_max_iter = (max_iter > 0) ? max_iter : (is_logistic ? 500 : 2000);
  const double eff_tol = (tol > 0.0) ? tol : (is_logistic ? 1e-8 : 1e-10);
  const double total_w = stats.sum_w;
  for (int i = 0; i < num_alphas; ++i) {
    if (!std::isfinite(alphas[i]) || alphas[i] < 0.0) {
      Log::Fatal("FLC_SelectEnsembleWeightsCVCUDA: alphas[%d] (%g) must be finite and >= 0", i, alphas[i]);
    }
  }

  double chosen_alpha = alphas[0];
  double best_cv = std::numeric_limits<double>::infinity();
  bool final_solved = false;

  if (d_fids != nullptr && num_alphas > 1) {
    int fold_to_idx[256];
    std::fill(fold_to_idx, fold_to_idx + 256, -1);
    std::vector<int> uniq_folds;
    std::vector<double> fold_w;
    for (int f = 0; f < 256; ++f) {
      if (stats.seen_folds[f] != 0u) {
        fold_to_idx[f] = static_cast<int>(uniq_folds.size());
        uniq_folds.push_back(f);
        fold_w.push_back(stats.fold_weight[f]);
      }
    }
    if (uniq_folds.size() >= 2) {
      const size_t F = uniq_folds.size();
      std::vector<int> alpha_order(static_cast<size_t>(num_alphas));
      std::iota(alpha_order.begin(), alpha_order.end(), 0);
      std::stable_sort(alpha_order.begin(), alpha_order.end(),
                       [alphas](int a, int b) { return alphas[a] > alphas[b]; });

      ScopedDeviceBuf d_fslot;
      d_fslot.Allocate(256 * sizeof(int));
      CUDASUCCESS_OR_FATAL(cudaMemcpy(d_fslot.ptr, fold_to_idx, 256 * sizeof(int), cudaMemcpyHostToDevice));

      if (!is_logistic) {
        // One-pass per-fold Gram on GPU!
        double g_y_mean = 0.0;
        std::vector<double> g_x_mean(M, 0.0);
        ScopedDeviceBuf d_gx_mean, d_gy_sum;
        if (fit_intercept) {
          d_gx_mean.Allocate(M * sizeof(double));
          d_gy_sum.Allocate(sizeof(double));
          CUDASUCCESS_OR_FATAL(cudaMemset(d_gx_mean.ptr, 0, M * sizeof(double)));
          CUDASUCCESS_OR_FATAL(cudaMemset(d_gy_sum.ptr, 0, sizeof(double)));
          const unsigned int ct = static_cast<unsigned int>((M + 31) / 32);
          const unsigned int rb = static_cast<unsigned int>(
              std::min<int64_t>((n_rows + 7) / 8, std::max<int64_t>(1, 512 / std::max<unsigned int>(1u, ct))));
          WeightedMeansKernel<<<dim3(rb, ct), kBlockThreads>>>(
              d_X, d_y, d_sw, n_rows, static_cast<int64_t>(M), d_gx_mean.As<double>(), d_gy_sum.As<double>());
          CUDASUCCESS_OR_FATAL(cudaGetLastError());
          CUDASUCCESS_OR_FATAL(cudaMemcpy(g_x_mean.data(), d_gx_mean.ptr, M * sizeof(double), cudaMemcpyDeviceToHost));
          CUDASUCCESS_OR_FATAL(cudaMemcpy(&g_y_mean, d_gy_sum.ptr, sizeof(double), cudaMemcpyDeviceToHost));
          const double inv_tw = 1.0 / total_w;
          g_y_mean *= inv_tw;
          for (double& v : g_x_mean) v *= inv_tw;
          CUDASUCCESS_OR_FATAL(cudaMemcpy(d_gx_mean.ptr, g_x_mean.data(), M * sizeof(double), cudaMemcpyHostToDevice));
        }

        ScopedDeviceBuf d_Gf, d_cf, d_dxf, d_dyf, d_wf;
        d_Gf.Allocate(F * M * M * sizeof(double));
        d_cf.Allocate(F * M * sizeof(double));
        d_dxf.Allocate(F * M * sizeof(double));
        d_dyf.Allocate(F * sizeof(double));
        d_wf.Allocate(F * sizeof(double));
        CUDASUCCESS_OR_FATAL(cudaMemset(d_Gf.ptr, 0, F * M * M * sizeof(double)));
        CUDASUCCESS_OR_FATAL(cudaMemset(d_cf.ptr, 0, F * M * sizeof(double)));
        CUDASUCCESS_OR_FATAL(cudaMemset(d_dxf.ptr, 0, F * M * sizeof(double)));
        CUDASUCCESS_OR_FATAL(cudaMemset(d_dyf.ptr, 0, F * sizeof(double)));
        CUDASUCCESS_OR_FATAL(cudaMemset(d_wf.ptr, 0, F * sizeof(double)));

        const unsigned int tiles = static_cast<unsigned int>((M + 15) / 16);
        const unsigned int r_blocks = static_cast<unsigned int>(
            std::min<int64_t>((n_rows + 1023) / 1024, std::max<int64_t>(1, 128 / std::max<unsigned int>(1u, tiles))));
        PerFoldGramSYRKKernel<<<dim3(r_blocks, tiles, tiles), dim3(16, 16)>>>(
            d_X, d_y, d_sw, d_fids, d_fslot.As<int>(), fit_intercept ? d_gx_mean.As<double>() : nullptr,
            g_y_mean, n_rows, static_cast<int64_t>(M), static_cast<int>(F),
            d_Gf.As<double>(), d_cf.As<double>(), d_dxf.As<double>(), d_dyf.As<double>(), d_wf.As<double>());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());

        std::vector<double> G_f(F * M * M), c_f(F * M), dx_f(F * M), dy_f(F), w_f(F);
        CUDASUCCESS_OR_FATAL(cudaMemcpy(G_f.data(), d_Gf.ptr, G_f.size() * sizeof(double), cudaMemcpyDeviceToHost));
        CUDASUCCESS_OR_FATAL(cudaMemcpy(c_f.data(), d_cf.ptr, c_f.size() * sizeof(double), cudaMemcpyDeviceToHost));
        CUDASUCCESS_OR_FATAL(cudaMemcpy(dx_f.data(), d_dxf.ptr, dx_f.size() * sizeof(double), cudaMemcpyDeviceToHost));
        CUDASUCCESS_OR_FATAL(cudaMemcpy(dy_f.data(), d_dyf.ptr, dy_f.size() * sizeof(double), cudaMemcpyDeviceToHost));
        CUDASUCCESS_OR_FATAL(cudaMemcpy(w_f.data(), d_wf.ptr, w_f.size() * sizeof(double), cudaMemcpyDeviceToHost));

        std::vector<double> G_tot(M * M, 0.0), c_tot(M, 0.0);
        for (size_t fi = 0; fi < F; ++fi) {
          for (size_t j = 0; j < M; ++j) {
            c_tot[j] += c_f[fi * M + j];
            for (size_t k = j; k < M; ++k) G_tot[j * M + k] += G_f[(fi * M + j) * M + k];
          }
        }

        // Solve all (F, num_alphas) tiny M x M QPs on host.
        std::vector<double> W_all(F * static_cast<size_t>(num_alphas) * M, 0.0);
        std::vector<double> b_all(F * static_cast<size_t>(num_alphas), 0.0);
        std::vector<uint8_t> fold_usable(F, 0u);
        for (size_t fi = 0; fi < F; ++fi) {
          double tr_w = 0.0;
          for (size_t fj = 0; fj < F; ++fj) {
            if (fj != fi) tr_w += w_f[fj];
          }
          if (!(tr_w > 0.0)) continue;
          fold_usable[fi] = 1u;
          const double inv_tr_w = 1.0 / tr_w;
          std::vector<double> tr_dx_mean(M, 0.0), tr_x_mean(M, 0.0);
          double tr_dy_mean = 0.0, tr_y_mean = 0.0;
          if (fit_intercept) {
            double sum_dy = 0.0;
            for (size_t fj = 0; fj < F; ++fj) {
              if (fj == fi) continue;
              sum_dy += dy_f[fj];
              for (size_t j = 0; j < M; ++j) tr_dx_mean[j] += dx_f[fj * M + j];
            }
            tr_dy_mean = sum_dy * inv_tr_w;
            tr_y_mean = g_y_mean + tr_dy_mean;
            for (size_t j = 0; j < M; ++j) {
              tr_dx_mean[j] *= inv_tr_w;
              tr_x_mean[j] = g_x_mean[j] + tr_dx_mean[j];
            }
          }
          std::vector<double> G_tr(M * M, 0.0), c_tr(M, 0.0);
          for (size_t fj = 0; fj < F; ++fj) {
            if (fj == fi) continue;
            for (size_t j = 0; j < M; ++j) {
              c_tr[j] += c_f[fj * M + j];
              for (size_t k = j; k < M; ++k) G_tr[j * M + k] += G_f[(fj * M + j) * M + k];
            }
          }
          for (size_t j = 0; j < M; ++j) {
            c_tr[j] = c_tr[j] * inv_tr_w - (fit_intercept ? tr_dx_mean[j] * tr_dy_mean : 0.0);
            for (size_t k = j; k < M; ++k) {
              const double v = G_tr[j * M + k] * inv_tr_w - (fit_intercept ? tr_dx_mean[j] * tr_dx_mean[k] : 0.0);
              G_tr[j * M + k] = v;
              G_tr[k * M + j] = v;
            }
          }
          std::vector<double> w_cur(M, 0.0);
          bool has_warm = false;
          for (int ord = 0; ord < num_alphas; ++ord) {
            const int ai = alpha_order[static_cast<size_t>(ord)];
            const bool use_warm = has_warm && (alphas[ai] > 0.0);
            double b_cur = 0.0;
            detail::SolveNonNegativeRidgeFromGram(
                G_tr, c_tr, tr_x_mean, tr_y_mean, M, alphas[ai], fit_intercept, simplex, eff_max_iter, eff_tol,
                w_cur.data(), &b_cur, use_warm ? w_cur.data() : nullptr);
            has_warm = true;
            const size_t fa = fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai);
            std::copy(w_cur.begin(), w_cur.end(), W_all.data() + fa * M);
            b_all[fa] = b_cur;
          }
        }
        bool any_usable = false;
        for (uint8_t u : fold_usable) if (u != 0u) any_usable = true;
        if (!any_usable) {
          Log::Fatal("FLC_SelectEnsembleWeightsCVCUDA: no CV fold has positive training sample weight.");
        }

        // Batched validation loss evaluation in ONE pass over N rows on GPU!
        const size_t fa_cnt = F * static_cast<size_t>(num_alphas);
        ScopedDeviceBuf d_W_all, d_b_all, d_lfa, d_wfa;
        d_W_all.Allocate(W_all.size() * sizeof(double));
        d_b_all.Allocate(b_all.size() * sizeof(double));
        d_lfa.Allocate(fa_cnt * sizeof(double));
        d_wfa.Allocate(fa_cnt * sizeof(double));
        CUDASUCCESS_OR_FATAL(cudaMemcpy(d_W_all.ptr, W_all.data(), W_all.size() * sizeof(double), cudaMemcpyHostToDevice));
        CUDASUCCESS_OR_FATAL(cudaMemcpy(d_b_all.ptr, b_all.data(), b_all.size() * sizeof(double), cudaMemcpyHostToDevice));
        CUDASUCCESS_OR_FATAL(cudaMemset(d_lfa.ptr, 0, fa_cnt * sizeof(double)));
        CUDASUCCESS_OR_FATAL(cudaMemset(d_wfa.ptr, 0, fa_cnt * sizeof(double)));

        const unsigned int vgrid = static_cast<unsigned int>(
            std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
        const size_t smem_fa = (fa_cnt <= 512) ? (2 * fa_cnt * sizeof(double)) : 0;
        BatchValLossKernel<<<vgrid, kBlockThreads, smem_fa>>>(
            d_X, d_y, d_sw, d_fids, d_fslot.As<int>(), n_rows, n_models, static_cast<int>(F),
            num_alphas, eval_space, soft_labels ? 1 : 0, d_W_all.As<double>(), d_b_all.As<double>(),
            d_lfa.As<double>(), d_wfa.As<double>());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());

        std::vector<double> fold_alpha_loss(fa_cnt), fold_alpha_w(fa_cnt);
        CUDASUCCESS_OR_FATAL(cudaMemcpy(fold_alpha_loss.data(), d_lfa.ptr, fa_cnt * sizeof(double), cudaMemcpyDeviceToHost));
        CUDASUCCESS_OR_FATAL(cudaMemcpy(fold_alpha_w.data(), d_wfa.ptr, fa_cnt * sizeof(double), cudaMemcpyDeviceToHost));

        for (int ai = 0; ai < num_alphas; ++ai) {
          double sum_l = 0.0, sum_w_a = 0.0;
          for (size_t fi = 0; fi < F; ++fi) {
            if (fold_usable[fi] == 0u) continue;
            sum_l += fold_alpha_loss[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)];
            sum_w_a += fold_alpha_w[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)];
          }
          const double loss_a = (sum_w_a > 0.0) ? (sum_l / sum_w_a) : 0.0;
          if (loss_a < best_cv) {
            best_cv = loss_a;
            chosen_alpha = alphas[ai];
          }
        }

        // Reuse full-data Gram directly (ZERO extra pass!).
        const double inv_tw = 1.0 / total_w;
        for (size_t j = 0; j < M; ++j) {
          c_tot[j] *= inv_tw;
          for (size_t k = j; k < M; ++k) {
            const double val = G_tot[j * M + k] * inv_tw;
            G_tot[j * M + k] = val;
            G_tot[k * M + j] = val;
          }
        }
        detail::SolveNonNegativeRidgeFromGram(
            G_tot, c_tot, g_x_mean, g_y_mean, M, chosen_alpha, fit_intercept, simplex, eff_max_iter, eff_tol,
            out_weights, out_intercept);
        final_solved = true;
      } else {
        // Logistic CV on GPU with zero fold-reordering copy of X!
        std::vector<double> saved_w(F * static_cast<size_t>(num_alphas) * M, 0.0);
        std::vector<double> saved_b(F * static_cast<size_t>(num_alphas), 0.0);
        std::vector<uint8_t> fold_usable(F, 0u);

        for (size_t fi = 0; fi < F; ++fi) {
          const int fval = uniq_folds[fi];
          double tr_w = 0.0;
          for (size_t fj = 0; fj < F; ++fj) {
            if (fj != fi) tr_w += fold_w[fj];
          }
          if (!(tr_w > 0.0) || stats.fold_count[fval] == 0ULL) continue;
          fold_usable[fi] = 1u;
          const int64_t n_tr = n_rows - static_cast<int64_t>(stats.fold_count[fval]);
          std::vector<double> w_cur(M, 1.0 / static_cast<double>(M));
          double b_cur = 0.0;
          bool has_warm = false;
          for (int ord = 0; ord < num_alphas; ++ord) {
            const int ai = alpha_order[static_cast<size_t>(ord)];
            FitNonNegativeLogisticCoreCUDA(
                d_X, d_y, d_sw, d_fids, n_rows, n_tr, fval, tr_w, n_models, alphas[ai],
                fit_intercept, simplex, eff_max_iter, eff_tol,
                has_warm ? w_cur.data() : nullptr, has_warm ? b_cur : 0.0,
                w_cur.data(), &b_cur, soft_labels);
            has_warm = true;
            const size_t fa = fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai);
            std::copy(w_cur.begin(), w_cur.end(), saved_w.data() + fa * M);
            saved_b[fa] = b_cur;
          }
        }
        bool any_usable = false;
        for (uint8_t u : fold_usable) if (u != 0u) any_usable = true;
        if (!any_usable) {
          Log::Fatal("FLC_SelectEnsembleWeightsCVCUDA: no CV fold has positive training sample weight.");
        }

        const size_t fa_cnt = F * static_cast<size_t>(num_alphas);
        ScopedDeviceBuf d_W_all, d_b_all, d_lfa, d_wfa;
        d_W_all.Allocate(saved_w.size() * sizeof(double));
        d_b_all.Allocate(saved_b.size() * sizeof(double));
        d_lfa.Allocate(fa_cnt * sizeof(double));
        d_wfa.Allocate(fa_cnt * sizeof(double));
        CUDASUCCESS_OR_FATAL(cudaMemcpy(d_W_all.ptr, saved_w.data(), saved_w.size() * sizeof(double), cudaMemcpyHostToDevice));
        CUDASUCCESS_OR_FATAL(cudaMemcpy(d_b_all.ptr, saved_b.data(), saved_b.size() * sizeof(double), cudaMemcpyHostToDevice));
        CUDASUCCESS_OR_FATAL(cudaMemset(d_lfa.ptr, 0, fa_cnt * sizeof(double)));
        CUDASUCCESS_OR_FATAL(cudaMemset(d_wfa.ptr, 0, fa_cnt * sizeof(double)));

        const unsigned int vgrid = static_cast<unsigned int>(
            std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
        const size_t smem_fa = (fa_cnt <= 512) ? (2 * fa_cnt * sizeof(double)) : 0;
        BatchValLossKernel<<<vgrid, kBlockThreads, smem_fa>>>(
            d_X, d_y, d_sw, d_fids, d_fslot.As<int>(), n_rows, n_models, static_cast<int>(F),
            num_alphas, eval_space, soft_labels ? 1 : 0, d_W_all.As<double>(), d_b_all.As<double>(),
            d_lfa.As<double>(), d_wfa.As<double>());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());

        std::vector<double> fold_alpha_loss(fa_cnt), fold_alpha_w(fa_cnt);
        CUDASUCCESS_OR_FATAL(cudaMemcpy(fold_alpha_loss.data(), d_lfa.ptr, fa_cnt * sizeof(double), cudaMemcpyDeviceToHost));
        CUDASUCCESS_OR_FATAL(cudaMemcpy(fold_alpha_w.data(), d_wfa.ptr, fa_cnt * sizeof(double), cudaMemcpyDeviceToHost));

        int best_ai = 0;
        for (int ai = 0; ai < num_alphas; ++ai) {
          double sum_l = 0.0, sum_w_a = 0.0;
          for (size_t fi = 0; fi < F; ++fi) {
            if (fold_usable[fi] == 0u) continue;
            sum_l += fold_alpha_loss[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)];
            sum_w_a += fold_alpha_w[fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(ai)];
          }
          const double loss_a = (sum_w_a > 0.0) ? (sum_l / sum_w_a) : 0.0;
          if (loss_a < best_cv) {
            best_cv = loss_a;
            chosen_alpha = alphas[ai];
            best_ai = ai;
          }
        }

        std::vector<double> warm_w(M, 0.0);
        double warm_b = 0.0;
        int n_used = 0;
        for (size_t fi = 0; fi < F; ++fi) {
          if (fold_usable[fi] == 0u) continue;
          ++n_used;
          const size_t fa = fi * static_cast<size_t>(num_alphas) + static_cast<size_t>(best_ai);
          for (size_t j = 0; j < M; ++j) warm_w[j] += saved_w[fa * M + j];
          warm_b += saved_b[fa];
        }
        const double inv_u = 1.0 / static_cast<double>(std::max(1, n_used));
        for (double& v : warm_w) v *= inv_u;
        warm_b *= inv_u;

        FitNonNegativeLogisticCoreCUDA(
            d_X, d_y, d_sw, nullptr, n_rows, n_rows, -1, total_w, n_models, chosen_alpha,
            fit_intercept, simplex, eff_max_iter, eff_tol, warm_w.data(), warm_b,
            out_weights, out_intercept, soft_labels);
        final_solved = true;
      }
    }
  }

  if (!final_solved) {
    if (is_logistic) {
      FitNonNegativeLogisticCoreCUDA(
          d_X, d_y, d_sw, nullptr, n_rows, n_rows, -1, total_w, n_models, chosen_alpha,
          fit_intercept, simplex, eff_max_iter, eff_tol, nullptr, 0.0,
          out_weights, out_intercept, soft_labels);
    } else {
      FitNonNegativeRidgeOnDevice(
          d_X, d_y, d_sw, n_rows, n_models, total_w, chosen_alpha, fit_intercept, simplex,
          eff_max_iter, eff_tol, out_weights, out_intercept);
    }
  }
  if (out_best_alpha != nullptr) *out_best_alpha = chosen_alpha;
  if (out_cv_loss != nullptr) *out_cv_loss = std::isfinite(best_cv) ? best_cv : 0.0;
}

// ============================================================================
// Binary Rank Blend CV on Device (methods 13, 14, 15)
// ============================================================================

__global__ void FoldClassWeightsKernel(const double* __restrict__ y,
                                       const double* __restrict__ sw,
                                       const uint8_t* __restrict__ fids,
                                       int64_t n_rows,
                                       double* __restrict__ out_fpos,
                                       double* __restrict__ out_fneg,
                                       double* __restrict__ out_pos_sumw,
                                       double* __restrict__ out_pos_sumw2) {
  __shared__ double s_p[256], s_n[256];
  s_p[threadIdx.x] = 0.0;
  s_n[threadIdx.x] = 0.0;
  __syncthreads();
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double lp = 0.0, lp2 = 0.0;
  for (int64_t i = tid; i < n_rows; i += stride) {
    const double wi = (sw != nullptr) ? sw[i] : 1.0;
    const int f = (fids != nullptr) ? static_cast<int>(fids[i]) : 0;
    if (y[i] > 0.0) {
      AtomicAddDouble(&s_p[f], wi);
      if (wi > 0.0 && isfinite(wi)) {
        lp += wi;
        lp2 += wi * wi;
      }
    } else {
      AtomicAddDouble(&s_n[f], wi);
    }
  }
  __syncthreads();
  if (s_p[threadIdx.x] != 0.0) AtomicAddDouble(&out_fpos[threadIdx.x], s_p[threadIdx.x]);
  if (s_n[threadIdx.x] != 0.0) AtomicAddDouble(&out_fneg[threadIdx.x], s_n[threadIdx.x]);
  __shared__ double s1[8], s2[8];
  const double b1 = BlockReduceSum(lp, s1);
  const double b2 = BlockReduceSum(lp2, s2);
  if (threadIdx.x == 0) {
    AtomicAddDouble(out_pos_sumw, b1);
    AtomicAddDouble(out_pos_sumw2, b2);
  }
}

__global__ void PackComplementRowsKernel(const double* __restrict__ X,
                                         const double* __restrict__ y,
                                         const double* __restrict__ sw,
                                         const int32_t* __restrict__ row_idx,
                                         int64_t n_out,
                                         int M,
                                         double* __restrict__ X_out,
                                         double* __restrict__ y_out,
                                         double* __restrict__ sw_out) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t k = tid; k < n_out; k += stride) {
    const int64_t src = row_idx[k];
    const double* sr = X + src * static_cast<int64_t>(M);
    double* dr = X_out + k * static_cast<int64_t>(M);
    for (int j = 0; j < M; ++j) dr[j] = sr[j];
    y_out[k] = y[src];
    if (sw != nullptr && sw_out != nullptr) sw_out[k] = sw[src];
  }
}

__global__ void EvalFoldLinearKernel(const double* __restrict__ X,
                                     const uint8_t* __restrict__ fids,
                                     int64_t n_rows,
                                     int M,
                                     int only_fold,
                                     const double* __restrict__ w,
                                     double b,
                                     double* __restrict__ out_z) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_rows; i += stride) {
    if (only_fold >= 0 && fids != nullptr && static_cast<int>(fids[i]) != only_fold) continue;
    const double* row = X + i * static_cast<int64_t>(M);
    double acc = b;
    for (int j = 0; j < M; ++j) acc += row[j] * w[j];
    out_z[i] = acc;
  }
}

__global__ void LinearBlendVecKernel(const double* __restrict__ a,
                                     const double* __restrict__ b,
                                     int64_t n,
                                     double wa,
                                     double wb,
                                     double scale,
                                     double bias,
                                     const uint8_t* __restrict__ fids,
                                     int only_fold,
                                     double* __restrict__ out,
                                     int* __restrict__ out_nonfinite) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  int nf = 0;
  for (int64_t i = tid; i < n; i += stride) {
    if (only_fold >= 0 && fids != nullptr && static_cast<int>(fids[i]) != only_fold) continue;
    const double v = scale * (wa * a[i] + wb * b[i]) + bias;
    out[i] = v;
    if (!isfinite(v)) nf = 1;
  }
  if (nf != 0 && out_nonfinite != nullptr) atomicExch(out_nonfinite, 1);
}

__global__ void GatherVecByMaskKernel(const double* __restrict__ src,
                                      const int32_t* __restrict__ idx,
                                      int64_t n_out,
                                      double* __restrict__ dst) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t k = tid; k < n_out; k += stride) {
    dst[k] = src[idx[k]];
  }
}

double EvalBinaryLoglossRawGPU(const double* d_z, const double* d_y, const double* d_sw, int64_t n_rows) {
  ScopedDeviceBuf d_lw;
  d_lw.Allocate(2 * sizeof(double));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_lw.ptr, 0, 2 * sizeof(double)));
  const unsigned int grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
  PlattLossKernel<<<grid, kBlockThreads>>>(d_z, d_y, d_sw, n_rows, 1.0, 0.0, d_lw.As<double>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  double lw[2] = {0.0, 0.0};
  CUDASUCCESS_OR_FATAL(cudaMemcpy(lw, d_lw.ptr, sizeof(lw), cudaMemcpyDeviceToHost));
  return (lw[1] > 0.0) ? (lw[0] / lw[1]) : 0.0;
}

bool CheckVecFiniteGPU(const double* d_v, int64_t n_rows) {
  return cuda_ensemble_detail::CheckVecFiniteOnDevice(d_v, n_rows);
}

__global__ void IotaInt32Kernel(int32_t* __restrict__ out, int64_t n_rows) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_rows; i += stride) {
    out[i] = static_cast<int32_t>(i);
  }
}

__global__ void MarkComplementFlagKernel(const uint8_t* __restrict__ fids,
                                         int64_t n_rows,
                                         int skip_fold,
                                         uint8_t* __restrict__ flags) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_rows; i += stride) {
    flags[i] = (static_cast<int>(fids[i]) != skip_fold) ? 1u : 0u;
  }
}

__global__ void MarkActiveFoldFlagKernel(const uint8_t* __restrict__ fids,
                                         const uint8_t* __restrict__ is_active_lut,
                                         int64_t n_rows,
                                         uint8_t* __restrict__ flags) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_rows; i += stride) {
    flags[i] = is_active_lut[fids[i]];
  }
}

void SelectBinaryRankBlendCVOnDevice(const double* d_X,
                                     const double* d_y,
                                     const double* d_sw,
                                     const uint8_t* d_fids,
                                     const ValidationStatsDev& stats,
                                     int64_t n_rows,
                                     int n_sel,
                                     int blend_mode,
                                     const double* alphas,
                                     int num_alphas,
                                     int caruana_steps,
                                     bool fit_intercept,
                                     double* out_weights,
                                     double* out_intercept,
                                     double* out_best_alpha) {
  const size_t Ms = static_cast<size_t>(n_sel);
  const int eff_steps = (caruana_steps > 0) ? caruana_steps : 50;
  const int caruana_metric = (blend_mode == 0) ? 3 : 2;
  const bool align_bias = fit_intercept;
  const bool large_n_caruana = (n_rows >= 100000);
  const unsigned int row_grid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));

  std::vector<double> w_log(Ms, 0.0);
  double b_log = 0.0, best_alpha = 0.0, cv_loss = 0.0;
  SelectEnsembleWeightsCVOnDevice(
      d_X, d_y, d_sw, d_fids, stats, n_rows, n_sel,
      /*solver_kind=*/2, /*eval_space=*/2, alphas, num_alphas, fit_intercept,
      /*max_iter=*/500, /*tol=*/1e-8, w_log.data(), &b_log, &best_alpha, &cv_loss, false);
  if (out_best_alpha != nullptr) *out_best_alpha = best_alpha;

  // Per-fold class weights + effective positive sample size on GPU.
  ScopedDeviceBuf d_fpos, d_fneg, d_pw1, d_pw2;
  d_fpos.Allocate(256 * sizeof(double));
  d_fneg.Allocate(256 * sizeof(double));
  d_pw1.Allocate(sizeof(double));
  d_pw2.Allocate(sizeof(double));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_fpos.ptr, 0, 256 * sizeof(double)));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_fneg.ptr, 0, 256 * sizeof(double)));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_pw1.ptr, 0, sizeof(double)));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_pw2.ptr, 0, sizeof(double)));
  FoldClassWeightsKernel<<<row_grid, kBlockThreads>>>(
      d_y, d_sw, d_fids, n_rows, d_fpos.As<double>(), d_fneg.As<double>(),
      d_pw1.As<double>(), d_pw2.As<double>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  double h_fpos[256], h_fneg[256], h_pw1 = 0.0, h_pw2 = 0.0;
  CUDASUCCESS_OR_FATAL(cudaMemcpy(h_fpos, d_fpos.ptr, sizeof(h_fpos), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(h_fneg, d_fneg.ptr, sizeof(h_fneg), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(&h_pw1, d_pw1.ptr, sizeof(double), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(&h_pw2, d_pw2.ptr, sizeof(double), cudaMemcpyDeviceToHost));

  std::vector<int> seen_folds;
  if (d_fids != nullptr && n_rows >= 4) {
    for (int f = 0; f < 256; ++f) {
      if (stats.seen_folds[f] != 0u) seen_folds.push_back(f);
    }
  }
  std::vector<int> active_folds;
  std::vector<double> active_comp_w;
  if (seen_folds.size() >= 2) {
    for (int f : seen_folds) {
      const double fw = h_fpos[f] + h_fneg[f];
      if (!(fw > 0.0)) continue;
      double cp = 0.0, cn = 0.0;
      for (int g : seen_folds) {
        if (g == f) continue;
        cp += h_fpos[g];
        cn += h_fneg[g];
      }
      if (cp > 0.0 && cn > 0.0 && std::isfinite(cp + cn)) {
        active_folds.push_back(f);
        active_comp_w.push_back(cp + cn);
      }
    }
  }
  const bool use_nested_cv = (active_folds.size() >= 2);
  static const double kBetas[] = {0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.0};
  constexpr int kNumBetas = 7;
  const int num_src = (blend_mode == 0) ? 3 : 2;
  std::vector<double> w_sel = w_log;
  double intercept = b_log;

  auto compute_ll_cap = [blend_mode](double base_ll, double mult) -> double {
    if (blend_mode == 0) return std::min(base_ll * 1.005 + 1.5e-4, base_ll * 1.05);
    return base_ll * mult + 1e-12;
  };

  RankingScratchCUDA rank_sc;
  auto build_topk_pr_auc_gpu = [&](const double* d_X_in, const double* d_y_in, const double* d_sw_in,
                                   int64_t n_in, std::vector<double>* out_w_top) {
    out_w_top->assign(Ms, 0.0);
    ScopedDeviceBuf d_col;
    d_col.Allocate(static_cast<size_t>(n_in) * sizeof(double));
    const unsigned int cg = static_cast<unsigned int>(
        std::min<int64_t>((n_in + kBlockThreads - 1) / kBlockThreads, 1024LL));
    std::vector<std::pair<double, size_t>> scored;
    scored.reserve(Ms);
    for (size_t j = 0; j < Ms; ++j) {
      ExtractColumnKernel<<<cg, kBlockThreads>>>(d_X_in, n_in, static_cast<int64_t>(Ms), static_cast<int>(j), d_col.As<double>());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      if (!CheckVecFiniteGPU(d_col.As<double>(), n_in)) continue;
      const double neg_ap = ComputeRankingMetricOnDevice(d_col.As<double>(), d_y_in, d_sw_in, n_in, 3, &rank_sc);
      if (std::isfinite(neg_ap)) scored.emplace_back(neg_ap, j);
    }
    if (scored.empty()) return;
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first < b.first;
      return a.second < b.second;
    });
    const size_t k_target = std::max<size_t>(3, std::min<size_t>(8, (Ms + 2) / 3));
    const size_t k_top = std::min(scored.size(), k_target);
    const double inv_k = 1.0 / static_cast<double>(k_top);
    for (size_t r = 0; r < k_top; ++r) (*out_w_top)[scored[r].second] = inv_k;
  };

  ScopedDeviceBuf d_w_tmp;
  d_w_tmp.Allocate(Ms * sizeof(double));

  if (use_nested_cv) {
    if (n_rows > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      Log::Fatal("FLC_EnsembleSelectAndMergeCUDA: n_rows (%" PRId64 ") exceeds int32 limit for ranking CV", n_rows);
    }
    const int n_active = static_cast<int>(active_folds.size());
    std::vector<uint8_t> is_active_fold(256, 0u);
    for (int f : active_folds) is_active_fold[static_cast<size_t>(f)] = 1u;

    ScopedDeviceBuf d_z_log_cv;
    d_z_log_cv.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
    ScopedDeviceBuf d_z_rank_cv[3];
    std::vector<std::vector<double>> fold_w_rank[3];
    std::vector<double> fold_b_rank[3];
    for (int s = 0; s < num_src; ++s) {
      d_z_rank_cv[s].Allocate(static_cast<size_t>(n_rows) * sizeof(double));
      fold_w_rank[s].assign(static_cast<size_t>(n_active), std::vector<double>(Ms, 0.0));
      fold_b_rank[s].assign(static_cast<size_t>(n_active), 0.0);
    }
    std::vector<ScopedDeviceBuf> d_z_blend_cal_cv(blend_mode == 0 ? static_cast<size_t>(num_src * kNumBetas) : 0);
    for (auto& buf : d_z_blend_cal_cv) buf.Allocate(static_cast<size_t>(n_rows) * sizeof(double));

    // Device-side index compaction scratch via cub::DeviceSelect::Flagged (ZERO row-sized host copies!).
    ScopedDeviceBuf d_iota, d_flags, d_sel_count, d_sel_tmp, d_active_lut;
    d_iota.Allocate(static_cast<size_t>(n_rows) * sizeof(int32_t));
    d_flags.Allocate(static_cast<size_t>(n_rows) * sizeof(uint8_t));
    d_sel_count.Allocate(sizeof(int32_t));
    d_active_lut.Allocate(256 * sizeof(uint8_t));
    IotaInt32Kernel<<<row_grid, kBlockThreads>>>(d_iota.As<int32_t>(), n_rows);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_active_lut.ptr, is_active_fold.data(), 256, cudaMemcpyHostToDevice));

    ScopedDeviceBuf d_comp_idx, d_X_comp, d_y_comp, d_sw_comp, d_X_comp_al, d_z_log_comp, d_z_comp, d_z_blend_comp;
    d_comp_idx.Allocate(static_cast<size_t>(n_rows) * sizeof(int32_t));
    size_t sel_tmp_bytes = 0;
    CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
        nullptr, sel_tmp_bytes, d_iota.As<int32_t>(),
        d_flags.As<uint8_t>(), d_comp_idx.As<int32_t>(), d_sel_count.As<int32_t>(), static_cast<int>(n_rows)));
    d_sel_tmp.Allocate(std::max<size_t>(sel_tmp_bytes, 1));

    for (int af = 0; af < n_active; ++af) {
      const int fval = active_folds[static_cast<size_t>(af)];
      const double comp_w = active_comp_w[static_cast<size_t>(af)];
      MarkComplementFlagKernel<<<row_grid, kBlockThreads>>>(d_fids, n_rows, fval, d_flags.As<uint8_t>());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
          d_sel_tmp.ptr, sel_tmp_bytes, d_iota.As<int32_t>(),
          d_flags.As<uint8_t>(), d_comp_idx.As<int32_t>(), d_sel_count.As<int32_t>(), static_cast<int>(n_rows)));
      int32_t h_n_comp = 0;
      CUDASUCCESS_OR_FATAL(cudaMemcpy(&h_n_comp, d_sel_count.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost));
      const int64_t n_comp = static_cast<int64_t>(h_n_comp);
      const unsigned int cg = static_cast<unsigned int>(
          std::min<int64_t>((n_comp + kBlockThreads - 1) / kBlockThreads, 1024LL));

      // 1. Fold-complement nn_logistic at best_alpha directly on d_X!
      std::vector<double> wf_log(Ms, 0.0);
      double bf_log = 0.0;
      FitNonNegativeLogisticCoreCUDA(
          d_X, d_y, d_sw, d_fids, n_rows, n_comp, fval, comp_w, n_sel, best_alpha,
          fit_intercept, false, 500, 1e-8, nullptr, 0.0, wf_log.data(), &bf_log, false);
      CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w_tmp.ptr, wf_log.data(), Ms * sizeof(double), cudaMemcpyHostToDevice));
      EvalFoldLinearKernel<<<row_grid, kBlockThreads>>>(
          d_X, d_fids, n_rows, n_sel, fval, d_w_tmp.As<double>(), bf_log, d_z_log_cv.As<double>());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      // 2. Pack complement rows on device for Caruana / Top-K / Platt alignment.
      d_X_comp.Allocate(static_cast<size_t>(n_comp) * Ms * sizeof(double));
      d_y_comp.Allocate(static_cast<size_t>(n_comp) * sizeof(double));
      if (d_sw != nullptr) d_sw_comp.Allocate(static_cast<size_t>(n_comp) * sizeof(double));
      d_X_comp_al.Allocate(static_cast<size_t>(n_comp) * Ms * sizeof(double));
      d_z_comp.Allocate(static_cast<size_t>(n_comp) * sizeof(double));
      PackComplementRowsKernel<<<cg, kBlockThreads>>>(
          d_X, d_y, d_sw, d_comp_idx.As<int32_t>(), n_comp, n_sel,
          d_X_comp.As<double>(), d_y_comp.As<double>(), d_sw != nullptr ? d_sw_comp.As<double>() : nullptr);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      const double* d_sw_cptr = (d_sw != nullptr) ? d_sw_comp.As<double>() : nullptr;

      if (blend_mode == 0) {
        d_z_log_comp.Allocate(static_cast<size_t>(n_comp) * sizeof(double));
        d_z_blend_comp.Allocate(static_cast<size_t>(n_comp) * sizeof(double));
        LinearCombineKernel<<<cg, kBlockThreads>>>(
            d_X_comp.As<double>(), n_comp, n_sel, d_w_tmp.As<double>(), bf_log, d_z_log_comp.As<double>());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
      }

      std::vector<double> fam_a, fam_b;
      AlignFamiliesPlattOnDevice(d_X_comp.As<double>(), d_y_comp.As<double>(), d_sw_cptr, n_comp, n_sel,
                                 comp_w, align_bias, &fam_a, &fam_b, d_X_comp_al.As<double>());

      for (int src_mode = 0; src_mode < num_src; ++src_mode) {
        std::vector<double> w_car(Ms, 0.0);
        if (src_mode == 2) {
          build_topk_pr_auc_gpu(d_X_comp_al.As<double>(), d_y_comp.As<double>(), d_sw_cptr, n_comp, &w_car);
        } else {
          double best_c = 0.0;
          const double* d_X_car = (src_mode == 0) ? d_X_comp.As<double>() : d_X_comp_al.As<double>();
          FitCaruanaGreedyOnDevice(d_X_car, d_y_comp.As<double>(), d_sw_cptr, n_comp, n_sel, comp_w,
                                   caruana_metric, eff_steps, 0, w_car.data(), &best_c, large_n_caruana, false);
        }
        std::vector<double> w_r(Ms, 0.0);
        double b_r = 0.0;
        if (src_mode == 0) {
          w_r = w_car;
        } else {
          for (size_t j = 0; j < Ms; ++j) {
            w_r[j] = w_car[j] * fam_a[j];
            b_r += w_car[j] * fam_b[j];
          }
        }
        CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w_tmp.ptr, w_r.data(), Ms * sizeof(double), cudaMemcpyHostToDevice));
        LinearCombineKernel<<<cg, kBlockThreads>>>(
            d_X_comp.As<double>(), n_comp, n_sel, d_w_tmp.As<double>(), b_r, d_z_comp.As<double>());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        const bool comp_finite = std::isfinite(b_r) && CheckVecFiniteGPU(d_z_comp.As<double>(), n_comp);
        double r_scale = 1.0, r_bias = 0.0;
        if (comp_finite) {
          FitPlattCalibrationOnDevice(d_z_comp.As<double>(), d_y_comp.As<double>(), d_sw_cptr, n_comp,
                                      &r_scale, &r_bias, align_bias);
        }
        if (!std::isfinite(r_scale) || r_scale <= 0.0 || !std::isfinite(r_bias)) {
          r_scale = 1.0;
          r_bias = 0.0;
        }
        for (size_t j = 0; j < Ms; ++j) w_r[j] *= r_scale;
        const double b_r_cal = align_bias ? (r_scale * b_r + r_bias) : 0.0;
        fold_w_rank[src_mode][static_cast<size_t>(af)] = w_r;
        fold_b_rank[src_mode][static_cast<size_t>(af)] = b_r_cal;

        CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w_tmp.ptr, w_r.data(), Ms * sizeof(double), cudaMemcpyHostToDevice));
        EvalFoldLinearKernel<<<row_grid, kBlockThreads>>>(
            d_X, d_fids, n_rows, n_sel, fval, d_w_tmp.As<double>(), b_r_cal,
            d_z_rank_cv[src_mode].As<double>());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());

        if (blend_mode == 0) {
          LinearBlendVecKernel<<<cg, kBlockThreads>>>(
              d_z_comp.As<double>(), d_z_comp.As<double>(), n_comp, 1.0, 0.0, r_scale,
              align_bias ? r_bias : 0.0, nullptr, -1, d_z_comp.As<double>(), nullptr);
          CUDASUCCESS_OR_FATAL(cudaGetLastError());
          for (int bi = 0; bi < kNumBetas; ++bi) {
            const double beta = kBetas[bi];
            const double omb = 1.0 - beta;
            LinearBlendVecKernel<<<cg, kBlockThreads>>>(
                d_z_log_comp.As<double>(), d_z_comp.As<double>(), n_comp, omb, beta, 1.0, 0.0,
                nullptr, -1, d_z_blend_comp.As<double>(), nullptr);
            CUDASUCCESS_OR_FATAL(cudaGetLastError());
            double ca = 1.0, cb = 0.0;
            if (comp_finite && bi < kNumBetas - 1 && CheckVecFiniteGPU(d_z_blend_comp.As<double>(), n_comp)) {
              FitPlattCalibrationOnDevice(d_z_blend_comp.As<double>(), d_y_comp.As<double>(), d_sw_cptr, n_comp,
                                          &ca, &cb, align_bias);
              if (!std::isfinite(ca) || ca <= 0.0 || !std::isfinite(cb)) {
                ca = 1.0;
                cb = 0.0;
              }
            }
            const double eff_cb = align_bias ? cb : 0.0;
            LinearBlendVecKernel<<<row_grid, kBlockThreads>>>(
                d_z_log_cv.As<double>(), d_z_rank_cv[src_mode].As<double>(), n_rows, omb, beta, ca, eff_cb,
                d_fids, fval, d_z_blend_cal_cv[static_cast<size_t>(src_mode * kNumBetas + bi)].As<double>(), nullptr);
            CUDASUCCESS_OR_FATAL(cudaGetLastError());
          }
        }
      }
    }

    // Compact active-fold row indices directly on device via cub::DeviceSelect::Flagged (ZERO host copy!).
    ScopedDeviceBuf d_ev_idx, d_ev_z_log, d_ev_y, d_ev_sw, d_ev_cand, d_ev_cal;
    d_ev_idx.Allocate(static_cast<size_t>(n_rows) * sizeof(int32_t));
    MarkActiveFoldFlagKernel<<<row_grid, kBlockThreads>>>(
        d_fids, d_active_lut.As<uint8_t>(), n_rows, d_flags.As<uint8_t>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    CUDASUCCESS_OR_FATAL(cub::DeviceSelect::Flagged(
        d_sel_tmp.ptr, sel_tmp_bytes, d_iota.As<int32_t>(),
        d_flags.As<uint8_t>(), d_ev_idx.As<int32_t>(), d_sel_count.As<int32_t>(), static_cast<int>(n_rows)));
    int32_t h_n_ev = 0;
    CUDASUCCESS_OR_FATAL(cudaMemcpy(&h_n_ev, d_sel_count.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int64_t n_ev = static_cast<int64_t>(h_n_ev);
    const unsigned int eg = static_cast<unsigned int>(
        std::min<int64_t>((n_ev + kBlockThreads - 1) / kBlockThreads, 1024LL));
    d_ev_z_log.Allocate(static_cast<size_t>(n_ev) * sizeof(double));
    d_ev_y.Allocate(static_cast<size_t>(n_ev) * sizeof(double));
    if (d_sw != nullptr) d_ev_sw.Allocate(static_cast<size_t>(n_ev) * sizeof(double));
    d_ev_cand.Allocate(static_cast<size_t>(n_ev) * sizeof(double));
    if (blend_mode == 0) d_ev_cal.Allocate(static_cast<size_t>(n_ev) * sizeof(double));
    GatherVecByMaskKernel<<<eg, kBlockThreads>>>(d_z_log_cv.As<double>(), d_ev_idx.As<int32_t>(), n_ev, d_ev_z_log.As<double>());
    GatherVecByMaskKernel<<<eg, kBlockThreads>>>(d_y, d_ev_idx.As<int32_t>(), n_ev, d_ev_y.As<double>());
    if (d_sw != nullptr) {
      GatherVecByMaskKernel<<<eg, kBlockThreads>>>(d_sw, d_ev_idx.As<int32_t>(), n_ev, d_ev_sw.As<double>());
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    const double* d_ev_sw_ptr = (d_sw != nullptr) ? d_ev_sw.As<double>() : nullptr;

    CUDASUCCESS_OR_FATAL(cudaMemset(d_pw1.ptr, 0, sizeof(double)));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_pw2.ptr, 0, sizeof(double)));
    FoldClassWeightsKernel<<<eg, kBlockThreads>>>(
        d_ev_y.As<double>(), d_ev_sw_ptr, nullptr, n_ev, d_fpos.As<double>(), d_fneg.As<double>(),
        d_pw1.As<double>(), d_pw2.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    double ev_pw1 = 0.0, ev_pw2 = 0.0;
    CUDASUCCESS_OR_FATAL(cudaMemcpy(&ev_pw1, d_pw1.ptr, sizeof(double), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(&ev_pw2, d_pw2.ptr, sizeof(double), cudaMemcpyDeviceToHost));
    const double n_eff_pos_ev = (ev_pw2 > 0.0) ? ((ev_pw1 * ev_pw1) / ev_pw2) : 0.0;

    const double base_ll_cv = EvalBinaryLoglossRawGPU(d_ev_z_log.As<double>(), d_ev_y.As<double>(), d_ev_sw_ptr, n_ev);
    const double base_neg_rank_cv =
        ComputeRankingMetricOnDevice(d_ev_z_log.As<double>(), d_ev_y.As<double>(), d_ev_sw_ptr, n_ev, caruana_metric, &rank_sc);
    const double caruana_min_gain =
        (blend_mode == 0) ? std::max(1e-5, 0.005 / std::sqrt(std::max(n_eff_pos_ev, 1.0)))
                          : ((blend_mode == 2) ? 1e-7 : 1e-5);
    const double topk_min_gain =
        (blend_mode == 0) ? std::max(1e-5, 0.002 / std::sqrt(std::max(n_eff_pos_ev, 1.0))) : 1e-5;
    const double max_ll_mult = (blend_mode == 0) ? 1.005 : 1.015;
    const double ll_cap_cv = compute_ll_cap(base_ll_cv, max_ll_mult);

    struct PassingCand { double nr_cv; int src_mode; double beta; };
    std::vector<PassingCand> passing_cands;
    ScopedDeviceBuf d_ev_rank;
    d_ev_rank.Allocate(static_cast<size_t>(n_ev) * sizeof(double));
    for (int src_mode = 0; src_mode < num_src; ++src_mode) {
      GatherVecByMaskKernel<<<eg, kBlockThreads>>>(
          d_z_rank_cv[src_mode].As<double>(), d_ev_idx.As<int32_t>(), n_ev, d_ev_rank.As<double>());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      if (!CheckVecFiniteGPU(d_ev_rank.As<double>(), n_ev)) continue;
      const double src_min_gain = (blend_mode == 0 && src_mode == 2) ? topk_min_gain : caruana_min_gain;
      for (int bi = 0; bi < kNumBetas; ++bi) {
        const double beta = kBetas[bi];
        const double omb = 1.0 - beta;
        LinearBlendVecKernel<<<eg, kBlockThreads>>>(
            d_ev_z_log.As<double>(), d_ev_rank.As<double>(), n_ev, omb, beta, 1.0, 0.0,
            nullptr, -1, d_ev_cand.As<double>(), nullptr);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        if (!CheckVecFiniteGPU(d_ev_cand.As<double>(), n_ev)) continue;
        const double nr_cv = ComputeRankingMetricOnDevice(
            d_ev_cand.As<double>(), d_ev_y.As<double>(), d_ev_sw_ptr, n_ev, caruana_metric, &rank_sc);
        if (!std::isfinite(nr_cv) || !(nr_cv < base_neg_rank_cv - src_min_gain)) continue;
        bool ll_ok = true;
        if (blend_mode != 2) {
          const double ll_cv = EvalBinaryLoglossRawGPU(d_ev_cand.As<double>(), d_ev_y.As<double>(), d_ev_sw_ptr, n_ev);
          ll_ok = std::isfinite(ll_cv) && (ll_cv <= ll_cap_cv);
          if (!ll_ok && blend_mode == 0) {
            GatherVecByMaskKernel<<<eg, kBlockThreads>>>(
                d_z_blend_cal_cv[static_cast<size_t>(src_mode * kNumBetas + bi)].As<double>(),
                d_ev_idx.As<int32_t>(), n_ev, d_ev_cal.As<double>());
            CUDASUCCESS_OR_FATAL(cudaGetLastError());
            const double cal_ll_cv = EvalBinaryLoglossRawGPU(d_ev_cal.As<double>(), d_ev_y.As<double>(), d_ev_sw_ptr, n_ev);
            ll_ok = std::isfinite(cal_ll_cv) && (cal_ll_cv <= ll_cap_cv);
          }
        }
        if (ll_ok) passing_cands.push_back({nr_cv, src_mode, beta});
      }
    }

    std::stable_sort(passing_cands.begin(), passing_cands.end(),
                     [](const PassingCand& a, const PassingCand& b) { return a.nr_cv < b.nr_cv; });

    if (!passing_cands.empty()) {
      ScopedDeviceBuf d_z_log_full, d_z_full;
      d_z_log_full.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
      d_z_full.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
      CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w_tmp.ptr, w_log.data(), Ms * sizeof(double), cudaMemcpyHostToDevice));
      LinearCombineKernel<<<row_grid, kBlockThreads>>>(
          d_X, n_rows, n_sel, d_w_tmp.As<double>(), b_log, d_z_log_full.As<double>());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      const double base_ll_full =
          (blend_mode != 2) ? EvalBinaryLoglossRawGPU(d_z_log_full.As<double>(), d_y, d_sw, n_rows) : 0.0;
      const double base_nr_full =
          (blend_mode != 2)
              ? ComputeRankingMetricOnDevice(d_z_log_full.As<double>(), d_y, d_sw, n_rows, caruana_metric, &rank_sc)
              : 0.0;
      const double ll_cap_full = compute_ll_cap(base_ll_full, max_ll_mult);

      std::vector<std::vector<double>> w_bag_src(static_cast<size_t>(num_src), std::vector<double>(Ms, 0.0));
      std::vector<double> b_bag_src(static_cast<size_t>(num_src), 0.0);
      const double inv_k = 1.0 / static_cast<double>(n_active);
      for (int s = 0; s < num_src; ++s) {
        for (int af = 0; af < n_active; ++af) {
          for (size_t j = 0; j < Ms; ++j) w_bag_src[static_cast<size_t>(s)][j] += fold_w_rank[s][static_cast<size_t>(af)][j] * inv_k;
          b_bag_src[static_cast<size_t>(s)] += fold_b_rank[s][static_cast<size_t>(af)] * inv_k;
        }
      }

      for (const auto& cand : passing_cands) {
        const auto& w_bag = w_bag_src[static_cast<size_t>(cand.src_mode)];
        const double b_bag = b_bag_src[static_cast<size_t>(cand.src_mode)];
        const double omb = 1.0 - cand.beta;
        std::vector<double> w_comb(Ms, 0.0);
        bool comb_fin = std::isfinite(b_bag);
        for (size_t j = 0; j < Ms; ++j) {
          w_comb[j] = std::max(0.0, omb * w_log[j] + cand.beta * w_bag[j]);
          if (!std::isfinite(w_comb[j])) comb_fin = false;
        }
        const double b_comb = align_bias ? (omb * b_log + cand.beta * b_bag) : 0.0;
        if (!comb_fin || !std::isfinite(b_comb)) continue;
        CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w_tmp.ptr, w_comb.data(), Ms * sizeof(double), cudaMemcpyHostToDevice));
        LinearCombineKernel<<<row_grid, kBlockThreads>>>(
            d_X, n_rows, n_sel, d_w_tmp.As<double>(), b_comb, d_z_full.As<double>());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        if (!CheckVecFiniteGPU(d_z_full.As<double>(), n_rows)) continue;
        double c_scale = 1.0, c_bias = 0.0;
        FitPlattCalibrationOnDevice(d_z_full.As<double>(), d_y, d_sw, n_rows, &c_scale, &c_bias, align_bias);
        if (!std::isfinite(c_scale) || c_scale <= 0.0 || !std::isfinite(c_bias)) continue;
        LinearBlendVecKernel<<<row_grid, kBlockThreads>>>(
            d_z_full.As<double>(), d_z_full.As<double>(), n_rows, 1.0, 0.0, c_scale,
            align_bias ? c_bias : 0.0, nullptr, -1, d_z_full.As<double>(), nullptr);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        bool accept_final = CheckVecFiniteGPU(d_z_full.As<double>(), n_rows);
        if (accept_final && blend_mode != 2) {
          const double cand_ll_full = EvalBinaryLoglossRawGPU(d_z_full.As<double>(), d_y, d_sw, n_rows);
          const double cand_nr_full =
              ComputeRankingMetricOnDevice(d_z_full.As<double>(), d_y, d_sw, n_rows, caruana_metric, &rank_sc);
          accept_final = std::isfinite(cand_ll_full) && (cand_ll_full <= ll_cap_full) &&
                         std::isfinite(cand_nr_full) && (cand_nr_full <= base_nr_full + 1e-7);
        }
        if (accept_final) {
          for (size_t j = 0; j < Ms; ++j) w_sel[j] = c_scale * w_comb[j];
          intercept = align_bias ? (c_scale * b_comb + c_bias) : 0.0;
          break;
        }
      }
    }
  } else {
    // Full-OOF fallback on GPU when < 2 usable folds.
    ScopedDeviceBuf d_z_log, d_z_rank, d_z_rank_cal, d_z_cand, d_X_al;
    d_z_log.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
    d_z_rank.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
    d_z_rank_cal.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
    d_z_cand.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
    d_X_al.Allocate(static_cast<size_t>(n_rows) * Ms * sizeof(double));

    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w_tmp.ptr, w_log.data(), Ms * sizeof(double), cudaMemcpyHostToDevice));
    LinearCombineKernel<<<row_grid, kBlockThreads>>>(
        d_X, n_rows, n_sel, d_w_tmp.As<double>(), b_log, d_z_log.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    const double base_ll = EvalBinaryLoglossRawGPU(d_z_log.As<double>(), d_y, d_sw, n_rows);
    double best_neg_rank = ComputeRankingMetricOnDevice(d_z_log.As<double>(), d_y, d_sw, n_rows, caruana_metric, &rank_sc);
    const double base_neg_rank = best_neg_rank;
    const double n_eff_pos_fb = (h_pw2 > 0.0) ? ((h_pw1 * h_pw1) / h_pw2) : 0.0;
    const double fb_caruana_gain = (blend_mode == 0)
        ? std::max(1e-5, 0.005 / std::sqrt(std::max(n_eff_pos_fb, 1.0)))
        : ((blend_mode == 1)
               ? std::max(5e-4, 0.05 / std::sqrt(static_cast<double>(std::max<int64_t>(n_rows, 1))))
               : 1e-7);
    const double fb_topk_gain =
        (blend_mode == 0) ? std::max(1e-5, 0.002 / std::sqrt(std::max(n_eff_pos_fb, 1.0))) : fb_caruana_gain;
    const double ll_cap_fb = compute_ll_cap(base_ll, 1.005);

    std::vector<double> fam_a, fam_b;
    AlignFamiliesPlattOnDevice(d_X, d_y, d_sw, n_rows, n_sel, stats.sum_w, align_bias, &fam_a, &fam_b, d_X_al.As<double>());
    for (int src_mode = 0; src_mode < num_src; ++src_mode) {
      const double src_min_gain = (blend_mode == 0 && src_mode == 2) ? fb_topk_gain : fb_caruana_gain;
      std::vector<double> w_car(Ms, 0.0);
      if (src_mode == 2) {
        build_topk_pr_auc_gpu(d_X_al.As<double>(), d_y, d_sw, n_rows, &w_car);
      } else {
        double best_c = 0.0;
        const double* d_X_car = (src_mode == 0) ? d_X : d_X_al.As<double>();
        FitCaruanaGreedyOnDevice(d_X_car, d_y, d_sw, n_rows, n_sel, stats.sum_w, caruana_metric,
                                 eff_steps, 0, w_car.data(), &best_c, large_n_caruana, false);
      }
      std::vector<double> w_rank(Ms, 0.0);
      double b_rank_raw = 0.0;
      if (src_mode == 0) {
        w_rank = w_car;
      } else {
        for (size_t j = 0; j < Ms; ++j) {
          w_rank[j] = w_car[j] * fam_a[j];
          b_rank_raw += w_car[j] * fam_b[j];
        }
      }
      CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w_tmp.ptr, w_rank.data(), Ms * sizeof(double), cudaMemcpyHostToDevice));
      LinearCombineKernel<<<row_grid, kBlockThreads>>>(
          d_X, n_rows, n_sel, d_w_tmp.As<double>(), b_rank_raw, d_z_rank.As<double>());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      if (!std::isfinite(b_rank_raw) || !CheckVecFiniteGPU(d_z_rank.As<double>(), n_rows)) continue;
      double rank_scale = 1.0, rank_bias = 0.0;
      FitPlattCalibrationOnDevice(d_z_rank.As<double>(), d_y, d_sw, n_rows, &rank_scale, &rank_bias, align_bias);
      if (!std::isfinite(rank_scale) || rank_scale <= 0.0 || !std::isfinite(rank_bias)) {
        rank_scale = 1.0;
        rank_bias = 0.0;
      }
      for (size_t j = 0; j < Ms; ++j) w_rank[j] *= rank_scale;
      const double b_rank = align_bias ? (rank_scale * b_rank_raw + rank_bias) : 0.0;
      LinearBlendVecKernel<<<row_grid, kBlockThreads>>>(
          d_z_rank.As<double>(), d_z_rank.As<double>(), n_rows, 1.0, 0.0, rank_scale,
          align_bias ? rank_bias : 0.0, nullptr, -1, d_z_rank_cal.As<double>(), nullptr);
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      for (double beta : kBetas) {
        const double omb = 1.0 - beta;
        LinearBlendVecKernel<<<row_grid, kBlockThreads>>>(
            d_z_log.As<double>(), d_z_rank_cal.As<double>(), n_rows, omb, beta, 1.0, 0.0,
            nullptr, -1, d_z_cand.As<double>(), nullptr);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        if (!CheckVecFiniteGPU(d_z_cand.As<double>(), n_rows)) continue;
        double c_scale = 1.0, c_bias = 0.0;
        FitPlattCalibrationOnDevice(d_z_cand.As<double>(), d_y, d_sw, n_rows, &c_scale, &c_bias, align_bias);
        if (!std::isfinite(c_scale) || c_scale <= 0.0 || !std::isfinite(c_bias)) continue;
        LinearBlendVecKernel<<<row_grid, kBlockThreads>>>(
            d_z_cand.As<double>(), d_z_cand.As<double>(), n_rows, 1.0, 0.0, c_scale,
            align_bias ? c_bias : 0.0, nullptr, -1, d_z_cand.As<double>(), nullptr);
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        bool ll_ok = true;
        if (blend_mode != 2) {
          const double ll = EvalBinaryLoglossRawGPU(d_z_cand.As<double>(), d_y, d_sw, n_rows);
          ll_ok = std::isfinite(ll) && (ll <= ll_cap_fb);
        }
        if (ll_ok) {
          const double neg_rank =
              ComputeRankingMetricOnDevice(d_z_cand.As<double>(), d_y, d_sw, n_rows, caruana_metric, &rank_sc);
          const double req_thresh = (best_neg_rank == base_neg_rank) ? src_min_gain : 1e-7;
          if (std::isfinite(neg_rank) && neg_rank < best_neg_rank - req_thresh) {
            best_neg_rank = neg_rank;
            for (size_t j = 0; j < Ms; ++j) w_sel[j] = c_scale * (omb * w_log[j] + beta * w_rank[j]);
            intercept = align_bias ? (c_scale * (omb * b_log + beta * b_rank) + c_bias) : 0.0;
          }
        }
      }
    }
  }

  for (size_t j = 0; j < Ms; ++j) out_weights[j] = w_sel[j];
  if (out_intercept != nullptr) *out_intercept = intercept;
}

}  // namespace

// ============================================================================
// Public Entry Points
// ============================================================================

bool IsCudaDevicePointer(const void* ptr, int* out_device_id) {
  if (ptr == nullptr) return false;
  if (CudaDriverShim::MissingDriverMessage() != nullptr) return false;
  cudaPointerAttributes attr;
  const cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (attr.type == cudaMemoryTypeDevice) {
    if (out_device_id != nullptr) *out_device_id = attr.device;
    return true;
  }
  return attr.type == cudaMemoryTypeManaged;
}

void CopyDeviceColumnToHost(const double* d_mat, int64_t n_rows, int n_cols, int col, int device_id, double* h_out) {
  const int dev = ResolveEnsembleCudaDevice("CopyDeviceColumnToHost", device_id, {{d_mat, "d_mat"}});
  ScopedCudaDevice dev_guard(dev);
  ScopedDeviceBuf d_col;
  d_col.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
  const unsigned int g = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 2048LL));
  ExtractColumnKernel<<<g, kBlockThreads>>>(d_mat, n_rows, static_cast<int64_t>(n_cols), col, d_col.As<double>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  CUDASUCCESS_OR_FATAL(cudaMemcpy(h_out, d_col.ptr, static_cast<size_t>(n_rows) * sizeof(double), cudaMemcpyDeviceToHost));
}

int ResolveEnsembleCudaDevicePtrs(
    const char* api_name,
    int requested_device,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3) {
  return ResolveEnsembleCudaDevice(api_name, requested_device,
                                   {{p0, "oof_raw"}, {p1, "y"}, {p2, "sample_weight"}, {p3, "fold_ids"}});
}

void CopyDeviceMatrixWithUpdatedCols(const double* src_mat,
                                     int64_t n_rows,
                                     int n_cols,
                                     const std::vector<int>& cols,
                                     const std::vector<std::vector<double>>& col_vals,
                                     int device_id,
                                     double** out_d_mat) {
  const int dev = ResolveEnsembleCudaDevice("CopyDeviceMatrixWithUpdatedCols", device_id, {{src_mat, "src_mat"}});
  ScopedCudaDevice dev_guard(dev);
  const size_t total_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols) * sizeof(double);
  ScopedDeviceBuf d_copy;
  d_copy.Allocate(total_bytes);
  const cudaMemcpyKind kind = IsCudaDevicePointer(src_mat) ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_copy.ptr, src_mat, total_bytes, kind));
  ScopedDeviceBuf d_col;
  d_col.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
  const unsigned int g = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 2048LL));
  for (size_t k = 0; k < cols.size(); ++k) {
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_col.ptr, col_vals[k].data(),
                                    static_cast<size_t>(n_rows) * sizeof(double), cudaMemcpyHostToDevice));
    WriteColumnKernel<<<g, kBlockThreads>>>(d_copy.As<double>(), n_rows, static_cast<int64_t>(n_cols), cols[k], d_col.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
  SynchronizeCUDADevice(__FILE__, __LINE__);
  *out_d_mat = d_copy.Release<double>();
}

void FreeDeviceMatrix(double* d_mat, int device_id) noexcept {
  if (d_mat == nullptr) return;
  int prev = -1;
  bool switched = false;
  if (device_id >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != device_id) {
    if (cudaSetDevice(device_id) == cudaSuccess) {
      switched = true;
    }
  }
  (void)cudaFree(d_mat);
  if (switched && prev >= 0) {
    (void)cudaSetDevice(prev);
  }
}

void FitNonNegativeRidgeCUDA(const double* X,
                             const double* y,
                             const double* sample_weight,
                             int64_t n_rows,
                             int n_models,
                             double alpha,
                             bool fit_intercept,
                             bool simplex,
                             int max_iter,
                             double tol,
                             int device_id,
                             double* out_weights,
                             double* out_intercept) {
  static const char* kName = "FLC_FitNonNegativeRidgeCUDA";
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0) Log::Fatal("%s: n_rows (%" PRId64 ") must be > 0", kName, n_rows);
  if (n_models <= 0) Log::Fatal("%s: n_models (%d) must be > 0", kName, n_models);
  if (!std::isfinite(alpha) || alpha < 0.0) Log::Fatal("%s: alpha (%g) must be finite and >= 0", kName, alpha);
  if (max_iter <= 0) max_iter = 2000;
  if (!(tol > 0.0)) tol = 1e-10;

  const int dev = ResolveEnsembleCudaDevice(kName, device_id, {{X, "X"}, {y, "y"}, {sample_weight, "sample_weight"}});
  ScopedCudaDevice dev_guard(dev);
  CheckCUDADeviceSupportsThisBuild(dev);

  DeviceInputView<double> d_X, d_y, d_sw;
  d_X.Bind(kName, X, static_cast<size_t>(n_rows) * static_cast<size_t>(n_models), "X");
  d_y.Bind(kName, y, static_cast<size_t>(n_rows), "y");
  d_sw.Bind(kName, sample_weight, static_cast<size_t>(n_rows), "sample_weight");

  const ValidationStatsDev stats = RunValidationGPU(
      kName, d_X.ptr, d_y.ptr, d_sw.ptr, nullptr, n_rows, static_cast<int64_t>(n_models),
      /*check_x=*/true, /*check_soft=*/false, 0, nullptr);
  FitNonNegativeRidgeOnDevice(
      d_X.ptr, d_y.ptr, d_sw.ptr, n_rows, n_models, stats.sum_w, alpha, fit_intercept, simplex,
      max_iter, tol, out_weights, out_intercept);
}

void FitNonNegativeLogisticCUDA(const double* X,
                                const double* y,
                                const double* sample_weight,
                                int64_t n_rows,
                                int n_models,
                                double alpha,
                                bool fit_intercept,
                                bool simplex,
                                int max_iter,
                                double tol,
                                int device_id,
                                double* out_weights,
                                double* out_intercept,
                                bool soft_labels) {
  static const char* kName = "FLC_FitNonNegativeLogisticCUDA";
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0) Log::Fatal("%s: n_rows (%" PRId64 ") must be > 0", kName, n_rows);
  if (n_models <= 0) Log::Fatal("%s: n_models (%d) must be > 0", kName, n_models);
  if (!std::isfinite(alpha) || alpha < 0.0) Log::Fatal("%s: alpha (%g) must be finite and >= 0", kName, alpha);
  if (max_iter <= 0) max_iter = 500;
  if (!(tol > 0.0)) tol = 1e-8;

  const int dev = ResolveEnsembleCudaDevice(kName, device_id, {{X, "X"}, {y, "y"}, {sample_weight, "sample_weight"}});
  ScopedCudaDevice dev_guard(dev);
  CheckCUDADeviceSupportsThisBuild(dev);

  DeviceInputView<double> d_X, d_y, d_sw;
  d_X.Bind(kName, X, static_cast<size_t>(n_rows) * static_cast<size_t>(n_models), "X");
  d_y.Bind(kName, y, static_cast<size_t>(n_rows), "y");
  d_sw.Bind(kName, sample_weight, static_cast<size_t>(n_rows), "sample_weight");

  const ValidationStatsDev stats = RunValidationGPU(
      kName, d_X.ptr, d_y.ptr, d_sw.ptr, nullptr, n_rows, static_cast<int64_t>(n_models),
      /*check_x=*/true, soft_labels, 0, nullptr);
  FitNonNegativeLogisticCoreCUDA(
      d_X.ptr, d_y.ptr, d_sw.ptr, nullptr, n_rows, n_rows, -1, stats.sum_w, n_models, alpha,
      fit_intercept, simplex, max_iter, tol, nullptr, 0.0, out_weights, out_intercept, soft_labels);
}

void FitCaruanaGreedyCUDA(const double* X,
                          const double* y,
                          const double* sample_weight,
                          int64_t n_rows,
                          int n_models,
                          int metric_kind,
                          int max_steps,
                          int init_top_k,
                          int device_id,
                          double* out_weights,
                          double* out_best_loss,
                          bool allow_large_n_approx,
                          bool soft_labels) {
  static const char* kName = "FLC_FitCaruanaGreedyCUDA";
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0) Log::Fatal("%s: n_rows (%" PRId64 ") must be > 0", kName, n_rows);
  if (n_models <= 0) Log::Fatal("%s: n_models (%d) must be > 0", kName, n_models);
  if (metric_kind < 0 || metric_kind > 3) {
    Log::Fatal("%s: invalid metric_kind %d (expected 0=MSE, 1=Logloss, 2=NegROCAUC, 3=NegPRAUC)", kName, metric_kind);
  }
  if (max_steps <= 0) max_steps = 50;
  if (init_top_k < 0) init_top_k = 0;
  if (init_top_k > n_models) init_top_k = n_models;

  const int dev = ResolveEnsembleCudaDevice(kName, device_id, {{X, "X"}, {y, "y"}, {sample_weight, "sample_weight"}});
  ScopedCudaDevice dev_guard(dev);
  CheckCUDADeviceSupportsThisBuild(dev);

  DeviceInputView<double> d_X, d_y, d_sw;
  d_X.Bind(kName, X, static_cast<size_t>(n_rows) * static_cast<size_t>(n_models), "X");
  d_y.Bind(kName, y, static_cast<size_t>(n_rows), "y");
  d_sw.Bind(kName, sample_weight, static_cast<size_t>(n_rows), "sample_weight");

  const ValidationStatsDev stats = RunValidationGPU(
      kName, d_X.ptr, d_y.ptr, d_sw.ptr, nullptr, n_rows, static_cast<int64_t>(n_models),
      /*check_x=*/true, soft_labels, 0, nullptr);
  FitCaruanaGreedyOnDevice(
      d_X.ptr, d_y.ptr, d_sw.ptr, n_rows, n_models, stats.sum_w, metric_kind,
      max_steps, init_top_k, out_weights, out_best_loss, allow_large_n_approx, soft_labels);
}

void SelectEnsembleWeightsCVCUDA(const double* X,
                                 const double* y,
                                 const double* sample_weight,
                                 const uint8_t* fold_ids,
                                 int64_t n_rows,
                                 int n_models,
                                 int solver_kind,
                                 int eval_space,
                                 const double* alphas,
                                 int num_alphas,
                                 bool fit_intercept,
                                 int max_iter,
                                 double tol,
                                 int device_id,
                                 double* out_weights,
                                 double* out_intercept,
                                 double* out_best_alpha,
                                 double* out_cv_loss,
                                 bool soft_labels) {
  static const char* kName = "FLC_SelectEnsembleWeightsCVCUDA";
  CHECK_NOTNULL(X);
  CHECK_NOTNULL(y);
  CHECK_NOTNULL(alphas);
  CHECK_NOTNULL(out_weights);
  if (n_rows <= 0 || n_models <= 0 || num_alphas <= 0) {
    Log::Fatal("%s: n_rows (%" PRId64 "), n_models (%d), num_alphas (%d) must be > 0",
               kName, n_rows, n_models, num_alphas);
  }
  if (solver_kind < 0 || solver_kind > 3) Log::Fatal("%s: invalid solver_kind %d", kName, solver_kind);
  if (eval_space < 0 || eval_space > 2) Log::Fatal("%s: invalid eval_space %d", kName, eval_space);
  for (int ai = 0; ai < num_alphas; ++ai) {
    if (!std::isfinite(alphas[ai]) || alphas[ai] < 0.0) {
      Log::Fatal("%s: alphas[%d] (%g) must be finite and >= 0", kName, ai, alphas[ai]);
    }
  }

  const int dev = ResolveEnsembleCudaDevice(
      kName, device_id, {{X, "X"}, {y, "y"}, {sample_weight, "sample_weight"}, {fold_ids, "fold_ids"}});
  ScopedCudaDevice dev_guard(dev);
  CheckCUDADeviceSupportsThisBuild(dev);

  DeviceInputView<double> d_X, d_y, d_sw;
  DeviceInputView<uint8_t> d_fids;
  d_X.Bind(kName, X, static_cast<size_t>(n_rows) * static_cast<size_t>(n_models), "X");
  d_y.Bind(kName, y, static_cast<size_t>(n_rows), "y");
  d_sw.Bind(kName, sample_weight, static_cast<size_t>(n_rows), "sample_weight");
  d_fids.Bind(kName, fold_ids, static_cast<size_t>(n_rows), "fold_ids");

  const ValidationStatsDev stats = RunValidationGPU(
      kName, d_X.ptr, d_y.ptr, d_sw.ptr, d_fids.ptr, n_rows, static_cast<int64_t>(n_models),
      /*check_x=*/true, soft_labels, 0, nullptr);
  SelectEnsembleWeightsCVOnDevice(
      d_X.ptr, d_y.ptr, d_sw.ptr, d_fids.ptr, stats, n_rows, n_models, solver_kind, eval_space,
      alphas, num_alphas, fit_intercept, max_iter, tol, out_weights, out_intercept, out_best_alpha,
      out_cv_loss, soft_labels);
}

pearson_selector::Selection SelectPearsonCUDA(const double* X,
                                              const double* y,
                                              const double* sample_weight,
                                              const uint8_t* fold_ids,
                                              int64_t n_rows,
                                              int n_models,
                                              pearson_selector::Method method,
                                              int top_k,
                                              std::vector<double> shrinkages,
                                              bool fit_intercept,
                                              int device_id) {
  static const char* kName = "FLC_EnsembleSelectPearsonCUDA";
  if (n_rows <= 0 || n_models <= 0) {
    Log::Fatal("%s: n_rows (%" PRId64 ") and n_models (%d) must be > 0", kName, n_rows, n_models);
  }
  if (method == pearson_selector::Method::kTopK && top_k < 1) {
    Log::Fatal("%s: top_k must be positive, got %d", kName, top_k);
  }
  if (method != pearson_selector::Method::kBlend && !shrinkages.empty()) {
    Log::Fatal("%s: shrinkage applies to the blend only", kName);
  }
  if (shrinkages.empty()) shrinkages.push_back(0.0);
  for (const double s : shrinkages) {
    if (!(s >= 0.0 && s <= 1.0)) Log::Fatal("%s: shrinkage must lie in [0, 1], got %g", kName, s);
  }

  const int dev = ResolveEnsembleCudaDevice(
      kName, device_id, {{X, "X"}, {y, "y"}, {sample_weight, "sample_weight"}, {fold_ids, "fold_ids"}});
  ScopedCudaDevice dev_guard(dev);
  CheckCUDADeviceSupportsThisBuild(dev);

  const size_t num_models = static_cast<size_t>(n_models);
  const size_t size = num_models + 1;
  DeviceInputView<double> d_X, d_y, d_sw;
  DeviceInputView<uint8_t> d_fids;
  d_X.Bind(kName, X, static_cast<size_t>(n_rows) * num_models, "X");
  d_y.Bind(kName, y, static_cast<size_t>(n_rows), "y");
  d_sw.Bind(kName, sample_weight, static_cast<size_t>(n_rows), "sample_weight");
  d_fids.Bind(kName, fold_ids, static_cast<size_t>(n_rows), "fold_ids");

  const ValidationStatsDev stats = RunValidationGPU(
      kName, d_X.ptr, d_y.ptr, d_sw.ptr, d_fids.ptr, n_rows, static_cast<int64_t>(num_models),
      /*check_x=*/true, /*check_soft=*/false, 0, nullptr, nullptr, /*allow_weight_sum_overflow=*/true);

  // Discover positive-weight folds in order.
  int fold_slot[256];
  std::fill(fold_slot, fold_slot + 256, 0);
  std::vector<int64_t> fold_first_row;
  if (fold_ids != nullptr) {
    for (int f = 0; f < 256; ++f) {
      if (stats.seen_folds[f] != 0u && stats.fold_weight[f] > 0.0 && stats.fold_first_row[f] != ULLONG_MAX) {
        fold_slot[f] = static_cast<int>(fold_first_row.size());
        fold_first_row.push_back(static_cast<int64_t>(stats.fold_first_row[f]));
      }
    }
  } else {
    fold_first_row.push_back(static_cast<int64_t>(stats.fold_first_row[0]));
  }
  const size_t F = fold_first_row.size();
  const bool pairs = method == pearson_selector::Method::kBlend ||
                     (method == pearson_selector::Method::kTopK && top_k > 1);

  // Pass 1: per-column [lowest, highest] for X, y, and weight.
  constexpr double kInf = std::numeric_limits<double>::infinity();
  std::vector<double> lowest(size + 1, kInf), highest(size + 1, -kInf);
  ScopedDeviceBuf d_lo, d_hi;
  d_lo.Allocate((size + 1) * sizeof(double));
  d_hi.Allocate((size + 1) * sizeof(double));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_lo.ptr, lowest.data(), lowest.size() * sizeof(double), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_hi.ptr, highest.data(), highest.size() * sizeof(double), cudaMemcpyHostToDevice));

  const unsigned int rgrid = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
  PearsonMinMaxKernel<<<rgrid, kBlockThreads>>>(
      d_X.ptr, d_y.ptr, d_sw.ptr, n_rows, n_models, d_lo.As<double>(), d_hi.As<double>());
  const unsigned int ct = static_cast<unsigned int>((num_models + 31) / 32);
  const unsigned int rb = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + 7) / 8, std::max<int64_t>(1, 512 / std::max<unsigned int>(1u, ct))));
  PearsonColMinMaxTiledKernel<<<dim3(rb, ct), kBlockThreads>>>(
      d_X.ptr, d_sw.ptr, n_rows, n_models, d_lo.As<double>(), d_hi.As<double>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  CUDASUCCESS_OR_FATAL(cudaMemcpy(lowest.data(), d_lo.ptr, lowest.size() * sizeof(double), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(highest.data(), d_hi.ptr, highest.size() * sizeof(double), cudaMemcpyDeviceToHost));

  pearson_selector::FoldMoments fm;
  fm.shift.assign(size, 0.0);
  fm.scale.assign(size, 1.0);
  for (size_t j = 0; j < size; ++j) {
    fm.shift[j] = pooled_pearson::ExactShift(lowest[j], highest[j]);
    fm.scale[j] = pooled_pearson::UnitScale(
        std::max(std::fabs(lowest[j] - fm.shift[j]), std::fabs(highest[j] - fm.shift[j])));
  }
  const double weight_scale = pooled_pearson::UnitScale(highest[size]);
  if (!(lowest[size] * weight_scale > 0.0)) {
    Log::Fatal("%s: the weights %g and %g are too far apart", kName, lowest[size], highest[size]);
  }

  ScopedDeviceBuf d_shift, d_scale, d_fslot, d_ffirst, d_ref_fs, d_sum_fs, d_wf;
  d_shift.Allocate(size * sizeof(double));
  d_scale.Allocate(size * sizeof(double));
  d_fslot.Allocate(256 * sizeof(int));
  d_ffirst.Allocate(F * sizeof(int64_t));
  d_ref_fs.Allocate(F * size * sizeof(double));
  d_sum_fs.Allocate(F * size * sizeof(double));
  d_wf.Allocate(F * sizeof(double));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_shift.ptr, fm.shift.data(), size * sizeof(double), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_scale.ptr, fm.scale.data(), size * sizeof(double), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_fslot.ptr, fold_slot, 256 * sizeof(int), cudaMemcpyHostToDevice));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_ffirst.ptr, fold_first_row.data(), F * sizeof(int64_t), cudaMemcpyHostToDevice));

  const int fs_cnt = static_cast<int>(F * size);
  GatherPearsonFoldFirstValsKernel<<<(fs_cnt + 255) / 256, 256>>>(
      d_X.ptr, d_y.ptr, n_models, d_shift.As<double>(), d_scale.As<double>(),
      d_ffirst.As<int64_t>(), static_cast<int>(F), d_ref_fs.As<double>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  // Pass 2: per-fold means relative to first positive-weight row of each fold.
  CUDASUCCESS_OR_FATAL(cudaMemset(d_sum_fs.ptr, 0, F * size * sizeof(double)));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_wf.ptr, 0, F * sizeof(double)));
  const unsigned int s_ct = static_cast<unsigned int>((size + 31) / 32);
  const unsigned int s_rb = static_cast<unsigned int>(
      std::min<int64_t>((n_rows + 7) / 8, std::max<int64_t>(1, 512 / std::max<unsigned int>(1u, s_ct))));
  PearsonFoldMeansKernel<<<dim3(s_rb, s_ct), kBlockThreads>>>(
      d_X.ptr, d_y.ptr, d_sw.ptr, d_fids.ptr, d_fslot.As<int>(), n_rows, n_models, static_cast<int>(F),
      d_shift.As<double>(), d_scale.As<double>(), weight_scale, d_ref_fs.As<double>(),
      d_sum_fs.As<double>(), d_wf.As<double>());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  std::vector<double> h_ref(F * size), h_sum(F * size), h_wf(F);
  CUDASUCCESS_OR_FATAL(cudaMemcpy(h_ref.data(), d_ref_fs.ptr, h_ref.size() * sizeof(double), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(h_sum.data(), d_sum_fs.ptr, h_sum.size() * sizeof(double), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(h_wf.data(), d_wf.ptr, h_wf.size() * sizeof(double), cudaMemcpyDeviceToHost));

  fm.folds.assign(F, pearson_selector::Moments(size, pairs));
  std::vector<double> h_mean(F * size, 0.0);
  for (size_t f = 0; f < F; ++f) {
    fm.folds[f].weight = h_wf[f];
    for (size_t j = 0; j < size; ++j) {
      const double m = h_ref[f * size + j] + h_sum[f * size + j] / h_wf[f];
      fm.folds[f].mean[j] = m;
      h_mean[f * size + j] = m;
    }
  }
  CUDASUCCESS_OR_FATAL(cudaMemcpy(d_ref_fs.ptr, h_mean.data(), h_mean.size() * sizeof(double), cudaMemcpyHostToDevice));

  // Pass 3: per-fold centered cross products & residual mean shift.
  const size_t cross_per_fold = pairs ? (size * size) : (2 * size);
  ScopedDeviceBuf d_cross;
  d_cross.Allocate(F * cross_per_fold * sizeof(double));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_cross.ptr, 0, F * cross_per_fold * sizeof(double)));
  CUDASUCCESS_OR_FATAL(cudaMemset(d_sum_fs.ptr, 0, F * size * sizeof(double)));
  if (pairs) {
    const unsigned int tiles = static_cast<unsigned int>((size + 15) / 16);
    const unsigned int r_blocks = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + 1023) / 1024, std::max<int64_t>(1, 128 / std::max<unsigned int>(1u, tiles))));
    PearsonFoldCrossPairsSYRKKernel<<<dim3(r_blocks, tiles, tiles), dim3(16, 16)>>>(
        d_X.ptr, d_y.ptr, d_sw.ptr, d_fids.ptr, d_fslot.As<int>(), n_rows, n_models, static_cast<int>(F),
        d_shift.As<double>(), d_scale.As<double>(), weight_scale, d_ref_fs.As<double>(),
        d_cross.As<double>(), d_sum_fs.As<double>());
  } else {
    PearsonFoldCrossNoPairsKernel<<<dim3(s_rb, s_ct), kBlockThreads>>>(
        d_X.ptr, d_y.ptr, d_sw.ptr, d_fids.ptr, d_fslot.As<int>(), n_rows, n_models, static_cast<int>(F),
        d_shift.As<double>(), d_scale.As<double>(), weight_scale, d_ref_fs.As<double>(),
        d_cross.As<double>(), d_sum_fs.As<double>());
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());

  std::vector<double> h_cross(F * cross_per_fold), h_res(F * size);
  CUDASUCCESS_OR_FATAL(cudaMemcpy(h_cross.data(), d_cross.ptr, h_cross.size() * sizeof(double), cudaMemcpyDeviceToHost));
  CUDASUCCESS_OR_FATAL(cudaMemcpy(h_res.data(), d_sum_fs.ptr, h_res.size() * sizeof(double), cudaMemcpyDeviceToHost));

  for (size_t f = 0; f < F; ++f) {
    auto& fold = fm.folds[f];
    std::copy_n(h_cross.data() + f * cross_per_fold, cross_per_fold, fold.cross.data());
    fold.ForEachPair([&](size_t a, size_t b) {
      const double cval = pooled_pearson::CenteredSum(fold.weight, h_res[f * size + a], h_res[f * size + b], fold.At(a, b));
      fold.At(a, b) = (a == b) ? std::max(0.0, cval) : cval;
    });
    for (size_t j = 0; j < size; ++j) {
      fold.mean[j] += h_res[f * size + j] / fold.weight;
    }
  }

  return pearson_selector::SelectFromFoldMoments(fm, num_models, method, top_k, std::move(shrinkages), fit_intercept);
}

void EnsembleSelectCoreCUDA(const double* oof_raw,
                            const double* y,
                            const double* sample_weight,
                            const uint8_t* fold_ids,
                            int64_t n_rows,
                            int n_families,
                            bool is_binary,
                            double sigmoid,
                            int method_kind,
                            const double* alphas,
                            int num_alphas,
                            int top_k,
                            int caruana_steps,
                            bool fit_intercept,
                            int threshold_metric,
                            double threshold_beta,
                            bool soft_labels,
                            bool regression_guard,
                            bool allow_non_finite,
                            int device_id,
                            double* out_weights,
                            double* out_intercept,
                            double* out_best_alpha,
                            double* out_oof_loss,
                            int* out_pred_space,
                            double* out_threshold_stats) {
  static const char* kName = "FLC_EnsembleSelectAndMergeCUDA";
  const double sig_scale = (is_binary && std::isfinite(sigmoid) && sigmoid > 0.0) ? sigmoid : 1.0;
  const size_t M = static_cast<size_t>(n_families);

  const int dev = ResolveEnsembleCudaDevice(
      kName, device_id, {{oof_raw, "oof_raw"}, {y, "y"}, {sample_weight, "sample_weight"}, {fold_ids, "fold_ids"}});
  ScopedCudaDevice dev_guard(dev);
  CheckCUDADeviceSupportsThisBuild(dev);

  DeviceInputView<double> d_oof, d_y, d_sw;
  DeviceInputView<uint8_t> d_fids;
  d_oof.Bind(kName, oof_raw, static_cast<size_t>(n_rows) * M, "oof_raw");
  d_y.Bind(kName, y, static_cast<size_t>(n_rows), "y");
  d_sw.Bind(kName, sample_weight, static_cast<size_t>(n_rows), "sample_weight");
  d_fids.Bind(kName, fold_ids, static_cast<size_t>(n_rows), "fold_ids");

  const bool tolerant = allow_non_finite &&
                        (method_kind <= 3 || method_kind == 7 || method_kind == 8 || method_kind == 16);
  const ValidationStatsDev stats = RunValidationGPU(
      kName, d_oof.ptr, d_y.ptr, d_sw.ptr, d_fids.ptr, n_rows, static_cast<int64_t>(M),
      /*check_x=*/!tolerant, soft_labels, 0, nullptr);

  // Sigmoid scaling on GPU when binary && sig_scale != 1.0 && method_kind != 16.
  ScopedDeviceBuf d_scaled_buf;
  const double* d_X_raw = d_oof.ptr;
  if (is_binary && sig_scale != 1.0 && method_kind != 16) {
    const int64_t total = n_rows * static_cast<int64_t>(M);
    d_scaled_buf.Allocate(static_cast<size_t>(total) * sizeof(double));
    const unsigned int sg = static_cast<unsigned int>(
        std::min<int64_t>((total + kBlockThreads - 1) / kBlockThreads, 4096LL));
    ScaleMatrixKernel<<<sg, kBlockThreads>>>(d_oof.ptr, total, sig_scale, d_scaled_buf.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    d_X_raw = d_scaled_buf.As<double>();
  }

  // Native regression OOF extrapolation guard on GPU.
  std::vector<int> active_cols;
  ScopedDeviceBuf d_X_active;
  const double* d_X_sel = d_X_raw;
  int n_sel = n_families;
  if (regression_guard && !is_binary && M >= 2 && method_kind != 1) {
    ScopedDeviceBuf d_ymm, d_has_pos;
    d_ymm.Allocate(2 * sizeof(double));
    d_has_pos.Allocate(sizeof(int));
    double h_init_mm[2] = {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_ymm.ptr, h_init_mm, sizeof(h_init_mm), cudaMemcpyHostToDevice));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_has_pos.ptr, 0, sizeof(int)));
    const unsigned int rg = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
    PositiveWeightYMinMaxKernel<<<rg, kBlockThreads>>>(
        d_y.ptr, d_sw.ptr, n_rows, d_ymm.As<double>(), d_has_pos.As<int>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    double h_mm[2] = {0.0, 0.0};
    int has_pos = 0;
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_mm, d_ymm.ptr, sizeof(h_mm), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(&has_pos, d_has_pos.ptr, sizeof(int), cudaMemcpyDeviceToHost));
    const double y_span = (has_pos != 0) ? (h_mm[1] - h_mm[0]) : 0.0;
    if (y_span > 0.0) {
      const double safe_lo = h_mm[0] - 1.5 * y_span;
      const double safe_hi = h_mm[1] + 1.5 * y_span;
      std::vector<int> h_safe(M, 1);
      ScopedDeviceBuf d_safe;
      d_safe.Allocate(M * sizeof(int));
      CUDASUCCESS_OR_FATAL(cudaMemcpy(d_safe.ptr, h_safe.data(), M * sizeof(int), cudaMemcpyHostToDevice));
      const unsigned int ct = static_cast<unsigned int>((M + 31) / 32);
      const unsigned int rb = static_cast<unsigned int>(
          std::min<int64_t>((n_rows + 7) / 8, std::max<int64_t>(1, 512 / std::max<unsigned int>(1u, ct))));
      RegressionGuardCheckKernel<<<dim3(rb, ct), kBlockThreads>>>(
          d_X_raw, d_sw.ptr, n_rows, n_families, safe_lo, safe_hi, d_safe.As<int>());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      CUDASUCCESS_OR_FATAL(cudaMemcpy(h_safe.data(), d_safe.ptr, M * sizeof(int), cudaMemcpyDeviceToHost));
      for (size_t j = 0; j < M; ++j) {
        if (h_safe[j] != 0) active_cols.push_back(static_cast<int>(j));
      }
      if (!active_cols.empty() && active_cols.size() < M) {
        const size_t M_s = active_cols.size();
        d_X_active.Allocate(static_cast<size_t>(n_rows) * M_s * sizeof(double));
        ScopedDeviceBuf d_acols;
        d_acols.Allocate(M_s * sizeof(int));
        CUDASUCCESS_OR_FATAL(cudaMemcpy(d_acols.ptr, active_cols.data(), M_s * sizeof(int), cudaMemcpyHostToDevice));
        const int64_t total_s = n_rows * static_cast<int64_t>(M_s);
        const unsigned int gg = static_cast<unsigned int>(
            std::min<int64_t>((total_s + kBlockThreads - 1) / kBlockThreads, 4096LL));
        GatherColsKernel<<<gg, kBlockThreads>>>(
            d_X_raw, n_rows, static_cast<int64_t>(M), d_acols.As<int>(), static_cast<int64_t>(M_s),
            d_X_active.As<double>());
        CUDASUCCESS_OR_FATAL(cudaGetLastError());
        d_X_sel = d_X_active.As<double>();
        n_sel = static_cast<int>(M_s);
      } else {
        active_cols.clear();
      }
    }
  }

  const size_t Ms = static_cast<size_t>(n_sel);
  std::vector<double> w_sel(Ms, 0.0);
  double intercept = 0.0;
  double best_alpha = std::numeric_limits<double>::quiet_NaN();
  int pred_space = 0;

  auto compute_single_losses_gpu = [&]() -> std::vector<double> {
    ScopedDeviceBuf d_sl, d_sw_col;
    d_sl.Allocate(Ms * sizeof(double));
    d_sw_col.Allocate(Ms * sizeof(double));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_sl.ptr, 0, Ms * sizeof(double)));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_sw_col.ptr, 0, Ms * sizeof(double)));
    const unsigned int ct = static_cast<unsigned int>((Ms + 31) / 32);
    const unsigned int rb = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + 7) / 8, std::max<int64_t>(1, 512 / std::max<unsigned int>(1u, ct))));
    SingleColLossKernel<<<dim3(rb, ct), kBlockThreads>>>(
        d_X_sel, d_y.ptr, d_sw.ptr, n_rows, n_sel, is_binary ? 1 : 0, soft_labels ? 1 : 0,
        d_sl.As<double>(), d_sw_col.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    std::vector<double> sl(Ms), swc(Ms);
    CUDASUCCESS_OR_FATAL(cudaMemcpy(sl.data(), d_sl.ptr, Ms * sizeof(double), cudaMemcpyDeviceToHost));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(swc.data(), d_sw_col.ptr, Ms * sizeof(double), cudaMemcpyDeviceToHost));
    for (size_t j = 0; j < Ms; ++j) {
      const double mean_l = (swc[j] > 0.0) ? (sl[j] / swc[j]) : 0.0;
      sl[j] = is_binary ? mean_l : std::sqrt(mean_l);
    }
    return sl;
  };

  static const double kDefaultRidgeAlphas[] = {0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0};
  static const double kDefaultLogisticAlphas[] = {0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0};

  if (method_kind == 0) {
    const auto sl = compute_single_losses_gpu();
    const bool any_nan = std::any_of(sl.begin(), sl.end(), [](double v) { return std::isnan(v); });
    if (any_nan) {
      Log::Fatal("%s: cannot pick the best family, a loss is not finite", kName);
    }
    const size_t best_j = static_cast<size_t>(std::min_element(sl.begin(), sl.end()) - sl.begin());
    if (!std::isfinite(sl[best_j])) Log::Fatal("%s: cannot pick the best family, a loss is not finite", kName);
    w_sel[best_j] = 1.0;
  } else if (method_kind == 1) {
    std::fill(w_sel.begin(), w_sel.end(), 1.0 / static_cast<double>(Ms));
  } else if (method_kind == 2) {
    std::fill(w_sel.begin(), w_sel.end(), 1.0 / static_cast<double>(Ms));
    pred_space = 1;
  } else if (method_kind == 3) {
    const auto sl = compute_single_losses_gpu();
    const int k_use = std::max(1, std::min(top_k > 0 ? top_k : 5, n_sel));
    std::vector<size_t> order(Ms);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&sl](size_t a, size_t b) {
      return std::isnan(sl[b]) ? !std::isnan(sl[a]) : sl[a] < sl[b];
    });
    for (int t = 0; t < k_use; ++t) {
      if (k_use < n_sel && !std::isfinite(sl[order[static_cast<size_t>(t)]])) {
        Log::Fatal("%s: cannot pick the top %d families, too few have a finite loss", kName, k_use);
      }
      w_sel[order[static_cast<size_t>(t)]] = 1.0 / static_cast<double>(k_use);
    }
  } else if (method_kind >= 4 && method_kind <= 6) {
    const int c_metric = (method_kind == 5) ? 2 : ((method_kind == 6) ? 3 : (is_binary ? 1 : 0));
    double best_c = 0.0;
    FitCaruanaGreedyOnDevice(
        d_X_sel, d_y.ptr, d_sw.ptr, n_rows, n_sel, stats.sum_w, c_metric,
        caruana_steps > 0 ? caruana_steps : 50, /*init_top_k=*/0,
        w_sel.data(), &best_c, /*allow_large_n_approx=*/false, soft_labels);
  } else if (method_kind == 7 || method_kind == 8) {
    const bool simplex = (method_kind == 8);
    const double* a_ptr = (alphas != nullptr && num_alphas > 0) ? alphas : kDefaultRidgeAlphas;
    const int a_cnt = (alphas != nullptr && num_alphas > 0) ? num_alphas : 8;
    const bool use_intercept = fit_intercept && !(is_binary && simplex);
    ScopedDeviceBuf d_X_prob, d_y_bin;
    const double* d_X_fit = d_X_sel;
    const double* d_y_fit = d_y.ptr;
    int eval_space = 0;
    if (is_binary) {
      pred_space = 1;
      eval_space = 1;
      const int64_t total_s = n_rows * static_cast<int64_t>(Ms);
      d_X_prob.Allocate(static_cast<size_t>(total_s) * sizeof(double));
      d_y_bin.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
      const unsigned int pg = static_cast<unsigned int>(
          std::min<int64_t>((total_s + kBlockThreads - 1) / kBlockThreads, 4096LL));
      SigmoidMatrixAndBinYKernel<<<pg, kBlockThreads>>>(
          d_X_sel, d_y.ptr, n_rows, static_cast<int64_t>(Ms), soft_labels ? 1 : 0,
          d_X_prob.As<double>(), d_y_bin.As<double>());
      CUDASUCCESS_OR_FATAL(cudaGetLastError());
      d_X_fit = d_X_prob.As<double>();
      d_y_fit = d_y_bin.As<double>();
    }
    if (tolerant) {
      // Validate actual fitting matrix finiteness (both regression and binary) just like CPU SelectEnsembleWeightsCV.
      (void)RunValidationGPU(kName, d_X_fit, d_y_fit, d_sw.ptr, nullptr, n_rows, static_cast<int64_t>(Ms),
                             /*check_x=*/true, false, 0, nullptr);
    }
    double cv_loss = 0.0;
    SelectEnsembleWeightsCVOnDevice(
        d_X_fit, d_y_fit, d_sw.ptr, d_fids.ptr, stats, n_rows, n_sel,
        simplex ? 1 : 0, eval_space, a_ptr, a_cnt, use_intercept,
        /*max_iter=*/2000, /*tol=*/1e-10, w_sel.data(), &intercept, &best_alpha, &cv_loss, soft_labels);
  } else if (method_kind == 9 || method_kind == 10) {
    const bool simplex = (method_kind == 10);
    const double* a_ptr = (alphas != nullptr && num_alphas > 0) ? alphas : kDefaultLogisticAlphas;
    const int a_cnt = (alphas != nullptr && num_alphas > 0) ? num_alphas : 7;
    double cv_loss = 0.0;
    SelectEnsembleWeightsCVOnDevice(
        d_X_sel, d_y.ptr, d_sw.ptr, d_fids.ptr, stats, n_rows, n_sel,
        simplex ? 3 : 2, /*eval_space=*/2, a_ptr, a_cnt, fit_intercept,
        /*max_iter=*/500, /*tol=*/1e-8, w_sel.data(), &intercept, &best_alpha, &cv_loss, soft_labels);
  } else if (method_kind == 11 || method_kind == 12) {
    const int c_metric = (method_kind == 11) ? 3 : 2;
    double best_c = 0.0;
    FitCaruanaGreedyOnDevice(
        d_X_sel, d_y.ptr, d_sw.ptr, n_rows, n_sel, stats.sum_w, c_metric,
        caruana_steps > 0 ? caruana_steps : 50, /*init_top_k=*/0,
        w_sel.data(), &best_c, /*allow_large_n_approx=*/false, false);
    ScopedDeviceBuf d_w_sel, d_z_raw;
    d_w_sel.Allocate(Ms * sizeof(double));
    d_z_raw.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w_sel.ptr, w_sel.data(), Ms * sizeof(double), cudaMemcpyHostToDevice));
    const unsigned int rg = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
    LinearCombineKernel<<<rg, kBlockThreads>>>(
        d_X_sel, n_rows, n_sel, d_w_sel.As<double>(), 0.0, d_z_raw.As<double>());
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    double platt_scale = 1.0, platt_bias = 0.0;
    FitPlattCalibrationOnDevice(d_z_raw.As<double>(), d_y.ptr, d_sw.ptr, n_rows, &platt_scale, &platt_bias, fit_intercept);
    for (size_t j = 0; j < Ms; ++j) w_sel[j] *= platt_scale;
    intercept = fit_intercept ? platt_bias : 0.0;
  } else if (method_kind == 16) {
    std::fill(w_sel.begin(), w_sel.end(), 1.0 / static_cast<double>(Ms));
    pred_space = 2;
  } else {
    const int blend_mode = method_kind - 13;
    const double* a_ptr = (alphas != nullptr && num_alphas > 0) ? alphas : kDefaultLogisticAlphas;
    const int a_cnt = (alphas != nullptr && num_alphas > 0) ? num_alphas : 7;
    SelectBinaryRankBlendCVOnDevice(
        d_X_sel, d_y.ptr, d_sw.ptr, d_fids.ptr, stats, n_rows, n_sel, blend_mode,
        a_ptr, a_cnt, caruana_steps, fit_intercept, w_sel.data(), &intercept, &best_alpha);
  }

  std::vector<double> w(M, 0.0);
  if (active_cols.empty()) {
    w = std::move(w_sel);
  } else {
    for (size_t k = 0; k < active_cols.size(); ++k) w[static_cast<size_t>(active_cols[k])] = w_sel[k];
  }

  // Evaluate combined OOF loss + optional binary threshold on GPU.
  const bool need_probs = is_binary && (pred_space != 2) && (threshold_metric >= 0 && out_threshold_stats != nullptr);
  double oof_metric = 0.0;
  RankingScratchCUDA rank_sc;
  if (pred_space == 2) {
    ScopedDeviceBuf d_rank_scores;
    d_rank_scores.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
    ComputeUniformRankMeanOnDevice(d_X_raw, n_rows, n_families, d_rank_scores.As<double>());
    oof_metric = ComputeRankingMetricOnDevice(d_rank_scores.As<double>(), d_y.ptr, d_sw.ptr, n_rows, 2, &rank_sc);
    if (out_threshold_stats != nullptr) {
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      for (int t = 0; t < 4; ++t) out_threshold_stats[t] = qnan;
    }
  } else {
    ScopedDeviceBuf d_w, d_probs, d_lw, d_nf;
    d_w.Allocate(M * sizeof(double));
    CUDASUCCESS_OR_FATAL(cudaMemcpy(d_w.ptr, w.data(), M * sizeof(double), cudaMemcpyHostToDevice));
    if (need_probs) {
      d_probs.Allocate(static_cast<size_t>(n_rows) * sizeof(double));
      d_nf.Allocate(sizeof(int));
      CUDASUCCESS_OR_FATAL(cudaMemset(d_nf.ptr, 0, sizeof(int)));
    }
    d_lw.Allocate(2 * sizeof(double));
    CUDASUCCESS_OR_FATAL(cudaMemset(d_lw.ptr, 0, 2 * sizeof(double)));
    const unsigned int rg = static_cast<unsigned int>(
        std::min<int64_t>((n_rows + kBlockThreads - 1) / kBlockThreads, 1024LL));
    CombineAndEvalOOFLossKernel<<<rg, kBlockThreads>>>(
        d_X_raw, d_y.ptr, d_sw.ptr, n_rows, n_families, d_w.As<double>(), intercept,
        is_binary ? 1 : 0, pred_space, soft_labels ? 1 : 0,
        need_probs ? d_probs.As<double>() : nullptr, d_lw.As<double>(),
        need_probs ? d_nf.As<int>() : nullptr);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
    double h_lw[2] = {0.0, 0.0};
    CUDASUCCESS_OR_FATAL(cudaMemcpy(h_lw, d_lw.ptr, sizeof(h_lw), cudaMemcpyDeviceToHost));
    const double mean_oof = (h_lw[1] > 0.0) ? (h_lw[0] / h_lw[1]) : 0.0;
    oof_metric = is_binary ? mean_oof : std::sqrt(mean_oof);

    if (need_probs) {
      int nf = 0;
      CUDASUCCESS_OR_FATAL(cudaMemcpy(&nf, d_nf.ptr, sizeof(int), cudaMemcpyDeviceToHost));
      if (!tolerant || nf == 0) {
        OptimizeBinaryThresholdOnDevice(
            d_probs.As<double>(), d_y.ptr, d_sw.ptr, n_rows, threshold_metric, threshold_beta,
            &rank_sc, out_threshold_stats);
      } else {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        for (int t = 0; t < 4; ++t) out_threshold_stats[t] = qnan;
      }
    }
  }

  for (size_t j = 0; j < M; ++j) out_weights[j] = w[j];
  if (out_intercept != nullptr) *out_intercept = intercept;
  if (out_best_alpha != nullptr) *out_best_alpha = best_alpha;
  if (out_oof_loss != nullptr) *out_oof_loss = oof_metric;
  if (out_pred_space != nullptr) *out_pred_space = pred_space;
}

}  // namespace Falcata

#endif  // USE_CUDA
