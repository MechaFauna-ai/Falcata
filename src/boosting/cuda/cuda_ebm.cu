/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/ebm.h>
#include <Falcata/utils/log.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "../predict_device_router.hpp"

namespace Falcata {
namespace cuda_ebm {

namespace {

constexpr double kHessFloor = 1e-16;
constexpr double kMinDenom = 1e-30;
constexpr double kSplitGainRelEps = 1e-12;
constexpr double kValLossRelTol = 1e-12;

__device__ inline bool DevIsSignificantGain(double gain, double parent_obj, double child_obj,
                                            double rel_eps) {
  if (!isfinite(gain) || !(gain > 0.0)) return false;
  const double pa = fabs(parent_obj);
  const double ca = fabs(child_obj);
  const double scale = (pa > ca) ? pa : ca;
  return gain > rel_eps * scale;
}

__device__ inline bool DevIsValLossImproved(double val_loss, double best_val_loss) {
  if (!isfinite(val_loss)) return false;
  if (!isfinite(best_val_loss)) return true;
  const double tol = kValLossRelTol * fabs(best_val_loss);
  return val_loss < best_val_loss - tol;
}
constexpr int32_t kBlockThreads = 256;
constexpr int32_t kPersistThreads = 512;
constexpr int32_t kEarlyStopCheckInterval = 25;
constexpr int64_t kPersistMaxRows = 262144;
constexpr int32_t kPersistMaxLeaves = 64;
constexpr int32_t kMaxCudaGridY = 65535;
using dev_ull_t = unsigned long long;  // NOLINT(runtime/int)

#define EBM_CUDA_CHECK(call)                                                      \
  do {                                                                            \
    cudaError_t _err = (call);                                                    \
    if (_err != cudaSuccess) {                                                    \
      Log::Fatal("CUDA EBM error (%s:%d): %s", __FILE__, __LINE__,                \
                 cudaGetErrorString(_err));                                       \
    }                                                                             \
  } while (0)

class ScopedCudaDevice {
 public:
  explicit ScopedCudaDevice(int32_t target_device) : prev_device_(-1), switched_(false) {
    int count = 0;
    EBM_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) {
      Log::Fatal("CUDA EBM: no CUDA devices available.");
    }
    if (target_device < 0 || target_device >= count) {
      Log::Fatal("CUDA EBM: invalid gpu_device_id %d (device count = %d).",
                 target_device, count);
    }
    EBM_CUDA_CHECK(cudaGetDevice(&prev_device_));
    if (prev_device_ != target_device) {
      EBM_CUDA_CHECK(cudaSetDevice(target_device));
      switched_ = true;
    }
    CudaPredictorLoadedTracker::Instance().MarkLoadedIfTegra(target_device);
  }
  ~ScopedCudaDevice() noexcept {
    if (switched_ && prev_device_ >= 0) {
      cudaSetDevice(prev_device_);
    }
  }
  ScopedCudaDevice(const ScopedCudaDevice&) = delete;
  ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;

 private:
  int prev_device_;
  bool switched_;
};

template <typename T>
class DeviceBuf {
 public:
  DeviceBuf() = default;
  explicit DeviceBuf(size_t count) { Alloc(count); }
  ~DeviceBuf() noexcept { Free(); }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;

  void Alloc(size_t count) {
    Free();
    if (count == 0) return;
    EBM_CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
    size_ = count;
  }
  void Zero() {
    if (ptr_ != nullptr && size_ > 0) {
      EBM_CUDA_CHECK(cudaMemset(ptr_, 0, size_ * sizeof(T)));
    }
  }
  void CopyFromHost(const T* src, size_t count) {
    if (count == 0) return;
    EBM_CUDA_CHECK(cudaMemcpy(ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice));
  }
  void CopyToHost(T* dst, size_t count) const {
    if (count == 0) return;
    EBM_CUDA_CHECK(cudaMemcpy(dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
  }
  void Free() noexcept {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
      ptr_ = nullptr;
      size_ = 0;
    }
  }
  T* data() { return ptr_; }
  const T* data() const { return ptr_; }
  size_t size() const { return size_; }

 private:
  T* ptr_ = nullptr;
  size_t size_ = 0;
};

inline uint64_t SplitMix64Host(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

__device__ inline void AtomicAddDouble(double* addr, double val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
  atomicAdd(addr, val);
#else
  dev_ull_t* addr_as_ull = reinterpret_cast<dev_ull_t*>(addr);
  dev_ull_t old = *addr_as_ull;
  dev_ull_t assumed;
  do {
    assumed = old;
    old = atomicCAS(addr_as_ull, assumed,
                    __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
#endif
}

__device__ inline double DevClamp(double v, double lo, double hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

__device__ inline double DevSigmoid(double z) {
  if (z >= 0.0) {
    const double ez = exp(-z);
    return 1.0 / (1.0 + ez);
  }
  const double ez = exp(z);
  return ez / (1.0 + ez);
}

__device__ inline double DevBinaryLogLoss(double score, double y) {
  if (score >= 0.0) {
    return score + log1p(exp(-score)) - y * score;
  }
  return log1p(exp(score)) - y * score;
}

__device__ inline float DevSigmoidF(float z) {
  if (z >= 0.0f) {
    const float ez = __expf(-z);
    return 1.0f / (1.0f + ez);
  }
  const float ez = __expf(z);
  return ez / (1.0f + ez);
}

__device__ inline double DevLeafObj(double g, double h, double l2_reg, double v) {
  return -(2.0 * g * v + (h + l2_reg) * v * v);
}

// Check whether centered per-row (g, h) can safely accumulate in FP32 shared histograms
// while keeping scores, labels, weights, and shape tables in full FP64.
bool CanUseFp32Hist(const double* labels,
                    const double* weights,
                    int64_t nrow,
                    EBMObjective obj) {
  bool has_pos = false;
  double y_min = 0.0;
  double y_max = 0.0;
  for (int64_t r = 0; r < nrow; ++r) {
    const double w = (weights != nullptr) ? weights[r] : 1.0;
    if (w <= 0.0) continue;
    if (w < 1e-8 || w > 1e8) return false;
    if (obj == EBMObjective::kRegression) {
      if (!has_pos) {
        y_min = labels[r];
        y_max = labels[r];
        has_pos = true;
      } else {
        if (labels[r] < y_min) y_min = labels[r];
        if (labels[r] > y_max) y_max = labels[r];
      }
    }
  }
  if (obj == EBMObjective::kRegression && has_pos) {
    const double span = y_max - y_min;
    if (!std::isfinite(span) || span == 0.0 || span > 1e10 || span < 1e-20) return false;
  }
  return true;
}

// ============================================================================
// Score initialization & Early stopping kernels (general multi-block path)
// ============================================================================

__global__ void EBMInitScoresConstKernel(const double* bag_init_scores,
                                         int64_t nrow,
                                         int32_t num_bags,
                                         int32_t num_score_cols,
                                         double* scores) {
  const int32_t bag = static_cast<int32_t>(blockIdx.y);
  if (bag >= num_bags) return;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int32_t c = 0; c < num_score_cols; ++c) {
    const double v = bag_init_scores[static_cast<int64_t>(bag) * num_score_cols + c];
    double* dst = scores + (static_cast<int64_t>(bag) * num_score_cols + c) * nrow;
    for (int64_t r = tid; r < nrow; r += stride) {
      dst[r] = v;
    }
  }
}

__global__ void EBMInitScoresFromMainKernel(const uint8_t* x_main_col_major,
                                            const int32_t* main_bin_offsets,
                                            const double* bag_init_scores,
                                            const double* bag_main_shapes,
                                            int64_t nrow,
                                            int32_t ncol,
                                            int32_t total_main_bins,
                                            int32_t num_bags,
                                            int32_t num_score_cols,
                                            double* scores) {
  const int32_t bag = static_cast<int32_t>(blockIdx.y);
  if (bag >= num_bags) return;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int32_t c = 0; c < num_score_cols; ++c) {
    const double init_v = bag_init_scores[static_cast<int64_t>(bag) * num_score_cols + c];
    const double* sh_c =
        bag_main_shapes + (static_cast<int64_t>(bag) * num_score_cols + c) * total_main_bins;
    double* dst = scores + (static_cast<int64_t>(bag) * num_score_cols + c) * nrow;
    for (int64_t r = tid; r < nrow; r += stride) {
      double s = init_v;
      for (int32_t f = 0; f < ncol; ++f) {
        const uint8_t b = x_main_col_major[static_cast<int64_t>(f) * nrow + r];
        s += sh_c[main_bin_offsets[f] + static_cast<int32_t>(b)];
      }
      dst[r] = s;
    }
  }
}

__global__ void EBMComputeValLossKernel(const double* scores,
                                        const double* labels,
                                        const double* weights,
                                        const uint8_t* bag_is_train,
                                        int64_t nrow,
                                        int32_t num_bags,
                                        int32_t num_score_cols,
                                        int32_t objective,
                                        double* val_loss_sum,
                                        double* val_weight_sum) {
  const int32_t bag = static_cast<int32_t>(blockIdx.y);
  if (bag >= num_bags) return;
  const uint8_t* is_train = bag_is_train + static_cast<int64_t>(bag) * nrow;
  const double* s_bag = scores + static_cast<int64_t>(bag) * num_score_cols * nrow;

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double local_loss = 0.0;
  double local_w = 0.0;

  for (int64_t r = tid; r < nrow; r += stride) {
    if (is_train[r] != 0) continue;
    const double w = (weights != nullptr) ? weights[r] : 1.0;
    if (w <= 0.0) continue;
    local_w += w;
    if (objective == 0) {
      const double diff = s_bag[r] - labels[r];
      local_loss += w * 0.5 * diff * diff;
    } else if (objective == 1) {
      local_loss += w * DevBinaryLogLoss(s_bag[r], labels[r]);
    } else {
      double max_s = -1e300;
      for (int32_t c = 0; c < num_score_cols; ++c) {
        const double sc = s_bag[static_cast<int64_t>(c) * nrow + r];
        if (sc > max_s) max_s = sc;
      }
      double sum_e = 0.0;
      for (int32_t c = 0; c < num_score_cols; ++c) {
        sum_e += exp(s_bag[static_cast<int64_t>(c) * nrow + r] - max_s);
      }
      const int32_t yc = static_cast<int32_t>(llround(labels[r]));
      const double sy = s_bag[static_cast<int64_t>(yc) * nrow + r];
      local_loss += w * (max_s + log(sum_e) - sy);
    }
  }

  __shared__ double sh_loss[kBlockThreads];
  __shared__ double sh_w[kBlockThreads];
  sh_loss[threadIdx.x] = local_loss;
  sh_w[threadIdx.x] = local_w;
  __syncthreads();
  for (int32_t off = kBlockThreads >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      sh_loss[threadIdx.x] += sh_loss[threadIdx.x + off];
      sh_w[threadIdx.x] += sh_w[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    AtomicAddDouble(&val_loss_sum[bag], sh_loss[0]);
    AtomicAddDouble(&val_weight_sum[bag], sh_w[0]);
  }
}

__global__ void EBMInitEarlyStopKernel(const double* val_loss_sum,
                                       const double* val_weight_sum,
                                       int32_t num_bags,
                                       double* best_val_loss,
                                       int32_t* best_round,
                                       int32_t* no_improve,
                                       int32_t* bag_active) {
  const int32_t bag = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bag >= num_bags) return;
  const double w = val_weight_sum[bag];
  best_val_loss[bag] = (w > 0.0) ? (val_loss_sum[bag] / w) : 0.0;
  best_round[bag] = 0;
  no_improve[bag] = 0;
  bag_active[bag] = 1;
}

// Thread 0 performs the entire bag_active check & mutation before __syncthreads()
// so there is zero global read/write race and a 100% uniform barrier across all warps.
__global__ void EBMCheckEarlyStopAndSnapshotKernel(const double* val_loss_sum,
                                                   const double* val_weight_sum,
                                                   const double* cur_shapes,
                                                   int64_t bag_shape_elems,
                                                   int32_t num_bags,
                                                   int32_t round_1based,
                                                   int32_t patience,
                                                   double* best_val_loss,
                                                   int32_t* best_round,
                                                   int32_t* no_improve,
                                                   int32_t* bag_active,
                                                   double* best_shapes) {
  const int32_t bag = static_cast<int32_t>(blockIdx.x);
  if (bag >= num_bags) return;

  __shared__ int32_t sh_do_copy;
  if (threadIdx.x == 0) {
    sh_do_copy = 0;
    if (bag_active[bag] != 0) {
      const double w = val_weight_sum[bag];
      if (!(w > 0.0)) {
        // Bag has no positive-weight validation rows: always track latest shape
        best_round[bag] = round_1based;
        sh_do_copy = 1;
      } else {
        const double vl = val_loss_sum[bag] / w;
        if (DevIsValLossImproved(vl, best_val_loss[bag])) {
          best_val_loss[bag] = vl;
          best_round[bag] = round_1based;
          no_improve[bag] = 0;
          sh_do_copy = 1;
        } else {
          const int32_t ni = no_improve[bag] + 1;
          no_improve[bag] = ni;
          if (ni >= patience) {
            bag_active[bag] = 0;
          }
        }
      }
    }
  }
  __syncthreads();

  if (sh_do_copy != 0) {
    const double* src = cur_shapes + static_cast<int64_t>(bag) * bag_shape_elems;
    double* dst = best_shapes + static_cast<int64_t>(bag) * bag_shape_elems;
    for (int64_t i = threadIdx.x; i < bag_shape_elems; i += blockDim.x) {
      dst[i] = src[i];
    }
  }
}

// ============================================================================
// General FP64 Multi-Block 1D Histogram & Tree Kernels (multiclass / large N)
// ============================================================================

__global__ void EBMUpdateAndBuild1DHistScalarKernel(const uint8_t* x_prev,
                                                    const uint8_t* x_next,
                                                    const double* prev_delta,
                                                    const double* labels,
                                                    const double* weights,
                                                    const uint8_t* bag_is_train,
                                                    const int32_t* bag_active,
                                                    int64_t nrow,
                                                    int32_t num_bags,
                                                    int32_t next_num_bins,
                                                    int32_t objective,
                                                    int32_t compute_val_loss,
                                                    double* scores,
                                                    double* hist_g,
                                                    double* hist_h,
                                                    dev_ull_t* hist_c,
                                                    double* val_loss_sum) {
  const int32_t bag = static_cast<int32_t>(blockIdx.y);
  if (bag >= num_bags || bag_active[bag] == 0) return;

  __shared__ double sh_g[256];
  __shared__ double sh_h[256];
  __shared__ dev_ull_t sh_c[256];
  __shared__ double sh_vl[kBlockThreads];

  if (x_next != nullptr) {
    for (int32_t b = threadIdx.x; b < next_num_bins; b += blockDim.x) {
      sh_g[b] = 0.0;
      sh_h[b] = 0.0;
      sh_c[b] = 0ULL;
    }
  }
  __syncthreads();

  double* s_bag = scores + static_cast<int64_t>(bag) * nrow;
  const uint8_t* is_train = bag_is_train + static_cast<int64_t>(bag) * nrow;
  const double* d_bag =
      (x_prev != nullptr) ? (prev_delta + static_cast<int64_t>(bag) * 256) : nullptr;

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double local_vl = 0.0;

  for (int64_t r = tid; r < nrow; r += stride) {
    double s = s_bag[r];
    if (x_prev != nullptr) {
      const double dv = d_bag[x_prev[r]];
      if (dv != 0.0) {
        s += dv;
        s_bag[r] = s;
      }
    }
    const double w = (weights != nullptr) ? weights[r] : 1.0;
    if (w <= 0.0) continue;

    if (is_train[r] != 0) {
      if (x_next != nullptr) {
        const uint8_t b = x_next[r];
        double g = 0.0;
        double h = 0.0;
        if (objective == 0) {
          g = w * (s - labels[r]);
          h = w;
        } else {
          const double p = DevSigmoid(s);
          g = w * (p - labels[r]);
          const double ph = p * (1.0 - p);
          h = w * (ph > kHessFloor ? ph : kHessFloor);
        }
        AtomicAddDouble(&sh_g[b], g);
        AtomicAddDouble(&sh_h[b], h);
        atomicAdd(&sh_c[b], 1ULL);
      }
    } else if (compute_val_loss != 0) {
      if (objective == 0) {
        const double diff = s - labels[r];
        local_vl += w * 0.5 * diff * diff;
      } else {
        local_vl += w * DevBinaryLogLoss(s, labels[r]);
      }
    }
  }

  if (compute_val_loss != 0) sh_vl[threadIdx.x] = local_vl;
  __syncthreads();

  if (x_next != nullptr) {
    double* g_dst = hist_g + static_cast<int64_t>(bag) * 256;
    double* h_dst = hist_h + static_cast<int64_t>(bag) * 256;
    dev_ull_t* c_dst = hist_c + static_cast<int64_t>(bag) * 256;
    for (int32_t b = threadIdx.x; b < next_num_bins; b += blockDim.x) {
      if (sh_c[b] > 0ULL) {
        AtomicAddDouble(&g_dst[b], sh_g[b]);
        AtomicAddDouble(&h_dst[b], sh_h[b]);
        atomicAdd(&c_dst[b], sh_c[b]);
      }
    }
  }

  if (compute_val_loss != 0) {
    for (int32_t off = kBlockThreads >> 1; off > 0; off >>= 1) {
      if (threadIdx.x < off) sh_vl[threadIdx.x] += sh_vl[threadIdx.x + off];
      __syncthreads();
    }
    if (threadIdx.x == 0 && sh_vl[0] != 0.0) {
      AtomicAddDouble(&val_loss_sum[bag], sh_vl[0]);
    }
  }
}

__global__ void EBMUpdateAndBuild1DHistMulticlassKernel(const uint8_t* x_prev,
                                                        const uint8_t* x_next,
                                                        const double* prev_delta,
                                                        const double* labels,
                                                        const double* weights,
                                                        const uint8_t* bag_is_train,
                                                        const int32_t* bag_active,
                                                        int64_t nrow,
                                                        int32_t num_bags,
                                                        int32_t num_score_cols,
                                                        int32_t next_num_bins,
                                                        int32_t compute_val_loss,
                                                        double* scores,
                                                        double* hist_g,
                                                        double* hist_h,
                                                        dev_ull_t* hist_c,
                                                        double* val_loss_sum) {
  const int32_t bag = static_cast<int32_t>(blockIdx.y);
  if (bag >= num_bags || bag_active[bag] == 0) return;

  __shared__ dev_ull_t sh_c[256];
  __shared__ double sh_vl[kBlockThreads];
  if (x_next != nullptr) {
    for (int32_t b = threadIdx.x; b < next_num_bins; b += blockDim.x) {
      sh_c[b] = 0ULL;
    }
  }
  __syncthreads();

  double* s_bag = scores + static_cast<int64_t>(bag) * num_score_cols * nrow;
  const uint8_t* is_train = bag_is_train + static_cast<int64_t>(bag) * nrow;
  const double* d_bag = (x_prev != nullptr)
                            ? (prev_delta + static_cast<int64_t>(bag) * num_score_cols * 256)
                            : nullptr;
  double* hg_bag = hist_g + static_cast<int64_t>(bag) * num_score_cols * 256;
  double* hh_bag = hist_h + static_cast<int64_t>(bag) * num_score_cols * 256;

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double local_vl = 0.0;

  for (int64_t r = tid; r < nrow; r += stride) {
    if (x_prev != nullptr) {
      const uint8_t bp = x_prev[r];
      for (int32_t c = 0; c < num_score_cols; ++c) {
        const double dv = d_bag[static_cast<int64_t>(c) * 256 + bp];
        if (dv != 0.0) {
          s_bag[static_cast<int64_t>(c) * nrow + r] += dv;
        }
      }
    }

    const double w = (weights != nullptr) ? weights[r] : 1.0;
    if (w <= 0.0) continue;

    const bool need_softmax =
        (is_train[r] != 0 && x_next != nullptr) || (is_train[r] == 0 && compute_val_loss != 0);
    if (!need_softmax) continue;

    double max_s = -1e300;
    for (int32_t c = 0; c < num_score_cols; ++c) {
      const double sc = s_bag[static_cast<int64_t>(c) * nrow + r];
      if (sc > max_s) max_s = sc;
    }
    double sum_e = 0.0;
    for (int32_t c = 0; c < num_score_cols; ++c) {
      sum_e += exp(s_bag[static_cast<int64_t>(c) * nrow + r] - max_s);
    }
    const int32_t yc = static_cast<int32_t>(llround(labels[r]));

    if (is_train[r] != 0) {
      const uint8_t bn = x_next[r];
      atomicAdd(&sh_c[bn], 1ULL);
      const double inv_sum = 1.0 / sum_e;
      for (int32_t c = 0; c < num_score_cols; ++c) {
        const double p = exp(s_bag[static_cast<int64_t>(c) * nrow + r] - max_s) * inv_sum;
        const double g = w * (p - (c == yc ? 1.0 : 0.0));
        const double h2 = 2.0 * p * (1.0 - p);
        const double h = w * (h2 > kHessFloor ? h2 : kHessFloor);
        AtomicAddDouble(&hg_bag[static_cast<int64_t>(c) * 256 + bn], g);
        AtomicAddDouble(&hh_bag[static_cast<int64_t>(c) * 256 + bn], h);
      }
    } else {
      const double sy = s_bag[static_cast<int64_t>(yc) * nrow + r];
      local_vl += w * (max_s + log(sum_e) - sy);
    }
  }

  if (compute_val_loss != 0) sh_vl[threadIdx.x] = local_vl;
  __syncthreads();

  if (x_next != nullptr) {
    dev_ull_t* c_dst = hist_c + static_cast<int64_t>(bag) * 256;
    for (int32_t b = threadIdx.x; b < next_num_bins; b += blockDim.x) {
      if (sh_c[b] > 0ULL) atomicAdd(&c_dst[b], sh_c[b]);
    }
  }

  if (compute_val_loss != 0) {
    for (int32_t off = kBlockThreads >> 1; off > 0; off >>= 1) {
      if (threadIdx.x < off) sh_vl[threadIdx.x] += sh_vl[threadIdx.x + off];
      __syncthreads();
    }
    if (threadIdx.x == 0 && sh_vl[0] != 0.0) {
      AtomicAddDouble(&val_loss_sum[bag], sh_vl[0]);
    }
  }
}

struct DevLeaf1D {
  int32_t lo;
  int32_t hi;
  int32_t has_missing;
  int32_t missing_only;
  double g;
  double h;
  int64_t cnt;
  double bound_lo;
  double bound_hi;
  double val;
};

// General 1D tree fitter using __shared__ memory (0 large local stack arrays!)
__global__ void EBMFit1DTreeKernel(const double* hist_g,
                                   const double* hist_h,
                                   const dev_ull_t* hist_c,
                                   const int32_t* bag_active,
                                   int32_t num_bags,
                                   int32_t num_score_cols,
                                   int32_t num_bins,
                                   int32_t feature_bin_offset,
                                   int32_t total_main_bins,
                                   int8_t is_categorical,
                                   int8_t monotone,
                                   int32_t max_leaves,
                                   int32_t min_samples_leaf,
                                   double min_hessian_leaf,
                                   double l2_reg,
                                   double learning_rate,
                                   double* out_delta,
                                   double* cur_shapes) {
  const int32_t bag = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (bag >= num_bags || c >= num_score_cols) return;

  __shared__ double sh_g[256];
  __shared__ double sh_h[256];
  __shared__ int64_t sh_c[256];
  __shared__ int32_t sh_order[256];
  __shared__ double sh_keys[256];
  __shared__ double sh_pref_g[257];
  __shared__ double sh_pref_h[257];
  __shared__ int64_t sh_pref_c[257];
  __shared__ DevLeaf1D sh_leaves[256];

  const int64_t bc = static_cast<int64_t>(bag) * num_score_cols + c;
  double* delta = out_delta + bc * 256;
  const double* hg = hist_g + bc * 256;
  const double* hh = hist_h + bc * 256;
  const dev_ull_t* hc = hist_c + static_cast<int64_t>(bag) * 256;

  for (int32_t b = threadIdx.x; b < num_bins; b += blockDim.x) {
    delta[b] = 0.0;
    sh_g[b] = hg[b];
    sh_h[b] = hh[b];
    sh_c[b] = static_cast<int64_t>(hc[b]);
  }
  __syncthreads();
  if (bag_active[bag] == 0) return;

  if (threadIdx.x == 0) {
    const int32_t valid_bins = num_bins - 1;
    const int64_t min_cnt_i64 = static_cast<int64_t>(min_samples_leaf);
    const int64_t two_min_cnt = int64_t{2} * min_cnt_i64;
    if (valid_bins > 0 && max_leaves >= 2) {
      const int32_t miss_bin = valid_bins;
      const int64_t miss_c = sh_c[miss_bin];
      const bool miss_present = (miss_c > 0);

      for (int32_t i = 0; i < valid_bins; ++i) sh_order[i] = i;

      // Exact Fisher ordering (-G_i / H_i)
      if (is_categorical != 0 && valid_bins > 1) {
        for (int32_t i = 0; i < valid_bins; ++i) {
          sh_keys[i] = (sh_c[i] > 0 && sh_h[i] > kMinDenom) ? (-sh_g[i] / sh_h[i]) : 0.0;
        }
        for (int32_t i = 1; i < valid_bins; ++i) {
          const int32_t key_id = sh_order[i];
          const bool p_key = (sh_c[key_id] > 0);
          const double v_key = sh_keys[key_id];
          int32_t j = i - 1;
          while (j >= 0) {
            const int32_t cur_id = sh_order[j];
            const bool p_cur = (sh_c[cur_id] > 0);
            bool swap_needed = false;
            if (p_key != p_cur) {
              swap_needed = p_key;
            } else if (v_key != sh_keys[cur_id]) {
              swap_needed = (v_key < sh_keys[cur_id]);
            } else {
              swap_needed = (key_id < cur_id);
            }
            if (!swap_needed) break;
            sh_order[j + 1] = cur_id;
            --j;
          }
          sh_order[j + 1] = key_id;
        }
      }

      sh_pref_g[0] = 0.0;
      sh_pref_h[0] = 0.0;
      sh_pref_c[0] = 0;
      for (int32_t i = 0; i < valid_bins; ++i) {
        const int32_t b = sh_order[i];
        sh_pref_g[i + 1] = sh_pref_g[i] + sh_g[b];
        sh_pref_h[i + 1] = sh_pref_h[i] + sh_h[b];
        sh_pref_c[i + 1] = sh_pref_c[i] + sh_c[b];
      }

      DevLeaf1D root{};
      root.lo = 0;
      root.hi = valid_bins - 1;
      root.has_missing = miss_present ? 1 : 0;
      root.missing_only = 0;
      root.g = sh_pref_g[valid_bins] + (miss_present ? sh_g[miss_bin] : 0.0);
      root.h = sh_pref_h[valid_bins] + (miss_present ? sh_h[miss_bin] : 0.0);
      root.cnt = sh_pref_c[valid_bins] + (miss_present ? miss_c : 0);
      root.bound_lo = -1e300;
      root.bound_hi = 1e300;
      root.val = (root.h + l2_reg > kMinDenom) ? (-root.g / (root.h + l2_reg)) : 0.0;

      if (root.cnt >= two_min_cnt && root.h >= 2.0 * min_hessian_leaf &&
          root.h + l2_reg > kMinDenom && isfinite(root.val)) {
        int32_t num_leaves = 1;
        sh_leaves[0] = root;
        bool did_split = false;

        auto sum_range = [&](int32_t a, int32_t b_end, double* sg, double* sh) {
          double g = 0.0, h = 0.0;
          for (int32_t idx = a; idx <= b_end; ++idx) {
            const int32_t bin = sh_order[idx];
            g += sh_g[bin];
            h += sh_h[bin];
          }
          *sg = g;
          *sh = h;
        };

        while (num_leaves < max_leaves) {
          int32_t best_leaf = -1;
          int32_t best_s = -1;
          int32_t best_miss_mode = 0;
          double best_gain = 0.0;
          double best_vl = 0.0, best_vr = 0.0;
          double best_gl = 0.0, best_hl = 0.0, best_gr = 0.0, best_hr = 0.0;
          int64_t best_cl = 0, best_cr = 0;

          for (int32_t li = 0; li < num_leaves; ++li) {
            const DevLeaf1D& lf = sh_leaves[li];
            if (lf.missing_only != 0 || lf.cnt < two_min_cnt) continue;
            const double parent_obj = DevLeafObj(lf.g, lf.h, l2_reg, lf.val);

            for (int32_t s = lf.lo; s < lf.hi; ++s) {
              if (sh_c[sh_order[s]] == 0) continue;
              double gl0 = sh_pref_g[s + 1] - sh_pref_g[lf.lo];
              double hl0 = sh_pref_h[s + 1] - sh_pref_h[lf.lo];
              const int64_t cl0 = sh_pref_c[s + 1] - sh_pref_c[lf.lo];
              double gr0 = sh_pref_g[lf.hi + 1] - sh_pref_g[s + 1];
              double hr0 = sh_pref_h[lf.hi + 1] - sh_pref_h[s + 1];
              const int64_t cr0 = sh_pref_c[lf.hi + 1] - sh_pref_c[s + 1];
              if (cl0 > 0 && hl0 <= 1e-12 * lf.h) sum_range(lf.lo, s, &gl0, &hl0);
              if (cr0 > 0 && hr0 <= 1e-12 * lf.h) sum_range(s + 1, lf.hi, &gr0, &hr0);

              const int32_t modes[2] = {lf.has_missing != 0 ? 1 : 0,
                                        lf.has_missing != 0 ? 2 : -1};
              for (int m_idx = 0; m_idx < 2; ++m_idx) {
                const int32_t mode = modes[m_idx];
                if (mode < 0) continue;
                const double gl = gl0 + (mode == 1 ? sh_g[miss_bin] : 0.0);
                const double hl = hl0 + (mode == 1 ? sh_h[miss_bin] : 0.0);
                const int64_t cl = cl0 + (mode == 1 ? miss_c : 0);
                const double gr = gr0 + (mode == 2 ? sh_g[miss_bin] : 0.0);
                const double hr = hr0 + (mode == 2 ? sh_h[miss_bin] : 0.0);
                const int64_t cr = cr0 + (mode == 2 ? miss_c : 0);

                if (cl < min_cnt_i64 || cr < min_cnt_i64) continue;
                if (hl < min_hessian_leaf || hr < min_hessian_leaf) continue;
                if (hl + l2_reg <= kMinDenom || hr + l2_reg <= kMinDenom) continue;

                const double vl = DevClamp(-gl / (hl + l2_reg), lf.bound_lo, lf.bound_hi);
                const double vr = DevClamp(-gr / (hr + l2_reg), lf.bound_lo, lf.bound_hi);
                if (!isfinite(vl) || !isfinite(vr)) continue;
                if (monotone > 0 && vl > vr) continue;
                if (monotone < 0 && vl < vr) continue;

                const double child_obj = DevLeafObj(gl, hl, l2_reg, vl) +
                                         DevLeafObj(gr, hr, l2_reg, vr);
                const double gain = child_obj - parent_obj;
                if (DevIsSignificantGain(gain, parent_obj, child_obj, kSplitGainRelEps) &&
                    gain > best_gain) {
                  best_gain = gain; best_leaf = li; best_s = s; best_miss_mode = mode;
                  best_vl = vl; best_vr = vr;
                  best_gl = gl; best_hl = hl; best_cl = cl;
                  best_gr = gr; best_hr = hr; best_cr = cr;
                }
              }
            }

            if (lf.has_missing != 0) {
              double gl = sh_pref_g[lf.hi + 1] - sh_pref_g[lf.lo];
              double hl = sh_pref_h[lf.hi + 1] - sh_pref_h[lf.lo];
              const int64_t cl = sh_pref_c[lf.hi + 1] - sh_pref_c[lf.lo];
              if (cl > 0 && hl <= 1e-12 * lf.h) sum_range(lf.lo, lf.hi, &gl, &hl);
              const double gr = sh_g[miss_bin];
              const double hr = sh_h[miss_bin];
              const int64_t cr = miss_c;
              if (cl >= min_cnt_i64 && cr >= min_cnt_i64 &&
                  hl >= min_hessian_leaf && hr >= min_hessian_leaf &&
                  hl + l2_reg > kMinDenom && hr + l2_reg > kMinDenom) {
                const double vl = DevClamp(-gl / (hl + l2_reg), lf.bound_lo, lf.bound_hi);
                const double vr = -gr / (hr + l2_reg);
                if (isfinite(vl) && isfinite(vr)) {
                  const double child_obj = DevLeafObj(gl, hl, l2_reg, vl) +
                                           DevLeafObj(gr, hr, l2_reg, vr);
                  const double gain = child_obj - parent_obj;
                  if (DevIsSignificantGain(gain, parent_obj, child_obj, kSplitGainRelEps) &&
                      gain > best_gain) {
                    best_gain = gain; best_leaf = li; best_s = lf.hi; best_miss_mode = 3;
                    best_vl = vl; best_vr = vr;
                    best_gl = gl; best_hl = hl; best_cl = cl;
                    best_gr = gr; best_hr = hr; best_cr = cr;
                  }
                }
              }
            }
          }

          if (best_leaf < 0) break;
          did_split = true;

          DevLeaf1D parent = sh_leaves[best_leaf];
          DevLeaf1D lc{};
          DevLeaf1D rc{};
          if (best_miss_mode == 3) {
            lc.lo = parent.lo; lc.hi = parent.hi;
            lc.has_missing = 0; lc.missing_only = 0;
            lc.g = best_gl; lc.h = best_hl; lc.cnt = best_cl;
            lc.bound_lo = parent.bound_lo; lc.bound_hi = parent.bound_hi;
            lc.val = best_vl;

            rc.lo = 0; rc.hi = -1;
            rc.has_missing = 1; rc.missing_only = 1;
            rc.g = best_gr; rc.h = best_hr; rc.cnt = best_cr;
            rc.bound_lo = -1e300; rc.bound_hi = 1e300;
            rc.val = best_vr;
          } else {
            lc.lo = parent.lo; lc.hi = best_s;
            lc.has_missing = (best_miss_mode == 1) ? 1 : 0;
            lc.missing_only = 0;
            lc.g = best_gl; lc.h = best_hl; lc.cnt = best_cl; lc.val = best_vl;

            rc.lo = best_s + 1; rc.hi = parent.hi;
            rc.has_missing = (best_miss_mode == 2) ? 1 : 0;
            rc.missing_only = 0;
            rc.g = best_gr; rc.h = best_hr; rc.cnt = best_cr; rc.val = best_vr;

            if (monotone > 0) {
              const double mid = 0.5 * (best_vl + best_vr);
              lc.bound_lo = parent.bound_lo; lc.bound_hi = mid;
              rc.bound_lo = mid; rc.bound_hi = parent.bound_hi;
            } else if (monotone < 0) {
              const double mid = 0.5 * (best_vl + best_vr);
              lc.bound_lo = mid; lc.bound_hi = parent.bound_hi;
              rc.bound_lo = parent.bound_lo; rc.bound_hi = mid;
            } else {
              lc.bound_lo = parent.bound_lo; lc.bound_hi = parent.bound_hi;
              rc.bound_lo = parent.bound_lo; rc.bound_hi = parent.bound_hi;
            }
          }
          sh_leaves[best_leaf] = lc;
          sh_leaves[num_leaves++] = rc;
        }

        if (did_split) {
          double* sh = cur_shapes + bc * total_main_bins + feature_bin_offset;
          for (int32_t li = 0; li < num_leaves; ++li) {
            const DevLeaf1D& lf = sh_leaves[li];
            const double step = learning_rate * lf.val;
            if (!isfinite(step)) continue;
            if (lf.missing_only == 0) {
              for (int32_t idx = lf.lo; idx <= lf.hi; ++idx) {
                const int32_t b = sh_order[idx];
                if (is_categorical == 0 || sh_c[b] > 0) {
                  delta[b] = step;
                  sh[b] += step;
                }
              }
            }
            if (lf.has_missing != 0 && miss_present) {
              delta[miss_bin] = step;
              sh[miss_bin] += step;
            }
          }
        }
      }
    }
  }
}

// ============================================================================
// GPU FAST 2D Interaction Detector (Full FP64 + 64-bit counts, skips w <= 0)
// ============================================================================

__global__ void EBMFastInteractionKernel(const uint8_t* x_inter_col_major,
                                         const double* res_grad,
                                         const double* res_hess,
                                         const double* weights,
                                         const int32_t* num_inter_bins,
                                         const int32_t* pair_fi,
                                         const int32_t* pair_fj,
                                         size_t pair_offset,
                                         int32_t num_pairs_chunk,
                                         int64_t nrow,
                                         int32_t num_score_cols,
                                         int32_t min_samples_leaf,
                                         double min_hessian_leaf,
                                         double l2_reg,
                                         double* out_scores) {
  const int32_t local_p = static_cast<int32_t>(blockIdx.x);
  if (local_p >= num_pairs_chunk) return;
  const size_t p_idx = pair_offset + static_cast<size_t>(local_p);
  const int32_t fi = pair_fi[p_idx];
  const int32_t fj = pair_fj[p_idx];
  const int32_t bins_a = num_inter_bins[fi];
  const int32_t bb = num_inter_bins[fj];
  const int32_t cells = bins_a * bb;

  if (bins_a < 2 || bb < 2) {
    if (threadIdx.x == 0) out_scores[p_idx] = 0.0;
    return;
  }

  __shared__ double sh_g[1024];
  __shared__ double sh_h[1024];
  __shared__ dev_ull_t sh_c[1024];
  __shared__ double sh_best[kBlockThreads];

  const uint8_t* xi = x_inter_col_major + static_cast<int64_t>(fi) * nrow;
  const uint8_t* xj = x_inter_col_major + static_cast<int64_t>(fj) * nrow;

  for (int32_t idx = threadIdx.x; idx < cells; idx += blockDim.x) {
    sh_c[idx] = 0ULL;
  }
  __syncthreads();
  for (int64_t r = threadIdx.x; r < nrow; r += blockDim.x) {
    if (weights != nullptr && weights[r] <= 0.0) continue;
    const int32_t cell = static_cast<int32_t>(xi[r]) * bb + static_cast<int32_t>(xj[r]);
    atomicAdd(&sh_c[cell], 1ULL);
  }
  __syncthreads();

  if (threadIdx.x < bins_a) {
    const int32_t a = static_cast<int32_t>(threadIdx.x);
    dev_ull_t acc = 0ULL;
    for (int32_t b = 0; b < bb; ++b) {
      acc += sh_c[a * bb + b];
      sh_c[a * bb + b] = acc;
    }
  }
  __syncthreads();
  if (threadIdx.x < bb) {
    const int32_t b = static_cast<int32_t>(threadIdx.x);
    dev_ull_t acc = 0ULL;
    for (int32_t a = 0; a < bins_a; ++a) {
      acc += sh_c[a * bb + b];
      sh_c[a * bb + b] = acc;
    }
  }
  __syncthreads();

  const int64_t total_c = static_cast<int64_t>(sh_c[(bins_a - 1) * bb + (bb - 1)]);
  const int64_t min_cnt_i64 = static_cast<int64_t>(min_samples_leaf);
  double total_pair_score = 0.0;

  for (int32_t c = 0; c < num_score_cols; ++c) {
    for (int32_t idx = threadIdx.x; idx < cells; idx += blockDim.x) {
      sh_g[idx] = 0.0;
      sh_h[idx] = 0.0;
    }
    __syncthreads();

    const double* gc = res_grad + static_cast<int64_t>(c) * nrow;
    const double* hc = res_hess + static_cast<int64_t>(c) * nrow;
    for (int64_t r = threadIdx.x; r < nrow; r += blockDim.x) {
      if (weights != nullptr && weights[r] <= 0.0) continue;
      const int32_t cell = static_cast<int32_t>(xi[r]) * bb + static_cast<int32_t>(xj[r]);
      AtomicAddDouble(&sh_g[cell], gc[r]);
      AtomicAddDouble(&sh_h[cell], hc[r]);
    }
    __syncthreads();

    if (threadIdx.x < bins_a) {
      const int32_t a = static_cast<int32_t>(threadIdx.x);
      double ag = 0.0, ah = 0.0;
      for (int32_t b = 0; b < bb; ++b) {
        ag += sh_g[a * bb + b];
        ah += sh_h[a * bb + b];
        sh_g[a * bb + b] = ag;
        sh_h[a * bb + b] = ah;
      }
    }
    __syncthreads();
    if (threadIdx.x < bb) {
      const int32_t b = static_cast<int32_t>(threadIdx.x);
      double ag = 0.0, ah = 0.0;
      for (int32_t a = 0; a < bins_a; ++a) {
        ag += sh_g[a * bb + b];
        ah += sh_h[a * bb + b];
        sh_g[a * bb + b] = ag;
        sh_h[a * bb + b] = ah;
      }
    }
    __syncthreads();

    const double total_g = sh_g[(bins_a - 1) * bb + (bb - 1)];
    const double total_h = sh_h[(bins_a - 1) * bb + (bb - 1)];
    double local_best = 0.0;

    if (total_h + l2_reg > kMinDenom) {
      const double base_obj = (total_g * total_g) / (total_h + l2_reg);
      const int32_t ncuts_a = bins_a - 1;
      const int32_t ncuts_b = bb - 1;
      const int32_t total_cuts = ncuts_a * ncuts_b;

      for (int32_t cut = threadIdx.x; cut < total_cuts; cut += blockDim.x) {
        const int32_t a = cut / ncuts_b;
        const int32_t b = cut % ncuts_b;

        const double g_top = sh_g[a * bb + (bb - 1)];
        const double h_top = sh_h[a * bb + (bb - 1)];
        const int64_t c_top = static_cast<int64_t>(sh_c[a * bb + (bb - 1)]);

        const double g_tl = sh_g[a * bb + b];
        const double h_tl = sh_h[a * bb + b];
        const int64_t c_tl = static_cast<int64_t>(sh_c[a * bb + b]);

        const double g_tr = g_top - g_tl;
        const double h_tr = h_top - h_tl;
        const int64_t c_tr = c_top - c_tl;

        const double g_left = sh_g[(bins_a - 1) * bb + b];
        const double h_left = sh_h[(bins_a - 1) * bb + b];
        const int64_t c_left = static_cast<int64_t>(sh_c[(bins_a - 1) * bb + b]);

        const double g_bl = g_left - g_tl;
        const double h_bl = h_left - h_tl;
        const int64_t c_bl = c_left - c_tl;

        const double g_br = total_g - g_top - g_bl;
        const double h_br = total_h - h_top - h_bl;
        const int64_t c_br = total_c - c_top - c_bl;

        if (c_tl < min_cnt_i64 || c_tr < min_cnt_i64 ||
            c_bl < min_cnt_i64 || c_br < min_cnt_i64) {
          continue;
        }
        if (h_tl < min_hessian_leaf || h_tr < min_hessian_leaf ||
            h_bl < min_hessian_leaf || h_br < min_hessian_leaf) {
          continue;
        }
        if (h_tl + l2_reg <= kMinDenom || h_tr + l2_reg <= kMinDenom ||
            h_bl + l2_reg <= kMinDenom || h_br + l2_reg <= kMinDenom) {
          continue;
        }
        const double q_obj = (g_tl * g_tl) / (h_tl + l2_reg) +
                             (g_tr * g_tr) / (h_tr + l2_reg) +
                             (g_bl * g_bl) / (h_bl + l2_reg) +
                             (g_br * g_br) / (h_br + l2_reg);
        const double gain = q_obj - base_obj;
        if (DevIsSignificantGain(gain, base_obj, q_obj, kSplitGainRelEps) && gain > local_best) {
          local_best = gain;
        }
      }
    }

    sh_best[threadIdx.x] = local_best;
    __syncthreads();
    for (int32_t off = kBlockThreads >> 1; off > 0; off >>= 1) {
      if (threadIdx.x < off) {
        if (sh_best[threadIdx.x + off] > sh_best[threadIdx.x]) {
          sh_best[threadIdx.x] = sh_best[threadIdx.x + off];
        }
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      total_pair_score += sh_best[0];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    out_scores[p_idx] = total_pair_score;
  }
}

// ============================================================================
// General FP64 Multi-Block 2D Interaction Kernels & Shared-Mem 2D Tree Fitter
// ============================================================================

__global__ void EBMUpdateAndBuild2DHistScalarKernel(const uint16_t* x_prev,
                                                    const uint16_t* x_next,
                                                    const double* prev_delta,
                                                    const double* labels,
                                                    const double* weights,
                                                    const uint8_t* bag_is_train,
                                                    const int32_t* bag_active,
                                                    int64_t nrow,
                                                    int32_t num_bags,
                                                    int32_t next_cells,
                                                    int32_t objective,
                                                    int32_t compute_val_loss,
                                                    double* scores,
                                                    double* hist_g,
                                                    double* hist_h,
                                                    dev_ull_t* hist_c,
                                                    double* val_loss_sum) {
  const int32_t bag = static_cast<int32_t>(blockIdx.y);
  if (bag >= num_bags || bag_active[bag] == 0) return;

  __shared__ double sh_g[1024];
  __shared__ double sh_h[1024];
  __shared__ dev_ull_t sh_c[1024];
  __shared__ double sh_vl[kBlockThreads];

  if (x_next != nullptr) {
    for (int32_t idx = threadIdx.x; idx < next_cells; idx += blockDim.x) {
      sh_g[idx] = 0.0;
      sh_h[idx] = 0.0;
      sh_c[idx] = 0ULL;
    }
  }
  __syncthreads();

  double* s_bag = scores + static_cast<int64_t>(bag) * nrow;
  const uint8_t* is_train = bag_is_train + static_cast<int64_t>(bag) * nrow;
  const double* d_bag =
      (x_prev != nullptr) ? (prev_delta + static_cast<int64_t>(bag) * 1024) : nullptr;

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double local_vl = 0.0;

  for (int64_t r = tid; r < nrow; r += stride) {
    double s = s_bag[r];
    if (x_prev != nullptr) {
      const double dv = d_bag[x_prev[r]];
      if (dv != 0.0) {
        s += dv;
        s_bag[r] = s;
      }
    }
    const double w = (weights != nullptr) ? weights[r] : 1.0;
    if (w <= 0.0) continue;

    if (is_train[r] != 0) {
      if (x_next != nullptr) {
        const uint16_t cell = x_next[r];
        double g = 0.0;
        double h = 0.0;
        if (objective == 0) {
          g = w * (s - labels[r]);
          h = w;
        } else {
          const double p = DevSigmoid(s);
          g = w * (p - labels[r]);
          const double ph = p * (1.0 - p);
          h = w * (ph > kHessFloor ? ph : kHessFloor);
        }
        AtomicAddDouble(&sh_g[cell], g);
        AtomicAddDouble(&sh_h[cell], h);
        atomicAdd(&sh_c[cell], 1ULL);
      }
    } else if (compute_val_loss != 0) {
      if (objective == 0) {
        const double diff = s - labels[r];
        local_vl += w * 0.5 * diff * diff;
      } else {
        local_vl += w * DevBinaryLogLoss(s, labels[r]);
      }
    }
  }

  if (compute_val_loss != 0) sh_vl[threadIdx.x] = local_vl;
  __syncthreads();

  if (x_next != nullptr) {
    double* g_dst = hist_g + static_cast<int64_t>(bag) * 1024;
    double* h_dst = hist_h + static_cast<int64_t>(bag) * 1024;
    dev_ull_t* c_dst = hist_c + static_cast<int64_t>(bag) * 1024;
    for (int32_t idx = threadIdx.x; idx < next_cells; idx += blockDim.x) {
      if (sh_c[idx] > 0ULL) {
        AtomicAddDouble(&g_dst[idx], sh_g[idx]);
        AtomicAddDouble(&h_dst[idx], sh_h[idx]);
        atomicAdd(&c_dst[idx], sh_c[idx]);
      }
    }
  }

  if (compute_val_loss != 0) {
    for (int32_t off = kBlockThreads >> 1; off > 0; off >>= 1) {
      if (threadIdx.x < off) sh_vl[threadIdx.x] += sh_vl[threadIdx.x + off];
      __syncthreads();
    }
    if (threadIdx.x == 0 && sh_vl[0] != 0.0) {
      AtomicAddDouble(&val_loss_sum[bag], sh_vl[0]);
    }
  }
}

__global__ void EBMUpdateAndBuild2DHistMulticlassKernel(const uint16_t* x_prev,
                                                        const uint16_t* x_next,
                                                        const double* prev_delta,
                                                        const double* labels,
                                                        const double* weights,
                                                        const uint8_t* bag_is_train,
                                                        const int32_t* bag_active,
                                                        int64_t nrow,
                                                        int32_t num_bags,
                                                        int32_t num_score_cols,
                                                        int32_t next_cells,
                                                        int32_t compute_val_loss,
                                                        double* scores,
                                                        double* hist_g,
                                                        double* hist_h,
                                                        dev_ull_t* hist_c,
                                                        double* val_loss_sum) {
  const int32_t bag = static_cast<int32_t>(blockIdx.y);
  if (bag >= num_bags || bag_active[bag] == 0) return;

  __shared__ dev_ull_t sh_c[1024];
  __shared__ double sh_vl[kBlockThreads];
  if (x_next != nullptr) {
    for (int32_t idx = threadIdx.x; idx < next_cells; idx += blockDim.x) {
      sh_c[idx] = 0ULL;
    }
  }
  __syncthreads();

  double* s_bag = scores + static_cast<int64_t>(bag) * num_score_cols * nrow;
  const uint8_t* is_train = bag_is_train + static_cast<int64_t>(bag) * nrow;
  const double* d_bag = (x_prev != nullptr)
                            ? (prev_delta + static_cast<int64_t>(bag) * num_score_cols * 1024)
                            : nullptr;
  double* hg_bag = hist_g + static_cast<int64_t>(bag) * num_score_cols * 1024;
  double* hh_bag = hist_h + static_cast<int64_t>(bag) * num_score_cols * 1024;

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double local_vl = 0.0;

  for (int64_t r = tid; r < nrow; r += stride) {
    if (x_prev != nullptr) {
      const uint16_t cp = x_prev[r];
      for (int32_t c = 0; c < num_score_cols; ++c) {
        const double dv = d_bag[static_cast<int64_t>(c) * 1024 + cp];
        if (dv != 0.0) {
          s_bag[static_cast<int64_t>(c) * nrow + r] += dv;
        }
      }
    }
    const double w = (weights != nullptr) ? weights[r] : 1.0;
    if (w <= 0.0) continue;

    const bool need_softmax =
        (is_train[r] != 0 && x_next != nullptr) || (is_train[r] == 0 && compute_val_loss != 0);
    if (!need_softmax) continue;

    double max_s = -1e300;
    for (int32_t c = 0; c < num_score_cols; ++c) {
      const double sc = s_bag[static_cast<int64_t>(c) * nrow + r];
      if (sc > max_s) max_s = sc;
    }
    double sum_e = 0.0;
    for (int32_t c = 0; c < num_score_cols; ++c) {
      sum_e += exp(s_bag[static_cast<int64_t>(c) * nrow + r] - max_s);
    }
    const int32_t yc = static_cast<int32_t>(llround(labels[r]));

    if (is_train[r] != 0) {
      const uint16_t cn = x_next[r];
      atomicAdd(&sh_c[cn], 1ULL);
      const double inv_sum = 1.0 / sum_e;
      for (int32_t c = 0; c < num_score_cols; ++c) {
        const double p = exp(s_bag[static_cast<int64_t>(c) * nrow + r] - max_s) * inv_sum;
        const double g = w * (p - (c == yc ? 1.0 : 0.0));
        const double h2 = 2.0 * p * (1.0 - p);
        const double h = w * (h2 > kHessFloor ? h2 : kHessFloor);
        AtomicAddDouble(&hg_bag[static_cast<int64_t>(c) * 1024 + cn], g);
        AtomicAddDouble(&hh_bag[static_cast<int64_t>(c) * 1024 + cn], h);
      }
    } else {
      const double sy = s_bag[static_cast<int64_t>(yc) * nrow + r];
      local_vl += w * (max_s + log(sum_e) - sy);
    }
  }

  if (compute_val_loss != 0) sh_vl[threadIdx.x] = local_vl;
  __syncthreads();

  if (x_next != nullptr) {
    dev_ull_t* c_dst = hist_c + static_cast<int64_t>(bag) * 1024;
    for (int32_t idx = threadIdx.x; idx < next_cells; idx += blockDim.x) {
      if (sh_c[idx] > 0ULL) atomicAdd(&c_dst[idx], sh_c[idx]);
    }
  }

  if (compute_val_loss != 0) {
    for (int32_t off = kBlockThreads >> 1; off > 0; off >>= 1) {
      if (threadIdx.x < off) sh_vl[threadIdx.x] += sh_vl[threadIdx.x + off];
      __syncthreads();
    }
    if (threadIdx.x == 0 && sh_vl[0] != 0.0) {
      AtomicAddDouble(&val_loss_sum[bag], sh_vl[0]);
    }
  }
}

struct DevLeaf2D {
  int32_t a0, a1, b0, b1;
  double g, h;
  int64_t cnt;
  double val;
};

// Device helper: solve 2D CART tree with binary AND joint 4-quadrant splits
// using caller-supplied shared memory arrays (0 local stack overhead!).
template <typename HistValT, typename HistCntT, typename PrefixCntT>
__device__ int32_t Solve2DTreeDevice(const HistValT* hg,
                                     const HistValT* hh,
                                     const HistCntT* hc,
                                     int32_t bins_a,
                                     int32_t bb,
                                     int32_t max_leaves,
                                     int32_t min_samples_leaf,
                                     double min_hessian_leaf,
                                     double l2_reg,
                                     DevLeaf2D* leaves,
                                     double* pg,
                                     double* ph,
                                     PrefixCntT* pc,
                                     double* row_g,
                                     double* row_h,
                                     int64_t* row_c,
                                     double* col_g,
                                     double* col_h,
                                     int64_t* col_c) {
  if (bins_a < 2 || bb < 2 || max_leaves < 2) return 0;
  const int64_t min_cnt_i64 = static_cast<int64_t>(min_samples_leaf);
  const int64_t two_min_cnt = int64_t{2} * min_cnt_i64;

  int32_t a_max = bins_a - 1;
  int32_t b_max = bb - 1;
  int64_t miss_a = 0;
  for (int32_t b = 0; b < bb; ++b) miss_a += static_cast<int64_t>(hc[(bins_a - 1) * bb + b]);
  if (miss_a == 0 && a_max > 0) --a_max;
  int64_t miss_b = 0;
  for (int32_t a = 0; a < bins_a; ++a) miss_b += static_cast<int64_t>(hc[a * bb + (bb - 1)]);
  if (miss_b == 0 && b_max > 0) --b_max;

  DevLeaf2D root{};
  root.a0 = 0; root.a1 = a_max;
  root.b0 = 0; root.b1 = b_max;
  for (int32_t a = 0; a <= a_max; ++a) {
    for (int32_t b = 0; b <= b_max; ++b) {
      const int32_t idx = a * bb + b;
      root.g += static_cast<double>(hg[idx]);
      root.h += static_cast<double>(hh[idx]);
      root.cnt += static_cast<int64_t>(hc[idx]);
    }
  }
  if (root.cnt < two_min_cnt || root.h < 2.0 * min_hessian_leaf ||
      root.h + l2_reg <= kMinDenom) {
    return 0;
  }
  root.val = -root.g / (root.h + l2_reg);
  if (!isfinite(root.val)) return 0;

  int32_t num_leaves = 1;
  leaves[0] = root;
  bool did_split = false;

  double suf_g[33], suf_h[33];
  int64_t suf_c[33];

  auto sum_box = [&](int32_t a0, int32_t a1, int32_t b0, int32_t b1,
                     double* sg, double* sh, int64_t* sc) {
    double g = 0.0, h = 0.0;
    int64_t c = 0;
    for (int32_t a = a0; a <= a1; ++a) {
      for (int32_t b = b0; b <= b1; ++b) {
        const int32_t idx = a * bb + b;
        g += static_cast<double>(hg[idx]);
        h += static_cast<double>(hh[idx]);
        c += static_cast<int64_t>(hc[idx]);
      }
    }
    *sg = g; *sh = h; *sc = c;
  };

  const double gain_rel_eps = kSplitGainRelEps;
  while (num_leaves < max_leaves) {
    int32_t best_leaf = -1;
    int32_t best_axis = -1;
    int32_t best_cut_a = -1;
    int32_t best_cut_b = -1;
    double best_gain = 0.0;
    double best_gl = 0.0, best_hl = 0.0, best_gr = 0.0, best_hr = 0.0;
    int64_t best_cl = 0, best_cr = 0;
    double q_g[4] = {0.0, 0.0, 0.0, 0.0};
    double q_h[4] = {0.0, 0.0, 0.0, 0.0};
    int64_t q_c[4] = {0, 0, 0, 0};

    const bool allow_quad = (num_leaves + 3 <= max_leaves);

    for (int32_t li = 0; li < num_leaves; ++li) {
      const DevLeaf2D& lf = leaves[li];
      if (lf.cnt < two_min_cnt) continue;
      const double parent_obj = (lf.g * lf.g) / (lf.h + l2_reg);

      if (lf.a0 < lf.a1) {
        for (int32_t a = lf.a0; a <= lf.a1; ++a) {
          double sg = 0.0, sh = 0.0;
          int64_t sc = 0;
          for (int32_t b = lf.b0; b <= lf.b1; ++b) {
            const int32_t idx = a * bb + b;
            sg += static_cast<double>(hg[idx]);
            sh += static_cast<double>(hh[idx]);
            sc += static_cast<int64_t>(hc[idx]);
          }
          row_g[a] = sg; row_h[a] = sh; row_c[a] = sc;
        }
        suf_g[lf.a1 + 1] = 0.0; suf_h[lf.a1 + 1] = 0.0; suf_c[lf.a1 + 1] = 0;
        for (int32_t a = lf.a1; a >= lf.a0; --a) {
          suf_g[a] = suf_g[a + 1] + row_g[a];
          suf_h[a] = suf_h[a + 1] + row_h[a];
          suf_c[a] = suf_c[a + 1] + row_c[a];
        }
        double gl = 0.0, hl = 0.0;
        int64_t cl = 0;
        for (int32_t a = lf.a0; a < lf.a1; ++a) {
          gl += row_g[a]; hl += row_h[a]; cl += row_c[a];
          const double gr = suf_g[a + 1];
          const double hr = suf_h[a + 1];
          const int64_t cr = suf_c[a + 1];
          if (cl < min_cnt_i64 || cr < min_cnt_i64) continue;
          if (hl < min_hessian_leaf || hr < min_hessian_leaf) continue;
          if (hl + l2_reg <= kMinDenom || hr + l2_reg <= kMinDenom) continue;
          const double child_obj = (gl * gl) / (hl + l2_reg) + (gr * gr) / (hr + l2_reg);
          const double gain = child_obj - parent_obj;
          if (DevIsSignificantGain(gain, parent_obj, child_obj, gain_rel_eps) && gain > best_gain) {
            best_gain = gain; best_leaf = li; best_axis = 0; best_cut_a = a;
            best_gl = gl; best_hl = hl; best_cl = cl;
            best_gr = gr; best_hr = hr; best_cr = cr;
          }
        }
      }

      if (lf.b0 < lf.b1) {
        for (int32_t b = lf.b0; b <= lf.b1; ++b) {
          double sg = 0.0, sh = 0.0;
          int64_t sc = 0;
          for (int32_t a = lf.a0; a <= lf.a1; ++a) {
            const int32_t idx = a * bb + b;
            sg += static_cast<double>(hg[idx]);
            sh += static_cast<double>(hh[idx]);
            sc += static_cast<int64_t>(hc[idx]);
          }
          col_g[b] = sg; col_h[b] = sh; col_c[b] = sc;
        }
        suf_g[lf.b1 + 1] = 0.0; suf_h[lf.b1 + 1] = 0.0; suf_c[lf.b1 + 1] = 0;
        for (int32_t b = lf.b1; b >= lf.b0; --b) {
          suf_g[b] = suf_g[b + 1] + col_g[b];
          suf_h[b] = suf_h[b + 1] + col_h[b];
          suf_c[b] = suf_c[b + 1] + col_c[b];
        }
        double gl = 0.0, hl = 0.0;
        int64_t cl = 0;
        for (int32_t b = lf.b0; b < lf.b1; ++b) {
          gl += col_g[b]; hl += col_h[b]; cl += col_c[b];
          const double gr = suf_g[b + 1];
          const double hr = suf_h[b + 1];
          const int64_t cr = suf_c[b + 1];
          if (cl < min_cnt_i64 || cr < min_cnt_i64) continue;
          if (hl < min_hessian_leaf || hr < min_hessian_leaf) continue;
          if (hl + l2_reg <= kMinDenom || hr + l2_reg <= kMinDenom) continue;
          const double child_obj = (gl * gl) / (hl + l2_reg) + (gr * gr) / (hr + l2_reg);
          const double gain = child_obj - parent_obj;
          if (DevIsSignificantGain(gain, parent_obj, child_obj, gain_rel_eps) && gain > best_gain) {
            best_gain = gain; best_leaf = li; best_axis = 1; best_cut_b = b;
            best_gl = gl; best_hl = hl; best_cl = cl;
            best_gr = gr; best_hr = hr; best_cr = cr;
          }
        }
      }
    }

    if (best_leaf < 0 && allow_quad) {
      for (int32_t li = 0; li < num_leaves; ++li) {
        const DevLeaf2D& lf = leaves[li];
        if (lf.a0 >= lf.a1 || lf.b0 >= lf.b1 || lf.cnt < int64_t{4} * min_cnt_i64) continue;
        const double parent_obj = (lf.g * lf.g) / (lf.h + l2_reg);
        const int32_t ha = lf.a1 - lf.a0 + 1;
        const int32_t hb = lf.b1 - lf.b0 + 1;
        for (int32_t da = 0; da < ha; ++da) {
          double rg = 0.0, rh = 0.0;
          int64_t rc = 0;
          for (int32_t db = 0; db < hb; ++db) {
            const int32_t idx = (lf.a0 + da) * bb + (lf.b0 + db);
            rg += static_cast<double>(hg[idx]);
            rh += static_cast<double>(hh[idx]);
            rc += static_cast<int64_t>(hc[idx]);
            const int32_t p = da * hb + db;
            pg[p] = rg + (da > 0 ? pg[(da - 1) * hb + db] : 0.0);
            ph[p] = rh + (da > 0 ? ph[(da - 1) * hb + db] : 0.0);
            pc[p] = static_cast<PrefixCntT>(
                rc + (da > 0 ? static_cast<int64_t>(pc[(da - 1) * hb + db]) : 0));
          }
        }
        const double tot_g = pg[(ha - 1) * hb + (hb - 1)];
        const double tot_h = ph[(ha - 1) * hb + (hb - 1)];
        const int64_t tot_c = static_cast<int64_t>(pc[(ha - 1) * hb + (hb - 1)]);

        for (int32_t da = 0; da < ha - 1; ++da) {
          const double g_top = pg[da * hb + (hb - 1)];
          const double h_top = ph[da * hb + (hb - 1)];
          const int64_t c_top = static_cast<int64_t>(pc[da * hb + (hb - 1)]);
          for (int32_t db = 0; db < hb - 1; ++db) {
            const int32_t p = da * hb + db;
            double g_tl = pg[p], h_tl = ph[p];
            int64_t c_tl = static_cast<int64_t>(pc[p]);
            double g_tr = g_top - g_tl, h_tr = h_top - h_tl;
            int64_t c_tr = c_top - c_tl;
            const double g_left = pg[(ha - 1) * hb + db];
            const double h_left = ph[(ha - 1) * hb + db];
            const int64_t c_left = static_cast<int64_t>(pc[(ha - 1) * hb + db]);
            double g_bl = g_left - g_tl, h_bl = h_left - h_tl;
            int64_t c_bl = c_left - c_tl;
            double g_br = tot_g - g_top - g_bl, h_br = tot_h - h_top - h_bl;
            int64_t c_br = tot_c - c_top - c_bl;

            if (c_tl < min_cnt_i64 || c_tr < min_cnt_i64 ||
                c_bl < min_cnt_i64 || c_br < min_cnt_i64) {
              continue;
            }
            const int32_t ca = lf.a0 + da;
            const int32_t cb = lf.b0 + db;
            if (h_tr <= 1e-12 * tot_h) sum_box(lf.a0, ca, cb + 1, lf.b1, &g_tr, &h_tr, &c_tr);
            if (h_bl <= 1e-12 * tot_h) sum_box(ca + 1, lf.a1, lf.b0, cb, &g_bl, &h_bl, &c_bl);
            if (h_br <= 1e-12 * tot_h) sum_box(ca + 1, lf.a1, cb + 1, lf.b1, &g_br, &h_br, &c_br);

            if (h_tl < min_hessian_leaf || h_tr < min_hessian_leaf ||
                h_bl < min_hessian_leaf || h_br < min_hessian_leaf) {
              continue;
            }
            if (h_tl + l2_reg <= kMinDenom || h_tr + l2_reg <= kMinDenom ||
                h_bl + l2_reg <= kMinDenom || h_br + l2_reg <= kMinDenom) {
              continue;
            }
            const double child_obj = (g_tl * g_tl) / (h_tl + l2_reg) +
                                     (g_tr * g_tr) / (h_tr + l2_reg) +
                                     (g_bl * g_bl) / (h_bl + l2_reg) +
                                     (g_br * g_br) / (h_br + l2_reg);
            const double gain = child_obj - parent_obj;
            if (DevIsSignificantGain(gain, parent_obj, child_obj, gain_rel_eps) && gain > best_gain) {
              best_gain = gain; best_leaf = li; best_axis = 2;
              best_cut_a = ca; best_cut_b = cb;
              q_g[0] = g_tl; q_h[0] = h_tl; q_c[0] = c_tl;
              q_g[1] = g_tr; q_h[1] = h_tr; q_c[1] = c_tr;
              q_g[2] = g_bl; q_h[2] = h_bl; q_c[2] = c_bl;
              q_g[3] = g_br; q_h[3] = h_br; q_c[3] = c_br;
            }
          }
        }
      }
    }

    if (best_leaf < 0) break;
    did_split = true;

    DevLeaf2D parent = leaves[best_leaf];
    if (best_axis == 2) {
      DevLeaf2D tl = parent;
      tl.a1 = best_cut_a; tl.b1 = best_cut_b;
      tl.g = q_g[0]; tl.h = q_h[0]; tl.cnt = q_c[0];
      tl.val = -q_g[0] / (q_h[0] + l2_reg);

      DevLeaf2D tr = parent;
      tr.a1 = best_cut_a; tr.b0 = best_cut_b + 1;
      tr.g = q_g[1]; tr.h = q_h[1]; tr.cnt = q_c[1];
      tr.val = -q_g[1] / (q_h[1] + l2_reg);

      DevLeaf2D bl = parent;
      bl.a0 = best_cut_a + 1; bl.b1 = best_cut_b;
      bl.g = q_g[2]; bl.h = q_h[2]; bl.cnt = q_c[2];
      bl.val = -q_g[2] / (q_h[2] + l2_reg);

      DevLeaf2D br = parent;
      br.a0 = best_cut_a + 1; br.b0 = best_cut_b + 1;
      br.g = q_g[3]; br.h = q_h[3]; br.cnt = q_c[3];
      br.val = -q_g[3] / (q_h[3] + l2_reg);

      leaves[best_leaf] = tl;
      leaves[num_leaves++] = tr;
      leaves[num_leaves++] = bl;
      leaves[num_leaves++] = br;
    } else {
      DevLeaf2D lc = parent;
      DevLeaf2D rc = parent;
      if (best_axis == 0) {
        lc.a1 = best_cut_a;
        rc.a0 = best_cut_a + 1;
      } else {
        lc.b1 = best_cut_b;
        rc.b0 = best_cut_b + 1;
      }
      lc.g = best_gl; lc.h = best_hl; lc.cnt = best_cl;
      lc.val = -best_gl / (best_hl + l2_reg);
      rc.g = best_gr; rc.h = best_hr; rc.cnt = best_cr;
      rc.val = -best_gr / (best_hr + l2_reg);
      leaves[best_leaf] = lc;
      leaves[num_leaves++] = rc;
    }
  }
  return did_split ? num_leaves : 0;
}

// General 2D tree fitter using __shared__ memory (zero large local stack!)
__global__ void EBMFit2DTreeKernel(const double* hist_g,
                                   const double* hist_h,
                                   const dev_ull_t* hist_c,
                                   const int32_t* bag_active,
                                   int32_t num_bags,
                                   int32_t num_score_cols,
                                   int32_t bins_a,
                                   int32_t bb,
                                   int32_t cell_offset,
                                   int32_t total_inter_cells,
                                   int32_t max_leaves,
                                   int32_t min_samples_leaf,
                                   double min_hessian_leaf,
                                   double l2_reg,
                                   double learning_rate,
                                   double* out_delta,
                                   double* cur_shapes) {
  const int32_t bag = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (bag >= num_bags || c >= num_score_cols) return;

  __shared__ DevLeaf2D sh_leaves[256];
  __shared__ double sh_pg[1024];
  __shared__ double sh_ph[1024];
  __shared__ int64_t sh_pc[1024];
  __shared__ double sh_row_g[32];
  __shared__ double sh_row_h[32];
  __shared__ int64_t sh_row_c[32];
  __shared__ double sh_col_g[32];
  __shared__ double sh_col_h[32];
  __shared__ int64_t sh_col_c[32];
  __shared__ int32_t sh_num_leaves;

  const int32_t cells = bins_a * bb;
  const int64_t bc = static_cast<int64_t>(bag) * num_score_cols + c;
  double* delta = out_delta + bc * 1024;
  for (int32_t idx = threadIdx.x; idx < cells; idx += blockDim.x) {
    delta[idx] = 0.0;
  }
  __syncthreads();
  if (bag_active[bag] == 0) return;

  const double* hg = hist_g + bc * 1024;
  const double* hh = hist_h + bc * 1024;
  const dev_ull_t* hc = hist_c + static_cast<int64_t>(bag) * 1024;

  if (threadIdx.x == 0) {
    sh_num_leaves = Solve2DTreeDevice<double, dev_ull_t, int64_t>(
        hg, hh, hc, bins_a, bb, max_leaves, min_samples_leaf,
        min_hessian_leaf, l2_reg, sh_leaves, sh_pg, sh_ph, sh_pc,
        sh_row_g, sh_row_h, sh_row_c, sh_col_g, sh_col_h, sh_col_c);
  }
  __syncthreads();

  if (sh_num_leaves > 0) {
    double* sh = cur_shapes + bc * total_inter_cells + cell_offset;
    for (int32_t idx = threadIdx.x; idx < cells; idx += blockDim.x) {
      const int32_t a = idx / bb;
      const int32_t b = idx % bb;
      for (int32_t li = 0; li < sh_num_leaves; ++li) {
        const DevLeaf2D lf = sh_leaves[li];
        if (a >= lf.a0 && a <= lf.a1 && b >= lf.b0 && b <= lf.b1) {
          const double step = learning_rate * lf.val;
          if (isfinite(step)) {
            delta[idx] = step;
            sh[idx] += step;
          }
          break;
        }
      }
    }
  }
}

// ============================================================================
// GPU Inference & Local Explanation Kernel
// ============================================================================

__device__ inline uint8_t DevMapValueToMainBin(const double* edges,
                                               int32_t edge_off,
                                               int32_t edge_len,
                                               int32_t num_main_bins,
                                               int8_t is_cat,
                                               float raw_val) {
  const double v = static_cast<double>(raw_val);
  const int32_t valid_bins = num_main_bins - 1;
  if (valid_bins <= 0 || isnan(v)) {
    return static_cast<uint8_t>(valid_bins);
  }
  const double* e = edges + edge_off;
  if (is_cat == 0) {
    int32_t lo = 0;
    int32_t hi = edge_len;
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (e[mid] <= v) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return static_cast<uint8_t>(lo < valid_bins ? lo : (valid_bins - 1));
  }
  if (!isfinite(v)) {
    return static_cast<uint8_t>(valid_bins);
  }
  const double rounded = rint(v);
  if (fabs(v - rounded) > 1e-6) {
    return static_cast<uint8_t>(valid_bins);
  }
  int32_t lo = 0;
  int32_t hi = edge_len;
  while (lo < hi) {
    const int32_t mid = (lo + hi) >> 1;
    if (e[mid] < rounded) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo < edge_len && e[lo] == rounded) {
    return static_cast<uint8_t>(lo);
  }
  return static_cast<uint8_t>(valid_bins);
}

__global__ void EBMPredictOrExplainKernel(const float* data_row_major,
                                          int64_t nrow,
                                          int32_t ncol,
                                          int32_t num_terms,
                                          int32_t num_score_cols,
                                          int32_t objective,
                                          int32_t raw_score,
                                          int32_t explain_local,
                                          const double* intercept,
                                          const double* all_edges,
                                          const int32_t* edge_offsets,
                                          const int32_t* edge_lens,
                                          const int32_t* num_main_bins,
                                          const int8_t* is_cat,
                                          const uint8_t* all_main_to_inter,
                                          const int32_t* map_offsets,
                                          const int32_t* term_f0,
                                          const int32_t* term_f1,
                                          const int32_t* term_b1,
                                          const int32_t* term_score_offsets,
                                          const double* all_term_scores,
                                          double* out_buf) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= nrow) return;

  const float* row = data_row_major + r * ncol;
  if (explain_local != 0) {
    double* out_r = out_buf + r * num_terms * num_score_cols;
    for (int32_t t = 0; t < num_terms; ++t) {
      const int32_t f0 = term_f0[t];
      const int32_t f1 = term_f1[t];
      const uint8_t b0 = DevMapValueToMainBin(all_edges, edge_offsets[f0], edge_lens[f0],
                                              num_main_bins[f0], is_cat[f0], row[f0]);
      int32_t cell = 0;
      if (f1 < 0) {
        cell = static_cast<int32_t>(b0);
      } else {
        const uint8_t b1 = DevMapValueToMainBin(all_edges, edge_offsets[f1], edge_lens[f1],
                                                num_main_bins[f1], is_cat[f1], row[f1]);
        const uint8_t i0 = all_main_to_inter[map_offsets[f0] + b0];
        const uint8_t i1 = all_main_to_inter[map_offsets[f1] + b1];
        cell = static_cast<int32_t>(i0) * term_b1[t] + static_cast<int32_t>(i1);
      }
      const double* sc =
          all_term_scores + (static_cast<int64_t>(term_score_offsets[t]) + cell) * num_score_cols;
      double* dst = out_r + static_cast<int64_t>(t) * num_score_cols;
      for (int32_t c = 0; c < num_score_cols; ++c) {
        dst[c] = sc[c];
      }
    }
    return;
  }

  double* out_r = out_buf + r * num_score_cols;
  for (int32_t c = 0; c < num_score_cols; ++c) {
    out_r[c] = intercept[c];
  }
  for (int32_t t = 0; t < num_terms; ++t) {
    const int32_t f0 = term_f0[t];
    const int32_t f1 = term_f1[t];
    const uint8_t b0 = DevMapValueToMainBin(all_edges, edge_offsets[f0], edge_lens[f0],
                                            num_main_bins[f0], is_cat[f0], row[f0]);
    int32_t cell = 0;
    if (f1 < 0) {
      cell = static_cast<int32_t>(b0);
    } else {
      const uint8_t b1 = DevMapValueToMainBin(all_edges, edge_offsets[f1], edge_lens[f1],
                                              num_main_bins[f1], is_cat[f1], row[f1]);
      const uint8_t i0 = all_main_to_inter[map_offsets[f0] + b0];
      const uint8_t i1 = all_main_to_inter[map_offsets[f1] + b1];
      cell = static_cast<int32_t>(i0) * term_b1[t] + static_cast<int32_t>(i1);
    }
    const double* sc =
        all_term_scores + (static_cast<int64_t>(term_score_offsets[t]) + cell) * num_score_cols;
    for (int32_t c = 0; c < num_score_cols; ++c) {
      out_r[c] += sc[c];
    }
  }

  if (raw_score == 0) {
    if (objective == 1) {
      out_r[0] = DevSigmoid(out_r[0]);
    } else if (objective == 2) {
      double max_s = out_r[0];
      for (int32_t c = 1; c < num_score_cols; ++c) {
        if (out_r[c] > max_s) max_s = out_r[c];
      }
      double sum_e = 0.0;
      for (int32_t c = 0; c < num_score_cols; ++c) {
        out_r[c] = exp(out_r[c] - max_s);
        sum_e += out_r[c];
      }
      const double inv = 1.0 / sum_e;
      for (int32_t c = 0; c < num_score_cols; ++c) {
        out_r[c] *= inv;
      }
    }
  }
}

// ============================================================================
// Single-Launch Fused Persistent-Bag Kernels (C == 1, nrow <= 262144)
//   - Full FP64 scores, labels, weights, deltas, prefix sums, and shape tables
//     (exact on large-offset targets like y = 1e8 + {0, 1}!)
//   - Native single-cycle FP32/uint32 shared-memory histogram accumulation
//   - Parallel prefix scan, exact Fisher -G/H, 4-quadrant XOR 2D splits
// ============================================================================

__global__ __launch_bounds__(kPersistThreads, 1) void EBMPersistentMainEffectsScalarKernel(
    const uint8_t* x_main_col_major,
    const int32_t* round_orders,
    const int32_t* num_main_bins,
    const int32_t* main_bin_offsets,
    const int8_t* is_categorical,
    const int8_t* monotone_constraints,
    const double* labels,
    const double* weights,
    const uint8_t* bag_is_train,
    const double* bag_init_scores,
    int64_t nrow,
    int32_t num_active_feats,
    int32_t total_main_bins,
    int32_t num_bags,
    int32_t max_rounds,
    int32_t objective,
    int32_t max_leaves,
    int32_t min_samples_leaf,
    double min_hessian_leaf,
    double l2_reg,
    double learning_rate,
    int32_t use_early_stop,
    int32_t patience,
    double* scores_all,
    double* cur_shapes_all,
    double* best_shapes_all,
    int32_t* out_best_rounds) {
  const int32_t bag = static_cast<int32_t>(blockIdx.x);
  if (bag >= num_bags) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  __shared__ float sh_g[256];
  __shared__ float sh_h[256];
  __shared__ uint32_t sh_c[256];
  __shared__ double sh_delta[256];
  __shared__ double sh_pref_g[257];
  __shared__ double sh_pref_h[257];
  __shared__ int64_t sh_pref_c[257];
  __shared__ double sh_scan_g[256];
  __shared__ double sh_scan_h[256];
  __shared__ int64_t sh_scan_c[256];
  __shared__ int32_t sh_order[256];
  __shared__ int32_t sh_bin_leaf[256];
  __shared__ double sh_red_gain[256];
  __shared__ uint64_t sh_red_key[256];
  __shared__ double sh_red_vl[256];
  __shared__ double sh_red_vr[256];
  __shared__ DevLeaf1D sh_leaves[kPersistMaxLeaves];
  __shared__ double sh_vl[kPersistThreads];
  __shared__ int32_t sh_num_leaves;
  __shared__ int32_t sh_can_split;
  __shared__ int32_t sh_did_split;
  __shared__ int32_t sh_miss_leaf;
  __shared__ int32_t sh_split_leaf;
  __shared__ int32_t sh_split_s;
  __shared__ int32_t sh_split_mode;
  __shared__ int32_t sh_new_leaf_idx;
  __shared__ int32_t sh_stop_bag;
  __shared__ int32_t sh_bag_es_enabled;
  __shared__ double sh_best_val_loss;
  __shared__ double sh_val_w_sum;
  __shared__ int32_t sh_best_round;
  __shared__ int32_t sh_no_improve;
  __shared__ int32_t sh_improved;

  double* s_bag = scores_all + static_cast<int64_t>(bag) * nrow;
  const uint8_t* is_train = bag_is_train + static_cast<int64_t>(bag) * nrow;
  double* cur_shape = cur_shapes_all + static_cast<int64_t>(bag) * total_main_bins;
  double* best_shape = best_shapes_all + static_cast<int64_t>(bag) * total_main_bins;

  const double init_v = bag_init_scores[bag];
  double local_vl = 0.0;
  double local_vw = 0.0;
  for (int64_t r = tid; r < nrow; r += kPersistThreads) {
    s_bag[r] = init_v;
    if (use_early_stop != 0 && is_train[r] == 0) {
      const double w = (weights != nullptr) ? weights[r] : 1.0;
      if (w > 0.0) {
        local_vw += w;
        if (objective == 0) {
          const double diff = init_v - labels[r];
          local_vl += w * 0.5 * diff * diff;
        } else {
          local_vl += w * DevBinaryLogLoss(init_v, labels[r]);
        }
      }
    }
  }
  for (int32_t i = tid; i < total_main_bins; i += kPersistThreads) {
    cur_shape[i] = 0.0;
    best_shape[i] = 0.0;
  }
  if (use_early_stop != 0) {
    sh_vl[tid] = local_vl;
    __syncthreads();
    for (int32_t off = kPersistThreads >> 1; off > 0; off >>= 1) {
      if (tid < off) sh_vl[tid] += sh_vl[tid + off];
      __syncthreads();
    }
    const double init_vl_sum = sh_vl[0];
    __syncthreads();
    sh_vl[tid] = local_vw;
    __syncthreads();
    for (int32_t off = kPersistThreads >> 1; off > 0; off >>= 1) {
      if (tid < off) sh_vl[tid] += sh_vl[tid + off];
      __syncthreads();
    }
    if (tid == 0) {
      sh_val_w_sum = sh_vl[0];
      sh_bag_es_enabled = (sh_val_w_sum > 0.0) ? 1 : 0;
      sh_best_val_loss = (sh_val_w_sum > 0.0) ? (init_vl_sum / sh_val_w_sum) : 0.0;
      sh_best_round = 0;
      sh_no_improve = 0;
      sh_stop_bag = 0;
    }
  } else {
    if (tid == 0) {
      sh_bag_es_enabled = 0;
      sh_best_round = max_rounds;
      sh_stop_bag = 0;
    }
  }
  __syncthreads();

  const int64_t min_cnt_i64 = static_cast<int64_t>(min_samples_leaf);
  const int64_t two_min_cnt = int64_t{2} * min_cnt_i64;

  for (int32_t round = 0; round < max_rounds; ++round) {
    if (sh_stop_bag != 0) break;
    const int32_t* ord =
        round_orders + static_cast<int64_t>(round) * static_cast<int64_t>(num_active_feats);

    const int32_t f0 = ord[0];
    const int32_t b0 = num_main_bins[f0];
    const uint8_t* x0 = x_main_col_major + static_cast<int64_t>(f0) * nrow;
    if (tid < b0) {
      sh_g[tid] = 0.0f;
      sh_h[tid] = 0.0f;
      sh_c[tid] = 0U;
    }
    __syncthreads();
    for (int64_t r = tid; r < nrow; r += kPersistThreads) {
      if (is_train[r] == 0) continue;
      const double w = (weights != nullptr) ? weights[r] : 1.0;
      if (w <= 0.0) continue;
      const uint8_t b = x0[r];
      const double s = s_bag[r];
      float g = 0.0f;
      float h = 0.0f;
      if (objective == 0) {
        g = static_cast<float>(w * (s - labels[r]));
        h = static_cast<float>(w);
      } else {
        const float p = DevSigmoidF(static_cast<float>(s));
        g = static_cast<float>(w) * (p - static_cast<float>(labels[r]));
        const float ph = p * (1.0f - p);
        h = static_cast<float>(w) * (ph > 1e-16f ? ph : 1e-16f);
      }
      atomicAdd(&sh_g[b], g);
      atomicAdd(&sh_h[b], h);
      atomicAdd(&sh_c[b], 1U);
    }
    __syncthreads();

    for (int32_t step = 0; step < num_active_feats; ++step) {
      const int32_t f = ord[step];
      const int32_t B = num_main_bins[f];
      const int32_t valid_bins = B - 1;
      const int32_t miss_bin = valid_bins;
      const int8_t is_cat = is_categorical[f];
      const int8_t mono = monotone_constraints[f];
      const int32_t f_off = main_bin_offsets[f];
      const uint8_t* x_curr = x_main_col_major + static_cast<int64_t>(f) * nrow;

      if (is_cat == 0 || valid_bins <= 1) {
        if (tid < valid_bins) sh_order[tid] = tid;
      } else if (tid == 0) {
        // Exact unregularized Fisher ordering (-G_i / H_i)
        for (int32_t i = 0; i < valid_bins; ++i) {
          sh_order[i] = i;
          const double hi = static_cast<double>(sh_h[i]);
          sh_red_vl[i] = (sh_c[i] > 0U && hi > kMinDenom)
                             ? (-static_cast<double>(sh_g[i]) / hi)
                             : 0.0;
        }
        for (int32_t i = 1; i < valid_bins; ++i) {
          const int32_t key_id = sh_order[i];
          const bool p_key = (sh_c[key_id] > 0U);
          const double v_key = sh_red_vl[key_id];
          int32_t j = i - 1;
          while (j >= 0) {
            const int32_t cur_id = sh_order[j];
            const bool p_cur = (sh_c[cur_id] > 0U);
            bool swap_needed = false;
            if (p_key != p_cur) {
              swap_needed = p_key;
            } else if (v_key != sh_red_vl[cur_id]) {
              swap_needed = (v_key < sh_red_vl[cur_id]);
            } else {
              swap_needed = (key_id < cur_id);
            }
            if (!swap_needed) break;
            sh_order[j + 1] = cur_id;
            --j;
          }
          sh_order[j + 1] = key_id;
        }
      }
      if (tid < B) sh_delta[tid] = 0.0;
      __syncthreads();

      if (tid < valid_bins) {
        const int32_t b = sh_order[tid];
        sh_scan_g[tid] = static_cast<double>(sh_g[b]);
        sh_scan_h[tid] = static_cast<double>(sh_h[b]);
        sh_scan_c[tid] = static_cast<int64_t>(sh_c[b]);
      } else if (tid < 256) {
        sh_scan_g[tid] = 0.0;
        sh_scan_h[tid] = 0.0;
        sh_scan_c[tid] = 0;
      }
      __syncthreads();
      for (int32_t offset = 1; offset < valid_bins; offset <<= 1) {
        double vg = 0.0, vh = 0.0;
        int64_t vc = 0;
        if (tid < valid_bins && tid >= offset) {
          vg = sh_scan_g[tid - offset];
          vh = sh_scan_h[tid - offset];
          vc = sh_scan_c[tid - offset];
        }
        __syncthreads();
        if (tid < valid_bins && tid >= offset) {
          sh_scan_g[tid] += vg;
          sh_scan_h[tid] += vh;
          sh_scan_c[tid] += vc;
        }
        __syncthreads();
      }
      if (tid == 0) {
        sh_pref_g[0] = 0.0;
        sh_pref_h[0] = 0.0;
        sh_pref_c[0] = 0;
      }
      if (tid < valid_bins) {
        sh_pref_g[tid + 1] = sh_scan_g[tid];
        sh_pref_h[tid + 1] = sh_scan_h[tid];
        sh_pref_c[tid + 1] = sh_scan_c[tid];
        sh_bin_leaf[tid] = 0;
      }
      __syncthreads();

      const int64_t miss_c = static_cast<int64_t>(sh_c[miss_bin]);
      const double miss_g = static_cast<double>(sh_g[miss_bin]);
      const double miss_h = static_cast<double>(sh_h[miss_bin]);
      const bool miss_present = (miss_c > 0);
      if (tid == 0) {
        sh_did_split = 0;
        sh_num_leaves = 1;
        sh_miss_leaf = miss_present ? 0 : -1;
        if (valid_bins > 0 && max_leaves >= 2) {
          DevLeaf1D root{};
          root.lo = 0;
          root.hi = valid_bins - 1;
          root.has_missing = miss_present ? 1 : 0;
          root.missing_only = 0;
          root.g = sh_pref_g[valid_bins] + (miss_present ? miss_g : 0.0);
          root.h = sh_pref_h[valid_bins] + (miss_present ? miss_h : 0.0);
          root.cnt = sh_pref_c[valid_bins] + (miss_present ? miss_c : 0);
          root.bound_lo = -1e300;
          root.bound_hi = 1e300;
          root.val = (root.h + l2_reg > kMinDenom) ? (-root.g / (root.h + l2_reg)) : 0.0;
          sh_leaves[0] = root;
          sh_can_split =
              (root.cnt >= two_min_cnt && root.h >= 2.0 * min_hessian_leaf &&
               root.h + l2_reg > kMinDenom && isfinite(root.val))
                  ? 1
                  : 0;
        } else {
          sh_can_split = 0;
        }
      }
      __syncthreads();

      while (sh_can_split != 0 && sh_num_leaves < max_leaves) {
        if (tid < 256) {
          double best_g = 0.0;
          uint64_t best_k = ~0ULL;
          double best_vl = 0.0;
          double best_vr = 0.0;

          if (tid < valid_bins) {
            const int32_t li = sh_bin_leaf[tid];
            const DevLeaf1D lf = sh_leaves[li];
            if (lf.missing_only == 0 && lf.cnt >= two_min_cnt) {
              const double parent_obj = DevLeafObj(lf.g, lf.h, l2_reg, lf.val);
              if (tid < lf.hi && sh_c[sh_order[tid]] > 0U) {
                double gl0 = sh_pref_g[tid + 1] - sh_pref_g[lf.lo];
                double hl0 = sh_pref_h[tid + 1] - sh_pref_h[lf.lo];
                const int64_t cl0 = sh_pref_c[tid + 1] - sh_pref_c[lf.lo];
                double gr0 = sh_pref_g[lf.hi + 1] - sh_pref_g[tid + 1];
                double hr0 = sh_pref_h[lf.hi + 1] - sh_pref_h[tid + 1];
                const int64_t cr0 = sh_pref_c[lf.hi + 1] - sh_pref_c[tid + 1];

                if (cl0 > 0 && hl0 <= 1e-12 * lf.h) {
                  gl0 = 0.0; hl0 = 0.0;
                  for (int32_t i = lf.lo; i <= tid; ++i) {
                    gl0 += static_cast<double>(sh_g[sh_order[i]]);
                    hl0 += static_cast<double>(sh_h[sh_order[i]]);
                  }
                }
                if (cr0 > 0 && hr0 <= 1e-12 * lf.h) {
                  gr0 = 0.0; hr0 = 0.0;
                  for (int32_t i = tid + 1; i <= lf.hi; ++i) {
                    gr0 += static_cast<double>(sh_g[sh_order[i]]);
                    hr0 += static_cast<double>(sh_h[sh_order[i]]);
                  }
                }

                const int32_t modes[2] = {lf.has_missing != 0 ? 1 : 0,
                                          lf.has_missing != 0 ? 2 : -1};
                for (int m_idx = 0; m_idx < 2; ++m_idx) {
                  const int32_t mode = modes[m_idx];
                  if (mode < 0) continue;
                  const double gl = gl0 + (mode == 1 ? miss_g : 0.0);
                  const double hl = hl0 + (mode == 1 ? miss_h : 0.0);
                  const int64_t cl = cl0 + (mode == 1 ? miss_c : 0);
                  const double gr = gr0 + (mode == 2 ? miss_g : 0.0);
                  const double hr = hr0 + (mode == 2 ? miss_h : 0.0);
                  const int64_t cr = cr0 + (mode == 2 ? miss_c : 0);
                  if (cl < min_cnt_i64 || cr < min_cnt_i64) continue;
                  if (hl < min_hessian_leaf || hr < min_hessian_leaf) continue;
                  if (hl + l2_reg <= kMinDenom || hr + l2_reg <= kMinDenom) continue;
                  const double vl = DevClamp(-gl / (hl + l2_reg), lf.bound_lo, lf.bound_hi);
                  const double vr = DevClamp(-gr / (hr + l2_reg), lf.bound_lo, lf.bound_hi);
                  if (!isfinite(vl) || !isfinite(vr)) continue;
                  if (mono > 0 && vl > vr) continue;
                  if (mono < 0 && vl < vr) continue;
                  const double child_obj = DevLeafObj(gl, hl, l2_reg, vl) +
                                           DevLeafObj(gr, hr, l2_reg, vr);
                  const double gain = child_obj - parent_obj;
                  const uint64_t key = (static_cast<uint64_t>(li) << 12) |
                                       (static_cast<uint64_t>(tid) << 2) |
                                       static_cast<uint64_t>(mode);
                  if (DevIsSignificantGain(gain, parent_obj, child_obj, kSplitGainRelEps) &&
                      (gain > best_g || (gain == best_g && key < best_k && best_k != ~0ULL))) {
                    best_g = gain; best_k = key; best_vl = vl; best_vr = vr;
                  }
                }
              }
              if (tid == lf.hi && lf.has_missing != 0) {
                double gl = sh_pref_g[lf.hi + 1] - sh_pref_g[lf.lo];
                double hl = sh_pref_h[lf.hi + 1] - sh_pref_h[lf.lo];
                const int64_t cl = sh_pref_c[lf.hi + 1] - sh_pref_c[lf.lo];
                if (cl > 0 && hl <= 1e-12 * lf.h) {
                  gl = 0.0; hl = 0.0;
                  for (int32_t i = lf.lo; i <= lf.hi; ++i) {
                    gl += static_cast<double>(sh_g[sh_order[i]]);
                    hl += static_cast<double>(sh_h[sh_order[i]]);
                  }
                }
                if (cl >= min_cnt_i64 && miss_c >= min_cnt_i64 &&
                    hl >= min_hessian_leaf && miss_h >= min_hessian_leaf &&
                    hl + l2_reg > kMinDenom && miss_h + l2_reg > kMinDenom) {
                  const double vl = DevClamp(-gl / (hl + l2_reg), lf.bound_lo, lf.bound_hi);
                  const double vr = -miss_g / (miss_h + l2_reg);
                  if (isfinite(vl) && isfinite(vr)) {
                    const double child_obj = DevLeafObj(gl, hl, l2_reg, vl) +
                                             DevLeafObj(miss_g, miss_h, l2_reg, vr);
                    const double gain = child_obj - parent_obj;
                    const uint64_t key = (static_cast<uint64_t>(li) << 12) |
                                         (static_cast<uint64_t>(lf.hi) << 2) | 3ULL;
                    if (DevIsSignificantGain(gain, parent_obj, child_obj, kSplitGainRelEps) &&
                        (gain > best_g || (gain == best_g && key < best_k && best_k != ~0ULL))) {
                      best_g = gain; best_k = key; best_vl = vl; best_vr = vr;
                    }
                  }
                }
              }
            }
          }
          sh_red_gain[tid] = best_g;
          sh_red_key[tid] = best_k;
          sh_red_vl[tid] = best_vl;
          sh_red_vr[tid] = best_vr;
        }
        __syncthreads();

        for (int32_t off = 128; off > 0; off >>= 1) {
          if (tid < off) {
            const uint64_t k2 = sh_red_key[tid + off];
            if (k2 != ~0ULL) {
              const uint64_t k1 = sh_red_key[tid];
              const double g2 = sh_red_gain[tid + off];
              const double g1 = sh_red_gain[tid];
              if (k1 == ~0ULL || g2 > g1 || (g2 == g1 && k2 < k1)) {
                sh_red_gain[tid] = g2;
                sh_red_key[tid] = k2;
                sh_red_vl[tid] = sh_red_vl[tid + off];
                sh_red_vr[tid] = sh_red_vr[tid + off];
              }
            }
          }
          __syncthreads();
        }

        if (tid == 0) {
          const uint64_t win_k = sh_red_key[0];
          if (win_k == ~0ULL) {
            sh_can_split = 0;
          } else {
            const int32_t best_leaf = static_cast<int32_t>(win_k >> 12);
            const int32_t best_s = static_cast<int32_t>((win_k >> 2) & 0x3FFULL);
            const int32_t best_mode = static_cast<int32_t>(win_k & 3ULL);
            const double bvl = sh_red_vl[0];
            const double bvr = sh_red_vr[0];
            const DevLeaf1D parent = sh_leaves[best_leaf];
            DevLeaf1D lc{};
            DevLeaf1D rc{};
            const int32_t new_idx = sh_num_leaves;

            if (best_mode == 3) {
              lc.lo = parent.lo; lc.hi = parent.hi;
              lc.has_missing = 0; lc.missing_only = 0;
              lc.g = sh_pref_g[parent.hi + 1] - sh_pref_g[parent.lo];
              lc.h = sh_pref_h[parent.hi + 1] - sh_pref_h[parent.lo];
              lc.cnt = sh_pref_c[parent.hi + 1] - sh_pref_c[parent.lo];
              lc.bound_lo = parent.bound_lo; lc.bound_hi = parent.bound_hi;
              lc.val = bvl;

              rc.lo = 0; rc.hi = -1;
              rc.has_missing = 1; rc.missing_only = 1;
              rc.g = miss_g; rc.h = miss_h; rc.cnt = miss_c;
              rc.bound_lo = -1e300; rc.bound_hi = 1e300;
              rc.val = bvr;
              sh_miss_leaf = new_idx;
            } else {
              lc.lo = parent.lo; lc.hi = best_s;
              lc.has_missing = (best_mode == 1) ? 1 : 0;
              lc.missing_only = 0;
              lc.g = (sh_pref_g[best_s + 1] - sh_pref_g[parent.lo]) +
                     (lc.has_missing != 0 ? miss_g : 0.0);
              lc.h = (sh_pref_h[best_s + 1] - sh_pref_h[parent.lo]) +
                     (lc.has_missing != 0 ? miss_h : 0.0);
              lc.cnt = (sh_pref_c[best_s + 1] - sh_pref_c[parent.lo]) +
                       (lc.has_missing != 0 ? miss_c : 0);
              lc.val = bvl;

              rc.lo = best_s + 1; rc.hi = parent.hi;
              rc.has_missing = (best_mode == 2) ? 1 : 0;
              rc.missing_only = 0;
              rc.g = (sh_pref_g[parent.hi + 1] - sh_pref_g[best_s + 1]) +
                     (rc.has_missing != 0 ? miss_g : 0.0);
              rc.h = (sh_pref_h[parent.hi + 1] - sh_pref_h[best_s + 1]) +
                     (rc.has_missing != 0 ? miss_h : 0.0);
              rc.cnt = (sh_pref_c[parent.hi + 1] - sh_pref_c[best_s + 1]) +
                       (rc.has_missing != 0 ? miss_c : 0);
              rc.val = bvr;

              if (rc.has_missing != 0) sh_miss_leaf = new_idx;
              if (mono > 0) {
                const double mid = 0.5 * (bvl + bvr);
                lc.bound_lo = parent.bound_lo; lc.bound_hi = mid;
                rc.bound_lo = mid; rc.bound_hi = parent.bound_hi;
              } else if (mono < 0) {
                const double mid = 0.5 * (bvl + bvr);
                lc.bound_lo = mid; lc.bound_hi = parent.bound_hi;
                rc.bound_lo = parent.bound_lo; rc.bound_hi = mid;
              } else {
                lc.bound_lo = parent.bound_lo; lc.bound_hi = parent.bound_hi;
                rc.bound_lo = parent.bound_lo; rc.bound_hi = parent.bound_hi;
              }
            }
            sh_leaves[best_leaf] = lc;
            sh_leaves[new_idx] = rc;
            sh_num_leaves = new_idx + 1;
            sh_did_split = 1;
            sh_split_leaf = best_leaf;
            sh_split_s = best_s;
            sh_split_mode = best_mode;
            sh_new_leaf_idx = new_idx;
          }
        }
        __syncthreads();

        if (sh_can_split != 0 && sh_split_mode != 3) {
          if (tid < valid_bins && tid > sh_split_s && sh_bin_leaf[tid] == sh_split_leaf) {
            sh_bin_leaf[tid] = sh_new_leaf_idx;
          }
        }
        __syncthreads();
      }

      if (sh_did_split != 0) {
        if (tid < valid_bins) {
          const int32_t b = sh_order[tid];
          if (is_cat == 0 || sh_c[b] > 0U) {
            const double step_v = learning_rate * sh_leaves[sh_bin_leaf[tid]].val;
            if (isfinite(step_v)) {
              sh_delta[b] = step_v;
              cur_shape[f_off + b] += step_v;
            }
          }
        } else if (tid == valid_bins && miss_present && sh_miss_leaf >= 0) {
          const double step_v = learning_rate * sh_leaves[sh_miss_leaf].val;
          if (isfinite(step_v)) {
            sh_delta[miss_bin] = step_v;
            cur_shape[f_off + miss_bin] += step_v;
          }
        }
      }
      __syncthreads();

      const bool is_last = (step + 1 == num_active_feats);
      const int32_t f_next = is_last ? -1 : ord[step + 1];
      const int32_t b_next = is_last ? 0 : num_main_bins[f_next];
      const uint8_t* x_next =
          is_last ? nullptr : (x_main_col_major + static_cast<int64_t>(f_next) * nrow);

      if (!is_last && tid < b_next) {
        sh_g[tid] = 0.0f;
        sh_h[tid] = 0.0f;
        sh_c[tid] = 0U;
      }
      __syncthreads();

      double r_vl = 0.0;
      const bool do_update = (sh_did_split != 0);
      const bool do_val = (is_last && sh_bag_es_enabled != 0);
      if (do_update || !is_last || do_val) {
        for (int64_t r = tid; r < nrow; r += kPersistThreads) {
          double s = s_bag[r];
          if (do_update) {
            const double dv = sh_delta[x_curr[r]];
            if (dv != 0.0) {
              s += dv;
              s_bag[r] = s;
            }
          }
          const double w = (weights != nullptr) ? weights[r] : 1.0;
          if (w <= 0.0) continue;
          if (is_train[r] != 0) {
            if (!is_last) {
              const uint8_t bn = x_next[r];
              float g = 0.0f;
              float h = 0.0f;
              if (objective == 0) {
                g = static_cast<float>(w * (s - labels[r]));
                h = static_cast<float>(w);
              } else {
                const float p = DevSigmoidF(static_cast<float>(s));
                g = static_cast<float>(w) * (p - static_cast<float>(labels[r]));
                const float ph = p * (1.0f - p);
                h = static_cast<float>(w) * (ph > 1e-16f ? ph : 1e-16f);
              }
              atomicAdd(&sh_g[bn], g);
              atomicAdd(&sh_h[bn], h);
              atomicAdd(&sh_c[bn], 1U);
            }
          } else if (do_val) {
            if (objective == 0) {
              const double diff = s - labels[r];
              r_vl += w * 0.5 * diff * diff;
            } else {
              r_vl += w * DevBinaryLogLoss(s, labels[r]);
            }
          }
        }
      }

      if (do_val) sh_vl[tid] = r_vl;
      __syncthreads();

      if (do_val) {
        for (int32_t off = kPersistThreads >> 1; off > 0; off >>= 1) {
          if (tid < off) sh_vl[tid] += sh_vl[tid + off];
          __syncthreads();
        }
        if (tid == 0) {
          const double vl = sh_vl[0] / sh_val_w_sum;
          if (DevIsValLossImproved(vl, sh_best_val_loss)) {
            sh_best_val_loss = vl;
            sh_best_round = round + 1;
            sh_no_improve = 0;
            sh_improved = 1;
          } else {
            sh_no_improve += 1;
            sh_improved = 0;
            if (sh_no_improve >= patience) {
              sh_stop_bag = 1;
            }
          }
        }
        __syncthreads();
        if (sh_improved != 0) {
          for (int32_t i = tid; i < total_main_bins; i += kPersistThreads) {
            best_shape[i] = cur_shape[i];
          }
        }
        __syncthreads();
      } else if (is_last && use_early_stop != 0 && sh_bag_es_enabled == 0) {
        // Bag had zero validation weight: mirror cur_shape into best_shape cleanly
        for (int32_t i = tid; i < total_main_bins; i += kPersistThreads) {
          best_shape[i] = cur_shape[i];
        }
        if (tid == 0) sh_best_round = round + 1;
        __syncthreads();
      }
    }
  }

  if (tid == 0) {
    out_best_rounds[bag] = sh_best_round;
  }
}

__global__ __launch_bounds__(kPersistThreads, 1) void EBMPersistentInteractionsScalarKernel(
    const uint8_t* x_main_col_major,
    const int32_t* main_bin_offsets,
    const double* bag_init_scores,
    const double* bag_main_shapes,
    const uint16_t* x_inter_pairs_col_major,
    const int32_t* round_orders,
    const int32_t* inter_bins_a,
    const int32_t* inter_bins_b,
    const int32_t* inter_cell_offsets,
    const double* labels,
    const double* weights,
    const uint8_t* bag_is_train,
    int64_t nrow,
    int32_t ncol,
    int32_t total_main_bins,
    int32_t num_inter,
    int32_t total_inter_cells,
    int32_t num_bags,
    int32_t max_rounds,
    int32_t objective,
    int32_t max_leaves,
    int32_t min_samples_leaf,
    double min_hessian_leaf,
    double l2_reg,
    double learning_rate,
    int32_t use_early_stop,
    int32_t patience,
    double* scores_all,
    double* cur_shapes_all,
    double* best_shapes_all,
    int32_t* out_best_rounds) {
  const int32_t bag = static_cast<int32_t>(blockIdx.x);
  if (bag >= num_bags) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  // Total static shared memory: 4+4+4+8+8+4+3.6+4+1.5 = ~41.1 KB (< 48 KB!)
  // sh_delta doubles as sh_pg during Solve2DTreeDevice before deltas are emitted.
  __shared__ float sh_g[1024];
  __shared__ float sh_h[1024];
  __shared__ uint32_t sh_c[1024];
  __shared__ double sh_delta[1024];
  __shared__ double sh_ph[1024];
  __shared__ uint32_t sh_pc[1024];
  __shared__ double sh_row_g[32];
  __shared__ double sh_row_h[32];
  __shared__ int64_t sh_row_c[32];
  __shared__ double sh_col_g[32];
  __shared__ double sh_col_h[32];
  __shared__ int64_t sh_col_c[32];
  __shared__ DevLeaf2D sh_leaves[kPersistMaxLeaves];
  __shared__ double sh_vl[kPersistThreads];
  __shared__ int32_t sh_did_split;
  __shared__ int32_t sh_stop_bag;
  __shared__ int32_t sh_bag_es_enabled;
  __shared__ double sh_best_val_loss;
  __shared__ double sh_val_w_sum;
  __shared__ int32_t sh_best_round;
  __shared__ int32_t sh_no_improve;
  __shared__ int32_t sh_improved;

  double* s_bag = scores_all + static_cast<int64_t>(bag) * nrow;
  const uint8_t* is_train = bag_is_train + static_cast<int64_t>(bag) * nrow;
  const double* main_sh = bag_main_shapes + static_cast<int64_t>(bag) * total_main_bins;
  double* cur_shape = cur_shapes_all + static_cast<int64_t>(bag) * total_inter_cells;
  double* best_shape = best_shapes_all + static_cast<int64_t>(bag) * total_inter_cells;

  const double init_v = bag_init_scores[bag];
  double local_vl = 0.0;
  double local_vw = 0.0;
  for (int64_t r = tid; r < nrow; r += kPersistThreads) {
    double s = init_v;
    for (int32_t f = 0; f < ncol; ++f) {
      const uint8_t b = x_main_col_major[static_cast<int64_t>(f) * nrow + r];
      s += main_sh[main_bin_offsets[f] + static_cast<int32_t>(b)];
    }
    s_bag[r] = s;
    if (use_early_stop != 0 && is_train[r] == 0) {
      const double w = (weights != nullptr) ? weights[r] : 1.0;
      if (w > 0.0) {
        local_vw += w;
        if (objective == 0) {
          const double diff = s - labels[r];
          local_vl += w * 0.5 * diff * diff;
        } else {
          local_vl += w * DevBinaryLogLoss(s, labels[r]);
        }
      }
    }
  }
  for (int32_t i = tid; i < total_inter_cells; i += kPersistThreads) {
    cur_shape[i] = 0.0;
    best_shape[i] = 0.0;
  }
  if (use_early_stop != 0) {
    sh_vl[tid] = local_vl;
    __syncthreads();
    for (int32_t off = kPersistThreads >> 1; off > 0; off >>= 1) {
      if (tid < off) sh_vl[tid] += sh_vl[tid + off];
      __syncthreads();
    }
    const double init_vl_sum = sh_vl[0];
    __syncthreads();
    sh_vl[tid] = local_vw;
    __syncthreads();
    for (int32_t off = kPersistThreads >> 1; off > 0; off >>= 1) {
      if (tid < off) sh_vl[tid] += sh_vl[tid + off];
      __syncthreads();
    }
    if (tid == 0) {
      sh_val_w_sum = sh_vl[0];
      sh_bag_es_enabled = (sh_val_w_sum > 0.0) ? 1 : 0;
      sh_best_val_loss = (sh_val_w_sum > 0.0) ? (init_vl_sum / sh_val_w_sum) : 0.0;
      sh_best_round = 0;
      sh_no_improve = 0;
      sh_stop_bag = 0;
    }
  } else {
    if (tid == 0) {
      sh_bag_es_enabled = 0;
      sh_best_round = max_rounds;
      sh_stop_bag = 0;
    }
  }
  __syncthreads();

  for (int32_t round = 0; round < max_rounds; ++round) {
    if (sh_stop_bag != 0) break;
    const int32_t* ord =
        round_orders + static_cast<int64_t>(round) * static_cast<int64_t>(num_inter);

    const int32_t k0 = ord[0];
    const int32_t cells0 = inter_bins_a[k0] * inter_bins_b[k0];
    const uint16_t* x0 = x_inter_pairs_col_major + static_cast<int64_t>(k0) * nrow;
    for (int32_t idx = tid; idx < cells0; idx += kPersistThreads) {
      sh_g[idx] = 0.0f;
      sh_h[idx] = 0.0f;
      sh_c[idx] = 0U;
    }
    __syncthreads();
    for (int64_t r = tid; r < nrow; r += kPersistThreads) {
      if (is_train[r] == 0) continue;
      const double w = (weights != nullptr) ? weights[r] : 1.0;
      if (w <= 0.0) continue;
      const uint16_t cell = x0[r];
      const double s = s_bag[r];
      float g = 0.0f;
      float h = 0.0f;
      if (objective == 0) {
        g = static_cast<float>(w * (s - labels[r]));
        h = static_cast<float>(w);
      } else {
        const float p = DevSigmoidF(static_cast<float>(s));
        g = static_cast<float>(w) * (p - static_cast<float>(labels[r]));
        const float ph = p * (1.0f - p);
        h = static_cast<float>(w) * (ph > 1e-16f ? ph : 1e-16f);
      }
      atomicAdd(&sh_g[cell], g);
      atomicAdd(&sh_h[cell], h);
      atomicAdd(&sh_c[cell], 1U);
    }
    __syncthreads();

    for (int32_t step = 0; step < num_inter; ++step) {
      const int32_t k = ord[step];
      const int32_t bins_a = inter_bins_a[k];
      const int32_t bb = inter_bins_b[k];
      const int32_t cells = bins_a * bb;
      const int32_t c_off = inter_cell_offsets[k];
      const uint16_t* x_curr = x_inter_pairs_col_major + static_cast<int64_t>(k) * nrow;

      // Solve 2D tree (binary + joint 4-quadrant splits); sh_delta used as temporary pg buffer
      if (tid == 0) {
        sh_did_split = Solve2DTreeDevice<float, uint32_t, uint32_t>(
            sh_g, sh_h, sh_c, bins_a, bb, max_leaves, min_samples_leaf,
            min_hessian_leaf, l2_reg, sh_leaves, sh_delta, sh_ph, sh_pc,
            sh_row_g, sh_row_h, sh_row_c, sh_col_g, sh_col_h, sh_col_c);
      }
      __syncthreads();

      for (int32_t idx = tid; idx < cells; idx += kPersistThreads) {
        sh_delta[idx] = 0.0;
      }
      __syncthreads();

      if (sh_did_split > 0) {
        const int32_t nl = sh_did_split;
        for (int32_t idx = tid; idx < cells; idx += kPersistThreads) {
          const int32_t a = idx / bb;
          const int32_t b = idx % bb;
          for (int32_t li = 0; li < nl; ++li) {
            const DevLeaf2D lf = sh_leaves[li];
            if (a >= lf.a0 && a <= lf.a1 && b >= lf.b0 && b <= lf.b1) {
              const double step_v = learning_rate * lf.val;
              if (isfinite(step_v)) {
                sh_delta[idx] = step_v;
                cur_shape[c_off + idx] += step_v;
              }
              break;
            }
          }
        }
      }
      __syncthreads();

      const bool is_last = (step + 1 == num_inter);
      const int32_t k_next = is_last ? -1 : ord[step + 1];
      const int32_t cells_next = is_last ? 0 : (inter_bins_a[k_next] * inter_bins_b[k_next]);
      const uint16_t* x_next =
          is_last ? nullptr : (x_inter_pairs_col_major + static_cast<int64_t>(k_next) * nrow);

      if (!is_last) {
        for (int32_t idx = tid; idx < cells_next; idx += kPersistThreads) {
          sh_g[idx] = 0.0f;
          sh_h[idx] = 0.0f;
          sh_c[idx] = 0U;
        }
      }
      __syncthreads();

      double r_vl = 0.0;
      const bool do_update = (sh_did_split > 0);
      const bool do_val = (is_last && sh_bag_es_enabled != 0);
      if (do_update || !is_last || do_val) {
        for (int64_t r = tid; r < nrow; r += kPersistThreads) {
          double s = s_bag[r];
          if (do_update) {
            const double dv = sh_delta[x_curr[r]];
            if (dv != 0.0) {
              s += dv;
              s_bag[r] = s;
            }
          }
          const double w = (weights != nullptr) ? weights[r] : 1.0;
          if (w <= 0.0) continue;
          if (is_train[r] != 0) {
            if (!is_last) {
              const uint16_t cn = x_next[r];
              float g = 0.0f;
              float h = 0.0f;
              if (objective == 0) {
                g = static_cast<float>(w * (s - labels[r]));
                h = static_cast<float>(w);
              } else {
                const float p = DevSigmoidF(static_cast<float>(s));
                g = static_cast<float>(w) * (p - static_cast<float>(labels[r]));
                const float ph = p * (1.0f - p);
                h = static_cast<float>(w) * (ph > 1e-16f ? ph : 1e-16f);
              }
              atomicAdd(&sh_g[cn], g);
              atomicAdd(&sh_h[cn], h);
              atomicAdd(&sh_c[cn], 1U);
            }
          } else if (do_val) {
            if (objective == 0) {
              const double diff = s - labels[r];
              r_vl += w * 0.5 * diff * diff;
            } else {
              r_vl += w * DevBinaryLogLoss(s, labels[r]);
            }
          }
        }
      }
      if (do_val) sh_vl[tid] = r_vl;
      __syncthreads();

      if (do_val) {
        for (int32_t off = kPersistThreads >> 1; off > 0; off >>= 1) {
          if (tid < off) sh_vl[tid] += sh_vl[tid + off];
          __syncthreads();
        }
        if (tid == 0) {
          const double vl = sh_vl[0] / sh_val_w_sum;
          if (DevIsValLossImproved(vl, sh_best_val_loss)) {
            sh_best_val_loss = vl;
            sh_best_round = round + 1;
            sh_no_improve = 0;
            sh_improved = 1;
          } else {
            sh_no_improve += 1;
            sh_improved = 0;
            if (sh_no_improve >= patience) {
              sh_stop_bag = 1;
            }
          }
        }
        __syncthreads();
        if (sh_improved != 0) {
          for (int32_t i = tid; i < total_inter_cells; i += kPersistThreads) {
            best_shape[i] = cur_shape[i];
          }
        }
        __syncthreads();
      } else if (is_last && use_early_stop != 0 && sh_bag_es_enabled == 0) {
        for (int32_t i = tid; i < total_inter_cells; i += kPersistThreads) {
          best_shape[i] = cur_shape[i];
        }
        if (tid == 0) sh_best_round = round + 1;
        __syncthreads();
      }
    }
  }

  if (tid == 0) {
    out_best_rounds[bag] = sh_best_round;
  }
}

int32_t ChooseBlocksPerBag(int64_t nrow, int32_t num_bags) {
  const int64_t min_blocks = (nrow + kBlockThreads - 1) / kBlockThreads;
  const int32_t target_total = 512;
  int32_t cap = std::max<int32_t>(4, target_total / std::max<int32_t>(1, num_bags));
  cap = std::min<int32_t>(cap, 256);
  return static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>(min_blocks, cap)));
}

}  // namespace

void FitEBMMainEffectsCUDA(const uint8_t* x_main_col_major,
                           const double* labels,
                           const double* weights,
                           const uint8_t* bag_is_train,
                           const int32_t* num_main_bins,
                           const int32_t* main_bin_offsets,
                           const int8_t* is_categorical,
                           const int8_t* monotone_constraints,
                           const double* bag_init_scores,
                           int64_t nrow,
                           int32_t ncol,
                           int32_t total_main_bins,
                           const EBMConfig& config,
                           std::vector<double>* out_bag_main_shapes,
                           std::vector<int32_t>* out_best_rounds) {
  const int32_t M = config.outer_bags;
  const int32_t C = (config.objective == EBMObjective::kMulticlass) ? config.num_class : 1;
  if (M > kMaxCudaGridY || C > kMaxCudaGridY) {
    Log::Fatal("FitEBMMainEffectsCUDA: outer_bags (%d) and num_score_cols (%d) must be <= %d.",
               M, C, kMaxCudaGridY);
  }
  const size_t bag_shape_size = static_cast<size_t>(C) * static_cast<size_t>(total_main_bins);
  out_bag_main_shapes->assign(static_cast<size_t>(M) * bag_shape_size, 0.0);
  out_best_rounds->assign(static_cast<size_t>(M), 0);
  if (config.max_rounds <= 0) return;

  std::vector<int32_t> active_features;
  active_features.reserve(static_cast<size_t>(ncol));
  for (int32_t f = 0; f < ncol; ++f) {
    if (num_main_bins[f] > 1) active_features.push_back(f);
  }
  const bool use_early_stop =
      (config.validation_size > 0.0 && nrow >= 2 && config.early_stopping_rounds > 0);
  if (active_features.empty()) {
    if (!use_early_stop) {
      out_best_rounds->assign(static_cast<size_t>(M), config.max_rounds);
    }
    return;
  }

  ScopedCudaDevice dev_guard(config.gpu_device_id);
  const int32_t obj_i = static_cast<int32_t>(config.objective);

  // Common inputs shared by both persistent and general paths
  DeviceBuf<uint8_t> d_x(static_cast<size_t>(ncol) * static_cast<size_t>(nrow));
  d_x.CopyFromHost(x_main_col_major, d_x.size());
  DeviceBuf<double> d_y(static_cast<size_t>(nrow));
  d_y.CopyFromHost(labels, d_y.size());
  DeviceBuf<double> d_w;
  if (weights != nullptr) {
    d_w.Alloc(static_cast<size_t>(nrow));
    d_w.CopyFromHost(weights, d_w.size());
  }
  DeviceBuf<uint8_t> d_is_train(static_cast<size_t>(M) * static_cast<size_t>(nrow));
  d_is_train.CopyFromHost(bag_is_train, d_is_train.size());
  DeviceBuf<double> d_init(static_cast<size_t>(M) * static_cast<size_t>(C));
  d_init.CopyFromHost(bag_init_scores, d_init.size());
  DeviceBuf<double> d_scores(static_cast<size_t>(M) * static_cast<size_t>(C) *
                             static_cast<size_t>(nrow));
  DeviceBuf<double> d_cur_shapes(static_cast<size_t>(M) * bag_shape_size);
  DeviceBuf<double> d_best_shapes(static_cast<size_t>(M) * bag_shape_size);
  DeviceBuf<int32_t> d_best_round(static_cast<size_t>(M));

  // Single-launch persistent-bag path (FP64 scores/labels/weights/shapes + FP32 shared hist)
  if (C == 1 && nrow <= kPersistMaxRows && config.max_leaves <= kPersistMaxLeaves &&
      CanUseFp32Hist(labels, weights, nrow, config.objective)) {
    const int32_t nf = static_cast<int32_t>(active_features.size());
    std::vector<int32_t> h_round_orders(static_cast<size_t>(config.max_rounds) *
                                        static_cast<size_t>(nf));
    std::vector<int32_t> ord(static_cast<size_t>(ncol));
    for (int32_t round = 0; round < config.max_rounds; ++round) {
      std::iota(ord.begin(), ord.end(), int32_t{0});
      if (config.shuffle_features && ncol > 1) {
        uint64_t rng = config.seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(round + 1));
        for (int32_t i = ncol - 1; i > 0; --i) {
          const int32_t j =
              static_cast<int32_t>(SplitMix64Host(&rng) % static_cast<uint64_t>(i + 1));
          std::swap(ord[i], ord[j]);
        }
      }
      int32_t* dst =
          h_round_orders.data() + static_cast<size_t>(round) * static_cast<size_t>(nf);
      int32_t pos = 0;
      for (int32_t f : ord) {
        if (num_main_bins[f] > 1) dst[pos++] = f;
      }
    }

    DeviceBuf<int32_t> d_round_orders(h_round_orders.size());
    d_round_orders.CopyFromHost(h_round_orders.data(), h_round_orders.size());
    DeviceBuf<int32_t> d_num_bins(static_cast<size_t>(ncol));
    d_num_bins.CopyFromHost(num_main_bins, d_num_bins.size());
    DeviceBuf<int32_t> d_bin_off(static_cast<size_t>(ncol));
    d_bin_off.CopyFromHost(main_bin_offsets, d_bin_off.size());
    DeviceBuf<int8_t> d_is_cat(static_cast<size_t>(ncol));
    d_is_cat.CopyFromHost(is_categorical, d_is_cat.size());
    DeviceBuf<int8_t> d_mono(static_cast<size_t>(ncol));
    d_mono.CopyFromHost(monotone_constraints, d_mono.size());

    EBMPersistentMainEffectsScalarKernel<<<M, kPersistThreads>>>(
        d_x.data(), d_round_orders.data(), d_num_bins.data(), d_bin_off.data(),
        d_is_cat.data(), d_mono.data(), d_y.data(), d_w.data(), d_is_train.data(),
        d_init.data(), nrow, nf, total_main_bins, M, config.max_rounds, obj_i,
        config.max_leaves, config.min_samples_leaf, config.min_hessian_leaf,
        config.l2_reg, config.learning_rate, use_early_stop ? 1 : 0,
        config.early_stopping_rounds, d_scores.data(), d_cur_shapes.data(),
        d_best_shapes.data(), d_best_round.data());
    EBM_CUDA_CHECK(cudaGetLastError());
    EBM_CUDA_CHECK(Falcata::SynchronizeCUDADeviceNoThrow());

    if (use_early_stop) {
      d_best_shapes.CopyToHost(out_bag_main_shapes->data(), out_bag_main_shapes->size());
    } else {
      d_cur_shapes.CopyToHost(out_bag_main_shapes->data(), out_bag_main_shapes->size());
    }
    d_best_round.CopyToHost(out_best_rounds->data(), out_best_rounds->size());
    return;
  }

  // General 100%-FP64 multi-block path (multiclass, large N, extreme scale, or >64 leaves)
  const int32_t blocks_per_bag = ChooseBlocksPerBag(nrow, M);
  const dim3 grid_rows(static_cast<uint32_t>(blocks_per_bag), static_cast<uint32_t>(M));
  const dim3 grid_tree(static_cast<uint32_t>(M), static_cast<uint32_t>(C));

  d_cur_shapes.Zero();
  d_best_shapes.Zero();
  DeviceBuf<double> d_hist_g(static_cast<size_t>(M) * static_cast<size_t>(C) * 256);
  DeviceBuf<double> d_hist_h(static_cast<size_t>(M) * static_cast<size_t>(C) * 256);
  DeviceBuf<dev_ull_t> d_hist_c(static_cast<size_t>(M) * 256);
  DeviceBuf<double> d_delta(static_cast<size_t>(M) * static_cast<size_t>(C) * 256);
  d_delta.Zero();

  DeviceBuf<double> d_val_loss_sum(static_cast<size_t>(M));
  DeviceBuf<double> d_val_weight_sum(static_cast<size_t>(M));
  DeviceBuf<double> d_best_val_loss(static_cast<size_t>(M));
  DeviceBuf<int32_t> d_no_improve(static_cast<size_t>(M));
  DeviceBuf<int32_t> d_bag_active(static_cast<size_t>(M));
  std::vector<int32_t> h_bag_active(static_cast<size_t>(M), 1);
  d_bag_active.CopyFromHost(h_bag_active.data(), d_bag_active.size());

  EBMInitScoresConstKernel<<<grid_rows, kBlockThreads>>>(
      d_init.data(), nrow, M, C, d_scores.data());
  EBM_CUDA_CHECK(cudaGetLastError());

  if (use_early_stop) {
    d_val_loss_sum.Zero();
    d_val_weight_sum.Zero();
    EBMComputeValLossKernel<<<grid_rows, kBlockThreads>>>(
        d_scores.data(), d_y.data(), d_w.data(), d_is_train.data(),
        nrow, M, C, obj_i, d_val_loss_sum.data(), d_val_weight_sum.data());
    EBM_CUDA_CHECK(cudaGetLastError());
    const int32_t es_blocks = (M + kBlockThreads - 1) / kBlockThreads;
    EBMInitEarlyStopKernel<<<es_blocks, kBlockThreads>>>(
        d_val_loss_sum.data(), d_val_weight_sum.data(), M,
        d_best_val_loss.data(), d_best_round.data(), d_no_improve.data(),
        d_bag_active.data());
    EBM_CUDA_CHECK(cudaGetLastError());
  }

  auto launch_update_and_build = [&](const uint8_t* x_prev,
                                     const uint8_t* x_next,
                                     int32_t next_bins,
                                     int32_t compute_vl) {
    if (x_next != nullptr) {
      d_hist_g.Zero();
      d_hist_h.Zero();
      d_hist_c.Zero();
    }
    if (compute_vl != 0) {
      d_val_loss_sum.Zero();
    }
    if (C == 1) {
      EBMUpdateAndBuild1DHistScalarKernel<<<grid_rows, kBlockThreads>>>(
          x_prev, x_next, d_delta.data(), d_y.data(), d_w.data(),
          d_is_train.data(), d_bag_active.data(), nrow, M, next_bins,
          obj_i, compute_vl, d_scores.data(),
          d_hist_g.data(), d_hist_h.data(), d_hist_c.data(), d_val_loss_sum.data());
    } else {
      EBMUpdateAndBuild1DHistMulticlassKernel<<<grid_rows, kBlockThreads>>>(
          x_prev, x_next, d_delta.data(), d_y.data(), d_w.data(),
          d_is_train.data(), d_bag_active.data(), nrow, M, C, next_bins,
          compute_vl, d_scores.data(),
          d_hist_g.data(), d_hist_h.data(), d_hist_c.data(), d_val_loss_sum.data());
    }
    EBM_CUDA_CHECK(cudaGetLastError());
  };

  std::vector<int32_t> ord(static_cast<size_t>(ncol));
  std::vector<int32_t> filtered_ord;
  filtered_ord.reserve(static_cast<size_t>(ncol));
  bool any_hist_primed = false;

  for (int32_t round = 0; round < config.max_rounds; ++round) {
    std::iota(ord.begin(), ord.end(), int32_t{0});
    if (config.shuffle_features && ncol > 1) {
      uint64_t rng = config.seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(round + 1));
      for (int32_t i = ncol - 1; i > 0; --i) {
        const int32_t j = static_cast<int32_t>(SplitMix64Host(&rng) % static_cast<uint64_t>(i + 1));
        std::swap(ord[i], ord[j]);
      }
    }
    filtered_ord.clear();
    for (int32_t f : ord) {
      if (num_main_bins[f] > 1) filtered_ord.push_back(f);
    }

    const size_t nf = filtered_ord.size();
    for (size_t s = 0; s < nf; ++s) {
      const int32_t f = filtered_ord[s];
      const uint8_t* x_f = d_x.data() + static_cast<size_t>(f) * static_cast<size_t>(nrow);
      if (!any_hist_primed) {
        launch_update_and_build(nullptr, x_f, num_main_bins[f], 0);
        any_hist_primed = true;
      }

      EBMFit1DTreeKernel<<<grid_tree, kBlockThreads>>>(
          d_hist_g.data(), d_hist_h.data(), d_hist_c.data(), d_bag_active.data(),
          M, C, num_main_bins[f], main_bin_offsets[f], total_main_bins,
          is_categorical[f], monotone_constraints[f],
          config.max_leaves, config.min_samples_leaf, config.min_hessian_leaf,
          config.l2_reg, config.learning_rate, d_delta.data(), d_cur_shapes.data());
      EBM_CUDA_CHECK(cudaGetLastError());

      if (s + 1 < nf) {
        const int32_t f_next = filtered_ord[s + 1];
        const uint8_t* x_next =
            d_x.data() + static_cast<size_t>(f_next) * static_cast<size_t>(nrow);
        launch_update_and_build(x_f, x_next, num_main_bins[f_next], 0);
      } else {
        launch_update_and_build(x_f, nullptr, 0, use_early_stop ? 1 : 0);
        any_hist_primed = false;
      }
    }

    if (use_early_stop) {
      EBMCheckEarlyStopAndSnapshotKernel<<<M, kBlockThreads>>>(
          d_val_loss_sum.data(), d_val_weight_sum.data(), d_cur_shapes.data(),
          static_cast<int64_t>(bag_shape_size), M, round + 1,
          config.early_stopping_rounds, d_best_val_loss.data(),
          d_best_round.data(), d_no_improve.data(), d_bag_active.data(),
          d_best_shapes.data());
      EBM_CUDA_CHECK(cudaGetLastError());

      if (((round + 1) % kEarlyStopCheckInterval == 0) || (round + 1 == config.max_rounds)) {
        d_bag_active.CopyToHost(h_bag_active.data(), d_bag_active.size());
        bool any_active = false;
        for (int32_t a : h_bag_active) {
          if (a != 0) {
            any_active = true;
            break;
          }
        }
        if (!any_active) break;
      }
    }
  }

  EBM_CUDA_CHECK(Falcata::SynchronizeCUDADeviceNoThrow());
  if (use_early_stop) {
    d_best_shapes.CopyToHost(out_bag_main_shapes->data(), out_bag_main_shapes->size());
    d_best_round.CopyToHost(out_best_rounds->data(), out_best_rounds->size());
  } else {
    d_cur_shapes.CopyToHost(out_bag_main_shapes->data(), out_bag_main_shapes->size());
    out_best_rounds->assign(static_cast<size_t>(M), config.max_rounds);
  }
}

void DetectFastInteractionsCUDA(const uint8_t* x_inter_col_major,
                                const double* residual_grad,
                                const double* residual_hess,
                                const double* weights,
                                const int32_t* num_inter_bins,
                                const std::vector<std::pair<int32_t, int32_t>>& candidate_pairs,
                                int64_t nrow,
                                int32_t num_score_cols,
                                const EBMConfig& config,
                                std::vector<double>* out_pair_scores) {
  const size_t npairs = candidate_pairs.size();
  out_pair_scores->assign(npairs, 0.0);
  if (npairs == 0) return;

  ScopedCudaDevice dev_guard(config.gpu_device_id);

  int32_t max_feat = 0;
  std::vector<int32_t> h_fi(npairs);
  std::vector<int32_t> h_fj(npairs);
  for (size_t i = 0; i < npairs; ++i) {
    h_fi[i] = candidate_pairs[i].first;
    h_fj[i] = candidate_pairs[i].second;
    if (h_fi[i] > max_feat) max_feat = h_fi[i];
    if (h_fj[i] > max_feat) max_feat = h_fj[i];
  }
  const int32_t ncol_used = max_feat + 1;

  DeviceBuf<uint8_t> d_x(static_cast<size_t>(ncol_used) * static_cast<size_t>(nrow));
  d_x.CopyFromHost(x_inter_col_major, d_x.size());
  const size_t gh_len = static_cast<size_t>(num_score_cols) * static_cast<size_t>(nrow);
  DeviceBuf<double> d_g(gh_len);
  d_g.CopyFromHost(residual_grad, gh_len);
  DeviceBuf<double> d_h(gh_len);
  d_h.CopyFromHost(residual_hess, gh_len);
  DeviceBuf<double> d_w;
  if (weights != nullptr) {
    d_w.Alloc(static_cast<size_t>(nrow));
    d_w.CopyFromHost(weights, d_w.size());
  }
  DeviceBuf<int32_t> d_bins(static_cast<size_t>(ncol_used));
  d_bins.CopyFromHost(num_inter_bins, d_bins.size());
  DeviceBuf<int32_t> d_fi(npairs);
  d_fi.CopyFromHost(h_fi.data(), npairs);
  DeviceBuf<int32_t> d_fj(npairs);
  d_fj.CopyFromHost(h_fj.data(), npairs);
  DeviceBuf<double> d_scores(npairs);
  d_scores.Zero();

  constexpr size_t kChunk = 32768;
  for (size_t off = 0; off < npairs; off += kChunk) {
    const int32_t cnt = static_cast<int32_t>(std::min(kChunk, npairs - off));
    EBMFastInteractionKernel<<<cnt, kBlockThreads>>>(
        d_x.data(), d_g.data(), d_h.data(), d_w.data(), d_bins.data(),
        d_fi.data(), d_fj.data(), off, cnt,
        nrow, num_score_cols, config.min_samples_leaf, config.min_hessian_leaf,
        config.l2_reg, d_scores.data());
    EBM_CUDA_CHECK(cudaGetLastError());
  }
  EBM_CUDA_CHECK(Falcata::SynchronizeCUDADeviceNoThrow());
  d_scores.CopyToHost(out_pair_scores->data(), npairs);
}

void FitEBMInteractionsCUDA(const uint8_t* x_main_col_major,
                            const uint16_t* x_inter_pairs_col_major,
                            const double* labels,
                            const double* weights,
                            const uint8_t* bag_is_train,
                            const int32_t* main_bin_offsets,
                            const double* bag_init_scores,
                            const double* bag_main_shapes,
                            const std::vector<std::pair<int32_t, int32_t>>& interaction_pairs,
                            const int32_t* inter_bins_a,
                            const int32_t* inter_bins_b,
                            const int32_t* inter_cell_offsets,
                            int64_t nrow,
                            int32_t ncol,
                            int32_t total_main_bins,
                            int32_t total_inter_cells,
                            const EBMConfig& config,
                            std::vector<double>* out_bag_inter_shapes,
                            std::vector<int32_t>* out_best_rounds) {
  const int32_t M = config.outer_bags;
  const int32_t C = (config.objective == EBMObjective::kMulticlass) ? config.num_class : 1;
  if (M > kMaxCudaGridY || C > kMaxCudaGridY) {
    Log::Fatal("FitEBMInteractionsCUDA: outer_bags (%d) and num_score_cols (%d) must be <= %d.",
               M, C, kMaxCudaGridY);
  }
  const int32_t K_inter = static_cast<int32_t>(interaction_pairs.size());
  const size_t bag_inter_size = static_cast<size_t>(C) * static_cast<size_t>(total_inter_cells);
  out_bag_inter_shapes->assign(static_cast<size_t>(M) * bag_inter_size, 0.0);
  out_best_rounds->assign(static_cast<size_t>(M), 0);
  if (K_inter == 0 || config.max_interaction_rounds <= 0) return;

  ScopedCudaDevice dev_guard(config.gpu_device_id);
  const int32_t obj_i = static_cast<int32_t>(config.objective);
  const bool use_early_stop =
      (config.validation_size > 0.0 && nrow >= 2 && config.early_stopping_rounds > 0);

  DeviceBuf<double> d_scores(static_cast<size_t>(M) * static_cast<size_t>(C) *
                             static_cast<size_t>(nrow));
  DeviceBuf<uint16_t> d_x_pairs(static_cast<size_t>(K_inter) * static_cast<size_t>(nrow));
  d_x_pairs.CopyFromHost(x_inter_pairs_col_major, d_x_pairs.size());
  DeviceBuf<double> d_y(static_cast<size_t>(nrow));
  d_y.CopyFromHost(labels, d_y.size());
  DeviceBuf<double> d_w;
  if (weights != nullptr) {
    d_w.Alloc(static_cast<size_t>(nrow));
    d_w.CopyFromHost(weights, d_w.size());
  }
  DeviceBuf<uint8_t> d_is_train(static_cast<size_t>(M) * static_cast<size_t>(nrow));
  d_is_train.CopyFromHost(bag_is_train, d_is_train.size());
  DeviceBuf<double> d_cur_shapes(static_cast<size_t>(M) * bag_inter_size);
  DeviceBuf<double> d_best_shapes(static_cast<size_t>(M) * bag_inter_size);
  DeviceBuf<int32_t> d_best_round(static_cast<size_t>(M));

  // Single-launch persistent-bag 2D interaction path
  if (C == 1 && nrow <= kPersistMaxRows && config.max_interaction_leaves <= kPersistMaxLeaves &&
      CanUseFp32Hist(labels, weights, nrow, config.objective)) {
    DeviceBuf<uint8_t> d_x_main(static_cast<size_t>(ncol) * static_cast<size_t>(nrow));
    d_x_main.CopyFromHost(x_main_col_major, d_x_main.size());
    DeviceBuf<int32_t> d_main_off(static_cast<size_t>(ncol));
    d_main_off.CopyFromHost(main_bin_offsets, d_main_off.size());
    DeviceBuf<double> d_init(static_cast<size_t>(M));
    d_init.CopyFromHost(bag_init_scores, d_init.size());
    DeviceBuf<double> d_main_sh(static_cast<size_t>(M) * static_cast<size_t>(total_main_bins));
    d_main_sh.CopyFromHost(bag_main_shapes, d_main_sh.size());

    std::vector<int32_t> h_round_orders(static_cast<size_t>(config.max_interaction_rounds) *
                                        static_cast<size_t>(K_inter));
    for (int32_t round = 0; round < config.max_interaction_rounds; ++round) {
      int32_t* dst =
          h_round_orders.data() + static_cast<size_t>(round) * static_cast<size_t>(K_inter);
      std::iota(dst, dst + K_inter, int32_t{0});
      if (config.shuffle_features && K_inter > 1) {
        uint64_t rng =
            (config.seed ^ 0x6c62272e07bb0142ULL) ^
            (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(round + 1));
        for (int32_t i = K_inter - 1; i > 0; --i) {
          const int32_t j =
              static_cast<int32_t>(SplitMix64Host(&rng) % static_cast<uint64_t>(i + 1));
          std::swap(dst[i], dst[j]);
        }
      }
    }
    DeviceBuf<int32_t> d_round_orders(h_round_orders.size());
    d_round_orders.CopyFromHost(h_round_orders.data(), h_round_orders.size());
    DeviceBuf<int32_t> d_bins_a(static_cast<size_t>(K_inter));
    d_bins_a.CopyFromHost(inter_bins_a, d_bins_a.size());
    DeviceBuf<int32_t> d_bb(static_cast<size_t>(K_inter));
    d_bb.CopyFromHost(inter_bins_b, d_bb.size());
    DeviceBuf<int32_t> d_coff(static_cast<size_t>(K_inter));
    d_coff.CopyFromHost(inter_cell_offsets, d_coff.size());

    EBMPersistentInteractionsScalarKernel<<<M, kPersistThreads>>>(
        d_x_main.data(), d_main_off.data(), d_init.data(), d_main_sh.data(),
        d_x_pairs.data(), d_round_orders.data(), d_bins_a.data(), d_bb.data(),
        d_coff.data(), d_y.data(), d_w.data(), d_is_train.data(),
        nrow, ncol, total_main_bins, K_inter, total_inter_cells, M,
        config.max_interaction_rounds, obj_i, config.max_interaction_leaves,
        config.min_samples_leaf, config.min_hessian_leaf, config.l2_reg,
        config.interaction_learning_rate, use_early_stop ? 1 : 0,
        config.early_stopping_rounds, d_scores.data(), d_cur_shapes.data(),
        d_best_shapes.data(), d_best_round.data());
    EBM_CUDA_CHECK(cudaGetLastError());
    EBM_CUDA_CHECK(Falcata::SynchronizeCUDADeviceNoThrow());

    if (use_early_stop) {
      d_best_shapes.CopyToHost(out_bag_inter_shapes->data(), out_bag_inter_shapes->size());
    } else {
      d_cur_shapes.CopyToHost(out_bag_inter_shapes->data(), out_bag_inter_shapes->size());
    }
    d_best_round.CopyToHost(out_best_rounds->data(), out_best_rounds->size());
    return;
  }

  // General 100%-FP64 multi-block 2D path
  const int32_t blocks_per_bag = ChooseBlocksPerBag(nrow, M);
  const dim3 grid_rows(static_cast<uint32_t>(blocks_per_bag), static_cast<uint32_t>(M));
  const dim3 grid_tree(static_cast<uint32_t>(M), static_cast<uint32_t>(C));

  {
    DeviceBuf<uint8_t> d_x_main(static_cast<size_t>(ncol) * static_cast<size_t>(nrow));
    d_x_main.CopyFromHost(x_main_col_major, d_x_main.size());
    DeviceBuf<int32_t> d_main_off(static_cast<size_t>(ncol));
    d_main_off.CopyFromHost(main_bin_offsets, d_main_off.size());
    DeviceBuf<double> d_init(static_cast<size_t>(M) * static_cast<size_t>(C));
    d_init.CopyFromHost(bag_init_scores, d_init.size());
    DeviceBuf<double> d_main_sh(static_cast<size_t>(M) * static_cast<size_t>(C) *
                                static_cast<size_t>(total_main_bins));
    d_main_sh.CopyFromHost(bag_main_shapes, d_main_sh.size());

    EBMInitScoresFromMainKernel<<<grid_rows, kBlockThreads>>>(
        d_x_main.data(), d_main_off.data(), d_init.data(), d_main_sh.data(),
        nrow, ncol, total_main_bins, M, C, d_scores.data());
    EBM_CUDA_CHECK(cudaGetLastError());
    EBM_CUDA_CHECK(Falcata::SynchronizeCUDADeviceNoThrow());
  }

  d_cur_shapes.Zero();
  d_best_shapes.Zero();
  DeviceBuf<double> d_hist_g(static_cast<size_t>(M) * static_cast<size_t>(C) * 1024);
  DeviceBuf<double> d_hist_h(static_cast<size_t>(M) * static_cast<size_t>(C) * 1024);
  DeviceBuf<dev_ull_t> d_hist_c(static_cast<size_t>(M) * 1024);
  DeviceBuf<double> d_delta(static_cast<size_t>(M) * static_cast<size_t>(C) * 1024);
  d_delta.Zero();

  DeviceBuf<double> d_val_loss_sum(static_cast<size_t>(M));
  DeviceBuf<double> d_val_weight_sum(static_cast<size_t>(M));
  DeviceBuf<double> d_best_val_loss(static_cast<size_t>(M));
  DeviceBuf<int32_t> d_no_improve(static_cast<size_t>(M));
  DeviceBuf<int32_t> d_bag_active(static_cast<size_t>(M));
  std::vector<int32_t> h_bag_active(static_cast<size_t>(M), 1);
  d_bag_active.CopyFromHost(h_bag_active.data(), d_bag_active.size());

  if (use_early_stop) {
    d_val_loss_sum.Zero();
    d_val_weight_sum.Zero();
    EBMComputeValLossKernel<<<grid_rows, kBlockThreads>>>(
        d_scores.data(), d_y.data(), d_w.data(), d_is_train.data(),
        nrow, M, C, obj_i, d_val_loss_sum.data(), d_val_weight_sum.data());
    EBM_CUDA_CHECK(cudaGetLastError());
    const int32_t es_blocks = (M + kBlockThreads - 1) / kBlockThreads;
    EBMInitEarlyStopKernel<<<es_blocks, kBlockThreads>>>(
        d_val_loss_sum.data(), d_val_weight_sum.data(), M,
        d_best_val_loss.data(), d_best_round.data(), d_no_improve.data(),
        d_bag_active.data());
    EBM_CUDA_CHECK(cudaGetLastError());
  }

  auto launch_update_and_build_2d = [&](const uint16_t* x_prev,
                                        const uint16_t* x_next,
                                        int32_t next_cells,
                                        int32_t compute_vl) {
    if (x_next != nullptr) {
      d_hist_g.Zero();
      d_hist_h.Zero();
      d_hist_c.Zero();
    }
    if (compute_vl != 0) {
      d_val_loss_sum.Zero();
    }
    if (C == 1) {
      EBMUpdateAndBuild2DHistScalarKernel<<<grid_rows, kBlockThreads>>>(
          x_prev, x_next, d_delta.data(), d_y.data(), d_w.data(),
          d_is_train.data(), d_bag_active.data(), nrow, M, next_cells,
          obj_i, compute_vl, d_scores.data(),
          d_hist_g.data(), d_hist_h.data(), d_hist_c.data(), d_val_loss_sum.data());
    } else {
      EBMUpdateAndBuild2DHistMulticlassKernel<<<grid_rows, kBlockThreads>>>(
          x_prev, x_next, d_delta.data(), d_y.data(), d_w.data(),
          d_is_train.data(), d_bag_active.data(), nrow, M, C, next_cells,
          compute_vl, d_scores.data(),
          d_hist_g.data(), d_hist_h.data(), d_hist_c.data(), d_val_loss_sum.data());
    }
    EBM_CUDA_CHECK(cudaGetLastError());
  };

  std::vector<int32_t> ord(static_cast<size_t>(K_inter));
  bool primed = false;

  for (int32_t round = 0; round < config.max_interaction_rounds; ++round) {
    std::iota(ord.begin(), ord.end(), int32_t{0});
    if (config.shuffle_features && K_inter > 1) {
      uint64_t rng =
          (config.seed ^ 0x6c62272e07bb0142ULL) ^
          (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(round + 1));
      for (int32_t i = K_inter - 1; i > 0; --i) {
        const int32_t j = static_cast<int32_t>(SplitMix64Host(&rng) % static_cast<uint64_t>(i + 1));
        std::swap(ord[i], ord[j]);
      }
    }

    for (int32_t s = 0; s < K_inter; ++s) {
      const int32_t k = ord[s];
      const uint16_t* x_k = d_x_pairs.data() + static_cast<size_t>(k) * static_cast<size_t>(nrow);
      const int32_t cells_k = inter_bins_a[k] * inter_bins_b[k];
      if (!primed) {
        launch_update_and_build_2d(nullptr, x_k, cells_k, 0);
        primed = true;
      }

      EBMFit2DTreeKernel<<<grid_tree, kBlockThreads>>>(
          d_hist_g.data(), d_hist_h.data(), d_hist_c.data(), d_bag_active.data(),
          M, C, inter_bins_a[k], inter_bins_b[k], inter_cell_offsets[k],
          total_inter_cells, config.max_interaction_leaves,
          config.min_samples_leaf, config.min_hessian_leaf,
          config.l2_reg, config.interaction_learning_rate,
          d_delta.data(), d_cur_shapes.data());
      EBM_CUDA_CHECK(cudaGetLastError());

      if (s + 1 < K_inter) {
        const int32_t k_next = ord[s + 1];
        const uint16_t* x_next =
            d_x_pairs.data() + static_cast<size_t>(k_next) * static_cast<size_t>(nrow);
        launch_update_and_build_2d(x_k, x_next, inter_bins_a[k_next] * inter_bins_b[k_next], 0);
      } else {
        launch_update_and_build_2d(x_k, nullptr, 0, use_early_stop ? 1 : 0);
        primed = false;
      }
    }

    if (use_early_stop) {
      EBMCheckEarlyStopAndSnapshotKernel<<<M, kBlockThreads>>>(
          d_val_loss_sum.data(), d_val_weight_sum.data(), d_cur_shapes.data(),
          static_cast<int64_t>(bag_inter_size), M, round + 1,
          config.early_stopping_rounds, d_best_val_loss.data(),
          d_best_round.data(), d_no_improve.data(), d_bag_active.data(),
          d_best_shapes.data());
      EBM_CUDA_CHECK(cudaGetLastError());

      if (((round + 1) % kEarlyStopCheckInterval == 0) ||
          (round + 1 == config.max_interaction_rounds)) {
        d_bag_active.CopyToHost(h_bag_active.data(), d_bag_active.size());
        bool any_active = false;
        for (int32_t a : h_bag_active) {
          if (a != 0) {
            any_active = true;
            break;
          }
        }
        if (!any_active) break;
      }
    }
  }

  EBM_CUDA_CHECK(Falcata::SynchronizeCUDADeviceNoThrow());
  if (use_early_stop) {
    d_best_shapes.CopyToHost(out_bag_inter_shapes->data(), out_bag_inter_shapes->size());
    d_best_round.CopyToHost(out_best_rounds->data(), out_best_rounds->size());
  } else {
    d_cur_shapes.CopyToHost(out_bag_inter_shapes->data(), out_bag_inter_shapes->size());
    out_best_rounds->assign(static_cast<size_t>(M), config.max_interaction_rounds);
  }
}

void PredictOrExplainEBMCUDA(const EBMModel& model,
                             const float* data_row_major,
                             int64_t nrow,
                             bool raw_score,
                             bool explain_local,
                             int32_t gpu_device_id,
                             double* out_buf) {
  if (nrow <= 0) return;
  ScopedCudaDevice dev_guard(gpu_device_id);

  const int32_t P = model.num_features;
  const int32_t T = static_cast<int32_t>(model.terms.size());
  const int32_t C = model.num_score_cols;

  std::vector<double> all_edges;
  std::vector<int32_t> edge_offsets(static_cast<size_t>(P));
  std::vector<int32_t> edge_lens(static_cast<size_t>(P));
  std::vector<int32_t> num_main_bins(static_cast<size_t>(P));
  std::vector<int8_t> is_cat(static_cast<size_t>(P));
  std::vector<uint8_t> all_maps;
  std::vector<int32_t> map_offsets(static_cast<size_t>(P));
  for (int32_t f = 0; f < P; ++f) {
    const auto& fb = model.features[f];
    if (all_edges.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        all_maps.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      Log::Fatal("PredictOrExplainEBMCUDA: flattened binning metadata exceeds INT32_MAX.");
    }
    edge_offsets[f] = static_cast<int32_t>(all_edges.size());
    edge_lens[f] = static_cast<int32_t>(fb.bin_edges.size());
    all_edges.insert(all_edges.end(), fb.bin_edges.begin(), fb.bin_edges.end());
    num_main_bins[f] = fb.num_main_bins;
    is_cat[f] = fb.is_categorical ? 1 : 0;
    map_offsets[f] = static_cast<int32_t>(all_maps.size());
    all_maps.insert(all_maps.end(), fb.main_to_inter.begin(), fb.main_to_inter.end());
  }

  std::vector<int32_t> term_f0(static_cast<size_t>(T));
  std::vector<int32_t> term_f1(static_cast<size_t>(T), -1);
  std::vector<int32_t> term_b1(static_cast<size_t>(T), 1);
  std::vector<int32_t> term_score_offsets(static_cast<size_t>(T));
  std::vector<double> all_term_scores;
  int64_t running_cells = 0;
  for (int32_t t = 0; t < T; ++t) {
    const auto& term = model.terms[t];
    term_f0[t] = term.features[0];
    if (term.features.size() == 2) {
      term_f1[t] = term.features[1];
      term_b1[t] = term.bin_dims[1];
    }
    if (running_cells > std::numeric_limits<int32_t>::max() - term.num_cells) {
      Log::Fatal("PredictOrExplainEBMCUDA: total term cells exceeds INT32_MAX.");
    }
    term_score_offsets[t] = static_cast<int32_t>(running_cells);
    running_cells += term.num_cells;
    all_term_scores.insert(all_term_scores.end(), term.scores.begin(), term.scores.end());
  }

  DeviceBuf<double> d_intercept(model.intercept.size());
  d_intercept.CopyFromHost(model.intercept.data(), d_intercept.size());
  DeviceBuf<double> d_edges(std::max<size_t>(1, all_edges.size()));
  if (!all_edges.empty()) d_edges.CopyFromHost(all_edges.data(), all_edges.size());
  DeviceBuf<int32_t> d_edge_off(edge_offsets.size());
  d_edge_off.CopyFromHost(edge_offsets.data(), edge_offsets.size());
  DeviceBuf<int32_t> d_edge_len(edge_lens.size());
  d_edge_len.CopyFromHost(edge_lens.data(), edge_lens.size());
  DeviceBuf<int32_t> d_num_bins(num_main_bins.size());
  d_num_bins.CopyFromHost(num_main_bins.data(), num_main_bins.size());
  DeviceBuf<int8_t> d_is_cat(is_cat.size());
  d_is_cat.CopyFromHost(is_cat.data(), is_cat.size());
  DeviceBuf<uint8_t> d_maps(std::max<size_t>(1, all_maps.size()));
  if (!all_maps.empty()) d_maps.CopyFromHost(all_maps.data(), all_maps.size());
  DeviceBuf<int32_t> d_map_off(map_offsets.size());
  d_map_off.CopyFromHost(map_offsets.data(), map_offsets.size());
  DeviceBuf<int32_t> d_tf0(std::max<size_t>(1, term_f0.size()));
  if (!term_f0.empty()) d_tf0.CopyFromHost(term_f0.data(), term_f0.size());
  DeviceBuf<int32_t> d_tf1(std::max<size_t>(1, term_f1.size()));
  if (!term_f1.empty()) d_tf1.CopyFromHost(term_f1.data(), term_f1.size());
  DeviceBuf<int32_t> d_tb1(std::max<size_t>(1, term_b1.size()));
  if (!term_b1.empty()) d_tb1.CopyFromHost(term_b1.data(), term_b1.size());
  DeviceBuf<int32_t> d_tsoff(std::max<size_t>(1, term_score_offsets.size()));
  if (!term_score_offsets.empty()) {
    d_tsoff.CopyFromHost(term_score_offsets.data(), term_score_offsets.size());
  }
  DeviceBuf<double> d_tscores(std::max<size_t>(1, all_term_scores.size()));
  if (!all_term_scores.empty()) {
    d_tscores.CopyFromHost(all_term_scores.data(), all_term_scores.size());
  }

  const size_t out_cols_per_row =
      explain_local ? (static_cast<size_t>(T) * static_cast<size_t>(C))
                    : static_cast<size_t>(C);
  const size_t bytes_per_row =
      static_cast<size_t>(P) * sizeof(float) + out_cols_per_row * sizeof(double);
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  EBM_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  const size_t budget = std::max<size_t>(16ULL * 1024 * 1024, free_bytes / 4);
  const int64_t chunk_rows = std::max<int64_t>(
      1, std::min<int64_t>(nrow, static_cast<int64_t>(budget / std::max<size_t>(1, bytes_per_row))));

  DeviceBuf<float> d_x(static_cast<size_t>(chunk_rows) * static_cast<size_t>(P));
  DeviceBuf<double> d_out(static_cast<size_t>(chunk_rows) * out_cols_per_row);

  for (int64_t row_off = 0; row_off < nrow; row_off += chunk_rows) {
    const int64_t cur = std::min<int64_t>(chunk_rows, nrow - row_off);
    d_x.CopyFromHost(data_row_major + static_cast<size_t>(row_off) * static_cast<size_t>(P),
                     static_cast<size_t>(cur) * static_cast<size_t>(P));
    const int64_t blocks = (cur + kBlockThreads - 1) / kBlockThreads;
    EBMPredictOrExplainKernel<<<static_cast<uint32_t>(blocks), kBlockThreads>>>(
        d_x.data(), cur, P, T, C, static_cast<int32_t>(model.objective),
        raw_score ? 1 : 0, explain_local ? 1 : 0,
        d_intercept.data(), d_edges.data(), d_edge_off.data(), d_edge_len.data(),
        d_num_bins.data(), d_is_cat.data(), d_maps.data(), d_map_off.data(),
        d_tf0.data(), d_tf1.data(), d_tb1.data(), d_tsoff.data(), d_tscores.data(),
        d_out.data());
    EBM_CUDA_CHECK(cudaGetLastError());
    d_out.CopyToHost(out_buf + static_cast<size_t>(row_off) * out_cols_per_row,
                     static_cast<size_t>(cur) * out_cols_per_row);
  }
  EBM_CUDA_CHECK(Falcata::SynchronizeCUDADeviceNoThrow());
}

}  // namespace cuda_ebm
}  // namespace Falcata

#endif  // USE_CUDA
