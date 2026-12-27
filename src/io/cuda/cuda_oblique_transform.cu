/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <Falcata/cuda/cuda_driver_shim.hpp>

#include "../oblique_transform.hpp"
#include "cuda_oblique_device.hpp"

namespace Falcata {
void CheckCUDADeviceSupportsThisBuild(int device_id);
namespace {

constexpr int kObliqueBlockThreads = 256;
constexpr int32_t kMaxSharedNormCols = 2048;

struct ScopedCudaDevice {
  int previous = -1;
  bool active = false;

  explicit ScopedCudaDevice(int target_device) {
    cudaError_t err = cudaGetDevice(&previous);
    if (err != cudaSuccess) {
      CUDASUCCESS_OR_FATAL(err);
    }
    if (previous != target_device) {
      CUDASUCCESS_OR_FATAL(cudaSetDevice(target_device));
      active = true;
    }
  }

  ~ScopedCudaDevice() {
    if (active && previous >= 0) {
      (void)cudaSetDevice(previous);
    }
  }

  ScopedCudaDevice(const ScopedCudaDevice&) = delete;
  ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

struct ScopedDeviceBuffer {
  void* ptr = nullptr;
  ~ScopedDeviceBuffer() {
    if (ptr != nullptr) {
      (void)cudaFree(ptr);
    }
  }
  void Allocate(size_t bytes) {
    if (bytes > 0) {
      CUDASUCCESS_OR_FATAL(cudaMalloc(&ptr, bytes));
    }
  }
  ScopedDeviceBuffer() = default;
  ScopedDeviceBuffer(const ScopedDeviceBuffer&) = delete;
  ScopedDeviceBuffer& operator=(const ScopedDeviceBuffer&) = delete;
};

constexpr int kMetaRingSlots = 4;

struct ObliqueDeviceMetaSlot {
  uint8_t* h_pinned = nullptr;
  size_t h_cap = 0;
  uint8_t* d_buf = nullptr;
  size_t d_cap = 0;
  cudaEvent_t done_event = nullptr;
  bool has_pending = false;

  void EnsureCapacity(size_t bytes) {
    if (done_event == nullptr) {
      CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming));
    }
    if (bytes > h_cap) {
      if (h_pinned != nullptr) {
        CUDASUCCESS_OR_FATAL(FreePinnedHost(h_pinned));
        h_pinned = nullptr;
        h_cap = 0;
      }
      const size_t alloc_bytes = std::max<size_t>(bytes, 4096);
      CUDASUCCESS_OR_FATAL(AllocatePinnedHost(reinterpret_cast<void**>(&h_pinned), alloc_bytes));
      h_cap = alloc_bytes;
    }
    if (bytes > d_cap) {
      if (d_buf != nullptr) {
        CUDASUCCESS_OR_FATAL(cudaFree(d_buf));
        d_buf = nullptr;
        d_cap = 0;
      }
      const size_t alloc_bytes = std::max<size_t>(bytes, 4096);
      CUDASUCCESS_OR_FATAL(cudaMalloc(reinterpret_cast<void**>(&d_buf), alloc_bytes));
      d_cap = alloc_bytes;
    }
  }
};

struct ObliqueDeviceMetaRing {
  std::mutex mu;
  std::array<ObliqueDeviceMetaSlot, kMetaRingSlots> ring;
  int next_slot = 0;
};

struct ObliqueMetaCache {
  std::mutex map_mu;
  std::unordered_map<int, std::shared_ptr<ObliqueDeviceMetaRing>> devices;

  std::shared_ptr<ObliqueDeviceMetaRing> GetDeviceRing(int device_id) {
    std::lock_guard<std::mutex> lock(map_mu);
    auto& ptr = devices[device_id];
    if (!ptr) {
      ptr = std::make_shared<ObliqueDeviceMetaRing>();
    }
    return ptr;
  }
};

ObliqueMetaCache& GetObliqueMetaCache() {
  // Intentionally leaked singleton so CUDA teardown at process exit cannot race with static destructors.
  static auto* cache = new ObliqueMetaCache();
  return *cache;
}

inline size_t AlignUp8(size_t n) {
  return (n + 7u) & ~static_cast<size_t>(7u);
}

int ResolveAndValidateDevicePtrs(const char* api_name,
                                 const void* data,
                                 bool check_data,
                                 const void* out,
                                 bool check_out,
                                 int requested_device) {
  int inferred_device = -1;
  auto check_ptr = [&](const void* ptr, const char* label) {
    cudaPointerAttributes attr;
    cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      Log::Fatal("%s: %s is not a valid CUDA device pointer (%s)", api_name, label, cudaGetErrorString(err));
    }
    if (attr.type != cudaMemoryTypeDevice && attr.type != cudaMemoryTypeManaged) {
      Log::Fatal("%s: %s must reside in CUDA device or managed memory (got pointer type %d)",
                 api_name, label, static_cast<int>(attr.type));
    }
    if (attr.type == cudaMemoryTypeDevice) {
      if (requested_device >= 0 && attr.device != requested_device) {
        Log::Fatal("%s: %s is on CUDA device %d, expected device %d",
                   api_name, label, attr.device, requested_device);
      }
      if (inferred_device >= 0 && attr.device != inferred_device) {
        Log::Fatal("%s: input and output device pointers are on different CUDA devices (%d vs %d)",
                   api_name, inferred_device, attr.device);
      }
      inferred_device = attr.device;
    }
  };
  if (check_data) {
    check_ptr(data, "data");
  }
  if (check_out) {
    check_ptr(out, "out");
  }
  if (requested_device >= 0) {
    return requested_device;
  }
  if (inferred_device >= 0) {
    return inferred_device;
  }
  int cur_dev = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDevice(&cur_dev));
  return cur_dev;
}

template <typename InT, bool kIsFloat16>
__device__ __forceinline__ float LoadAsFloat32Dev(InT val) {
  if constexpr (kIsFloat16) {
    return __half2float(__ushort_as_half(val));
  } else {
    return static_cast<float>(val);
  }
}

template <typename InT, bool kIsFloat16, typename OutT>
__device__ __forceinline__ OutT LoadAsOutDev(InT val) {
  if constexpr (kIsFloat16) {
    return static_cast<OutT>(__half2float(__ushort_as_half(val)));
  } else {
    return static_cast<OutT>(val);
  }
}

template <typename InT, bool kIsFloat16>
__device__ __forceinline__ bool IsNaNDev(InT raw) {
  if constexpr (kIsFloat16) {
    return isnan(__half2float(__ushort_as_half(raw)));
  } else if constexpr (std::is_floating_point<InT>::value) {
    return isnan(raw);
  } else {
    return false;
  }
}

template <typename InT, bool kIsFloat16>
__device__ __forceinline__ float NormalizeDev(InT raw,
                                              int32_t col,
                                              float ctr,
                                              float scl,
                                              const int64_t* __restrict__ rg_offsets,
                                              const float* __restrict__ rg_knots_x,
                                              const float* __restrict__ rg_knots_z) {
  float v = LoadAsFloat32Dev<InT, kIsFloat16>(raw);
  if (rg_offsets != nullptr) {
    const int64_t lo = rg_offsets[col];
    const int64_t hi = rg_offsets[col + 1];
    if (hi - lo >= 2) {
      if constexpr (kIsFloat16 || std::is_floating_point<InT>::value) {
        if (isnan(v)) {
          return 0.0f;
        }
      }
      if (v <= rg_knots_x[lo]) {
        return rg_knots_z[lo];
      }
      if (v >= rg_knots_x[hi - 1]) {
        return rg_knots_z[hi - 1];
      }
      int64_t l = lo;
      int64_t r = hi - 1;
      while (l + 1 < r) {
        const int64_t mid = l + ((r - l) >> 1);
        if (rg_knots_x[mid] <= v) {
          l = mid;
        } else {
          r = mid;
        }
      }
      const float dx = __fsub_rn(rg_knots_x[l + 1], rg_knots_x[l]);
      float t;
      if (isfinite(dx)) {
        t = __fdiv_rn(__fsub_rn(v, rg_knots_x[l]), dx);
      } else {
        const float half_dx = __fsub_rn(__fmul_rn(rg_knots_x[l + 1], 0.5f), __fmul_rn(rg_knots_x[l], 0.5f));
        t = __fdiv_rn(__fsub_rn(__fmul_rn(v, 0.5f), __fmul_rn(rg_knots_x[l], 0.5f)), half_dx);
      }
      return __fadd_rn(rg_knots_z[l], __fmul_rn(t, __fsub_rn(rg_knots_z[l + 1], rg_knots_z[l])));
    }
  }
  if constexpr (kIsFloat16 || std::is_floating_point<InT>::value) {
    if (isnan(v)) {
      v = ctr;
    }
  }
  return __fdiv_rn(__fsub_rn(v, ctr), scl);
}

// Fast path: 1 block per row, cooperatively normalize row into shared memory once,
// simultaneously copy original columns if requested, then compute all K projections from shared memory.
template <typename InT, bool kIsFloat16, typename OutT>
__global__ void ObliqueTransformSharedKernel(const InT* __restrict__ src,
                                             int64_t nrow,
                                             int32_t ncol,
                                             int64_t row_stride,
                                             int32_t num_proj,
                                             const int64_t* __restrict__ proj_offsets,
                                             const int32_t* __restrict__ proj_cols,
                                             const float* __restrict__ proj_weights,
                                             const float* __restrict__ center,
                                             const float* __restrict__ scale,
                                             const int64_t* __restrict__ rg_offsets,
                                             const float* __restrict__ rg_knots_x,
                                             const float* __restrict__ rg_knots_z,
                                             int copy_orig,
                                             int64_t out_row_stride,
                                             OutT* __restrict__ dst) {
  extern __shared__ float smem_norm[];
  const int64_t orig_cols = copy_orig ? static_cast<int64_t>(ncol) : 0;

  for (int64_t row = static_cast<int64_t>(blockIdx.x); row < nrow; row += static_cast<int64_t>(gridDim.x)) {
    const InT* in_row = src + row * row_stride;
    OutT* out_row = dst + row * out_row_stride;

    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < ncol; c += static_cast<int32_t>(blockDim.x)) {
      const InT raw = in_row[c];
      if (copy_orig) {
        out_row[c] = LoadAsOutDev<InT, kIsFloat16, OutT>(raw);
      }
      smem_norm[c] = NormalizeDev<InT, kIsFloat16>(raw, c, center[c], scale[c], rg_offsets, rg_knots_x, rg_knots_z);
    }
    __syncthreads();

    OutT* out_proj = out_row + orig_cols;
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < num_proj; j += static_cast<int32_t>(blockDim.x)) {
      const int64_t t_start = proj_offsets[j];
      const int64_t t_end = proj_offsets[j + 1];
      float acc = 0.0f;
      for (int64_t t = t_start; t < t_end; ++t) {
        acc = __fadd_rn(acc, __fmul_rn(smem_norm[proj_cols[t]], proj_weights[t]));
      }
      out_proj[j] = static_cast<OutT>(acc);
    }
    __syncthreads();
  }
}

// General fused kernel: arbitrary ncol, arbitrary positive/negative row_stride and col_stride.
// Coalesced writes along output columns with zero integer divisions in the hot loop.
template <typename InT, bool kIsFloat16, typename OutT>
__global__ void ObliqueTransformDirectKernel(const InT* __restrict__ src,
                                             int64_t nrow,
                                             int32_t ncol,
                                             int64_t row_stride,
                                             int64_t col_stride,
                                             int32_t num_proj,
                                             const int64_t* __restrict__ proj_offsets,
                                             const int32_t* __restrict__ proj_cols,
                                             const float* __restrict__ proj_weights,
                                             const float* __restrict__ center,
                                             const float* __restrict__ scale,
                                             const int64_t* __restrict__ rg_offsets,
                                             const float* __restrict__ rg_knots_x,
                                             const float* __restrict__ rg_knots_z,
                                             int copy_orig,
                                             int64_t out_row_stride,
                                             OutT* __restrict__ dst) {
  const int64_t orig_cols = copy_orig ? static_cast<int64_t>(ncol) : 0;
  const int64_t out_cols = orig_cols + static_cast<int64_t>(num_proj);
  const int64_t col_step = static_cast<int64_t>(gridDim.y) * static_cast<int64_t>(blockDim.x);

  for (int64_t row = static_cast<int64_t>(blockIdx.x); row < nrow; row += static_cast<int64_t>(gridDim.x)) {
    const InT* in_row = src + row * row_stride;
    OutT* out_row = dst + row * out_row_stride;
    for (int64_t col = static_cast<int64_t>(blockIdx.y) * static_cast<int64_t>(blockDim.x) +
                       static_cast<int64_t>(threadIdx.x);
         col < out_cols;
         col += col_step) {
      if (col < orig_cols) {
        out_row[col] = LoadAsOutDev<InT, kIsFloat16, OutT>(in_row[col * col_stride]);
      } else {
        const int32_t j = static_cast<int32_t>(col - orig_cols);
        const int64_t t_start = proj_offsets[j];
        const int64_t t_end = proj_offsets[j + 1];
        float acc = 0.0f;
        for (int64_t t = t_start; t < t_end; ++t) {
          const int32_t feat = proj_cols[t];
          const InT raw = in_row[static_cast<int64_t>(feat) * col_stride];
          acc = __fadd_rn(
              acc, __fmul_rn(NormalizeDev<InT, kIsFloat16>(
                                 raw, feat, center[feat], scale[feat], rg_offsets, rg_knots_x, rg_knots_z),
                             proj_weights[t]));
        }
        out_row[col] = static_cast<OutT>(acc);
      }
    }
  }
}

template <typename InT, bool kIsFloat16, typename OutT>
__global__ void EmbeddedObliqueNaSummaryKernel(const InT* __restrict__ src,
                                               int64_t nrow,
                                               int32_t limit,
                                               int64_t row_stride,
                                               int64_t col_stride,
                                               int32_t na_blocks,
                                               int64_t dst_offset,
                                               int64_t out_row_stride,
                                               OutT* __restrict__ dst) {
  const int64_t step = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       row < nrow;
       row += step) {
    const InT* in_row = src + row * row_stride;
    OutT* out_na = dst + row * out_row_stride + dst_offset;
    int32_t block_counts[EmbeddedObliquePool::kMaxNaSummaryBlocks];
    for (int32_t b = 0; b < na_blocks; ++b) {
      block_counts[b] = 0;
    }
    int32_t total_na = 0;
    if constexpr (kIsFloat16 || std::is_floating_point<InT>::value) {
      for (int32_t c = 0; c < limit; ++c) {
        if (IsNaNDev<InT, kIsFloat16>(in_row[static_cast<int64_t>(c) * col_stride])) {
          ++total_na;
          const int32_t b = static_cast<int32_t>((static_cast<int64_t>(c) * na_blocks) / limit);
          ++block_counts[b];
        }
      }
    }
    out_na[0] = static_cast<OutT>(total_na);
    for (int32_t b = 0; b < na_blocks; ++b) {
      out_na[1 + b] = static_cast<OutT>(block_counts[b]);
    }
  }
}

template <typename InT, bool kIsFloat16, typename OutT>
void LaunchObliqueTransformCUDA(const InT* src,
                                int64_t nrow,
                                int32_t ncol,
                                int64_t row_stride,
                                int64_t col_stride,
                                int32_t num_proj,
                                int64_t total_terms,
                                const int64_t* d_offsets,
                                const int32_t* d_cols,
                                const float* d_weights,
                                const float* d_center,
                                const float* d_scale,
                                const int64_t* d_rg_offsets,
                                const float* d_rg_knots_x,
                                const float* d_rg_knots_z,
                                int copy_orig,
                                int64_t out_row_stride,
                                OutT* dst,
                                cudaStream_t stream) {
  const int64_t orig_cols = copy_orig ? static_cast<int64_t>(ncol) : 0;
  const int64_t out_cols = orig_cols + static_cast<int64_t>(num_proj);
  const bool use_shared =
      (col_stride == 1) && (ncol > 0) && (ncol <= kMaxSharedNormCols) &&
      (num_proj > 0) && (total_terms >= static_cast<int64_t>(ncol));
  if (use_shared) {
    const unsigned int grid_x = static_cast<unsigned int>(std::min<int64_t>(nrow, 262144LL));
    const size_t smem_bytes = static_cast<size_t>(ncol) * sizeof(float);
    ObliqueTransformSharedKernel<InT, kIsFloat16, OutT><<<grid_x, kObliqueBlockThreads, smem_bytes, stream>>>(
        src, nrow, ncol, row_stride, num_proj, d_offsets, d_cols, d_weights, d_center, d_scale,
        d_rg_offsets, d_rg_knots_x, d_rg_knots_z, copy_orig, out_row_stride, dst);
  } else {
    const unsigned int grid_x = static_cast<unsigned int>(std::min<int64_t>(nrow, 262144LL));
    const int64_t col_blocks = (out_cols + kObliqueBlockThreads - 1) / kObliqueBlockThreads;
    const unsigned int grid_y = static_cast<unsigned int>(std::min<int64_t>(std::max<int64_t>(1, col_blocks), 65535LL));
    dim3 grid(grid_x, grid_y, 1);
    ObliqueTransformDirectKernel<InT, kIsFloat16, OutT><<<grid, kObliqueBlockThreads, 0, stream>>>(
        src, nrow, ncol, row_stride, col_stride, num_proj,
        d_offsets, d_cols, d_weights, d_center, d_scale,
        d_rg_offsets, d_rg_knots_x, d_rg_knots_z, copy_orig, out_row_stride, dst);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename OutT>
void DispatchObliqueTransformCUDAIn(const void* data,
                                    int data_type,
                                    int64_t nrow,
                                    int32_t ncol,
                                    int64_t row_stride,
                                    int64_t col_stride,
                                    int32_t num_proj,
                                    int64_t total_terms,
                                    const int64_t* d_offsets,
                                    const int32_t* d_cols,
                                    const float* d_weights,
                                    const float* d_center,
                                    const float* d_scale,
                                    const int64_t* d_rg_offsets,
                                    const float* d_rg_knots_x,
                                    const float* d_rg_knots_z,
                                    int copy_orig,
                                    int64_t out_row_stride,
                                    OutT* out,
                                    cudaStream_t stream) {
  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
      LaunchObliqueTransformCUDA<float, false, OutT>(
          reinterpret_cast<const float*>(data), nrow, ncol, row_stride, col_stride, num_proj, total_terms,
          d_offsets, d_cols, d_weights, d_center, d_scale, d_rg_offsets, d_rg_knots_x, d_rg_knots_z,
          copy_orig, out_row_stride, out, stream);
      break;
    case C_API_DTYPE_FLOAT64:
      LaunchObliqueTransformCUDA<double, false, OutT>(
          reinterpret_cast<const double*>(data), nrow, ncol, row_stride, col_stride, num_proj, total_terms,
          d_offsets, d_cols, d_weights, d_center, d_scale, d_rg_offsets, d_rg_knots_x, d_rg_knots_z,
          copy_orig, out_row_stride, out, stream);
      break;
    case C_API_DTYPE_INT32:
      LaunchObliqueTransformCUDA<int32_t, false, OutT>(
          reinterpret_cast<const int32_t*>(data), nrow, ncol, row_stride, col_stride, num_proj, total_terms,
          d_offsets, d_cols, d_weights, d_center, d_scale, d_rg_offsets, d_rg_knots_x, d_rg_knots_z,
          copy_orig, out_row_stride, out, stream);
      break;
    case C_API_DTYPE_INT64:
      LaunchObliqueTransformCUDA<int64_t, false, OutT>(
          reinterpret_cast<const int64_t*>(data), nrow, ncol, row_stride, col_stride, num_proj, total_terms,
          d_offsets, d_cols, d_weights, d_center, d_scale, d_rg_offsets, d_rg_knots_x, d_rg_knots_z,
          copy_orig, out_row_stride, out, stream);
      break;
    case C_API_DTYPE_INT8:
      LaunchObliqueTransformCUDA<int8_t, false, OutT>(
          reinterpret_cast<const int8_t*>(data), nrow, ncol, row_stride, col_stride, num_proj, total_terms,
          d_offsets, d_cols, d_weights, d_center, d_scale, d_rg_offsets, d_rg_knots_x, d_rg_knots_z,
          copy_orig, out_row_stride, out, stream);
      break;
    case C_API_DTYPE_INT16:
      LaunchObliqueTransformCUDA<int16_t, false, OutT>(
          reinterpret_cast<const int16_t*>(data), nrow, ncol, row_stride, col_stride, num_proj, total_terms,
          d_offsets, d_cols, d_weights, d_center, d_scale, d_rg_offsets, d_rg_knots_x, d_rg_knots_z,
          copy_orig, out_row_stride, out, stream);
      break;
    case C_API_DTYPE_UINT8:
      LaunchObliqueTransformCUDA<uint8_t, false, OutT>(
          reinterpret_cast<const uint8_t*>(data), nrow, ncol, row_stride, col_stride, num_proj, total_terms,
          d_offsets, d_cols, d_weights, d_center, d_scale, d_rg_offsets, d_rg_knots_x, d_rg_knots_z,
          copy_orig, out_row_stride, out, stream);
      break;
    case C_API_DTYPE_UINT16:
      LaunchObliqueTransformCUDA<uint16_t, false, OutT>(
          reinterpret_cast<const uint16_t*>(data), nrow, ncol, row_stride, col_stride, num_proj, total_terms,
          d_offsets, d_cols, d_weights, d_center, d_scale, d_rg_offsets, d_rg_knots_x, d_rg_knots_z,
          copy_orig, out_row_stride, out, stream);
      break;
    case C_API_DTYPE_FLOAT16:
      LaunchObliqueTransformCUDA<uint16_t, true, OutT>(
          reinterpret_cast<const uint16_t*>(data), nrow, ncol, row_stride, col_stride, num_proj, total_terms,
          d_offsets, d_cols, d_weights, d_center, d_scale, d_rg_offsets, d_rg_knots_x, d_rg_knots_z,
          copy_orig, out_row_stride, out, stream);
      break;
    default:
      Log::Fatal("FLC_ObliqueTransformCUDA: unsupported data_type %d", data_type);
  }
}

template <typename OutT>
void LaunchNaSummaryCUDA(const void* data,
                         int data_type,
                         int64_t nrow,
                         int32_t limit,
                         int64_t row_stride,
                         int64_t col_stride,
                         int32_t na_blocks,
                         int64_t dst_offset,
                         int64_t out_row_stride,
                         OutT* out,
                         cudaStream_t stream) {
  const int64_t row_blocks = (nrow + kObliqueBlockThreads - 1) / kObliqueBlockThreads;
  const unsigned int grid_x = static_cast<unsigned int>(std::min<int64_t>(std::max<int64_t>(1, row_blocks), 262144LL));
  if (data_type == C_API_DTYPE_FLOAT32) {
    EmbeddedObliqueNaSummaryKernel<float, false, OutT><<<grid_x, kObliqueBlockThreads, 0, stream>>>(
        reinterpret_cast<const float*>(data), nrow, limit, row_stride, col_stride,
        na_blocks, dst_offset, out_row_stride, out);
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    EmbeddedObliqueNaSummaryKernel<double, false, OutT><<<grid_x, kObliqueBlockThreads, 0, stream>>>(
        reinterpret_cast<const double*>(data), nrow, limit, row_stride, col_stride,
        na_blocks, dst_offset, out_row_stride, out);
  } else {
    Log::Fatal("LaunchNaSummaryCUDA: unsupported data_type %d", data_type);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

template <typename InT, bool kIsFloat16>
__global__ void GatherSampleRowsKernel(const InT* __restrict__ src,
                                       int32_t ncol,
                                       int64_t row_stride,
                                       int64_t col_stride,
                                       const int64_t* __restrict__ sample_row_indices,
                                       int64_t num_sample_rows,
                                       float* __restrict__ dst) {
  const int64_t col_step = static_cast<int64_t>(gridDim.y) * static_cast<int64_t>(blockDim.x);
  for (int64_t s = static_cast<int64_t>(blockIdx.x); s < num_sample_rows; s += static_cast<int64_t>(gridDim.x)) {
    const int64_t src_row = (sample_row_indices != nullptr) ? sample_row_indices[s] : s;
    const InT* in_row = src + src_row * row_stride;
    float* out_row = dst + s * static_cast<int64_t>(ncol);
    for (int64_t c = static_cast<int64_t>(blockIdx.y) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
         c < static_cast<int64_t>(ncol);
         c += col_step) {
      out_row[c] = LoadAsFloat32Dev<InT, kIsFloat16>(in_row[c * col_stride]);
    }
  }
}

template <typename InT, bool kIsFloat16>
void LaunchGatherSampleRows(const InT* src,
                            int32_t ncol,
                            int64_t row_stride,
                            int64_t col_stride,
                            const int64_t* d_sample_rows,
                            int64_t num_sample_rows,
                            float* d_out,
                            cudaStream_t stream) {
  const unsigned int grid_x = static_cast<unsigned int>(std::min<int64_t>(num_sample_rows, 262144LL));
  const int64_t col_blocks = (static_cast<int64_t>(ncol) + kObliqueBlockThreads - 1) / kObliqueBlockThreads;
  const unsigned int grid_y = static_cast<unsigned int>(std::min<int64_t>(std::max<int64_t>(1, col_blocks), 65535LL));
  dim3 grid(grid_x, grid_y, 1);
  GatherSampleRowsKernel<InT, kIsFloat16><<<grid, kObliqueBlockThreads, 0, stream>>>(
      src, ncol, row_stride, col_stride, d_sample_rows, num_sample_rows, d_out);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace

void ObliqueTransformCUDARankGauss(const void* data,
                                   int data_type,
                                   int64_t nrow,
                                   int32_t ncol,
                                   int64_t row_stride,
                                   int64_t col_stride,
                                   int32_t num_proj,
                                   const int64_t* proj_offsets,
                                   const int32_t* proj_cols,
                                   const float* proj_weights,
                                   const float* center,
                                   const float* scale,
                                   const int64_t* rg_offsets,
                                   const float* rg_knots_x,
                                   const float* rg_knots_z,
                                   int copy_orig,
                                   int out_dtype,
                                   void* out,
                                   int device_id,
                                   void* cuda_stream) {
  const char* api_name = (rg_offsets != nullptr) ? "FLC_ObliqueTransformCUDARankGauss" : "FLC_ObliqueTransformCUDA";
  const int64_t total_terms = ValidateObliqueTransformArgs(
      api_name, data, data_type, nrow, ncol, num_proj,
      proj_offsets, proj_cols, proj_weights, center, scale, copy_orig, out_dtype, out);
  const int64_t total_rg = ValidateRankGaussTransformArgs(
      api_name, ncol, rg_offsets, rg_knots_x, rg_knots_z);

  const int64_t orig_cols = copy_orig ? static_cast<int64_t>(ncol) : 0;
  const int64_t out_cols = orig_cols + static_cast<int64_t>(num_proj);
  if (nrow == 0 || out_cols == 0) {
    return;
  }

  if (const char* missing_driver = CudaDriverShim::MissingDriverMessage()) {
    Log::Fatal("%s", missing_driver);
  }

  const bool need_data = (orig_cols > 0 || total_terms > 0);
  const int resolved_device = ResolveAndValidateDevicePtrs(
      "FLC_ObliqueTransformCUDA", data, need_data, out, true, device_id);
  ScopedCudaDevice dev_guard(resolved_device);
  CheckCUDADeviceSupportsThisBuild(resolved_device);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  const cudaError_t cap_err = cudaStreamIsCapturing(stream, &capture_status);
  if (cap_err == cudaSuccess && capture_status != cudaStreamCaptureStatusNone) {
    Log::Fatal("FLC_ObliqueTransformCUDA: cannot run while cuda_stream is capturing a CUDA graph");
  } else if (cap_err != cudaSuccess) {
    (void)cudaGetLastError();
  }

  // Zero-term & copy_orig==0 fast path: just zero the output buffer on device.
  if (orig_cols == 0 && total_terms == 0) {
    const size_t elem_bytes = (out_dtype == C_API_DTYPE_FLOAT64) ? sizeof(double) : sizeof(float);
    const size_t total_bytes = static_cast<size_t>(nrow) * static_cast<size_t>(out_cols) * elem_bytes;
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out, 0, total_bytes, stream));
    return;
  }

  // Pack all host projection metadata into one aligned contiguous upload.
  const size_t off_bytes = (num_proj > 0) ? (static_cast<size_t>(num_proj) + 1u) * sizeof(int64_t) : 0u;
  const size_t col_bytes = static_cast<size_t>(total_terms) * sizeof(int32_t);
  const size_t w_bytes = static_cast<size_t>(total_terms) * sizeof(float);
  const size_t stat_bytes = (total_terms > 0) ? static_cast<size_t>(ncol) * sizeof(float) : 0u;
  const bool has_rg = (total_terms > 0 && total_rg > 0);
  const size_t rg_off_bytes = has_rg ? (static_cast<size_t>(ncol) + 1u) * sizeof(int64_t) : 0u;
  const size_t rg_val_bytes = has_rg ? static_cast<size_t>(total_rg) * sizeof(float) : 0u;

  const size_t off_pos = 0u;
  const size_t col_pos = AlignUp8(off_pos + off_bytes);
  const size_t w_pos = AlignUp8(col_pos + col_bytes);
  const size_t ctr_pos = AlignUp8(w_pos + w_bytes);
  const size_t scl_pos = AlignUp8(ctr_pos + stat_bytes);
  const size_t rg_off_pos = AlignUp8(scl_pos + stat_bytes);
  const size_t rg_x_pos = AlignUp8(rg_off_pos + rg_off_bytes);
  const size_t rg_z_pos = AlignUp8(rg_x_pos + rg_val_bytes);
  const size_t packed_bytes = AlignUp8(rg_z_pos + rg_val_bytes);

  auto device_ring = GetObliqueMetaCache().GetDeviceRing(resolved_device);
  std::lock_guard<std::mutex> lock(device_ring->mu);
  ObliqueDeviceMetaSlot& slot = device_ring->ring[device_ring->next_slot];
  device_ring->next_slot = (device_ring->next_slot + 1) % kMetaRingSlots;

  const int64_t* d_offsets = nullptr;
  const int32_t* d_cols = nullptr;
  const float* d_weights = nullptr;
  const float* d_center = nullptr;
  const float* d_scale = nullptr;
  const int64_t* d_rg_offsets = nullptr;
  const float* d_rg_knots_x = nullptr;
  const float* d_rg_knots_z = nullptr;

  // Guard ensures done_event is recorded even if kernel launch throws after H2D copy is enqueued.
  struct PendingEventGuard {
    ObliqueDeviceMetaSlot* slot = nullptr;
    cudaStream_t stream = nullptr;
    bool armed = false;
    ~PendingEventGuard() {
      if (armed && slot != nullptr && slot->done_event != nullptr) {
        if (cudaEventRecord(slot->done_event, stream) == cudaSuccess) {
          slot->has_pending = true;
        }
      }
    }
  } pending_guard{&slot, stream, false};

  if (packed_bytes > 0) {
    if (slot.has_pending) {
      const cudaError_t query = cudaEventQuery(slot.done_event);
      if (query == cudaErrorNotReady) {
        CUDASUCCESS_OR_FATAL(cudaEventSynchronize(slot.done_event));
      } else if (query != cudaSuccess) {
        CUDASUCCESS_OR_FATAL(query);
      }
      slot.has_pending = false;
    }
    slot.EnsureCapacity(packed_bytes);
    if (off_bytes > 0) {
      std::memcpy(slot.h_pinned + off_pos, proj_offsets, off_bytes);
    }
    if (col_bytes > 0) {
      std::memcpy(slot.h_pinned + col_pos, proj_cols, col_bytes);
    }
    if (w_bytes > 0) {
      std::memcpy(slot.h_pinned + w_pos, proj_weights, w_bytes);
    }
    if (stat_bytes > 0) {
      std::memcpy(slot.h_pinned + ctr_pos, center, stat_bytes);
      std::memcpy(slot.h_pinned + scl_pos, scale, stat_bytes);
    }
    if (has_rg) {
      std::memcpy(slot.h_pinned + rg_off_pos, rg_offsets, rg_off_bytes);
      std::memcpy(slot.h_pinned + rg_x_pos, rg_knots_x, rg_val_bytes);
      std::memcpy(slot.h_pinned + rg_z_pos, rg_knots_z, rg_val_bytes);
    }
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(slot.d_buf, slot.h_pinned, packed_bytes, cudaMemcpyHostToDevice, stream));
    pending_guard.armed = true;
    if (off_bytes > 0) {
      d_offsets = reinterpret_cast<const int64_t*>(slot.d_buf + off_pos);
    }
    if (col_bytes > 0) {
      d_cols = reinterpret_cast<const int32_t*>(slot.d_buf + col_pos);
    }
    if (w_bytes > 0) {
      d_weights = reinterpret_cast<const float*>(slot.d_buf + w_pos);
    }
    if (stat_bytes > 0) {
      d_center = reinterpret_cast<const float*>(slot.d_buf + ctr_pos);
      d_scale = reinterpret_cast<const float*>(slot.d_buf + scl_pos);
    }
    if (has_rg) {
      d_rg_offsets = reinterpret_cast<const int64_t*>(slot.d_buf + rg_off_pos);
      d_rg_knots_x = reinterpret_cast<const float*>(slot.d_buf + rg_x_pos);
      d_rg_knots_z = reinterpret_cast<const float*>(slot.d_buf + rg_z_pos);
    }
  }

  if (out_dtype == C_API_DTYPE_FLOAT32) {
    DispatchObliqueTransformCUDAIn<float>(
        data, data_type, nrow, ncol, row_stride, col_stride, num_proj, total_terms,
        d_offsets, d_cols, d_weights, d_center, d_scale,
        d_rg_offsets, d_rg_knots_x, d_rg_knots_z, copy_orig, out_cols,
        reinterpret_cast<float*>(out), stream);
  } else {
    DispatchObliqueTransformCUDAIn<double>(
        data, data_type, nrow, ncol, row_stride, col_stride, num_proj, total_terms,
        d_offsets, d_cols, d_weights, d_center, d_scale,
        d_rg_offsets, d_rg_knots_x, d_rg_knots_z, copy_orig, out_cols,
        reinterpret_cast<double*>(out), stream);
  }

  if (packed_bytes > 0) {
    CUDASUCCESS_OR_FATAL(cudaEventRecord(slot.done_event, stream));
    slot.has_pending = true;
    pending_guard.armed = false;
  }
}

void ObliqueTransformCUDA(const void* data,
                          int data_type,
                          int64_t nrow,
                          int32_t ncol,
                          int64_t row_stride,
                          int64_t col_stride,
                          int32_t num_proj,
                          const int64_t* proj_offsets,
                          const int32_t* proj_cols,
                          const float* proj_weights,
                          const float* center,
                          const float* scale,
                          int copy_orig,
                          int out_dtype,
                          void* out,
                          int device_id,
                          void* cuda_stream) {
  ObliqueTransformCUDARankGauss(
      data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
      proj_offsets, proj_cols, proj_weights, center, scale,
      /*rg_offsets=*/nullptr, /*rg_knots_x=*/nullptr, /*rg_knots_z=*/nullptr,
      copy_orig, out_dtype, out, device_id, cuda_stream);
}

void ObliqueGatherSampleRowsCUDA(const void* data,
                                 int data_type,
                                 int64_t /*nrow*/,
                                 int32_t ncol,
                                 int64_t row_stride,
                                 int64_t col_stride,
                                 const int64_t* sample_row_indices,
                                 int64_t num_sample_rows,
                                 int device_id,
                                 void* cuda_stream,
                                 float* out_host_sample) {
  if (num_sample_rows <= 0 || ncol <= 0) {
    return;
  }
  if (const char* missing_driver = CudaDriverShim::MissingDriverMessage()) {
    Log::Fatal("%s", missing_driver);
  }
  const int resolved_device = ResolveAndValidateDevicePtrs(
      "FLC_ObliquePoolFit", data, true, nullptr, false, device_id);
  ScopedCudaDevice dev_guard(resolved_device);
  CheckCUDADeviceSupportsThisBuild(resolved_device);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  const cudaError_t cap_err = cudaStreamIsCapturing(stream, &capture_status);
  if (cap_err == cudaSuccess && capture_status != cudaStreamCaptureStatusNone) {
    Log::Fatal("FLC_ObliquePoolFit: cannot run while cuda_stream is capturing a CUDA graph");
  } else if (cap_err != cudaSuccess) {
    (void)cudaGetLastError();
  }

  ScopedDeviceBuffer d_indices;
  const int64_t* d_indices_ptr = nullptr;
  if (sample_row_indices != nullptr) {
    const size_t idx_bytes = static_cast<size_t>(num_sample_rows) * sizeof(int64_t);
    d_indices.Allocate(idx_bytes);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(d_indices.ptr, sample_row_indices, idx_bytes, cudaMemcpyHostToDevice, stream));
    d_indices_ptr = reinterpret_cast<const int64_t*>(d_indices.ptr);
  }

  const size_t out_bytes = static_cast<size_t>(num_sample_rows) * static_cast<size_t>(ncol) * sizeof(float);
  ScopedDeviceBuffer d_out;
  d_out.Allocate(out_bytes);
  float* d_out_ptr = reinterpret_cast<float*>(d_out.ptr);

  switch (data_type) {
    case C_API_DTYPE_FLOAT32:
      LaunchGatherSampleRows<float, false>(reinterpret_cast<const float*>(data), ncol, row_stride, col_stride, d_indices_ptr, num_sample_rows, d_out_ptr, stream);
      break;
    case C_API_DTYPE_FLOAT64:
      LaunchGatherSampleRows<double, false>(reinterpret_cast<const double*>(data), ncol, row_stride, col_stride, d_indices_ptr, num_sample_rows, d_out_ptr, stream);
      break;
    case C_API_DTYPE_INT32:
      LaunchGatherSampleRows<int32_t, false>(reinterpret_cast<const int32_t*>(data), ncol, row_stride, col_stride, d_indices_ptr, num_sample_rows, d_out_ptr, stream);
      break;
    case C_API_DTYPE_INT64:
      LaunchGatherSampleRows<int64_t, false>(reinterpret_cast<const int64_t*>(data), ncol, row_stride, col_stride, d_indices_ptr, num_sample_rows, d_out_ptr, stream);
      break;
    case C_API_DTYPE_INT8:
      LaunchGatherSampleRows<int8_t, false>(reinterpret_cast<const int8_t*>(data), ncol, row_stride, col_stride, d_indices_ptr, num_sample_rows, d_out_ptr, stream);
      break;
    case C_API_DTYPE_INT16:
      LaunchGatherSampleRows<int16_t, false>(reinterpret_cast<const int16_t*>(data), ncol, row_stride, col_stride, d_indices_ptr, num_sample_rows, d_out_ptr, stream);
      break;
    case C_API_DTYPE_UINT8:
      LaunchGatherSampleRows<uint8_t, false>(reinterpret_cast<const uint8_t*>(data), ncol, row_stride, col_stride, d_indices_ptr, num_sample_rows, d_out_ptr, stream);
      break;
    case C_API_DTYPE_UINT16:
      LaunchGatherSampleRows<uint16_t, false>(reinterpret_cast<const uint16_t*>(data), ncol, row_stride, col_stride, d_indices_ptr, num_sample_rows, d_out_ptr, stream);
      break;
    case C_API_DTYPE_FLOAT16:
      LaunchGatherSampleRows<uint16_t, true>(reinterpret_cast<const uint16_t*>(data), ncol, row_stride, col_stride, d_indices_ptr, num_sample_rows, d_out_ptr, stream);
      break;
    default:
      Log::Fatal("FLC_ObliquePoolFit: unsupported data_type %d", data_type);
  }

  CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(out_host_sample, d_out_ptr, out_bytes, cudaMemcpyDeviceToHost, stream));
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
}

CUDADeviceObliquePool::CUDADeviceObliquePool(const EmbeddedObliquePool& host_pool, int device_id)
    : device_id_(device_id),
      num_raw_features_(host_pool.num_raw_features),
      num_proj_(host_pool.num_proj),
      na_summary_blocks_(host_pool.na_summary_blocks),
      na_raw_limit_(host_pool.EffectiveNaRawLimit()),
      total_terms_(host_pool.TotalTerms()) {
  ScopedCudaDevice dev_guard(device_id_);
  const bool has_rg = host_pool.HasRankGauss();
  const size_t offsets_bytes = static_cast<size_t>(num_proj_ + 1) * sizeof(int64_t);
  const size_t cols_bytes = static_cast<size_t>(total_terms_) * sizeof(int32_t);
  const size_t weights_bytes = static_cast<size_t>(total_terms_) * sizeof(float);
  const size_t center_bytes = static_cast<size_t>(num_raw_features_) * sizeof(float);
  const size_t scale_bytes = static_cast<size_t>(num_raw_features_) * sizeof(float);
  const size_t rg_off_bytes = has_rg ? static_cast<size_t>(num_raw_features_ + 1) * sizeof(int64_t) : 0u;
  const size_t rg_val_bytes = has_rg ? static_cast<size_t>(host_pool.TotalRankGaussKnots()) * sizeof(float) : 0u;

  const size_t off_offsets = 0;
  const size_t off_cols = AlignUp8(off_offsets + offsets_bytes);
  const size_t off_weights = AlignUp8(off_cols + cols_bytes);
  const size_t off_center = AlignUp8(off_weights + weights_bytes);
  const size_t off_scale = AlignUp8(off_center + center_bytes);
  const size_t off_rg_off = AlignUp8(off_scale + scale_bytes);
  const size_t off_rg_x = AlignUp8(off_rg_off + rg_off_bytes);
  const size_t off_rg_z = AlignUp8(off_rg_x + rg_val_bytes);
  const size_t total_bytes = AlignUp8(off_rg_z + rg_val_bytes);

  std::vector<uint8_t> host_packed(total_bytes, 0);
  std::memcpy(host_packed.data() + off_offsets, host_pool.proj_offsets.data(), offsets_bytes);
  if (cols_bytes > 0) {
    std::memcpy(host_packed.data() + off_cols, host_pool.proj_cols.data(), cols_bytes);
    std::memcpy(host_packed.data() + off_weights, host_pool.proj_weights_f32.data(), weights_bytes);
  }
  std::memcpy(host_packed.data() + off_center, host_pool.center_f32.data(), center_bytes);
  std::memcpy(host_packed.data() + off_scale, host_pool.scale_f32.data(), scale_bytes);
  if (has_rg) {
    std::memcpy(host_packed.data() + off_rg_off, host_pool.rg_offsets.data(), rg_off_bytes);
    std::memcpy(host_packed.data() + off_rg_x, host_pool.rg_knots_x_f32.data(), rg_val_bytes);
    std::memcpy(host_packed.data() + off_rg_z, host_pool.rg_knots_z_f32.data(), rg_val_bytes);
  }

  device_buf_.Resize(total_bytes);
  CopyFromHostToCUDADevice<uint8_t>(device_buf_.RawData(), host_packed.data(), total_bytes, __FILE__, __LINE__);

  uint8_t* base = device_buf_.RawData();
  d_offsets_ = reinterpret_cast<const int64_t*>(base + off_offsets);
  d_cols_ = reinterpret_cast<const int32_t*>(base + off_cols);
  d_weights_ = reinterpret_cast<const float*>(base + off_weights);
  d_center_ = reinterpret_cast<const float*>(base + off_center);
  d_scale_ = reinterpret_cast<const float*>(base + off_scale);
  if (has_rg) {
    d_rg_offsets_ = reinterpret_cast<const int64_t*>(base + off_rg_off);
    d_rg_knots_x_ = reinterpret_cast<const float*>(base + off_rg_x);
    d_rg_knots_z_ = reinterpret_cast<const float*>(base + off_rg_z);
  }
}

void LaunchEmbeddedObliqueTransformCUDA(const CUDADeviceObliquePool& dev_pool,
                                        const void* d_src,
                                        int data_type,
                                        int64_t nrow,
                                        int64_t row_stride,
                                        int64_t col_stride,
                                        void* d_dst,
                                        cudaStream_t stream) {
  if (nrow <= 0) {
    return;
  }
  const int64_t out_row_stride = static_cast<int64_t>(dev_pool.total_augmented_features());
  const int64_t na_dst_offset = static_cast<int64_t>(dev_pool.num_raw_features()) +
                                static_cast<int64_t>(dev_pool.num_proj());
  if (data_type == C_API_DTYPE_FLOAT32) {
    DispatchObliqueTransformCUDAIn<float>(
        d_src, data_type, nrow, dev_pool.num_raw_features(), row_stride, col_stride,
        dev_pool.num_proj(), dev_pool.total_terms(),
        dev_pool.d_offsets(), dev_pool.d_cols(), dev_pool.d_weights(),
        dev_pool.d_center(), dev_pool.d_scale(),
        dev_pool.d_rg_offsets(), dev_pool.d_rg_knots_x(), dev_pool.d_rg_knots_z(),
        /*copy_orig=*/1, out_row_stride,
        reinterpret_cast<float*>(d_dst), stream);
    if (dev_pool.na_summary_blocks() > 0) {
      LaunchNaSummaryCUDA<float>(
          d_src, data_type, nrow, dev_pool.na_raw_limit(), row_stride, col_stride,
          dev_pool.na_summary_blocks(), na_dst_offset, out_row_stride,
          reinterpret_cast<float*>(d_dst), stream);
    }
  } else if (data_type == C_API_DTYPE_FLOAT64) {
    DispatchObliqueTransformCUDAIn<double>(
        d_src, data_type, nrow, dev_pool.num_raw_features(), row_stride, col_stride,
        dev_pool.num_proj(), dev_pool.total_terms(),
        dev_pool.d_offsets(), dev_pool.d_cols(), dev_pool.d_weights(),
        dev_pool.d_center(), dev_pool.d_scale(),
        dev_pool.d_rg_offsets(), dev_pool.d_rg_knots_x(), dev_pool.d_rg_knots_z(),
        /*copy_orig=*/1, out_row_stride,
        reinterpret_cast<double*>(d_dst), stream);
    if (dev_pool.na_summary_blocks() > 0) {
      LaunchNaSummaryCUDA<double>(
          d_src, data_type, nrow, dev_pool.na_raw_limit(), row_stride, col_stride,
          dev_pool.na_summary_blocks(), na_dst_offset, out_row_stride,
          reinterpret_cast<double*>(d_dst), stream);
    }
  } else {
    Log::Fatal("LaunchEmbeddedObliqueTransformCUDA: unsupported data_type %d", data_type);
  }
}

}  // namespace Falcata

#endif  // USE_CUDA
