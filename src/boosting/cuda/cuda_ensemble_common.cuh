/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_CUDA_CUDA_ENSEMBLE_COMMON_CUH_
#define FALCATA_SRC_BOOSTING_CUDA_CUDA_ENSEMBLE_COMMON_CUH_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_driver_shim.hpp>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/log.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace Falcata {
void CheckCUDADeviceSupportsThisBuild(int device_id);

namespace cuda_ensemble_detail {

constexpr int kBlockThreads = 256;
using CudaUll = unsigned long long int;  // NOLINT(runtime/int)
using CudaLl = long long int;  // NOLINT(runtime/int)

struct ScopedCudaDevice {
  int previous = -1;
  bool active = false;

  explicit ScopedCudaDevice(int target_device) {
    CUDASUCCESS_OR_FATAL(cudaGetDevice(&previous));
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

struct ScopedDeviceBuf {
  void* ptr = nullptr;
  size_t bytes = 0;

  ScopedDeviceBuf() = default;
  ~ScopedDeviceBuf() { Reset(); }

  void Reset() {
    if (ptr != nullptr) {
      (void)cudaFree(ptr);
      ptr = nullptr;
      bytes = 0;
    }
  }

  template <typename T = void>
  T* Release() noexcept {
    T* out = reinterpret_cast<T*>(ptr);
    ptr = nullptr;
    bytes = 0;
    return out;
  }

  void Allocate(size_t nbytes) {
    if (nbytes == 0) return;
    if (ptr != nullptr && bytes >= nbytes) return;
    Reset();
    CUDASUCCESS_OR_FATAL(cudaMalloc(&ptr, nbytes));
    bytes = nbytes;
  }

  template <typename T>
  T* As() {
    return reinterpret_cast<T*>(ptr);
  }

  template <typename T>
  const T* As() const {
    return reinterpret_cast<const T*>(ptr);
  }

  ScopedDeviceBuf(const ScopedDeviceBuf&) = delete;
  ScopedDeviceBuf& operator=(const ScopedDeviceBuf&) = delete;
};

enum class PtrLoc { kNull, kHost, kDevice, kManaged };

inline PtrLoc InspectPointer(const char* api_name,
                             const void* ptr,
                             const char* arg_name,
                             int requested_device,
                             int* inferred_device) {
  if (ptr == nullptr) return PtrLoc::kNull;
  cudaPointerAttributes attr;
  const cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
  if (err == cudaErrorInvalidValue) {
    (void)cudaGetLastError();
    return PtrLoc::kHost;
  }
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    Log::Fatal("%s: failed to query CUDA pointer attributes for %s (%s)",
               api_name, arg_name, cudaGetErrorString(err));
  }
  if (attr.type == cudaMemoryTypeDevice) {
    if (requested_device >= 0 && attr.device != requested_device) {
      Log::Fatal("%s: %s resides on CUDA device %d, expected device %d",
                 api_name, arg_name, attr.device, requested_device);
    }
    if (*inferred_device >= 0 && attr.device != *inferred_device) {
      Log::Fatal("%s: device pointers reside on different CUDA devices (%d vs %d)",
                 api_name, *inferred_device, attr.device);
    }
    *inferred_device = attr.device;
    return PtrLoc::kDevice;
  }
  if (attr.type == cudaMemoryTypeManaged) {
    return PtrLoc::kManaged;
  }
  return PtrLoc::kHost;
}

inline int ResolveEnsembleCudaDevice(const char* api_name,
                                     int requested_device,
                                     std::initializer_list<std::pair<const void*, const char*>> ptrs) {
  if (const char* missing_driver = CudaDriverShim::MissingDriverMessage()) {
    Log::Fatal("%s", missing_driver);
  }
  int inferred = -1;
  for (const auto& kv : ptrs) {
    (void)InspectPointer(api_name, kv.first, kv.second, requested_device, &inferred);
  }
  int target = requested_device;
  if (target < 0) {
    if (inferred >= 0) {
      target = inferred;
    } else {
      CUDASUCCESS_OR_FATAL(cudaGetDevice(&target));
    }
  }
  int count = 0;
  CUDASUCCESS_OR_FATAL(cudaGetDeviceCount(&count));
  if (target < 0 || target >= count) {
    Log::Fatal("%s: invalid CUDA device_id %d (available devices: %d)", api_name, target, count);
  }
  return target;
}

inline bool IsDeviceAccessible(const char* api_name, const void* ptr, const char* arg_name) {
  int dummy = -1;
  const PtrLoc loc = InspectPointer(api_name, ptr, arg_name, -1, &dummy);
  return loc == PtrLoc::kDevice || loc == PtrLoc::kManaged;
}

template <typename T>
struct DeviceInputView {
  const T* ptr = nullptr;
  ScopedDeviceBuf owned;

  void Bind(const char* api_name, const T* src, size_t count, const char* name, cudaStream_t stream = nullptr) {
    if (src == nullptr || count == 0) {
      ptr = nullptr;
      return;
    }
    if (IsDeviceAccessible(api_name, src, name)) {
      ptr = src;
      return;
    }
    const size_t nbytes = count * sizeof(T);
    owned.Allocate(nbytes);
    CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(owned.ptr, src, nbytes, cudaMemcpyHostToDevice, stream));
    ptr = owned.As<T>();
  }
};

template <typename T>
struct DeviceOutputView {
  T* ptr = nullptr;
  T* host_dst = nullptr;
  size_t count = 0;
  ScopedDeviceBuf owned;

  void Bind(const char* api_name, T* dst, size_t n, const char* name) {
    count = n;
    if (dst == nullptr || n == 0) {
      ptr = nullptr;
      host_dst = nullptr;
      return;
    }
    if (IsDeviceAccessible(api_name, dst, name)) {
      ptr = dst;
      host_dst = nullptr;
      return;
    }
    owned.Allocate(n * sizeof(T));
    ptr = owned.As<T>();
    host_dst = dst;
  }

  void CopyBackIfHost(cudaStream_t stream = nullptr) {
    if (host_dst != nullptr && count > 0) {
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(host_dst, ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }
  }
};

__device__ __forceinline__ void AtomicAddDouble(double* addr, double val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
  atomicAdd(addr, val);
#else
  CudaUll* addr_ull = reinterpret_cast<CudaUll*>(addr);
  CudaUll old = *addr_ull;
  CudaUll assumed;
  do {
    assumed = old;
    old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
#endif
}

__device__ __forceinline__ void AtomicMaxNonNegDouble(double* addr, double val) {
  if (val <= 0.0 || isnan(val)) return;
  atomicMax(reinterpret_cast<CudaUll*>(addr), static_cast<CudaUll>(__double_as_longlong(val)));
}

__device__ __forceinline__ void AtomicMinDouble(double* addr, double val) {
  CudaUll* addr_ull = reinterpret_cast<CudaUll*>(addr);
  CudaUll old = *addr_ull;
  CudaUll val_ull = static_cast<CudaUll>(__double_as_longlong(val));
  while (__longlong_as_double(static_cast<CudaLl>(old)) > val) {
    const CudaUll assumed = old;
    old = atomicCAS(addr_ull, assumed, val_ull);
    if (old == assumed) break;
  }
}

__device__ __forceinline__ void AtomicMaxDouble(double* addr, double val) {
  CudaUll* addr_ull = reinterpret_cast<CudaUll*>(addr);
  CudaUll old = *addr_ull;
  CudaUll val_ull = static_cast<CudaUll>(__double_as_longlong(val));
  while (__longlong_as_double(static_cast<CudaLl>(old)) < val) {
    const CudaUll assumed = old;
    old = atomicCAS(addr_ull, assumed, val_ull);
    if (old == assumed) break;
  }
}

__device__ __forceinline__ double WarpReduceSum(double val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ double WarpReduceMax(double val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    const double other = __shfl_down_sync(0xffffffffu, val, offset);
    if (other > val) val = other;
  }
  return val;
}

__device__ __forceinline__ double BlockReduceSum(double val, double* smem) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  val = WarpReduceSum(val);
  if (lane == 0) smem[wid] = val;
  __syncthreads();
  val = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0;
  if (wid == 0) val = WarpReduceSum(val);
  return val;
}

__device__ __forceinline__ double StableSigmoidDev(double z) {
  if (z >= 0.0) {
    return 1.0 / (1.0 + exp(-z));
  }
  const double ez = exp(z);
  return ez / (1.0 + ez);
}

__device__ __forceinline__ double SoftplusDev(double z) {
  return (z >= 0.0) ? (z + log1p(exp(-z))) : log1p(exp(z));
}

__device__ __forceinline__ double BinaryLoglossTargetDev(double y, int soft_labels) {
  return (soft_labels != 0) ? y : ((y > 0.0) ? 1.0 : 0.0);
}

__device__ __forceinline__ uint64_t DoubleToAscSortKeyDev(double v) {
  if (v == 0.0) v = 0.0;
  const uint64_t u = static_cast<uint64_t>(__double_as_longlong(v));
  return (u >> 63) ? ~u : (u ^ (uint64_t{1} << 63));
}

__device__ __forceinline__ uint64_t DoubleToDescSortKeyDev(double v) {
  return ~DoubleToAscSortKeyDev(v);
}

struct ValidationStatsDev {
  CudaUll bad_sw_row;
  CudaUll bad_y_row;
  CudaUll bad_x_idx;
  CudaUll bad_soft_row;
  CudaUll bad_cls_row;
  double sum_w;
  double max_w;
  unsigned int seen_folds[256];
  double fold_weight[256];
  double fold_max_w[256];
  CudaUll fold_first_row[256];
  CudaUll fold_count[256];
};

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
                                    cudaStream_t stream = nullptr,
                                    bool allow_weight_sum_overflow = false);

bool CheckVecFiniteOnDevice(const double* d_v, int64_t n_elems, cudaStream_t stream = nullptr);

}  // namespace cuda_ensemble_detail
}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_BOOSTING_CUDA_CUDA_ENSEMBLE_COMMON_CUH_
