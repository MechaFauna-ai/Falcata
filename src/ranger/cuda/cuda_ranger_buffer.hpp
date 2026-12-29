/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_RANGER_CUDA_CUDA_RANGER_BUFFER_HPP_
#define FALCATA_SRC_RANGER_CUDA_CUDA_RANGER_BUFFER_HPP_

#ifdef USE_CUDA

#include <Falcata/utils/log.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace Falcata {
namespace ranger_detail {

#define RF_CUDA_CHECK(call)                                                               \
  do {                                                                                    \
    const cudaError_t err__ = (call);                                                     \
    if (err__ != cudaSuccess) {                                                           \
      Log::Fatal("RangerCUDA error at %s:%d: %s", __FILE__, __LINE__,                     \
                 cudaGetErrorString(err__));                                              \
    }                                                                                     \
  } while (0)

template <typename T>
struct CudaBuf {
  T* ptr = nullptr;
  size_t count = 0;

  CudaBuf() = default;
  ~CudaBuf() { Free(); }
  CudaBuf(const CudaBuf&) = delete;
  CudaBuf& operator=(const CudaBuf&) = delete;
  CudaBuf(CudaBuf&& other) noexcept : ptr(other.ptr), count(other.count) {
    other.ptr = nullptr;
    other.count = 0;
  }
  CudaBuf& operator=(CudaBuf&& other) noexcept {
    if (this != &other) {
      Free();
      ptr = other.ptr;
      count = other.count;
      other.ptr = nullptr;
      other.count = 0;
    }
    return *this;
  }

  void Alloc(size_t n) {
    if (n <= count && ptr != nullptr) return;
    Free();
    if (n == 0) return;
    RF_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
    count = n;
  }

  void Upload(const T* src, size_t n) {
    Alloc(n);
    if (n > 0) {
      RF_CUDA_CHECK(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
  }

  void Free() {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
      count = 0;
    }
  }
};

}  // namespace ranger_detail
}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_RANGER_CUDA_CUDA_RANGER_BUFFER_HPP_
