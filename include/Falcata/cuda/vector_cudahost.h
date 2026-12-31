/*!
 * Copyright (c) 2020-2021 IBM Corporation, Microsoft Corporation. All rights reserved.
 * Copyright (c) 2020-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2020-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 * Modifications Copyright(C) 2023 Advanced Micro Devices, Inc. All rights reserved.
 */
#ifndef FALCATA_INCLUDE_FALCATA_CUDA_VECTOR_CUDAHOST_H_
#define FALCATA_INCLUDE_FALCATA_CUDA_VECTOR_CUDAHOST_H_

#include <Falcata/meta.h>
#include <Falcata/utils/common.h>

#ifdef USE_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#include <Falcata/cuda/cuda_utils.hu>
#endif  // USE_CUDA
#include <stdio.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#include <cstddef>
#include <limits>
#include <new>

enum FLC_Device {
  lgbm_device_cpu,
  lgbm_device_gpu,
  lgbm_device_cuda
};

enum Use_Learner {
  use_cpu_learner,
  use_gpu_learner,
  use_cuda_learner
};

namespace Falcata {

class FLC_config_ {
 public:
  static int current_device;  // Default: lgbm_device_cpu
  static int current_learner;  // Default: use_cpu_learner
  // false while host bin storage is created without page-locking (CHAllocator
  // then allocates pageable memory); read by allocate, set by the dataset build
  static bool pin_host_allocs;

  // Effective pin policy for the calling thread: prefers a thread-local
  // ScopedPinHostAllocs override when active, avoiding data races on the
  // process-wide pin_host_allocs during concurrent dataset/multi-GPU init.
  static inline bool EffectivePinHostAllocs() {
    const int8_t ov = pin_host_allocs_override();
    return ov >= 0 ? (ov != 0) : pin_host_allocs;
  }

  // Whether CHAllocator asks the kernel for huge pages behind the calling thread's large pageable buffers: only
  // inside a ScopedPinHostAllocs that says so (ShouldUseHugePageHostBins), never by default.
  static inline bool HugePageHostAllocs() {
    return huge_page_host_allocs();
  }

  class ScopedPinHostAllocs {
   public:
    explicit ScopedPinHostAllocs(bool pin, bool huge_pages = false)
        : prev_(pin_host_allocs_override()), prev_huge_pages_(huge_page_host_allocs()) {
      pin_host_allocs_override() = pin ? 1 : 0;
      huge_page_host_allocs() = huge_pages;
    }
    ~ScopedPinHostAllocs() {
      pin_host_allocs_override() = prev_;
      huge_page_host_allocs() = prev_huge_pages_;
    }
    ScopedPinHostAllocs(const ScopedPinHostAllocs&) = delete;
    ScopedPinHostAllocs& operator=(const ScopedPinHostAllocs&) = delete;

   private:
    int8_t prev_;
    bool prev_huge_pages_;
  };

 private:
  static inline int8_t& pin_host_allocs_override() {
    static thread_local int8_t override_val = -1;
    return override_val;
  }
  static inline bool& huge_page_host_allocs() {
    static thread_local bool huge_pages = false;
    return huge_pages;
  }
};


/*!
 * \brief The kernel's transparent huge page size (Linux: hpage_pmd_size, read
 * once; 2 MB on x86-64), or 0 where there is none. Alignment of the large
 * pageable host bin buffers, and their madvise granularity where the GPU
 * shares the host's memory.
 */
inline size_t HostHugePageBytes() {
  static const size_t bytes = []() -> size_t {
    size_t value = 0;
#if defined(__linux__)
    FILE* f = fopen("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size", "r");
    if (f != nullptr) {
      size_t v = 0;
      if (fscanf(f, "%zu", &v) == 1 && v > 0 && (v & (v - 1)) == 0) {
        value = v;
      }
      fclose(f);
    }
#endif
    return value;
  }();
  return bytes;
}

template <class T>
struct CHAllocator {
  typedef T value_type;
  CHAllocator() {}
  template <class U> CHAllocator(const CHAllocator<U>& other);
  T* allocate(std::size_t n) {
    T* ptr;
    if (n == 0) return nullptr;
    if (n > std::numeric_limits<std::size_t>::max() - static_cast<std::size_t>(kAlignedSize - 1)) {
      throw std::bad_alloc();
    }
    n = SIZE_ALIGNED(n);
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::bad_alloc();
    }
    #ifdef USE_CUDA
      if (FLC_config_::current_device == lgbm_device_cuda && FLC_config_::EffectivePinHostAllocs()) {
        cudaError_t ret = AllocatePinnedHost(reinterpret_cast<void**>(&ptr), n*sizeof(T), cudaHostAllocPortable);
        if (ret != cudaSuccess) {
          Log::Warning("Defaulting to malloc in CHAllocator!!!");
          ptr = reinterpret_cast<T*>(_mm_malloc(n*sizeof(T), 16));
        }
      } else if (FLC_config_::current_device == lgbm_device_cuda && HostHugePageBytes() > 0 &&
                 n*sizeof(T) >= HostHugePageBytes()) {
        // pageable bins of a large matrix: huge-page aligned, and backed by huge pages if the caller asked for them
        ptr = reinterpret_cast<T*>(_mm_malloc(n*sizeof(T), HostHugePageBytes()));
        #if defined(__linux__)
          if (ptr != NULL && FLC_config_::HugePageHostAllocs()) {
            madvise(ptr, n*sizeof(T), MADV_HUGEPAGE);  // a hint: its result does not matter
          }
        #endif
      } else {
        ptr = reinterpret_cast<T*>(_mm_malloc(n*sizeof(T), 16));
      }
    #else
      ptr = reinterpret_cast<T*>(_mm_malloc(n*sizeof(T), 16));
    #endif
    if (ptr == nullptr) {
      throw std::bad_alloc();
    }
    return ptr;
  }

  void deallocate(T* p, std::size_t n) {
    (void)n;  // UNUSED
    if (p == NULL) return;
    #ifdef USE_CUDA
      if (FLC_config_::current_device == lgbm_device_cuda) {
        // page-locked or pageable: allocate makes either (pin_host_allocs, or the
        // malloc fallback when cudaHostAlloc fails), so free by what the pointer is
        cudaPointerAttributes attributes;
        const cudaError_t ret = cudaPointerGetAttributes(&attributes, p);
        if (ret != cudaSuccess) {
            // CUDA (>= 11) reports pageable memory as unregistered, not as an error. Without a usable device (no GPU
            // visible, no driver) nothing can have been pinned: allocate fell back to _mm_malloc. Any other error
            // leaves the kind of the pointer unknown: leak it rather than free it the wrong way. Never throw here:
            // deallocate runs in destructors, often while an earlier CUDA error unwinds, and a throw there
            // terminates the process.
            (void)cudaGetLastError();
            if (ret == cudaErrorNoDevice || ret == cudaErrorInsufficientDriver || ret == cudaErrorInitializationError) {
              _mm_free(p);
            } else {
              Log::Warning("CHAllocator: cudaPointerGetAttributes failed (%s); not freeing a host buffer",
                           cudaGetErrorString(ret));
            }
            return;
        }
        if (attributes.type == cudaMemoryTypeHost) {
          CUDA_CLEANUP_NOTHROW(FreePinnedHost(p));
        } else {
          _mm_free(p);
        }
      } else {
        _mm_free(p);
      }
    #else
      _mm_free(p);
    #endif
  }
};
template <class T, class U>
bool operator==(const CHAllocator<T>&, const CHAllocator<U>&);
template <class T, class U>
bool operator!=(const CHAllocator<T>&, const CHAllocator<U>&);

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_CUDA_VECTOR_CUDAHOST_H_
