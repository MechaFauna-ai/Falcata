/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <new>
#include <unordered_map>

namespace Falcata {

// defined in cuda_device_probe.cu (needs nvcc's __CUDA_ARCH_LIST__)
void CheckCUDADeviceSupportsThisBuild(int device_id);

void SynchronizeCUDADevice(const char* file, const int line) {
  gpuAssert(cudaDeviceSynchronize(), file, line);
}

void SynchronizeCUDAStream(cudaStream_t cuda_stream, const char* file, const int line) {
  gpuAssert(cudaStreamSynchronize(cuda_stream), file, line);
}

void SetCUDADevice(int gpu_device_id, const char* file, int line) {
  int cur_gpu_device_id = 0;
  CUDASUCCESS_OR_FATAL_OUTER(cudaGetDevice(&cur_gpu_device_id));
  if (cur_gpu_device_id != gpu_device_id) {
    CUDASUCCESS_OR_FATAL_OUTER(cudaSetDevice(gpu_device_id));
  }
  // fail with an actionable message instead of "no kernel image" mid-launch
  CheckCUDADeviceSupportsThisBuild(gpu_device_id);
  (void)GetCUDAHardware(gpu_device_id);  // detect the hardware now: later calls only read it
}

int GetCUDADevice(const char* file, int line) {
  int cur_gpu_device_id = 0;
  CUDASUCCESS_OR_FATAL_OUTER(cudaGetDevice(&cur_gpu_device_id));
  return cur_gpu_device_id;
}

namespace {

// an attribute this driver does not know, or a failing query, counts as "no": the device keeps the default paths
bool HasDeviceAttribute(const cudaDeviceAttr attr, const int device) {
  int value = 0;
  if (cudaDeviceGetAttribute(&value, attr, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return value != 0;
}

CUDAHardware DetectCUDAHardware(const int device) {
  CUDAHardware hardware;
  hardware.integrated = HasDeviceAttribute(cudaDevAttrIntegrated, device);
  hardware.shares_host_memory = hardware.integrated &&
                                HasDeviceAttribute(cudaDevAttrPageableMemoryAccess, device) &&
                                HasDeviceAttribute(cudaDevAttrPageableMemoryAccessUsesHostPageTables, device) &&
                                HasDeviceAttribute(cudaDevAttrHostRegisterSupported, device);
  return hardware;
}

// the live blocks AllocatePinnedHost registered: FreePinnedHost must tell them from cudaHostAlloc's, whatever the
// plan says by then. Never destroyed: static destructors of other objects free blocks at process exit.
struct RegisteredBlocks {
  std::mutex mu;
  std::unordered_map<void*, size_t> blocks;
  static RegisteredBlocks& Get() {
    static RegisteredBlocks* instance = new RegisteredBlocks();
    return *instance;
  }
};

}  // namespace

size_t CUDARegisteredHostBytes() {
  RegisteredBlocks& registered = RegisteredBlocks::Get();
  std::lock_guard<std::mutex> lock(registered.mu);
  size_t total = 0;
  for (const auto& block : registered.blocks) {
    total += block.second;
  }
  return total;
}

const CUDAHardware& GetCUDAHardware(int device_id) {
  static const CUDAHardware kDefault;
  if (device_id < 0 && cudaGetDevice(&device_id) != cudaSuccess) {
    (void)cudaGetLastError();
    return kDefault;
  }
  // never destroyed, like RegisteredBlocks; a map's elements keep their addresses
  static std::mutex* mu = new std::mutex();
  static std::map<int, CUDAHardware>* detected = new std::map<int, CUDAHardware>();
  std::lock_guard<std::mutex> lock(*mu);
  const auto found = detected->find(device_id);
  if (found != detected->end()) {
    return found->second;
  }
  return detected->emplace(device_id, DetectCUDAHardware(device_id)).first->second;
}

bool CUDADeviceSharesHostMemory(int device_id) {
  return FalcataPlan::Get().unified_memory && GetCUDAHardware(device_id).shares_host_memory;
}

cudaError_t AllocatePinnedHost(void** host_ptr, size_t size_in_bytes, unsigned int flags) {
  return AllocatePinnedHost(host_ptr, size_in_bytes, flags, FalcataPlan::Get().unified_memory);
}

cudaError_t AllocatePinnedHost(void** host_ptr, size_t size_in_bytes, unsigned int flags, bool unified_memory) {
#if defined(__linux__)
  if (size_in_bytes > 0 && (flags & cudaHostAllocWriteCombined) == 0 && unified_memory &&
      GetCUDAHardware().shares_host_memory) {
    // whole pages, so that no other allocation shares a registered page; 2 MiB alignment lets large blocks sit on
    // huge pages
    constexpr size_t kLargeAlignment = size_t(2) << 20;
    const size_t page = static_cast<size_t>(std::max<long>(sysconf(_SC_PAGESIZE), 4096));  // NOLINT(runtime/int)
    const size_t alignment = size_in_bytes >= kLargeAlignment ? std::max(kLargeAlignment, page) : page;
    const size_t bytes = (size_in_bytes + page - 1) / page * page;
    void* block = nullptr;
    if (posix_memalign(&block, alignment, bytes) == 0) {
#ifdef MADV_HUGEPAGE
      if (size_in_bytes >= kLargeAlignment) {
        // Best-effort: request THP before cudaHostRegister faults and pins any untouched pages
        // on systems using the madvise policy. Ineffective where THP is disabled or huge pages exceed the block.
        (void)madvise(block, bytes, MADV_HUGEPAGE);
      }
#endif
      if (cudaHostRegister(block, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess) {
        try {
          RegisteredBlocks& registered = RegisteredBlocks::Get();
          std::lock_guard<std::mutex> lock(registered.mu);
          registered.blocks.emplace(block, bytes);
        } catch (const std::bad_alloc&) {  // callers may be noexcept and handle the status only
          if (cudaHostUnregister(block) == cudaSuccess) {
            free(block);
          }
          return cudaErrorMemoryAllocation;
        }
        *host_ptr = block;
        return cudaSuccess;
      }
      (void)cudaGetLastError();
      free(block);
    }
  }
#endif  // __linux__
  return cudaHostAlloc(host_ptr, size_in_bytes, flags);
}

cudaError_t FreePinnedHost(void* host_ptr) {
  if (host_ptr != nullptr) {
    RegisteredBlocks& registered = RegisteredBlocks::Get();
    std::unique_lock<std::mutex> lock(registered.mu);
    if (registered.blocks.erase(host_ptr) != 0) {
      lock.unlock();
      const cudaError_t status = cudaHostUnregister(host_ptr);
      // still registered after a failure other than a torn-down runtime: leak it rather than hand the pages out again
      if (status == cudaSuccess) {
        free(host_ptr);
      }
      return status;
    }
  }
  return cudaFreeHost(host_ptr);
}

cudaStream_t CUDAStreamCreate() {
  cudaStream_t cuda_stream;
  CUDASUCCESS_OR_FATAL(cudaStreamCreate(&cuda_stream));
  return cuda_stream;
}

cudaStream_t CUDAStreamCreateNonBlocking() {
  cudaStream_t cuda_stream;
  CUDASUCCESS_OR_FATAL(cudaStreamCreateWithFlags(&cuda_stream, cudaStreamNonBlocking));
  return cuda_stream;
}

void CUDAStreamDestroy(cudaStream_t cuda_stream) {
  CUDASUCCESS_OR_FATAL(cudaStreamDestroy(cuda_stream));
}

void NCCLGroupStart() {
  NCCLCHECK(ncclGroupStart());
}

void NCCLGroupEnd() {
  NCCLCHECK(ncclGroupEnd());
}

}  // namespace Falcata

#endif  // USE_CUDA
