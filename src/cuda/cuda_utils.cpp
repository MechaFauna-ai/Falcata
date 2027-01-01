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
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <istream>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>

namespace Falcata {

// defined in cuda_device_probe.cu (needs nvcc's __CUDA_ARCH_LIST__)
void CheckCUDADeviceSupportsThisBuild(int device_id);

namespace {
constexpr int kMaxCaptureSyncDevices = 64;

std::shared_mutex& DeviceCaptureSyncMutex(int slot) noexcept {
  // Constructed once via placement-new into static aligned storage: zero heap allocation and
  // never destroyed at process exit so shutdown destructors remain safe.
  alignas(std::shared_mutex) static unsigned char storage[kMaxCaptureSyncDevices * sizeof(std::shared_mutex)];
  static std::shared_mutex* const mutexes = []() noexcept {
    auto* arr = reinterpret_cast<std::shared_mutex*>(storage);
    for (int i = 0; i < kMaxCaptureSyncDevices; ++i) {
      new (&arr[i]) std::shared_mutex();
    }
    return arr;
  }();
  return mutexes[slot];
}

int ResolveCaptureSyncSlot(int device_id) noexcept {
  if (device_id < 0) {
    int cur = 0;
    if (cudaGetDevice(&cur) == cudaSuccess && cur >= 0) {
      device_id = cur;
    } else {
      device_id = 0;
    }
  }
  return (device_id >= 0) ? (device_id % kMaxCaptureSyncDevices) : 0;
}

thread_local int g_tls_capture_lock_depth[kMaxCaptureSyncDevices] = {};
}  // namespace

int CUDAGraphCaptureLock(int device_id) {
  const int slot = ResolveCaptureSyncSlot(device_id);
  DeviceCaptureSyncMutex(slot).lock();
  ++g_tls_capture_lock_depth[slot];
  return slot;
}

void CUDAGraphCaptureUnlock(int slot) noexcept {
  --g_tls_capture_lock_depth[slot];
  DeviceCaptureSyncMutex(slot).unlock();
}

cudaError_t SynchronizeCUDADeviceNoThrow() noexcept {
  const int slot = ResolveCaptureSyncSlot(-1);
  if (g_tls_capture_lock_depth[slot] > 0) {
    // Reentrant sync from a capturing thread on the same device: skip lock to avoid self-deadlock
    // and let CUDA report the error directly.
    return cudaDeviceSynchronize();
  }
  std::shared_lock<std::shared_mutex> lock(DeviceCaptureSyncMutex(slot));
  return cudaDeviceSynchronize();
}

void SynchronizeCUDADevice(const char* file, const int line) {
  gpuAssert(SynchronizeCUDADeviceNoThrow(), file, line);
}

void SynchronizeCUDAStream(cudaStream_t cuda_stream, const char* file, const int line) {
  gpuAssert(cudaStreamSynchronize(cuda_stream), file, line);
}

namespace {

void CUDART_CB PauseStream(void* microseconds) {
  std::this_thread::sleep_for(std::chrono::microseconds(*static_cast<const int*>(microseconds)));
}

}  // namespace

void MaybeStallCUDAStream(cudaStream_t cuda_stream, const int* microseconds) {
  if (*microseconds > 0) {
    CUDASUCCESS_OR_FATAL(cudaLaunchHostFunc(cuda_stream, &PauseStream, const_cast<int*>(microseconds)));
  }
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
  if (hardware.shares_host_memory) {
    int sm_major = -1;
    int sm_minor = -1;
    const cudaError_t maj_err = cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device);
    const cudaError_t min_err = cudaDeviceGetAttribute(&sm_minor, cudaDevAttrComputeCapabilityMinor, device);
    if (maj_err != cudaSuccess || min_err != cudaSuccess) {
      (void)cudaGetLastError();
    } else {
      hardware.ats_bandwidth_cliff = (sm_major == 11 && sm_minor == 0);
    }
  }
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
  return FalcataPlan::ReadUnifiedMemory() && GetCUDAHardware(device_id).shares_host_memory;
}

cudaError_t AllocatePinnedHost(void** host_ptr, size_t size_in_bytes, unsigned int flags) {
  return AllocatePinnedHost(host_ptr, size_in_bytes, flags, FalcataPlan::ReadUnifiedMemory());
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

void ClearThorAtsBandwidthCliff(int device_id) {
  if (!GetCUDAHardware(device_id).ats_bandwidth_cliff || !FalcataPlan::ReadUnifiedMemory()) {
    return;
  }
  constexpr size_t kClearBytes = size_t{48} << 20;
  void* ptr = nullptr;
  const cudaError_t err = cudaHostAlloc(&ptr, kClearBytes, cudaHostAllocDefault);
  if (err == cudaSuccess && ptr != nullptr) {
    (void)cudaFreeHost(ptr);
  } else {
    (void)cudaGetLastError();
    Log::Debug("ClearThorAtsBandwidthCliff: cudaHostAlloc(%zu MiB) failed (%s); skipping flush",
               kClearBytes >> 20, cudaGetErrorString(err));
  }
}

bool ParseProcMemAvailableBytes(std::istream& meminfo, size_t* out_bytes) {
  if (out_bytes == nullptr) {
    return false;
  }
  std::string line;
  while (std::getline(meminfo, line)) {
    std::istringstream iss(line);
    std::string key;
    if (!(iss >> key) || key != "MemAvailable:") {
      continue;
    }
    std::string num_tok;
    std::string unit;
    std::string extra;
    if (!(iss >> num_tok) || !(iss >> unit) || (iss >> extra) || unit != "kB") {
      return false;
    }
    if (num_tok.empty()) {
      return false;
    }
    uint64_t kb = 0;
    for (const char ch : num_tok) {
      if (ch < '0' || ch > '9') {
        return false;
      }
      const uint64_t digit = static_cast<uint64_t>(ch - '0');
      if (kb > (std::numeric_limits<uint64_t>::max() - digit) / 10ULL) {
        kb = std::numeric_limits<uint64_t>::max();
      } else {
        kb = kb * 10ULL + digit;
      }
    }
    if (kb > std::numeric_limits<size_t>::max() / size_t(1024)) {
      *out_bytes = std::numeric_limits<size_t>::max();
    } else {
      *out_bytes = static_cast<size_t>(kb) * size_t(1024);
    }
    return true;
  }
  return false;
}

size_t ClampUmaAvailableBytes(size_t cuda_free, size_t host_avail) {
  constexpr size_t kUmaOsHeadroom = size_t(1) << 30;
  const size_t safe_host = host_avail > kUmaOsHeadroom ? (host_avail - kUmaOsHeadroom) : size_t(0);
  return std::min(cuda_free, safe_host);
}

cudaError_t QueryAvailableGPUMemory(size_t* free_bytes, size_t* total_bytes, size_t* raw_cuda_free) {
  size_t cuda_free = 0;
  size_t cuda_total = 0;
  const cudaError_t err = cudaMemGetInfo(&cuda_free, &cuda_total);
  if (err != cudaSuccess) {
    return err;
  }
  size_t effective_free = cuda_free;
#if defined(__linux__)
  if (GetCUDAHardware().integrated) {
    std::ifstream meminfo("/proc/meminfo");
    size_t host_avail = 0;
    if (meminfo.is_open() && ParseProcMemAvailableBytes(meminfo, &host_avail)) {
      effective_free = ClampUmaAvailableBytes(cuda_free, host_avail);
    }
  }
#endif
  if (free_bytes != nullptr) {
    *free_bytes = effective_free;
  }
  if (total_bytes != nullptr) {
    *total_bytes = cuda_total;
  }
  if (raw_cuda_free != nullptr) {
    *raw_cuda_free = cuda_free;
  }
  return cudaSuccess;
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
