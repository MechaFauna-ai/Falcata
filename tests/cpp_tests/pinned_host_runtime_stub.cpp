// Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
// Linux standalone test. Link only with cuda_utils.cpp, never with the real runtime.
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>

#include <sys/mman.h>
#include <unistd.h>

#include <cassert>
#include <cerrno>
#include <cstdlib>
#include <random>

namespace {
void* registered = nullptr;
size_t requested = 0;
int missing = -1;
bool fail_registration = false;
int attempts = 0;
int clears = 0;
int fallbacks = 0;
int releases = 0;
int unregistered = 0;

int hugepage_madvise_calls = 0;
void* last_madvise_addr = nullptr;
size_t last_madvise_len = 0;
int last_madvise_advice = 0;
int madvise_seq = 0;
int register_seq = 0;
int seq_counter = 0;
bool fail_hugepage_madvise = false;
}  // namespace

Falcata::FalcataPlan& Falcata::FalcataPlan::Mutable() {
  static FalcataPlan plan;
  return plan;
}

extern "C" {
int __real_madvise(void* addr, size_t len, int advice);
int __wrap_madvise(void* addr, size_t len, int advice) {
#ifdef MADV_HUGEPAGE
  if (advice == MADV_HUGEPAGE) {
    ++hugepage_madvise_calls;
    last_madvise_addr = addr;
    last_madvise_len = len;
    last_madvise_advice = advice;
    madvise_seq = ++seq_counter;
    if (fail_hugepage_madvise) {
      errno = EINVAL;
      return -1;
    }
  }
#endif
  return __real_madvise(addr, len, advice);
}

cudaError_t cudaGetDevice(int* device) {
  *device = missing + 2;  // Each capability fixture needs a distinct cached device.
  return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int) {
  if (missing == -2 && attr == cudaDevAttrIntegrated) {
    return cudaErrorInvalidValue;
  }
  *value = attr != missing;
  return cudaSuccess;
}
cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
  const auto page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  register_seq = ++seq_counter;
  assert(!registered && size == (requested + page - 1) / page * page);
  assert(reinterpret_cast<uintptr_t>(ptr) % page == 0);
  assert(flags == (cudaHostRegisterMapped | cudaHostRegisterPortable));
  if (!fail_registration) {
    registered = ptr;
  }
  ++attempts;
  return fail_registration ? cudaErrorMemoryAllocation : cudaSuccess;
}
cudaError_t cudaGetLastError() {
  ++clears;
  return cudaSuccess;
}
cudaError_t cudaHostAlloc(void** ptr, size_t bytes, unsigned int) {
  ++fallbacks;
  *ptr = std::malloc(bytes);
  return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
cudaError_t cudaFreeHost(void* ptr) {
  ++releases;
  std::free(ptr);
  return cudaSuccess;
}
cudaError_t cudaHostUnregister(void* ptr) {
  assert(ptr == registered);
  assert(static_cast<unsigned char*>(ptr)[requested - 1] == 42);
  registered = nullptr;
  ++unregistered;
  return cudaSuccess;
}
}

int main() {
  const auto page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  constexpr size_t kLargeAlignment = size_t(2) << 20;
  std::mt19937 rng(1197);
  for (int attr : {-2, -1, static_cast<int>(cudaDevAttrIntegrated), static_cast<int>(cudaDevAttrPageableMemoryAccess),
                   static_cast<int>(cudaDevAttrPageableMemoryAccessUsesHostPageTables), static_cast<int>(cudaDevAttrHostRegisterSupported)}) {
    missing = attr;
    for (int i = 0; i < 128; ++i) {
      fail_registration = i % 2 != 0;
      const int old_attempts = attempts;
      const int old_fallbacks = fallbacks;
      const size_t bytes = 1 + rng() % 65536;
      requested = bytes;
      unsigned char* block = nullptr;
      const cudaError_t alloc_rc = Falcata::AllocatePinnedHost(&block, bytes);
      assert(alloc_rc == cudaSuccess);
      assert(attempts == old_attempts + (attr == -1));
      assert(fallbacks == old_fallbacks + (attr != -1 || fail_registration));
      block[bytes - 1] = 42;
      Falcata::FalcataPlan::Mutable().unified_memory = false;
      const cudaError_t free_rc = Falcata::FreePinnedHost(block);
      assert(free_rc == cudaSuccess);
      Falcata::FalcataPlan::Mutable().unified_memory = true;
      assert(releases == fallbacks);
      assert(unregistered + clears == attempts + 1);
    }
  }
  assert(hugepage_madvise_calls == 0);
  assert(clears == 65 && unregistered == 64);

  // Boundary: 2 MiB - 1 rounds up to 2 MiB in page-rounded length, but must NOT trigger MADV_HUGEPAGE.
  missing = -1;
  fail_registration = false;
  {
    const size_t below = kLargeAlignment - 1;
    requested = below;
    unsigned char* block = nullptr;
    const cudaError_t alloc_rc = Falcata::AllocatePinnedHost(&block, below);
    assert(alloc_rc == cudaSuccess);
    assert(hugepage_madvise_calls == 0);
    block[below - 1] = 42;
    const cudaError_t free_rc = Falcata::FreePinnedHost(block);
    assert(free_rc == cudaSuccess);
  }

  // Non-unified and write-combined paths must NOT trigger MADV_HUGEPAGE even at >= 2 MiB.
  {
    unsigned char* block = nullptr;
    const cudaError_t alloc_rc = Falcata::AllocatePinnedHost(&block, kLargeAlignment, cudaHostAllocWriteCombined);
    assert(alloc_rc == cudaSuccess);
    assert(hugepage_madvise_calls == 0);
    const cudaError_t free_rc = Falcata::FreePinnedHost(block);
    assert(free_rc == cudaSuccess);
  }
  {
    void* block = nullptr;
    const cudaError_t alloc_rc = Falcata::AllocatePinnedHost(&block, kLargeAlignment, cudaHostAllocDefault, false);
    assert(alloc_rc == cudaSuccess);
    assert(hugepage_madvise_calls == 0);
    const cudaError_t free_rc = Falcata::FreePinnedHost(block);
    assert(free_rc == cudaSuccess);
  }

  // Qualifying >= 2 MiB allocations: verify MADV_HUGEPAGE args, ordering before cudaHostRegister,
  // tolerance of madvise failure (EINVAL), and fallback on registration failure.
  int expected_madvise = 0;
  for (const bool simulate_madvise_err : {false, true}) {
    fail_hugepage_madvise = simulate_madvise_err;
    for (const size_t large_bytes : {kLargeAlignment, kLargeAlignment + 123}) {
      requested = large_bytes;
      const size_t expected_len = (large_bytes + page - 1) / page * page;
      unsigned char* block = nullptr;
      const cudaError_t alloc_rc = Falcata::AllocatePinnedHost(&block, large_bytes);
      assert(alloc_rc == cudaSuccess);
      assert(reinterpret_cast<uintptr_t>(block) % kLargeAlignment == 0);
#ifdef MADV_HUGEPAGE
      ++expected_madvise;
      assert(hugepage_madvise_calls == expected_madvise);
      assert(last_madvise_addr == block);
      assert(last_madvise_len == expected_len);
      assert(last_madvise_advice == MADV_HUGEPAGE);
      assert(madvise_seq < register_seq);
#endif
      block[large_bytes - 1] = 42;
      const cudaError_t free_rc = Falcata::FreePinnedHost(block);
      assert(free_rc == cudaSuccess);
    }
  }

  // Large allocation with cudaHostRegister failure: must fall back cleanly to cudaHostAlloc and clear error.
  fail_hugepage_madvise = false;
  fail_registration = true;
  {
    requested = kLargeAlignment;
    const int old_clears = clears;
    const int old_fallbacks = fallbacks;
    unsigned char* block = nullptr;
    const cudaError_t alloc_rc = Falcata::AllocatePinnedHost(&block, kLargeAlignment);
    assert(alloc_rc == cudaSuccess);
#ifdef MADV_HUGEPAGE
    ++expected_madvise;
    assert(hugepage_madvise_calls == expected_madvise);
    assert(madvise_seq < register_seq);
#endif
    assert(clears == old_clears + 1);
    assert(fallbacks == old_fallbacks + 1);
    block[kLargeAlignment - 1] = 42;
    const cudaError_t free_rc = Falcata::FreePinnedHost(block);
    assert(free_rc == cudaSuccess);
  }
  assert(clears == 66 && unregistered == 69);
  assert(releases == fallbacks);
}
