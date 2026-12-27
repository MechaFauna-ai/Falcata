// Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
// Linux standalone test. Link only with cuda_utils.cpp, never with the real runtime.
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>

#include <unistd.h>

#include <cassert>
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
}  // namespace

Falcata::FalcataPlan& Falcata::FalcataPlan::Mutable() {
  static FalcataPlan plan;
  return plan;
}

extern "C" {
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
      assert(Falcata::AllocatePinnedHost(&block, bytes) == cudaSuccess);
      assert(attempts == old_attempts + (attr == -1));
      assert(fallbacks == old_fallbacks + (attr != -1 || fail_registration));
      block[bytes - 1] = 42;
      Falcata::FalcataPlan::Mutable().unified_memory = false;
      assert(Falcata::FreePinnedHost(block) == cudaSuccess);
      Falcata::FalcataPlan::Mutable().unified_memory = true;
      assert(releases == fallbacks);
      assert(unregistered + clears == attempts + 1);
    }
  }
  assert(clears == 65 && unregistered == 64);
}
