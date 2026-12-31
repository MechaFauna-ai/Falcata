/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/cuda/vector_cudahost.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#if defined(__linux__)
namespace {

// whether madvise(MADV_HUGEPAGE) applies to the mapping that holds address: "hg" in its VmFlags line
bool HugePagesRequested(const void* address) {
  const uintptr_t target = reinterpret_cast<uintptr_t>(address);
  std::ifstream smaps("/proc/self/smaps");
  std::string line;
  bool inside = false;
  while (std::getline(smaps, line)) {
    unsigned long long begin = 0, end = 0;  // NOLINT(runtime/int)
    if (std::sscanf(line.c_str(), "%llx-%llx ", &begin, &end) == 2) {
      inside = target >= begin && target < end;
    } else if (inside && line.rfind("VmFlags:", 0) == 0) {
      std::istringstream flags(line);
      std::string flag;
      while (flags >> flag) {
        if (flag == "hg") {
          return true;
        }
      }
      return false;
    }
  }
  ADD_FAILURE() << "no mapping holds the buffer";
  return false;
}

}  // namespace

// Pageable host bins ask for huge pages only where the GPU reads them in place. On other GPUs the request made
// Dataset construction stall in the kernel's memory compaction once free memory was fragmented.
TEST(CUDAHostHugePages, PageableBinsAskForThemOnlyWhereTheGPUSharesHostMemory) {
  const size_t huge = Falcata::HostHugePageBytes();
  if (huge == 0) {
    GTEST_SKIP() << "the kernel has no transparent huge pages";
  }
  const int previous_device = Falcata::FLC_config_::current_device;
  Falcata::FLC_config_::current_device = lgbm_device_cuda;
  {
    Falcata::FLC_config_::ScopedPinHostAllocs pageable(false);
    Falcata::CHAllocator<uint8_t> allocator;
    const size_t bytes = 64 * huge;
    uint8_t* bins = allocator.allocate(bytes);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(bins) % huge, 0u);
    EXPECT_EQ(HugePagesRequested(bins + bytes / 2), Falcata::CUDADeviceSharesHostMemory());
    allocator.deallocate(bins, bytes);
  }
  Falcata::FLC_config_::current_device = previous_device;
}
#endif  // __linux__
