/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/cuda/vector_cudahost.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#if defined(__linux__) && defined(__x86_64__)
namespace {
using Falcata::FLC_config_;

enum class Request { kYes, kNo, kUnknown };

// whether madvise(MADV_HUGEPAGE) applies to the mapping that holds address: "hg" in its VmFlags line
Request HugePagesRequested(const void* address) {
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
          return Request::kYes;
        }
      }
      return Request::kNo;
    }
  }
  return Request::kUnknown;
}

class CurrentDeviceIsCUDA {
 public:
  CurrentDeviceIsCUDA() : previous_(FLC_config_::current_device) { FLC_config_::current_device = lgbm_device_cuda; }
  ~CurrentDeviceIsCUDA() { FLC_config_::current_device = previous_; }

 private:
  int previous_;
};

}  // namespace

// Asking the kernel for huge pages behind the host bins made Dataset construction stall in memory compaction once free
// memory was fragmented. No x86 machine has a GPU that uses such pages in place, so CHAllocator does not ask there.
TEST(CUDAHostHugePages, NotRequestedOnX86) {
  const size_t huge = Falcata::HostHugePageBytes();
  if (huge == 0) {
    GTEST_SKIP() << "no transparent huge pages";
  }
  const CurrentDeviceIsCUDA cuda;
  const size_t bytes = 4 * huge;
  void* plain = nullptr;
  ASSERT_EQ(posix_memalign(&plain, huge, bytes), 0);
  const Request by_malloc = HugePagesRequested(plain);
  free(plain);
  if (by_malloc != Request::kNo) {
    GTEST_SKIP() << "smaps is unreadable, or malloc itself asks for huge pages (glibc.malloc.hugetlb)";
  }
  FLC_config_::ScopedPinHostAllocs pageable(false);
  Falcata::CHAllocator<uint8_t> allocator;
  uint8_t* bins = allocator.allocate(bytes);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(bins) % huge, 0u);
  EXPECT_EQ(HugePagesRequested(bins + bytes / 2), Request::kNo);
  allocator.deallocate(bins, bytes);
}
#endif  // __linux__ && __x86_64__
