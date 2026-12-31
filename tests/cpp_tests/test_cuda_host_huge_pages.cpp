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

#if defined(__linux__)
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

// CHAllocator asks the kernel for huge pages only when its caller does. Asked for by default, they made Dataset
// construction stall in memory compaction once free memory was fragmented.
TEST(CUDAHostHugePages, OnlyOnRequest) {
  const size_t huge = Falcata::HostHugePageBytes();
  if (huge == 0 || huge > (size_t{8} << 20)) {
    GTEST_SKIP() << "no transparent huge pages, or too large for a unit test";
  }
  const CurrentDeviceIsCUDA cuda;
  const size_t bytes = 4 * huge;
  Falcata::CHAllocator<uint8_t> allocator;
  auto requested = [&](bool huge_pages) {
    FLC_config_::ScopedPinHostAllocs scope(/*pin=*/false, huge_pages);
    uint8_t* bins = allocator.allocate(bytes);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(bins) % huge, 0u);
    const Request result = HugePagesRequested(bins + bytes / 2);
    allocator.deallocate(bins, bytes);
    return result;
  };
  void* plain = nullptr;
  ASSERT_EQ(posix_memalign(&plain, huge, bytes), 0);
  const Request by_malloc = HugePagesRequested(plain);
  free(plain);
  if (by_malloc != Request::kNo) {
    GTEST_SKIP() << "smaps is unreadable, or malloc itself asks for huge pages (glibc.malloc.hugetlb)";
  }
  EXPECT_EQ(requested(false), Request::kNo);
  EXPECT_EQ(requested(true), Request::kYes);
  EXPECT_FALSE(FLC_config_::HugePageHostAllocs());
}
#endif  // __linux__
