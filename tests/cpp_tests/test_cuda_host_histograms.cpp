/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <string>

#include "train_harness.hpp"

#ifdef __linux__
namespace {

int64_t ResidentMB() {
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);) {
    if (line.rfind("VmRSS:", 0) == 0) {
      return std::stoll(line.substr(6)) / 1024;
    }
  }
  return -1;
}

void ExpectNoHostHistograms(const std::string& more_params) {
  using train_harness::Booster;
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    GTEST_SKIP() << "no CUDA device";
  }
  if (ResidentMB() < 0) {
    GTEST_SKIP() << "/proc/self/status is unreadable";
  }
  const auto data = train_harness::RandomData(2000, 1000, 250, 7);
  const std::string params = "device_type=cuda objective=regression verbosity=-1 min_data_in_leaf=1 max_bin=255 " +
                             more_params;
  const train_harness::Dataset train(data, params);
  {
    Booster first(train, params + " num_leaves=4");  // CUDA's own start-up memory
    first.Update(1);
  }
  const int64_t before = ResidentMB();
  ASSERT_GT(before, 0);
  // One histogram takes 4 MB on the host: 0.5 GB for 128 leaves, 0.75 GB for 192.
  Booster booster(train, params + " num_leaves=128");
  const int64_t created = ResidentMB();
  ASSERT_GT(created, 0);
  EXPECT_LT(created - before, 200) << "after creation";
  booster.Update(2);
  booster.ResetParameter("num_leaves=192");
  booster.Update(2);
  const int64_t reset = ResidentMB();
  ASSERT_GT(reset, 0);
  EXPECT_LT(reset - before, 200) << "after a reset to more leaves";
}

}  // namespace

// The CUDA learner builds its histograms on the device, but its base class kept one per leaf on the host as well.
TEST(CUDAHostHistograms, NotAllocatedWithoutQuantization) { ExpectNoHostHistograms("quant_mode=none"); }
TEST(CUDAHostHistograms, NotAllocatedWithQuantization) { ExpectNoHostHistograms("quant_mode=stochastic"); }
TEST(CUDAHostHistograms, NotAllocatedWithPoolLimit) {
  ExpectNoHostHistograms("quant_mode=none histogram_pool_size=400");
}
#endif  // __linux__
