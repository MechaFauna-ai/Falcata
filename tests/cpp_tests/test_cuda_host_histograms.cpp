/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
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

void ExpectNoHostHistograms(const std::string& quant_mode) {
  using train_harness::Booster;
  const auto data = train_harness::RandomData(2000, 1000, 250, 7);
  const std::string params = "device_type=cuda objective=regression verbosity=-1 min_data_in_leaf=1 max_bin=255 "
                             "quant_mode=" + quant_mode;
  const train_harness::Dataset train(data, params);
  {
    Booster first(train, params + " num_leaves=4");  // CUDA's own start-up memory
    first.Update(1);
  }
  const int64_t before = ResidentMB();
  if (before < 0) {
    GTEST_SKIP() << "/proc/self/status is unreadable";
  }
  // One histogram takes 4 MB on the host: 1 GB for 256 leaves, 2 GB for 512.
  Booster booster(train, params + " num_leaves=256");
  EXPECT_LT(ResidentMB() - before, 200) << "after creation";
  booster.Update(2);
  booster.ResetParameter("num_leaves=512");
  booster.Update(2);
  EXPECT_LT(ResidentMB() - before, 200) << "after a reset to more leaves";
}

}  // namespace

// The CUDA learner builds its histograms on the device, but its base class kept one per leaf on the host as well.
TEST(CUDAHostHistograms, NotAllocatedWithoutQuantization) { ExpectNoHostHistograms("none"); }
TEST(CUDAHostHistograms, NotAllocatedWithQuantization) { ExpectNoHostHistograms("stochastic"); }
#endif  // __linux__
