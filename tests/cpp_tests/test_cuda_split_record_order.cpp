/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Node statistics of trees grown split by split on CUDA (cuda_plan=auto,hybrid:off, monotone constraints, CEGB).
 *
 * The tree kernel reads the chosen split's record on the tree's own stream, and the search of the new left child
 * writes the same record. A search that does not wait lets a late kernel record the child's gain, weight and value.
 * FALCATA_DEBUG=treestall makes every tree kernel late.
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "train_harness.hpp"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

#ifdef USE_CUDA

using train_harness::ScopedSwitch;

TEST(SplitRecordOrderOnCard, LateTreeKernelRecordsItsOwnSplit) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    cudaGetLastError();
    GTEST_SKIP() << "no CUDA device is visible";
  }
  const train_harness::Data data = train_harness::RandomData(20000, 8, 64, 7);
  const std::string base =
      "objective=regression device_type=cuda num_leaves=31 num_threads=2 seed=1 verbosity=-1 ";
  const std::vector<std::string> settings = {
      "cuda_plan=auto,hybrid:off quant_mode=fixedpoint",
      "cuda_plan=auto,hybrid:off quant_mode=fixedpoint deterministic=true",
      "cuda_plan=auto,hybrid:off quant_mode=stochastic",
      "cuda_plan=auto,hybrid:off quant_mode=stochastic deterministic=true",
      "quant_mode=fixedpoint monotone_constraints=1,0,0,0,0,0,0,0",
      "quant_mode=fixedpoint cegb_penalty_split=1e-6",
  };
  for (const std::string& setting : settings) {
    SCOPED_TRACE(setting);
    const std::string expected = train_harness::Train(data, base + setting, 5);
    const ScopedSwitch stall("FALCATA_DEBUG", "treestall=20000");
    EXPECT_EQ(train_harness::Train(data, base + setting, 5), expected);
  }
}

#endif  // USE_CUDA

}  // namespace
