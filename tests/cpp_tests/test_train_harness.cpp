/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <stdexcept>
#include <string>

#include "train_harness.hpp"

namespace {

using train_harness::Data;
using train_harness::LogCapture;
using train_harness::RandomData;
using train_harness::ScopedSwitch;
using train_harness::Train;

#ifdef USE_CUDA
const char* const kDevice = "cuda";
#else
const char* const kDevice = "cpu";
#endif

std::string Params(const std::string& extra) {
  return std::string("objective=regression min_data_in_leaf=5 seed=1 deterministic=true device_type=") + kDevice +
         " " + extra;
}

TEST(TrainHarness, ModelTextFollowsTheSettings) {
  const Data data = RandomData(2000, 8, 9, 1);
  const std::string small = Train(data, Params("num_leaves=4 verbosity=-1"), 3);
  ASSERT_NE(small.find("Tree=2"), std::string::npos);
  EXPECT_EQ(small, Train(data, Params("num_leaves=4 verbosity=-1"), 3));
  EXPECT_NE(small, Train(data, Params("num_leaves=8 verbosity=-1"), 3));
  // the plan string is echoed in the model text, and the echo is dropped
  EXPECT_EQ(Train(data, Params("num_leaves=4 verbosity=-1 cuda_plan=auto"), 3).find("[cuda_plan: "),
            std::string::npos);
}

TEST(TrainHarness, LogCaptureSeesTheTrainingLog) {
  const Data data = RandomData(500, 4, 9, 2);
  const LogCapture log;
  Train(data, Params("num_leaves=4 verbosity=1"), 1);
  EXPECT_NE(log.text().find("[Falcata] [Info]"), std::string::npos) << log.text();
}

TEST(TrainHarness, SwitchesAreReadAgain) {
  const bool diag_before = Falcata::FalcataDebug().diag;
  const bool verify_before = Falcata::FalcataVerifyEnabled();
  {
    const ScopedSwitch debug("FALCATA_DEBUG", "diag,vramfree=123");
    const ScopedSwitch verify("FALCATA_VERIFY", "1");
    EXPECT_TRUE(Falcata::FalcataDebug().diag);
    EXPECT_EQ(Falcata::FalcataDebug().vramfree_mib, 123);
    EXPECT_TRUE(Falcata::FalcataVerifyEnabled());
  }
  EXPECT_EQ(Falcata::FalcataDebug().diag, diag_before);
  EXPECT_EQ(Falcata::FalcataVerifyEnabled(), verify_before);
}

TEST(TrainHarness, AFailedCreationStopsWithTheEngineMessage) {
  const Data data = RandomData(500, 4, 9, 3);
  try {
    Train(data, Params("verbosity=-1 cuda_plan=auto,view_mode:sometimes"), 1);
    FAIL() << "the bad plan value was accepted";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("cuda_plan: bad value"), std::string::npos) << error.what();
  }
}

}  // namespace
