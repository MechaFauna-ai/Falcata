/*!
 * Copyright (c) 2027 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * The trees of batched ensemble members grow on non-blocking streams, which do not wait for the default stream.
 * FALCATA_DEBUG=memberstall makes the default stream late before every member's tree, so a tree that reads something
 * the default stream has yet to write (as the constant Hessians of trees_per_gradient > 1 once were) comes out wrong.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <string>
#include <vector>

#include "train_harness.hpp"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

#ifdef USE_CUDA

using train_harness::ScopedSwitch;

constexpr int kMembers = 3;
constexpr int kRounds = 6;

std::string Seeds(int member) {
  const std::string seed = std::to_string(100 + member);
  return "bagging_seed=" + seed + " feature_fraction_seed=" + seed + " extra_seed=" + seed;
}

std::vector<double> Predict(BoosterHandle booster, const train_harness::Data& data) {
  std::vector<double> out(static_cast<size_t>(data.rows));
  int64_t length = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(booster, data.x.data(), C_API_DTYPE_FLOAT32, data.rows, data.cols, 1,
                                     C_API_PREDICT_RAW_SCORE, 0, -1, "num_threads=1", &length, out.data()), 0)
      << FLC_GetLastError();
  return out;
}

/*! \brief The raw scores of every member, trained together. */
std::vector<std::vector<double>> TrainMembers(const train_harness::Data& data, const std::string& params) {
  DatasetHandle train = nullptr;
  EXPECT_EQ(FLC_DatasetCreateFromMat(data.x.data(), C_API_DTYPE_FLOAT32, data.rows, data.cols, 1, params.c_str(),
                                     nullptr, &train), 0) << FLC_GetLastError();
  EXPECT_EQ(FLC_DatasetSetField(train, "label", data.y.data(), data.rows, C_API_DTYPE_FLOAT32), 0);
  BoosterHandle boosters[kMembers] = {};
  std::vector<std::string> seeds;
  for (int k = 0; k < kMembers; ++k) {
    seeds.push_back(Seeds(k));
  }
  const char* const overrides[kMembers] = {seeds[0].c_str(), seeds[1].c_str(), seeds[2].c_str()};
  EXPECT_EQ(FLC_EnsembleTrainCUDA(train, params.c_str(), kMembers, overrides, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, nullptr, nullptr, /*shared_feature_sampling=*/0, kRounds,
                                  0, 0, 0, 1, 0, boosters, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr), 0)
      << FLC_GetLastError();
  std::vector<std::vector<double>> scores;
  for (BoosterHandle booster : boosters) {
    if (booster != nullptr) {
      scores.push_back(Predict(booster, data));
      EXPECT_EQ(FLC_BoosterFree(booster), 0);
    }
  }
  EXPECT_EQ(FLC_DatasetFree(train), 0);
  return scores;
}

TEST(EnsembleStreamOrderOnCard, MemberTreesWaitForTheDefaultStream) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    cudaGetLastError();
    GTEST_SKIP() << "no CUDA device is visible";
  }
  const train_harness::Data data = train_harness::RandomData(3000, 8, 64, 7);
  const std::string base =
      "objective=regression device_type=cuda num_leaves=15 learning_rate=0.5 feature_fraction=0.6 deterministic=true "
      "num_threads=2 verbosity=-1 ";
  for (const char* setting : {"quant_mode=stochastic trees_per_gradient=4",
                              "quant_mode=fixedpoint trees_per_gradient=4",
                              "quant_mode=none trees_per_gradient=4", "quant_mode=stochastic"}) {
    SCOPED_TRACE(setting);
    std::vector<std::vector<double>> late;
    {
      const ScopedSwitch stall("FALCATA_DEBUG", "memberstall=20000");
      late = TrainMembers(data, base + setting);
    }
    ASSERT_EQ(late.size(), static_cast<size_t>(kMembers));
    for (int k = 0; k < kMembers; ++k) {
      SCOPED_TRACE(k);
      const std::string params = base + setting + " " + Seeds(k);
      const train_harness::Dataset train(data, params);
      train_harness::Booster alone(train, params);
      alone.Update(kRounds);
      EXPECT_EQ(late[static_cast<size_t>(k)], alone.Predict(data, C_API_PREDICT_RAW_SCORE));
    }
  }
}

#endif  // USE_CUDA

}  // namespace
