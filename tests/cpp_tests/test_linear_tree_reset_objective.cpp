/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <Falcata/boosting.h>
#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/objective_function.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// The C++ interface takes a replacement objective directly. With linear_tree it refuses one that renews leaf
// outputs, and the next tree is the one it would have been without the attempt (#1555).
TEST(LinearTree, ResetTrainingDataRefusesLeafRenewingObjective) {
  const int num_data = 240;
  const int num_features = 4;
  std::vector<double> x(num_data * num_features);
  std::vector<float> y(num_data);
  for (int i = 0; i < num_data; ++i) {
    for (int j = 0; j < num_features; ++j) {
      x[i * num_features + j] = ((i * (37 + 2 * j) + j) % 101) / 101.0;
    }
    y[i] = static_cast<float>(3.0 * x[i * num_features] + x[i * num_features + 1]);
  }
  const char* params = "linear_tree=true feature_fraction=0.75 num_threads=1 verbose=-1";
  DatasetHandle handle = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, num_data, num_features, 1, params, nullptr,
                                        &handle));
  ASSERT_EQ(0, FLC_DatasetSetField(handle, "label", y.data(), num_data, C_API_DTYPE_FLOAT32));
  const auto* data = reinterpret_cast<const Falcata::Dataset*>(handle);

  for (const std::string boosting : {"gbdt", "dart", "goss", "rf"}) {
    std::unordered_map<std::string, std::string> map = {
        {"objective", "regression"}, {"boosting", boosting},    {"linear_tree", "true"},
        {"feature_fraction", "0.75"}, {"num_threads", "1"},     {"verbose", "-1"}};
    if (boosting == "rf") {
      map["bagging_freq"] = "1";
      map["bagging_fraction"] = "0.8";
    }
    Falcata::Config config;
    config.Set(map);
    std::unique_ptr<Falcata::ObjectiveFunction> regression(
        Falcata::ObjectiveFunction::CreateObjectiveFunction("regression", config));
    regression->Init(data->metadata(), data->num_data());

    // declared before the boosters: a booster that wrongly accepts one keeps a pointer to it
    std::vector<std::unique_ptr<Falcata::ObjectiveFunction>> others;
    std::vector<std::unique_ptr<Falcata::Boosting>> boosters;
    for (int i = 0; i < 2; ++i) {
      boosters.emplace_back(Falcata::Boosting::CreateBoosting(config.boosting, nullptr, config.device_type, 1));
      boosters.back()->Init(&config, data, regression.get(), {});
      boosters.back()->TrainOneIter(nullptr, nullptr);
    }
    // turning linear_tree off later keeps the linear tree learner, so the refusal has to stay
    auto constant_map = map;
    constant_map["linear_tree"] = "false";
    Falcata::Config constant_config;
    constant_config.Set(constant_map);

    // a booster that only continues a loaded linear model grows constant trees: every objective is sound there
    std::unique_ptr<Falcata::Boosting> continued(
        Falcata::Boosting::CreateBoosting(config.boosting, nullptr, config.device_type, 1));
    const std::string linear_model = boosters[0]->SaveModelToString(0, -1, 0);
    ASSERT_TRUE(continued->LoadModelFromString(linear_model.c_str(), linear_model.size()));
    continued->Init(&constant_config, data, regression.get(), {});

    for (const std::string objective : {"regression_l1", "quantile", "mape"}) {
      Falcata::Config other_config;
      other_config.Set({{"objective", objective}, {"verbose", "-1"}});
      others.emplace_back(Falcata::ObjectiveFunction::CreateObjectiveFunction(objective, other_config));
      others.back()->Init(data->metadata(), data->num_data());
      EXPECT_ANY_THROW(boosters[0]->ResetTrainingData(data, others.back().get(), {})) << boosting << " " << objective;
      EXPECT_NO_THROW(continued->ResetTrainingData(data, others.back().get(), {})) << boosting << " " << objective;
    }
    for (auto& booster : boosters) {
      booster->ResetConfig(&constant_config);
    }
    EXPECT_ANY_THROW(boosters[0]->ResetTrainingData(data, others[1].get(), {})) << boosting << " after ResetConfig";
    for (auto& booster : boosters) {
      booster->TrainOneIter(nullptr, nullptr);
    }
    EXPECT_EQ(boosters[0]->SaveModelToString(0, -1, 0), boosters[1]->SaveModelToString(0, -1, 0)) << boosting;
  }
  FLC_DatasetFree(handle);
}
