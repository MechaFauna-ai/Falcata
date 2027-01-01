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

// Linear leaves do not predict with renewed outputs (#1555). The C++ interface takes objectives and settings
// directly: a replacement objective is refused at the reset, and whatever else leads to a linear learner under a
// renewing objective is refused where the leaves would be renewed.
namespace {

using Params = std::unordered_map<std::string, std::string>;

struct Data {
  DatasetHandle handle = nullptr;
  Data(const std::string& params, const Data* reference) {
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
    EXPECT_EQ(0, FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, num_data, num_features, 1, params.c_str(),
                                          reference == nullptr ? nullptr : reference->handle, &handle));
    EXPECT_EQ(0, FLC_DatasetSetField(handle, "label", y.data(), num_data, C_API_DTYPE_FLOAT32));
  }
  ~Data() { FLC_DatasetFree(handle); }
  const Falcata::Dataset* get() const { return reinterpret_cast<const Falcata::Dataset*>(handle); }
};

Falcata::Config MakeConfig(const std::string& boosting, const std::string& device, const std::string& objective,
                           bool linear) {
  Params map = {{"objective", objective},     {"boosting", boosting},  {"linear_tree", linear ? "true" : "false"},
                {"feature_fraction", "0.75"}, {"num_threads", "1"},    {"verbose", "-1"},
                {"device_type", device}};
  if (boosting == "rf") {
    map["bagging_freq"] = "1";
    map["bagging_fraction"] = "0.8";
  }
  Falcata::Config config;
  config.Set(map);
  return config;
}

std::unique_ptr<Falcata::ObjectiveFunction> MakeObjective(const std::string& name, const std::string& device,
                                                          const Data& data) {
  Falcata::Config config;
  config.Set({{"objective", name}, {"device_type", device}, {"verbose", "-1"}});
  std::unique_ptr<Falcata::ObjectiveFunction> objective(
      Falcata::ObjectiveFunction::CreateObjectiveFunction(name, config));
  objective->Init(data.get()->metadata(), data.get()->num_data());
  return objective;
}

std::unique_ptr<Falcata::Boosting> MakeBooster(const Falcata::Config& config) {
  return std::unique_ptr<Falcata::Boosting>(
      Falcata::Boosting::CreateBoosting(config.boosting, nullptr, config.device_type, 1));
}

std::string Text(const Falcata::Boosting& booster) { return booster.SaveModelToString(0, -1, 0); }

int LinearTrees(const Falcata::Boosting& booster) {
  const std::string text = Text(booster);
  int count = 0;
  for (size_t pos = text.find("is_linear=1"); pos != std::string::npos; pos = text.find("is_linear=1", pos + 1)) {
    ++count;
  }
  return count;
}

void TrainTwice(Falcata::Boosting* booster) {
  booster->TrainOneIter(nullptr, nullptr);
  booster->TrainOneIter(nullptr, nullptr);
}

const char* const kBoostings[] = {"gbdt", "dart", "goss", "rf"};
const char* const kRenewing[] = {"regression_l1", "quantile", "mape"};

}  // namespace

TEST(LinearTree, ResetTrainingDataRefusesLeafRenewingObjective) {
  const Data data("linear_tree=true verbose=-1", nullptr);
  for (const std::string boosting : kBoostings) {
    const auto linear = MakeConfig(boosting, "cpu", "regression", true);
    const auto constant = MakeConfig(boosting, "cpu", "regression", false);
    const auto regression = MakeObjective("regression", "cpu", data);
    // declared before the boosters: a booster that wrongly accepts one keeps a pointer to it
    std::vector<std::unique_ptr<Falcata::ObjectiveFunction>> others;
    std::unique_ptr<Falcata::Boosting> boosters[2];
    for (auto& booster : boosters) {
      booster = MakeBooster(linear);
      booster->Init(&linear, data.get(), regression.get(), {});
      booster->TrainOneIter(nullptr, nullptr);
    }
    // a booster that only continues a loaded linear model grows constant trees: every objective is sound there
    auto continued = MakeBooster(constant);
    const std::string linear_model = Text(*boosters[0]);
    ASSERT_TRUE(continued->LoadModelFromString(linear_model.c_str(), linear_model.size()));
    continued->Init(&constant, data.get(), regression.get(), {});

    for (const std::string objective : kRenewing) {
      others.push_back(MakeObjective(objective, "cpu", data));
      EXPECT_ANY_THROW(boosters[0]->ResetTrainingData(data.get(), others.back().get(), {}))
          << boosting << " " << objective;
      EXPECT_NO_THROW(continued->ResetTrainingData(data.get(), others.back().get(), {}))
          << boosting << " " << objective;
      EXPECT_NO_THROW(continued->TrainOneIter(nullptr, nullptr)) << boosting << " " << objective;
    }
    for (auto& booster : boosters) {
      booster->TrainOneIter(nullptr, nullptr);
    }
    EXPECT_EQ(Text(*boosters[0]), Text(*boosters[1])) << boosting;

    // the CPU learner stays linear when ResetConfig turns linear_tree off: the reset passes, the update does not
    boosters[0]->ResetConfig(&constant);
    boosters[0]->ResetTrainingData(data.get(), others[1].get(), {});
    EXPECT_ANY_THROW(TrainTwice(boosters[0].get())) << boosting;
  }
}

TEST(LinearTree, FeatureViewLearnersRefuseLeafRenewingObjective) {
  const Data data("linear_tree=true verbose=-1", nullptr);
  const Data aligned("linear_tree=true verbose=-1", &data);
  const std::vector<const Falcata::Dataset*> views = {data.get(), aligned.get()};
  for (const std::string boosting : kBoostings) {
    const auto linear = MakeConfig(boosting, "cpu", "regression", true);
    const auto constant = MakeConfig(boosting, "cpu", "regression", false);
    const auto regression = MakeObjective("regression", "cpu", data);
    const auto quantile = MakeObjective("quantile", "cpu", data);

    // views built while linear_tree was on, then a reset to quantile with it off
    for (const bool clear_views : {false, true}) {
      auto booster = MakeBooster(constant);
      booster->Init(&constant, data.get(), regression.get(), {});
      booster->ResetConfig(&linear);
      booster->SetFeatureViews(views);
      booster->ResetConfig(&constant);
      if (clear_views) {
        booster->SetFeatureViews({});
      }
      booster->ResetTrainingData(data.get(), quantile.get(), {});
      if (clear_views) {
        EXPECT_NO_THROW(TrainTwice(booster.get())) << boosting;
        EXPECT_EQ(0, LinearTrees(*booster)) << boosting;
      } else {
        EXPECT_ANY_THROW(TrainTwice(booster.get())) << boosting;
        EXPECT_EQ(0, LinearTrees(*booster)) << boosting;
      }
    }

    // views kept across a second Init
    auto reinitialized = MakeBooster(linear);
    reinitialized->Init(&linear, data.get(), regression.get(), {});
    reinitialized->SetFeatureViews(views);
    reinitialized->Init(&constant, data.get(), quantile.get(), {});
    EXPECT_ANY_THROW(TrainTwice(reinitialized.get())) << boosting;
    EXPECT_EQ(0, LinearTrees(*reinitialized)) << boosting;

    // views built from linear settings while the objective stays quantile
    auto reconfigured = MakeBooster(constant);
    reconfigured->Init(&constant, data.get(), quantile.get(), {});
    reconfigured->ResetConfig(&linear);
    reconfigured->SetFeatureViews(views);
    EXPECT_ANY_THROW(TrainTwice(reconfigured.get())) << boosting;
    EXPECT_EQ(0, LinearTrees(*reconfigured)) << boosting;
  }
}

#ifdef USE_CUDA
// the CUDA learner follows the current linear_tree setting, so turning it off really grows constant trees
TEST(LinearTree, CudaGrowsConstantTreesAfterResetConfigTurnsLinearOff) {
  const Data data("linear_tree=true verbose=-1 device_type=cuda", nullptr);
  const auto linear = MakeConfig("gbdt", "cuda", "regression", true);
  const auto constant = MakeConfig("gbdt", "cuda", "regression", false);
  const auto regression = MakeObjective("regression", "cuda", data);
  for (const std::string objective : kRenewing) {
    const auto other = MakeObjective(objective, "cuda", data);
    auto booster = MakeBooster(linear);
    booster->Init(&linear, data.get(), regression.get(), {});
    TrainTwice(booster.get());
    const int linear_trees = LinearTrees(*booster);
    EXPECT_GT(linear_trees, 0) << objective;
    EXPECT_ANY_THROW(booster->ResetTrainingData(data.get(), other.get(), {})) << objective;
    booster->ResetConfig(&constant);
    EXPECT_NO_THROW(booster->ResetTrainingData(data.get(), other.get(), {})) << objective;
    EXPECT_NO_THROW(TrainTwice(booster.get())) << objective;
    EXPECT_EQ(linear_trees, LinearTrees(*booster)) << objective;
  }
}
#endif  // USE_CUDA
