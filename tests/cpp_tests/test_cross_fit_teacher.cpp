/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kRows = 400;
constexpr int kFolds = 4;
constexpr char kParams[] = "objective=regression device_type=cpu num_leaves=7 min_data_in_leaf=5 num_iterations=8";

struct Data {
  std::vector<double> x;  // column-major, 2 columns
  std::vector<float> z;   // row-major, 1 column
  std::vector<float> label;
  std::vector<int32_t> folds;

  Data() : x(2 * kRows), z(kRows), label(kRows), folds(kRows) {
    std::mt19937 rng(7);
    std::normal_distribution<double> normal;
    for (int i = 0; i < kRows; ++i) {
      x[i] = normal(rng);
      x[kRows + i] = normal(rng);
      z[i] = static_cast<float>(x[i] + 0.2 * normal(rng));
      label[i] = static_cast<float>(x[i] + normal(rng));
      folds[i] = i % kFolds;
    }
  }
};

struct Output {
  std::vector<BoosterHandle> folds = std::vector<BoosterHandle>(kFolds, nullptr);
  BoosterHandle final_student = nullptr;
  std::vector<double> oof = std::vector<double>(kRows);
  std::vector<float> outer = std::vector<float>(kFolds * kRows);
  std::vector<float> final_targets = std::vector<float>(kRows);
  std::vector<double> stats = std::vector<double>(6);
  int status = 0;

  explicit Output(const Data& d, const char* settings = "alpha=0.6", const char* params = kParams,
                  int slots = kFolds) {
    status = FLC_CrossFitTeacherTrain(d.x.data(), C_API_DTYPE_FLOAT64, 2, 0, d.z.data(), C_API_DTYPE_FLOAT32, 1, 1,
                                      kRows, d.label.data(), nullptr, nullptr, d.folds.data(), nullptr, nullptr,
                                      params, kParams, settings, slots, folds.data(), &final_student, nullptr,
                                      oof.data(), outer.data(), final_targets.data(), stats.data());
  }
  ~Output() {
    for (BoosterHandle h : folds) {
      if (h != nullptr) FLC_BoosterFree(h);
    }
    if (final_student != nullptr) FLC_BoosterFree(final_student);
  }
};

}  // namespace

TEST(CrossFitTeacher, OuterFoldLabelsStayOut) {
  Data data;
  const Output before(data);
  ASSERT_EQ(before.status, 0) << FLC_GetLastError();
  EXPECT_EQ(before.stats[0], kFolds);
  EXPECT_EQ(before.stats[1], kFolds * (kFolds - 1) / 2 + kFolds);
  for (int i = 0; i < kRows; i += kFolds) {
    data.label[i] += 10.0f;
    data.z[i] = -50.0f * data.z[i];
  }
  const Output after(data);
  ASSERT_EQ(after.status, 0) << FLC_GetLastError();
  double final_change = 0.0;
  for (int i = 0; i < kRows; ++i) {
    if (data.folds[i] == 0) {
      EXPECT_EQ(before.oof[i], after.oof[i]);
      EXPECT_TRUE(std::isnan(after.outer[i]));
    } else {
      EXPECT_EQ(before.outer[i], after.outer[i]);
      final_change = std::max(final_change, std::fabs(static_cast<double>(before.final_targets[i]) -
                                                      static_cast<double>(after.final_targets[i])));
    }
  }
  EXPECT_GT(final_change, 0.1);  // teachers that leave out only K do see fold 0
  int num_feature = 0;
  ASSERT_EQ(FLC_BoosterGetNumFeature(after.final_student, &num_feature), 0);
  EXPECT_EQ(num_feature, 2);
}

TEST(CrossFitTeacher, RejectsBadSettings) {
  const Data data;
  EXPECT_NE(Output(data, "").status, 0);
  EXPECT_NE(Output(data, "alpha=0.5 beta=1").status, 0);
  EXPECT_NE(Output(data, "alpha=0.5 alpha=0.6").status, 0);
  EXPECT_NE(Output(data, "alpha=0.5 nfold=3").status, 0);
  EXPECT_NE(Output(data, "alpha=0.5", (std::string(kParams) + " early_stopping_round=3").c_str()).status, 0);
  const Output too_small(data, "alpha=0.5", kParams, kFolds - 1);
  EXPECT_NE(too_small.status, 0);
  EXPECT_NE(std::string(FLC_GetLastError()).find("holds 3 models"), std::string::npos);
}

TEST(CrossFitTeacher, ExtraExamplesStayInTheFoldOfTheirParent) {
  Data data;
  const std::vector<double> extra_x(data.x);  // column-major copies of the labeled rows
  std::vector<int32_t> parents(kRows);
  for (int i = 0; i < kRows; ++i) {
    parents[i] = i;
  }
  auto train = [&](const int32_t* extra_parents, std::vector<double>* oof, std::vector<float>* extra_targets) {
    std::vector<BoosterHandle> students(kFolds, nullptr);
    std::vector<int32_t> extra_folds(kRows, -1);
    oof->resize(kRows);
    extra_targets->resize(kFolds * kRows);
    const int status = FLC_CrossFitTeacherTrainEx(
        data.x.data(), C_API_DTYPE_FLOAT64, 2, 0, data.z.data(), C_API_DTYPE_FLOAT32, 1, 1, kRows, data.label.data(),
        nullptr, nullptr, data.folds.data(), nullptr, nullptr, extra_x.data(), C_API_DTYPE_FLOAT64, 0, data.z.data(),
        C_API_DTYPE_FLOAT32, 1, kRows, extra_parents, 1, nullptr, nullptr, kParams, kParams, "alpha=0", kFolds,
        students.data(), nullptr, nullptr, oof->data(), nullptr, nullptr, nullptr, extra_folds.data(),
        extra_targets->data(), nullptr);
    if (status == 0) {
      EXPECT_EQ(extra_folds, data.folds);
    }
    for (BoosterHandle h : students) {
      if (h != nullptr) FLC_BoosterFree(h);
    }
    return status;
  };
  std::vector<double> before, after;
  std::vector<float> extra_before, extra_after;
  ASSERT_EQ(train(parents.data(), &before, &extra_before), 0) << FLC_GetLastError();
  for (int i = 0; i < kRows; i += kFolds) {
    data.label[i] += 10.0f;
  }
  ASSERT_EQ(train(parents.data(), &after, &extra_after), 0) << FLC_GetLastError();
  for (int i = 0; i < kRows; ++i) {
    if (data.folds[i] == 0) {
      EXPECT_EQ(before[i], after[i]);
      EXPECT_TRUE(std::isnan(extra_after[i]));
    } else {
      EXPECT_EQ(extra_before[i], extra_after[i]);
    }
  }
  EXPECT_NE(train(nullptr, &after, &extra_after), 0);
  parents[3] = kRows;
  EXPECT_NE(train(parents.data(), &after, &extra_after), 0);
}
