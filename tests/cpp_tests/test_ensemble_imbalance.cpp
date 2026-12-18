/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cstdint>
#include <string>
#include <vector>

namespace {

std::vector<float> RareLabels(int64_t n, int64_t every) {
  std::vector<float> y(static_cast<size_t>(n), 0.0f);
  for (int64_t i = 0; i < n; i += every) {
    y[static_cast<size_t>(i)] = 1.0f;
  }
  return y;
}

std::string Families(const char* preset) {
  int64_t len = 0;
  EXPECT_EQ(FLC_EnsembleImbalancedFamilies(preset, 0, &len, nullptr), 0);
  std::string out(static_cast<size_t>(len), '\0');
  EXPECT_EQ(FLC_EnsembleImbalancedFamilies(preset, len, &len, out.data()), 0);
  out.resize(static_cast<size_t>(len - 1));
  return out;
}

size_t Count(const std::string& s, const std::string& needle) {
  size_t n = 0;
  for (size_t p = s.find(needle); p != std::string::npos; p = s.find(needle, p + 1)) {
    ++n;
  }
  return n;
}

TEST(EnsembleImbalance, ProfileUnweightedWeightedAndFlipped) {
  const std::vector<float> y = RareLabels(1000, 25);  // 40 positives = 4%
  double rate = 0.0, ratio = 0.0;
  int label = -1, apply = -1;
  ASSERT_EQ(FLC_EnsembleImbalanceProfile(y.data(), nullptr, 1000, 0.15, &rate, &label, &ratio, &apply), 0);
  EXPECT_DOUBLE_EQ(rate, 0.04);
  EXPECT_EQ(label, 1);
  EXPECT_DOUBLE_EQ(ratio, 0.2);  // min(0.5, max(0.05, 5 * 0.04))
  EXPECT_EQ(apply, 1);

  std::vector<float> flipped(y.size());
  for (size_t i = 0; i < y.size(); ++i) flipped[i] = 1.0f - y[i];
  ASSERT_EQ(FLC_EnsembleImbalanceProfile(flipped.data(), nullptr, 1000, 0.03, &rate, &label, &ratio, &apply), 0);
  EXPECT_DOUBLE_EQ(rate, 0.04);
  EXPECT_EQ(label, 0);
  EXPECT_EQ(apply, 0);  // 4% is not below a 3% threshold

  std::vector<float> w(y.size(), 1.0f);
  for (size_t i = 0; i < y.size(); ++i) {
    if (y[i] > 0.5f) w[i] = 6.0f;
  }
  ASSERT_EQ(FLC_EnsembleImbalanceProfile(y.data(), w.data(), 1000, 0.5, &rate, nullptr, nullptr, nullptr), 0);
  EXPECT_NEAR(rate, 240.0 / 1200.0, 1e-12);

  EXPECT_NE(FLC_EnsembleImbalanceProfile(y.data(), nullptr, 1000, 0.9, &rate, &label, &ratio, &apply), 0);
}

TEST(EnsembleImbalance, FamilyCatalogPresets) {
  EXPECT_EQ(Count(Families("fast"), "\"name\""), 4u);
  EXPECT_EQ(Count(Families("standard"), "\"name\""), 8u);
  const std::string automl = Families("automl");
  EXPECT_EQ(Count(automl, "\"name\""), 11u);
  EXPECT_NE(automl.find("\"gbdt_tomek_focal\""), std::string::npos);
  EXPECT_NE(automl.find("\"rf_ros\""), std::string::npos);
  int64_t len = 0;
  EXPECT_NE(FLC_EnsembleImbalancedFamilies("huge", 0, &len, nullptr), 0);
}

TEST(EnsembleImbalance, BuildRowMultNonPositiveRatioIsAuto) {
  constexpr int32_t kN = 2000;
  const std::vector<float> y = RareLabels(kN, 25);
  for (const int32_t policy : {4, 5}) {
    std::vector<uint8_t> autod(kN), explicit_auto(kN);
    ASSERT_EQ(FLC_BuildRowMult(policy, kN, y.data(), nullptr, 0, -1.0, 0, 11u, 3u, 1, autod.data()), 0);
    ASSERT_EQ(FLC_BuildRowMult(policy, kN, y.data(), nullptr, 0, 0.2, 0, 11u, 3u, 1, explicit_auto.data()), 0);
    EXPECT_EQ(autod, explicit_auto) << "policy " << policy;
  }
}

}  // namespace
