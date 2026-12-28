/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/dataset.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr int32_t kRows = 240;
constexpr int32_t kCols = 4;
constexpr int kFolds = 3;
constexpr int kRepeats = 2;
constexpr int kPairs = kFolds * kRepeats;
constexpr char kParams[] = "objective=regression num_leaves=6 min_data_in_leaf=5 learning_rate=0.2 num_threads=2 verbose=-1";

struct BoosterGuard {
  BoosterHandle h = nullptr;
  BoosterGuard() = default;
  BoosterGuard(const BoosterGuard&) = delete;
  BoosterGuard& operator=(const BoosterGuard&) = delete;
  ~BoosterGuard() {
    if (h != nullptr) FLC_BoosterFree(h);
  }
};

struct Problem {
  std::vector<float> X, y, w;
  std::vector<uint8_t> fids;
  DatasetHandle ds = nullptr;

  Problem() {
    for (int32_t i = 0; i < kRows; ++i) {
      for (int32_t j = 0; j < kCols; ++j) {
        X.push_back((i * 7 + j) % 23 == 0 ? std::numeric_limits<float>::quiet_NaN()
                                         : static_cast<float>(std::sin((i + 1) * 0.17 * (j + 1))));
      }
      y.push_back(i % 4 == 0 ? 0.0f : static_cast<float>(2.0 * std::sin((i + 1) * 0.17) + 0.3 * (i % 3) - 0.3));
      w.push_back(static_cast<float>(i % 5) * 0.5f);
    }
    for (int r = 0; r < kRepeats; ++r) {
      for (int32_t i = 0; i < kRows; ++i) fids.push_back(static_cast<uint8_t>((i / (r + 1)) % kFolds));
    }
    EXPECT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                       "verbose=-1 min_data_in_leaf=5", nullptr, &ds), 0);
    EXPECT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kRows, C_API_DTYPE_FLOAT32), 0);
  }
  ~Problem() { FLC_DatasetFree(ds); }

  void SetWeight() { EXPECT_EQ(FLC_DatasetSetField(ds, "weight", w.data(), kRows, C_API_DTYPE_FLOAT32), 0); }

  std::vector<float> Field(const char* name) const {
    int len = 0, type = 0;
    const void* ptr = nullptr;
    EXPECT_EQ(FLC_DatasetGetField(ds, name, &len, &ptr, &type), 0);
    const float* p = static_cast<const float*>(ptr);
    return len > 0 ? std::vector<float>(p, p + len) : std::vector<float>();
  }

  int Train(const char* params, double cap, BoosterGuard* size, BoosterGuard* direction, std::vector<double>* oof,
            const double* positive = nullptr, const double* negative = nullptr) const {
    oof->assign(kRows, 0.0);
    return FLC_EnsembleTrainSignedMagnitude(
        ds, nullptr, 0, nullptr, params, nullptr, 0, 15, 0, nullptr, 0, positive, negative, cap, kFolds, kRepeats,
        fids.data(), kRows, 0, 7, 0, 0.0, &size->h, &direction->h, nullptr, oof->data(), nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr);
  }
};

std::vector<double> Predict(BoosterHandle b, const std::vector<float>& X, int width = 1) {
  const int32_t n = static_cast<int32_t>(X.size()) / kCols;
  std::vector<double> out(static_cast<size_t>(n) * width);
  int64_t len = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(b, X.data(), C_API_DTYPE_FLOAT32, n, kCols, 1, C_API_PREDICT_RAW_SCORE, 0, -1,
                                     "", &len, out.data()), 0);
  EXPECT_EQ(len, static_cast<int64_t>(out.size()));
  return out;
}

double Combine(double size, double margin, double cap) {
  double m = std::max(0.0, size);
  if (cap > 0.0) m = std::min(m, cap);
  return m * (2.0 / (1.0 + std::exp(-margin)) - 1.0);
}

}  // namespace

TEST(SignedMagnitude, TargetsCapBeforeRatio) {
  const std::vector<double> up = {3.0, 0.0, 6.0, 0.0, 1.0};
  const std::vector<double> down = {1.0, 2.0, 2.0, 0.0, 1.0};
  const std::vector<float> w = {1.0f, 2.0f, 0.5f, 3.0f, 0.0f};
  std::vector<float> size(5), dir(5), dir_w(5);
  ASSERT_EQ(FLC_BuildSignedMagnitudeTargets(nullptr, up.data(), down.data(), w.data(), 5, 3.0, size.data(),
                                            dir.data(), dir_w.data()), 0);
  EXPECT_EQ(size, (std::vector<float>{3.0f, 2.0f, 3.0f, 0.0f, 2.0f}));
  // row 0: S = 3 after the cap and D = 2; row 2: D = 4 is clamped to 3
  EXPECT_FLOAT_EQ(dir[0], static_cast<float>(5.0 / 6.0));
  EXPECT_EQ(dir[1], 0.0f);
  EXPECT_EQ(dir[2], 1.0f);
  EXPECT_EQ(dir[3], 0.5f);
  EXPECT_EQ(dir[4], 0.5f);
  EXPECT_EQ(dir_w, (std::vector<float>{3.0f, 4.0f, 1.5f, 0.0f, 0.0f}));

  const std::vector<float> y = {-5.0f, 2.0f, 0.0f};
  ASSERT_EQ(FLC_BuildSignedMagnitudeTargets(y.data(), nullptr, nullptr, nullptr, 3, 0.0, size.data(), dir.data(),
                                            dir_w.data()), 0);
  EXPECT_EQ(size[0], 5.0f);
  EXPECT_EQ(dir[0], 0.0f);
  EXPECT_EQ(dir[1], 1.0f);
  EXPECT_EQ(dir_w[0], 5.0f);
  EXPECT_EQ(dir_w[2], 0.0f);
}

TEST(SignedMagnitude, RejectsInvalidTargets) {
  std::vector<float> a(2), b(2), c(2);
  const std::vector<float> y = {1.0f, std::numeric_limits<float>::infinity()};
  const std::vector<double> ok = {1.0, 1.0};
  const std::vector<double> neg = {1.0, -1.0};
  auto build = [&](const float* yy, const double* p, const double* n, double cap) {
    return FLC_BuildSignedMagnitudeTargets(yy, p, n, nullptr, 2, cap, a.data(), b.data(), c.data());
  };
  EXPECT_NE(build(y.data(), nullptr, nullptr, 0.0), 0);
  EXPECT_NE(build(nullptr, ok.data(), neg.data(), 0.0), 0);
  EXPECT_NE(build(nullptr, ok.data(), nullptr, 0.0), 0);
  EXPECT_NE(build(nullptr, nullptr, nullptr, 0.0), 0);
  EXPECT_NE(build(nullptr, ok.data(), ok.data(), -1.0), 0);
  EXPECT_NE(build(nullptr, ok.data(), ok.data(), std::numeric_limits<double>::quiet_NaN()), 0);
  EXPECT_EQ(build(nullptr, ok.data(), ok.data(), 0.0), 0);
}

TEST(SignedMagnitude, TrainCombinesEachPairAndRestoresDataset) {
  for (const bool weighted : {false, true}) {
    Problem p;
    if (weighted) p.SetWeight();
    const double cap = weighted ? 1.5 : 0.0;
    BoosterGuard size, direction, model;
    std::vector<double> oof;
    ASSERT_EQ(p.Train(kParams, cap, &size, &direction, &oof), 0) << FLC_GetLastError();
    EXPECT_EQ(p.Field("label"), p.y);
    EXPECT_EQ(p.Field("weight"), weighted ? p.w : std::vector<float>());

    const auto s = Predict(size.h, p.X, kPairs);
    const auto d = Predict(direction.h, p.X, kPairs);
    for (int32_t i = 0; i < kRows; ++i) {
      double expected = 0.0;
      for (int r = 0; r < kRepeats; ++r) {
        const int k = r * kFolds + p.fids[static_cast<size_t>(r * kRows + i)];
        expected += Combine(s[i * kPairs + k], d[i * kPairs + k], cap) / kRepeats;
      }
      EXPECT_NEAR(oof[i], expected, 1e-10);
    }

    ASSERT_EQ(FLC_BoosterCreateSignedMagnitude(size.h, direction.h, -1, -1, cap, &model.h), 0) << FLC_GetLastError();
    const auto pred = Predict(model.h, p.X);
    for (int32_t i = 0; i < kRows; ++i) {
      double expected = 0.0;
      for (int k = 0; k < kPairs; ++k) expected += Combine(s[i * kPairs + k], d[i * kPairs + k], cap) / kPairs;
      EXPECT_NEAR(pred[i], expected, 1e-10);
      const std::vector<float> row(p.X.begin() + i * kCols, p.X.begin() + (i + 1) * kCols);
      EXPECT_EQ(Predict(model.h, row)[0], pred[i]);
    }

    double lo = 0.0, hi = 0.0;
    ASSERT_EQ(FLC_BoosterGetLowerBoundValue(model.h, &lo), 0);
    ASSERT_EQ(FLC_BoosterGetUpperBoundValue(model.h, &hi), 0);
    EXPECT_LE(lo, *std::min_element(pred.begin(), pred.end()) + 1e-12);
    EXPECT_GE(hi, *std::max_element(pred.begin(), pred.end()) - 1e-12);
  }
}

TEST(SignedMagnitude, AddsWeightedTermsAndRoundTrips) {
  Problem p;
  BoosterGuard size, direction, term, both;
  std::vector<double> oof;
  ASSERT_EQ(p.Train(kParams, 2.0, &size, &direction, &oof), 0) << FLC_GetLastError();
  ASSERT_EQ(FLC_BoosterCreateSignedMagnitude(size.h, direction.h, -1, -1, 2.0, &term.h), 0);

  BoosterGuard gbdt;
  ASSERT_EQ(FLC_BoosterCreate(p.ds, kParams, &gbdt.h), 0);
  for (int it = 0, finished = 0; it < 5 && finished == 0; ++it) FLC_BoosterUpdateOneIter(gbdt.h, &finished);
  const std::vector<BoosterHandle> terms = {term.h, term.h};
  const std::vector<double> weights = {0.75, -0.25};
  ASSERT_EQ(FLC_BoosterAddSignedMagnitudeTerms(gbdt.h, terms.data(), weights.data(), 2, 0.125, &both.h), 0)
      << FLC_GetLastError();
  const auto base = Predict(gbdt.h, p.X);
  const auto signed_pred = Predict(term.h, p.X);
  const auto pred = Predict(both.h, p.X);
  for (int32_t i = 0; i < kRows; ++i) {
    EXPECT_NEAR(pred[i], base[i] + 0.5 * signed_pred[i] + 0.125, 1e-12);
  }

  int64_t len = 0;
  ASSERT_EQ(FLC_BoosterSaveModelToString(both.h, 0, -1, 0, 0, &len, nullptr), 0);
  std::string text(static_cast<size_t>(len), '\0');
  ASSERT_EQ(FLC_BoosterSaveModelToString(both.h, 0, -1, 0, len, &len, &text[0]), 0);
  EXPECT_NE(text.find("version=3\n"), std::string::npos);
  BoosterGuard loaded;
  int iters = 0;
  ASSERT_EQ(FLC_BoosterLoadModelFromString(text.c_str(), &iters, &loaded.h), 0) << FLC_GetLastError();
  EXPECT_EQ(Predict(loaded.h, p.X), pred);
  // a model without signed terms keeps the older format
  BoosterGuard bad;
  std::string corrupt = text;
  corrupt.replace(corrupt.find("version=3"), 9, "version=2");
  EXPECT_NE(FLC_BoosterLoadModelFromString(corrupt.c_str(), &iters, &bad.h), 0);

  // only Boosters made of one signed term can be added, and only to an identity output
  BoosterGuard out;
  EXPECT_NE(FLC_BoosterAddSignedMagnitudeTerms(nullptr, &gbdt.h, weights.data(), 1, 0.0, &out.h), 0);
  EXPECT_NE(FLC_BoosterAddSignedMagnitudeTerms(nullptr, &both.h, weights.data(), 1, 0.0, &out.h), 0);
  // the first iterations only, as after early stopping
  BoosterGuard cut;
  ASSERT_EQ(FLC_BoosterCreateSignedMagnitude(size.h, direction.h, 2, 1, 0.0, &cut.h), 0) << FLC_GetLastError();
  int total = 0;
  ASSERT_EQ(FLC_BoosterNumberOfTotalModel(cut.h, &total), 0);
  EXPECT_EQ(total, 3 * kRepeats * kFolds);
  EXPECT_NE(FLC_BoosterCreateSignedMagnitude(size.h, gbdt.h, -1, -1, 0.0, &out.h), 0);
  EXPECT_NE(FLC_BoosterCreateSignedMagnitude(size.h, direction.h, -1, -1, -1.0, &out.h), 0);
}

TEST(SignedMagnitude, DegenerateFolds) {
  // all targets zero, then all targets of one sign: finite predictions of the right sign
  for (const float value : {0.0f, -2.0f}) {
    Problem p;
    std::fill(p.y.begin(), p.y.end(), value);
    ASSERT_EQ(FLC_DatasetSetField(p.ds, "label", p.y.data(), kRows, C_API_DTYPE_FLOAT32), 0);
    BoosterGuard size, direction, model;
    std::vector<double> oof;
    ASSERT_EQ(p.Train(kParams, 0.0, &size, &direction, &oof), 0) << FLC_GetLastError();
    ASSERT_EQ(FLC_BoosterCreateSignedMagnitude(size.h, direction.h, -1, -1, 0.0, &model.h), 0);
    const auto pred = Predict(model.h, p.X);
    for (int32_t i = 0; i < kRows; ++i) {
      EXPECT_NEAR(oof[i], value, 1e-6);
      EXPECT_NEAR(pred[i], value, 1e-6);
    }
  }
}

TEST(SignedMagnitude, RefusesSeveralTargetsAndKeepsThem) {
  Problem p;
  std::vector<float> two(p.y);
  two.insert(two.end(), p.y.rbegin(), p.y.rend());
  ASSERT_EQ(FLC_DatasetSetField(p.ds, "label", two.data(), 2 * kRows, C_API_DTYPE_FLOAT32), 0) << FLC_GetLastError();
  BoosterGuard size, direction;
  std::vector<double> oof;
  EXPECT_NE(p.Train(kParams, 0.0, &size, &direction, &oof), 0);
  // the C API reports only the first target, so look at the Dataset itself
  const auto& meta = reinterpret_cast<const Falcata::Dataset*>(p.ds)->metadata();
  ASSERT_EQ(meta.label_size(), two.size());
  EXPECT_TRUE(std::equal(two.begin(), two.end(), meta.label()));
}

TEST(SignedMagnitude, RefusesUnsupportedTraining) {
  Problem p;
  for (const char* extra : {"objective=huber", "reg_sqrt=true", "linear_tree=true", "boosting=rf bagging_freq=1 bagging_fraction=0.5",
                            "monotone_constraints=1,0,0,0"}) {
    BoosterGuard size, direction;
    std::vector<double> oof;
    std::string params = std::string(kParams) + " " + extra;
    if (std::string(extra).find("objective") == 0) params = std::string("verbose=-1 ") + extra;
    EXPECT_NE(p.Train(params.c_str(), 0.0, &size, &direction, &oof), 0) << extra;
    EXPECT_EQ(size.h, nullptr);
    EXPECT_EQ(p.Field("label"), p.y);
  }
}
