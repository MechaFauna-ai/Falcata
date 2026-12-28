/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

struct Line {
  double slope;
  double intercept;
};

/*! \brief Textbook weighted least squares in long double, clamped to a non-negative slope. */
Line ReferenceLine(const std::vector<double>& y, const std::vector<double>& z, const std::vector<float>& w,
                   const std::vector<uint8_t>& fids, int held_out) {
  long double sw = 0, sz = 0, sy = 0;
  for (size_t i = 0; i < y.size(); ++i) {
    if (fids[i] == held_out) continue;
    sw += w[i];
    sz += static_cast<long double>(w[i]) * z[i];
    sy += static_cast<long double>(w[i]) * y[i];
  }
  long double szz = 0, szy = 0;
  for (size_t i = 0; i < y.size(); ++i) {
    if (fids[i] == held_out) continue;
    szz += w[i] * (z[i] - sz / sw) * (z[i] - sz / sw);
    szy += w[i] * (z[i] - sz / sw) * (y[i] - sy / sw);
  }
  const long double slope = (szz > 0 && szy > 0) ? szy / szz : 0.0L;
  return {static_cast<double>(slope), static_cast<double>(sy / sw - slope * sz / sw)};
}

struct Boosters {
  std::vector<BoosterHandle> h;
  explicit Boosters(int n) : h(static_cast<size_t>(n), nullptr) {}
  Boosters(const Boosters&) = delete;
  Boosters& operator=(const Boosters&) = delete;
  ~Boosters() {
    for (BoosterHandle b : h) {
      if (b != nullptr) FLC_BoosterFree(b);
    }
  }
};

constexpr int32_t kRows = 240;
constexpr int32_t kCols = 5;
constexpr int kFolds = 3;
constexpr int kRepeats = 2;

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
      const double s = std::sin((i + 1) * 0.17);
      y.push_back(i % 4 == 0 ? 0.0f : static_cast<float>(std::sinh(3.0 * s) + 0.2 * (i % 3)));
      w.push_back(static_cast<float>(i % 5) * 0.5f);
    }
    for (int r = 0; r < kRepeats; ++r) {
      for (int32_t i = 0; i < kRows; ++i) fids.push_back(static_cast<uint8_t>((i / (r + 1)) % kFolds));
    }
    EXPECT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                       "verbose=-1 min_data_in_leaf=5", nullptr, &ds), 0);
    SetLabel(y);
    EXPECT_EQ(FLC_DatasetSetField(ds, "weight", w.data(), kRows, C_API_DTYPE_FLOAT32), 0);
  }
  ~Problem() { FLC_DatasetFree(ds); }

  void SetLabel(const std::vector<float>& label) {
    EXPECT_EQ(FLC_DatasetSetField(ds, "label", label.data(), kRows, C_API_DTYPE_FLOAT32), 0);
  }

  std::vector<float> Label() const {
    int len = 0, type = 0;
    const void* ptr = nullptr;
    EXPECT_EQ(FLC_DatasetGetField(ds, "label", &len, &ptr, &type), 0);
    const float* p = static_cast<const float*>(ptr);
    return std::vector<float>(p, p + len);
  }
};

int TrainEx(DatasetHandle ds, const char* base, int n_fam, const char* const* overrides, int n_repeats,
            const uint8_t* fids, const char* const* transforms, const double* params, BoosterHandle* out,
            std::vector<double>* oof, double* calib, const int* spec_indices, int seed_offset = 0) {
  oof->assign(static_cast<size_t>(kRows) * n_fam, 0.0);
  return FLC_EnsembleTrainGroupEx(
      ds, nullptr, 0, nullptr, base, n_fam, overrides, spec_indices, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, 0, kFolds, n_repeats, fids, kRows, nullptr, nullptr, 0, nullptr,
      0, 0, /*batch_mode=*/0, /*is_cuda=*/0, /*use_fold_members=*/0, /*num_class=*/1, 12, 0, 7, seed_offset, 0, 0.0,
      1.0, 0, nullptr, out, nullptr, nullptr, oof->data(), static_cast<int64_t>(oof->size()), nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, transforms, params, calib);
}

/*! \brief Predictions in target units; a raw score would be the sum of the trees of a forest, not their mean. */
std::vector<double> Predict(BoosterHandle b, const std::vector<float>& X) {
  std::vector<double> out(kRows);
  int64_t len = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(b, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, C_API_PREDICT_NORMAL, 0,
                                     -1, "", &len, out.data()), 0);
  return out;
}

}  // namespace

TEST(EnsembleTargetTransform, ValuesAndValidation) {
  const std::vector<double> y = {-1e30, -2.0, -0.0, 0.0, 0.3, 5.0, 3e38};
  std::vector<double> out(y.size());
  const double scale = 0.5;
  ASSERT_EQ(FLC_EnsembleTransformTarget("asinh", &scale, 1, y.data(), 7, out.data()), 0);
  for (size_t i = 0; i < y.size(); ++i) EXPECT_DOUBLE_EQ(out[i], std::asinh(y[i] / 0.5));
  // y / scale overflows, the transform does not
  const double tiny = 1e-300;
  ASSERT_EQ(FLC_EnsembleTransformTarget("asinh", &tiny, 1, y.data(), 7, out.data()), 0);
  EXPECT_NEAR(out[6], std::log(3e38) + std::log(2.0) + 300.0 * std::log(10.0), 1e-9);
  EXPECT_LT(out[0], 0.0);
  const double bounds[2] = {-1.0, 0.25};
  ASSERT_EQ(FLC_EnsembleTransformTarget("clip", bounds, 2, y.data(), 7, out.data()), 0);
  for (size_t i = 0; i < y.size(); ++i) EXPECT_EQ(out[i], std::min(std::max(y[i], -1.0), 0.25));

  for (double bad : {0.0, -1.0, kInf, kNaN}) {
    EXPECT_EQ(FLC_EnsembleTransformTarget("asinh", &bad, 1, nullptr, 0, nullptr), -1) << bad;
  }
  const double bad_bounds[][2] = {{1.0, 1.0}, {2.0, 1.0}, {-kInf, 1.0}, {0.0, kInf}, {kNaN, 1.0}};
  for (const auto& b : bad_bounds) EXPECT_EQ(FLC_EnsembleTransformTarget("clip", b, 2, nullptr, 0, nullptr), -1);
  EXPECT_EQ(FLC_EnsembleTransformTarget("clip", bounds, 1, nullptr, 0, nullptr), -1);
  EXPECT_EQ(FLC_EnsembleTransformTarget("sinh", &scale, 1, nullptr, 0, nullptr), -1);
  EXPECT_EQ(FLC_EnsembleTransformTarget("asinh", nullptr, 1, nullptr, 0, nullptr), -1);
  const double nan_y = kNaN;
  EXPECT_EQ(FLC_EnsembleTransformTarget("asinh", &scale, 1, &nan_y, 1, out.data()), -1);
}

TEST(EnsembleTargetTransform, CalibrationMatchesReferenceAndIgnoresHeldOutFold) {
  const int n = 300;
  std::vector<double> y(n), z(n), out(n), out2(n);
  std::vector<float> w(n);
  std::vector<uint8_t> fids(n);
  for (int i = 0; i < n; ++i) {
    z[i] = std::sin(i * 0.37) + 100.0;
    y[i] = 4.0 * std::sin(i * 0.37) + std::cos(i * 1.1);
    w[i] = static_cast<float>(i % 4);
    fids[i] = static_cast<uint8_t>((i * 5 / 3) % 4);
  }
  double slope = 0.0, intercept = 0.0;
  ASSERT_EQ(FLC_EnsembleCalibrateTransformedOOF(y.data(), z.data(), w.data(), fids.data(), n, 4, &slope, &intercept,
                                                out.data()), 0);
  const Line all = ReferenceLine(y, z, w, fids, -1);
  EXPECT_NEAR(slope, all.slope, 1e-9);
  EXPECT_NEAR(intercept, all.intercept, 1e-7);
  for (int i = 0; i < n; ++i) {
    const Line line = ReferenceLine(y, z, w, fids, fids[i]);
    EXPECT_NEAR(out[i], line.slope * z[i] + line.intercept, 1e-9);
  }

  // Targets of fold 2 must not influence the calibrated predictions of fold 2.
  std::vector<double> y2 = y;
  for (int i = 0; i < n; ++i) {
    if (fids[i] == 2) y2[i] = 1e6 * (i % 7);
  }
  ASSERT_EQ(FLC_EnsembleCalibrateTransformedOOF(y2.data(), z.data(), w.data(), fids.data(), n, 4, &slope, &intercept,
                                                out2.data()), 0);
  for (int i = 0; i < n; ++i) {
    if (fids[i] == 2) {
      EXPECT_EQ(out[i], out2[i]);
    }
  }

  // Constant and anti-correlated signals calibrate to the mean of y.
  for (int mode = 0; mode < 2; ++mode) {
    std::vector<double> z_bad(n);
    for (int i = 0; i < n; ++i) z_bad[i] = (mode == 0) ? 0.1 : -y[i];
    ASSERT_EQ(FLC_EnsembleCalibrateTransformedOOF(y.data(), z_bad.data(), nullptr, fids.data(), n, 4, &slope,
                                                  &intercept, out.data()), 0);
    double mean = 0.0;
    for (double v : y) mean += v / n;
    EXPECT_EQ(slope, 0.0);
    EXPECT_NEAR(intercept, mean, 1e-12);
  }

  std::vector<float> w_one_fold(n);
  for (int i = 0; i < n; ++i) w_one_fold[i] = fids[i] == 1 ? 1.0f : 0.0f;
  EXPECT_EQ(FLC_EnsembleCalibrateTransformedOOF(y.data(), z.data(), w_one_fold.data(), fids.data(), n, 4, &slope,
                                                &intercept, out.data()), -1);
}

TEST(EnsembleTargetTransform, CalibrationHandlesLargeOffsetsAndRefusesOverflow) {
  const std::vector<double> y = {0.0, 1.0, 2.0, 3.0};
  const std::vector<uint8_t> fids = {0, 1, 0, 1};
  std::vector<double> z, oof(4);
  for (double v : y) z.push_back(1e11 + v);
  double slope = 0.0, intercept = 0.0;
  ASSERT_EQ(FLC_EnsembleCalibrateTransformedOOF(y.data(), z.data(), nullptr, fids.data(), 4, 2, &slope, &intercept,
                                                oof.data()), 0) << FLC_GetLastError();
  EXPECT_NEAR(slope, 1.0, 1e-9);
  for (size_t i = 0; i < 4; ++i) EXPECT_NEAR(oof[i], y[i], 1e-3);

  // a heavy row must not hide the light ones, in either order
  const std::vector<double> z01 = {1.0, 0.0, 1.0, 0.0}, y01 = {1e12 + 1.0, 1e12, 1e12 + 1.0, 1e12};
  const std::vector<float> w01 = {1.0f, 1e6f, 1.0f, 1e6f};
  const std::vector<uint8_t> f01 = {0, 0, 1, 1};
  ASSERT_EQ(FLC_EnsembleCalibrateTransformedOOF(y01.data(), z01.data(), w01.data(), f01.data(), 4, 2, &slope,
                                                &intercept, oof.data()), 0) << FLC_GetLastError();
  EXPECT_NEAR(slope, 1.0, 1e-3);

  // weights that differ by more than double precision, and tiny predictions
  const std::vector<double> y_wide = {1e16, 1.0, 1e16, 1.0}, z_same(4, 3.0);
  const std::vector<float> w_wide = {1e-16f, 1.0f, 1e-16f, 1.0f};
  ASSERT_EQ(FLC_EnsembleCalibrateTransformedOOF(y_wide.data(), z_same.data(), w_wide.data(), f01.data(), 4, 2, &slope,
                                                &intercept, oof.data()), 0) << FLC_GetLastError();
  EXPECT_NEAR(intercept, 2.0, 1e-6);
  const std::vector<double> z_tiny = {1e-200, 2e-200, 1e-200, 2e-200}, y12 = {1.0, 2.0, 1.0, 2.0};
  ASSERT_EQ(FLC_EnsembleCalibrateTransformedOOF(y12.data(), z_tiny.data(), nullptr, f01.data(), 4, 2, &slope,
                                                &intercept, oof.data()), 0) << FLC_GetLastError();
  for (size_t i = 0; i < 4; ++i) EXPECT_NEAR(oof[i], y12[i], 1e-9);

  const std::vector<double> huge = {-1e308, -1e308, 1e308, 1e308}, signs = {-1.0, -1.0, 1.0, 1.0};
  EXPECT_NE(FLC_EnsembleCalibrateTransformedOOF(huge.data(), signs.data(), nullptr, fids.data(), 4, 2, &slope,
                                                &intercept, oof.data()), 0);
}

TEST(EnsembleTargetTransform, GroupMatchesManuallyTransformedLabels) {
  Problem prob;
  constexpr int kFam = 4;
  const char* base = "objective=regression verbose=-1 num_threads=2 min_data_in_leaf=5 learning_rate=0.2";
  const char* overrides[kFam] = {"num_leaves=7", "num_leaves=7", "num_leaves=15",
                                 "num_leaves=7 boosting=rf bagging_freq=1 bagging_fraction=0.7"};
  const char* transforms[kFam] = {"asinh", "", "clip", "asinh"};
  const double params[kFam * 2] = {0.5, kNaN, kNaN, kNaN, -1.0, 2.0, 0.5, kNaN};
  const int spec_indices[kFam] = {0, 1, 2, 3};
  std::vector<double> oof;
  Boosters got(kFam * kRepeats * kFolds);
  std::vector<double> calib(kFam * kRepeats * 2, 0.0);
  ASSERT_EQ(TrainEx(prob.ds, base, kFam, overrides, kRepeats, prob.fids.data(), transforms, params, got.h.data(), &oof,
                    calib.data(), spec_indices), 0) << FLC_GetLastError();
  EXPECT_EQ(prob.Label(), prob.y);

  const std::vector<double> y64(prob.y.begin(), prob.y.end());
  for (int p = 0; p < kFam; ++p) {
    const bool transformed = transforms[p][0] != '\0';
    std::vector<double> expected(kRows, 0.0);
    for (int r = 0; r < kRepeats; ++r) {
      // One repeat at a time, on labels transformed by the caller.
      std::vector<float> label = prob.y;
      if (transformed) {
        std::vector<double> t(kRows);
        ASSERT_EQ(FLC_EnsembleTransformTarget(transforms[p], params + 2 * p, p == 2 ? 2 : 1, y64.data(), kRows,
                                              t.data()), 0);
        label.assign(t.begin(), t.end());
      }
      prob.SetLabel(label);
      const uint8_t* fids = prob.fids.data() + static_cast<size_t>(r) * kRows;
      std::vector<double> z;
      Boosters ref(kFolds);
      ASSERT_EQ(TrainEx(prob.ds, base, 1, overrides + p, 1, fids, nullptr, nullptr, ref.h.data(), &z, nullptr,
                        spec_indices + p, r * 10007), 0) << FLC_GetLastError();
      double slope = 1.0, intercept = 0.0;
      std::vector<double> cal = z;
      if (transformed) {
        ASSERT_EQ(FLC_EnsembleCalibrateTransformedOOF(y64.data(), z.data(), prob.w.data(), fids, kRows, kFolds, &slope,
                                                      &intercept, cal.data()), 0);
        EXPECT_GT(slope, 0.0);
        EXPECT_NEAR(calib[(p * kRepeats + r) * 2], slope, 1e-9);
        EXPECT_NEAR(calib[(p * kRepeats + r) * 2 + 1], intercept, 1e-9);
      }
      for (int32_t i = 0; i < kRows; ++i) expected[i] += cal[i] / kRepeats;
      for (int f = 0; f < kFolds; ++f) {
        const std::vector<double> want = Predict(ref.h[f], prob.X);
        const std::vector<double> have = Predict(got.h[(p * kRepeats + r) * kFolds + f], prob.X);
        for (int32_t i = 0; i < kRows; ++i) EXPECT_NEAR(have[i], slope * want[i] + intercept, 1e-9);
      }
    }
    prob.SetLabel(prob.y);
    for (int32_t i = 0; i < kRows; ++i) EXPECT_NEAR(oof[static_cast<size_t>(i) * kFam + p], expected[i], 1e-9);
  }
}

TEST(EnsembleTargetTransform, ConstantTransformedTargetAndErrorsRestoreLabels) {
  Problem prob;
  const char* base = "objective=regression verbose=-1 num_threads=2 min_data_in_leaf=5";
  const char* clip[1] = {"clip"};
  const double above_all[2] = {1000.0, 1001.0};  // every target clips to 1000
  std::vector<double> oof;
  Boosters b(kFolds);
  double calib[2] = {-1.0, -1.0};
  ASSERT_EQ(TrainEx(prob.ds, base, 1, nullptr, 1, prob.fids.data(), clip, above_all, b.h.data(), &oof, calib, nullptr),
            0) << FLC_GetLastError();
  EXPECT_EQ(prob.Label(), prob.y);
  double sw = 0.0, sy = 0.0;
  for (int32_t i = 0; i < kRows; ++i) {
    sw += prob.w[i];
    sy += static_cast<double>(prob.w[i]) * prob.y[i];
  }
  EXPECT_EQ(calib[0], 0.0);
  EXPECT_NEAR(calib[1], sy / sw, 1e-9);
  for (double v : Predict(b.h[0], prob.X)) EXPECT_NEAR(v, sy / sw, 1e-9);

  const char* bad_bases[] = {"objective=huber verbose=-1", "objective=regression reg_sqrt=true verbose=-1",
                             "objective=regression linear_tree=true verbose=-1", "objective=binary verbose=-1",
                             "objective=regression verbose=-1 not_a_number_of_leaves=1 num_leaves=1"};
  for (const char* bad : bad_bases) {
    Boosters none(kFolds);
    EXPECT_EQ(TrainEx(prob.ds, bad, 1, nullptr, 1, prob.fids.data(), clip, above_all, none.h.data(), &oof, nullptr,
                      nullptr), -1) << bad;
    EXPECT_EQ(prob.Label(), prob.y);
  }
  const char* unknown[1] = {"log1p"};
  Boosters none(kFolds);
  EXPECT_EQ(TrainEx(prob.ds, base, 1, nullptr, 1, prob.fids.data(), unknown, above_all, none.h.data(), &oof, nullptr,
                    nullptr), -1);
}

TEST(EnsembleTargetTransform, RefusesInitScoreAndRescaledTrees) {
  Problem prob;
  const char* base = "objective=regression verbose=-1 num_threads=2 min_data_in_leaf=5";
  const char* asinh[1] = {"asinh"};
  const double scale[2] = {1.0, kNaN};
  std::vector<double> oof;
  for (const char* override_str : {"model_shrink_rate=0.5", "nesterov=true"}) {
    Boosters got(kFolds);
    EXPECT_NE(TrainEx(prob.ds, base, 1, &override_str, 1, prob.fids.data(), asinh, scale, got.h.data(), &oof, nullptr,
                      nullptr), 0) << override_str;
  }
  const double too_large[2] = {1e15, kNaN}, far_too_large[2] = {1e100, kNaN};
  const char* no_override = "";
  Boosters tiny(kFolds);
  EXPECT_NE(TrainEx(prob.ds, base, 1, &no_override, 1, prob.fids.data(), asinh, far_too_large, tiny.h.data(), &oof,
                    nullptr, nullptr), 0);
  EXPECT_NE(TrainEx(prob.ds, base, 1, &no_override, 1, prob.fids.data(), asinh, too_large, tiny.h.data(), &oof, nullptr,
                    nullptr), 0);
  EXPECT_EQ(prob.Label(), prob.y);
  std::vector<float> bad_w(prob.w);
  bad_w[3] = std::numeric_limits<float>::infinity();
  ASSERT_EQ(FLC_DatasetSetField(prob.ds, "weight", bad_w.data(), kRows, C_API_DTYPE_FLOAT32), 0);
  EXPECT_NE(TrainEx(prob.ds, base, 1, &no_override, 1, prob.fids.data(), asinh, scale, tiny.h.data(), &oof, nullptr,
                    nullptr), 0);
  ASSERT_EQ(FLC_DatasetSetField(prob.ds, "weight", prob.w.data(), kRows, C_API_DTYPE_FLOAT32), 0);
  const std::vector<double> init(kRows, 1.5);
  ASSERT_EQ(FLC_DatasetSetField(prob.ds, "init_score", init.data(), kRows, C_API_DTYPE_FLOAT64), 0);
  const char* none = "";
  Boosters got(kFolds);
  EXPECT_NE(TrainEx(prob.ds, base, 1, &none, 1, prob.fids.data(), asinh, scale, got.h.data(), &oof, nullptr, nullptr),
            0);
  EXPECT_EQ(prob.Label(), prob.y);
}

TEST(EnsembleTargetTransform, ClipExcessIsTheSumOfTwoSeparateFamilies) {
  Problem prob;
  constexpr int kFam = 3;
  const char* base = "objective=regression verbose=-1 num_threads=2 min_data_in_leaf=5 learning_rate=0.2";
  const char* overrides[kFam] = {"num_leaves=7", "num_leaves=7",
                                 "num_leaves=7 boosting=rf bagging_freq=1 bagging_fraction=0.7"};
  const char* transforms[kFam] = {"", "clip_excess", "clip_excess"};
  const double params[kFam * 2] = {kNaN, kNaN, 0.1, kNaN, 0.1, kNaN};
  const int spec_indices[kFam] = {0, 1, 2};
  std::vector<double> oof;
  Boosters got(kFam * kRepeats * kFolds);
  std::vector<double> calib(kFam * kRepeats * 2, 0.0);
  ASSERT_EQ(TrainEx(prob.ds, base, kFam, overrides, kRepeats, prob.fids.data(), transforms, params, got.h.data(), &oof,
                    calib.data(), spec_indices), 0) << FLC_GetLastError();
  EXPECT_EQ(prob.Label(), prob.y);

  const std::vector<double> y64(prob.y.begin(), prob.y.end());
  std::vector<double> clipped(kRows);
  ASSERT_EQ(FLC_EnsembleTransformTarget("clip_excess", params + 2, 1, y64.data(), kRows, clipped.data()), 0);
  std::vector<float> labels[2];
  for (int32_t i = 0; i < kRows; ++i) {
    EXPECT_EQ(clipped[i], std::min(std::max(y64[i], -static_cast<double>(0.1f)), static_cast<double>(0.1f)));
    labels[0].push_back(static_cast<float>(clipped[i]));
    labels[1].push_back(static_cast<float>(y64[i] - clipped[i]));
  }
  for (int p = 1; p < kFam; ++p) {
    std::vector<double> want_oof(kRows, 0.0);
    std::vector<std::vector<double>> want(kRepeats * kFolds, std::vector<double>(kRows, 0.0));
    for (const std::vector<float>& label : labels) {
      prob.SetLabel(label);
      std::vector<double> z;
      Boosters ref(kRepeats * kFolds);
      ASSERT_EQ(TrainEx(prob.ds, base, 1, overrides + p, kRepeats, prob.fids.data(), nullptr, nullptr, ref.h.data(), &z,
                        nullptr, spec_indices + p), 0) << FLC_GetLastError();
      for (int32_t i = 0; i < kRows; ++i) want_oof[i] += z[i];
      for (int k = 0; k < kRepeats * kFolds; ++k) {
        const std::vector<double> one = Predict(ref.h[k], prob.X);
        for (int32_t i = 0; i < kRows; ++i) want[k][i] += one[i];
      }
    }
    prob.SetLabel(prob.y);
    for (int32_t i = 0; i < kRows; ++i) EXPECT_NEAR(oof[static_cast<size_t>(i) * kFam + p], want_oof[i], 1e-9);
    for (int k = 0; k < kRepeats * kFolds; ++k) {
      const std::vector<double> have = Predict(got.h[p * kRepeats * kFolds + k], prob.X);
      for (int32_t i = 0; i < kRows; ++i) EXPECT_NEAR(have[i], want[k][i], 1e-9);
    }
    for (int r = 0; r < kRepeats; ++r) {
      EXPECT_EQ(calib[(p * kRepeats + r) * 2], 1.0);
      EXPECT_EQ(calib[(p * kRepeats + r) * 2 + 1], 0.0);
    }
  }
}

TEST(EnsembleTargetTransform, ClipExcessChecksItsThreshold) {
  const double y[2] = {3.0, -1e30};
  double out[2] = {0.0, 0.0};
  for (double bad : {0.0, -1.0, kInf, -kInf, kNaN, 1e-60}) {
    EXPECT_EQ(FLC_EnsembleTransformTarget("clip_excess", &bad, 1, nullptr, 0, nullptr), -1) << bad;
  }
  const double two[2] = {1.0, 2.0};
  EXPECT_EQ(FLC_EnsembleTransformTarget("clip_excess", two, 2, y, 2, out), -1);
  const double huge = 1e300;  // above every float32 label: nothing is clipped
  ASSERT_EQ(FLC_EnsembleTransformTarget("clip_excess", &huge, 1, y, 2, out), 0);
  EXPECT_EQ(out[0], y[0]);
  EXPECT_EQ(out[1], y[1]);

  Problem prob;
  const char* pair[1] = {"clip_excess"};
  const double one[2] = {1.0, kNaN};
  std::vector<double> oof;
  std::vector<uint8_t> fids(prob.fids);
  fids.back() = kFolds;  // in the last repeat
  Boosters many(kRepeats * kFolds);
  EXPECT_EQ(TrainEx(prob.ds, "objective=regression verbose=-1", 1, nullptr, kRepeats, fids.data(), pair, one,
                    many.h.data(), &oof, nullptr, nullptr), -1);
  EXPECT_EQ(TrainEx(prob.ds, "objective=regression verbose=-1", 1, nullptr, 1, nullptr, pair, one, many.h.data(), &oof,
                    nullptr, nullptr), -1);
  std::vector<float> negative(prob.w);
  negative[3] = -1.0f;
  std::vector<float> one_fold(prob.w);  // the models that hold out fold 0 would train on nothing
  for (int32_t i = 0; i < kRows; ++i) one_fold[i] = prob.fids[i] == 0 ? 1.0f : 0.0f;
  for (const std::vector<float>& w : {negative, one_fold}) {
    if (FLC_DatasetSetField(prob.ds, "weight", w.data(), kRows, C_API_DTYPE_FLOAT32) != 0) continue;
    EXPECT_EQ(TrainEx(prob.ds, "objective=regression verbose=-1", 1, nullptr, 1, prob.fids.data(), pair, one,
                      many.h.data(), &oof, nullptr, nullptr), -1);
  }
  ASSERT_EQ(FLC_DatasetSetField(prob.ds, "weight", prob.w.data(), kRows, C_API_DTYPE_FLOAT32), 0);
  for (const char* bad : {"objective=huber verbose=-1", "objective=regression linear_tree=true verbose=-1",
                          "objective=regression nesterov=true verbose=-1"}) {
    Boosters none(kFolds);
    EXPECT_EQ(TrainEx(prob.ds, bad, 1, nullptr, 1, prob.fids.data(), pair, one, none.h.data(), &oof, nullptr, nullptr),
              -1) << bad;
    EXPECT_EQ(prob.Label(), prob.y);
  }
}
