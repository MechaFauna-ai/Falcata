/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

struct ScopedDataset {
  DatasetHandle handle = nullptr;
  ~ScopedDataset() {
    if (handle != nullptr) {
      EXPECT_EQ(FLC_DatasetFree(handle), 0);
    }
  }
};

struct ScopedBooster {
  BoosterHandle handle = nullptr;
  ~ScopedBooster() {
    if (handle != nullptr) {
      EXPECT_EQ(FLC_BoosterFree(handle), 0);
    }
  }
};

void TrainRFAfterOptionalLabelChange(
    const std::vector<float>& X, int nrow, int ncol,
    const std::vector<float>& initial_labels,
    const std::vector<float>* new_labels,
    const std::string& params,
    std::vector<double>* out_preds) {
  ASSERT_NE(out_preds, nullptr);
  ScopedDataset ds;
  ASSERT_EQ(FLC_DatasetCreateFromMat(
                X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                "verbosity=-1", nullptr, &ds.handle),
            0)
      << FLC_GetLastError();
  ASSERT_NE(ds.handle, nullptr);
  ASSERT_EQ(FLC_DatasetSetField(ds.handle, "label", initial_labels.data(), nrow, C_API_DTYPE_FLOAT32), 0)
      << FLC_GetLastError();

  ScopedBooster booster;
  ASSERT_EQ(FLC_BoosterCreate(ds.handle, params.c_str(), &booster.handle), 0) << FLC_GetLastError();
  ASSERT_NE(booster.handle, nullptr);

  for (int i = 0; i < 6; ++i) {
    if (i == 3 && new_labels != nullptr) {
      ASSERT_EQ(FLC_DatasetSetField(ds.handle, "label", new_labels->data(), nrow, C_API_DTYPE_FLOAT32), 0)
          << FLC_GetLastError();
    }
    int is_finished = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster.handle, &is_finished), 0) << FLC_GetLastError();
  }

  int num_class = 1;
  ASSERT_EQ(FLC_BoosterGetNumClasses(booster.handle, &num_class), 0) << FLC_GetLastError();
  out_preds->assign(static_cast<size_t>(nrow) * static_cast<size_t>(num_class), 0.0);
  int64_t out_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(
                booster.handle, X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                C_API_PREDICT_NORMAL, 3, -1, "verbosity=-1", &out_len, out_preds->data()),
            0)
      << FLC_GetLastError();
  ASSERT_EQ(out_len, static_cast<int64_t>(out_preds->size()));
}

void BuildSyntheticData(int nrow, int ncol, std::vector<float>* X, std::vector<float>* z) {
  std::mt19937 rng(0);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  X->resize(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  z->resize(static_cast<size_t>(nrow));
  for (int i = 0; i < nrow; ++i) {
    for (int j = 0; j < ncol; ++j) {
      (*X)[static_cast<size_t>(i) * static_cast<size_t>(ncol) + static_cast<size_t>(j)] = norm(rng);
    }
    const float x0 = (*X)[static_cast<size_t>(i) * static_cast<size_t>(ncol) + 0];
    const float x1 = (*X)[static_cast<size_t>(i) * static_cast<size_t>(ncol) + 1];
    const float x2 = (*X)[static_cast<size_t>(i) * static_cast<size_t>(ncol) + 2];
    (*z)[static_cast<size_t>(i)] = x0 + x1 * x2;
  }
}

}  // namespace

// Regression test for #1431: CUDACountHistCache (cuda_plan key forest_count_hist) must be invalidated when Dataset
// labels or weights change mid-training on the same Dataset, otherwise later RF trees reuse stale gradient codes.
TEST(CUDARFCountHistInvalidation, BinarySetLabelMatchesFreshForest) {
  constexpr int kRows = 3000;
  constexpr int kCols = 6;
  std::vector<float> X, z;
  BuildSyntheticData(kRows, kCols, &X, &z);
  std::vector<float> y(kRows), y_flipped(kRows);
  for (int i = 0; i < kRows; ++i) {
    y[i] = (z[i] > 0.8f) ? 1.0f : 0.0f;
    y_flipped[i] = 1.0f - y[i];
  }

  for (const std::string& extra : {
           std::string(" cuda_plan=auto,nonquant_deterministic:on"),
           std::string(" cuda_plan=auto,nonquant_deterministic:on max_depth=6 num_leaves=63"),
           std::string(" cuda_plan=auto,nonquant_deterministic:on num_leaves=255"),
           std::string(" cuda_plan=auto,nonquant_deterministic:on,forest_group:4"),
           std::string(" cuda_plan=auto deterministic=true quant_mode=none"),
       }) {
    const std::string params =
        "objective=binary boosting=rf bagging_freq=1 bagging_fraction=0.7 "
        "device_type=cuda seed=1 verbosity=-1" +
        extra;
    std::vector<double> got, expected;
    ASSERT_NO_FATAL_FAILURE(TrainRFAfterOptionalLabelChange(X, kRows, kCols, y, &y_flipped, params, &got));
    ASSERT_NO_FATAL_FAILURE(TrainRFAfterOptionalLabelChange(X, kRows, kCols, y_flipped, nullptr, params, &expected));
    ASSERT_EQ(got.size(), expected.size());
    for (size_t i = 0; i < got.size(); ++i) {
      EXPECT_DOUBLE_EQ(got[i], expected[i]) << "extra=" << extra << " row=" << i;
    }
  }

  // Default plan (cuda_plan=auto): matches the exact #1431 reproducer (accuracy ~0.947 vs stale ~0.164).
  const std::string auto_params =
      "objective=binary boosting=rf bagging_freq=1 bagging_fraction=0.7 "
      "device_type=cuda cuda_plan=auto seed=1 verbosity=-1";
  std::vector<double> got_auto, exp_auto;
  ASSERT_NO_FATAL_FAILURE(TrainRFAfterOptionalLabelChange(X, kRows, kCols, y, &y_flipped, auto_params, &got_auto));
  ASSERT_NO_FATAL_FAILURE(TrainRFAfterOptionalLabelChange(X, kRows, kCols, y_flipped, nullptr, auto_params, &exp_auto));
  ASSERT_EQ(got_auto.size(), exp_auto.size());
  int correct = 0;
  for (int i = 0; i < kRows; ++i) {
    EXPECT_NEAR(got_auto[i], exp_auto[i], 1e-4) << "auto row=" << i;
    if ((got_auto[i] > 0.5) == (y_flipped[i] > 0.5f)) {
      ++correct;
    }
  }
  EXPECT_GT(static_cast<double>(correct) / kRows, 0.90);
}

TEST(CUDARFCountHistInvalidation, MulticlassAndTwoValueRegressionSetLabelMatchFreshForest) {
  constexpr int kRows = 3000;
  constexpr int kCols = 6;
  std::vector<float> X, z;
  BuildSyntheticData(kRows, kCols, &X, &z);

  // Multiclass (3 classes, rotated after 3 trees)
  std::vector<float> y_mc(kRows), y_mc_rot(kRows);
  for (int i = 0; i < kRows; ++i) {
    const int cls = (z[i] < -0.5f) ? 0 : (z[i] < 0.5f ? 1 : 2);
    y_mc[i] = static_cast<float>(cls);
    y_mc_rot[i] = static_cast<float>((cls + 1) % 3);
  }
  const std::string mc_params =
      "objective=multiclass num_class=3 boosting=rf bagging_freq=1 bagging_fraction=0.7 "
      "device_type=cuda cuda_plan=auto,nonquant_deterministic:on seed=1 verbosity=-1";
  std::vector<double> got_mc, exp_mc;
  ASSERT_NO_FATAL_FAILURE(TrainRFAfterOptionalLabelChange(X, kRows, kCols, y_mc, &y_mc_rot, mc_params, &got_mc));
  ASSERT_NO_FATAL_FAILURE(TrainRFAfterOptionalLabelChange(X, kRows, kCols, y_mc_rot, nullptr, mc_params, &exp_mc));
  ASSERT_EQ(got_mc.size(), exp_mc.size());
  for (size_t i = 0; i < got_mc.size(); ++i) {
    EXPECT_DOUBLE_EQ(got_mc[i], exp_mc[i]) << "mc idx=" << i;
  }

  // Two-value regression (flipped after 3 trees)
  std::vector<float> y_reg(kRows), y_reg_flip(kRows);
  for (int i = 0; i < kRows; ++i) {
    y_reg[i] = (z[i] > 0.8f) ? 1.0f : 0.0f;
    y_reg_flip[i] = 1.0f - y_reg[i];
  }
  const std::string reg_params =
      "objective=regression boosting=rf bagging_freq=1 bagging_fraction=0.7 "
      "device_type=cuda cuda_plan=auto,nonquant_deterministic:on seed=1 verbosity=-1";
  std::vector<double> got_reg, exp_reg;
  ASSERT_NO_FATAL_FAILURE(TrainRFAfterOptionalLabelChange(X, kRows, kCols, y_reg, &y_reg_flip, reg_params, &got_reg));
  ASSERT_NO_FATAL_FAILURE(TrainRFAfterOptionalLabelChange(X, kRows, kCols, y_reg_flip, nullptr, reg_params, &exp_reg));
  ASSERT_EQ(got_reg.size(), exp_reg.size());
  for (size_t i = 0; i < got_reg.size(); ++i) {
    EXPECT_DOUBLE_EQ(got_reg[i], exp_reg[i]) << "reg idx=" << i;
  }
}

TEST(CUDARFCountHistInvalidation, WeightAddAndClearWithLabelChangeMatchesFreshForest) {
  constexpr int kRows = 2000;
  constexpr int kCols = 6;
  std::vector<float> X, z;
  BuildSyntheticData(kRows, kCols, &X, &z);
  std::vector<float> y(kRows), y_flip(kRows), w(kRows);
  for (int i = 0; i < kRows; ++i) {
    y[i] = (z[i] > 0.5f) ? 1.0f : 0.0f;
    y_flip[i] = 1.0f - y[i];
    w[i] = 0.5f + static_cast<float>(i % 4) * 0.5f;
  }

  const std::string params =
      "objective=binary boosting=rf bagging_freq=1 bagging_fraction=0.7 "
      "device_type=cuda cuda_plan=auto,nonquant_deterministic:on seed=7 verbosity=-1";

  ScopedDataset ds;
  ASSERT_EQ(FLC_DatasetCreateFromMat(
                X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, "verbosity=-1", nullptr, &ds.handle),
            0);
  ASSERT_EQ(FLC_DatasetSetField(ds.handle, "label", y.data(), kRows, C_API_DTYPE_FLOAT32), 0);
  ScopedBooster booster;
  ASSERT_EQ(FLC_BoosterCreate(ds.handle, params.c_str(), &booster.handle), 0);

  for (int i = 0; i < 6; ++i) {
    if (i == 2) {
      ASSERT_EQ(FLC_DatasetSetField(ds.handle, "weight", w.data(), kRows, C_API_DTYPE_FLOAT32), 0);
    } else if (i == 4) {
      ASSERT_EQ(FLC_DatasetSetField(ds.handle, "weight", nullptr, 0, C_API_DTYPE_FLOAT32), 0);
      ASSERT_EQ(FLC_DatasetSetField(ds.handle, "label", y_flip.data(), kRows, C_API_DTYPE_FLOAT32), 0);
    }
    int is_finished = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster.handle, &is_finished), 0);
  }

  std::vector<double> got(kRows, 0.0);
  int64_t out_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(
                booster.handle, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                C_API_PREDICT_NORMAL, 4, -1, "verbosity=-1", &out_len, got.data()),
            0);

  // Reference booster: unweighted y_flip from start, evaluate trees 4..5
  ScopedDataset ds_ref;
  ASSERT_EQ(FLC_DatasetCreateFromMat(
                X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, "verbosity=-1", nullptr, &ds_ref.handle),
            0);
  ASSERT_EQ(FLC_DatasetSetField(ds_ref.handle, "label", y_flip.data(), kRows, C_API_DTYPE_FLOAT32), 0);
  ScopedBooster ref;
  ASSERT_EQ(FLC_BoosterCreate(ds_ref.handle, params.c_str(), &ref.handle), 0);
  for (int i = 0; i < 6; ++i) {
    int is_finished = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(ref.handle, &is_finished), 0);
  }
  std::vector<double> expected(kRows, 0.0);
  ASSERT_EQ(FLC_BoosterPredictForMat(
                ref.handle, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                C_API_PREDICT_NORMAL, 4, -1, "verbosity=-1", &out_len, expected.data()),
            0);

  for (int i = 0; i < kRows; ++i) {
    EXPECT_DOUBLE_EQ(got[i], expected[i]) << "row=" << i;
  }
}
