/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string StripCudaPlanLines(const std::string& model_str) {
  std::istringstream in(model_str);
  std::ostringstream out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("[cuda_plan:", 0) == 0) {
      continue;
    }
    out << line << '\n';
  }
  return out.str();
}

struct TrainResult {
  std::string model_stripped;
  std::vector<double> preds;
};

TrainResult TrainAndPredict(const std::vector<float>& x,
                            const std::vector<float>& y,
                            int num_rows,
                            int num_cols,
                            const std::string& base_params,
                            const std::string& cuda_plan,
                            int num_rounds) {
  DatasetHandle dtrain = nullptr;
  const std::string ds_params = "verbosity=-1 device_type=cuda max_bin=255 enable_bundle=false";
  EXPECT_EQ(FLC_DatasetCreateFromMat(
      x.data(), C_API_DTYPE_FLOAT32, num_rows, num_cols, 1, ds_params.c_str(), nullptr, &dtrain), 0);
  EXPECT_EQ(FLC_DatasetSetField(dtrain, "label", y.data(), num_rows, C_API_DTYPE_FLOAT32), 0);

  const std::string params = base_params + " cuda_plan=" + cuda_plan;
  BoosterHandle booster = nullptr;
  EXPECT_EQ(FLC_BoosterCreate(dtrain, params.c_str(), &booster), 0);
  for (int r = 0; r < num_rounds; ++r) {
    int is_finished = 0;
    EXPECT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }

  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterSaveModelToString(booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, 0, &out_len, nullptr), 0);
  std::string model_buf(static_cast<size_t>(out_len), '\0');
  EXPECT_EQ(FLC_BoosterSaveModelToString(
      booster, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, out_len, &out_len, &model_buf[0]), 0);
  if (!model_buf.empty() && model_buf.back() == '\0') {
    model_buf.pop_back();
  }

  std::vector<double> preds(static_cast<size_t>(num_rows), 0.0);
  int64_t pred_len = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(
      booster, x.data(), C_API_DTYPE_FLOAT32, num_rows, num_cols, 1,
      C_API_PREDICT_NORMAL, 0, -1, "verbosity=-1", &pred_len, preds.data()), 0);
  EXPECT_EQ(pred_len, num_rows);

  EXPECT_EQ(FLC_BoosterFree(booster), 0);
  EXPECT_EQ(FLC_DatasetFree(dtrain), 0);
  return {StripCudaPlanLines(model_buf), std::move(preds)};
}

void MakeMixedDataset(int num_rows, int num_cols, int wide_stride,
                      std::vector<float>* x_out, std::vector<float>* y_out) {
  x_out->resize(static_cast<size_t>(num_rows) * num_cols);
  y_out->resize(static_cast<size_t>(num_rows));
  for (int r = 0; r < num_rows; ++r) {
    double target = 0.0;
    for (int c = 0; c < num_cols; ++c) {
      float v = 0.0f;
      if (c % wide_stride == 0) {
        // 8-bit column (~200 bins)
        v = static_cast<float>((r * 37 + c * 13) % 200) / 200.0f;
      } else {
        // 4-bit nibble-packed column (5 bins, matching Numerai-like mixed datasets)
        v = static_cast<float>((r * 7 + c * 11) % 5) * 0.25f;
      }
      (*x_out)[static_cast<size_t>(r) * num_cols + c] = v;
      if (c < 16) {
        target += (c % 2 == 0 ? 1.0 : -0.7) * static_cast<double>(v);
      }
    }
    (*y_out)[static_cast<size_t>(r)] = static_cast<float>(target);
  }
}

}  // namespace

// Mixed 4-bit nibble + 8-bit columns across multiple partitions with odd row count
// (523 = 8 full 64-row tiles + 11-row tail, causing misaligned partition-1 start):
// exercises CUDAFillCompactDataFromColsRunKernel on both tree 0 (LaunchCompactFill)
// and subsequent trees (PrefillNextCompactView).
TEST(CUDACompactFillFromCols, MixedNibbleAnd8BitRunKernelBitExact) {
  const int num_rows = 523;
  const int num_cols = 220;  // ~55 200-bin + ~165 5-bin -> ~11,800 bins -> >= 2 partitions
  std::vector<float> x, y;
  MakeMixedDataset(num_rows, num_cols, /*wide_stride=*/4, &x, &y);
  const std::string base =
      "objective=regression device_type=cuda deterministic=true quant_mode=fixedpoint "
      "num_leaves=15 max_depth=4 learning_rate=0.1 feature_fraction=0.35 "
      "min_data_in_leaf=5 max_bin=255 verbosity=-1 seed=17";
  const TrainResult off = TrainAndPredict(x, y, num_rows, num_cols, base, "colmajor_fill:off", 10);
  const TrainResult on = TrainAndPredict(x, y, num_rows, num_cols, base, "colmajor_fill:on", 10);
  EXPECT_EQ(on.model_stripped, off.model_stripped);
  EXPECT_EQ(on.preds, off.preds);
}

// Wide single partition (sampled width > 128) exercises the generic 32x8 tiled
// CUDAFillCompactDataFromColsKernel fallback with mixed 4-bit/8-bit columns.
TEST(CUDACompactFillFromCols, WidePartitionFallbackBitExact) {
  const int num_rows = 317;
  const int num_cols = 220;  // 11 200-bin + 209 5-bin -> ~3,245 bins -> 1 partition; 0.75 * 220 = 165 > 128
  std::vector<float> x, y;
  MakeMixedDataset(num_rows, num_cols, /*wide_stride=*/20, &x, &y);
  const std::string base =
      "objective=regression device_type=cuda deterministic=true quant_mode=fixedpoint "
      "num_leaves=15 max_depth=4 learning_rate=0.1 feature_fraction=0.75 "
      "min_data_in_leaf=5 max_bin=255 verbosity=-1 seed=23";
  const TrainResult off = TrainAndPredict(x, y, num_rows, num_cols, base, "colmajor_fill:off", 8);
  const TrainResult on = TrainAndPredict(x, y, num_rows, num_cols, base, "colmajor_fill:on", 8);
  EXPECT_EQ(on.model_stripped, off.model_stripped);
  EXPECT_EQ(on.preds, off.preds);
}

// Small odd row count (< 64, tail-only tile) + bagging + sub-tile misaligned writes.
TEST(CUDACompactFillFromCols, SmallOddRowsAndBaggingBitExact) {
  const int num_rows = 37;
  const int num_cols = 95;
  std::vector<float> x, y;
  MakeMixedDataset(num_rows, num_cols, /*wide_stride=*/5, &x, &y);
  const std::string base =
      "objective=regression device_type=cuda deterministic=true quant_mode=fixedpoint "
      "num_leaves=7 max_depth=3 learning_rate=0.1 feature_fraction=0.33 "
      "bagging_fraction=0.75 bagging_freq=1 min_data_in_leaf=2 max_bin=255 verbosity=-1 seed=31";
  const TrainResult off = TrainAndPredict(x, y, num_rows, num_cols, base, "colmajor_fill:off", 8);
  const TrainResult on = TrainAndPredict(x, y, num_rows, num_cols, base, "colmajor_fill:on", 8);
  EXPECT_EQ(on.model_stripped, off.model_stripped);
  EXPECT_EQ(on.preds, off.preds);
}
