/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

struct ScopedDataset {
  DatasetHandle handle = nullptr;
  ~ScopedDataset() {
    if (handle != nullptr) {
      FLC_DatasetFree(handle);
    }
  }
};

struct ScopedBooster {
  BoosterHandle handle = nullptr;
  ~ScopedBooster() {
    if (handle != nullptr) {
      FLC_BoosterFree(handle);
    }
  }
};

void MakeCountDataset(int32_t nrow, int32_t ncol, std::vector<double>* x_out, std::vector<float>* y_out) {
  x_out->resize(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  y_out->resize(static_cast<size_t>(nrow));
  uint64_t state = 0x123456789abcdef0ULL;
  auto next_uniform = [&]() -> double {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return static_cast<double>((state * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
  };
  for (int32_t i = 0; i < nrow; ++i) {
    for (int32_t j = 0; j < ncol; ++j) {
      (*x_out)[static_cast<size_t>(i) * ncol + j] = (next_uniform() - 0.5) * 4.0;
    }
    const double x0 = (*x_out)[static_cast<size_t>(i) * ncol];
    (*y_out)[static_cast<size_t>(i)] = static_cast<float>(std::floor(2.0 * std::exp(0.5 * x0)));
  }
}

void MakeOrdinalDataset(int32_t nrow, int32_t ncol, std::vector<double>* x_out, std::vector<float>* y_out) {
  x_out->resize(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  y_out->resize(static_cast<size_t>(nrow));
  uint64_t state = 0xfeedfacecafebeefULL;
  auto next_uniform = [&]() -> double {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return static_cast<double>((state * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
  };
  for (int32_t i = 0; i < nrow; ++i) {
    for (int32_t j = 0; j < ncol; ++j) {
      (*x_out)[static_cast<size_t>(i) * ncol + j] = (next_uniform() - 0.5) * 4.0;
    }
    (*y_out)[static_cast<size_t>(i)] = static_cast<float>((*x_out)[static_cast<size_t>(i) * ncol]);
  }
}

std::vector<double> TrainAndPredictRaw(const std::vector<double>& x, int32_t nrow, int32_t ncol,
                                       const std::vector<float>& y, const std::string& init_params,
                                       const std::string& reset_params, int num_rounds, int* out_num_class = nullptr) {
  ScopedDataset ds;
  EXPECT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, init_params.c_str(), nullptr,
                                     &ds.handle),
            0)
      << FLC_GetLastError();
  EXPECT_EQ(FLC_DatasetSetField(ds.handle, "label", y.data(), nrow, C_API_DTYPE_FLOAT32), 0) << FLC_GetLastError();

  ScopedBooster bst;
  EXPECT_EQ(FLC_BoosterCreate(ds.handle, init_params.c_str(), &bst.handle), 0) << FLC_GetLastError();
  if (!reset_params.empty()) {
    EXPECT_EQ(FLC_BoosterResetParameter(bst.handle, reset_params.c_str()), 0) << FLC_GetLastError();
  }
  int is_finished = 0;
  for (int it = 0; it < num_rounds; ++it) {
    EXPECT_EQ(FLC_BoosterUpdateOneIter(bst.handle, &is_finished), 0) << FLC_GetLastError();
  }
  int num_class = 0;
  EXPECT_EQ(FLC_BoosterGetNumClasses(bst.handle, &num_class), 0) << FLC_GetLastError();
  if (out_num_class != nullptr) {
    *out_num_class = num_class;
  }
  std::vector<double> preds(static_cast<size_t>(nrow) * static_cast<size_t>(num_class), 0.0);
  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(bst.handle, x.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                     C_API_PREDICT_RAW_SCORE, 0, -1, "", &out_len, preds.data()),
            0)
      << FLC_GetLastError();
  EXPECT_EQ(out_len, static_cast<int64_t>(preds.size()));
  return preds;
}

void RunNegBinResetTests(const char* device_type) {
  constexpr int32_t kN = 400;
  constexpr int32_t kP = 3;
  std::vector<double> x;
  std::vector<float> y;
  MakeCountDataset(kN, kP, &x, &y);

  std::string base = std::string("objective=negative_binomial verbosity=-1 num_threads=2 device_type=") + device_type;
  if (std::string(device_type) == "cuda") {
    base += " cuda_plan=auto,nonquant_deterministic:on";
  }

  const auto pred_default = TrainAndPredictRaw(x, kN, kP, y, base, "", 5);
  const auto pred_r4_start = TrainAndPredictRaw(x, kN, kP, y, base + " negbin_dispersion=4.0", "", 5);
  const auto pred_r4_reset = TrainAndPredictRaw(x, kN, kP, y, base, "negbin_dispersion=4.0", 5);
  EXPECT_EQ(pred_r4_reset, pred_r4_start);
  EXPECT_NE(pred_r4_reset, pred_default);

  const auto pred_est_start = TrainAndPredictRaw(x, kN, kP, y, base + " negbin_estimate_dispersion=true", "", 5);
  const auto pred_est_reset = TrainAndPredictRaw(x, kN, kP, y, base, "negbin_estimate_dispersion=true", 5);
  EXPECT_EQ(pred_est_reset, pred_est_start);
  EXPECT_NE(pred_est_reset, pred_default);
}

void RunOrdinalResetTests(const char* device_type) {
  constexpr int32_t kN = 400;
  constexpr int32_t kP = 3;
  std::vector<double> x;
  std::vector<float> y;
  MakeOrdinalDataset(kN, kP, &x, &y);

  std::string base = std::string("objective=ordinal_cdf verbosity=-1 num_threads=2 device_type=") + device_type;
  if (std::string(device_type) == "cuda") {
    base += " cuda_plan=auto,nonquant_deterministic:on";
  }

  int nc_default = 0;
  int nc_start = 0;
  int nc_reset = 0;
  const auto pred_default = TrainAndPredictRaw(x, kN, kP, y, base, "", 5, &nc_default);
  const auto pred_start = TrainAndPredictRaw(x, kN, kP, y, base + " ordinal_num_thresholds=4", "", 5, &nc_start);
  const auto pred_reset = TrainAndPredictRaw(x, kN, kP, y, base, "ordinal_num_thresholds=4", 5, &nc_reset);
  EXPECT_EQ(nc_reset, nc_start);
  EXPECT_NE(nc_reset, nc_default);
  EXPECT_EQ(pred_reset, pred_start);
  EXPECT_NE(pred_reset.size(), pred_default.size());

  // With valid dataset attached before reset_parameter, and rejection after training starts.
  ScopedDataset dtrain;
  ScopedDataset dvalid;
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, base.c_str(), nullptr, &dtrain.handle),
            0);
  ASSERT_EQ(FLC_DatasetSetField(dtrain.handle, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);
  ASSERT_EQ(FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT64, kN, kP, 1, base.c_str(), dtrain.handle,
                                     &dvalid.handle),
            0);
  ASSERT_EQ(FLC_DatasetSetField(dvalid.handle, "label", y.data(), kN, C_API_DTYPE_FLOAT32), 0);

  ScopedBooster bst;
  ASSERT_EQ(FLC_BoosterCreate(dtrain.handle, base.c_str(), &bst.handle), 0);
  ASSERT_EQ(FLC_BoosterAddValidData(bst.handle, dvalid.handle), 0);

  // Create a FastConfig before resetting ordinal_num_thresholds; after the rebuild replaces boosting_,
  // predicting through the stale FastConfig must fail cleanly instead of dereferencing freed memory.
  FastConfigHandle fast_cfg = nullptr;
  ASSERT_EQ(FLC_BoosterPredictForMatSingleRowFastInit(bst.handle, C_API_PREDICT_RAW_SCORE, 0, -1, C_API_DTYPE_FLOAT64,
                                                     kP, "", &fast_cfg),
            0)
      << FLC_GetLastError();

  ASSERT_EQ(FLC_BoosterResetParameter(bst.handle, "ordinal_num_thresholds=4"), 0) << FLC_GetLastError();

  std::vector<double> fast_out(static_cast<size_t>(nc_default), 0.0);
  int64_t fast_len = 0;
  EXPECT_NE(FLC_BoosterPredictForMatSingleRowFast(fast_cfg, x.data(), &fast_len, fast_out.data()), 0);
  ASSERT_EQ(FLC_FastConfigFree(fast_cfg), 0);

  int num_class_after_reset = 0;
  ASSERT_EQ(FLC_BoosterGetNumClasses(bst.handle, &num_class_after_reset), 0);
  EXPECT_EQ(num_class_after_reset, nc_start);

  int is_finished = 0;
  ASSERT_EQ(FLC_BoosterUpdateOneIter(bst.handle, &is_finished), 0) << FLC_GetLastError();
  double eval_val = 0.0;
  int eval_len = 0;
  ASSERT_EQ(FLC_BoosterGetEval(bst.handle, 1, &eval_len, &eval_val), 0) << FLC_GetLastError();
  EXPECT_EQ(eval_len, 1);
  EXPECT_TRUE(std::isfinite(eval_val));

  // Changing ordinal_num_thresholds after training has started must fail and preserve booster state.
  EXPECT_NE(FLC_BoosterResetParameter(bst.handle, "ordinal_num_thresholds=6"), 0);
  ASSERT_EQ(FLC_BoosterGetNumClasses(bst.handle, &num_class_after_reset), 0);
  EXPECT_EQ(num_class_after_reset, nc_start);
  ASSERT_EQ(FLC_BoosterUpdateOneIter(bst.handle, &is_finished), 0) << FLC_GetLastError();
}

TEST(ResetParameterObjectives, NegBinAndOrdinalCPU) {
  RunNegBinResetTests("cpu");
  RunOrdinalResetTests("cpu");
}

#ifdef USE_CUDA
TEST(ResetParameterObjectives, NegBinAndOrdinalCUDA) {
  RunNegBinResetTests("cuda");
  RunOrdinalResetTests("cuda");
}
#endif  // USE_CUDA

}  // namespace
