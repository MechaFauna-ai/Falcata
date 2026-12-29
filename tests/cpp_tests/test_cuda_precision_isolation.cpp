/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>
#include <Falcata/falcata_plan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../src/treelearner/cuda/cuda_best_split_finder.hpp"
#include "../../src/treelearner/cuda/cuda_histogram_constructor.hpp"

namespace {

bool HasCUDADevice() {
  int device_count = 0;
  const cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess || device_count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

Falcata::Dataset* MakeSyntheticDataset(int num_rows, int num_cols, std::vector<uint32_t>* hist_offsets) {
  std::vector<double> X(static_cast<size_t>(num_rows) * static_cast<size_t>(num_cols));
  std::vector<float> y(static_cast<size_t>(num_rows));
  for (int i = 0; i < num_rows; ++i) {
    for (int j = 0; j < num_cols; ++j) {
      const uint64_t v = (static_cast<uint64_t>(i + 1) * 1103515245ULL + static_cast<uint64_t>(j + 7) * 12345ULL);
      X[static_cast<size_t>(i) * static_cast<size_t>(num_cols) + static_cast<size_t>(j)] =
          static_cast<double>(static_cast<int>(v % 1000) - 500) / 100.0;
    }
    const double x0 = X[static_cast<size_t>(i) * static_cast<size_t>(num_cols)];
    const double x1 = X[static_cast<size_t>(i) * static_cast<size_t>(num_cols) + 1];
    const double x2 = X[static_cast<size_t>(i) * static_cast<size_t>(num_cols) + 2];
    y[static_cast<size_t>(i)] = static_cast<float>(x0 + x1 * x2);
  }
  DatasetHandle handle = nullptr;
  if (FLC_DatasetCreateFromMat(
          X.data(), C_API_DTYPE_FLOAT64, num_rows, num_cols, 1,
          "device_type=cuda verbose=-1", nullptr, &handle) != 0) {
    return nullptr;
  }
  if (FLC_DatasetSetField(handle, "label", y.data(), num_rows, C_API_DTYPE_FLOAT32) != 0) {
    FLC_DatasetFree(handle);
    return nullptr;
  }
  auto* dataset = static_cast<Falcata::Dataset*>(handle);
  if (hist_offsets != nullptr) {
    hist_offsets->assign(1, 0);
    for (int f = 0; f < dataset->num_features(); ++f) {
      const auto* mapper = dataset->FeatureBinMapper(f);
      hist_offsets->push_back(hist_offsets->back() + mapper->num_bin() - (mapper->GetMostFreqBin() == 0 ? 1 : 0));
    }
  }
  return dataset;
}

std::vector<double> PredictBooster(BoosterHandle booster, const std::vector<double>& X, int num_rows, int num_cols) {
  std::vector<double> out(static_cast<size_t>(num_rows), 0.0);
  int64_t out_len = 0;
  EXPECT_EQ(FLC_BoosterPredictForMat(
                booster, X.data(), C_API_DTYPE_FLOAT64, num_rows, num_cols, 1,
                C_API_PREDICT_NORMAL, 0, -1, "verbose=-1", &out_len, out.data()),
            0);
  EXPECT_EQ(out_len, num_rows);
  return out;
}

}  // namespace

// Issue #1536: Per-component precision flags on CUDAHistogramConstructor and CUDABestSplitFinder must be
// strictly instance-local so constructing or resetting one instance never mutates another alive instance,
// and ResetConfig round-trips (fp32 -> fp64 -> fp32, e.g. on failed reset rollback) restore fp32 histograms.
TEST(CUDAPrecisionIsolation, ComponentFlagsArePerInstance) {
  if (!HasCUDADevice()) {
    GTEST_SKIP() << "No CUDA device available.";
  }

  std::vector<uint32_t> offsets;
  Falcata::Dataset* dataset = MakeSyntheticDataset(400, 6, &offsets);
  ASSERT_NE(dataset, nullptr);
  {
    const std::vector<int8_t> used(static_cast<size_t>(dataset->num_features()), 1);
    std::unique_ptr<Falcata::TrainingShareStates> share_states(dataset->GetShareStates<false, 0>(
        nullptr, nullptr, used, false, /*force_col_wise=*/false, /*force_row_wise=*/true, 0,
        /*is_cuda_tree_learner=*/true));

    // Disable nonquant_hist_cost so float-atomic fp32 histograms genuinely engage on this small synthetic dataset.
    Falcata::Config cfg_fp64;
    cfg_fp64.Set({{"device_type", "cuda"}, {"cuda_precision", "fp64"},
                  {"cuda_plan", "auto,nonquant_hist_cost:off"}, {"verbose", "-1"}});
    Falcata::Config cfg_fp32;
    cfg_fp32.Set({{"device_type", "cuda"}, {"cuda_precision", "fp32"},
                  {"cuda_plan", "auto,nonquant_hist_cost:off"}, {"verbose", "-1"}});
    Falcata::FalcataPlan::ResolveFromConfig(cfg_fp32);

    Falcata::CUDAHistogramConstructor hist64(
        dataset, 31, 1, offsets, 20, 1e-3, 0, false, false, 4, 1.0, /*fp32_hist_requested=*/false);
    hist64.Init(dataset, share_states.get());
    Falcata::CUDABestSplitFinder finder64(hist64.cuda_hist(), dataset, offsets, false, &cfg_fp64);
    finder64.Init();

    EXPECT_FALSE(hist64.fp32_hist_requested());
    EXPECT_FALSE(hist64.hist_fp32());
    EXPECT_FALSE(finder64.fp32_gain_enabled());

    // Constructing fp32 components while fp64 components are alive must not mutate fp64 state.
    Falcata::CUDAHistogramConstructor hist32(
        dataset, 31, 1, offsets, 20, 1e-3, 0, false, false, 4, 1.0, /*fp32_hist_requested=*/true);
    hist32.Init(dataset, share_states.get());
    Falcata::CUDABestSplitFinder finder32(hist32.cuda_hist(), dataset, offsets, false, &cfg_fp32);
    finder32.Init();

    EXPECT_TRUE(hist32.fp32_hist_requested());
    EXPECT_TRUE(hist32.hist_fp32());
    EXPECT_TRUE(finder32.fp32_gain_enabled());
    EXPECT_FALSE(hist64.fp32_hist_requested());
    EXPECT_FALSE(hist64.hist_fp32());
    EXPECT_FALSE(finder64.fp32_gain_enabled());

    // Resetting fp32 -> fp64 on hist32/finder32 must take effect on them without affecting a fresh fp32 pair.
    Falcata::CUDAHistogramConstructor hist32_other(
        dataset, 31, 1, offsets, 20, 1e-3, 0, false, false, 4, 1.0, /*fp32_hist_requested=*/true);
    hist32_other.Init(dataset, share_states.get());
    Falcata::CUDABestSplitFinder finder32_other(hist32_other.cuda_hist(), dataset, offsets, false, &cfg_fp32);
    finder32_other.Init();

    hist32.ResetConfig(&cfg_fp64);
    finder32.ResetConfig(&cfg_fp64, hist32.cuda_hist());
    EXPECT_FALSE(hist32.fp32_hist_requested());
    EXPECT_FALSE(hist32.hist_fp32());
    EXPECT_FALSE(finder32.fp32_gain_enabled());
    EXPECT_TRUE(hist32_other.fp32_hist_requested());
    EXPECT_TRUE(hist32_other.hist_fp32());
    EXPECT_TRUE(finder32_other.fp32_gain_enabled());

    // Round-trip / rollback (fp32 -> fp64 -> fp32) must restore fp32 histograms on a constructor started in fp32.
    hist32.ResetConfig(&cfg_fp32);
    finder32.ResetConfig(&cfg_fp32, hist32.cuda_hist());
    EXPECT_TRUE(hist32.fp32_hist_requested());
    EXPECT_TRUE(hist32.hist_fp32());
    EXPECT_TRUE(finder32.fp32_gain_enabled());

    // Upgrading a constructor started in fp64 keeps double-precision histograms (test_a_reset_of_cuda_precision).
    hist64.ResetConfig(&cfg_fp32);
    EXPECT_FALSE(hist64.fp32_hist_requested());
    EXPECT_FALSE(hist64.hist_fp32());

    // ResetTrainingData on hist64 after fp32 components were created must keep fp64.
    hist64.ResetTrainingData(dataset, share_states.get());
    EXPECT_FALSE(hist64.fp32_hist_requested());
    EXPECT_FALSE(hist64.hist_fp32());
  }

  FLC_DatasetFree(dataset);
}

// Issue #1536: Constructing a CUDA booster with the opposite cuda_precision while another booster is mid-training
// must produce bit-identical predictions (0.0 max diff) in both directions (fp64<-fp32 and fp32<-fp64).
TEST(CUDAPrecisionIsolation, LiveBoosterUnaffectedByOtherPrecisionConstruction) {
  if (!HasCUDADevice()) {
    GTEST_SKIP() << "No CUDA device available.";
  }

  constexpr int kRows = 2000;
  constexpr int kCols = 10;
  std::vector<double> X(static_cast<size_t>(kRows) * static_cast<size_t>(kCols));
  std::vector<float> y(static_cast<size_t>(kRows));
  for (int i = 0; i < kRows; ++i) {
    for (int j = 0; j < kCols; ++j) {
      const uint64_t v = (static_cast<uint64_t>(i + 1) * 2654435761ULL) ^ (static_cast<uint64_t>(j + 3) * 2246822519ULL);
      X[static_cast<size_t>(i) * static_cast<size_t>(kCols) + static_cast<size_t>(j)] =
          static_cast<double>(static_cast<int>(v % 2001) - 1000) / 250.0;
    }
    const double x0 = X[static_cast<size_t>(i) * static_cast<size_t>(kCols)];
    const double x1 = X[static_cast<size_t>(i) * static_cast<size_t>(kCols) + 1];
    const double x2 = X[static_cast<size_t>(i) * static_cast<size_t>(kCols) + 2];
    y[static_cast<size_t>(i)] = static_cast<float>(x0 + x1 * x2);
  }

  auto make_dataset = [&](const std::string& params, DatasetHandle* out_ds) {
    DatasetHandle ds = nullptr;
    ASSERT_EQ(FLC_DatasetCreateFromMat(
                  X.data(), C_API_DTYPE_FLOAT64, kRows, kCols, 1, params.c_str(), nullptr, &ds),
              0);
    ASSERT_NE(ds, nullptr);
    ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kRows, C_API_DTYPE_FLOAT32), 0);
    *out_ds = ds;
  };

  auto run_booster = [&](const std::string& primary_prec, const std::string& perturb_prec, std::vector<double>* out) {
    const std::string primary_params =
        "device_type=cuda num_leaves=31 num_threads=2 verbose=-1 deterministic=true cuda_precision=" + primary_prec;
    DatasetHandle ds_a = nullptr;
    make_dataset(primary_params, &ds_a);
    ASSERT_NE(ds_a, nullptr);
    BoosterHandle bst_a = nullptr;
    ASSERT_EQ(FLC_BoosterCreate(ds_a, primary_params.c_str(), &bst_a), 0);
    ASSERT_NE(bst_a, nullptr);
    int finished = 0;
    ASSERT_EQ(FLC_BoosterUpdateOneIter(bst_a, &finished), 0);

    DatasetHandle ds_b = nullptr;
    BoosterHandle bst_b = nullptr;
    if (!perturb_prec.empty()) {
      const std::string perturb_params =
          "device_type=cuda num_leaves=31 num_threads=2 verbose=-1 cuda_precision=" + perturb_prec;
      make_dataset(perturb_params, &ds_b);
      ASSERT_NE(ds_b, nullptr);
      ASSERT_EQ(FLC_BoosterCreate(ds_b, perturb_params.c_str(), &bst_b), 0);
      ASSERT_NE(bst_b, nullptr);
    }

    for (int it = 0; it < 5; ++it) {
      ASSERT_EQ(FLC_BoosterUpdateOneIter(bst_a, &finished), 0);
    }
    *out = PredictBooster(bst_a, X, kRows, kCols);

    if (bst_b != nullptr) FLC_BoosterFree(bst_b);
    if (ds_b != nullptr) FLC_DatasetFree(ds_b);
    FLC_BoosterFree(bst_a);
    FLC_DatasetFree(ds_a);
  };

  for (const std::pair<std::string, std::string>& pair :
       std::vector<std::pair<std::string, std::string>>{{"fp64", "fp32"}, {"fp32", "fp64"}}) {
    std::vector<double> alone;
    std::vector<double> perturbed;
    run_booster(pair.first, "", &alone);
    run_booster(pair.first, pair.second, &perturbed);
    ASSERT_EQ(alone.size(), perturbed.size());
    double max_diff = 0.0;
    for (size_t i = 0; i < alone.size(); ++i) {
      ASSERT_TRUE(std::isfinite(alone[i]));
      ASSERT_TRUE(std::isfinite(perturbed[i]));
      max_diff = std::max(max_diff, std::abs(alone[i] - perturbed[i]));
    }
    EXPECT_EQ(max_diff, 0.0) << "primary=" << pair.first << " perturbed_by=" << pair.second;
  }
}
