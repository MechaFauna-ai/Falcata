/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "../../src/boosting/predict_device_router.hpp"
#include "../../src/compressor/auto_compressor.hpp"

namespace {

TEST(PredictHostFamily, ReadsSysfsWithoutCUDA) {
  std::istringstream thor("Tegra\n");
  std::istringstream older("Tegra");
  std::istringstream arm_server("Grace\n");
  std::istringstream missing;
  missing.setstate(std::ios::failbit);
  std::istringstream partial("TegraX");
  EXPECT_TRUE(Falcata::IsTegraFamily(thor));
  EXPECT_TRUE(Falcata::IsTegraFamily(older));
  EXPECT_FALSE(Falcata::IsTegraFamily(arm_server));
  EXPECT_FALSE(Falcata::IsTegraFamily(missing));
  EXPECT_FALSE(Falcata::IsTegraFamily(partial));
}

TEST(PredictHostFamily, LoadedTrackerDeviceMapping) {
  Falcata::CudaPredictorLoadedTracker tracker;
  EXPECT_FALSE(tracker.IsLoaded(-1));
  EXPECT_FALSE(tracker.IsLoaded(0));
  EXPECT_FALSE(tracker.IsLoaded(1));

  // Training on non-default device 1 marks device 1 only, not default device (-1) or 0.
  tracker.MarkLoaded(1, /*active_device_id=*/0);
  EXPECT_TRUE(tracker.IsLoaded(1));
  EXPECT_FALSE(tracker.IsLoaded(0));
  EXPECT_FALSE(tracker.IsLoaded(-1));

  // Negative device ID is ignored by MarkLoadedIfTegra.
  tracker.MarkLoadedIfTegra(-1);
  EXPECT_FALSE(tracker.IsLoaded(-1));

  // Training on device 0 warms both device 0 and default (-1).
  tracker.MarkLoaded(0, /*active_device_id=*/0);
  EXPECT_TRUE(tracker.IsLoaded(0));
  EXPECT_TRUE(tracker.IsLoaded(-1));

  // Separate tracker: default raw_device_id (-1) with active_device_id 2 warms both -1 and 2.
  Falcata::CudaPredictorLoadedTracker tracker2;
  tracker2.MarkLoaded(-1, /*active_device_id=*/2);
  EXPECT_TRUE(tracker2.IsLoaded(-1));
  EXPECT_TRUE(tracker2.IsLoaded(2));
  EXPECT_FALSE(tracker2.IsLoaded(0));

  // MarkLoadedIfTegra warms device 0 and default (-1) iff HostIsTegra() is true.
  Falcata::CudaPredictorLoadedTracker tracker3;
  tracker3.MarkLoadedIfTegra(0);
  EXPECT_EQ(tracker3.IsLoaded(0), Falcata::HostIsTegra());
  EXPECT_EQ(tracker3.IsLoaded(-1), Falcata::HostIsTegra());
  tracker3.MarkLoadedIfTegra(1);
  EXPECT_EQ(tracker3.IsLoaded(1), Falcata::HostIsTegra());
}

TEST(PredictHostFamily, DetectsPerSocProfileWithoutCUDA) {
  using Falcata::HostPredictProfile;
  auto detect = [](const std::string& fam, const std::string& soc, const std::string& mach) {
    std::istringstream f(fam);
    std::istringstream s(soc);
    std::istringstream m(mach);
    return Falcata::DetectHostPredictProfile(f, s, m);
  };

  // Jetson AGX Thor via soc_id alone (decimal, hex, surrounding whitespace)
  EXPECT_EQ(detect("Tegra\n", "38\n", ""), HostPredictProfile::kTegraThor);
  EXPECT_EQ(detect("Tegra\n", " \t38 \r\n", ""), HostPredictProfile::kTegraThor);
  EXPECT_EQ(detect("Tegra\n", "0x26\n", ""), HostPredictProfile::kTegraThor);
  EXPECT_EQ(detect("Tegra\n", "0X26\n", ""), HostPredictProfile::kTegraThor);
  EXPECT_EQ(detect("Tegra\n", "38\n", "NVIDIA Jetson AGX Thor Developer Kit\n"), HostPredictProfile::kTegraThor);

  // Machine fallback when soc_id is missing/empty (word-boundary case-insensitive)
  EXPECT_EQ(detect("Tegra\n", "", "NVIDIA Jetson AGX Thor Developer Kit\n"), HostPredictProfile::kTegraThor);
  EXPECT_EQ(detect("Tegra\n", "", "nvidia,tegra264\n"), HostPredictProfile::kTegraThor);
  EXPECT_EQ(detect("Tegra\n", "", "jetson-agx-thor\n"), HostPredictProfile::kTegraThor);
  EXPECT_EQ(detect("Tegra\n", "", "Tegra264\n"), HostPredictProfile::kTegraThor);

  // False-positive protection on machine substrings and malformed/near-miss soc_id tokens
  EXPECT_EQ(detect("Tegra\n", "", "Author\n"), HostPredictProfile::kTegraOther);
  EXPECT_EQ(detect("Tegra\n", "", "Thorough\n"), HostPredictProfile::kTegraOther);
  EXPECT_EQ(detect("Tegra\n", "", "Thornton\n"), HostPredictProfile::kTegraOther);
  EXPECT_EQ(detect("Tegra\n", "", "Tegra2640\n"), HostPredictProfile::kTegraOther);
  EXPECT_EQ(detect("Tegra\n", "380\n", ""), HostPredictProfile::kTegraOther);
  EXPECT_EQ(detect("Tegra\n", "138\n", ""), HostPredictProfile::kTegraOther);
  EXPECT_EQ(detect("Tegra\n", "38 garbage\n", ""), HostPredictProfile::kTegraOther);

  // Authoritative soc_id precedence: known older Tegra soc_id overrides machine string.
  EXPECT_EQ(detect("Tegra\n", "35\n", "NVIDIA Jetson AGX Thor\n"), HostPredictProfile::kTegraOther);
  EXPECT_EQ(detect("Tegra\n", "35\n", "NVIDIA Jetson AGX Orin Developer Kit\n"), HostPredictProfile::kTegraOther);
  EXPECT_EQ(detect("Tegra\n", "25\n", "NVIDIA Jetson AGX Xavier\n"), HostPredictProfile::kTegraOther);
  EXPECT_EQ(detect("Tegra\n", "24\n", "NVIDIA Jetson TX2\n"), HostPredictProfile::kTegraOther);
  EXPECT_EQ(detect("Tegra\n", "", ""), HostPredictProfile::kTegraOther);

  // Failed/unopened streams must behave identically to empty streams, and failed soc_id falls back to machine.
  {
    std::istringstream fam("Tegra\n");
    std::istringstream bad_soc;
    bad_soc.setstate(std::ios::failbit);
    std::istringstream bad_mach;
    bad_mach.setstate(std::ios::failbit);
    EXPECT_EQ(Falcata::DetectHostPredictProfile(fam, bad_soc, bad_mach), HostPredictProfile::kTegraOther);

    std::istringstream fam2("Tegra\n");
    std::istringstream bad_soc2;
    bad_soc2.setstate(std::ios::failbit);
    std::istringstream good_mach("NVIDIA Jetson\nAGX Thor\n");
    EXPECT_EQ(Falcata::DetectHostPredictProfile(fam2, bad_soc2, good_mach), HostPredictProfile::kTegraThor);
  }

  // Non-Tegra hosts must never match Tegra even if soc_id or machine happens to match.
  EXPECT_EQ(detect("Grace\n", "38\n", "NVIDIA Jetson AGX Thor\n"), HostPredictProfile::kDefault);
  EXPECT_EQ(detect("", "38\n", "Thor\n"), HostPredictProfile::kDefault);
  EXPECT_EQ(detect("TegraX\n", "38\n", "Thor\n"), HostPredictProfile::kDefault);

  // Cost params dispatch pins all 10 Thor constants and preserves Tegra/ForProfile parity.
  const double expected_thor[10] = {8e-9, 0.5e-9, 0.2, 10e-6, 0.0003, 50e9, 1e10, 1.3,
                                    static_cast<double>(256 << 20), 0.1};
  double arr_def[10] = {}, arr_thor[10] = {}, arr_tegra[10] = {}, arr_other[10] = {};
  Falcata::AutoCudaCostParams::ForProfile(HostPredictProfile::kDefault).ToArray(arr_def);
  Falcata::AutoCudaCostParams::ForProfile(HostPredictProfile::kTegraThor).ToArray(arr_thor);
  Falcata::AutoCudaCostParams::Tegra().ToArray(arr_tegra);
  Falcata::AutoCudaCostParams::ForProfile(HostPredictProfile::kTegraOther).ToArray(arr_other);
  EXPECT_DOUBLE_EQ(arr_def[2], 0.07);
  for (int i = 0; i < 10; ++i) {
    EXPECT_DOUBLE_EQ(arr_thor[i], expected_thor[i]) << "i=" << i;
    EXPECT_DOUBLE_EQ(arr_tegra[i], expected_thor[i]) << "i=" << i;
    EXPECT_DOUBLE_EQ(arr_other[i], expected_thor[i]) << "i=" << i;
  }
}

BoosterHandle TrainSmallRegressionBooster(int32_t nrow, int32_t ncol, int n_rounds) {
  std::vector<float> X(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  std::vector<float> y(static_cast<size_t>(nrow));
  for (int32_t i = 0; i < nrow; ++i) {
    for (int32_t j = 0; j < ncol; ++j) {
      X[static_cast<size_t>(i) * ncol + j] = static_cast<float>(((i * 37 + j * 13) % 101) - 50) * 0.05f;
    }
    y[static_cast<size_t>(i)] = X[static_cast<size_t>(i) * ncol] - 0.5f * X[static_cast<size_t>(i) * ncol + 1];
  }

  DatasetHandle ds = nullptr;
  EXPECT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1, "verbose=-1", nullptr, &ds), 0);
  EXPECT_EQ(FLC_DatasetSetField(ds, "label", y.data(), nrow, C_API_DTYPE_FLOAT32), 0);

  BoosterHandle booster = nullptr;
  EXPECT_EQ(FLC_BoosterCreate(ds, "objective=regression num_leaves=15 learning_rate=0.1 verbose=-1 num_threads=2",
                              &booster),
            0);
  int is_finished = 0;
  for (int r = 0; r < n_rounds; ++r) {
    EXPECT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }
  EXPECT_EQ(FLC_DatasetFree(ds), 0);
  return booster;
}

std::vector<double> DefaultCostOverrides() {
  return {
      11e-9,                              // cpu_s_per_split
      3e-9,                               // cpu_s_per_value
      0.07,                               // gpu_load_s
      10e-6,                              // gpu_pack_s_per_tree
      0.003,                              // gpu_call_s
      10e9,                               // gpu_copy_bytes_per_s
      1e11,                               // gpu_splits_per_s
      1.3,                                // margin
      static_cast<double>(256 << 20),     // max_buffer_bytes
      0.1,                                // max_free_fraction
  };
}

}  // namespace

TEST(PredictAutoRoute, LazyStagesAndDiagnostics) {
  BoosterHandle booster = TrainSmallRegressionBooster(500, 6, 8);
  ASSERT_NE(booster, nullptr);

  int use_cuda = -1;
  double diag[6] = {};

  // Stage 0: buffer cap exceeded -> CPU without touching trees or CUDA.
  auto cost = DefaultCostOverrides();
  cost[8] = 1000.0;  // max_buffer_bytes = 1000
  ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, 6, 4, C_API_PREDICT_NORMAL, 0, -1, "", 2, -1,
                                           cost.data(), &use_cuda, diag),
            0);
  EXPECT_EQ(use_cuda, 0);
  EXPECT_EQ(diag[4], 0.0);  // fits == false
  EXPECT_EQ(diag[5], 0.0);  // probe_stage == 0

  // Stage 0: contrib always stays on CPU.
  cost = DefaultCostOverrides();
  cost[7] = 0.0;  // margin = 0
  ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, 6, 4, C_API_PREDICT_CONTRIB, 0, -1, "", 2, -1,
                                           cost.data(), &use_cuda, diag),
            0);
  EXPECT_EQ(use_cuda, 0);
  EXPECT_EQ(diag[5], 0.0);

  // Stage 1: infinite margin -> CPU wins on host splits without touching CUDA.
  cost = DefaultCostOverrides();
  cost[7] = std::numeric_limits<double>::infinity();
  ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, 6, 4, C_API_PREDICT_NORMAL, 0, -1, "n_jobs=2", 0, -1,
                                           cost.data(), &use_cuda, diag),
            0);
  EXPECT_EQ(use_cuda, 0);
  EXPECT_EQ(diag[5], 1.0);

  // Stage 2: margin = 0 -> probes CUDA if usable; invalid gpu_device_id falls back to CPU.
  int usable = 0;
  ASSERT_EQ(FLC_HasCUDAPredictor(&usable), 0);

  cost = DefaultCostOverrides();
  cost[7] = 0.0;
  ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, 6, 4, C_API_PREDICT_NORMAL, 0, -1, "", 2, -1,
                                           cost.data(), &use_cuda, diag),
            0);
  EXPECT_EQ(use_cuda, usable ? 1 : 0);
  EXPECT_EQ(diag[5], usable ? 2.0 : 1.0);
  if (usable) {
    EXPECT_GT(diag[3], 0.0);
    EXPECT_EQ(diag[4], 1.0);
  }

  // Unreadable gpu_device_id -> CPU with free_device_bytes == -1.0.
  ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, 6, 4, C_API_PREDICT_NORMAL, 0, -1, "gpu_device_id=4096", 2, -1,
                                           cost.data(), &use_cuda, diag),
            0);
  EXPECT_EQ(use_cuda, 0);
  EXPECT_EQ(diag[3], -1.0);
  EXPECT_EQ(diag[4], 0.0);

  EXPECT_EQ(FLC_BoosterFree(booster), 0);
}

TEST(PredictAutoRoute, PredictForMatAutoParityCPUAndCUDA) {
  constexpr int32_t kRows = 256;
  constexpr int32_t kCols = 6;
  BoosterHandle booster = TrainSmallRegressionBooster(500, kCols, 8);
  ASSERT_NE(booster, nullptr);

  std::vector<float> X(static_cast<size_t>(kRows) * kCols);
  for (int32_t i = 0; i < kRows; ++i) {
    for (int32_t j = 0; j < kCols; ++j) {
      X[static_cast<size_t>(i) * kCols + j] = static_cast<float>(((i * 19 + j * 29) % 97) - 48) * 0.04f;
    }
  }

  std::vector<double> ref_normal(kRows), ref_leaf(static_cast<size_t>(kRows) * 8);
  int64_t ref_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                     C_API_PREDICT_NORMAL, 0, -1, "", &ref_len, ref_normal.data()),
            0);
  ASSERT_EQ(ref_len, kRows);
  ASSERT_EQ(FLC_BoosterPredictForMat(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                     C_API_PREDICT_LEAF_INDEX, 0, -1, "", &ref_len, ref_leaf.data()),
            0);
  ASSERT_EQ(ref_len, kRows * 8);

  // Forced CPU (device_mode = 1)
  std::vector<double> out(kRows);
  int used_cuda = -1;
  int64_t out_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                         C_API_PREDICT_NORMAL, 0, -1, "", 1, 1, nullptr,
                                         &used_cuda, nullptr, &out_len, out.data()),
            0);
  EXPECT_EQ(used_cuda, 0);
  EXPECT_EQ(out_len, kRows);
  for (int32_t i = 0; i < kRows; ++i) {
    EXPECT_DOUBLE_EQ(out[i], ref_normal[i]);
  }

  // Auto routed to CPU (margin = inf)
  auto cost = DefaultCostOverrides();
  cost[7] = std::numeric_limits<double>::infinity();
  double diag[6] = {};
  ASSERT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                         C_API_PREDICT_NORMAL, 0, -1, "", 0, 1, cost.data(),
                                         &used_cuda, diag, &out_len, out.data()),
            0);
  EXPECT_EQ(used_cuda, 0);
  EXPECT_EQ(diag[5], 1.0);
  for (int32_t i = 0; i < kRows; ++i) {
    EXPECT_DOUBLE_EQ(out[i], ref_normal[i]);
  }

  // Auto routed to CUDA (margin = 0) when CUDA predictor is usable
  int usable = 0;
  ASSERT_EQ(FLC_HasCUDAPredictor(&usable), 0);
  if (usable) {
    cost[7] = 0.0;
    std::fill(out.begin(), out.end(), 0.0);
    ASSERT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                           C_API_PREDICT_NORMAL, 0, -1, "", 0, 1, cost.data(),
                                           &used_cuda, diag, &out_len, out.data()),
              0);
    EXPECT_EQ(used_cuda, 1);
    EXPECT_EQ(diag[5], 2.0);
    EXPECT_EQ(out_len, kRows);
    for (int32_t i = 0; i < kRows; ++i) {
      EXPECT_DOUBLE_EQ(out[i], ref_normal[i]);
    }

    // Leaf index via CUDA auto path converts int32 -> double matching CPU output exactly.
    std::vector<double> out_leaf(static_cast<size_t>(kRows) * 8, -1.0);
    ASSERT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                           C_API_PREDICT_LEAF_INDEX, 0, -1, "", 0, 1, cost.data(),
                                           &used_cuda, diag, &out_len, out_leaf.data()),
              0);
    EXPECT_EQ(used_cuda, 1);
    EXPECT_EQ(out_len, kRows * 8);
    for (size_t i = 0; i < ref_leaf.size(); ++i) {
      EXPECT_DOUBLE_EQ(out_leaf[i], ref_leaf[i]);
    }

    // After CUDA prediction, the process-wide warm tracker should remove gpu_load_s (0.07s) on default device (-1).
    double diag_cold[6] = {}, diag_warm[6] = {};
    int uc_cold = 0, uc_warm = 0;
    auto inf_cost = DefaultCostOverrides();
    inf_cost[7] = std::numeric_limits<double>::infinity();
    ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, kCols, 4, C_API_PREDICT_NORMAL, 0, -1, "", 2, 0,
                                             inf_cost.data(), &uc_cold, diag_cold),
              0);
    ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, kCols, 4, C_API_PREDICT_NORMAL, 0, -1, "", 2, -1,
                                             inf_cost.data(), &uc_warm, diag_warm),
              0);
    EXPECT_NEAR(diag_cold[1] - diag_warm[1], 0.07, 1e-12);
  }

  // Forced CPU with out_diagnostics sets probe_stage = -1.0 and NaN for unused estimates.
  double forced_diag[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 2.0};
  ASSERT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                         C_API_PREDICT_NORMAL, 0, -1, "", 1, 1, nullptr,
                                         &used_cuda, forced_diag, &out_len, out.data()),
            0);
  EXPECT_EQ(used_cuda, 0);
  EXPECT_TRUE(std::isnan(forced_diag[0]));
  EXPECT_EQ(forced_diag[5], -1.0);

  // Invalid cost_overrides (zero throughput, NaN, negative margin) are rejected cleanly.
  int bad_uc = 0;
  auto bad_cost = DefaultCostOverrides();
  bad_cost[5] = 0.0;  // gpu_copy_bytes_per_s == 0
  EXPECT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, kCols, 4, C_API_PREDICT_NORMAL, 0, -1, "", 2, -1,
                                           bad_cost.data(), &bad_uc, nullptr),
            -1);
  bad_cost = DefaultCostOverrides();
  bad_cost[7] = -0.1;  // margin < 0
  EXPECT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, kCols, 4, C_API_PREDICT_NORMAL, 0, -1, "", 2, -1,
                                           bad_cost.data(), &bad_uc, nullptr),
            -1);

  // Thread count with num_threads=0 reflects OpenMP default (not polluted by a prior single-threaded call).
  double diag_1t[6] = {}, diag_def[6] = {};
  auto thr_cost = DefaultCostOverrides();
  thr_cost[7] = std::numeric_limits<double>::infinity();
  ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, kCols, 4, C_API_PREDICT_NORMAL, 0, -1, "", 1, 0,
                                           thr_cost.data(), &bad_uc, diag_1t),
            0);
  ASSERT_EQ(FLC_BoosterChoosePredictDevice(booster, 600, kCols, 4, C_API_PREDICT_NORMAL, 0, -1, "", 0, 0,
                                           thr_cost.data(), &bad_uc, diag_def),
            0);
  EXPECT_LE(diag_def[0], diag_1t[0]);

  EXPECT_EQ(FLC_BoosterFree(booster), 0);
}

TEST(PredictAutoRoute, SmallBatchCpuCandidateScoringRespectsCrossover) {
  using Falcata::Compressor::ScoreSmallBatchCpuCandidate;
  using Falcata::Compressor::SmallBatchCpuTiming;

  // Candidate A: faster at N=1 (20 us), slower at N=8 (120 us) and N=16 (240 us).
  // Candidate B: slower at N=1 (40 us), faster at N=8 (50 us) and N=16 (90 us).
  const SmallBatchCpuTiming cand_a{20e-6, 120e-6, 240e-6};
  const SmallBatchCpuTiming cand_b{40e-6, 50e-6, 90e-6};

  // For crossover <= 8 (including crossover == 1, 2, 7, 8), N=8 is routed to GPU,
  // so only N=1 timing must be used: Candidate A wins strictly.
  for (int64_t crossover : {1, 2, 5, 7, 8}) {
    const double sa = ScoreSmallBatchCpuCandidate(cand_a, crossover, 1024);
    const double sb = ScoreSmallBatchCpuCandidate(cand_b, crossover, 1024);
    EXPECT_DOUBLE_EQ(sa, 20e-6) << "crossover=" << crossover;
    EXPECT_DOUBLE_EQ(sb, 40e-6) << "crossover=" << crossover;
    EXPECT_LT(sa, sb) << "crossover=" << crossover;
  }

  // For 9 <= crossover <= 16, N=1 and N=8 are strictly below crossover (N=16 is GPU-served).
  for (int64_t crossover : {9, 12, 16}) {
    const double sa = ScoreSmallBatchCpuCandidate(cand_a, crossover, 1024);
    const double sb = ScoreSmallBatchCpuCandidate(cand_b, crossover, 1024);
    EXPECT_NEAR(sa, std::sqrt(20e-6 * 120e-6), 1e-15);
    EXPECT_NEAR(sb, std::sqrt(40e-6 * 50e-6), 1e-15);
    EXPECT_LT(sb, sa) << "crossover=" << crossover;
  }

  // For 17 <= crossover <= 64, N=1 and N=16 are strictly below crossover.
  for (int64_t crossover : {17, 32, 64}) {
    const double sa = ScoreSmallBatchCpuCandidate(cand_a, crossover, 1024);
    const double sb = ScoreSmallBatchCpuCandidate(cand_b, crossover, 1024);
    EXPECT_NEAR(sa, std::sqrt(20e-6 * 240e-6), 1e-15);
    EXPECT_NEAR(sb, std::sqrt(40e-6 * 90e-6), 1e-15);
    EXPECT_LT(sb, sa) << "crossover=" << crossover;
  }

  // Small calibration set (cal_rows < 8 or < 16) falls back cleanly to available sizes.
  EXPECT_DOUBLE_EQ(ScoreSmallBatchCpuCandidate(cand_a, 32, 4), 20e-6);
  EXPECT_NEAR(ScoreSmallBatchCpuCandidate(cand_a, 32, 12), std::sqrt(20e-6 * 120e-6), 1e-15);
}

TEST(PredictAutoRoute, MetalAutoPredictManyAndEnsembleTrain) {
  constexpr int32_t kRows = 2000;
  constexpr int32_t kCols = 8;
  constexpr int kRounds = 30;
  BoosterHandle booster = TrainSmallRegressionBooster(500, kCols, kRounds);
  ASSERT_NE(booster, nullptr);

  std::vector<float> X(static_cast<size_t>(kRows) * kCols);
  for (int32_t i = 0; i < kRows; ++i) {
    for (int32_t j = 0; j < kCols; ++j) {
      X[static_cast<size_t>(i) * kCols + j] = static_cast<float>(((i * 17 + j * 31) % 89) - 44) * 0.05f;
    }
  }

  std::vector<double> ref_normal(kRows), ref_leaf(static_cast<size_t>(kRows) * kRounds);
  int64_t ref_len = 0;
  ASSERT_EQ(FLC_BoosterPredictForMat(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                     C_API_PREDICT_NORMAL, 0, -1, "", &ref_len, ref_normal.data()),
            0);
  ASSERT_EQ(ref_len, kRows);
  ASSERT_EQ(FLC_BoosterPredictForMat(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                     C_API_PREDICT_LEAF_INDEX, 0, -1, "", &ref_len, ref_leaf.data()),
            0);
  ASSERT_EQ(ref_len, static_cast<int64_t>(kRows) * kRounds);

  int has_metal = 0;
  ASSERT_EQ(FLC_HasMetalPredictor(&has_metal), 0);

  std::vector<double> out(kRows, 0.0);
  int64_t out_len = 0;
  int used_cuda = -1;

  // Invalid device_mode=4 rejected in both Metal and non-Metal builds.
  EXPECT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                         C_API_PREDICT_NORMAL, 0, -1, "", 4, 1, nullptr,
                                         &used_cuda, nullptr, &out_len, out.data()),
            -1);

  if (has_metal) {
    // Auto (device_mode=0) on large batch routes to Metal and matches CPU bit-for-bit with deterministic=1.
    ASSERT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                           C_API_PREDICT_NORMAL, 0, -1, "", 0, 1, nullptr,
                                           &used_cuda, nullptr, &out_len, out.data()),
              0);
    EXPECT_EQ(used_cuda, 0);
    EXPECT_EQ(out_len, kRows);
    for (int32_t i = 0; i < kRows; ++i) {
      EXPECT_DOUBLE_EQ(out[i], ref_normal[i]);
    }

    // Explicit Metal (device_mode=3) normal + leaf index bit-exact with deterministic=1.
    std::fill(out.begin(), out.end(), 0.0);
    ASSERT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                           C_API_PREDICT_NORMAL, 0, -1, "", 3, 1, nullptr,
                                           &used_cuda, nullptr, &out_len, out.data()),
              0);
    EXPECT_EQ(used_cuda, 0);
    EXPECT_EQ(out_len, kRows);
    for (int32_t i = 0; i < kRows; ++i) {
      EXPECT_DOUBLE_EQ(out[i], ref_normal[i]);
    }

    std::vector<double> out_leaf(static_cast<size_t>(kRows) * kRounds, -1.0);
    ASSERT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                           C_API_PREDICT_LEAF_INDEX, 0, -1, "", 3, 1, nullptr,
                                           nullptr, nullptr, &out_len, out_leaf.data()),
              0);
    EXPECT_EQ(out_len, static_cast<int64_t>(kRows) * kRounds);
    for (size_t i = 0; i < ref_leaf.size(); ++i) {
      EXPECT_DOUBLE_EQ(out_leaf[i], ref_leaf[i]);
    }

    // FLC_BoostersPredictForMatMetal with 2 jobs (same booster, different iteration ranges).
    std::vector<double> out0(kRows, 0.0), out1(kRows, 0.0);
    BoosterHandle handles[2] = {booster, booster};
    const void* datas[2] = {X.data(), X.data()};
    int32_t nrows[2] = {kRows, kRows};
    int32_t ncols[2] = {kCols, kCols};
    int row_majors[2] = {1, 1};
    int starts[2] = {0, 5};
    int nums[2] = {kRounds, 10};
    double* outs[2] = {out0.data(), out1.data()};
    int64_t lens[2] = {0, 0};
    ASSERT_EQ(FLC_BoostersPredictForMatMetal(2, handles, datas, C_API_DTYPE_FLOAT32, nrows, ncols, row_majors,
                                             C_API_PREDICT_NORMAL, starts, nums, "", 1, outs, lens),
              0);
    EXPECT_EQ(lens[0], kRows);
    EXPECT_EQ(lens[1], kRows);
    for (int32_t i = 0; i < kRows; ++i) {
      EXPECT_DOUBLE_EQ(out0[i], ref_normal[i]);
    }

    // FLC_EnsembleTrainMetalEx3 + FLC_BoosterPredictEnsembleAggMetal
    std::vector<float> y(kRows);
    for (int32_t i = 0; i < kRows; ++i) {
      y[i] = X[static_cast<size_t>(i) * kCols] - 0.5f * X[static_cast<size_t>(i) * kCols + 1];
    }
    DatasetHandle ds = nullptr;
    ASSERT_EQ(FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, "verbose=-1", nullptr, &ds), 0);
    ASSERT_EQ(FLC_DatasetSetField(ds, "label", y.data(), kRows, C_API_DTYPE_FLOAT32), 0);
    BoosterHandle ens_b[2] = {nullptr, nullptr};
    int best_iters[2] = {0, 0};
    int stats_i[7] = {};
    double stats_d[3] = {};
    int row_pol[2] = {0, 0};
    int fold_m[2] = {-1, -1};
    double row_p[2] = {1.0, 1.0};
    int row_s[2] = {1, 1};
    uint32_t seeds[2] = {7u, 11u};
    int max_it[2] = {-1, -1};
    ASSERT_EQ(FLC_EnsembleTrainMetalEx3(ds, "objective=regression num_leaves=15 learning_rate=0.1 verbose=-1",
                                        2, nullptr, row_pol, fold_m, row_p, row_s, seeds, max_it,
                                        nullptr, nullptr, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, nullptr, 0, 10, 0, 0, 0, 0, 0, 0.0,
                                        ens_b, best_iters, nullptr, nullptr, nullptr, nullptr, 0, nullptr,
                                        stats_i, stats_d, nullptr),
              0);
    EXPECT_EQ(stats_i[0], 2);
    BoosterHandle strided = nullptr;
    ASSERT_EQ(FLC_EnsembleMergeBoosters(ens_b, 2, nullptr, nullptr, 1, &strided), 0);
    std::vector<double> agg_out(kRows, 0.0);
    int64_t agg_len = 0;
    ASSERT_EQ(FLC_BoosterPredictEnsembleAggMetal(strided, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                                 0, -1, "", 1, 0, 0, 0, nullptr, nullptr, nullptr, nullptr,
                                                 agg_out.data(), &agg_len),
              0);
    EXPECT_EQ(agg_len, kRows);
    // Verify bit-exact parity against CPU raw prediction + FLC_EnsembleAggregatePredictions.
    std::vector<double> raw_cpu(static_cast<size_t>(kRows) * 2, 0.0);
    int64_t raw_len = 0;
    ASSERT_EQ(FLC_BoosterPredictForMat(strided, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                       C_API_PREDICT_RAW_SCORE, 0, -1, "", &raw_len, raw_cpu.data()),
              0);
    ASSERT_EQ(raw_len, static_cast<int64_t>(kRows) * 2);
    std::vector<double> agg_cpu(kRows, 0.0);
    ASSERT_EQ(FLC_EnsembleAggregatePredictions(raw_cpu.data(), kRows, 2, 0, 0, 0,
                                               nullptr, nullptr, nullptr, 0, 0, nullptr, 1, agg_cpu.data()),
              0);
    for (int32_t i = 0; i < kRows; ++i) {
      EXPECT_DOUBLE_EQ(agg_out[i], agg_cpu[i]);
    }

    // Native device resolution, auto max_bin, spec routing, and Metal-filtered family catalog.
    int64_t dev_len = 0;
    ASSERT_EQ(FLC_ResolveDeviceType("auto", 0, &dev_len, nullptr), 0);
    std::string dev_buf(static_cast<size_t>(dev_len), '\0');
    ASSERT_EQ(FLC_ResolveDeviceType("auto", dev_len, &dev_len, &dev_buf[0]), 0);
    EXPECT_STREQ(dev_buf.c_str(), "metal");

    int max_bin_metal = 0;
    ASSERT_EQ(FLC_EnsembleAutoMaxBinEx(5000, 16, "metal", &max_bin_metal), 0);
    EXPECT_EQ(max_bin_metal, 255);

    int64_t spec_dev_len = 0;
    ASSERT_EQ(FLC_EnsembleResolveSpecDevice("metal", "linear_tree=true num_leaves=15", 0, &spec_dev_len, nullptr), 0);
    std::string spec_dev_buf(static_cast<size_t>(spec_dev_len), '\0');
    ASSERT_EQ(FLC_EnsembleResolveSpecDevice("metal", "linear_tree=true num_leaves=15",
                                            spec_dev_len, &spec_dev_len, &spec_dev_buf[0]), 0);
    EXPECT_STREQ(spec_dev_buf.c_str(), "metal");

    int64_t obliv_dev_len = 0;
    ASSERT_EQ(FLC_EnsembleResolveSpecDevice("metal", "tree_growth=oblivious max_depth=6", 0, &obliv_dev_len, nullptr), 0);
    std::string obliv_dev_buf(static_cast<size_t>(obliv_dev_len), '\0');
    ASSERT_EQ(FLC_EnsembleResolveSpecDevice("metal", "tree_growth=oblivious max_depth=6",
                                            obliv_dev_len, &obliv_dev_len, &obliv_dev_buf[0]), 0);
    EXPECT_STREQ(obliv_dev_buf.c_str(), "metal");

    // MetalWideTreeLearner now supports rf_breiman_leaves, so custom per-node sampling + Breiman RF stays on Metal,
    // while unsupported wide options (post_prune_gamma, quantized training, non-default missing_value_policy) route CPU.
    auto check_metal_spec = [](const char* spec, const char* expected) {
      int64_t len = 0;
      ASSERT_EQ(FLC_EnsembleResolveSpecDevice("metal", spec, 0, &len, nullptr), 0);
      std::string buf(static_cast<size_t>(len), '\0');
      ASSERT_EQ(FLC_EnsembleResolveSpecDevice("metal", spec, len, &len, &buf[0]), 0);
      EXPECT_STREQ(buf.c_str(), expected) << spec;
    };
    check_metal_spec("split_select_weights=1,1 rf_breiman_leaves=true", "metal");
    check_metal_spec("split_select_weights=1,1 rf_breiman_leaves=true post_prune_gamma=0.1", "cpu");
    check_metal_spec("split_select_weights=1,1 rf_breiman_leaves=true quant_mode=fixedpoint", "cpu");
    check_metal_spec("split_select_weights=1,1 rf_breiman_leaves=true missing_value_policy=local_imputation", "cpu");

    int64_t fam_len = 0;
    ASSERT_EQ(FLC_EnsembleDiverseFamiliesAdaptiveEx2("binary", "standard", 0, 1, 1, 0.2, 5000, 5, 500, 100, 20,
                                                     "", "metal", 0, &fam_len, nullptr), 0);
    std::string fam_json(static_cast<size_t>(fam_len), '\0');
    ASSERT_EQ(FLC_EnsembleDiverseFamiliesAdaptiveEx2("binary", "standard", 0, 1, 1, 0.2, 5000, 5, 500, 100, 20,
                                                     "", "metal", fam_len, &fam_len, &fam_json[0]), 0);
    EXPECT_NE(fam_json.find("oblivious_d6"), std::string::npos);
    EXPECT_NE(fam_json.find("local_imputation"), std::string::npos);

    EXPECT_EQ(FLC_BoosterFree(strided), 0);
    EXPECT_EQ(FLC_BoosterFree(ens_b[0]), 0);
    EXPECT_EQ(FLC_BoosterFree(ens_b[1]), 0);
    EXPECT_EQ(FLC_DatasetFree(ds), 0);
  } else {
    // Non-Metal build: explicit Metal entry points fail cleanly without crashing.
    EXPECT_EQ(FLC_BoosterPredictForMatAuto(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                           C_API_PREDICT_NORMAL, 0, -1, "", 3, 1, nullptr,
                                           &used_cuda, nullptr, &out_len, out.data()),
              -1);
    BoosterHandle handles[1] = {booster};
    const void* datas[1] = {X.data()};
    int32_t nrows[1] = {kRows};
    int32_t ncols[1] = {kCols};
    int row_majors[1] = {1};
    int starts[1] = {0};
    int nums[1] = {-1};
    double* outs[1] = {out.data()};
    int64_t lens[1] = {0};
    EXPECT_EQ(FLC_BoostersPredictForMatMetal(1, handles, datas, C_API_DTYPE_FLOAT32, nrows, ncols, row_majors,
                                             C_API_PREDICT_NORMAL, starts, nums, "", 1, outs, lens),
              -1);
    EXPECT_EQ(FLC_BoosterPredictEnsembleAggMetal(booster, X.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1,
                                                 0, -1, "", 1, 0, 0, 0, nullptr, nullptr, nullptr, nullptr,
                                                 out.data(), &out_len),
              -1);
    BoosterHandle ens_b[1] = {nullptr};
    EXPECT_EQ(FLC_EnsembleTrainMetalEx3(nullptr, "", 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, nullptr, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, nullptr, 0, 5, 0, 0, 0, 0, 0, 0.0,
                                        ens_b, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr,
                                        nullptr, nullptr, nullptr),
              -1);
  }

  EXPECT_EQ(FLC_BoosterFree(booster), 0);
}

TEST(PredictAutoRoute, PredictForMatAutoExObservability) {
  constexpr int32_t kTrainRows = 256;
  constexpr int32_t kPredRows = 2048;
  constexpr int32_t kCols = 6;
  std::vector<float> X_train(static_cast<size_t>(kTrainRows) * kCols);
  std::vector<float> y_train(kTrainRows);
  for (int32_t r = 0; r < kTrainRows; ++r) {
    float s = 0.0f;
    for (int32_t c = 0; c < kCols; ++c) {
      float v = std::sin(static_cast<float>(r * (c + 1)) * 0.07f);
      X_train[static_cast<size_t>(r) * kCols + c] = v;
      s += v * static_cast<float>(c + 1);
    }
    y_train[r] = s;
  }

  DatasetHandle ds = nullptr;
  ASSERT_EQ(FLC_DatasetCreateFromMat(X_train.data(), C_API_DTYPE_FLOAT32, kTrainRows, kCols, 1,
                                     "max_bin=63 verbose=-1", nullptr, &ds),
            0);
  ASSERT_EQ(FLC_DatasetSetField(ds, "label", y_train.data(), kTrainRows, C_API_DTYPE_FLOAT32), 0);
  BoosterHandle booster = nullptr;
  ASSERT_EQ(FLC_BoosterCreate(ds, "objective=regression num_leaves=15 learning_rate=0.1 verbose=-1", &booster), 0);
  int is_finished = 0;
  for (int it = 0; it < 20; ++it) {
    ASSERT_EQ(FLC_BoosterUpdateOneIter(booster, &is_finished), 0);
  }

  std::vector<double> X_pred_rm(static_cast<size_t>(kPredRows) * kCols);
  std::vector<double> X_pred_cm(static_cast<size_t>(kPredRows) * kCols);
  for (int32_t r = 0; r < kPredRows; ++r) {
    for (int32_t c = 0; c < kCols; ++c) {
      double v = std::cos(static_cast<double>(r * (c + 2)) * 0.03);
      X_pred_rm[static_cast<size_t>(r) * kCols + c] = v;
      X_pred_cm[static_cast<size_t>(c) * kPredRows + r] = v;
    }
  }

  std::vector<double> cpu_out(kPredRows, 0.0);
  int selected = 0;
  int64_t cpu_rows = -1, cuda_rows = -1, metal_rows = -1, reason_len = -1, out_len = -1;
  char reason_buf[128] = {};
  ASSERT_EQ(FLC_BoosterPredictForMatAutoEx(
                booster, X_pred_rm.data(), C_API_DTYPE_FLOAT64, kPredRows, kCols, 1,
                C_API_PREDICT_RAW_SCORE, 0, -1, "", /*device_mode=*/1, /*deterministic=*/1,
                nullptr, &selected, &cpu_rows, &cuda_rows, &metal_rows,
                sizeof(reason_buf), &reason_len, reason_buf, nullptr, &out_len, cpu_out.data()),
            0);
  EXPECT_EQ(selected, 1);
  EXPECT_EQ(cpu_rows, kPredRows);
  EXPECT_EQ(cuda_rows, 0);
  EXPECT_EQ(metal_rows, 0);
  EXPECT_EQ(reason_len, 1);
  EXPECT_STREQ(reason_buf, "");
  EXPECT_EQ(out_len, kPredRows);

  int has_metal = 0;
  ASSERT_EQ(FLC_HasMetalPredictor(&has_metal), 0);
  if (has_metal != 0) {
    std::vector<double> metal_rm(kPredRows, 0.0);
    ASSERT_EQ(FLC_BoosterPredictForMatAutoEx(
                  booster, X_pred_rm.data(), C_API_DTYPE_FLOAT64, kPredRows, kCols, 1,
                  C_API_PREDICT_RAW_SCORE, 0, -1, "", /*device_mode=*/3, /*deterministic=*/1,
                  nullptr, &selected, &cpu_rows, &cuda_rows, &metal_rows,
                  sizeof(reason_buf), &reason_len, reason_buf, nullptr, &out_len, metal_rm.data()),
              0);
    EXPECT_EQ(selected, 3);
    EXPECT_EQ(metal_rows, kPredRows);
    EXPECT_EQ(cpu_rows, 0);
    EXPECT_EQ(cuda_rows, 0);
    EXPECT_STREQ(reason_buf, "");
    for (int32_t i = 0; i < kPredRows; ++i) {
      EXPECT_DOUBLE_EQ(metal_rm[i], cpu_out[i]);
    }

    std::vector<double> metal_cm(kPredRows, 0.0);
    ASSERT_EQ(FLC_BoosterPredictForMatAutoEx(
                  booster, X_pred_cm.data(), C_API_DTYPE_FLOAT64, kPredRows, kCols, 0,
                  C_API_PREDICT_RAW_SCORE, 0, -1, "", /*device_mode=*/3, /*deterministic=*/1,
                  nullptr, &selected, &cpu_rows, &cuda_rows, &metal_rows,
                  sizeof(reason_buf), &reason_len, reason_buf, nullptr, &out_len, metal_cm.data()),
              0);
    EXPECT_EQ(selected, 3);
    EXPECT_EQ(metal_rows, kPredRows);
    EXPECT_EQ(cpu_rows, 0);
    EXPECT_STREQ(reason_buf, "");
    for (int32_t i = 0; i < kPredRows; ++i) {
      EXPECT_DOUBLE_EQ(metal_cm[i], cpu_out[i]);
    }

    std::vector<double> tiny_out(4, 0.0);
    ASSERT_EQ(FLC_BoosterPredictForMatAutoEx(
                  booster, X_pred_rm.data(), C_API_DTYPE_FLOAT64, 4, kCols, 1,
                  C_API_PREDICT_RAW_SCORE, 0, -1, "", /*device_mode=*/3, /*deterministic=*/1,
                  nullptr, &selected, &cpu_rows, &cuda_rows, &metal_rows,
                  sizeof(reason_buf), &reason_len, reason_buf, nullptr, &out_len, tiny_out.data()),
              0);
    EXPECT_EQ(selected, 3);
    EXPECT_EQ(metal_rows, 0);
    EXPECT_EQ(cpu_rows, 4);
    EXPECT_GT(reason_len, 1);
    EXPECT_STREQ(reason_buf, "work_below_metal_threshold");

    char small_buf[5] = {};
    ASSERT_EQ(FLC_BoosterPredictForMatAutoEx(
                  booster, X_pred_rm.data(), C_API_DTYPE_FLOAT64, 4, kCols, 1,
                  C_API_PREDICT_RAW_SCORE, 0, -1, "", /*device_mode=*/3, /*deterministic=*/1,
                  nullptr, nullptr, nullptr, nullptr, nullptr,
                  sizeof(small_buf), &reason_len, small_buf, nullptr, &out_len, tiny_out.data()),
              0);
    EXPECT_EQ(small_buf[4], '\0');
    EXPECT_STREQ(small_buf, "work");
    EXPECT_GT(reason_len, static_cast<int64_t>(sizeof(small_buf)));
  }

  EXPECT_EQ(FLC_BoosterFree(booster), 0);
  EXPECT_EQ(FLC_DatasetFree(ds), 0);
}
