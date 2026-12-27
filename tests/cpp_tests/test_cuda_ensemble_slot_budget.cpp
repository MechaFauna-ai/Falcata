/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/dataset.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../../src/treelearner/cuda/cuda_ensemble_trainer.hpp"

using Falcata::CUDAEnsembleTrainer;
using Falcata::Dataset;

namespace {

struct DatasetGuard {
  DatasetHandle handle = nullptr;
  DatasetGuard() = default;
  DatasetGuard(const DatasetGuard&) = delete;
  DatasetGuard& operator=(const DatasetGuard&) = delete;
  DatasetGuard(DatasetGuard&& other) noexcept : handle(other.handle) { other.handle = nullptr; }
  DatasetGuard& operator=(DatasetGuard&& other) noexcept {
    if (this != &other) {
      if (handle != nullptr) FLC_DatasetFree(handle);
      handle = other.handle;
      other.handle = nullptr;
    }
    return *this;
  }
  ~DatasetGuard() {
    if (handle != nullptr) {
      FLC_DatasetFree(handle);
    }
  }
  const Dataset* get() const { return reinterpret_cast<const Dataset*>(handle); }
  const Dataset* operator->() const { return get(); }
};

DatasetGuard MakeSingleFeatureDataset(const std::vector<double>& col,
                                      const bool is_categorical,
                                      const int max_bin) {
  std::string params = "max_bin=" + std::to_string(max_bin) +
                       " min_data_in_bin=1 min_data_per_group=1 verbose=-1";
  if (is_categorical) {
    params += " categorical_feature=0";
  }
  DatasetGuard guard;
  const int rc = FLC_DatasetCreateFromMat(
      col.data(), C_API_DTYPE_FLOAT64, static_cast<int32_t>(col.size()), 1, 1,
      params.c_str(), nullptr, &guard.handle);
  EXPECT_EQ(rc, 0) << FLC_GetLastError();
  return guard;
}

}  // namespace

TEST(CUDAEnsembleSlotBudget, HighCardCategoricalBoundaryMatchesSplitFinder) {
  // 1. Numerical wide-bin (511 / 1023) must NOT trigger HasHighCardCatBins (uses multi-chunk SMEM).
  {
    std::vector<double> col(600);
    for (int i = 0; i < 600; ++i) col[static_cast<size_t>(i)] = static_cast<double>(i);
    auto ds_511 = MakeSingleFeatureDataset(col, /*is_categorical=*/false, 511);
    ASSERT_GT(ds_511->FeatureNumBin(0), 256);
    EXPECT_FALSE(CUDAEnsembleTrainer::HasHighCardCatBins(ds_511.get()));
  }
  {
    std::vector<double> col(1200);
    for (int i = 0; i < 1200; ++i) col[static_cast<size_t>(i)] = static_cast<double>(i);
    auto ds_1023 = MakeSingleFeatureDataset(col, /*is_categorical=*/false, 1023);
    ASSERT_GT(ds_1023->FeatureNumBin(0), 512);
    EXPECT_FALSE(CUDAEnsembleTrainer::HasHighCardCatBins(ds_1023.get()));
  }

  const double kNaN = std::numeric_limits<double>::quiet_NaN();

  // 2. Categorical with 256 raw bins and mfb != 0 -> 256 stored -> false.
  {
    std::vector<double> col;
    for (int c = 1; c <= 255; ++c) {
      col.push_back(static_cast<double>(c));
      col.push_back(static_cast<double>(c));
    }
    for (int k = 0; k < 100; ++k) col.push_back(0.0);  // category 0 dominates -> bin 1 (mfb == 1 != 0)
    auto ds = MakeSingleFeatureDataset(col, /*is_categorical=*/true, 511);
    const auto* bm = ds->FeatureBinMapper(0);
    ASSERT_NE(bm, nullptr);
    const int stored = bm->num_bin() - (bm->GetMostFreqBin() == 0 ? 1 : 0);
    EXPECT_NE(bm->GetMostFreqBin(), 0u);
    EXPECT_EQ(stored, 256);
    EXPECT_FALSE(CUDAEnsembleTrainer::HasHighCardCatBins(ds.get()));
  }

  // 3. Categorical with 257 raw bins and mfb == 0 -> 256 stored -> false.
  {
    std::vector<double> col;
    for (int c = 1; c <= 256; ++c) {
      col.push_back(static_cast<double>(c));
      col.push_back(static_cast<double>(c));
    }
    for (int k = 0; k < 100; ++k) col.push_back(kNaN);  // missing bin 0 dominates -> mfb == 0
    auto ds = MakeSingleFeatureDataset(col, /*is_categorical=*/true, 511);
    const auto* bm = ds->FeatureBinMapper(0);
    ASSERT_NE(bm, nullptr);
    const int stored = bm->num_bin() - (bm->GetMostFreqBin() == 0 ? 1 : 0);
    EXPECT_EQ(bm->GetMostFreqBin(), 0u);
    EXPECT_EQ(stored, 256);
    EXPECT_FALSE(CUDAEnsembleTrainer::HasHighCardCatBins(ds.get()));
  }

  // 4. Categorical with 257 raw bins and mfb != 0 -> 257 stored -> true.
  {
    std::vector<double> col;
    for (int c = 1; c <= 256; ++c) {
      col.push_back(static_cast<double>(c));
      col.push_back(static_cast<double>(c));
    }
    for (int k = 0; k < 100; ++k) col.push_back(0.0);
    auto ds = MakeSingleFeatureDataset(col, /*is_categorical=*/true, 511);
    const auto* bm = ds->FeatureBinMapper(0);
    ASSERT_NE(bm, nullptr);
    const int stored = bm->num_bin() - (bm->GetMostFreqBin() == 0 ? 1 : 0);
    EXPECT_NE(bm->GetMostFreqBin(), 0u);
    EXPECT_EQ(stored, 257);
    EXPECT_TRUE(CUDAEnsembleTrainer::HasHighCardCatBins(ds.get()));
  }

  // 5. Categorical with 258 raw bins and mfb == 0 -> 257 stored -> true.
  {
    std::vector<double> col;
    for (int c = 1; c <= 257; ++c) {
      col.push_back(static_cast<double>(c));
      col.push_back(static_cast<double>(c));
    }
    for (int k = 0; k < 100; ++k) col.push_back(kNaN);
    auto ds = MakeSingleFeatureDataset(col, /*is_categorical=*/true, 511);
    const auto* bm = ds->FeatureBinMapper(0);
    ASSERT_NE(bm, nullptr);
    const int stored = bm->num_bin() - (bm->GetMostFreqBin() == 0 ? 1 : 0);
    EXPECT_EQ(bm->GetMostFreqBin(), 0u);
    EXPECT_EQ(stored, 257);
    EXPECT_TRUE(CUDAEnsembleTrainer::HasHighCardCatBins(ds.get()));
  }
}

TEST(CUDAEnsembleSlotBudget, GiantSlotLimitAndHeadroomAcrossVRAMScenarios) {
  constexpr size_t GiB = 1ULL << 30;
  constexpr size_t MiB = 1ULL << 20;

  // Non-giant (<=256 leaves) returns full slot count.
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantSlotLimit(16, 4 * GiB, 200 * 511, 256, false), 16);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantHeadroomBytes(8 * GiB, 200 * 511, 256, false), 0ULL);

  // Narrow numerical table (house_16H: 16 * 511 = 8176 bins, 1024 leaves -> giant_est = 255.5 MiB <= 400 MiB):
  // scales freely up to (avail/2)/giant_est (never artificially capped at 3 on narrow tables!).
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantSlotLimit(16, 3 * GiB, 16 * 511, 1024, false), 6);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantSlotLimit(16, 24 * GiB, 16 * 511, 1024, false), 16);
  // Narrow all-giant table (28 * 255 * 512 * 32 = 112 MiB) keeps full 16 slots on 8 GiB (6 GiB avail).
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantSlotLimit(16, 6 * GiB, 28 * 255, 512, false), 16);

  // Wide numerical table (200 * 511 = 102,200 bins, 1024 leaves -> giant_est = 3.12 GiB):
  // On 8 GiB GPU (~6 GiB avail): strictly capped at 1 giant slot (prevents OOM!).
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantSlotLimit(16, 6 * GiB, 200 * 511, 1024, false), 1);
  // On 12 GiB GPU (~10 GiB avail): capped at 1 (10 / 2 / 3.12 = 1) leaving Resize() margin.
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantSlotLimit(16, 10 * GiB, 200 * 511, 1024, false), 1);
  // On 24 GiB GPU (~22 GiB avail): allows 3 concurrent giant slots (22 / 2 / 3.12 = 3).
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantSlotLimit(16, 22 * GiB, 200 * 511, 1024, false), 3);

  // Very wide 500 * 1023 table, 1024 leaves -> giant_est ~ 15.6 GiB:
  // Even on 24 GiB GPU, capped at 1 giant slot.
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantSlotLimit(16, 22 * GiB, 500 * 1023, 1024, false), 1);

  // High-cardinality categorical (>400 MiB giant_est: 18*511*1024*48 = 431 MiB) stays at 1 even with 24 GiB free.
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantSlotLimit(16, 24 * GiB, 18 * 511, 1024, true), 1);
  // High-cardinality categorical with <= 400 MiB giant_est (16*511*1024*48 = 383 MiB) allows up to 3.
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantSlotLimit(16, 24 * GiB, 16 * 511, 1024, true), 3);

  // Headroom is smooth in bytes (no 16,384-bin cliff!) and covers up to total/2 on 8 GiB.
  const size_t h_32x511 = CUDAEnsembleTrainer::ComputeGiantHeadroomBytes(8 * GiB, 32 * 511, 1024, false);
  EXPECT_EQ(h_32x511, static_cast<size_t>(1024) * (32 * 511) * 32ULL);  // 511 MiB > 128 MiB
  EXPECT_GT(h_32x511, 500 * MiB);

  // 2048 leaves on 16,384 bins = 1 GiB (on 8 GiB GPU, <= 4 GiB cap so full 1 GiB reserved).
  const size_t h_2048 = CUDAEnsembleTrainer::ComputeGiantHeadroomBytes(8 * GiB, 16384, 2048, false);
  EXPECT_EQ(h_2048, 1 * GiB);

  // Small giant table (< 128 MiB numerical) needs no extra headroom reservation.
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantHeadroomBytes(8 * GiB, 8 * 255, 512, false), 0ULL);

  // Degenerate zero-VRAM case never divides by zero and returns 1.
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeGiantSlotLimit(8, 0, 100000, 1024, false), 1);
}

TEST(CUDAEnsembleSlotBudget, MaxSlotsForSMCount) {
  // Discrete GPUs always retain full kMaxConcurrentSlots (16) regardless of SM count.
  for (const int sms : {-1, 0, 1, 15, 16, 19, 20, 23, 24, 63, 64, 170}) {
    EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(sms, /*integrated=*/false),
              CUDAEnsembleTrainer::kMaxConcurrentSlots)
        << "discrete sms=" << sms;
  }

  // Integrated GPUs scale ~4 SMs/slot clamped to [4, 16], with <= 0 falling back to 16.
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(-1, true), 16);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(0, true), 16);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(1, true), 4);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(15, true), 4);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(16, true), 4);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(19, true), 4);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(20, true), 5);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(23, true), 5);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(24, true), 6);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(63, true), 15);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(64, true), 16);
  EXPECT_EQ(CUDAEnsembleTrainer::ComputeMaxSlotsForSMCount(170, true), 16);
}

#endif  // USE_CUDA
