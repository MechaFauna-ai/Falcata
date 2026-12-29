/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <Falcata/cuda/cuda_lazy_vector.hpp>
#include <Falcata/cuda/cuda_split_info.hpp>
#include <Falcata/cuda/cuda_tree.hpp>

#include "../../src/objective/cuda/cuda_survival_objective.hpp"
#include "../../src/treelearner/cuda/cuda_best_split_finder.hpp"
#include "../../src/treelearner/cuda/cuda_data_partition.hpp"
#include "../../src/treelearner/cuda/cuda_histogram_constructor.hpp"
#include "../../src/treelearner/cuda/cuda_meta_batch.hpp"

namespace {

bool HasUsableGPU() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return cudaSetDevice(0) == cudaSuccess;
}

struct ScopedDataset {
  DatasetHandle handle = nullptr;
  const Falcata::Dataset* dataset = nullptr;
  std::vector<uint32_t> offsets;

  ~ScopedDataset() {
    if (handle != nullptr) {
      FLC_DatasetFree(handle);
    }
  }
};

ScopedDataset MakeSmallCUDADataset() {
  constexpr int kRows = 128;
  constexpr int kCols = 4;
  std::vector<double> x(static_cast<size_t>(kRows) * kCols);
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      x[static_cast<size_t>(r) * kCols + c] = static_cast<double>(((r * 17 + c * 31) % 13));
    }
  }
  ScopedDataset out;
  const int rc = FLC_DatasetCreateFromMat(
      x.data(), C_API_DTYPE_FLOAT64, kRows, kCols, 1,
      "device_type=cuda verbose=-1 enable_bundle=false", nullptr, &out.handle);
  if (rc != 0 || out.handle == nullptr) {
    return out;
  }
  out.dataset = reinterpret_cast<const Falcata::Dataset*>(out.handle);
  out.offsets.assign(1, 0u);
  for (int f = 0; f < out.dataset->num_features(); ++f) {
    const auto* mapper = out.dataset->FeatureBinMapper(f);
    out.offsets.push_back(
        out.offsets.back() + static_cast<uint32_t>(mapper->num_bin()) -
        (mapper->GetMostFreqBin() == 0 ? 1u : 0u));
  }
  return out;
}

struct FailPointResetGuard {
  ~FailPointResetGuard() {
    Falcata::CUDAHistogramConstructor::SetInitResourceFailPointForTest(-1);
  }
};

}  // namespace

TEST(CUDADestructorNoexcept, CleanupHelpersHandleNullAndErrorCodes) {
  if (!HasUsableGPU()) {
    GTEST_SKIP() << "No CUDA GPU available";
  }

  // Null pointers must be safe no-ops.
  cudaStream_t null_stream = nullptr;
  cudaEvent_t null_event = nullptr;
  int* null_dev = nullptr;
  void* null_pinned = nullptr;
  EXPECT_NO_THROW(Falcata::DestroyCUDAStreamNoThrow(&null_stream));
  EXPECT_NO_THROW(Falcata::DestroyCUDAEventNoThrow(&null_event));
  EXPECT_NO_THROW(Falcata::DeallocateCUDAMemoryNoThrow(&null_dev));
  EXPECT_NO_THROW(Falcata::FreePinnedHostNoThrow(&null_pinned));

  // Synthetic CUDA error codes must never throw or abort, and must clear any sticky error.
  void* impossible = nullptr;
  EXPECT_EQ(cudaMalloc(&impossible, size_t{1} << 60), cudaErrorMemoryAllocation);
  EXPECT_NO_THROW(Falcata::CUDACleanupNoThrow(cudaErrorMemoryAllocation));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);

  EXPECT_EQ(cudaMalloc(&impossible, size_t{1} << 60), cudaErrorMemoryAllocation);
  EXPECT_NO_THROW(Falcata::CUDACleanupNoThrow(cudaErrorInvalidResourceHandle));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(CUDADestructorNoexcept, HistogramConstructorPartialInitFaultInjection) {
  if (!HasUsableGPU()) {
    GTEST_SKIP() << "No CUDA GPU available";
  }

  ScopedDataset sd = MakeSmallCUDADataset();
  ASSERT_NE(sd.dataset, nullptr);
  ASSERT_GT(sd.dataset->num_features(), 0);

  const std::vector<int8_t> is_feature_used(static_cast<size_t>(sd.dataset->num_features()), 1);
  std::unique_ptr<Falcata::TrainingShareStates> share_states(
      sd.dataset->GetShareStates<false, 0>(
          nullptr, nullptr, is_feature_used, false, /*force_col_wise=*/false,
          /*force_row_wise=*/true, 0, /*is_cuda_tree_learner=*/true));
  ASSERT_NE(share_states, nullptr);

  FailPointResetGuard reset_guard;
  // CUDAHistogramConstructor::Init creates 17 stream/event resources in sequence.
  // Inject a CUDA OOM at every single step (0..16) and verify Init throws cleanly
  // while ~CUDAHistogramConstructor() unwinds without calling std::terminate() / SIGABRT.
  constexpr int kNumInitResourceSteps = 17;
  for (int fail_idx = 0; fail_idx < kNumInitResourceSteps; ++fail_idx) {
    Falcata::CUDAHistogramConstructor::SetInitResourceFailPointForTest(fail_idx);
    bool caught = false;
    try {
      Falcata::CUDAHistogramConstructor hist(
          sd.dataset, 8, 1, sd.offsets, 1, 1e-3, 0, false, false, 0, 1.0);
      hist.Init(sd.dataset, share_states.get());
    } catch (const std::runtime_error&) {
      caught = true;
    }
    EXPECT_TRUE(caught) << "Expected Init() to throw at injected fail_idx=" << fail_idx;
    EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "Dirty CUDA error state after fail_idx=" << fail_idx;
  }
  Falcata::CUDAHistogramConstructor::SetInitResourceFailPointForTest(-1);
}

TEST(CUDADestructorNoexcept, CoreObjectsUnwindCleanlyUnderActiveStickyOOM) {
  if (!HasUsableGPU()) {
    GTEST_SKIP() << "No CUDA GPU available";
  }

  ScopedDataset sd = MakeSmallCUDADataset();
  ASSERT_NE(sd.dataset, nullptr);
  ASSERT_GT(sd.dataset->num_features(), 0);

  const std::vector<int8_t> is_feature_used(static_cast<size_t>(sd.dataset->num_features()), 1);
  std::unique_ptr<Falcata::TrainingShareStates> share_states(
      sd.dataset->GetShareStates<false, 0>(
          nullptr, nullptr, is_feature_used, false, /*force_col_wise=*/false,
          /*force_row_wise=*/true, 0, /*is_cuda_tree_learner=*/true));
  ASSERT_NE(share_states, nullptr);

  Falcata::Config cfg;
  auto params = Falcata::Config::Str2Map("device_type=cuda num_leaves=8 verbose=-1");
  cfg.Set(params);

  // 1. Uninitialized learner components + core CUDA RAII objects unwinding under sticky OOM.
  bool caught = false;
  try {
    Falcata::CUDAHistogramConstructor hist(
        sd.dataset, 8, 1, sd.offsets, 1, 1e-3, 0, false, false, 0, 1.0);
    Falcata::CUDABestSplitFinder finder(nullptr, sd.dataset, sd.offsets, false, &cfg);
    Falcata::CUDADataPartition part(
        sd.dataset, static_cast<int>(sd.offsets.back()), 8, 1, false, nullptr);
    Falcata::CUDATree tree(8, false, false, 0, false);
    Falcata::CUDAVector<float> vec(16);
    Falcata::CUDALazyVector<float> lazy_vec;
    std::vector<float> hvals(16, 1.0f);
    lazy_vec.Set(hvals.data(), hvals.size(), 0);
    (void)lazy_vec.Get();
    Falcata::CUDASplitInfo split_info;
    Falcata::PrefillMetaBatch prefill;
    Falcata::CUDATreeDeviceSlab<double> slab(16);
    Falcata::CUDASurvivalCoxLoss cox_loss(cfg);

    void* impossible = nullptr;
    EXPECT_EQ(cudaMalloc(&impossible, size_t{1} << 60), cudaErrorMemoryAllocation);
    throw std::runtime_error("simulated CUDA OOM during construction");
  } catch (const std::runtime_error& err) {
    caught = (std::string(err.what()).find("simulated CUDA OOM") != std::string::npos);
  }
  EXPECT_TRUE(caught);
  (void)cudaGetLastError();

  // 2. Fully initialized learner components unwinding cleanly under an active sticky OOM error.
  caught = false;
  try {
    Falcata::CUDAHistogramConstructor hist(
        sd.dataset, 8, 1, sd.offsets, 1, 1e-3, 0, false, false, 0, 1.0);
    hist.Init(sd.dataset, share_states.get());
    Falcata::CUDABestSplitFinder finder(hist.cuda_hist(), sd.dataset, sd.offsets, false, &cfg);
    finder.Init();
    Falcata::CUDADataPartition part(
        sd.dataset, static_cast<int>(sd.offsets.back()), 8, 1, false, hist.cuda_hist_pointer());
    part.Init();

    void* impossible = nullptr;
    EXPECT_EQ(cudaMalloc(&impossible, size_t{1} << 60), cudaErrorMemoryAllocation);
    throw std::runtime_error("simulated CUDA OOM after Init");
  } catch (const std::runtime_error& err) {
    caught = (std::string(err.what()).find("simulated CUDA OOM after Init") != std::string::npos);
  }
  EXPECT_TRUE(caught);
  (void)cudaGetLastError();
}

#endif  // USE_CUDA
