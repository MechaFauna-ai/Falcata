/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <Falcata/cuda/cuda_tree.hpp>

#include "../../src/treelearner/cuda/cuda_best_split_finder.hpp"
#include "../../src/treelearner/cuda/cuda_data_partition.hpp"
#include "../../src/treelearner/cuda/cuda_histogram_constructor.hpp"

namespace {

// A small host Dataset and the per-feature histogram offsets the learner components are built from.
Falcata::Dataset* MakeDataset(std::vector<uint32_t>* hist_offsets) {
  std::vector<double> X(200 * 3);
  for (size_t i = 0; i < X.size(); ++i) X[i] = static_cast<double>((i * 7919) % 31);
  DatasetHandle handle = nullptr;
  if (FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT64, 200, 3, 1, "verbose=-1", nullptr, &handle) != 0) {
    return nullptr;
  }
  auto* dataset = static_cast<Falcata::Dataset*>(handle);
  hist_offsets->assign(1, 0);
  for (int f = 0; f < dataset->num_features(); ++f) {
    const auto* mapper = dataset->FeatureBinMapper(f);
    hist_offsets->push_back(hist_offsets->back() + mapper->num_bin() - (mapper->GetMostFreqBin() == 0 ? 1 : 0));
  }
  return dataset;
}

}  // namespace

// The CUDA learner components create their streams (and the histogram constructor its events) in Init, but the
// destructors indexed cuda_streams_[0..] (an empty vector before Init) or destroyed the never-set cuda_stream_. A
// component destroyed without Init (e.g. a learner whose Init threw) must release nothing and exit cleanly. Each case
// runs in a fresh process, since the old destructors crash.
TEST(CUDALearnerComponents, DestroyWithoutInit) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        std::vector<uint32_t> offsets;
        Falcata::Dataset* dataset = MakeDataset(&offsets);
        Falcata::Config config;
        { Falcata::CUDABestSplitFinder finder(nullptr, dataset, offsets, false, &config); }
        std::exit(dataset != nullptr ? 0 : 3);
      },
      ::testing::ExitedWithCode(0), "");
  EXPECT_EXIT(
      {
        std::vector<uint32_t> offsets;
        Falcata::Dataset* dataset = MakeDataset(&offsets);
        { Falcata::CUDADataPartition partition(dataset, static_cast<int>(offsets.back()), 31, 1, false, nullptr); }
        std::exit(dataset != nullptr ? 0 : 3);
      },
      ::testing::ExitedWithCode(0), "");
  EXPECT_EXIT(
      {
        std::vector<uint32_t> offsets;
        Falcata::Dataset* dataset = MakeDataset(&offsets);
        { Falcata::CUDAHistogramConstructor hist(dataset, 31, 1, offsets, 20, 1e-3, 0, false, false, 4, 1.0); }
        std::exit(dataset != nullptr ? 0 : 3);
      },
      ::testing::ExitedWithCode(0), "");
}

// Issue #1513: When a CUDA error (such as OOM during Init) causes stack unwinding, destructors of
// CUDA learner components and device containers must NEVER throw via gpuAssert/CUDASUCCESS_OR_FATAL,
// which would trigger std::terminate() (SIGABRT, exit 134).
TEST(CUDALearnerComponents, PartialInitOOMAndCleanupErrorsDuringUnwindingDoNotAbort) {
  int device_count = 0;
  const cudaError_t dev_err = cudaGetDeviceCount(&device_count);
  if (dev_err != cudaSuccess || device_count <= 0) {
    (void)cudaGetLastError();
    GTEST_SKIP() << "No CUDA device available.";
  }

  GTEST_FLAG_SET(death_test_style, "threadsafe");

  // 1. Deterministically inject cudaErrorMemoryAllocation at every single stream/event creation point
  //    in CUDAHistogramConstructor::Init() (exact #1513 trigger), CUDABestSplitFinder::Init(), and
  //    CUDADataPartition::Init(), verifying clean unwinding without aborting or poisoning CUDA state.
  EXPECT_EXIT(
      {
        std::vector<uint32_t> offsets;
        Falcata::Dataset* dataset = MakeDataset(&offsets);
        if (dataset == nullptr) std::exit(3);
        const std::vector<int8_t> used(static_cast<size_t>(dataset->num_features()), 1);
        std::unique_ptr<Falcata::TrainingShareStates> share_states(dataset->GetShareStates<false, 0>(
            nullptr, nullptr, used, false, /*force_col_wise=*/false, /*force_row_wise=*/true, 0,
            /*is_cuda_tree_learner=*/true));

        // CUDAHistogramConstructor::Init() performs 17 stream/event creations; step 18 must succeed.
        for (int fail_at = 1; fail_at <= 18; ++fail_at) {
          bool threw = false;
          bool caught_oom = false;
          Falcata::CUDACreateFailCountdown().store(fail_at, std::memory_order_release);
          try {
            Falcata::CUDAHistogramConstructor hist(dataset, 31, 1, offsets, 20, 1e-3, 0, false, false, 4, 1.0);
            hist.Init(dataset, share_states.get());
          } catch (const std::runtime_error& e) {
            threw = true;
            caught_oom = std::string(e.what()).find("out of memory") != std::string::npos;
          }
          Falcata::CUDACreateFailCountdown().store(0, std::memory_order_release);
          const bool expect_oom = (fail_at <= 17);
          const bool ok = expect_oom ? (threw && caught_oom) : !threw;
          if (!ok || cudaGetLastError() != cudaSuccess) {
            FLC_DatasetFree(dataset);
            std::exit(10 + fail_at);
          }
        }

        // CUDABestSplitFinder::Init() creates 2 streams; step 3 must succeed.
        Falcata::Config config;
        Falcata::CUDAVector<Falcata::hist_t> hist_buf(offsets.back() * 2 * 31);
        for (int fail_at = 1; fail_at <= 3; ++fail_at) {
          bool threw = false;
          bool caught_oom = false;
          Falcata::CUDACreateFailCountdown().store(fail_at, std::memory_order_release);
          try {
            Falcata::CUDABestSplitFinder finder(hist_buf.RawData(), dataset, offsets, false, &config);
            finder.Init();
          } catch (const std::runtime_error& e) {
            threw = true;
            caught_oom = std::string(e.what()).find("out of memory") != std::string::npos;
          }
          Falcata::CUDACreateFailCountdown().store(0, std::memory_order_release);
          const bool expect_oom = (fail_at <= 2);
          const bool ok = expect_oom ? (threw && caught_oom) : !threw;
          if (!ok || cudaGetLastError() != cudaSuccess) {
            FLC_DatasetFree(dataset);
            std::exit(40 + fail_at);
          }
        }

        // CUDADataPartition::Init() creates 4 streams and 2 events; step 7 must succeed.
        for (int fail_at = 1; fail_at <= 7; ++fail_at) {
          bool threw = false;
          bool caught_oom = false;
          Falcata::CUDACreateFailCountdown().store(fail_at, std::memory_order_release);
          try {
            Falcata::CUDADataPartition partition(dataset, static_cast<int>(offsets.back()), 31, 1, false, nullptr);
            partition.Init();
          } catch (const std::runtime_error& e) {
            threw = true;
            caught_oom = std::string(e.what()).find("out of memory") != std::string::npos;
          }
          Falcata::CUDACreateFailCountdown().store(0, std::memory_order_release);
          const bool expect_oom = (fail_at <= 6);
          const bool ok = expect_oom ? (threw && caught_oom) : !threw;
          if (!ok || cudaGetLastError() != cudaSuccess) {
            FLC_DatasetFree(dataset);
            std::exit(50 + fail_at);
          }
        }

        // CUDATree creates 1 owned stream when tree_stream == nullptr; step 2 must succeed.
        for (int fail_at = 1; fail_at <= 2; ++fail_at) {
          bool threw = false;
          bool caught_oom = false;
          Falcata::CUDACreateFailCountdown().store(fail_at, std::memory_order_release);
          try {
            Falcata::CUDATree tree(8, false, false, 0, false);
          } catch (const std::runtime_error& e) {
            threw = true;
            caught_oom = std::string(e.what()).find("out of memory") != std::string::npos;
          }
          Falcata::CUDACreateFailCountdown().store(0, std::memory_order_release);
          const bool expect_oom = (fail_at <= 1);
          const bool ok = expect_oom ? (threw && caught_oom) : !threw;
          if (!ok || cudaGetLastError() != cudaSuccess) {
            FLC_DatasetFree(dataset);
            std::exit(60 + fail_at);
          }
        }

        // Exercise a genuine failing CUDA runtime call in CUDACreateEventWithFlagsOrFatal and verify
        // that it consumes the thread-local CUDA last-error state before throwing.
        {
          bool caught_real_err = false;
          try {
            (void)Falcata::CUDACreateEventWithFlagsOrFatal(0xFFFFFFFFu, __FILE__, __LINE__);
          } catch (const std::runtime_error&) {
            caught_real_err = true;
          }
          if (!caught_real_err || cudaGetLastError() != cudaSuccess) {
            FLC_DatasetFree(dataset);
            std::exit(70);
          }
        }

        FLC_DatasetFree(dataset);
        std::exit(0);
      },
      ::testing::ExitedWithCode(0), "");

  // 2. Non-UB cudaErrorInvalidResourceHandle cleanup during active sentinel-exception unwinding:
  //    exercise CleanupGuard (cudaStreamDestroy(nullptr) / cudaEventDestroy(nullptr)) and
  //    CUDAVector/CUDATree unwinding in separate blocks so each independently verifies a clean CUDA last error.
  EXPECT_EXIT(
      {
        struct SentinelUnwindError : std::exception {};
        struct CleanupGuard {
          ~CleanupGuard() noexcept {
            // Destroying the default stream (nullptr) or null event cleanly returns
            // cudaErrorInvalidResourceHandle without UB on a freed handle.
            CUDA_CLEANUP_NOTHROW(cudaStreamDestroy(nullptr));
            CUDA_CLEANUP_NOTHROW(cudaEventDestroy(nullptr));
          }
        };
        bool caught_guard = false;
        try {
          CleanupGuard guard;
          throw SentinelUnwindError();
        } catch (const SentinelUnwindError&) {
          caught_guard = true;
        }
        if (!caught_guard || cudaGetLastError() != cudaSuccess) {
          std::exit(6);
        }

        bool caught_vec = false;
        try {
          Falcata::CUDAVector<int> vec(16);
          Falcata::CUDATree tree(8, false, false, 0, false);
          (void)cudaFree(vec.RawData());
          throw SentinelUnwindError();
        } catch (const SentinelUnwindError&) {
          caught_vec = true;
        }
        if (!caught_vec || cudaGetLastError() != cudaSuccess) {
          std::exit(7);
        }
        std::exit(0);
      },
      ::testing::ExitedWithCode(0), "");
}
