/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <Falcata/cuda/cuda_utils.hu>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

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

void MakeRegressionData(int num_rows, int num_cols, std::vector<float>* X, std::vector<float>* y) {
  X->resize(static_cast<size_t>(num_rows) * static_cast<size_t>(num_cols));
  y->resize(static_cast<size_t>(num_rows));
  for (int i = 0; i < num_rows; ++i) {
    for (int j = 0; j < num_cols; ++j) {
      const uint64_t v = (static_cast<uint64_t>(i + 1) * 2654435761ULL) ^ (static_cast<uint64_t>(j + 7) * 2246822519ULL);
      (*X)[static_cast<size_t>(i) * static_cast<size_t>(num_cols) + static_cast<size_t>(j)] =
          static_cast<float>(static_cast<int>(v % 2001) - 1000) / 250.0f;
    }
    const float x0 = (*X)[static_cast<size_t>(i) * static_cast<size_t>(num_cols)];
    const float x1 = (*X)[static_cast<size_t>(i) * static_cast<size_t>(num_cols) + 1];
    const float x2 = (*X)[static_cast<size_t>(i) * static_cast<size_t>(num_cols) + 2];
    (*y)[static_cast<size_t>(i)] = x0 + x1 * x2;
  }
}

bool TrainAndPredict(const std::vector<float>& X, const std::vector<float>& y, int num_rows, int num_cols,
                     const std::string& params, int rounds, std::vector<double>* pred_out, std::string* err_out) {
  DatasetHandle ds = nullptr;
  if (FLC_DatasetCreateFromMat(
          X.data(), C_API_DTYPE_FLOAT32, num_rows, num_cols, 1, params.c_str(), nullptr, &ds) != 0) {
    *err_out = FLC_GetLastError();
    return false;
  }
  if (FLC_DatasetSetField(ds, "label", y.data(), num_rows, C_API_DTYPE_FLOAT32) != 0) {
    *err_out = FLC_GetLastError();
    FLC_DatasetFree(ds);
    return false;
  }
  BoosterHandle bst = nullptr;
  if (FLC_BoosterCreate(ds, params.c_str(), &bst) != 0) {
    *err_out = FLC_GetLastError();
    FLC_DatasetFree(ds);
    return false;
  }
  int finished = 0;
  for (int r = 0; r < rounds; ++r) {
    if (FLC_BoosterUpdateOneIter(bst, &finished) != 0) {
      *err_out = FLC_GetLastError();
      FLC_BoosterFree(bst);
      FLC_DatasetFree(ds);
      return false;
    }
  }
  pred_out->assign(static_cast<size_t>(num_rows), 0.0);
  int64_t out_len = 0;
  const int pred_rc = FLC_BoosterPredictForMat(
      bst, X.data(), C_API_DTYPE_FLOAT32, num_rows, num_cols, 1,
      C_API_PREDICT_NORMAL, 0, -1, "verbose=-1", &out_len, pred_out->data());
  if (pred_rc != 0) {
    *err_out = FLC_GetLastError();
    FLC_BoosterFree(bst);
    FLC_DatasetFree(ds);
    return false;
  }
  FLC_BoosterFree(bst);
  FLC_DatasetFree(ds);
  return true;
}

}  // namespace

// Deterministic coordination test (#1534): holding ScopedCUDAGraphCaptureLock around an active
// cudaStreamNonBlocking thread-local capture must allow legacy stream 0 memsets/syncs concurrently
// while deferring SynchronizeCUDADeviceNoThrow() until capture ends (zero CUDA errors on both threads).
TEST(CUDAConcurrentGraphCapture, CaptureLockCoordinatesConcurrentDeviceSync) {
  if (!HasCUDADevice()) {
    GTEST_SKIP() << "No CUDA device available.";
  }

  int dev = 0;
  ASSERT_EQ(cudaGetDevice(&dev), cudaSuccess);
  cudaStream_t cap_stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking), cudaSuccess);
  void* d_buf = nullptr;
  ASSERT_EQ(cudaMalloc(&d_buf, 1024), cudaSuccess);

  std::atomic<bool> capturing{false};
  std::atomic<bool> legacy_ops_done{false};
  std::atomic<bool> sync_started{false};
  std::atomic<bool> sync_finished{false};
  cudaError_t legacy_err = cudaSuccess;
  cudaError_t sync_err = cudaSuccess;

  std::thread sibling([&]() {
    (void)cudaSetDevice(dev);
    while (!capturing.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    // Legacy stream 0 operations must succeed immediately while non-blocking capture is active.
    legacy_err = cudaMemset(d_buf, 0, 1024);
    if (legacy_err == cudaSuccess) {
      legacy_err = cudaStreamSynchronize(nullptr);
    }
    legacy_ops_done.store(true, std::memory_order_release);

    // Device-wide sync must wait for ScopedCUDAGraphCaptureLock and then succeed cleanly.
    sync_started.store(true, std::memory_order_release);
    sync_err = Falcata::SynchronizeCUDADeviceNoThrow();
    sync_finished.store(true, std::memory_order_release);
  });

  cudaGraph_t graph = nullptr;
  cudaError_t end_err = cudaSuccess;
  {
    Falcata::ScopedCUDAGraphCaptureLock lock(dev);
    ASSERT_EQ(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(d_buf, 1, 256, cap_stream), cudaSuccess);
    capturing.store(true, std::memory_order_release);
    while (!legacy_ops_done.load(std::memory_order_acquire) || !sync_started.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    // Brief hold to verify SynchronizeCUDADeviceNoThrow does not bypass the capture lock.
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    EXPECT_FALSE(sync_finished.load(std::memory_order_acquire));
    end_err = cudaStreamEndCapture(cap_stream, &graph);
  }

  sibling.join();

  EXPECT_EQ(legacy_err, cudaSuccess);
  EXPECT_EQ(end_err, cudaSuccess);
  EXPECT_EQ(sync_err, cudaSuccess);
  EXPECT_NE(graph, nullptr);

  if (graph != nullptr) {
    (void)cudaGraphDestroy(graph);
  }
  (void)cudaFree(d_buf);
  (void)cudaStreamDestroy(cap_stream);
}

// Issue #1534: Concurrent CUDA trainings across threads where some threads use use_quantized_grad=true
// (capturing device_level_graph) and sibling threads run non-quantized training (submitting work on legacy
// stream 0 / blocking streams) must succeed with zero stream-capture errors; quantized workers match solo
// predictions exactly and non-quantized workers remain closely aligned.
TEST(CUDAConcurrentGraphCapture, MixedQuantizedAndDefaultThreadsNoCaptureErrors) {
  if (!HasCUDADevice()) {
    GTEST_SKIP() << "No CUDA device available.";
  }

  constexpr int kRows = 6000;
  constexpr int kCols = 16;
  constexpr int kRounds = 12;
  std::vector<float> X;
  std::vector<float> y;
  MakeRegressionData(kRows, kCols, &X, &y);

  const std::string base = "device_type=cuda num_leaves=31 num_threads=2 verbose=-1 cuda_plan=auto";
  const std::vector<std::string> configs = {
      base + " use_quantized_grad=true",                             // selective R3 graph capture
      base + " use_quantized_grad=true max_depth=5",                 // whole-tree device_level_graph capture
      base + " use_quantized_grad=true feature_fraction_bynode=0.7",  // bynode_stream_ + graph capture
      base + " use_quantized_grad=false",                            // non-quantized legacy-stream sibling
  };

  std::vector<std::vector<double>> refs(configs.size());
  for (size_t i = 0; i < configs.size(); ++i) {
    std::string err;
    ASSERT_TRUE(TrainAndPredict(X, y, kRows, kCols, configs[i], kRounds, &refs[i], &err)) << err;
  }

  std::mutex err_mu;
  std::vector<std::string> errors;
  std::atomic<int> completed{0};
  std::atomic<int> ready{0};
  const int num_threads = static_cast<int>(configs.size());

  std::vector<std::thread> workers;
  workers.reserve(configs.size());
  for (size_t idx = 0; idx < configs.size(); ++idx) {
    workers.emplace_back([&, idx]() {
      ready.fetch_add(1, std::memory_order_acq_rel);
      while (ready.load(std::memory_order_acquire) < num_threads) {
        std::this_thread::yield();
      }
      for (int rep = 0; rep < 3; ++rep) {
        std::vector<double> pred;
        std::string err;
        if (!TrainAndPredict(X, y, kRows, kCols, configs[idx], kRounds, &pred, &err)) {
          std::lock_guard<std::mutex> lock(err_mu);
          errors.push_back("worker " + std::to_string(idx) + " rep " + std::to_string(rep) + ": " + err);
          return;
        }
        double max_diff = 0.0;
        for (size_t r = 0; r < pred.size(); ++r) {
          if (!std::isfinite(pred[r])) {
            std::lock_guard<std::mutex> lock(err_mu);
            errors.push_back("worker " + std::to_string(idx) + " produced non-finite prediction");
            return;
          }
          max_diff = std::max(max_diff, std::abs(pred[r] - refs[idx][r]));
        }
        if (idx < 3 && max_diff > 1e-12) {
          std::lock_guard<std::mutex> lock(err_mu);
          errors.push_back("worker " + std::to_string(idx) + " max_diff=" + std::to_string(max_diff));
          return;
        }
        if (idx == 3 && max_diff > 1e-3) {
          std::lock_guard<std::mutex> lock(err_mu);
          errors.push_back("nonquant worker max_diff=" + std::to_string(max_diff));
          return;
        }
        completed.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }

  ASSERT_TRUE(errors.empty()) << errors[0];
  EXPECT_EQ(completed.load(), num_threads * 3);
}
