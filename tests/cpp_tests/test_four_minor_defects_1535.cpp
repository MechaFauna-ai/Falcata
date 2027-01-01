/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

#if !defined(_WIN32)
#include <dlfcn.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <thread>
#endif

namespace {

std::string TrainTinyTextModel(int num_rounds, int num_threads = 1) {
  constexpr int kRows = 128;
  constexpr int kCols = 4;
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(kRows) * kCols);
  std::vector<float> y(kRows);
  for (int i = 0; i < kRows; ++i) {
    for (int j = 0; j < kCols; ++j) {
      x[static_cast<size_t>(i) * kCols + j] = dist(rng);
    }
    y[i] = x[static_cast<size_t>(i) * kCols] + 0.5f * x[static_cast<size_t>(i) * kCols + 1];
  }
  const std::string params =
      "device_type=cpu objective=regression num_leaves=4 min_data_in_leaf=5 verbosity=-1 num_threads=" +
      std::to_string(num_threads);
  DatasetHandle ds = nullptr;
  EXPECT_EQ(0, FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, params.c_str(), nullptr, &ds))
      << FLC_GetLastError();
  EXPECT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), kRows, C_API_DTYPE_FLOAT32)) << FLC_GetLastError();
  BoosterHandle bst = nullptr;
  EXPECT_EQ(0, FLC_BoosterCreate(ds, params.c_str(), &bst)) << FLC_GetLastError();
  for (int r = 0; r < num_rounds; ++r) {
    int finished = 0;
    EXPECT_EQ(0, FLC_BoosterUpdateOneIter(bst, &finished)) << FLC_GetLastError();
  }
  int64_t out_len = 0;
  char* owned = nullptr;
  EXPECT_EQ(0, FLC_BoosterSaveModelToStringOwned(bst, 0, -1, C_API_FEATURE_IMPORTANCE_SPLIT, &out_len, &owned))
      << FLC_GetLastError();
  std::string out(owned != nullptr ? owned : "", owned != nullptr ? static_cast<size_t>(out_len) : 0u);
  if (owned != nullptr) {
    FLC_FreeOwnedBuffer(owned);
  }
  FLC_BoosterFree(bst);
  FLC_DatasetFree(ds);
  return out;
}

}  // namespace

TEST(FourMinorDefects1535, TruncatedTextModelRefusedAtEveryEarlyOffset) {
  const std::string text = TrainTinyTextModel(4);
  const size_t eot = text.find("end of trees");
  ASSERT_NE(eot, std::string::npos);

  // Every byte prefix strictly before "end of trees" completes must be rejected.
  const size_t eot_complete = eot + std::string("end of trees").size();
  for (size_t cut = 0; cut < eot_complete; ++cut) {
    const std::string prefix = text.substr(0, cut);
    BoosterHandle b = nullptr;
    int n_iter = -1;
    const int rc = FLC_BoosterLoadModelFromString(prefix.c_str(), &n_iter, &b);
    if (rc == 0 && b != nullptr) {
      FLC_BoosterFree(b);
    }
    ASSERT_NE(0, rc) << "Unexpectedly loaded truncated model at cut=" << cut;
    ASSERT_EQ(nullptr, b);
  }

  // Truncation inside the parameters: block must also be rejected.
  const size_t params_pos = text.find("\nparameters:\n");
  if (params_pos != std::string::npos) {
    const size_t eop_pos = text.find("\nend of parameters", params_pos);
    ASSERT_NE(eop_pos, std::string::npos);
    const std::string trunc_params = text.substr(0, (params_pos + eop_pos) / 2);
    BoosterHandle b = nullptr;
    int n_iter = -1;
    EXPECT_NE(0, FLC_BoosterLoadModelFromString(trunc_params.c_str(), &n_iter, &b));
    EXPECT_EQ(nullptr, b);
  }

  // Full model and model truncated right after "end of trees\n" still load cleanly.
  BoosterHandle ok = nullptr;
  int n_iter = 0;
  ASSERT_EQ(0, FLC_BoosterLoadModelFromString(text.c_str(), &n_iter, &ok)) << FLC_GetLastError();
  EXPECT_EQ(4, n_iter);
  FLC_BoosterFree(ok);

  const std::string valid_zero = TrainTinyTextModel(0);
  ASSERT_NE(valid_zero.find("end of trees"), std::string::npos);
  ok = nullptr;
  n_iter = -1;
  ASSERT_EQ(0, FLC_BoosterLoadModelFromString(valid_zero.c_str(), &n_iter, &ok)) << FLC_GetLastError();
  EXPECT_EQ(0, n_iter);
  FLC_BoosterFree(ok);
}

TEST(FourMinorDefects1535, InvalidTreeSizesTokensRejected) {
  const std::string text = TrainTinyTextModel(2);
  const size_t pos = text.find("tree_sizes=");
  ASSERT_NE(pos, std::string::npos);
  const size_t nl = text.find('\n', pos);
  ASSERT_NE(nl, std::string::npos);

  for (const char* bad_val : {"12abc", "-1", "999999999999999999999999999", "0"}) {
    std::string bad = text.substr(0, pos) + "tree_sizes=" + bad_val + text.substr(nl);
    BoosterHandle b = nullptr;
    int n_iter = 0;
    EXPECT_NE(0, FLC_BoosterLoadModelFromString(bad.c_str(), &n_iter, &b)) << "bad_val=" << bad_val;
    EXPECT_EQ(nullptr, b);
  }
}

#ifdef USE_CUDA
TEST(FourMinorDefects1535, CudaCategoricalTrainingDoesNotLeakDeviceAllocations) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    GTEST_SKIP() << "No CUDA device available";
  }
  constexpr int kRows = 2048;
  constexpr int kCols = 6;
  // Use a large category ID (8,000,000) so cuda_bitset_ alone is ~1 MiB per
  // training: the original unfreed allocation in AllocateBitset() leaks >20 MiB
  // over 25 runs, making this check reliably catch the regression above CUDA
  // allocator granularity.
  constexpr int kHighCatValue = 8000000;
  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::uniform_int_distribution<int> cat_dist(0, 7);
  std::vector<float> x(static_cast<size_t>(kRows) * kCols);
  std::vector<float> y(kRows);
  for (int i = 0; i < kRows; ++i) {
    for (int j = 0; j < kCols - 1; ++j) {
      x[static_cast<size_t>(i) * kCols + j] = dist(rng);
    }
    const int bucket = cat_dist(rng);
    const int c = (bucket == 7) ? kHighCatValue : bucket;
    x[static_cast<size_t>(i) * kCols + (kCols - 1)] = static_cast<float>(c);
    y[i] = x[static_cast<size_t>(i) * kCols] + static_cast<float>(bucket % 3);
  }

  const char* params =
      "device_type=cuda objective=regression num_threads=2 verbosity=-1 categorical_feature=5 num_leaves=8";
  DatasetHandle ds = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(x.data(), C_API_DTYPE_FLOAT32, kRows, kCols, 1, params, nullptr, &ds))
      << FLC_GetLastError();
  ASSERT_EQ(0, FLC_DatasetSetField(ds, "label", y.data(), kRows, C_API_DTYPE_FLOAT32)) << FLC_GetLastError();

  auto train_once = [&]() {
    BoosterHandle bst = nullptr;
    ASSERT_EQ(0, FLC_BoosterCreate(ds, params, &bst)) << FLC_GetLastError();
    for (int r = 0; r < 2; ++r) {
      int finished = 0;
      ASSERT_EQ(0, FLC_BoosterUpdateOneIter(bst, &finished)) << FLC_GetLastError();
    }
    FLC_BoosterFree(bst);
  };

  // Warm up CUDA allocator and caches.
  for (int i = 0; i < 5; ++i) {
    train_once();
  }
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  size_t free_before = 0, total_mem = 0;
  ASSERT_EQ(cudaSuccess, cudaMemGetInfo(&free_before, &total_mem));

  for (int i = 0; i < 25; ++i) {
    train_once();
  }
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  size_t free_after = 0;
  ASSERT_EQ(cudaSuccess, cudaMemGetInfo(&free_after, &total_mem));

  // Previously leaked 5 cudaMalloc buffers per training (~1 MiB bitset * 25 = ~25 MiB).
  const size_t leaked = (free_before > free_after) ? (free_before - free_after) : 0;
  EXPECT_LT(leaked, static_cast<size_t>(4) << 20)
      << "free_before=" << free_before << " free_after=" << free_after;

  FLC_DatasetFree(ds);
}
#endif

#if !defined(_WIN32) && defined(_OPENMP)
TEST(FourMinorDefects1535, ForkedChildAfterParentOmpTrainDoesNotHang) {
  // Keep team size within the runner's default pool so LLVM libomp + LeakSanitizer stays clean.
  const int test_threads = std::min(4, std::max(1, omp_get_max_threads()));
  // Train in parent with multiple OpenMP threads to initialize the OpenMP thread pool.
  const std::string parent_model = TrainTinyTextModel(2, test_threads);
  ASSERT_FALSE(parent_model.empty());

  const pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    // On GNU libgomp (where __kmpc_fork_call is absent), attempting to raise max threads
    // after a multi-threaded parent forks must stay clamped to 1.
    // On LLVM/Intel libomp, OpenMP resets its pool across fork() natively without clamping.
    const bool is_llvm_or_intel_omp = (dlsym(RTLD_DEFAULT, "__kmpc_fork_call") != nullptr);
    FLC_SetMaxThreads(test_threads);
    int max_t = 0;
    FLC_GetMaxThreads(&max_t);
    if (!is_llvm_or_intel_omp && test_threads > 1 && (max_t != 1 || OMP_NUM_THREADS() != 1)) {
      _exit(2);
    }
    const std::string child_model = TrainTinyTextModel(2, test_threads);
    _exit(child_model.empty() ? 3 : 0);
  }

  int status = 0;
  bool exited = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while (std::chrono::steady_clock::now() < deadline) {
    const pid_t r = waitpid(pid, &status, WNOHANG);
    if (r == pid) {
      exited = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  if (!exited) {
    kill(pid, SIGKILL);
    waitpid(pid, &status, 0);
    FAIL() << "Forked child hung during CPU training after parent OpenMP init";
  }
  ASSERT_TRUE(WIFEXITED(status)) << "Child did not exit normally, status=" << status;
  EXPECT_EQ(0, WEXITSTATUS(status));
}
#endif
