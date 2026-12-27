/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_C_API_PREDICT_BATCH_THREADS_HPP_
#define FALCATA_SRC_C_API_PREDICT_BATCH_THREADS_HPP_

#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace Falcata {

// Adaptive serial/parallel work threshold for CPU batch prediction.
//
// Below kMinSerialBatchWork (nrow * num_trees), waking even a warm spinning
// OpenMP team (~2-10 us) costs as much as serial traversal; also ensures pure
// single-row / tiny-batch callers never probe or wake OpenMP workers.
//
// At or above kMaxSerialBatchWork (the prior static threshold), parallel
// execution always runs on the full max_threads team so deep trees, embedded
// CTR/oblique pools, and wide multiclass models never regress when OpenMP wake
// latency is high (e.g., passive/futex-sleeping libgomp builds or explicit
// OMP_WAIT_POLICY=PASSIVE).
//
// In the intermediate band [kMinSerialBatchWork, kMaxSerialBatchWork), the
// first call for a given team size pays a one-time (~0.8 ms + pool init)
// barrier wake probe under a mutex so spinning runtimes (manylinux PyPI wheels
// with GOMP_SPINCOUNT=300000, OMP_WAIT_POLICY=ACTIVE, macOS libomp) parallelize
// small batches/models (e.g., 1000 rows x 3-8 trees) down to 1024 evals, while
// futex-sleeping runtimes stay serial up to 8192. The probe measures the
// calling host thread's OpenMP pool and caches the result per team size.
//
// We always run on either 1 thread or the full max_threads team (never a
// smaller subset) so libgomp does not tear down and recreate worker threads
// across calls.
constexpr int64_t kMinSerialBatchWork = 1024;
constexpr int64_t kMaxSerialBatchWork = 8192;

inline int64_t ComputeSerialBatchWorkThresholdFromWakeUs(double wake_us, int max_threads) {
  if (max_threads <= 1 || !(wake_us >= 0.0)) {
    return kMaxSerialBatchWork;
  }
  // Serial traversal is roughly ~20 ns per (row x tree) (~50 evals/us). Parallel
  // wins when wake_us + serial_us / nt < serial_us => serial_us > wake_us / (1 - 1/nt);
  // 55.0 adds a small (~1.1x) safety margin over 50 evals/us.
  const double par_gain = 1.0 - 1.0 / static_cast<double>(max_threads);
  const double est_work = (wake_us * 55.0) / par_gain;
  if (!(est_work < static_cast<double>(kMaxSerialBatchWork))) {
    return kMaxSerialBatchWork;
  }
  const int64_t threshold = static_cast<int64_t>(est_work);
  return threshold < kMinSerialBatchWork ? kMinSerialBatchWork : threshold;
}

inline int64_t ProbeSerialBatchWorkThreshold(int max_threads) {
#ifndef _OPENMP
  (void)max_threads;
  return kMaxSerialBatchWork;
#else
  if (max_threads <= 1 || omp_in_parallel()) {
    return kMaxSerialBatchWork;
  }
  constexpr int kMaxCachedThreads = 257;
  static std::atomic<int64_t> cached_thresholds[kMaxCachedThreads];
  static std::mutex probe_mu;
  static std::unordered_map<int, int64_t> large_cache;

  if (max_threads < kMaxCachedThreads) {
    const int64_t cached = cached_thresholds[max_threads].load(std::memory_order_relaxed);
    if (cached > 0) {
      return cached;
    }
  } else {
    std::lock_guard<std::mutex> lock(probe_mu);
    auto it = large_cache.find(max_threads);
    if (it != large_cache.end()) {
      return it->second;
    }
  }

  std::lock_guard<std::mutex> lock(probe_mu);
  if (max_threads < kMaxCachedThreads) {
    const int64_t cached = cached_thresholds[max_threads].load(std::memory_order_relaxed);
    if (cached > 0) {
      return cached;
    }
  } else {
    auto it = large_cache.find(max_threads);
    if (it != large_cache.end()) {
      return it->second;
    }
  }

  // Warm up thread pool creation once without counting it toward wake latency.
  #pragma omp parallel num_threads(max_threads)
  {
    volatile int tid = omp_get_thread_num();
    (void)tid;
  }

  // Space 5 empty parallel regions by 150 us (typical inter-call Python/C-API
  // gap). Spinning teams stay awake (~2-10 us); futex-sleeping teams enter
  // sleep within a few microseconds and pay full wake latency (~100-450 us).
  // Use steady_clock + yield to keep the pause ~150 us on Windows as well as
  // Linux/macOS. Taking the 2nd-smallest of 5 rejects both a single lucky wake
  // and up to 3 OS preemption spikes.
  double samples_us[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  for (int i = 0; i < 5; ++i) {
    const auto pause_until = std::chrono::steady_clock::now() + std::chrono::microseconds(150);
    while (std::chrono::steady_clock::now() < pause_until) {
      std::this_thread::yield();
    }
    const auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(max_threads)
    {
      volatile int tid = omp_get_thread_num();
      (void)tid;
    }
    const auto t1 = std::chrono::steady_clock::now();
    samples_us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
  }
  std::sort(std::begin(samples_us), std::end(samples_us));
  const int64_t threshold = ComputeSerialBatchWorkThresholdFromWakeUs(samples_us[1], max_threads);

  if (max_threads < kMaxCachedThreads) {
    cached_thresholds[max_threads].store(threshold, std::memory_order_relaxed);
  } else {
    large_cache[max_threads] = threshold;
  }
  return threshold;
#endif  // _OPENMP
}

inline int ChoosePredictBatchThreads(int max_threads, int32_t nrow, int64_t work) {
  if (max_threads <= 1 || nrow <= 1 || work < kMinSerialBatchWork) {
    return 1;
  }
  if (work >= kMaxSerialBatchWork) {
    return max_threads;
  }
  return (work >= ProbeSerialBatchWorkThreshold(max_threads)) ? max_threads : 1;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_C_API_PREDICT_BATCH_THREADS_HPP_
