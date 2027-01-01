/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int MaxSafeOmpTeam() {
#ifdef _OPENMP
  // Keep OpenMP team sizes within the process's default pool so LLVM libomp does not
  // allocate extra thread descriptors that LeakSanitizer reports at exit on small CI runners.
  return std::max(1, omp_get_max_threads());
#else
  return 1;
#endif
}

int ClampOmpTeam(int requested, int max_team) {
  return std::clamp(requested, 1, std::max(1, max_team));
}

std::vector<double> MakeSparseMatrix(int nrow, int ncol, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<double> X(static_cast<size_t>(nrow) * static_cast<size_t>(ncol), 0.0);
  for (size_t i = 0; i < X.size(); ++i) {
    if (u01(rng) >= 0.9) {
      X[i] = normal(rng);
    }
  }
  return X;
}

std::vector<double> MakeDenseMatrix(int nrow, int ncol, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<double> X(static_cast<size_t>(nrow) * static_cast<size_t>(ncol), 0.0);
  for (size_t i = 0; i < X.size(); ++i) {
    X[i] = normal(rng);
  }
  return X;
}

std::vector<double> TrainAndPredict(const double* X, const float* y, int nrow, int ncol,
                                    const std::string& ds_params, const std::string& train_params,
                                    int num_rounds, int predict_threads, int num_class = 1) {
  DatasetHandle ds = nullptr;
  EXPECT_EQ(0, FLC_DatasetCreateFromMat(X, C_API_DTYPE_FLOAT64, nrow, ncol, 1, ds_params.c_str(), nullptr, &ds));
  EXPECT_EQ(0, FLC_DatasetSetField(ds, "label", y, nrow, C_API_DTYPE_FLOAT32));
  BoosterHandle booster = nullptr;
  EXPECT_EQ(0, FLC_BoosterCreate(ds, train_params.c_str(), &booster));
  int completed = 0;
  int empty = 0;
  EXPECT_EQ(0, FLC_BoosterUpdateManyIters(booster, num_rounds, 0, &completed, &empty));
  EXPECT_EQ(completed, num_rounds);

  std::vector<double> preds(static_cast<size_t>(nrow) * static_cast<size_t>(num_class), 0.0);
  int64_t out_len = 0;
  const std::string pred_params = "num_threads=" + std::to_string(predict_threads);
  EXPECT_EQ(0, FLC_BoosterPredictForMat(booster, X, C_API_DTYPE_FLOAT64, nrow, ncol, 1, C_API_PREDICT_NORMAL,
                                        0, -1, pred_params.c_str(), &out_len, preds.data()));
  EXPECT_EQ(out_len, static_cast<int64_t>(preds.size()));

  EXPECT_EQ(0, FLC_BoosterFree(booster));
  EXPECT_EQ(0, FLC_DatasetFree(ds));
  return preds;
}

}  // namespace

TEST(OpenMPThreadIsolation, ThreadLocalNumThreadsAndScopedGuard) {
#ifdef _OPENMP
  const int saved_default = OMP_GET_DEFAULT_NUM_THREADS();
  int saved_max = -1;
  ASSERT_EQ(0, FLC_GetMaxThreads(&saved_max));
  struct CleanupGuard {
    int prev_default;
    int prev_max;
    ~CleanupGuard() {
      OMP_SET_NUM_THREADS(prev_default);
      FLC_SetMaxThreads(prev_max);
    }
  } cleanup{saved_default, saved_max};

  ASSERT_EQ(0, FLC_SetMaxThreads(-1));
  OMP_SET_NUM_THREADS(-1);
  EXPECT_EQ(OMP_GET_DEFAULT_NUM_THREADS(), -1);

  // ScopedOmpNumThreads restores prior thread-local override on normal exit and exception unwind.
  {
    const Falcata::ScopedOmpNumThreads outer(5);
    EXPECT_EQ(OMP_GET_DEFAULT_NUM_THREADS(), 5);
    EXPECT_EQ(OMP_NUM_THREADS(), 5);
    try {
      const Falcata::ScopedOmpNumThreads inner(2);
      EXPECT_EQ(OMP_GET_DEFAULT_NUM_THREADS(), 2);
      EXPECT_EQ(OMP_NUM_THREADS(), 2);
      throw std::runtime_error("unwind");
    } catch (const std::runtime_error&) {
    }
    EXPECT_EQ(OMP_GET_DEFAULT_NUM_THREADS(), 5);
    EXPECT_EQ(OMP_NUM_THREADS(), 5);
  }
  EXPECT_EQ(OMP_GET_DEFAULT_NUM_THREADS(), -1);

  // Concurrent threads maintain independent thread-local thread counts without racing.
  const std::vector<int> per_thread_counts = {1, 2, 3, 5, 8, 16};
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  workers.reserve(per_thread_counts.size());
  for (int tc : per_thread_counts) {
    workers.emplace_back([tc, &failures]() {
      if (OMP_GET_DEFAULT_NUM_THREADS() != -1) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
      for (int iter = 0; iter < 500; ++iter) {
        const Falcata::ScopedOmpNumThreads guard(tc);
        if (OMP_GET_DEFAULT_NUM_THREADS() != tc || OMP_NUM_THREADS() != tc) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
      if (OMP_GET_DEFAULT_NUM_THREADS() != -1) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  EXPECT_EQ(failures.load(), 0);

  // Inside an OpenMP parallel region, worker threads without an explicit override see the team size
  // (when the region is actually parallel; if serialized e.g. via OMP_THREAD_LIMIT=1, omp_in_parallel()
  // is false and OMP_NUM_THREADS() returns the documented omp_get_max_threads() default).
  const int max_team = MaxSafeOmpTeam();
  const int par_team = ClampOmpTeam(4, max_team);
  const int local_override = ClampOmpTeam(2, max_team);
  std::vector<int> observed_in_par(static_cast<size_t>(par_team), -1);
  std::vector<int> actual_team(static_cast<size_t>(par_team), -1);
  std::vector<int> was_parallel(static_cast<size_t>(par_team), 0);
  std::vector<int> observed_override(static_cast<size_t>(par_team), -1);
#pragma omp parallel for num_threads(par_team) schedule(static, 1)
  for (int t = 0; t < par_team; ++t) {
    was_parallel[static_cast<size_t>(t)] = omp_in_parallel() ? 1 : 0;
    actual_team[static_cast<size_t>(t)] = omp_get_num_threads();
    observed_in_par[static_cast<size_t>(t)] = OMP_NUM_THREADS();
    const Falcata::ScopedOmpNumThreads local_guard(local_override);
    observed_override[static_cast<size_t>(t)] = OMP_NUM_THREADS();
  }
  const int expected_serial = omp_get_max_threads();
  for (int t = 0; t < par_team; ++t) {
    if (was_parallel[static_cast<size_t>(t)] != 0) {
      EXPECT_EQ(observed_in_par[static_cast<size_t>(t)], actual_team[static_cast<size_t>(t)]) << t;
    } else {
      EXPECT_EQ(observed_in_par[static_cast<size_t>(t)], expected_serial) << t;
    }
    EXPECT_EQ(observed_override[static_cast<size_t>(t)], local_override) << t;
  }

  // FLC_SetMaxThreads caps OMP_NUM_THREADS() across threads cleanly, and a ScopedOmpNumThreads
  // snapshots the cap on entry so concurrent cap updates cannot change its pinned count mid-call.
  ASSERT_EQ(0, FLC_SetMaxThreads(3));
  {
    const Falcata::ScopedOmpNumThreads guard(8);
    EXPECT_EQ(OMP_NUM_THREADS(), 3);
    ASSERT_EQ(0, FLC_SetMaxThreads(16));
    EXPECT_EQ(OMP_NUM_THREADS(), 3);  // pinned to entry snapshot
  }
  ASSERT_EQ(0, FLC_SetMaxThreads(3));
  int reported_max = 0;
  ASSERT_EQ(0, FLC_GetMaxThreads(&reported_max));
  EXPECT_EQ(reported_max, 3);
#endif  // _OPENMP
}

TEST(OpenMPThreadIsolation, ConcurrentSparseDatasetConstruction) {
  const int nrow = 2000;
  const int ncol = 30;
  const std::vector<double> X = MakeSparseMatrix(nrow, ncol, 0);
  std::vector<float> y(static_cast<size_t>(nrow));
  for (int i = 0; i < nrow; ++i) {
    y[static_cast<size_t>(i)] = static_cast<float>(X[static_cast<size_t>(i) * static_cast<size_t>(ncol)]);
  }

  const int max_team = MaxSafeOmpTeam();
  const int num_workers = (max_team >= 8) ? 4 : 2;
  const int per_worker_cap = std::max(1, max_team / num_workers);
  std::vector<int> choices;
  for (int candidate : {1, 2, 3, 5, 8, 16}) {
    const int clamped = ClampOmpTeam(candidate, per_worker_cap);
    if (choices.empty() || choices.back() != clamped) {
      choices.push_back(clamped);
    }
  }
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  for (int w = 0; w < num_workers; ++w) {
    workers.emplace_back([&, w]() {
      std::mt19937 rng(static_cast<uint32_t>(100 + w));
      std::uniform_int_distribution<size_t> pick(0, choices.size() - 1);
      for (int iter = 0; iter < 40; ++iter) {
        const int nt = choices[pick(rng)];
        const std::string params = "device_type=cpu verbosity=-1 num_threads=" + std::to_string(nt);
        DatasetHandle ds = nullptr;
        const int is_row_major = (iter % 2 == 0) ? 1 : 0;
        if (FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, is_row_major,
                                     params.c_str(), nullptr, &ds) != 0) {
          failures.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        if (FLC_DatasetSetField(ds, "label", y.data(), nrow, C_API_DTYPE_FLOAT32) != 0) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
        if (FLC_DatasetFree(ds) != 0) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& th : workers) {
    th.join();
  }
  EXPECT_EQ(failures.load(), 0);
}

TEST(OpenMPThreadIsolation, ConcurrentTrainingAndDeterminism) {
  const int nrow = 1200;
  const int ncol = 24;
  const std::vector<double> X_sparse = MakeSparseMatrix(nrow, ncol, 7);
  const std::vector<double> X_dense = MakeDenseMatrix(nrow, ncol, 11);
  std::vector<float> y_bin(static_cast<size_t>(nrow));
  std::vector<float> y_reg(static_cast<size_t>(nrow));
  for (int i = 0; i < nrow; ++i) {
    const double s = X_sparse[static_cast<size_t>(i) * ncol] + 0.5 * X_dense[static_cast<size_t>(i) * ncol + 1];
    y_bin[static_cast<size_t>(i)] = (s > 0.0) ? 1.0f : 0.0f;
    y_reg[static_cast<size_t>(i)] = static_cast<float>(s);
  }

  struct CaseSpec {
    const double* X;
    const float* y;
    int threads;
    bool row_wise;
    std::string objective;
  };
  const int max_team = MaxSafeOmpTeam();
  const int t1_threads = ClampOmpTeam(2, max_team);
  const int t2_threads = (max_team >= 8) ? ClampOmpTeam(4, max_team) : 1;
  const int t3_threads = (max_team >= 16) ? ClampOmpTeam(8, max_team) : std::max(1, max_team / 2);
  const std::vector<CaseSpec> cases = {
      {X_sparse.data(), y_bin.data(), 1, false, "binary"},
      {X_sparse.data(), y_reg.data(), t1_threads, true, "regression"},
      {X_dense.data(), y_bin.data(), t2_threads, false, "binary"},
      {X_dense.data(), y_reg.data(), t3_threads, true, "regression"},
  };

  // Compute sequential reference predictions per configuration.
  std::vector<std::vector<double>> refs(cases.size());
  for (size_t c = 0; c < cases.size(); ++c) {
    const std::string ds_params = "device_type=cpu verbosity=-1 num_threads=" + std::to_string(cases[c].threads);
    const std::string train_params =
        "device_type=cpu verbosity=-1 deterministic=true seed=42 num_leaves=15 min_data_in_leaf=5 objective=" +
        cases[c].objective + " num_threads=" + std::to_string(cases[c].threads) +
        (cases[c].row_wise ? " force_row_wise=true" : " force_col_wise=true");
    refs[c] = TrainAndPredict(cases[c].X, cases[c].y, nrow, ncol, ds_params, train_params, 10, cases[c].threads);
  }

  // Run all configurations concurrently across threads and verify exact bit-for-bit parity.
  std::vector<std::vector<double>> got(cases.size());
  std::vector<std::thread> workers;
  workers.reserve(cases.size());
  for (size_t c = 0; c < cases.size(); ++c) {
    workers.emplace_back([&, c]() {
      const std::string ds_params = "device_type=cpu verbosity=-1 num_threads=" + std::to_string(cases[c].threads);
      const std::string train_params =
          "device_type=cpu verbosity=-1 deterministic=true seed=42 num_leaves=15 min_data_in_leaf=5 objective=" +
          cases[c].objective + " num_threads=" + std::to_string(cases[c].threads) +
          (cases[c].row_wise ? " force_row_wise=true" : " force_col_wise=true");
      for (int rep = 0; rep < 3; ++rep) {
        got[c] = TrainAndPredict(cases[c].X, cases[c].y, nrow, ncol, ds_params, train_params, 10, cases[c].threads);
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  for (size_t c = 0; c < cases.size(); ++c) {
    ASSERT_EQ(got[c].size(), refs[c].size());
    for (size_t i = 0; i < refs[c].size(); ++i) {
      EXPECT_EQ(got[c][i], refs[c][i]) << "case=" << c << " row=" << i;
    }
  }

  // Interleave two Boosters with different num_threads on the same thread and move one across threads.
  const std::string ds2_params = "device_type=cpu verbosity=-1 num_threads=" + std::to_string(t3_threads);
  const std::string b2_params =
      "device_type=cpu verbosity=-1 deterministic=true seed=42 num_leaves=15 "
      "min_data_in_leaf=5 objective=regression force_row_wise=true num_threads=" +
      std::to_string(t3_threads);
  const std::string p2_params = "num_threads=" + std::to_string(t3_threads);
  DatasetHandle ds1 = nullptr, ds2 = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(X_sparse.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                        "device_type=cpu verbosity=-1 num_threads=1", nullptr, &ds1));
  ASSERT_EQ(0, FLC_DatasetSetField(ds1, "label", y_bin.data(), nrow, C_API_DTYPE_FLOAT32));
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(X_dense.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                        ds2_params.c_str(), nullptr, &ds2));
  ASSERT_EQ(0, FLC_DatasetSetField(ds2, "label", y_reg.data(), nrow, C_API_DTYPE_FLOAT32));

  BoosterHandle b1 = nullptr, b2 = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(ds1,
                                 "device_type=cpu verbosity=-1 deterministic=true seed=42 num_leaves=15 "
                                 "min_data_in_leaf=5 objective=binary num_threads=1 force_col_wise=true",
                                 &b1));
  ASSERT_EQ(0, FLC_BoosterCreate(ds2, b2_params.c_str(), &b2));
  for (int it = 0; it < 5; ++it) {
    int finished = 0;
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(b1, &finished));
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(b2, &finished));
  }
  // Finish remaining 5 iterations on separate worker threads (cross-thread Booster continuation).
  std::thread t1([&]() {
    for (int it = 0; it < 5; ++it) {
      int finished = 0;
      EXPECT_EQ(0, FLC_BoosterUpdateOneIter(b1, &finished));
    }
  });
  std::thread t2([&]() {
    for (int it = 0; it < 5; ++it) {
      int finished = 0;
      EXPECT_EQ(0, FLC_BoosterUpdateOneIter(b2, &finished));
    }
  });
  t1.join();
  t2.join();

  std::vector<double> p1(nrow, 0.0), p2(nrow, 0.0);
  int64_t len1 = 0, len2 = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(b1, X_sparse.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                        C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &len1, p1.data()));
  ASSERT_EQ(0, FLC_BoosterPredictForMat(b2, X_dense.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                        C_API_PREDICT_NORMAL, 0, -1, p2_params.c_str(), &len2, p2.data()));
  for (int i = 0; i < nrow; ++i) {
    EXPECT_EQ(p1[static_cast<size_t>(i)], refs[0][static_cast<size_t>(i)]) << i;
    EXPECT_EQ(p2[static_cast<size_t>(i)], refs[3][static_cast<size_t>(i)]) << i;
  }

  ASSERT_EQ(0, FLC_BoosterFree(b1));
  ASSERT_EQ(0, FLC_BoosterFree(b2));
  ASSERT_EQ(0, FLC_DatasetFree(ds1));
  ASSERT_EQ(0, FLC_DatasetFree(ds2));
}

TEST(OpenMPThreadIsolation, CallerParallelRegionLeavesWorkerThreadsClean) {
  const int nrow = 400;
  const int ncol = 12;
  const std::vector<double> X = MakeSparseMatrix(nrow, ncol, 19);
  std::vector<float> y(static_cast<size_t>(nrow));
  for (int i = 0; i < nrow; ++i) {
    y[static_cast<size_t>(i)] = static_cast<float>(X[static_cast<size_t>(i) * ncol] > 0.0);
  }

  // Reset calling thread's override independently of any earlier tests in the process.
  const int saved_default = OMP_GET_DEFAULT_NUM_THREADS();
  struct RestoreDefault {
    int prev;
    ~RestoreDefault() { OMP_SET_NUM_THREADS(prev); }
  } restore_default{saved_default};
  OMP_SET_NUM_THREADS(-1);

  const int max_team = MaxSafeOmpTeam();
  const int par_team = ClampOmpTeam(4, max_team);
  const std::string sampled_params =
      "device_type=cpu verbosity=-1 num_threads=" + std::to_string(ClampOmpTeam(2, max_team));
  std::vector<int> worker_default_before(static_cast<size_t>(par_team), 999);
  std::vector<int> worker_default_after(static_cast<size_t>(par_team), 999);
  std::vector<int> rc(static_cast<size_t>(par_team), -1);
#pragma omp parallel for num_threads(par_team) schedule(static, 1)
  for (int t = 0; t < par_team; ++t) {
    worker_default_before[static_cast<size_t>(t)] = OMP_GET_DEFAULT_NUM_THREADS();
    DatasetHandle ds = nullptr;
    BoosterHandle booster = nullptr;
    int r = FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                     "device_type=cpu verbosity=-1 num_threads=1", nullptr, &ds);
    if (r == 0) {
      r = FLC_DatasetSetField(ds, "label", y.data(), nrow, C_API_DTYPE_FLOAT32);
    }
    if (r == 0) {
      r = FLC_BoosterCreate(ds,
                            "device_type=cpu verbosity=-1 objective=binary num_leaves=7 min_data_in_leaf=5 "
                            "num_threads=1",
                            &booster);
    }
    if (r == 0) {
      int completed = 0, empty = 0;
      r = FLC_BoosterUpdateManyIters(booster, 3, 0, &completed, &empty);
    }
    if (r == 0) {
      std::vector<double> out(nrow, 0.0);
      int64_t out_len = 0;
      r = FLC_BoosterPredictForMat(booster, X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                   C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &out_len, out.data());
    }
    if (r == 0) {
      // Verify streaming / sampled-column creation also leaves TLS clean.
      std::vector<double> col_vals(static_cast<size_t>(nrow), 0.0);
      std::vector<int> col_idx(static_cast<size_t>(nrow), 0);
      for (int i = 0; i < nrow; ++i) {
        col_vals[static_cast<size_t>(i)] = X[static_cast<size_t>(i) * ncol];
        col_idx[static_cast<size_t>(i)] = i;
      }
      double* s_ptrs[1] = {col_vals.data()};
      int* idx_ptrs[1] = {col_idx.data()};
      int num_per_col[1] = {nrow};
      DatasetHandle sampled = nullptr;
      r = FLC_DatasetCreateFromSampledColumn(s_ptrs, idx_ptrs, 1, num_per_col, nrow, nrow, nrow,
                                             sampled_params.c_str(), &sampled);
      if (sampled != nullptr) FLC_DatasetFree(sampled);
    }
    if (booster != nullptr) FLC_BoosterFree(booster);
    if (ds != nullptr) FLC_DatasetFree(ds);
    rc[static_cast<size_t>(t)] = r;
    worker_default_after[static_cast<size_t>(t)] = OMP_GET_DEFAULT_NUM_THREADS();
  }
  for (int t = 0; t < par_team; ++t) {
    EXPECT_EQ(rc[static_cast<size_t>(t)], 0) << t;
    EXPECT_EQ(worker_default_after[static_cast<size_t>(t)], worker_default_before[static_cast<size_t>(t)]) << t;
  }

  // Subsequent high-thread sparse construction on the main thread reuses OpenMP pool workers cleanly.
  const std::string high_thread_params =
      "device_type=cpu verbosity=-1 num_threads=" + std::to_string(ClampOmpTeam(8, max_team));
  DatasetHandle ds = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                        high_thread_params.c_str(), nullptr, &ds));
  ASSERT_EQ(0, FLC_DatasetFree(ds));
}

TEST(OpenMPThreadIsolation, ConcurrentSetMaxThreadsDuringSparseConstruct) {
  int saved_max = -1;
  ASSERT_EQ(0, FLC_GetMaxThreads(&saved_max));
  struct RestoreMax {
    int prev;
    ~RestoreMax() { FLC_SetMaxThreads(prev); }
  } restore_max{saved_max};

  const int nrow = 2000;
  const int ncol = 30;
  const std::vector<double> X = MakeSparseMatrix(nrow, ncol, 29);
  std::vector<float> y(static_cast<size_t>(nrow));
  for (int i = 0; i < nrow; ++i) {
    y[static_cast<size_t>(i)] = static_cast<float>(X[static_cast<size_t>(i) * ncol]);
  }

  const int max_team = MaxSafeOmpTeam();
  const int num_workers = (max_team >= 8) ? 3 : 2;
  const int per_worker_cap = std::max(1, max_team / num_workers);
  std::atomic<bool> stop{false};
  std::atomic<int> failures{0};
  // Hammer FLC_SetMaxThreads() across caps within the OpenMP default pool while worker threads
  // build sparse Datasets and train.
  std::thread cap_mutator([&]() {
    const int caps[] = {1, ClampOmpTeam(2, max_team), ClampOmpTeam(4, max_team),
                        ClampOmpTeam(8, max_team), max_team, -1};
    size_t idx = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      FLC_SetMaxThreads(caps[idx % 6]);
      ++idx;
    }
  });

  std::vector<std::thread> workers;
  for (int w = 0; w < num_workers; ++w) {
    workers.emplace_back([&, w]() {
      const int worker_nt = (w == 0) ? ClampOmpTeam(2, per_worker_cap) : per_worker_cap;
      for (int iter = 0; iter < 25; ++iter) {
        const std::string params =
            "device_type=cpu verbosity=-1 min_data_in_leaf=5 num_threads=" + std::to_string(worker_nt);
        DatasetHandle ds = nullptr;
        if (FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                     params.c_str(), nullptr, &ds) != 0) {
          failures.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        if (FLC_DatasetSetField(ds, "label", y.data(), nrow, C_API_DTYPE_FLOAT32) != 0) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
        if (iter % 5 == 0) {
          const std::string b_params =
              "device_type=cpu verbosity=-1 objective=regression num_leaves=15 min_data_in_leaf=5 "
              "force_row_wise=true num_threads=" +
              std::to_string(worker_nt);
          BoosterHandle b = nullptr;
          if (FLC_BoosterCreate(ds, b_params.c_str(), &b) == 0) {
            int comp = 0, empty = 0;
            if (FLC_BoosterUpdateManyIters(b, 3, 0, &comp, &empty) != 0) {
              failures.fetch_add(1, std::memory_order_relaxed);
            }
            FLC_BoosterFree(b);
          } else {
            failures.fetch_add(1, std::memory_order_relaxed);
          }
        }
        if (FLC_DatasetFree(ds) != 0) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  stop.store(true, std::memory_order_relaxed);
  cap_mutator.join();
  EXPECT_EQ(failures.load(), 0);
}

TEST(OpenMPThreadIsolation, RefitManySeparatesPredictAndRefitNumThreads) {
  const int nrow = 400;
  const int ncol = 8;
  const std::vector<double> X = MakeDenseMatrix(nrow, ncol, 37);
  std::vector<float> y1(static_cast<size_t>(nrow));
  std::vector<float> y2(static_cast<size_t>(nrow));
  for (int i = 0; i < nrow; ++i) {
    const double base = X[static_cast<size_t>(i) * ncol] + 0.5 * X[static_cast<size_t>(i) * ncol + 1];
    y1[static_cast<size_t>(i)] = static_cast<float>(base);
    y2[static_cast<size_t>(i)] = static_cast<float>(-0.7 * base + 0.3 * X[static_cast<size_t>(i) * ncol + 2]);
  }
  std::vector<float> targets(static_cast<size_t>(nrow) * 2);
  std::copy(y1.begin(), y1.end(), targets.begin());
  std::copy(y2.begin(), y2.end(), targets.begin() + nrow);

  DatasetHandle ds = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                        "device_type=cpu verbosity=-1 linear_tree=true min_data_in_leaf=10 "
                                        "num_threads=1",
                                        nullptr, &ds));
  ASSERT_EQ(0, FLC_DatasetSetField(ds, "label", y1.data(), nrow, C_API_DTYPE_FLOAT32));

  const char* train_params =
      "device_type=cpu verbosity=-1 objective=regression linear_tree=true deterministic=true seed=7 "
      "num_leaves=7 min_data_in_leaf=10 num_threads=1";
  BoosterHandle src = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(ds, train_params, &src));
  int comp = 0, empty = 0;
  ASSERT_EQ(0, FLC_BoosterUpdateManyIters(src, 5, 0, &comp, &empty));

  // RefitMany with predict_parameters num_threads=pred_threads vs refit parameters num_threads=1.
  const int pred_threads = ClampOmpTeam(6, MaxSafeOmpTeam());
  const std::string pred_params = "num_threads=" + std::to_string(pred_threads);
  BoosterHandle refitted[2] = {nullptr, nullptr};
  ASSERT_EQ(0, FLC_BoosterRefitManyForMat(src, X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                          pred_params.c_str(), ds, train_params, targets.data(), 2, refitted));

  // Compare target 1 against standalone single-threaded Refit using num_threads=1.
  ASSERT_EQ(0, FLC_DatasetSetField(ds, "label", y2.data(), nrow, C_API_DTYPE_FLOAT32));
  BoosterHandle standalone = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(ds, train_params, &standalone));
  ASSERT_EQ(0, FLC_BoosterMerge(standalone, src));
  std::vector<double> leaf_d(static_cast<size_t>(nrow) * 5, 0.0);
  int64_t leaf_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(src, X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                        C_API_PREDICT_LEAF_INDEX, 0, -1, pred_params.c_str(), &leaf_len, leaf_d.data()));
  std::vector<int32_t> leaf_i(static_cast<size_t>(leaf_len));
  for (int64_t i = 0; i < leaf_len; ++i) {
    leaf_i[static_cast<size_t>(i)] = static_cast<int32_t>(leaf_d[static_cast<size_t>(i)]);
  }
  ASSERT_EQ(0, FLC_BoosterRefit(standalone, leaf_i.data(), nrow, 5));

  std::vector<double> pred_many(nrow, 0.0), pred_single(nrow, 0.0);
  int64_t l1 = 0, l2 = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(refitted[1], X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                        C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &l1, pred_many.data()));
  ASSERT_EQ(0, FLC_BoosterPredictForMat(standalone, X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                        C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &l2, pred_single.data()));
  for (int i = 0; i < nrow; ++i) {
    EXPECT_DOUBLE_EQ(pred_many[static_cast<size_t>(i)], pred_single[static_cast<size_t>(i)]) << i;
  }

  ASSERT_EQ(0, FLC_BoosterFree(refitted[0]));
  ASSERT_EQ(0, FLC_BoosterFree(refitted[1]));
  ASSERT_EQ(0, FLC_BoosterFree(standalone));
  ASSERT_EQ(0, FLC_BoosterFree(src));
  ASSERT_EQ(0, FLC_DatasetFree(ds));
}
