/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "../../src/c_api_predict_batch_threads.hpp"

// Predictor sized its per-thread feature buffers with OMP_NUM_THREADS() when it
// was built (num_threads=1 for this FastConfig) but indexed them with
// omp_get_thread_num() at call time. A caller predicting single rows from its
// own OpenMP parallel region, a common way to use the fast single-row API,
// indexed past the buffers.
TEST(PredictorThreads, SingleRowFastFromCallerParallelRegion) {
  const int nrow = 400, ncol = 6;
  std::vector<double> X(nrow * ncol);
  std::vector<float> y(nrow);
  for (int i = 0; i < nrow; ++i) {
    for (int j = 0; j < ncol; ++j) {
      X[i * ncol + j] = std::sin(0.37 * i + 1.3 * j) + 0.1 * j;
    }
    y[i] = static_cast<float>(X[i * ncol] + 0.5 * X[i * ncol + 1] > 0.3);
  }
  DatasetHandle dataset = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, "verbosity=-1 min_data_in_bin=1",
                                        nullptr, &dataset));
  ASSERT_EQ(0, FLC_DatasetSetField(dataset, "label", y.data(), nrow, C_API_DTYPE_FLOAT32));
  BoosterHandle booster = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(dataset, "objective=binary verbosity=-1 num_leaves=7 min_data_in_leaf=5", &booster));
  for (int it = 0; it < 5; ++it) {
    int finished = 0;
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster, &finished));
  }

  std::vector<double> expected(nrow);
  int64_t out_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(booster, X.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, C_API_PREDICT_NORMAL,
                                        0, -1, "num_threads=1", &out_len, expected.data()));

  for (const int predict_type : {C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE, C_API_PREDICT_LEAF_INDEX}) {
    FastConfigHandle fast_config = nullptr;
    ASSERT_EQ(0, FLC_BoosterPredictForMatSingleRowFastInit(booster, predict_type, 0, -1, C_API_DTYPE_FLOAT64, ncol,
                                                           "num_threads=1", &fast_config));
    std::vector<double> got(nrow * 8, 0.0);
    std::vector<int> rc(nrow, -1);
#pragma omp parallel for num_threads(4) schedule(static, 1)
    for (int i = 0; i < nrow; ++i) {
      int64_t len = 0;
      rc[i] = FLC_BoosterPredictForMatSingleRowFast(fast_config, X.data() + i * ncol, &len, got.data() + i * 8);
    }
    for (int i = 0; i < nrow; ++i) {
      ASSERT_EQ(rc[i], 0) << i;
      if (predict_type == C_API_PREDICT_NORMAL) {
        EXPECT_DOUBLE_EQ(got[i * 8], expected[i]) << i;
      }
    }
    FLC_FastConfigFree(fast_config);
  }
  FLC_BoosterFree(booster);
  FLC_DatasetFree(dataset);
}

TEST(PredictorThreads, ThresholdCostModelAndDecisionBounds) {
  using Falcata::ChoosePredictBatchThreads;
  using Falcata::ComputeSerialBatchWorkThresholdFromWakeUs;
  using Falcata::kMaxSerialBatchWork;
  using Falcata::kMinSerialBatchWork;

  // Spinning OpenMP runtime (~2-10 us wake) lowers threshold to kMinSerialBatchWork (1024).
  EXPECT_EQ(ComputeSerialBatchWorkThresholdFromWakeUs(2.5, 8), kMinSerialBatchWork);
  EXPECT_EQ(ComputeSerialBatchWorkThresholdFromWakeUs(5.0, 24), kMinSerialBatchWork);

  // Moderate wake latency lands strictly inside (kMinSerialBatchWork, kMaxSerialBatchWork).
  const int64_t mid = ComputeSerialBatchWorkThresholdFromWakeUs(50.0, 8);
  EXPECT_GT(mid, kMinSerialBatchWork);
  EXPECT_LT(mid, kMaxSerialBatchWork);

  // Slow/futex-sleeping wake (~200+ us) clamps at kMaxSerialBatchWork (8192), never above.
  EXPECT_EQ(ComputeSerialBatchWorkThresholdFromWakeUs(200.0, 8), kMaxSerialBatchWork);
  EXPECT_EQ(ComputeSerialBatchWorkThresholdFromWakeUs(5000.0, 24), kMaxSerialBatchWork);

  // Invalid / degenerate inputs fail safely to kMaxSerialBatchWork.
  EXPECT_EQ(ComputeSerialBatchWorkThresholdFromWakeUs(2.0, 1), kMaxSerialBatchWork);
  EXPECT_EQ(ComputeSerialBatchWorkThresholdFromWakeUs(2.0, 0), kMaxSerialBatchWork);
  EXPECT_EQ(ComputeSerialBatchWorkThresholdFromWakeUs(-1.0, 8), kMaxSerialBatchWork);
  EXPECT_EQ(ComputeSerialBatchWorkThresholdFromWakeUs(std::numeric_limits<double>::quiet_NaN(), 8),
            kMaxSerialBatchWork);
  EXPECT_EQ(ComputeSerialBatchWorkThresholdFromWakeUs(std::numeric_limits<double>::infinity(), 8),
            kMaxSerialBatchWork);

  // Direct boundary checks on ChoosePredictBatchThreads.
  EXPECT_EQ(ChoosePredictBatchThreads(1, 1000, 50000), 1);
  EXPECT_EQ(ChoosePredictBatchThreads(8, 1, 50000), 1);
  EXPECT_EQ(ChoosePredictBatchThreads(8, 100, kMinSerialBatchWork - 1), 1);
  EXPECT_EQ(ChoosePredictBatchThreads(8, 100, kMaxSerialBatchWork), 8);

  // Inside an outer OpenMP parallel region, omp_in_parallel() keeps the intermediate band serial.
  int inner_choices[4] = {0, 0, 0, 0};
  int inner_was_parallel[4] = {0, 0, 0, 0};
#pragma omp parallel for num_threads(4) schedule(static, 1)
  for (int t = 0; t < 4; ++t) {
#ifdef _OPENMP
    inner_was_parallel[t] = omp_in_parallel() ? 1 : 0;
#endif
    inner_choices[t] = ChoosePredictBatchThreads(4, 64, 3200);
  }
  for (int t = 0; t < 4; ++t) {
    if (inner_was_parallel[t]) {
      EXPECT_EQ(inner_choices[t], 1) << t;
    }
  }
}

TEST(PredictorThreads, AdaptiveBatchThresholdParityAndNestedParallel) {
  const int nrow_max = 1000, ncol = 12;
  std::vector<double> X64(nrow_max * ncol);
  std::vector<float> X32(nrow_max * ncol);
  std::vector<std::vector<double>> Xcols(ncol, std::vector<double>(nrow_max));
  std::vector<float> y(nrow_max);
  for (int i = 0; i < nrow_max; ++i) {
    for (int j = 0; j < ncol; ++j) {
      const double v = std::sin(0.23 * i + 0.91 * j) + 0.05 * j;
      X64[i * ncol + j] = v;
      X32[i * ncol + j] = static_cast<float>(v);
      Xcols[j][i] = v;
    }
    y[i] = static_cast<float>(X64[i * ncol] - 0.4 * X64[i * ncol + 1] > 0.1);
  }
  std::vector<const void*> col_ptrs(ncol);
  std::vector<const uint8_t*> col_masks(ncol, nullptr);
  std::vector<int> col_dtypes(ncol, C_API_DTYPE_FLOAT64);
  std::vector<int64_t> col_strides(ncol, static_cast<int64_t>(sizeof(double)));
  std::vector<int> col_flags(ncol, 0);
  for (int j = 0; j < ncol; ++j) {
    col_ptrs[j] = Xcols[j].data();
  }

  DatasetHandle dataset = nullptr;
  ASSERT_EQ(0, FLC_DatasetCreateFromMat(X64.data(), C_API_DTYPE_FLOAT64, nrow_max, ncol, 1,
                                        "verbosity=-1 min_data_in_bin=1", nullptr, &dataset));
  ASSERT_EQ(0, FLC_DatasetSetField(dataset, "label", y.data(), nrow_max, C_API_DTYPE_FLOAT32));
  BoosterHandle booster = nullptr;
  ASSERT_EQ(0, FLC_BoosterCreate(dataset, "objective=binary verbosity=-1 num_leaves=15 min_data_in_leaf=5", &booster));
  for (int it = 0; it < 50; ++it) {
    int finished = 0;
    ASSERT_EQ(0, FLC_BoosterUpdateOneIter(booster, &finished));
  }

  // Build CSR representation of X64 for CSR batch parity checks.
  std::vector<int32_t> indptr(nrow_max + 1, 0);
  std::vector<int32_t> indices(nrow_max * ncol);
  std::vector<double> csr_data(nrow_max * ncol);
  for (int i = 0; i < nrow_max; ++i) {
    indptr[i + 1] = (i + 1) * ncol;
    for (int j = 0; j < ncol; ++j) {
      indices[i * ncol + j] = j;
      csr_data[i * ncol + j] = X64[i * ncol + j];
    }
  }

  // Sweep work = nrow * num_iteration across < 1024, [1024, 8192), and >= 8192.
  for (const int nrow : {1, 2, 32, 64, 1000}) {
    for (const int ntrees : {1, 3, 5, 8, 10, 50}) {
      std::vector<double> ref64(nrow), ref32(nrow), ref_csr(nrow), ref_cols(nrow);
      int64_t out_len = 0;
      ASSERT_EQ(0, FLC_BoosterPredictForMat(booster, X64.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                            C_API_PREDICT_NORMAL, 0, ntrees, "num_threads=1", &out_len, ref64.data()));
      ASSERT_EQ(out_len, nrow);
      ASSERT_EQ(0, FLC_BoosterPredictForMat(booster, X32.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                                            C_API_PREDICT_NORMAL, 0, ntrees, "num_threads=1", &out_len, ref32.data()));
      ASSERT_EQ(0, FLC_BoosterPredictForCSR(booster, indptr.data(), C_API_DTYPE_INT32, indices.data(), csr_data.data(),
                                            C_API_DTYPE_FLOAT64, nrow + 1, static_cast<int64_t>(nrow) * ncol, ncol,
                                            C_API_PREDICT_NORMAL, 0, ntrees, "num_threads=1", &out_len,
                                            ref_csr.data()));
      ASSERT_EQ(0, FLC_BoosterPredictForColumnArrays(booster, nrow, ncol, col_ptrs.data(), col_masks.data(),
                                                     col_dtypes.data(), col_strides.data(), col_flags.data(),
                                                     C_API_PREDICT_NORMAL, 0, ntrees, "num_threads=1", &out_len,
                                                     ref_cols.data()));

      for (const int nt : {4, 8}) {
        const std::string param = "num_threads=" + std::to_string(nt);
        std::vector<double> got64(nrow), got32(nrow), got_csr(nrow), got_cols(nrow);
        ASSERT_EQ(0, FLC_BoosterPredictForMat(booster, X64.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
                                              C_API_PREDICT_NORMAL, 0, ntrees, param.c_str(), &out_len, got64.data()));
        ASSERT_EQ(0, FLC_BoosterPredictForMat(booster, X32.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
                                              C_API_PREDICT_NORMAL, 0, ntrees, param.c_str(), &out_len, got32.data()));
        ASSERT_EQ(0, FLC_BoosterPredictForCSR(booster, indptr.data(), C_API_DTYPE_INT32, indices.data(),
                                              csr_data.data(), C_API_DTYPE_FLOAT64, nrow + 1,
                                              static_cast<int64_t>(nrow) * ncol, ncol, C_API_PREDICT_NORMAL, 0, ntrees,
                                              param.c_str(), &out_len, got_csr.data()));
        ASSERT_EQ(0, FLC_BoosterPredictForColumnArrays(booster, nrow, ncol, col_ptrs.data(), col_masks.data(),
                                                       col_dtypes.data(), col_strides.data(), col_flags.data(),
                                                       C_API_PREDICT_NORMAL, 0, ntrees, param.c_str(), &out_len,
                                                       got_cols.data()));
        for (int i = 0; i < nrow; ++i) {
          EXPECT_EQ(got64[i], ref64[i]) << "f64 nrow=" << nrow << " ntrees=" << ntrees << " nt=" << nt;
          EXPECT_EQ(got32[i], ref32[i]) << "f32 nrow=" << nrow << " ntrees=" << ntrees << " nt=" << nt;
          EXPECT_EQ(got_csr[i], ref_csr[i]) << "csr nrow=" << nrow << " ntrees=" << ntrees << " nt=" << nt;
          EXPECT_EQ(got_cols[i], ref_cols[i]) << "cols nrow=" << nrow << " ntrees=" << ntrees << " nt=" << nt;
        }
      }
    }
  }

  // Verify nested OpenMP caller early-exit (omp_in_parallel() skips probing and stays serial).
  const int batch_rows = 64;
  std::vector<double> ref_batch(batch_rows);
  int64_t ref_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(booster, X32.data(), C_API_DTYPE_FLOAT32, batch_rows, ncol, 1,
                                        C_API_PREDICT_NORMAL, 0, 50, "num_threads=1", &ref_len, ref_batch.data()));
  std::vector<std::vector<double>> nested_out(4, std::vector<double>(batch_rows, 0.0));
  std::vector<int> nested_rc(4, -1);
#pragma omp parallel for num_threads(4) schedule(static, 1)
  for (int t = 0; t < 4; ++t) {
    int64_t len = 0;
    nested_rc[t] = FLC_BoosterPredictForMat(booster, X32.data(), C_API_DTYPE_FLOAT32, batch_rows, ncol, 1,
                                            C_API_PREDICT_NORMAL, 0, 50, "num_threads=4", &len, nested_out[t].data());
  }
  for (int t = 0; t < 4; ++t) {
    ASSERT_EQ(nested_rc[t], 0) << t;
    for (int i = 0; i < batch_rows; ++i) {
      EXPECT_EQ(nested_out[t][i], ref_batch[i]) << "nested t=" << t << " i=" << i;
    }
  }

  // Verify concurrent std::thread callers triggering simultaneous first-time probes.
  const std::vector<int> thread_counts = {2, 3, 5, 6};
  std::vector<std::vector<double>> conc_out(thread_counts.size(), std::vector<double>(batch_rows, 0.0));
  std::vector<int> conc_rc(thread_counts.size(), -1);
  std::vector<std::thread> workers;
  for (size_t idx = 0; idx < thread_counts.size(); ++idx) {
    workers.emplace_back([&, idx]() {
      const std::string param = "num_threads=" + std::to_string(thread_counts[idx]);
      int64_t len = 0;
      conc_rc[idx] = FLC_BoosterPredictForMat(booster, X32.data(), C_API_DTYPE_FLOAT32, batch_rows, ncol, 1,
                                              C_API_PREDICT_NORMAL, 0, 50, param.c_str(), &len, conc_out[idx].data());
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  for (size_t idx = 0; idx < thread_counts.size(); ++idx) {
    ASSERT_EQ(conc_rc[idx], 0) << idx;
    for (int i = 0; i < batch_rows; ++i) {
      EXPECT_EQ(conc_out[idx][i], ref_batch[i]) << "conc idx=" << idx << " i=" << i;
    }
  }

  FLC_BoosterFree(booster);
  FLC_DatasetFree(dataset);
}
