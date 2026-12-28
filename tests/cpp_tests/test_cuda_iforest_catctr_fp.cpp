/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/cat_ctr_pool.h>
#include <Falcata/feature_pool.h>
#include <Falcata/isolation_forest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../../src/io/cat_ctr_transform.hpp"
#include "../../src/io/feature_pool_transform.hpp"

namespace Falcata {
namespace {

bool HasCudaDeviceP4() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

uint64_t NextRngP4(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

double ComputeRocAucP4(const std::vector<int>& y, const std::vector<double>& scores) {
  const size_t n = y.size();
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](size_t a, size_t b) { return scores[a] > scores[b]; });
  double n_pos = 0.0, n_neg = 0.0;
  for (int v : y) {
    if (v == 1) ++n_pos;
    else ++n_neg;
  }
  double tp = 0.0, fp = 0.0;
  double prev_tpr = 0.0, prev_fpr = 0.0;
  double auc = 0.0;
  for (size_t i = 0; i < n;) {
    size_t j = i;
    while (j < n && scores[order[j]] == scores[order[i]]) {
      if (y[order[j]] == 1) ++tp;
      else ++fp;
      ++j;
    }
    const double tpr = tp / std::max(1.0, n_pos);
    const double fpr = fp / std::max(1.0, n_neg);
    auc += (fpr - prev_fpr) * 0.5 * (tpr + prev_tpr);
    prev_tpr = tpr;
    prev_fpr = fpr;
    i = j;
  }
  return auc;
}

// ============================================================================
// 1. Isolation Forest max_samples > 1024 on CUDA
// ============================================================================

TEST(CUDAIForestLargeSamplesTest, ExactParityAxisAndOblique) {
  if (!HasCudaDeviceP4()) {
    GTEST_SKIP() << "No CUDA device available";
  }

  constexpr int64_t kInliers = 8500;
  constexpr int64_t kOutliers = 250;
  constexpr int64_t kNrow = kInliers + kOutliers;
  constexpr int32_t kNcol = 8;

  std::mt19937_64 rng(202604);
  std::normal_distribution<float> ndist(0.0f, 1.0f);
  std::uniform_real_distribution<float> udist(-7.0f, 7.0f);

  std::vector<float> X(static_cast<size_t>(kNrow) * static_cast<size_t>(kNcol));
  std::vector<int> y(static_cast<size_t>(kNrow), 0);
  for (int64_t r = 0; r < kNrow; ++r) {
    const bool is_out = (r >= kInliers);
    y[static_cast<size_t>(r)] = is_out ? 1 : 0;
    for (int32_t c = 0; c < kNcol; ++c) {
      float v = is_out ? udist(rng) : ndist(rng);
      if (is_out && std::fabs(v) < 3.5f) v = (v >= 0.0f ? 4.5f : -4.5f);
      if (!is_out && r % 53 == 0 && c == (r % kNcol)) v = std::numeric_limits<float>::quiet_NaN();
      X[static_cast<size_t>(r) * static_cast<size_t>(kNcol) + static_cast<size_t>(c)] = v;
    }
  }

  for (int32_t max_samples : {2048, 4096, 8192}) {
    for (int32_t split_axis : {kIsolationSplitAxisAligned, kIsolationSplitSparseOblique}) {
      const int32_t n_trees = (max_samples == 8192) ? 24 : 32;
      const int32_t min_leaf = (max_samples == 4096) ? 4 : 1;
      const int32_t max_feats = (max_samples == 4096) ? 6 : 0;
      const int32_t bootstrap = (max_samples == 2048) ? 1 : 0;

      std::unique_ptr<IsolationForestModel> m_cpu;
      std::unique_ptr<IsolationForestModel> m_gpu;
      FitIsolationForestEx(X.data(), kNrow, kNcol, n_trees, max_samples, /*max_depth=*/0,
                           min_leaf, split_axis, /*oblique_num_features=*/3, max_feats, bootstrap,
                           /*use_cuda=*/0, /*gpu_device_id=*/0, /*seed=*/12345ULL, /*num_threads=*/4, &m_cpu);
      FitIsolationForestEx(X.data(), kNrow, kNcol, n_trees, max_samples, /*max_depth=*/0,
                           min_leaf, split_axis, /*oblique_num_features=*/3, max_feats, bootstrap,
                           /*use_cuda=*/1, /*gpu_device_id=*/0, /*seed=*/12345ULL, /*num_threads=*/4, &m_gpu);
      ASSERT_NE(m_cpu, nullptr);
      ASSERT_NE(m_gpu, nullptr);
      ASSERT_EQ(m_gpu->effective_samples, max_samples);
      ASSERT_TRUE(m_gpu->trained_on_cuda);

      std::vector<double> s_cpu(static_cast<size_t>(kNrow), 0.0);
      std::vector<double> s_gpu(static_cast<size_t>(kNrow), 0.0);
      std::vector<double> s_gpu_on_cpu(static_cast<size_t>(kNrow), 0.0);
      ScoreIsolationForest(*m_cpu, X.data(), kNrow, kNcol, /*use_cuda=*/0, 4, s_cpu.data());
      ScoreIsolationForest(*m_gpu, X.data(), kNrow, kNcol, /*use_cuda=*/1, 4, s_gpu.data());
      ScoreIsolationForest(*m_gpu, X.data(), kNrow, kNcol, /*use_cuda=*/0, 4, s_gpu_on_cpu.data());

      for (int64_t r = 0; r < kNrow; ++r) {
        ASSERT_TRUE(std::isfinite(s_gpu[static_cast<size_t>(r)]));
        ASSERT_NEAR(s_cpu[static_cast<size_t>(r)], s_gpu[static_cast<size_t>(r)], 1e-12)
            << "Mismatch at max_samples=" << max_samples << " axis=" << split_axis << " row=" << r;
        ASSERT_NEAR(s_gpu[static_cast<size_t>(r)], s_gpu_on_cpu[static_cast<size_t>(r)], 1e-12);
      }

      const double auc = ComputeRocAucP4(y, s_gpu);
      EXPECT_GT(auc, 0.96) << "Low AUC for max_samples=" << max_samples << " axis=" << split_axis;

      // Verify FLIF serialization roundtrip of GPU-trained large-sample model.
      std::string flif_bytes;
      SerializeIsolationForest(*m_gpu, -0.5, &flif_bytes);
      std::unique_ptr<IsolationForestModel> m_rt;
      double rt_off = 0.0;
      DeserializeIsolationForest(flif_bytes.data(), flif_bytes.size(), 0, &m_rt, &rt_off);
      ASSERT_NE(m_rt, nullptr);
      std::vector<double> s_rt(static_cast<size_t>(kNrow), 0.0);
      ScoreIsolationForest(*m_rt, X.data(), kNrow, kNcol, /*use_cuda=*/1, 4, s_rt.data());
      for (int64_t r = 0; r < kNrow; ++r) {
        ASSERT_NEAR(s_gpu[static_cast<size_t>(r)], s_rt[static_cast<size_t>(r)], 1e-13);
      }
    }
  }
}

// ============================================================================
// 2. CatCTRPool CUDA fit: fold_ids, RSFC specs, max_order=0
// ============================================================================

void AssertCatCTRPoolsNearEqual(const EmbeddedCatCTRPool& a, const EmbeddedCatCTRPool& b) {
  ASSERT_EQ(a.num_raw_features, b.num_raw_features);
  ASSERT_EQ(a.num_ctr_features, b.num_ctr_features);
  ASSERT_EQ(a.num_targets, b.num_targets);
  ASSERT_EQ(a.num_specs, b.num_specs);
  ASSERT_EQ(a.spec_col0, b.spec_col0);
  ASSERT_EQ(a.spec_col1, b.spec_col1);
  ASSERT_EQ(a.rsfc_spec_offsets, b.rsfc_spec_offsets);
  ASSERT_EQ(a.rsfc_spec_cols, b.rsfc_spec_cols);
  ASSERT_EQ(a.col_bin_offsets, b.col_bin_offsets);
  ASSERT_EQ(a.col_bin_edges, b.col_bin_edges);
  ASSERT_EQ(a.table_offsets, b.table_offsets);
  ASSERT_EQ(a.table_keys, b.table_keys);
  ASSERT_EQ(a.table_counts.size(), b.table_counts.size());
  for (size_t i = 0; i < a.table_counts.size(); ++i) {
    const double tol = 1e-5 * std::max(1.0, static_cast<double>(std::fabs(a.table_counts[i])));
    ASSERT_NEAR(a.table_counts[i], b.table_counts[i], tol) << "table_counts mismatch at " << i;
  }
  ASSERT_EQ(a.table_sums.size(), b.table_sums.size());
  for (size_t i = 0; i < a.table_sums.size(); ++i) {
    const double tol = 1e-5 * std::max(1.0, static_cast<double>(std::fabs(a.table_sums[i])));
    ASSERT_NEAR(a.table_sums[i], b.table_sums[i], tol) << "table_sums mismatch at " << i;
  }
}

TEST(CUDACatCTRFitExtendedTest, FoldIDsRSFCAndMaxOrderZeroParity) {
  if (!HasCudaDeviceP4()) {
    GTEST_SKIP() << "No CUDA device available";
  }

  constexpr int64_t kNrow = 1200;
  constexpr int32_t kNcol = 7;
  const int32_t cat_cols[4] = {0, 1, 2, 3};
  const int32_t num_cols[3] = {4, 5, 6};
  uint64_t rng = 0xabcdef1234567890ULL;

  std::vector<double> X(static_cast<size_t>(kNrow) * static_cast<size_t>(kNcol));
  std::vector<double> y_bin(static_cast<size_t>(kNrow));
  std::vector<double> y_mc(static_cast<size_t>(kNrow));
  std::vector<double> w(static_cast<size_t>(kNrow));
  std::vector<uint8_t> folds(static_cast<size_t>(kNrow));
  for (int64_t r = 0; r < kNrow; ++r) {
    const int c0 = static_cast<int>(NextRngP4(&rng) % 4);
    const int c1 = static_cast<int>(NextRngP4(&rng) % 4);
    const int c2 = static_cast<int>(NextRngP4(&rng) % 3);
    const int c3 = static_cast<int>(NextRngP4(&rng) % 5);
    const double n0 = static_cast<double>(NextRngP4(&rng) % 1000) / 1000.0;
    const double n1 = static_cast<double>(NextRngP4(&rng) % 1000) / 1000.0;
    const double n2 = static_cast<double>(NextRngP4(&rng) % 5);  // small int discrete numeric
    X[static_cast<size_t>(r) * kNcol + 0] = (r % 37 == 0) ? std::numeric_limits<double>::quiet_NaN() : c0;
    X[static_cast<size_t>(r) * kNcol + 1] = c1;
    X[static_cast<size_t>(r) * kNcol + 2] = c2;
    X[static_cast<size_t>(r) * kNcol + 3] = c3;
    X[static_cast<size_t>(r) * kNcol + 4] = (r % 41 == 0) ? std::numeric_limits<double>::quiet_NaN() : n0;
    X[static_cast<size_t>(r) * kNcol + 5] = n1;
    X[static_cast<size_t>(r) * kNcol + 6] = n2;
    // Strong 3-way XOR interaction so RSFC retains specs reliably.
    y_bin[static_cast<size_t>(r)] = static_cast<double>(((c0 & 1) ^ (c1 & 1) ^ (n0 > 0.5 ? 1 : 0)) ? 1 : 0);
    y_mc[static_cast<size_t>(r)] = static_cast<double>((c0 + c1 * 2 + (n0 > 0.5 ? 1 : 0)) % 4);
    w[static_cast<size_t>(r)] = (r % 29 == 0) ? 0.0 : (0.5 + static_cast<double>(NextRngP4(&rng) % 5));
    folds[static_cast<size_t>(r)] = static_cast<uint8_t>((r * 3 + 1) % 5);
  }
  const double priors[2] = {1.0, 10.0};

  struct CaseCfg {
    int max_order;
    int32_t max_rsfc;
    int32_t num_classes;
    bool use_folds;
    bool use_weights;
    int n_perms;
  };
  const std::vector<CaseCfg> cases = {
      {2, 0, 1, true, false, 1},   // fold_ids scalar 1-way+2-way
      {2, 0, 4, true, true, 1},    // fold_ids multiclass + weights
      {2, 4, 1, false, false, 1},  // RSFC + OTS scalar
      {2, 4, 1, true, true, 1},    // RSFC + fold_ids scalar (numeric fold-complement re-binning!)
      {2, 4, 4, true, true, 1},    // RSFC + fold_ids multiclass
      {-1, 4, 1, false, false, 2},  // max_order=0 (RSFC-only) + multi-perm OTS
      {-1, 4, 1, true, false, 1},  // max_order=0 (RSFC-only) + fold_ids
      {-1, 4, 4, false, true, 1},  // max_order=0 (RSFC-only) + multiclass OTS
  };

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& cfg = cases[ci];
    const double* y_ptr = (cfg.num_classes > 1) ? y_mc.data() : y_bin.data();
    const double* w_ptr = cfg.use_weights ? w.data() : nullptr;
    const uint8_t* f_ptr = cfg.use_folds ? folds.data() : nullptr;

    const int64_t cap_cols = 200;
    std::vector<double> out_cpu(static_cast<size_t>(kNrow) * static_cast<size_t>(cap_cols), -99.0);
    std::vector<double> out_gpu(static_cast<size_t>(kNrow) * static_cast<size_t>(cap_cols), -99.0);
    int32_t ncols_cpu = 0, ncols_gpu = 0;
    std::unique_ptr<EmbeddedCatCTRPool> pool_cpu, pool_gpu;

    FitCatCTRPoolAndTransform(
        X.data(), C_API_DTYPE_FLOAT64, kNrow, kNcol, 1, cat_cols, 4, y_ptr, w_ptr, f_ptr,
        cfg.max_order, /*max_pairs=*/6, priors, 2, cfg.n_perms, /*seed=*/42ULL, /*num_threads=*/2,
        C_API_DTYPE_FLOAT64, /*copy_orig=*/1, out_cpu.data(), static_cast<int64_t>(out_cpu.size()),
        &ncols_cpu, &pool_cpu, cfg.num_classes, num_cols, 3, cfg.max_rsfc, /*rsfc_min_gain=*/0.005,
        /*use_cuda=*/0, /*gpu_device_id=*/0);
    FitCatCTRPoolAndTransform(
        X.data(), C_API_DTYPE_FLOAT64, kNrow, kNcol, 1, cat_cols, 4, y_ptr, w_ptr, f_ptr,
        cfg.max_order, /*max_pairs=*/6, priors, 2, cfg.n_perms, /*seed=*/42ULL, /*num_threads=*/2,
        C_API_DTYPE_FLOAT64, /*copy_orig=*/1, out_gpu.data(), static_cast<int64_t>(out_gpu.size()),
        &ncols_gpu, &pool_gpu, cfg.num_classes, num_cols, 3, cfg.max_rsfc, /*rsfc_min_gain=*/0.005,
        /*use_cuda=*/1, /*gpu_device_id=*/0);

    ASSERT_EQ(ncols_cpu, ncols_gpu) << "case " << ci;
    ASSERT_NE(pool_cpu, nullptr) << "case " << ci;
    ASSERT_NE(pool_gpu, nullptr) << "case " << ci;
    if (cfg.max_rsfc > 0) {
      ASSERT_GT(pool_gpu->NumRSFCSpecs(), 0) << "case " << ci;
    }
    if (cfg.max_order == -1) {
      ASSERT_EQ(pool_gpu->num_specs, pool_gpu->NumRSFCSpecs()) << "case " << ci;
    }
    AssertCatCTRPoolsNearEqual(*pool_cpu, *pool_gpu);

    const size_t total = static_cast<size_t>(kNrow) * static_cast<size_t>(ncols_cpu);
    for (size_t i = 0; i < total; ++i) {
      if (std::isnan(out_cpu[i])) {
        ASSERT_TRUE(std::isnan(out_gpu[i])) << "NaN mismatch case " << ci << " idx " << i;
      } else {
        const double tol = 1e-6 * std::max(1.0, std::fabs(out_cpu[i]));
        ASSERT_NEAR(out_cpu[i], out_gpu[i], tol) << "Value mismatch case " << ci << " idx " << i;
      }
    }
  }
}

TEST(CUDACatCTRFitExtendedTest, SignedCancellationFoldComplementAndInvalidDevice) {
  if (!HasCudaDeviceP4()) {
    GTEST_SKIP() << "No CUDA device available";
  }

  // Signed regression targets across 4 folds with [0, 1e16, -1e16, 1] cancellation pattern.
  constexpr int64_t kNrow = 200;
  constexpr int32_t kNcol = 2;
  const int32_t cat_cols[2] = {0, 1};
  std::vector<double> X(static_cast<size_t>(kNrow) * kNcol, 0.0);
  std::vector<double> y(static_cast<size_t>(kNrow), 0.0);
  std::vector<uint8_t> folds(static_cast<size_t>(kNrow), 0u);
  const double fold_vals[4] = {0.0, 1e16, -1e16, 1.0};
  for (int64_t r = 0; r < kNrow; ++r) {
    const int f = static_cast<int>(r % 4);
    folds[static_cast<size_t>(r)] = static_cast<uint8_t>(f);
    X[static_cast<size_t>(r) * kNcol + 0] = static_cast<double>((r / 4) % 3);
    X[static_cast<size_t>(r) * kNcol + 1] = static_cast<double>((r / 12) % 2);
    y[static_cast<size_t>(r)] = fold_vals[f];
  }
  const double priors[1] = {1.0};
  std::vector<double> out_cpu(static_cast<size_t>(kNrow) * 20, 0.0);
  std::vector<double> out_gpu(static_cast<size_t>(kNrow) * 20, 0.0);
  int32_t nc_cpu = 0, nc_gpu = 0;
  std::unique_ptr<EmbeddedCatCTRPool> p_cpu, p_gpu;
  FitCatCTRPoolAndTransform(
      X.data(), C_API_DTYPE_FLOAT64, kNrow, kNcol, 1, cat_cols, 2, y.data(), nullptr, folds.data(),
      /*max_order=*/2, /*max_pairs=*/4, priors, 1, 1, 42ULL, 2, C_API_DTYPE_FLOAT64, 1,
      out_cpu.data(), static_cast<int64_t>(out_cpu.size()), &nc_cpu, &p_cpu,
      1, nullptr, 0, 0, 0.0, /*use_cuda=*/0, 0);
  FitCatCTRPoolAndTransform(
      X.data(), C_API_DTYPE_FLOAT64, kNrow, kNcol, 1, cat_cols, 2, y.data(), nullptr, folds.data(),
      /*max_order=*/2, /*max_pairs=*/4, priors, 1, 1, 42ULL, 2, C_API_DTYPE_FLOAT64, 1,
      out_gpu.data(), static_cast<int64_t>(out_gpu.size()), &nc_gpu, &p_gpu,
      1, nullptr, 0, 0, 0.0, /*use_cuda=*/1, 0);
  ASSERT_EQ(nc_cpu, nc_gpu);
  for (size_t i = 0; i < static_cast<size_t>(kNrow) * static_cast<size_t>(nc_cpu); ++i) {
    ASSERT_DOUBLE_EQ(out_cpu[i], out_gpu[i]) << "Mismatch at idx " << i;
  }

  // Invalid GPU ordinal must fail immediately even when RSFC-only selects 0 specs.
  std::unique_ptr<EmbeddedCatCTRPool> p_bad;
  int32_t nc_bad = 0;
  EXPECT_THROW(
      FitCatCTRPoolAndTransform(
          X.data(), C_API_DTYPE_FLOAT64, kNrow, kNcol, 1, cat_cols, 2, y.data(), nullptr, folds.data(),
          /*max_order=*/-1, /*max_pairs=*/0, priors, 1, 1, 42ULL, 2, C_API_DTYPE_FLOAT64, 1,
          out_gpu.data(), static_cast<int64_t>(out_gpu.size()), &nc_bad, &p_bad,
          1, nullptr, 0, /*max_rsfc_specs=*/4, /*rsfc_min_gain=*/10.0, /*use_cuda=*/1, /*gpu_device_id=*/999),
      std::exception);
}

// ============================================================================
// 3. FeaturePool CUDA fit (v2/v3/v4, interactions, group-by, freq, row stats, SVD)
// ============================================================================

TEST(CUDAFeaturePoolFitTest, FullPipelineParityV2V3V4AndSerialization) {
  if (!HasCudaDeviceP4()) {
    GTEST_SKIP() << "No CUDA device available";
  }

  constexpr int64_t kNrow = 1200;
  // 2 cat cols (0, 1) + 8 binary cols (2..9) + 20 continuous numeric cols (10..29) = 30 cols
  // (> 16 numeric cols exercises BOTH Stage 1 fast linear pre-screen AND Stage 2 9-op histogram CV!)
  constexpr int32_t kNcol = 30;
  std::vector<int32_t> cat_cols = {0, 1};
  std::vector<int32_t> num_cols;
  for (int32_t c = 2; c < kNcol; ++c) num_cols.push_back(c);

  std::mt19937_64 rng(777);
  std::normal_distribution<double> ndist(0.0, 1.0);
  std::vector<double> X(static_cast<size_t>(kNrow) * static_cast<size_t>(kNcol));
  std::vector<double> y_reg(static_cast<size_t>(kNrow));
  std::vector<double> y_mc(static_cast<size_t>(kNrow));
  std::vector<uint8_t> folds(static_cast<size_t>(kNrow));

  for (int64_t r = 0; r < kNrow; ++r) {
    const int c0 = static_cast<int>(r % 6);
    const int c1 = static_cast<int>((r * 5) % 8);
    X[static_cast<size_t>(r) * kNcol + 0] = c0;
    X[static_cast<size_t>(r) * kNcol + 1] = c1;
    for (int32_t j = 0; j < 8; ++j) {
      X[static_cast<size_t>(r) * kNcol + 2 + j] = (((r + j * 3) % (j + 2)) == 0) ? 1.0 : 0.0;
    }
    for (int32_t j = 0; j < 20; ++j) {
      double v = ndist(rng);
      if (j == 0) v += static_cast<double>(c0) * 1.8;  // strong group-by signal
      if (j == 1) v += static_cast<double>(c1) * 1.2;
      if (j == 18) v = static_cast<double>(r % 5);      // low-card discrete integer
      if (r % 47 == 0 && j == 4) v = std::numeric_limits<double>::quiet_NaN();
      X[static_cast<size_t>(r) * kNcol + 10 + j] = v;
    }
    const double x10 = X[static_cast<size_t>(r) * kNcol + 10];
    const double x11 = X[static_cast<size_t>(r) * kNcol + 11];
    const double x12 = X[static_cast<size_t>(r) * kNcol + 12];
    const double x13 = X[static_cast<size_t>(r) * kNcol + 13];
    // Strong pairwise multiplicative + difference interactions for regression & multiclass.
    y_reg[static_cast<size_t>(r)] = 2.5 * (x10 * x11) + 1.5 * (x12 - x13) + 0.1 * ndist(rng);
    y_mc[static_cast<size_t>(r)] =
        static_cast<double>((x10 * x11 > 0.0 ? 0 : 1) + (x12 - x13 > 0.0 ? 0 : 2));
    folds[static_cast<size_t>(r)] = static_cast<uint8_t>(r % 4);
  }

  auto run_fp_case = [&](bool use_folds, int32_t num_classes, bool all_numeric_pseudo, int32_t svd_rank) {
    const double* y_ptr = (num_classes > 1) ? y_mc.data() : y_reg.data();
    const uint8_t* f_ptr = use_folds ? folds.data() : nullptr;
    const int32_t* cc_ptr = all_numeric_pseudo ? nullptr : cat_cols.data();
    const int32_t n_cc = all_numeric_pseudo ? 0 : static_cast<int32_t>(cat_cols.size());
    const int32_t max_cols_cap = kNcol + 16 + 5 * 6 + 4 + 10 + 16;

    std::vector<float> out_cpu(static_cast<size_t>(kNrow) * static_cast<size_t>(max_cols_cap), -99.0f);
    std::vector<float> out_gpu(static_cast<size_t>(kNrow) * static_cast<size_t>(max_cols_cap), -99.0f);
    int32_t nc_cpu = 0, nc_gpu = 0;
    std::unique_ptr<EmbeddedFeaturePool> p_cpu, p_gpu;

    const int low_card_gb = all_numeric_pseudo ? 0 : 1;
    FitFeaturePoolAndTransformV4(
        X.data(), C_API_DTYPE_FLOAT64, kNrow, kNcol, 1,
        num_cols.data(), static_cast<int32_t>(num_cols.size()), cc_ptr, n_cc,
        y_ptr, num_classes, f_ptr,
        /*max_interactions=*/12, /*max_groupby_pairs=*/6, /*groupby_prior=*/5.0,
        /*min_interaction_gain=*/0.015, /*max_freq_cols=*/4, /*min_freq_cardinality=*/2,
        /*enable_row_stats=*/1, low_card_gb,
        svd_rank, /*svd_max_terms=*/256, /*svd_seed=*/42ULL,
        /*num_threads=*/2, C_API_DTYPE_FLOAT32, /*copy_orig=*/1,
        out_cpu.data(), static_cast<int64_t>(out_cpu.size()), &nc_cpu, &p_cpu,
        /*use_cuda=*/0, /*gpu_device_id=*/0);

    FitFeaturePoolAndTransformV4(
        X.data(), C_API_DTYPE_FLOAT64, kNrow, kNcol, 1,
        num_cols.data(), static_cast<int32_t>(num_cols.size()), cc_ptr, n_cc,
        y_ptr, num_classes, f_ptr,
        /*max_interactions=*/12, /*max_groupby_pairs=*/6, /*groupby_prior=*/5.0,
        /*min_interaction_gain=*/0.015, /*max_freq_cols=*/4, /*min_freq_cardinality=*/2,
        /*enable_row_stats=*/1, low_card_gb,
        svd_rank, /*svd_max_terms=*/256, /*svd_seed=*/42ULL,
        /*num_threads=*/2, C_API_DTYPE_FLOAT32, /*copy_orig=*/1,
        out_gpu.data(), static_cast<int64_t>(out_gpu.size()), &nc_gpu, &p_gpu,
        /*use_cuda=*/1, /*gpu_device_id=*/0);

    ASSERT_NE(p_cpu, nullptr);
    ASSERT_NE(p_gpu, nullptr);
    if (all_numeric_pseudo) {
      ASSERT_FALSE(p_gpu->gb_bin_edges.empty());
    }
    ASSERT_EQ(nc_cpu, nc_gpu);
    ASSERT_EQ(p_cpu->num_interactions, p_gpu->num_interactions);
    ASSERT_EQ(p_cpu->inter_col0, p_gpu->inter_col0);
    ASSERT_EQ(p_cpu->inter_col1, p_gpu->inter_col1);
    ASSERT_EQ(p_cpu->inter_op, p_gpu->inter_op);
    ASSERT_EQ(p_cpu->num_groupby, p_gpu->num_groupby);
    ASSERT_EQ(p_cpu->gb_cat_col, p_gpu->gb_cat_col);
    ASSERT_EQ(p_cpu->gb_num_col, p_gpu->gb_num_col);
    ASSERT_EQ(p_cpu->gb_table_keys, p_gpu->gb_table_keys);
    ASSERT_EQ(p_cpu->num_freq, p_gpu->num_freq);
    ASSERT_EQ(p_cpu->freq_keys, p_gpu->freq_keys);
    ASSERT_EQ(p_cpu->num_row_stats, p_gpu->num_row_stats);
    ASSERT_EQ(p_cpu->svd_rank, p_gpu->svd_rank);

    const size_t total = static_cast<size_t>(kNrow) * static_cast<size_t>(nc_cpu);
    for (size_t i = 0; i < total; ++i) {
      if (std::isnan(out_cpu[i])) {
        ASSERT_TRUE(std::isnan(out_gpu[i])) << "NaN mismatch at " << i;
      } else {
        const double tol = 1e-4 * std::max(1.0, static_cast<double>(std::fabs(out_cpu[i])));
        ASSERT_NEAR(out_cpu[i], out_gpu[i], tol) << "Mismatch at idx " << i;
      }
    }

    // Serialization roundtrip + TransformFeaturePoolCPU parity.
    std::string text;
    p_gpu->AppendToModelString(&text);
    FeaturePoolHandle h_rt = nullptr;
    ASSERT_EQ(FLC_FeaturePoolFromString(text.c_str(), &h_rt), 0);
    ASSERT_NE(h_rt, nullptr);
    std::vector<float> tr_cpu(total, 0.0f);
    std::vector<float> tr_rt(total, 0.0f);
    TransformFeaturePoolCPU(*p_cpu, X.data(), C_API_DTYPE_FLOAT64, kNrow, kNcol, 1, 1,
                            C_API_DTYPE_FLOAT32, tr_cpu.data(), static_cast<int64_t>(total), 2);
    ASSERT_EQ(FLC_FeaturePoolTransform(h_rt, X.data(), C_API_DTYPE_FLOAT64, kNrow, kNcol, 1, 1,
                                       C_API_DTYPE_FLOAT32, tr_rt.data(), static_cast<int64_t>(total), 2), 0);
    for (size_t i = 0; i < total; ++i) {
      if (std::isnan(tr_cpu[i])) {
        ASSERT_TRUE(std::isnan(tr_rt[i]));
      } else {
        const double tol = 1e-4 * std::max(1.0, static_cast<double>(std::fabs(tr_cpu[i])));
        ASSERT_NEAR(tr_cpu[i], tr_rt[i], tol);
      }
    }
    ASSERT_EQ(FLC_FeaturePoolFree(h_rt), 0);
  };

  run_fp_case(/*use_folds=*/false, /*num_classes=*/1, /*all_numeric_pseudo=*/false, /*svd_rank=*/4);
  run_fp_case(/*use_folds=*/true,  /*num_classes=*/1, /*all_numeric_pseudo=*/false, /*svd_rank=*/4);
  run_fp_case(/*use_folds=*/true,  /*num_classes=*/4, /*all_numeric_pseudo=*/false, /*svd_rank=*/0);
  run_fp_case(/*use_folds=*/true,  /*num_classes=*/1, /*all_numeric_pseudo=*/true,  /*svd_rank=*/0);
}

TEST(CUDAFeaturePoolFitTest, LargeOffsetRowStatsDuplicateColsColMajorAndInvalidDevice) {
  if (!HasCudaDeviceP4()) {
    GTEST_SKIP() << "No CUDA device available";
  }

  // 1) Large-offset continuous features (1e14 +- 1) with fold-OOF row stats.
  constexpr int64_t kNrow = 600;
  constexpr int32_t kNcol = 8;
  std::vector<int32_t> num_cols = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<double> X_off(static_cast<size_t>(kNrow) * kNcol);
  std::vector<double> y_off(static_cast<size_t>(kNrow));
  std::vector<uint8_t> folds(static_cast<size_t>(kNrow));
  std::mt19937_64 rng(9911);
  std::normal_distribution<double> ndist(0.0, 1.0);
  for (int64_t r = 0; r < kNrow; ++r) {
    folds[static_cast<size_t>(r)] = static_cast<uint8_t>(r % 4);
    for (int32_t c = 0; c < kNcol; ++c) {
      X_off[static_cast<size_t>(r) * kNcol + static_cast<size_t>(c)] = 1e14 + ndist(rng);
    }
    y_off[static_cast<size_t>(r)] = ndist(rng);
  }
  std::vector<double> out_cpu(static_cast<size_t>(kNrow) * 32, 0.0);
  std::vector<double> out_gpu(static_cast<size_t>(kNrow) * 32, 0.0);
  int32_t nc_cpu = 0, nc_gpu = 0;
  std::unique_ptr<EmbeddedFeaturePool> p_cpu, p_gpu;
  FitFeaturePoolAndTransformV4(
      X_off.data(), C_API_DTYPE_FLOAT64, kNrow, kNcol, 1,
      num_cols.data(), kNcol, nullptr, 0, y_off.data(), 1, folds.data(),
      /*max_interactions=*/0, /*max_groupby_pairs=*/0, 5.0, 0.05, 0, 2,
      /*enable_row_stats=*/1, 0, 0, 0, 42ULL, 2, C_API_DTYPE_FLOAT64, 1,
      out_cpu.data(), static_cast<int64_t>(out_cpu.size()), &nc_cpu, &p_cpu, 0, 0);
  FitFeaturePoolAndTransformV4(
      X_off.data(), C_API_DTYPE_FLOAT64, kNrow, kNcol, 1,
      num_cols.data(), kNcol, nullptr, 0, y_off.data(), 1, folds.data(),
      /*max_interactions=*/0, /*max_groupby_pairs=*/0, 5.0, 0.05, 0, 2,
      /*enable_row_stats=*/1, 0, 0, 0, 42ULL, 2, C_API_DTYPE_FLOAT64, 1,
      out_gpu.data(), static_cast<int64_t>(out_gpu.size()), &nc_gpu, &p_gpu, 1, 0);
  ASSERT_NE(p_cpu, nullptr);
  ASSERT_NE(p_gpu, nullptr);
  ASSERT_EQ(nc_cpu, nc_gpu);
  ASSERT_EQ(p_cpu->row_num_mean.size(), p_gpu->row_num_mean.size());
  for (size_t j = 0; j < p_cpu->row_num_mean.size(); ++j) {
    ASSERT_NEAR(p_cpu->row_num_mean[j], p_gpu->row_num_mean[j], 1e-6 * std::fabs(p_cpu->row_num_mean[j]));
    ASSERT_NEAR(p_cpu->row_num_inv_std[j], p_gpu->row_num_inv_std[j], 1e-4);
  }
  for (size_t i = 0; i < static_cast<size_t>(kNrow) * static_cast<size_t>(nc_cpu); ++i) {
    ASSERT_NEAR(out_cpu[i], out_gpu[i], 1e-4 * std::max(1.0, std::fabs(out_cpu[i]))) << "idx " << i;
  }

  // 2) Duplicated numeric columns with min_interaction_gain == 0.0 (no spurious 1-ULP pass).
  std::vector<double> X_dup(static_cast<size_t>(kNrow) * 2);
  std::vector<double> y_dup(static_cast<size_t>(kNrow));
  for (int64_t r = 0; r < kNrow; ++r) {
    const double v = ndist(rng);
    X_dup[static_cast<size_t>(r) * 2 + 0] = v;
    X_dup[static_cast<size_t>(r) * 2 + 1] = v;
    y_dup[static_cast<size_t>(r)] = 2.0 * v + 0.1 * ndist(rng);
  }
  const int32_t dup_cols[2] = {0, 1};
  std::unique_ptr<EmbeddedFeaturePool> pd_cpu, pd_gpu;
  int32_t ndup_cpu = 0, ndup_gpu = 0;
  FitFeaturePoolAndTransformV4(
      X_dup.data(), C_API_DTYPE_FLOAT64, kNrow, 2, 1, dup_cols, 2, nullptr, 0, y_dup.data(), 1, folds.data(),
      /*max_interactions=*/4, 0, 5.0, /*min_interaction_gain=*/0.0, 0, 2, 0, 0, 0, 0, 42ULL,
      2, C_API_DTYPE_FLOAT32, 0, nullptr, 0, &ndup_cpu, &pd_cpu, 0, 0);
  FitFeaturePoolAndTransformV4(
      X_dup.data(), C_API_DTYPE_FLOAT64, kNrow, 2, 1, dup_cols, 2, nullptr, 0, y_dup.data(), 1, folds.data(),
      /*max_interactions=*/4, 0, 5.0, /*min_interaction_gain=*/0.0, 0, 2, 0, 0, 0, 0, 42ULL,
      2, C_API_DTYPE_FLOAT32, 0, nullptr, 0, &ndup_gpu, &pd_gpu, 1, 0);
  ASSERT_EQ(ndup_cpu, ndup_gpu);

  // 3) Column-major float32 input -> float64 output parity.
  std::vector<float> X_colmaj(static_cast<size_t>(kNrow) * 4);
  for (int32_t c = 0; c < 4; ++c) {
    for (int64_t r = 0; r < kNrow; ++r) {
      X_colmaj[static_cast<size_t>(c) * static_cast<size_t>(kNrow) + static_cast<size_t>(r)] =
          (c == 0) ? static_cast<float>(r % 5) : static_cast<float>(ndist(rng));
    }
  }
  for (int64_t r = 0; r < kNrow; ++r) {
    const double a = X_colmaj[static_cast<size_t>(1) * kNrow + r];
    const double b = X_colmaj[static_cast<size_t>(2) * kNrow + r];
    y_off[static_cast<size_t>(r)] = 2.0 * a * b + 0.1 * ndist(rng);
  }
  const int32_t cm_nums[3] = {1, 2, 3};
  const int32_t cm_cats[1] = {0};
  std::vector<double> cm_cpu(static_cast<size_t>(kNrow) * 32, 0.0);
  std::vector<double> cm_gpu(static_cast<size_t>(kNrow) * 32, 0.0);
  int32_t ncm_cpu = 0, ncm_gpu = 0;
  std::unique_ptr<EmbeddedFeaturePool> pcm_cpu, pcm_gpu;
  FitFeaturePoolAndTransformV4(
      X_colmaj.data(), C_API_DTYPE_FLOAT32, kNrow, 4, /*is_row_major=*/0,
      cm_nums, 3, cm_cats, 1, y_off.data(), 1, folds.data(),
      4, 3, 5.0, 0.015, 1, 2, 0, 0, 0, 0, 42ULL, 2, C_API_DTYPE_FLOAT64, 1,
      cm_cpu.data(), static_cast<int64_t>(cm_cpu.size()), &ncm_cpu, &pcm_cpu, 0, 0);
  FitFeaturePoolAndTransformV4(
      X_colmaj.data(), C_API_DTYPE_FLOAT32, kNrow, 4, /*is_row_major=*/0,
      cm_nums, 3, cm_cats, 1, y_off.data(), 1, folds.data(),
      4, 3, 5.0, 0.015, 1, 2, 0, 0, 0, 0, 42ULL, 2, C_API_DTYPE_FLOAT64, 1,
      cm_gpu.data(), static_cast<int64_t>(cm_gpu.size()), &ncm_gpu, &pcm_gpu, 1, 0);
  ASSERT_EQ(ncm_cpu, ncm_gpu);
  for (size_t i = 0; i < static_cast<size_t>(kNrow) * static_cast<size_t>(ncm_cpu); ++i) {
    ASSERT_NEAR(cm_cpu[i], cm_gpu[i], 1e-4 * std::max(1.0, std::fabs(cm_cpu[i])));
  }

  // 4) Invalid GPU ordinal fails immediately even when 0 features would be selected.
  std::unique_ptr<EmbeddedFeaturePool> p_bad;
  int32_t nc_bad = 0;
  EXPECT_THROW(
      FitFeaturePoolAndTransformV4(
          X_off.data(), C_API_DTYPE_FLOAT64, kNrow, kNcol, 1,
          num_cols.data(), kNcol, nullptr, 0, y_off.data(), 1, nullptr,
          /*max_interactions=*/0, /*max_groupby_pairs=*/0, 5.0, 0.05, 0, 2,
          /*enable_row_stats=*/0, 0, 0, 0, 42ULL, 2, C_API_DTYPE_FLOAT32, 0,
          nullptr, 0, &nc_bad, &p_bad, /*use_cuda=*/1, /*gpu_device_id=*/999),
      std::exception);
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
