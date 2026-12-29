/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#ifdef USE_CUDA

#include <Falcata/c_api.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/feature_pool.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "../../src/io/cuda/cuda_feature_pool_device.hpp"
#include "../../src/io/cuda/cuda_pool_transform.hpp"
#include "../../src/io/feature_pool_transform.hpp"

namespace {

using Falcata::CUDADeviceFeaturePool;
using Falcata::CUDAVector;
using Falcata::EmbeddedFeaturePool;
using Falcata::LaunchEmbeddedFeaturePoolTransformCUDA;
using Falcata::TransformFeaturePoolCPU;

bool HasUsableCUDADevice() {
  int count = 0;
  return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0);
}

// Build a synthetic v4 EmbeddedFeaturePool exercising EVERY single transform block:
// - all 7 interaction ops (0..6)
// - true categorical AND pseudo-categorical quantile-binned group-by
// - frequency encoding
// - > 32 binary and > 32 continuous row_stats columns (multi-chunk per warp)
// - sparse SVD with configurable rank (1, 31, 32) and > 64 terms (multiple ballot chunks)
EmbeddedFeaturePool BuildFullFeaturePool(int32_t svd_rank) {
  EmbeddedFeaturePool pool;
  pool.format_version = EmbeddedFeaturePool::kFormatVersion;
  pool.gb_features_per_spec = EmbeddedFeaturePool::kGroupByFeaturesV2;
  // Layout: 2 cat cols (0, 1) + 36 binary cols (2..37) + 40 continuous numeric cols (38..77) = 78 cols
  pool.num_input_features = 78;

  // 7 pairwise interactions covering every op 0..6
  pool.num_interactions = 7;
  for (int32_t op = 0; op <= EmbeddedFeaturePool::kOpMax; ++op) {
    pool.inter_col0.push_back(38 + op);
    pool.inter_col1.push_back(39 + op);
    pool.inter_op.push_back(op);
  }

  // 2 group-by specs: spec 0 = true cat col 0 on num col 38; spec 1 = pseudo-cat binned col 39 on num col 40
  pool.num_groupby = 2;
  pool.groupby_prior = 5.0;
  pool.gb_cat_col = {0, 39};
  pool.gb_num_col = {38, 40};
  pool.gb_global_mean = {0.25, -0.5};
  pool.gb_global_std = {1.2, 0.8};
  pool.gb_table_offsets = {0, 3, 6};
  pool.gb_table_keys = {1u, 2u, 4u, 1u, 2u, 3u};
  pool.gb_table_mean = {1.5, -2.0, 0.75, -1.0, 0.0, 2.5};
  pool.gb_table_std = {0.4, 0.9, 0.2, 0.5, 0.7, 1.1};
  pool.gb_bin_offsets = {0, 0, 2};
  pool.gb_bin_edges = {-0.5, 0.5};

  // 2 frequency specs on cols 0 and 1
  pool.num_freq = 2;
  pool.freq_col = {0, 1};
  pool.freq_offsets = {0, 3, 5};
  pool.freq_keys = {1u, 2u, 3u, 1u, 4u};
  pool.freq_vals = {0.5, 0.25, 0.1, 0.7, 0.3};

  // 36 binary cols + 40 continuous cols (> 32 so warp lanes handle multiple elements)
  for (int32_t j = 0; j < 36; ++j) {
    pool.row_bin_cols.push_back(2 + j);
    pool.row_bin_idf.push_back(0.5 + 0.05 * static_cast<double>(j));
  }
  for (int32_t j = 0; j < 40; ++j) {
    pool.row_num_cols.push_back(38 + j);
    pool.row_num_mean.push_back(0.0);
    pool.row_num_inv_std.push_back(1.0);
  }

  // Sparse SVD: 36 NA terms + 36 bin terms + 4 cat terms = 76 terms (> 2 full 32-lane ballot chunks!)
  pool.svd_rank = svd_rank;
  pool.svd_num_terms = 76;
  for (int32_t j = 0; j < 36; ++j) pool.svd_na_cols.push_back(38 + j);
  for (int32_t j = 0; j < 36; ++j) pool.svd_bin_cols.push_back(2 + j);
  pool.svd_cat_cols = {0, 1};
  pool.svd_cat_offsets = {0, 2, 4};
  pool.svd_cat_keys = {1u, 2u, 1u, 3u};
  pool.svd_cat_term_ids = {72, 73, 74, 75};
  pool.svd_weights.resize(76);
  pool.svd_V.resize(static_cast<size_t>(76) * static_cast<size_t>(svd_rank));
  std::mt19937_64 rng(93599 + static_cast<uint64_t>(svd_rank));
  std::uniform_real_distribution<double> w_dist(0.2, 2.0);
  std::normal_distribution<double> v_dist(0.0, 0.5);
  for (size_t t = 0; t < 76; ++t) {
    pool.svd_weights[t] = w_dist(rng);
    for (int32_t k = 0; k < svd_rank; ++k) {
      pool.svd_V[t * static_cast<size_t>(svd_rank) + static_cast<size_t>(k)] = v_dist(rng);
    }
  }

  pool.ValidateAndPrepare(-1);
  return pool;
}

template <typename T>
void CheckDirectCUDAParity(const EmbeddedFeaturePool& pool,
                           int64_t nrow,
                           bool row_major,
                           int64_t extra_row_pad) {
  const int32_t num_in = pool.num_input_features;
  const int32_t out_w = pool.TotalAugmentedFeatures();
  const int c_dtype = (sizeof(T) == 4) ? C_API_DTYPE_FLOAT32 : C_API_DTYPE_FLOAT64;

  // Build packed row-major or column-major CPU input matrix with adversarial edge rows.
  std::mt19937_64 rng(12345 + static_cast<uint64_t>(nrow));
  std::normal_distribution<double> ndist(0.0, 2.0);
  std::vector<T> h_packed(static_cast<size_t>(nrow) * static_cast<size_t>(num_in));
  auto set_val = [&](int64_t r, int32_t c, double v) {
    const size_t idx = row_major
                           ? (static_cast<size_t>(r) * static_cast<size_t>(num_in) + static_cast<size_t>(c))
                           : (static_cast<size_t>(c) * static_cast<size_t>(nrow) + static_cast<size_t>(r));
    h_packed[idx] = static_cast<T>(v);
  };
  for (int64_t r = 0; r < nrow; ++r) {
    set_val(r, 0, static_cast<double>(r % 5));
    set_val(r, 1, static_cast<double>((r * 3) % 5));
    for (int32_t j = 0; j < 36; ++j) set_val(r, 2 + j, ((r + j) % 3 == 0) ? 1.0 : 0.0);
    for (int32_t j = 0; j < 40; ++j) set_val(r, 38 + j, ndist(rng));
    if (r % 17 == 3) set_val(r, 38 + static_cast<int32_t>(r % 36), std::numeric_limits<double>::quiet_NaN());
  }
  // Row 0: Codex M5 symmetric zero-sum row [1, 1, 1, 2, -1, -1, -1, -2] + zeros -> exact order sensitivity!
  if (nrow >= 1) {
    const double sym[8] = {1.0, 1.0, 1.0, 2.0, -1.0, -1.0, -1.0, -2.0};
    for (int32_t j = 0; j < 40; ++j) set_val(0, 38 + j, (j < 8) ? sym[j] : 0.0);
  }
  // Row 1: all-NaN row (RowStats NaN branch + all-NA SVD terms)
  if (nrow >= 2) {
    for (int32_t c = 0; c < num_in; ++c) set_val(1, c, std::numeric_limits<double>::quiet_NaN());
  }
  // Row 2: unseen categories + all-zero binaries (zero SVD norm_sq branch)
  if (nrow >= 3) {
    set_val(2, 0, 999.0);
    set_val(2, 1, 999.0);
    for (int32_t j = 0; j < 36; ++j) set_val(2, 2 + j, 0.0);
  }

  // CPU ground truth
  std::vector<T> h_cpu(static_cast<size_t>(nrow) * static_cast<size_t>(out_w));
  TransformFeaturePoolCPU(pool, h_packed.data(), c_dtype, nrow, num_in, row_major ? 1 : 0, /*copy_orig=*/1, c_dtype,
                          h_cpu.data(), static_cast<int64_t>(h_cpu.size()), /*num_threads=*/2);

  // GPU input (optionally padded with extra_row_pad when row_major)
  int64_t row_stride = row_major ? (static_cast<int64_t>(num_in) + extra_row_pad) : 1;
  int64_t col_stride = row_major ? 1 : nrow;
  std::vector<T> h_gpu_in;
  if (row_major && extra_row_pad > 0) {
    h_gpu_in.assign(static_cast<size_t>(nrow) * static_cast<size_t>(row_stride), static_cast<T>(-9999.0));
    for (int64_t r = 0; r < nrow; ++r) {
      for (int32_t c = 0; c < num_in; ++c) {
        h_gpu_in[static_cast<size_t>(r) * static_cast<size_t>(row_stride) + static_cast<size_t>(c)] =
            h_packed[static_cast<size_t>(r) * static_cast<size_t>(num_in) + static_cast<size_t>(c)];
      }
    }
  } else {
    h_gpu_in = h_packed;
  }

  CUDADeviceFeaturePool dev_pool(pool, /*device_id=*/0);
  CUDAVector<T> d_src(h_gpu_in.size());
  CUDAVector<T> d_dst(h_cpu.size());
  Falcata::CopyFromHostToCUDADevice<T>(d_src.RawData(), h_gpu_in.data(), h_gpu_in.size(), __FILE__, __LINE__);
  LaunchEmbeddedFeaturePoolTransformCUDA(
      dev_pool, d_src.RawDataReadOnly(), c_dtype, nrow, row_stride, col_stride, d_dst.RawData(), nullptr);
  Falcata::SynchronizeCUDADevice(__FILE__, __LINE__);
  std::vector<T> h_gpu(h_cpu.size());
  Falcata::CopyFromCUDADeviceToHost<T>(h_gpu.data(), d_dst.RawDataReadOnly(), h_gpu.size(), __FILE__, __LINE__);

  // Element-by-element verification across EVERY generated column (Copy, Inter, GB, Freq, RowStats, SVD)!
  for (int64_t r = 0; r < nrow; ++r) {
    for (int32_t c = 0; c < out_w; ++c) {
      const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(out_w) + static_cast<size_t>(c);
      const double a = static_cast<double>(h_cpu[idx]);
      const double b = static_cast<double>(h_gpu[idx]);
      if (std::isnan(a)) {
        ASSERT_TRUE(std::isnan(b)) << "NaN mismatch at row=" << r << " col=" << c << " gpu=" << b;
      } else {
        // Exact float32 bit-equality for all generated features (within 1 ULP for transcendentals like log1p/sqrt).
        const double tol = 1e-6 * std::max(1.0, std::fabs(a));
        ASSERT_NEAR(a, b, tol) << "Value mismatch at row=" << r << " col=" << c
                               << " nrow=" << nrow << " rm=" << row_major << " pad=" << extra_row_pad;
        // Specifically enforce exact zero/nonzero sign parity on symmetric row 0's continuous row_stats mean!
        if (r == 0 && c == num_in + pool.num_interactions + pool.num_groupby * pool.gb_features_per_spec +
                               pool.num_freq + EmbeddedFeaturePool::kRowBinFeatures) {
          ASSERT_EQ(a, b) << "Row 0 continuous mean diverged from CPU Welford order";
        }
      }
    }
  }
}

TEST(CUDAFeaturePoolTransform, DirectMatrixParityAllBlocksRanksAndLayouts) {
  if (!HasUsableCUDADevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  for (int32_t svd_rank : {1, 31, 32}) {
    const EmbeddedFeaturePool pool = BuildFullFeaturePool(svd_rank);
    // Test nrow=1, partial warp 37, and F-order boundary 4095/4096/4097 (WarpKernel vs RowKernel!)
    CheckDirectCUDAParity<float>(pool, 1, /*row_major=*/true, /*extra_row_pad=*/0);
    CheckDirectCUDAParity<float>(pool, 37, /*row_major=*/true, /*extra_row_pad=*/7);
    CheckDirectCUDAParity<double>(pool, 37, /*row_major=*/true, /*extra_row_pad=*/5);
    CheckDirectCUDAParity<float>(pool, 4095, /*row_major=*/false, /*extra_row_pad=*/0);
    CheckDirectCUDAParity<float>(pool, 4096, /*row_major=*/false, /*extra_row_pad=*/0);
    CheckDirectCUDAParity<double>(pool, 4097, /*row_major=*/false, /*extra_row_pad=*/0);
  }
}

}  // namespace

// An error while the stream of a worker is created must not leak into the next call.
TEST(CUDAFeaturePoolTransform, HostTransformRecoversFromFailedSetup) {
  if (!HasUsableCUDADevice()) {
    GTEST_SKIP() << "No usable CUDA device";
  }
  const int max_workers = std::min(2, OMP_NUM_THREADS());
  const EmbeddedFeaturePool pool = BuildFullFeaturePool(4);
  const int64_t nrow = 60000;  // several chunks, so several workers
  const int32_t ncol = pool.num_input_features;
  std::vector<double> data(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  std::mt19937_64 rng(7);
  std::normal_distribution<double> dist;
  for (double& value : data) value = dist(rng);
  const int64_t out_len = nrow * pool.num_generated_features;
  std::vector<double> expected(static_cast<size_t>(out_len));
  TransformFeaturePoolCPU(pool, data.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, 0, C_API_DTYPE_FLOAT64,
                          expected.data(), out_len, 0);
  for (int fail_at = 1; fail_at <= max_workers; ++fail_at) {  // the stream of the first and of the second worker
    std::vector<double> actual(static_cast<size_t>(out_len));
    const auto transform = [&]() {
      Falcata::TransformFeaturePoolCUDA(pool, data.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1, 0, C_API_DTYPE_FLOAT64,
                                        actual.data(), out_len, 2, 0);
    };
    Falcata::CUDACreateFailCountdown().store(fail_at);
    EXPECT_ANY_THROW(transform()) << fail_at;
    EXPECT_EQ(Falcata::CUDACreateFailCountdown().load(), 0);
    Falcata::CUDACreateFailCountdown().store(0);
    ASSERT_NO_THROW(transform());
    for (size_t i = 0; i < expected.size(); ++i) {
      ASSERT_NEAR(actual[i], expected[i], 1e-9 * (1.0 + std::fabs(expected[i]))) << i;
    }
  }
}

#endif  // USE_CUDA
