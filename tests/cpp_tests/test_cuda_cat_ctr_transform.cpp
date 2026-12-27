/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <Falcata/cat_ctr_pool.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "../../src/io/cat_ctr_transform.hpp"
#include "../../src/io/cuda/cuda_cat_ctr_device.hpp"

namespace Falcata {
namespace {

uint64_t NextRng(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

bool HasCudaDevice() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

template <typename T>
void VerifyDirectCudaCatCTRParity(const EmbeddedCatCTRPool& pool,
                                  const std::vector<T>& raw_row_major,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int data_type,
                                  bool col_major,
                                  int64_t pad_cols) {
  const int32_t out_width = pool.TotalAugmentedFeatures();
  std::vector<T> cpu_out(static_cast<size_t>(nrow) * static_cast<size_t>(out_width), T(0));
  TransformCatCTRPoolCPU(pool, raw_row_major.data(), data_type, nrow, ncol,
                         /*is_row_major=*/1, /*copy_orig=*/1, data_type, cpu_out.data(), /*num_threads=*/2);

  int64_t row_stride = 0;
  int64_t col_stride = 0;
  std::vector<T> host_src;
  if (col_major) {
    row_stride = 1;
    col_stride = nrow + pad_cols;
    host_src.assign(static_cast<size_t>(ncol) * static_cast<size_t>(col_stride), T(-999.0));
    for (int64_t r = 0; r < nrow; ++r) {
      for (int32_t c = 0; c < ncol; ++c) {
        host_src[static_cast<size_t>(c) * static_cast<size_t>(col_stride) + static_cast<size_t>(r)] =
            raw_row_major[static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(c)];
      }
    }
  } else {
    row_stride = static_cast<int64_t>(ncol) + pad_cols;
    col_stride = 1;
    host_src.assign(static_cast<size_t>(nrow) * static_cast<size_t>(row_stride), T(-999.0));
    for (int64_t r = 0; r < nrow; ++r) {
      for (int32_t c = 0; c < ncol; ++c) {
        host_src[static_cast<size_t>(r) * static_cast<size_t>(row_stride) + static_cast<size_t>(c)] =
            raw_row_major[static_cast<size_t>(r) * static_cast<size_t>(ncol) + static_cast<size_t>(c)];
      }
    }
  }

  CUDADeviceCatCTRPool dev_pool(pool, 0);
  CUDAVector<T> d_src(host_src.size());
  CopyFromHostToCUDADevice<T>(d_src.RawData(), host_src.data(), host_src.size(), __FILE__, __LINE__);
  constexpr size_t kGuard = 64;
  const size_t out_elems = static_cast<size_t>(nrow) * static_cast<size_t>(out_width);
  const T kSentinel = static_cast<T>(-12345.25);
  std::vector<T> host_guard_init(out_elems + 2 * kGuard, kSentinel);
  CUDAVector<T> d_dst_buf(host_guard_init.size());
  CopyFromHostToCUDADevice<T>(d_dst_buf.RawData(), host_guard_init.data(), host_guard_init.size(), __FILE__, __LINE__);

  cudaStream_t stream = nullptr;
  CUDASUCCESS_OR_FATAL(cudaStreamCreate(&stream));
  LaunchEmbeddedCatCTRTransformCUDA(dev_pool, d_src.RawDataReadOnly(), data_type, nrow,
                                    row_stride, col_stride, d_dst_buf.RawData() + kGuard, stream);
  CUDASUCCESS_OR_FATAL(cudaStreamSynchronize(stream));
  CUDASUCCESS_OR_FATAL(cudaStreamDestroy(stream));

  std::vector<T> gpu_guard_out(host_guard_init.size(), T(0));
  CopyFromCUDADeviceToHost<T>(gpu_guard_out.data(), d_dst_buf.RawDataReadOnly(), gpu_guard_out.size(), __FILE__, __LINE__);
  for (size_t g = 0; g < kGuard; ++g) {
    ASSERT_EQ(gpu_guard_out[g], kSentinel) << "Leading guard overwritten at " << g;
    ASSERT_EQ(gpu_guard_out[kGuard + out_elems + g], kSentinel) << "Trailing guard overwritten at " << g;
  }
  const T* gpu_out = gpu_guard_out.data() + kGuard;

  const double tol = 1e-6;
  for (int64_t r = 0; r < nrow; ++r) {
    for (int32_t c = 0; c < out_width; ++c) {
      const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(out_width) + static_cast<size_t>(c);
      const double a = static_cast<double>(cpu_out[idx]);
      const double b = static_cast<double>(gpu_out[idx]);
      if (std::isnan(a)) {
        ASSERT_TRUE(std::isnan(b)) << "NaN mismatch at row=" << r << " col=" << c;
      } else {
        ASSERT_NEAR(a, b, tol) << "Value mismatch at row=" << r << " col=" << c
                               << " num_targets=" << pool.num_targets
                               << " num_priors=" << pool.priors.size()
                               << " col_major=" << col_major << " pad=" << pad_cols;
      }
    }
  }
}

TEST(CUDACatCTRTransformTest, DirectParitySmallAndLargeTargetsAndLayouts) {
  if (!HasCudaDevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }

  constexpr int64_t kFitRows = 512;
  constexpr int32_t kCols = 6;
  const int32_t cat_cols[4] = {0, 1, 2, 3};
  uint64_t rng = 0x123456789abcdef0ULL;

  std::vector<double> X_fit(static_cast<size_t>(kFitRows) * static_cast<size_t>(kCols));
  for (int64_t r = 0; r < kFitRows; ++r) {
    X_fit[static_cast<size_t>(r) * kCols + 0] = static_cast<double>(NextRng(&rng) % 9);
    X_fit[static_cast<size_t>(r) * kCols + 1] = static_cast<double>(NextRng(&rng) % 7);
    X_fit[static_cast<size_t>(r) * kCols + 2] = static_cast<double>(NextRng(&rng) % 5);
    X_fit[static_cast<size_t>(r) * kCols + 3] = static_cast<double>(NextRng(&rng) % 11);
    X_fit[static_cast<size_t>(r) * kCols + 4] = static_cast<double>(NextRng(&rng) % 1000) * 0.01 - 5.0;
    X_fit[static_cast<size_t>(r) * kCols + 5] = static_cast<double>(NextRng(&rng) % 500) * 0.02;
  }

  const int32_t target_cases[] = {1, 3, 7, 8, 17, 31, 32, 33, 63, 64};
  const std::vector<std::vector<double>> prior_cases = {
      {5.0},
      {1.0, 10.0},
      {0.5, 5.0, 25.0},
  };
  const int64_t test_nrows[] = {1, 37, 257};

  for (int32_t nt : target_cases) {
    std::vector<double> y_fit(static_cast<size_t>(kFitRows));
    for (int64_t r = 0; r < kFitRows; ++r) {
      if (nt == 1) {
        y_fit[static_cast<size_t>(r)] = static_cast<double>((r + static_cast<int64_t>(X_fit[r * kCols])) % 2);
      } else {
        y_fit[static_cast<size_t>(r)] =
            static_cast<double>((r * 7 + static_cast<int64_t>(X_fit[r * kCols + 1]) * 3) % nt);
      }
    }

    for (const auto& priors : prior_cases) {
      std::unique_ptr<EmbeddedCatCTRPool> pool;
      int32_t out_cols = 0;
      FitCatCTRPoolAndTransform(
          X_fit.data(), C_API_DTYPE_FLOAT64, kFitRows, kCols, /*is_row_major=*/1,
          cat_cols, 4, y_fit.data(), nullptr, nullptr, /*max_order=*/2, /*max_pairs=*/6,
          priors.data(), static_cast<int>(priors.size()), /*n_perms=*/1, /*seed=*/42,
          /*num_threads=*/2, C_API_DTYPE_FLOAT64, /*copy_orig=*/1, nullptr, 0,
          &out_cols, &pool, nt);
      ASSERT_NE(pool, nullptr);

      for (int64_t nrow : test_nrows) {
        std::vector<float> X_f32(static_cast<size_t>(nrow) * static_cast<size_t>(kCols));
        std::vector<double> X_f64(static_cast<size_t>(nrow) * static_cast<size_t>(kCols));
        for (int64_t r = 0; r < nrow; ++r) {
          for (int32_t c = 0; c < kCols; ++c) {
            double v = 0.0;
            if (c < 4) {
              if (r % 13 == 0 && c == 0) {
                v = std::numeric_limits<double>::quiet_NaN();
              } else if (r % 11 == 0 && c == 1) {
                v = -3.0;
              } else if (r % 17 == 0 && c == 2) {
                v = 9999.0;  // unseen category
              } else {
                v = static_cast<double>(NextRng(&rng) % 13);
              }
            } else {
              v = (r % 19 == 0) ? std::numeric_limits<double>::quiet_NaN()
                                : (static_cast<double>(NextRng(&rng) % 1000) * 0.01 - 5.0);
            }
            X_f64[static_cast<size_t>(r) * kCols + c] = v;
            X_f32[static_cast<size_t>(r) * kCols + c] = static_cast<float>(v);
          }
        }
        VerifyDirectCudaCatCTRParity<float>(*pool, X_f32, nrow, kCols, C_API_DTYPE_FLOAT32, false, 0);
        VerifyDirectCudaCatCTRParity<float>(*pool, X_f32, nrow, kCols, C_API_DTYPE_FLOAT32, false, 3);
        VerifyDirectCudaCatCTRParity<double>(*pool, X_f64, nrow, kCols, C_API_DTYPE_FLOAT64, false, 0);
        VerifyDirectCudaCatCTRParity<double>(*pool, X_f64, nrow, kCols, C_API_DTYPE_FLOAT64, true, 5);
      }
    }
  }
}

TEST(CUDACatCTRTransformTest, DirectParityWithRSFCSpecs) {
  if (!HasCudaDevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }

  constexpr int64_t kFitRows = 1024;
  constexpr int32_t kCols = 6;
  const int32_t cat_cols[3] = {0, 1, 2};
  const int32_t num_cols[3] = {3, 4, 5};
  uint64_t rng = 0xfeedfacecafebeefULL;

  std::vector<double> X_fit(static_cast<size_t>(kFitRows) * static_cast<size_t>(kCols));
  std::vector<double> y_fit(static_cast<size_t>(kFitRows));
  for (int64_t r = 0; r < kFitRows; ++r) {
    const int c0 = static_cast<int>(NextRng(&rng) % 3);
    const int c1 = static_cast<int>(NextRng(&rng) % 3);
    const int c2 = static_cast<int>(NextRng(&rng) % 3);
    const double n0 = static_cast<double>(NextRng(&rng) % 1000) / 1000.0;
    const double n1 = static_cast<double>(NextRng(&rng) % 1000) / 1000.0;
    const double n2 = static_cast<double>(NextRng(&rng) % 1000) / 1000.0;
    X_fit[static_cast<size_t>(r) * kCols + 0] = c0;
    X_fit[static_cast<size_t>(r) * kCols + 1] = c1;
    X_fit[static_cast<size_t>(r) * kCols + 2] = c2;
    X_fit[static_cast<size_t>(r) * kCols + 3] = n0;
    X_fit[static_cast<size_t>(r) * kCols + 4] = n1;
    X_fit[static_cast<size_t>(r) * kCols + 5] = n2;
    // Strong 3-way XOR-like target so RSFC retains >= 1 spec.
    y_fit[static_cast<size_t>(r)] = static_cast<double>(((c0 == 0) ^ (c1 == 0) ^ (n0 > 0.5)) ? 1 : 0);
  }

  std::unique_ptr<EmbeddedCatCTRPool> pool;
  int32_t out_cols = 0;
  const double priors[2] = {1.0, 10.0};
  FitCatCTRPoolAndTransform(
      X_fit.data(), C_API_DTYPE_FLOAT64, kFitRows, kCols, /*is_row_major=*/1,
      cat_cols, 3, y_fit.data(), nullptr, nullptr, /*max_order=*/2, /*max_pairs=*/3,
      priors, 2, /*n_perms=*/1, /*seed=*/7, /*num_threads=*/2, C_API_DTYPE_FLOAT64,
      /*copy_orig=*/1, nullptr, 0, &out_cols, &pool, /*num_classes=*/1,
      num_cols, 3, /*max_rsfc_specs=*/4, /*rsfc_min_gain=*/0.005);
  ASSERT_NE(pool, nullptr);
  ASSERT_GT(pool->NumRSFCSpecs(), 0);

  constexpr int64_t kTestRows = 129;
  std::vector<double> X_te(static_cast<size_t>(kTestRows) * static_cast<size_t>(kCols));
  for (int64_t r = 0; r < kTestRows; ++r) {
    for (int32_t c = 0; c < kCols; ++c) {
      X_te[static_cast<size_t>(r) * kCols + c] =
          (r % 11 == 0 && c == 3) ? std::numeric_limits<double>::quiet_NaN()
                                  : X_fit[static_cast<size_t>(r) * kCols + c];
    }
  }
  VerifyDirectCudaCatCTRParity<double>(*pool, X_te, kTestRows, kCols, C_API_DTYPE_FLOAT64, false, 2);
  VerifyDirectCudaCatCTRParity<double>(*pool, X_te, kTestRows, kCols, C_API_DTYPE_FLOAT64, true, 1);

  // Also test wide multiclass RSFC (feats_per_spec >= 8 -> EmbeddedCatCTRLookupWarp32Kernel)
  // AND extreme prior (1e308) finite parity AND >32 specs in small 2D kernel.
  std::vector<double> y_mc(static_cast<size_t>(kFitRows));
  for (int64_t r = 0; r < kFitRows; ++r) {
    const int c0 = static_cast<int>(X_fit[static_cast<size_t>(r) * kCols + 0]);
    const int c1 = static_cast<int>(X_fit[static_cast<size_t>(r) * kCols + 1]);
    const int b3 = (X_fit[static_cast<size_t>(r) * kCols + 3] > 0.5) ? 1 : 0;
    y_mc[static_cast<size_t>(r)] = static_cast<double>((c0 * 4 + c1 + b3) % 12);
  }
  std::unique_ptr<EmbeddedCatCTRPool> mc_rsfc_pool;
  const double extreme_priors[2] = {10.0, 1e308};
  FitCatCTRPoolAndTransform(
      X_fit.data(), C_API_DTYPE_FLOAT64, kFitRows, kCols, /*is_row_major=*/1,
      cat_cols, 3, y_mc.data(), nullptr, nullptr, /*max_order=*/2, /*max_pairs=*/3,
      extreme_priors, 2, /*n_perms=*/1, /*seed=*/7, /*num_threads=*/2, C_API_DTYPE_FLOAT64,
      /*copy_orig=*/1, nullptr, 0, &out_cols, &mc_rsfc_pool, /*num_classes=*/12,
      num_cols, 3, /*max_rsfc_specs=*/4, /*rsfc_min_gain=*/0.005);
  ASSERT_NE(mc_rsfc_pool, nullptr);
  ASSERT_GT(mc_rsfc_pool->NumRSFCSpecs(), 0);
  ASSERT_GE(mc_rsfc_pool->FeaturesPerSpec(), 8);
  VerifyDirectCudaCatCTRParity<float>(*mc_rsfc_pool,
                                      std::vector<float>(X_te.begin(), X_te.end()),
                                      kTestRows, kCols, C_API_DTYPE_FLOAT32, false, 0);
  VerifyDirectCudaCatCTRParity<double>(*mc_rsfc_pool, X_te, kTestRows, kCols, C_API_DTYPE_FLOAT64, false, 1);

  // > 32 specs in small 2D kernel (10 categoricals -> 10 + 30 = 40 specs, feats_per_spec = 3).
  constexpr int32_t kManyCols = 10;
  std::vector<float> X_many(static_cast<size_t>(kFitRows) * kManyCols);
  std::vector<int32_t> many_cats(kManyCols);
  for (int32_t c = 0; c < kManyCols; ++c) many_cats[static_cast<size_t>(c)] = c;
  for (int64_t r = 0; r < kFitRows; ++r) {
    for (int32_t c = 0; c < kManyCols; ++c) {
      X_many[static_cast<size_t>(r) * kManyCols + c] = static_cast<float>((r * (c + 1) + c * 3) % (4 + c));
    }
  }
  std::unique_ptr<EmbeddedCatCTRPool> many_spec_pool;
  FitCatCTRPoolAndTransform(
      X_many.data(), C_API_DTYPE_FLOAT32, kFitRows, kManyCols, /*is_row_major=*/1,
      many_cats.data(), kManyCols, y_fit.data(), nullptr, nullptr, /*max_order=*/2, /*max_pairs=*/30,
      priors, 2, /*n_perms=*/1, /*seed=*/9, /*num_threads=*/2, C_API_DTYPE_FLOAT32,
      /*copy_orig=*/1, nullptr, 0, &out_cols, &many_spec_pool, /*num_classes=*/1);
  ASSERT_NE(many_spec_pool, nullptr);
  ASSERT_GT(many_spec_pool->num_specs, 32);
  ASSERT_LT(many_spec_pool->FeaturesPerSpec(), 8);
  VerifyDirectCudaCatCTRParity<float>(*many_spec_pool,
                                      std::vector<float>(X_many.begin(), X_many.begin() + 97 * kManyCols),
                                      97, kManyCols, C_API_DTYPE_FLOAT32, false, 0);
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
