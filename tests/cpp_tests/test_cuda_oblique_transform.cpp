/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include <gtest/gtest.h>

#include <Falcata/c_api.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

bool HasUsableCudaDevice() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

uint16_t FloatToHalfBits(float val) {
  uint32_t bits = 0;
  std::memcpy(&bits, &val, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;
  if (exp == 0xFFu) {
    if (mant == 0) {
      return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | 0x7E00u);
  }
  const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
  if (new_exp <= 0) {
    return sign;
  }
  if (new_exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(new_exp) << 10) | static_cast<uint16_t>(mant >> 13));
}

template <typename T>
void ExpectNearWithNaN(const std::vector<T>& actual, const std::vector<T>& expected, double rtol, double atol) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    if (std::isnan(expected[i])) {
      EXPECT_TRUE(std::isnan(actual[i])) << "index " << i << " expected NaN, got " << actual[i];
    } else if (std::isinf(expected[i])) {
      EXPECT_EQ(actual[i], expected[i]) << "index " << i;
    } else {
      const double diff = std::fabs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
      const double tol = atol + rtol * std::fabs(static_cast<double>(expected[i]));
      EXPECT_LE(diff, tol) << "index " << i << " actual=" << actual[i] << " expected=" << expected[i];
    }
  }
}

TEST(CUDAObliqueTransform, SharedAndDirectPathsMatchCPUAcrossLayoutsAndDtypes) {
  if (!HasUsableCudaDevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }

  constexpr int64_t kRows = 37;
  constexpr int32_t kCols = 12;
  constexpr int32_t kProj = 24;  // total_terms >= kCols -> exercises shared-memory fast path for C-contiguous

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
  std::vector<float> host_f32(kRows * kCols);
  for (float& v : host_f32) {
    v = dist(rng);
  }
  host_f32[0 * kCols + 2] = std::numeric_limits<float>::quiet_NaN();
  host_f32[1 * kCols + 0] = std::numeric_limits<float>::infinity();
  host_f32[2 * kCols + 5] = -std::numeric_limits<float>::infinity();

  std::vector<double> center_f64(kCols);
  std::vector<double> scale_f64(kCols);
  std::vector<int64_t> offsets(kProj + 1);
  int32_t* cols_raw = nullptr;
  double* weights_raw = nullptr;
  int64_t total_terms = 0;
  ASSERT_EQ(FLC_ObliquePoolFit(host_f32.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                               0, -1, nullptr, kProj, 3.0, 42ULL, 1000, 0,
                               center_f64.data(), scale_f64.data(), offsets.data(),
                               &cols_raw, &weights_raw, &total_terms),
            0);
  ASSERT_GT(total_terms, 0);
  std::vector<int32_t> proj_cols(cols_raw, cols_raw + total_terms);
  std::vector<float> proj_weights(static_cast<size_t>(total_terms));
  for (int64_t t = 0; t < total_terms; ++t) {
    proj_weights[static_cast<size_t>(t)] = static_cast<float>(weights_raw[t]);
  }
  ASSERT_EQ(FLC_ObliquePoolFitFree(cols_raw, weights_raw), 0);

  std::vector<float> center(kCols), scale(kCols);
  for (int32_t c = 0; c < kCols; ++c) {
    center[c] = static_cast<float>(center_f64[c]);
    scale[c] = static_cast<float>(scale_f64[c]);
  }

  // Upload C-contiguous float32 to GPU and compare against CPU for both copy_orig=1 and copy_orig=0.
  float* d_in = nullptr;
  ASSERT_EQ(cudaMalloc(&d_in, host_f32.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_in, host_f32.data(), host_f32.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

  cudaStream_t custom_stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&custom_stream, cudaStreamNonBlocking), cudaSuccess);

  for (int copy_orig : {1, 0}) {
    const int64_t out_cols = (copy_orig ? kCols : 0) + kProj;
    std::vector<float> cpu_out(static_cast<size_t>(kRows * out_cols));
    ASSERT_EQ(FLC_ObliqueTransform(host_f32.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                                   kProj, offsets.data(), proj_cols.data(), proj_weights.data(),
                                   center.data(), scale.data(), copy_orig, C_API_DTYPE_FLOAT32,
                                   cpu_out.data(), 0),
              0);

    float* d_out = nullptr;
    ASSERT_EQ(cudaMalloc(&d_out, cpu_out.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(FLC_ObliqueTransformCUDA(d_in, C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                                       kProj, offsets.data(), proj_cols.data(), proj_weights.data(),
                                       center.data(), scale.data(), copy_orig, C_API_DTYPE_FLOAT32,
                                       d_out, -1, custom_stream),
              0);
    std::vector<float> gpu_out(cpu_out.size());
    ASSERT_EQ(cudaMemcpyAsync(gpu_out.data(), d_out, cpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost, custom_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(custom_stream), cudaSuccess);
    ExpectNearWithNaN(gpu_out, cpu_out, 1e-5, 1e-5);
    ASSERT_EQ(cudaFree(d_out), cudaSuccess);
  }

  // Test negative row_stride (reversed rows) + float64 output (exercises DirectKernel + negative strides).
  {
    const int64_t out_cols = kCols + kProj;
    const float* host_rev = host_f32.data() + (kRows - 1) * kCols;
    const float* dev_rev = d_in + (kRows - 1) * kCols;
    std::vector<double> cpu_out(static_cast<size_t>(kRows * out_cols));
    ASSERT_EQ(FLC_ObliqueTransform(host_rev, C_API_DTYPE_FLOAT32, kRows, kCols, -kCols, 1,
                                   kProj, offsets.data(), proj_cols.data(), proj_weights.data(),
                                   center.data(), scale.data(), 1, C_API_DTYPE_FLOAT64,
                                   cpu_out.data(), 0),
              0);
    double* d_out = nullptr;
    ASSERT_EQ(cudaMalloc(&d_out, cpu_out.size() * sizeof(double)), cudaSuccess);
    ASSERT_EQ(FLC_ObliqueTransformCUDA(dev_rev, C_API_DTYPE_FLOAT32, kRows, kCols, -kCols, 1,
                                       kProj, offsets.data(), proj_cols.data(), proj_weights.data(),
                                       center.data(), scale.data(), 1, C_API_DTYPE_FLOAT64,
                                       d_out, -1, custom_stream),
              0);
    std::vector<double> gpu_out(cpu_out.size());
    ASSERT_EQ(cudaMemcpyAsync(gpu_out.data(), d_out, cpu_out.size() * sizeof(double), cudaMemcpyDeviceToHost, custom_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(custom_stream), cudaSuccess);
    ExpectNearWithNaN(gpu_out, cpu_out, 1e-5, 1e-5);
    ASSERT_EQ(cudaFree(d_out), cudaSuccess);
  }

  // Test Fortran-ordered (col-major) FP16 input -> float32 output.
  {
    std::vector<uint16_t> host_f16_colmajor(kRows * kCols);
    for (int64_t r = 0; r < kRows; ++r) {
      for (int32_t c = 0; c < kCols; ++c) {
        host_f16_colmajor[static_cast<size_t>(c) * kRows + r] = FloatToHalfBits(host_f32[static_cast<size_t>(r) * kCols + c]);
      }
    }
    uint16_t* d_f16 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_f16, host_f16_colmajor.size() * sizeof(uint16_t)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_f16, host_f16_colmajor.data(), host_f16_colmajor.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), cudaSuccess);

    const int64_t out_cols = kCols + kProj;
    std::vector<float> cpu_out(static_cast<size_t>(kRows * out_cols));
    ASSERT_EQ(FLC_ObliqueTransform(host_f16_colmajor.data(), C_API_DTYPE_FLOAT16, kRows, kCols, 1, kRows,
                                   kProj, offsets.data(), proj_cols.data(), proj_weights.data(),
                                   center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32,
                                   cpu_out.data(), 0),
              0);

    float* d_out = nullptr;
    ASSERT_EQ(cudaMalloc(&d_out, cpu_out.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(FLC_ObliqueTransformCUDA(d_f16, C_API_DTYPE_FLOAT16, kRows, kCols, 1, kRows,
                                       kProj, offsets.data(), proj_cols.data(), proj_weights.data(),
                                       center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32,
                                       d_out, -1, custom_stream),
              0);
    std::vector<float> gpu_out(cpu_out.size());
    ASSERT_EQ(cudaMemcpyAsync(gpu_out.data(), d_out, cpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost, custom_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(custom_stream), cudaSuccess);
    ExpectNearWithNaN(gpu_out, cpu_out, 1e-5, 1e-5);
    ASSERT_EQ(cudaFree(d_out), cudaSuccess);
    ASSERT_EQ(cudaFree(d_f16), cudaSuccess);
  }

  ASSERT_EQ(cudaStreamDestroy(custom_stream), cudaSuccess);
  ASSERT_EQ(cudaFree(d_in), cudaSuccess);
}

TEST(CUDAObliqueTransform, DevicePoolFitMatchesHostBitIdentically) {
  if (!HasUsableCudaDevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }

  constexpr int64_t kRows = 400;
  constexpr int32_t kCols = 10;
  constexpr int32_t kProj = 16;

  std::mt19937 rng(77);
  std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
  std::vector<float> host(kRows * kCols);
  for (int64_t r = 0; r < kRows; ++r) {
    for (int32_t c = 0; c < kCols; ++c) {
      host[static_cast<size_t>(r * kCols + c)] = dist(rng);
    }
    host[static_cast<size_t>(r * kCols + 3)] = 5.0f;  // constant column -> scale = 1.0
    host[static_cast<size_t>(r * kCols + 5)] = std::numeric_limits<float>::quiet_NaN();  // all-NaN -> center=0, scale=1
    if (r % 5 == 0) {
      host[static_cast<size_t>(r * kCols + 1)] = std::numeric_limits<float>::quiet_NaN();
    }
  }

  float* d_in = nullptr;
  ASSERT_EQ(cudaMalloc(&d_in, host.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_in, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

  for (int64_t sample_rows : {1000LL, 64LL}) {
    std::vector<double> c_host(kCols), s_host(kCols), c_dev(kCols), s_dev(kCols);
    std::vector<int64_t> off_host(kProj + 1), off_dev(kProj + 1);
    int32_t *cols_host = nullptr, *cols_dev = nullptr;
    double *w_host = nullptr, *w_dev = nullptr;
    int64_t n_host = 0, n_dev = 0;

    ASSERT_EQ(FLC_ObliquePoolFit(host.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                                 0, -1, nullptr, kProj, 3.0, 99ULL, sample_rows, 0,
                                 c_host.data(), s_host.data(), off_host.data(),
                                 &cols_host, &w_host, &n_host),
              0);
    ASSERT_EQ(FLC_ObliquePoolFit(d_in, C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                                 1, -1, nullptr, kProj, 3.0, 99ULL, sample_rows, 0,
                                 c_dev.data(), s_dev.data(), off_dev.data(),
                                 &cols_dev, &w_dev, &n_dev),
              0);

    EXPECT_EQ(c_host, c_dev);
    EXPECT_EQ(s_host, s_dev);
    EXPECT_EQ(off_host, off_dev);
    ASSERT_EQ(n_host, n_dev);
    EXPECT_EQ(c_host[3], 5.0);
    EXPECT_EQ(s_host[3], 1.0);
    EXPECT_EQ(c_host[5], 0.0);
    EXPECT_EQ(s_host[5], 1.0);
    for (int64_t i = 0; i < n_host; ++i) {
      EXPECT_EQ(cols_host[i], cols_dev[i]);
      EXPECT_EQ(w_host[i], w_dev[i]);
    }
    ASSERT_EQ(FLC_ObliquePoolFitFree(cols_host, w_host), 0);
    ASSERT_EQ(FLC_ObliquePoolFitFree(cols_dev, w_dev), 0);

    // Also verify FLC_ObliquePoolFitSupervised matches bit-identically between host and device inputs.
    std::vector<double> y(kRows);
    for (int64_t r = 0; r < kRows; ++r) {
      y[static_cast<size_t>(r)] = static_cast<double>(host[static_cast<size_t>(r * kCols)]) -
                                  0.5 * static_cast<double>(host[static_cast<size_t>(r * kCols + 1)]);
    }
    ASSERT_EQ(FLC_ObliquePoolFitSupervised(host.data(), C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                                           0, -1, nullptr, y.data(), kProj, 3.0, 0.5, 10.0, 99ULL, sample_rows, 0,
                                           c_host.data(), s_host.data(), off_host.data(),
                                           &cols_host, &w_host, &n_host),
              0);
    ASSERT_EQ(FLC_ObliquePoolFitSupervised(d_in, C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                                           1, -1, nullptr, y.data(), kProj, 3.0, 0.5, 10.0, 99ULL, sample_rows, 0,
                                           c_dev.data(), s_dev.data(), off_dev.data(),
                                           &cols_dev, &w_dev, &n_dev),
              0);
    EXPECT_EQ(c_host, c_dev);
    EXPECT_EQ(s_host, s_dev);
    EXPECT_EQ(off_host, off_dev);
    ASSERT_EQ(n_host, n_dev);
    for (int64_t i = 0; i < n_host; ++i) {
      EXPECT_EQ(cols_host[i], cols_dev[i]);
      EXPECT_DOUBLE_EQ(w_host[i], w_dev[i]);
    }
    ASSERT_EQ(FLC_ObliquePoolFitFree(cols_host, w_host), 0);
    ASSERT_EQ(FLC_ObliquePoolFitFree(cols_dev, w_dev), 0);
  }

  ASSERT_EQ(cudaFree(d_in), cudaSuccess);
}

TEST(CUDAObliqueTransform, EmptyBatchAndInvalidPointersRejected) {
  if (!HasUsableCudaDevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }

  std::vector<int64_t> offsets = {0, 2};
  std::vector<int32_t> cols = {0, 1};
  std::vector<float> weights = {0.5f, -0.5f};
  std::vector<float> center = {0.0f, 0.0f};
  std::vector<float> scale = {1.0f, 1.0f};

  // Empty batch succeeds even with null data/out pointers.
  EXPECT_EQ(FLC_ObliqueTransformCUDA(nullptr, C_API_DTYPE_FLOAT32, 0, 2, 2, 1,
                                     1, offsets.data(), cols.data(), weights.data(),
                                     center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32,
                                     nullptr, -1, nullptr),
            0);

  // Host pointers passed to CUDA transform must fail cleanly.
  std::vector<float> host_in = {1.0f, 2.0f};
  std::vector<float> host_out(3, 0.0f);
  EXPECT_NE(FLC_ObliqueTransformCUDA(host_in.data(), C_API_DTYPE_FLOAT32, 1, 2, 2, 1,
                                     1, offsets.data(), cols.data(), weights.data(),
                                     center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32,
                                     host_out.data(), -1, nullptr),
            0);
}

TEST(CUDAObliqueTransform, DirectKernelNegativeColStrideWideColsAndGraphCaptureRejection) {
  if (!HasUsableCudaDevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }

  // 1. Negative row_stride AND negative col_stride (forces DirectKernel).
  constexpr int64_t kRows = 15;
  constexpr int32_t kCols = 6;
  constexpr int32_t kProj = 4;
  std::mt19937 rng(321);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  std::vector<float> host(kRows * kCols);
  for (float& v : host) {
    v = dist(rng);
  }
  host[0] = std::numeric_limits<float>::quiet_NaN();
  std::vector<int64_t> offsets = {0, 2, 4, 6, 8};
  std::vector<int32_t> cols = {0, 5, 1, 4, 2, 3, 0, 3};
  std::vector<float> weights = {0.7f, -0.3f, 0.2f, 0.9f, -0.5f, 0.4f, -0.8f, 0.1f};
  std::vector<float> center = {0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f};
  std::vector<float> scale = {1.5f, 2.0f, 0.5f, 1.0f, 3.0f, 0.8f};

  float* d_in = nullptr;
  float* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_in, host.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_in, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
  const int64_t out_cols = kCols + kProj;
  ASSERT_EQ(cudaMalloc(&d_out, static_cast<size_t>(kRows * out_cols) * sizeof(float)), cudaSuccess);

  const float* h_rev_both = host.data() + (kRows - 1) * kCols + (kCols - 1);
  const float* d_rev_both = d_in + (kRows - 1) * kCols + (kCols - 1);
  std::vector<float> cpu_out(static_cast<size_t>(kRows * out_cols));
  ASSERT_EQ(FLC_ObliqueTransform(h_rev_both, C_API_DTYPE_FLOAT32, kRows, kCols, -kCols, -1,
                                 kProj, offsets.data(), cols.data(), weights.data(),
                                 center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, cpu_out.data(), 0),
            0);
  ASSERT_EQ(FLC_ObliqueTransformCUDA(d_rev_both, C_API_DTYPE_FLOAT32, kRows, kCols, -kCols, -1,
                                     kProj, offsets.data(), cols.data(), weights.data(),
                                     center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, d_out, -1, nullptr),
            0);
  std::vector<float> gpu_out(cpu_out.size());
  ASSERT_EQ(cudaMemcpy(gpu_out.data(), d_out, cpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
  ExpectNearWithNaN(gpu_out, cpu_out, 1e-5, 1e-5);

  // 2. Active CUDA graph capture must fail cleanly without corrupting the stream.
  cudaStream_t cap_stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
  EXPECT_NE(FLC_ObliqueTransformCUDA(d_in, C_API_DTYPE_FLOAT32, kRows, kCols, kCols, 1,
                                     kProj, offsets.data(), cols.data(), weights.data(),
                                     center.data(), scale.data(), 1, C_API_DTYPE_FLOAT32, d_out, -1, cap_stream),
            0);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(cap_stream, &graph), cudaSuccess);
  if (graph != nullptr) {
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamDestroy(cap_stream), cudaSuccess);
  ASSERT_EQ(cudaFree(d_out), cudaSuccess);
  ASSERT_EQ(cudaFree(d_in), cudaSuccess);

  // 3. Wide matrix (ncol = 2100 > kMaxSharedNormCols = 2048) exercises DirectKernel on C-contiguous.
  constexpr int64_t kWideRows = 8;
  constexpr int32_t kWideCols = 2100;
  constexpr int32_t kWideProj = 4;
  std::vector<float> wide_host(static_cast<size_t>(kWideRows * kWideCols), 1.25f);
  wide_host[0] = std::numeric_limits<float>::quiet_NaN();
  wide_host[2099] = -2.5f;
  std::vector<int64_t> wide_off = {0, 2, 4, 6, 8};
  std::vector<int32_t> wide_cols = {0, 2099, 10, 2050, 500, 1500, 1, 2098};
  std::vector<float> wide_w = {0.5f, -0.5f, 1.0f, -0.25f, 0.3f, 0.7f, -0.1f, 0.9f};
  std::vector<float> wide_ctr(kWideCols, 0.25f);
  std::vector<float> wide_scl(kWideCols, 2.0f);

  std::vector<float> wide_cpu(static_cast<size_t>(kWideRows * (kWideCols + kWideProj)));
  ASSERT_EQ(FLC_ObliqueTransform(wide_host.data(), C_API_DTYPE_FLOAT32, kWideRows, kWideCols, kWideCols, 1,
                                 kWideProj, wide_off.data(), wide_cols.data(), wide_w.data(),
                                 wide_ctr.data(), wide_scl.data(), 1, C_API_DTYPE_FLOAT32, wide_cpu.data(), 0),
            0);
  float *d_wide_in = nullptr, *d_wide_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_wide_in, wide_host.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_wide_out, wide_cpu.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_wide_in, wide_host.data(), wide_host.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(FLC_ObliqueTransformCUDA(d_wide_in, C_API_DTYPE_FLOAT32, kWideRows, kWideCols, kWideCols, 1,
                                     kWideProj, wide_off.data(), wide_cols.data(), wide_w.data(),
                                     wide_ctr.data(), wide_scl.data(), 1, C_API_DTYPE_FLOAT32, d_wide_out, -1, nullptr),
            0);
  std::vector<float> wide_gpu(wide_cpu.size());
  ASSERT_EQ(cudaMemcpy(wide_gpu.data(), d_wide_out, wide_cpu.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
  ExpectNearWithNaN(wide_gpu, wide_cpu, 1e-5, 1e-5);
  ASSERT_EQ(cudaFree(d_wide_out), cudaSuccess);
  ASSERT_EQ(cudaFree(d_wide_in), cudaSuccess);
}

}  // namespace

#endif  // USE_CUDA
