/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>
#include <Falcata/c_api.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

bool HasCudaDevice() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

template <typename T>
class DeviceArray {
 public:
  explicit DeviceArray(const std::vector<T>& host) : size_(host.size()) {
    EXPECT_EQ(cudaMalloc(&ptr_, size_ * sizeof(T)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ptr_, host.data(), size_ * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  }
  ~DeviceArray() { cudaFree(ptr_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  T* get() const { return ptr_; }
  std::vector<T> ToHost() const {
    std::vector<T> host(size_);
    EXPECT_EQ(cudaMemcpy(host.data(), ptr_, size_ * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    return host;
  }

 private:
  T* ptr_ = nullptr;
  size_t size_;
};

bool SameBits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

template <typename T>
void CheckBitParity(int data_type, int64_t nrow, int32_t num_seeds, bool seed_major) {
  std::mt19937_64 rng(static_cast<uint64_t>(nrow * 31 + num_seeds));
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const size_t size = static_cast<size_t>(nrow * num_seeds);
  std::vector<T> p_pos(size), p_neg(size), a(size), b(size);
  for (size_t i = 0; i < size; ++i) {
    const double kind = unit(rng);
    p_pos[i] = static_cast<T>(kind < 0.05 ? 0.0 : kind < 0.1 ? 1.0 : unit(rng));
    p_neg[i] = static_cast<T>(kind > 0.95 ? 0.0 : kind < 0.15 ? 1.0 : unit(rng));
    a[i] = static_cast<T>(kind > 0.5 && kind < 0.55 ? 0.0 : 3.0 * unit(rng));
    b[i] = static_cast<T>(kind > 0.5 && kind < 0.6 ? 0.0 : 3.0 * unit(rng));
  }
  const int64_t row_stride = seed_major ? 1 : num_seeds;
  const int64_t seed_stride = seed_major ? nrow : 1;
  DeviceArray<T> d_p_pos(p_pos), d_p_neg(p_neg), d_a(a), d_b(b);
  for (int policy : {C_API_HURDLE_REPORT_ONLY, C_API_HURDLE_MEAN_PRESERVING, C_API_HURDLE_PROPORTIONAL}) {
    std::vector<double> masses(static_cast<size_t>(3 * nrow)), means(static_cast<size_t>(2 * nrow)),
        signed_mean(static_cast<size_t>(nrow));
    DeviceArray<double> d_masses(masses), d_means(means), d_signed_mean(signed_mean);
    int64_t count = -1, d_count = -2;
    double max = -1.0, d_max = -2.0;
    ASSERT_EQ(FLC_HurdleReconcile(p_pos.data(), p_neg.data(), a.data(), b.data(), data_type, nrow, num_seeds,
                                  row_stride, seed_stride, policy, 0, -1, nullptr, 0, masses.data(), means.data(),
                                  signed_mean.data(), &count, &max), 0) << FLC_GetLastError();
    ASSERT_EQ(FLC_HurdleReconcile(d_p_pos.get(), d_p_neg.get(), d_a.get(), d_b.get(), data_type, nrow, num_seeds,
                                  row_stride, seed_stride, policy, 1, -1, nullptr, 0, d_masses.get(), d_means.get(),
                                  d_signed_mean.get(), &d_count, &d_max), 0) << FLC_GetLastError();
    EXPECT_TRUE(SameBits(masses, d_masses.ToHost())) << "policy " << policy;
    EXPECT_TRUE(SameBits(means, d_means.ToHost())) << "policy " << policy;
    EXPECT_TRUE(SameBits(signed_mean, d_signed_mean.ToHost())) << "policy " << policy;
    EXPECT_EQ(count, d_count);
    EXPECT_EQ(max, d_max);
  }
}

}  // namespace

TEST(CUDAHurdleReconcile, BitIdenticalToCpu) {
  if (!HasCudaDevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  for (int64_t nrow : {1, 255, 257, 100003}) {
    for (int32_t num_seeds : {1, 5}) {
      CheckBitParity<float>(C_API_DTYPE_FLOAT32, nrow, num_seeds, false);
      CheckBitParity<double>(C_API_DTYPE_FLOAT64, nrow, num_seeds, true);
    }
  }
  CheckBitParity<float>(C_API_DTYPE_FLOAT32, 1500000, 1, false);  // more rows than one pass of the largest grid
}

TEST(CUDAHurdleReconcile, RejectsInvalidAndHostPointers) {
  if (!HasCudaDevice()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  std::vector<double> p(5000, 0.75), m(5000, 1.0), out(5000, -7.0);
  DeviceArray<double> d_good(p), d_mag(m), d_out(out);
  p[4321] = std::numeric_limits<double>::quiet_NaN();
  p[4500] = 1.25;
  m[4400] = -1.0;
  DeviceArray<double> d_bad(p), d_bad_mag(m);
  auto run = [&](const double* p_pos, const double* mag_pos) {
    return FLC_HurdleReconcile(p_pos, d_good.get(), mag_pos, d_mag.get(), C_API_DTYPE_FLOAT64, 5000, 1, 1, 1,
                               C_API_HURDLE_MEAN_PRESERVING, 1, -1, nullptr, 0, nullptr, nullptr, d_out.get(), nullptr,
                               nullptr);
  };
  EXPECT_EQ(run(d_bad.get(), d_bad_mag.get()), -1);
  const std::string error = FLC_GetLastError();
  EXPECT_NE(error.find("1 probabilities not finite, 1 probabilities outside [0, 1], 0 magnitudes not finite"),
            std::string::npos) << error;
  EXPECT_NE(error.find("1 magnitudes negative; first invalid row 4321"), std::string::npos) << error;
  for (double v : d_out.ToHost()) {
    ASSERT_EQ(v, -7.0);
  }
  EXPECT_EQ(run(m.data(), d_mag.get()), -1);
  EXPECT_NE(std::string(FLC_GetLastError()).find("p_pos must be in CUDA device"), std::string::npos)
      << FLC_GetLastError();
  EXPECT_EQ(run(d_good.get(), d_mag.get()), 0) << FLC_GetLastError();
}
