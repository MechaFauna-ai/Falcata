/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <Falcata/cuda/cuda_algorithms.hpp>

namespace {
template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t size) {
    EXPECT_EQ(cudaMalloc(&data_, size * sizeof(T)), cudaSuccess);
  }
  ~DeviceBuffer() { EXPECT_EQ(cudaFree(data_), cudaSuccess); }
  T* data() { return data_; }

 private:
  T* data_ = nullptr;
};
}  // namespace

TEST(CUDAAlgorithms, SortedPrefixSumIgnoresScratchAndScansEveryBlock) {
  // The last two sizes give each reduction thread multiple block totals.
  for (const int n : {1, 4, 1023, 1024, 1025, 3079, 1024 * 1024 + 17, 2048 * 1024 + 1}) {
    const int blocks = (n + GLOBAL_PREFIX_SUM_BLOCK_SIZE - 1) / GLOBAL_PREFIX_SUM_BLOCK_SIZE;
    std::vector<float> weights(n);
    std::vector<int> indices(n);
    std::vector<double> expected(n);
    for (int i = 0; i < n; ++i) {
      weights[i] = static_cast<float>(i % 13) * 0.25f;
      indices[i] = n - 1 - i;
    }
    double sum = 0;
    for (int i = 0; i < n; ++i) {
      sum += weights[indices[i]];
      expected[i] = sum;
    }
    DeviceBuffer<float> device_weights(n);
    DeviceBuffer<int> device_indices(n);
    DeviceBuffer<double> device_prefix(n);
    DeviceBuffer<double> device_scratch(blocks + 1);
    ASSERT_EQ(cudaMemcpy(device_weights.data(), weights.data(), n * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_indices.data(), indices.data(), n * sizeof(int), cudaMemcpyHostToDevice), cudaSuccess);
    for (const double poison : {0.0, 10.0, std::numeric_limits<double>::quiet_NaN()}) {
      SCOPED_TRACE(::testing::Message() << "n=" << n << " scratch=" << poison);
      std::vector<double> scratch(blocks + 1, poison);
      ASSERT_EQ(cudaMemcpy(device_scratch.data(), scratch.data(), scratch.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
      Falcata::GlobalInclusiveArgPrefixSum<float, double, int>(
        device_indices.data(), device_weights.data(), device_prefix.data(), device_scratch.data(), n);
      std::vector<double> actual(n);
      ASSERT_EQ(cudaMemcpy(actual.data(), device_prefix.data(), n * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
      // Dyadic weights keep every expected sum exact in double precision.
      const auto mismatch = std::mismatch(expected.begin(), expected.end(), actual.begin());
      if (mismatch.first != expected.end()) {
        ADD_FAILURE() << "first wrong prefix at " << (mismatch.first - expected.begin())
                      << ": expected " << *mismatch.first << " actual " << *mismatch.second;
      }
    }
  }
}

TEST(CUDAAlgorithms, WeightedPercentileMatchesCPUSemanticsWithDirtyScratch) {
  // Unsorted labels exercise the sort permutation. Include zero weights, a
  // CDF gap below one (CPU selects the lower value), and zero total weight
  // (CPU selects the largest label). This changes no percentile conventions.
  const std::vector<float> labels{5, 2, 4, 3};
  const std::vector<std::vector<float>> weights{{1, 4, 2, 3}, {0, 0, 2, 3},
                                               {0.0625f, 0.25f, 0.125f, 0.1875f}, {0, 0, 0, 0}};
  DeviceBuffer<float> device_labels(4);
  DeviceBuffer<float> device_weights(4);
  DeviceBuffer<int> indices(4);
  DeviceBuffer<double> prefix(4);
  DeviceBuffer<double> scratch(2);
  DeviceBuffer<float> output(1);
  ASSERT_EQ(cudaMemcpy(device_labels.data(), labels.data(), 4 * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
  for (const auto& w : weights) {
    ASSERT_EQ(cudaMemcpy(device_weights.data(), w.data(), 4 * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    for (const double alpha : {0.0, 0.3, 0.5, 0.7, 1.0}) {
      std::vector<int> sorted{0, 1, 2, 3};
      std::stable_sort(sorted.begin(), sorted.end(), [&](int a, int b) { return labels[a] < labels[b]; });
      std::vector<double> cdf;
      double total = 0;
      for (const int i : sorted) {
        total += w[i];
        cdf.push_back(total);
      }
      const double threshold = total * alpha;
      const size_t pos = std::min(static_cast<size_t>(std::upper_bound(cdf.begin(), cdf.end(), threshold) - cdf.begin()), labels.size() - 1);
      float expected = labels[sorted[pos]];
      if (pos != 0 && pos != labels.size() - 1) {
        const double gap = cdf[pos] - cdf[pos - 1];
        expected = labels[sorted[pos - 1]];
        if (gap >= 1.0) {
          expected = static_cast<float>((threshold - cdf[pos - 1]) / gap * (labels[sorted[pos]] - expected) + expected);
        }
      }
      for (const double poison : {10.0, std::numeric_limits<double>::quiet_NaN()}) {
        SCOPED_TRACE(::testing::Message() << "weights=" << ::testing::PrintToString(w) << " alpha=" << alpha << " scratch=" << poison);
        const double dirty[] = {poison, poison};
        ASSERT_EQ(cudaMemcpy(scratch.data(), dirty, sizeof(dirty), cudaMemcpyHostToDevice), cudaSuccess);
        Falcata::PercentileGlobal<float, int, float, double, true, true>(
          device_labels.data(), device_weights.data(), indices.data(), prefix.data(), scratch.data(), alpha, 4, output.data());
        float actual = 0;
        ASSERT_EQ(cudaMemcpy(&actual, output.data(), sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_FLOAT_EQ(actual, expected);
      }
    }
  }
}

namespace {

template <typename VAL_T, bool ASCENDING>
__global__ void RunPercentileDeviceKernel(const VAL_T* values,
                                          int* indices,
                                          const double alpha,
                                          const int len,
                                          VAL_T* out) {
  const VAL_T res = Falcata::PercentileDevice<VAL_T, int, VAL_T, double, ASCENDING, false>(
      values, nullptr, indices, nullptr, alpha, len);
  if (threadIdx.x == 0) {
    *out = res;
  }
}

template <typename VAL_T, bool ASCENDING>
__global__ void RunBitonicReferencePercentileDeviceKernel(const VAL_T* values,
                                                          int* indices,
                                                          const double alpha,
                                                          const int len,
                                                          VAL_T* out) {
  if (len <= 1) {
    if (threadIdx.x == 0) {
      *out = values[0];
    }
    return;
  }
  Falcata::BitonicArgSortDevice<VAL_T, int, ASCENDING, BITONIC_SORT_NUM_ELEMENTS / 2, 10>(
      values, indices, len);
  if (threadIdx.x == 0) {
    const double float_pos = (1.0 - alpha) * static_cast<double>(len - 1);
    const int pos = static_cast<int>(float_pos) + 1;
    if (pos < 1) {
      *out = values[indices[0]];
    } else if (pos >= len) {
      *out = values[indices[len - 1]];
    } else {
      const double bias = float_pos - static_cast<double>(pos - 1);
      const VAL_T v1 = values[indices[pos - 1]];
      const VAL_T v2 = values[indices[pos]];
      *out = static_cast<VAL_T>(v1 - (v1 - v2) * bias);
    }
  }
}

template <typename VAL_T>
uint64_t ValueBits(VAL_T v) {
  if constexpr (sizeof(VAL_T) == 4) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint64_t>(bits);
  } else {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
  }
}

template <typename VAL_T, bool ASCENDING>
void VerifyPercentileDeviceCase(const std::vector<VAL_T>& data,
                                const std::vector<double>& alphas,
                                const bool check_indices_untouched) {
  const int n = static_cast<int>(data.size());
  DeviceBuffer<VAL_T> d_val(n);
  DeviceBuffer<int> d_idx_radix(n);
  DeviceBuffer<int> d_idx_ref(n);
  DeviceBuffer<VAL_T> d_out_radix(1);
  DeviceBuffer<VAL_T> d_out_ref(1);
  ASSERT_EQ(cudaMemcpy(d_val.data(), data.data(), n * sizeof(VAL_T), cudaMemcpyHostToDevice), cudaSuccess);
  const std::vector<int> sentinel(n, 0x5A5A5A5A);

  for (const double alpha : alphas) {
    ASSERT_EQ(cudaMemcpy(d_idx_radix.data(), sentinel.data(), n * sizeof(int), cudaMemcpyHostToDevice), cudaSuccess);
    RunPercentileDeviceKernel<VAL_T, ASCENDING><<<1, BITONIC_SORT_NUM_ELEMENTS / 2>>>(
        d_val.data(), d_idx_radix.data(), alpha, n, d_out_radix.data());
    RunBitonicReferencePercentileDeviceKernel<VAL_T, ASCENDING><<<1, BITONIC_SORT_NUM_ELEMENTS / 2>>>(
        d_val.data(), d_idx_ref.data(), alpha, n, d_out_ref.data());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    VAL_T actual = 0;
    VAL_T expected = 0;
    ASSERT_EQ(cudaMemcpy(&actual, d_out_radix.data(), sizeof(VAL_T), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&expected, d_out_ref.data(), sizeof(VAL_T), cudaMemcpyDeviceToHost), cudaSuccess);

    if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(actual)) << "n=" << n << " alpha=" << alpha;
    } else {
      EXPECT_EQ(ValueBits(actual), ValueBits(expected))
          << "n=" << n << " alpha=" << alpha << " actual=" << actual << " expected=" << expected;
    }

    if (check_indices_untouched && n > 1) {
      std::vector<int> idx_after(n);
      ASSERT_EQ(cudaMemcpy(idx_after.data(), d_idx_radix.data(), n * sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(idx_after, sentinel) << "Radix PercentileDevice should not write indices on finite input";
    }
  }
}

template <typename VAL_T, bool ASCENDING>
void VerifyPercentileGlobalCase(const std::vector<VAL_T>& data,
                                const std::vector<double>& alphas) {
  const int n = static_cast<int>(data.size());
  DeviceBuffer<VAL_T> d_val(n);
  DeviceBuffer<int> d_idx(n);
  DeviceBuffer<VAL_T> d_out(1);
  DeviceBuffer<int> d_idx_ref(n);
  DeviceBuffer<VAL_T> d_out_ref(1);
  ASSERT_EQ(cudaMemcpy(d_val.data(), data.data(), n * sizeof(VAL_T), cudaMemcpyHostToDevice), cudaSuccess);

  for (const double alpha : alphas) {
    Falcata::PercentileGlobal<VAL_T, int, VAL_T, double, ASCENDING, false>(
        d_val.data(), nullptr, d_idx.data(), nullptr, nullptr, alpha, n, d_out.data());
    VAL_T actual = 0;
    ASSERT_EQ(cudaMemcpy(&actual, d_out.data(), sizeof(VAL_T), cudaMemcpyDeviceToHost), cudaSuccess);

    VAL_T expected = 0;
    if (n <= 1) {
      expected = data[0];
    } else {
      Falcata::BitonicArgSortGlobal<VAL_T, int, ASCENDING>(d_val.data(), d_idx_ref.data(), static_cast<size_t>(n));
      Falcata::PercentileGlobalKernel<VAL_T, int, VAL_T, double, ASCENDING, false><<<1, GLOBAL_PREFIX_SUM_BLOCK_SIZE>>>(
          d_val.data(), nullptr, d_idx_ref.data(), nullptr, alpha, n, d_out_ref.data());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(&expected, d_out_ref.data(), sizeof(VAL_T), cudaMemcpyDeviceToHost), cudaSuccess);
    }

    if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(actual)) << "n=" << n << " alpha=" << alpha;
    } else {
      EXPECT_EQ(ValueBits(actual), ValueBits(expected))
          << "n=" << n << " alpha=" << alpha << " actual=" << actual << " expected=" << expected;
    }
  }
}

}  // namespace

TEST(CUDAAlgorithms, UnweightedPercentileDeviceMatchesBitonicBitIdentically) {
  const std::vector<double> alphas = {0.0, 0.1, 0.25, 0.5, 0.73, 0.9, 1.0};
  std::mt19937_64 rng(12345);
  std::uniform_real_distribution<double> dist(-1e4, 1e4);

  // Random arrays across boundary sizes (<=512 SMEM path and >512 global + compaction path).
  for (const int n : {1, 2, 3, 31, 32, 33, 255, 256, 257, 511, 512, 513, 1024, 10000}) {
    SCOPED_TRACE(::testing::Message() << "random double n=" << n);
    std::vector<double> d_data(n);
    std::vector<float> f_data(n);
    for (int i = 0; i < n; ++i) {
      d_data[i] = dist(rng);
      f_data[i] = static_cast<float>(d_data[i]);
    }
    VerifyPercentileDeviceCase<double, false>(d_data, alphas, true);
    VerifyPercentileDeviceCase<double, true>(d_data, alphas, true);
    VerifyPercentileDeviceCase<float, false>(f_data, alphas, true);
    VerifyPercentileDeviceCase<float, true>(f_data, alphas, true);
  }

  // Edge distributions: all-equal, all-negative, -0.0/+0.0, +-inf, huge dynamic range.
  for (const int n : {2, 33, 600}) {
    // All equal
    VerifyPercentileDeviceCase<double, false>(std::vector<double>(n, -42.125), alphas, true);
    VerifyPercentileDeviceCase<double, true>(std::vector<double>(n, 0.0), alphas, true);
    VerifyPercentileDeviceCase<double, false>(std::vector<double>(n, -0.0), alphas, true);

    // Mixed -0.0 and +0.0: falls back to BitonicArgSortDevice for exact zero-sign bit-identity
    std::vector<double> zeros(n);
    for (int i = 0; i < n; ++i) {
      zeros[i] = (i % 2 == 0) ? -0.0 : +0.0;
    }
    VerifyPercentileDeviceCase<double, false>(zeros, alphas, false);
    VerifyPercentileDeviceCase<double, true>(zeros, alphas, false);

    // All negative
    std::vector<double> negs(n);
    for (int i = 0; i < n; ++i) {
      negs[i] = -1.0 - static_cast<double>((i * 37) % n) * 0.125;
    }
    VerifyPercentileDeviceCase<double, false>(negs, alphas, true);
    VerifyPercentileDeviceCase<double, true>(negs, alphas, true);

    // Huge range + subnormals + +-inf (without mixed signed zeros -> exercises radix path directly)
    std::vector<double> extreme(n);
    const double vals[] = {
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::max(),
        -1e300,
        -1e-300,
        -std::numeric_limits<double>::denorm_min(),
        +0.0,
        std::numeric_limits<double>::denorm_min(),
        1e-300,
        1e300,
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::infinity(),
    };
    for (int i = 0; i < n; ++i) {
      extreme[i] = vals[i % (sizeof(vals) / sizeof(vals[0]))];
    }
    VerifyPercentileDeviceCase<double, false>(extreme, alphas, true);
    VerifyPercentileDeviceCase<double, true>(extreme, alphas, true);
  }

  // Explicit bucket-split tests at every byte pass (bytes 7..0) for both compacted (n=16) and uncompacted (n=1200).
  for (const int n : {16, 1200}) {
    for (int split_pass = 0; split_pass < 8; ++split_pass) {
      SCOPED_TRACE(::testing::Message() << "split n=" << n << " pass=" << split_pass);
      const uint64_t base_bits = 0x3FF0000000000000ULL;  // +1.0
      std::vector<double> data(n);
      const int half = n / 2;
      for (int i = 0; i < n; ++i) {
        uint64_t bits = base_bits;
        const uint64_t low_mask = (split_pass == 0) ? 0ULL : ((1ULL << (split_pass * 8)) - 1ULL);
        const uint64_t low_var = static_cast<uint64_t>((i * 1000003ULL) & low_mask);
        if (i < half) {
          // Lower bucket: byte[split_pass] = 0x02 (shifted into non-exponent bits when pass < 6)
          const uint64_t b = (split_pass >= 6) ? 0x3FF0000000000000ULL : (base_bits | (0x02ULL << (split_pass * 8)));
          bits = (split_pass == 7) ? 0x3FE0000000000000ULL : (split_pass == 6 ? 0x3FF0000000000000ULL : b);
          bits |= low_var;
        } else {
          // Higher bucket: non-adjacent bucket so b_hi > b_lo + 1
          const uint64_t b = (split_pass >= 6) ? 0x4010000000000000ULL : (base_bits | (0x09ULL << (split_pass * 8)));
          bits = (split_pass == 7) ? 0x4020000000000000ULL : (split_pass == 6 ? 0x3FF4000000000000ULL : b);
          bits |= low_var;
        }
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        data[i] = v;
      }
      // Shuffle so max of lower bucket and min of higher bucket are at arbitrary positions.
      std::shuffle(data.begin(), data.end(), rng);
      // alpha=0.5 on even n puts r_lo = half-1 (max of lower bucket) and r_hi = half (min of higher bucket)!
      VerifyPercentileDeviceCase<double, false>(data, {0.5}, true);
      VerifyPercentileDeviceCase<double, true>(data, {0.5}, true);
    }
  }

  // NaN fallback test: must match BitonicArgSortDevice exactly without error.
  for (const int n : {5, 600}) {
    std::vector<double> with_nan(n);
    for (int i = 0; i < n; ++i) {
      with_nan[i] = static_cast<double>(i) - 3.0;
    }
    with_nan[n / 2] = std::numeric_limits<double>::quiet_NaN();
    VerifyPercentileDeviceCase<double, false>(with_nan, {0.0, 0.5, 1.0}, false);
    VerifyPercentileDeviceCase<double, true>(with_nan, {0.0, 0.5, 1.0}, false);
  }
}

TEST(CUDAAlgorithms, UnweightedPercentileGlobalMatchesHostBitIdentically) {
  const std::vector<double> alphas = {0.0, 0.1, 0.5, 0.73, 0.9, 1.0};
  std::mt19937_64 rng(67890);
  std::uniform_real_distribution<double> dist(-500.0, 500.0);

  // Exercises len==1, single-block (<=4096), and multi-block (>4096) radix paths.
  for (const int n : {1, 2, 3, 255, 513, 4096, 4097, 10000, 65537}) {
    SCOPED_TRACE(::testing::Message() << "global n=" << n);
    std::vector<float> f_data(n);
    std::vector<double> d_data(n);
    for (int i = 0; i < n; ++i) {
      d_data[i] = dist(rng);
      f_data[i] = static_cast<float>(d_data[i]);
    }
    VerifyPercentileGlobalCase<float, false>(f_data, alphas);
    VerifyPercentileGlobalCase<float, true>(f_data, alphas);
    VerifyPercentileGlobalCase<double, false>(d_data, alphas);
    VerifyPercentileGlobalCase<double, true>(d_data, alphas);
  }

  // Multi-block edge cases: all-equal, bucket split across 10000 elements, and NaN fallback.
  VerifyPercentileGlobalCase<float, false>(std::vector<float>(10000, -7.25f), alphas);
  VerifyPercentileGlobalCase<double, false>(std::vector<double>(10000, 3.125), alphas);

  std::vector<float> split_f(10000);
  for (int i = 0; i < 10000; ++i) {
    split_f[i] = (i < 5000) ? (-10.0f - static_cast<float>(i) * 1e-4f) : (25.0f + static_cast<float>(i - 5000) * 1e-4f);
  }
  std::shuffle(split_f.begin(), split_f.end(), rng);
  VerifyPercentileGlobalCase<float, false>(split_f, {0.5});
  VerifyPercentileGlobalCase<float, true>(split_f, {0.5});

  // NaN and mixed -0/+0 fallbacks on BOTH short (<=4096) and multi-block (>4096) paths
  // must match BitonicArgSortGlobal + PercentileGlobalKernel bit-for-bit.
  for (const int n : {33, 5000}) {
    std::vector<float> nan_f(n);
    for (int i = 0; i < n; ++i) {
      nan_f[i] = static_cast<float>(i % 97) - 40.0f;
    }
    nan_f[n / 2] = std::numeric_limits<float>::quiet_NaN();
    VerifyPercentileGlobalCase<float, false>(nan_f, {0.0, 0.5, 1.0});

    std::vector<float> mixed_zeros_f(n);
    for (int i = 0; i < n; ++i) {
      mixed_zeros_f[i] = (i % 2 == 0) ? -0.0f : +0.0f;
    }
    VerifyPercentileGlobalCase<float, false>(mixed_zeros_f, {0.0, 0.5, 1.0});
  }
}
