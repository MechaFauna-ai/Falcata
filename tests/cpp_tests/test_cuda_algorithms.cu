/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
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
#include <Falcata/cuda/cuda_bagging.hpp>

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

constexpr int kPrefixSumExclusiveThreads = 1024;
constexpr int kPrefixSumExclusiveBlocks = 32;

__global__ void BackToBackExclusiveKernel(const double* in, double* out) {
  __shared__ double scratch[32];
  const double v = in[blockIdx.x * blockDim.x + threadIdx.x];
  const double first = Falcata::ShufflePrefixSumExclusive<double>(v, scratch);
  const double second = Falcata::ShufflePrefixSumExclusive<double>(2.0 * v, scratch);
  out[2 * (blockIdx.x * blockDim.x + threadIdx.x)] = first;
  out[2 * (blockIdx.x * blockDim.x + threadIdx.x) + 1] = second;
}

constexpr int kShuffleReduceThreads = 1024;
constexpr int kShuffleReduceBlocks = 64;

__global__ void BackToBackReduceKernel(const float* a, const float* b, float* out) {
  __shared__ float scratch[32];
  const float va = a[threadIdx.x];
  const float vb = b[threadIdx.x];
  const float max_a = Falcata::ShuffleReduceMax<float>(va, scratch, blockDim.x);
  const float max_b = Falcata::ShuffleReduceMax<float>(vb, scratch, blockDim.x);
  const float min_a = Falcata::ShuffleReduceMin<float>(va, scratch, blockDim.x);
  const float min_b = Falcata::ShuffleReduceMin<float>(vb, scratch, blockDim.x);
  if (threadIdx.x == 0) {
    float* block_out = out + 4 * blockIdx.x;
    block_out[0] = max_a;
    block_out[1] = max_b;
    block_out[2] = min_a;
    block_out[3] = min_b;
  }
}

__global__ void WarpMinKernel(const float* values, const int len, float* out) {
  const float min_value = Falcata::ShuffleReduceMinWarp<float>(values[threadIdx.x], len);
  if (threadIdx.x == 0) {
    *out = min_value;
  }
}

__global__ void WarpMaxKernel(const float* values, const int len, float* out) {
  const float max_value = Falcata::ShuffleReduceMaxWarp<float>(values[threadIdx.x], len);
  if (threadIdx.x == 0) {
    *out = max_value;
  }
}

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
  // Unsorted labels exercise the sort permutation. Include zero weights (excluded
  // from sorting and interpolation so zero-weight labels never leak), a CDF gap
  // below one (CPU selects the lower positive-weight value), and zero total weight
  // (returns 0).
  const std::vector<float> labels{5, 2, 4, 3};
  const std::vector<float> poisoned_labels{999, -999, 4, 3};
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
      std::vector<int> sorted;
      for (int i = 0; i < 4; ++i) {
        if (w[static_cast<size_t>(i)] > 0.0f) {
          sorted.push_back(i);
        }
      }
      float expected = 0.0f;
      if (sorted.size() == 1) {
        expected = labels[sorted[0]];
      } else if (sorted.size() > 1) {
        std::stable_sort(sorted.begin(), sorted.end(), [&](int a, int b) { return labels[a] < labels[b]; });
        std::vector<double> cdf;
        double total = 0;
        for (const int i : sorted) {
          total += w[static_cast<size_t>(i)];
          cdf.push_back(total);
        }
        const double threshold = total * alpha;
        const size_t pos = std::min(
            static_cast<size_t>(std::upper_bound(cdf.begin(), cdf.end(), threshold) - cdf.begin()),
            sorted.size() - 1);
        expected = labels[sorted[pos]];
        if (pos != 0 && pos != sorted.size() - 1) {
          const double gap = cdf[pos] - cdf[pos - 1];
          expected = labels[sorted[pos - 1]];
          if (gap >= 1.0) {
            expected = static_cast<float>((threshold - cdf[pos - 1]) / gap * (labels[sorted[pos]] - expected) + expected);
          }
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
  // Changing labels only on zero-weight entries (indices 0 and 1 for weights {0, 0, 2, 3}) must not change output.
  ASSERT_EQ(cudaMemcpy(device_weights.data(), weights[1].data(), 4 * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
  for (const double alpha : {0.0, 0.3, 0.5, 0.7, 1.0}) {
    ASSERT_EQ(cudaMemcpy(device_labels.data(), labels.data(), 4 * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    Falcata::PercentileGlobal<float, int, float, double, true, true>(
      device_labels.data(), device_weights.data(), indices.data(), prefix.data(), scratch.data(), alpha, 4, output.data());
    float clean_out = 0;
    ASSERT_EQ(cudaMemcpy(&clean_out, output.data(), sizeof(clean_out), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_labels.data(), poisoned_labels.data(), 4 * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    Falcata::PercentileGlobal<float, int, float, double, true, true>(
      device_labels.data(), device_weights.data(), indices.data(), prefix.data(), scratch.data(), alpha, 4, output.data());
    float poisoned_out = 0;
    ASSERT_EQ(cudaMemcpy(&poisoned_out, output.data(), sizeof(poisoned_out), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(clean_out, poisoned_out) << "alpha=" << alpha;
  }

  // Tied positive-weight labels with unequal weights must preserve input order (matching CPU std::stable_sort):
  // labels=[10, 1, 1, 2, 2], weights=[0, 1, 1, 1, 2], alpha=0.5 -> positive rows (1,w=1),(1,w=1),(2,w=1),(2,w=2),
  // CDF=[1,2,3,5], threshold=2.5, pos=2 (gap=1.0) -> (2.5-2)/1*(2-1)+1 = 1.5.
  // An unstable sort that swaps (2,w=1) and (2,w=2) gives CDF=[1,2,4,5], gap=2.0 -> 1.25.
  const std::vector<float> tied_labels{10.0f, 1.0f, 1.0f, 2.0f, 2.0f};
  const std::vector<float> tied_weights{0.0f, 1.0f, 1.0f, 1.0f, 2.0f};
  DeviceBuffer<float> d_tied_labels(5);
  DeviceBuffer<float> d_tied_weights(5);
  DeviceBuffer<int> d_tied_indices(5);
  DeviceBuffer<double> d_tied_prefix(5);
  DeviceBuffer<float> d_compact_vals(5);
  DeviceBuffer<float> d_compact_ws(5);
  ASSERT_EQ(cudaMemcpy(d_tied_labels.data(), tied_labels.data(), 5 * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_tied_weights.data(), tied_weights.data(), 5 * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
  Falcata::PercentileGlobal<float, int, float, double, true, true>(
      d_tied_labels.data(), d_tied_weights.data(), d_tied_indices.data(), d_tied_prefix.data(),
      scratch.data(), 0.5, 5, output.data(), d_compact_vals.data(), d_compact_ws.data());
  float tied_actual = 0.0f;
  ASSERT_EQ(cudaMemcpy(&tied_actual, output.data(), sizeof(tied_actual), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_FLOAT_EQ(tied_actual, 1.5f);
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

// ShufflePrefixSumGlobal(values, len, ...) bounded its reads by len but wrote values[index] for every thread of
// the last block, overwriting up to a block's worth of memory past len unless the caller padded the buffer.
TEST(CUDAAlgorithms, ShufflePrefixSumGlobalWritesOnlyLen) {
  const size_t len = 1000;  // not a multiple of the 1024-thread block
  const size_t guard = 2048;
  std::vector<uint32_t> host(len + guard, 7u);
  for (size_t i = 0; i < len; ++i) host[i] = 1u;
  uint32_t* d_values = nullptr;
  uint32_t* d_blocks = nullptr;
  ASSERT_EQ(cudaMalloc(&d_values, host.size() * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_blocks, 4 * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_values, host.data(), host.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), cudaSuccess);
  Falcata::ShufflePrefixSumGlobal<uint32_t>(d_values, len, d_blocks);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint32_t> out(host.size());
  ASSERT_EQ(cudaMemcpy(out.data(), d_values, out.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(out[0], 1u);
  EXPECT_EQ(out[len - 1], static_cast<uint32_t>(len));  // inclusive scan of ones
  size_t overwritten = 0;
  for (size_t i = len; i < out.size(); ++i) overwritten += (out[i] != 7u);
  EXPECT_EQ(overwritten, 0u) << "entries past len were written";
  EXPECT_EQ(cudaFree(d_values), cudaSuccess);
  EXPECT_EQ(cudaFree(d_blocks), cudaSuccess);
}

// With no rows, CUDABaggingSample launched empty grids (an invalid configuration) and read the bag count from
// before its buffer. It must return 0 without a CUDA error.
TEST(CUDABagging, EmptyDataReturnsZero) {
  Falcata::CUDAVector<Falcata::data_size_t> scratch;
  Falcata::CUDAVector<Falcata::data_size_t> block_buffer;
  Falcata::CUDAVector<Falcata::data_size_t> out_indices(1);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  Falcata::data_size_t bag_cnt = -1;
  EXPECT_NO_THROW(bag_cnt = Falcata::CUDABaggingSample(0, 0.5, 0, 1, &scratch, &block_buffer, out_indices.RawData()));
  EXPECT_EQ(bag_cnt, 0);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// ShufflePrefixSumExclusive: after the warp-total scan, warp w + 1 reads its base from scratch slot w while warp w
// overwrote that slot with its hand-off value, with no barrier in between (a race compute-sanitizer racecheck
// reports; for floating types the two values can differ in the last bits). Two calls back to back on one scratch
// buffer also need the leading barrier ShufflePrefixSum has.
TEST(CUDAPrefixSumExclusive, BackToBackCallsOnOneScratchBuffer) {
  const int n = kPrefixSumExclusiveThreads * kPrefixSumExclusiveBlocks;
  // integer-valued doubles: every partial sum is exact, so the expected exclusive scan is unambiguous
  std::vector<double> in(n);
  for (int i = 0; i < n; ++i) {
    in[i] = static_cast<double>((i * 37) % 101) - 50.0;
  }
  double *d_in = nullptr, *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_in, n * sizeof(double)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, 2 * n * sizeof(double)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_in, in.data(), n * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
  std::vector<double> out(2 * n);
  for (int rep = 0; rep < 20; ++rep) {
    BackToBackExclusiveKernel<<<kPrefixSumExclusiveBlocks, kPrefixSumExclusiveThreads>>>(d_in, d_out);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
    for (int b = 0; b < kPrefixSumExclusiveBlocks; ++b) {
      double prefix = 0.0;
      for (int t = 0; t < kPrefixSumExclusiveThreads; ++t) {
        const int i = b * kPrefixSumExclusiveThreads + t;
        ASSERT_EQ(out[2 * i], prefix) << "block " << b << " thread " << t;
        ASSERT_EQ(out[2 * i + 1], 2.0 * prefix) << "block " << b << " thread " << t;
        prefix += in[i];
      }
    }
  }
  cudaFree(d_in);
  cudaFree(d_out);
}

// ShuffleReduceMinGlobal<label_t, double> reduces each block to a minimum, then reduces the block minima. The block
// reduce used to start every thread at 0 and the first kernel padded the threads past the last value with 0, so any
// non-negative input reduced to 0 instead of its minimum. Sizes cover one partial block, an exact block, several
// blocks with a partial last one, and more blocks than threads in the second kernel.
TEST(CUDAAlgorithms, ShuffleReduceMinGlobalReturnsTheMinimumOfNonNegativeValues) {
  const std::vector<size_t> sizes = {1, 7, 1024, 1025, 5000, 2000003};
  for (const size_t n : sizes) {
    for (const float base : {3.5f, -2.0f}) {
      std::vector<Falcata::label_t> values(n);
      for (size_t i = 0; i < n; ++i) {
        values[i] = base + static_cast<float>((i * 7919) % 1000);
      }
      // the minimum somewhere past the first block, so the block-minimum reduce has to find it
      const size_t min_at = n / 2 + n / 3;
      values[min_at] = base - 1.0f;
      const double expected = static_cast<double>(*std::min_element(values.begin(), values.end()));

      Falcata::label_t* d_values = nullptr;
      double* d_blocks = nullptr;
      const size_t num_blocks = (n + GLOBAL_PREFIX_SUM_BLOCK_SIZE - 1) / GLOBAL_PREFIX_SUM_BLOCK_SIZE;
      ASSERT_EQ(cudaMalloc(&d_values, n * sizeof(Falcata::label_t)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_blocks, num_blocks * sizeof(double)), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_values, values.data(), n * sizeof(Falcata::label_t), cudaMemcpyHostToDevice),
                cudaSuccess);
      // stale contents must not reach the result
      ASSERT_EQ(cudaMemset(d_blocks, 0, num_blocks * sizeof(double)), cudaSuccess);
      Falcata::ShuffleReduceMinGlobal<Falcata::label_t, double>(d_values, n, d_blocks);
      ASSERT_EQ(cudaGetLastError(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      double result = 0.0;
      ASSERT_EQ(cudaMemcpy(&result, d_blocks, sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(result, expected) << "n " << n << " base " << base;
      EXPECT_EQ(cudaFree(d_values), cudaSuccess);
      EXPECT_EQ(cudaFree(d_blocks), cudaSuccess);
    }
  }
}

// ShuffleReduceMax/Min called back to back on one shared scratch buffer, with
// no barrier between the calls. Warp 0 reads every warp's slot after the
// first call's barrier; a warp > 0 that has finished the first call writes
// its slot for the second call at once. Without a leading barrier in the
// second call the write races with warp 0's read (a WAR hazard that
// compute-sanitizer --tool racecheck reports), and warp 0 can fold a
// second-call partial into the first result.
TEST(CUDAShuffleReduce, BackToBackMaxMinOnOneScratchBuffer) {
  // a: values in [0, 1024) with the max in warp 0 and the min in the last
  // warp; b: every value larger than any of a (and its min above a's max), so
  // a leaked b partial changes the first max and a leaked a partial the
  // second min.
  std::vector<float> a(kShuffleReduceThreads), b(kShuffleReduceThreads);
  for (int i = 0; i < kShuffleReduceThreads; ++i) {
    a[i] = static_cast<float>(kShuffleReduceThreads - 1 - i);
    b[i] = 10000.0f + static_cast<float>(i);
  }
  float *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_a, kShuffleReduceThreads * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_b, kShuffleReduceThreads * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, 4 * kShuffleReduceBlocks * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_a, a.data(), kShuffleReduceThreads * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_b, b.data(), kShuffleReduceThreads * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
  for (int rep = 0; rep < 50; ++rep) {
    BackToBackReduceKernel<<<kShuffleReduceBlocks, kShuffleReduceThreads>>>(d_a, d_b, d_out);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> out(4 * kShuffleReduceBlocks);
    ASSERT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    for (int block = 0; block < kShuffleReduceBlocks; ++block) {
      EXPECT_EQ(out[4 * block + 0], static_cast<float>(kShuffleReduceThreads - 1)) << "block " << block;
      EXPECT_EQ(out[4 * block + 1], 10000.0f + static_cast<float>(kShuffleReduceThreads - 1)) << "block " << block;
      EXPECT_EQ(out[4 * block + 2], 0.0f) << "block " << block;
      EXPECT_EQ(out[4 * block + 3], 10000.0f) << "block " << block;
    }
  }
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_out);
}

// ShuffleReduceMinWarp(value, len): lane 0 returns the minimum over lanes [0, len) while every lane of the warp
// calls it. With a mask of only the first len lanes, the lanes inside it read the padding lanes' values (and the
// lanes outside it executed an undefined shuffle), so a smaller padding value leaked into the result.
TEST(CUDAAlgorithms, ShuffleReduceMinWarpIgnoresLanesPastLen) {
  float* d_values = nullptr;
  float* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_values, 32 * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, sizeof(float)), cudaSuccess);
  for (const int len : {1, 2, 5, 16, 17, 31, 32}) {
    std::vector<float> values(32, -1000.0f);  // padding lanes hold smaller values than any real one
    for (int lane = 0; lane < len; ++lane) {
      values[lane] = 100.0f + static_cast<float>(len - 1 - lane);  // minimum (100) in the last real lane
    }
    ASSERT_EQ(cudaMemcpy(d_values, values.data(), 32 * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    WarpMinKernel<<<1, 32>>>(d_values, len, d_out);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    float result = 0.0f;
    ASSERT_EQ(cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(result, 100.0f) << "len " << len;
  }
  EXPECT_EQ(cudaFree(d_values), cudaSuccess);
  EXPECT_EQ(cudaFree(d_out), cudaSuccess);
}

// ShuffleReduceMaxWarp(value, len): lane 0 returns the maximum over lanes [0, len). All real values are negative, so
// neither a zero nor a padding value may stand in for them, and a NaN in lane 0 must not hide the values it meets.
TEST(CUDAAlgorithms, ShuffleReduceMaxWarpIgnoresLanesPastLenAndNaN) {
  float* d_values = nullptr;
  float* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_values, 32 * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, sizeof(float)), cudaSuccess);
  for (const int len : {1, 2, 5, 16, 17, 31, 32}) {
    for (const bool nan_in_lane_0 : {false, true}) {
      if (nan_in_lane_0 && len == 1) {
        continue;  // no real value is left
      }
      std::vector<float> values(32, 1000.0f);  // padding lanes hold larger values than any real one
      for (int lane = 0; lane < len; ++lane) {
        values[lane] = -100.0f - static_cast<float>(len - 1 - lane);  // maximum (-100) in the last real lane
      }
      if (nan_in_lane_0) {
        values[0] = std::numeric_limits<float>::quiet_NaN();
      }
      ASSERT_EQ(cudaMemcpy(d_values, values.data(), 32 * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
      WarpMaxKernel<<<1, 32>>>(d_values, len, d_out);
      ASSERT_EQ(cudaGetLastError(), cudaSuccess);
      float result = 0.0f;
      ASSERT_EQ(cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(result, -100.0f) << "len " << len << " nan_in_lane_0 " << nan_in_lane_0;
    }
  }
  EXPECT_EQ(cudaFree(d_values), cudaSuccess);
  EXPECT_EQ(cudaFree(d_out), cudaSuccess);
}
