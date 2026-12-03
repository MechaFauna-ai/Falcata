/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/utils/random.h>

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

// NextShort / NextInt took the generator output modulo (upper - lower) with no
// check: equal bounds divided by zero (SIGFPE), inverted bounds returned values
// outside the range, and a range wider than int overflowed the subtraction.
TEST(Random, EmptyOrInvalidRangeThrows) {
  Falcata::Random r(42);
  EXPECT_THROW(r.NextInt(5, 5), std::runtime_error);
  EXPECT_THROW(r.NextShort(5, 5), std::runtime_error);
  EXPECT_THROW(r.NextInt(7, 3), std::runtime_error);
  EXPECT_THROW(r.NextShort(7, 3), std::runtime_error);
  EXPECT_THROW(r.NextInt(std::numeric_limits<int>::min(), std::numeric_limits<int>::max()), std::runtime_error);
  for (int i = 0; i < 1000; ++i) {
    const int v = r.NextInt(-3, 4);
    EXPECT_GE(v, -3);
    EXPECT_LT(v, 4);
    EXPECT_EQ(r.NextShort(9, 10), 9);
  }
}

// The draws for a seed are unchanged (bagging, sampling and every seeded
// result depend on them).
TEST(Random, SeededSequenceIsUnchanged) {
  Falcata::Random r(42);
  std::vector<int> ints, shorts;
  for (int i = 0; i < 6; ++i) {
    ints.push_back(r.NextInt(0, 1000));
  }
  for (int i = 0; i < 6; ++i) {
    shorts.push_back(r.NextShort(10, 20));
  }
  EXPECT_EQ(ints, std::vector<int>({557, 348, 367, 998, 289, 904}));
  EXPECT_EQ(shorts, std::vector<int>({16, 14, 19, 19, 19, 10}));
  EXPECT_EQ(r.Sample(100, 5), std::vector<int>({24, 37, 52, 65, 69}));
}

// Verify Random::Sample produces the exact same sorted indices and leaves the
// generator in the exact same state as the classic std::set Floyd algorithm
// across every size regime (K<=0, K>N, K==1, small linear, bitset, hash table).
TEST(Random, SampleMatchesReferenceAcrossRegimes) {
  auto ref_floyd = [](Falcata::Random* rng, int N, int K) {
    std::set<int> s;
    for (int r = N - K; r < N; ++r) {
      int v = rng->NextInt(0, r + 1);
      if (!s.insert(v).second) {
        s.insert(r);
      }
    }
    return std::vector<int>(s.begin(), s.end());
  };

  // Edge cases: K <= 0, K > N, K == N
  {
    Falcata::Random r(7);
    EXPECT_TRUE(r.Sample(10, 0).empty());
    EXPECT_TRUE(r.Sample(10, -5).empty());
    EXPECT_TRUE(r.Sample(10, 11).empty());
    EXPECT_EQ(r.Sample(5, 5), std::vector<int>({0, 1, 2, 3, 4}));
  }

  // All Floyd regimes: K == 1, linear (K <= 16), boundary K == 17,
  // bitset boundary (N == 256*K - 1, 256*K, 256*K + 1), bitset, and hash table.
  const std::vector<std::pair<int, int>> cases = {
      {1000, 1},
      {100, 2},
      {500, 16},
      {4351, 17},         // bitset boundary (N = 256*17 - 1)
      {4352, 17},         // bitset boundary (N = 256*17)
      {4353, 17},         // hash-table boundary (N = 256*17 + 1)
      {5000, 17},         // hash-table regime
      {100000, 1000},     // bitset regime (N / K = 100 <= 256)
      {500000, 1000},     // hash-table regime (N / K = 500 > 256)
      {1000000, 3000},    // hash-table regime
      {2000000, 50000},   // bitset regime (N / K = 40 <= 256)
      {20000000, 50000},  // hash-table regime (N / K = 400 > 256, heavy collisions)
  };
  for (size_t c = 0; c < cases.size(); ++c) {
    const int N = cases[c].first;
    const int K = cases[c].second;
    const int seed = 101 + static_cast<int>(c) * 17;
    Falcata::Random r_fast(seed);
    Falcata::Random r_ref(seed);
    const auto got = r_fast.Sample(N, K);
    const auto exp = ref_floyd(&r_ref, N, K);
    EXPECT_EQ(got, exp) << "N=" << N << " K=" << K;
    // PRNG state must match identically after Sample()
    EXPECT_EQ(r_fast.NextInt(0, 1000000), r_ref.NextInt(0, 1000000))
        << "PRNG state mismatch for N=" << N << " K=" << K;
  }
  // Seeded sweep over varied (N, K) across all Floyd branches
  Falcata::Random sweep(12345);
  for (int t = 0; t < 40; ++t) {
    const int K = sweep.NextInt(1, 200);
    const int mult = sweep.NextInt(10, 400);
    const int N = std::max(K + 1, K * mult);
    if (K > 1 && K > (N / std::log2(K))) {
      continue;  // selection sampling branch, not Floyd
    }
    const int seed = 1000 + t * 31;
    Falcata::Random r_fast(seed);
    Falcata::Random r_ref(seed);
    EXPECT_EQ(r_fast.Sample(N, K), ref_floyd(&r_ref, N, K)) << "t=" << t << " N=" << N << " K=" << K;
    EXPECT_EQ(r_fast.NextInt(0, 1000000), r_ref.NextInt(0, 1000000)) << "t=" << t;
  }
}
