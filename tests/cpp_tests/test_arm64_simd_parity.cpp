/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>

#include <Falcata/bin.h>
#include <Falcata/config.h>
#include <Falcata/train_share_states.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/sse2_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "../../src/treelearner/feature_histogram.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_BIG_ENDIAN)
static_assert(FALCATA_SSE2_NEON == 1 && FALCATA_FH_USE_SSE2 == 1,
              "ARM64 NEON SIMD path must be enabled for FeatureHistogram::Subtract");
#endif

namespace Falcata {
namespace {

uint64_t DoubleBits(double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

// Strict IEEE-754 bitwise parity for all non-NaN values (including -0.0 vs +0.0,
// subnormals, and +-Inf); NaN payloads may canonicalize differently across ISAs so
// NaN outputs are verified via std::isnan.
void ExpectHistParity(const hist_t* got, const hist_t* ref, size_t n, const char* ctx) {
  for (size_t i = 0; i < n; ++i) {
    if (std::isnan(ref[i])) {
      ASSERT_TRUE(std::isnan(got[i])) << ctx << " expected NaN at i=" << i;
    } else {
      ASSERT_EQ(DoubleBits(got[i]), DoubleBits(ref[i]))
          << ctx << " bit mismatch at i=" << i << " got=" << got[i] << " ref=" << ref[i];
    }
  }
}

TEST(HistogramSimdParity, FeatureHistogramSubtractBitForBitAndSentinels) {
  std::mt19937_64 rng(0xF41C47A1199ULL);
  std::uniform_real_distribution<double> dist(-1e5, 1e5);
  constexpr double kSentinelVal = -1.23456789012345e100;
  const uint64_t kSentinelBits = DoubleBits(kSentinelVal);

  Config cfg;
  for (const int num_bin : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 255, 256, 257, 1025}) {
    for (const int8_t offset : {int8_t{0}, int8_t{1}}) {
      if (num_bin <= offset) {
        continue;
      }
      const int n = (num_bin - offset) * 2;
      FeatureMetainfo meta;
      meta.num_bin = num_bin;
      meta.offset = offset;
      meta.bin_type = BinType::NumericalBin;
      meta.missing_type = MissingType::None;
      meta.default_bin = 0;
      meta.config = &cfg;

      // Test independent source and destination alignments (0..3 doubles) with guard sentinels.
      for (const size_t dst_pad : {size_t{4}, size_t{5}, size_t{6}, size_t{7}}) {
        for (const size_t src_pad : {size_t{4}, size_t{5}, size_t{6}, size_t{7}}) {
          constexpr size_t kTailGuard = 4;
          std::vector<hist_t> dst_buf(dst_pad + static_cast<size_t>(n) + kTailGuard, kSentinelVal);
          std::vector<hist_t> src_buf(src_pad + static_cast<size_t>(n) + kTailGuard, kSentinelVal);
          std::vector<hist_t> ref(static_cast<size_t>(n));
          for (int i = 0; i < n; ++i) {
            const double a = dist(rng);
            const double b = dist(rng);
            dst_buf[dst_pad + static_cast<size_t>(i)] = a;
            src_buf[src_pad + static_cast<size_t>(i)] = b;
            ref[static_cast<size_t>(i)] = a - b;
          }
          const std::vector<hist_t> src_snapshot = src_buf;

          FeatureHistogram h_dst;
          FeatureHistogram h_src;
          h_dst.Init(dst_buf.data() + dst_pad, &meta);
          h_src.Init(src_buf.data() + src_pad, &meta);
          h_dst.Subtract(h_src);

          ExpectHistParity(dst_buf.data() + dst_pad, ref.data(), static_cast<size_t>(n), "Subtract");
          // Verify guard sentinels before and after dst_buf are untouched, and src_buf is completely unchanged.
          for (size_t g = 0; g < dst_pad; ++g) {
            ASSERT_EQ(DoubleBits(dst_buf[g]), kSentinelBits) << "front sentinel clobbered g=" << g;
          }
          for (size_t g = dst_pad + static_cast<size_t>(n); g < dst_buf.size(); ++g) {
            ASSERT_EQ(DoubleBits(dst_buf[g]), kSentinelBits) << "tail sentinel clobbered g=" << g;
          }
          ASSERT_EQ(std::memcmp(src_buf.data(), src_snapshot.data(), src_buf.size() * sizeof(hist_t)), 0)
              << "src buffer modified by Subtract";
        }
      }
    }
  }
}

TEST(HistogramSimdParity, FeatureHistogramSubtractIeeeSpecialValuesAndAliasing) {
  Config cfg;
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double snan = std::numeric_limits<double>::signaling_NaN();
  const double pinf = std::numeric_limits<double>::infinity();
  const double ninf = -std::numeric_limits<double>::infinity();
  const double dmax = std::numeric_limits<double>::max();
  const double dmin = std::numeric_limits<double>::min();
  const double dsub = std::numeric_limits<double>::denorm_min();
  const std::vector<double> special = {
      0.0, -0.0, 1.0, -1.0, dsub, -dsub, dmin, -dmin, dmax, -dmax, pinf, ninf, qnan, snan, 3.5, -7.25,
  };

  // Every pairwise combination (256 doubles) plus one extra pair (258 doubles total = 129 bins)
  // so both the 4-wide main loop and the 2-wide remainder loop are exercised (n = 2*(num_bin - offset) is always even).
  std::vector<double> a_vals;
  std::vector<double> b_vals;
  for (double a : special) {
    for (double b : special) {
      a_vals.push_back(a);
      b_vals.push_back(b);
    }
  }
  a_vals.push_back(-0.0);
  b_vals.push_back(0.0);
  a_vals.push_back(dmax);
  b_vals.push_back(-dmax);
  ASSERT_EQ(a_vals.size() % 2, 0u);
  const int num_bin = static_cast<int>(a_vals.size() / 2);

  FeatureMetainfo meta;
  meta.num_bin = num_bin;
  meta.offset = 0;
  meta.bin_type = BinType::NumericalBin;
  meta.missing_type = MissingType::None;
  meta.default_bin = 0;
  meta.config = &cfg;

  std::vector<hist_t> got = a_vals;
  std::vector<hist_t> ref(a_vals.size());
  for (size_t i = 0; i < a_vals.size(); ++i) {
    volatile double va = a_vals[i];
    volatile double vb = b_vals[i];
    ref[i] = va - vb;
  }

  FeatureHistogram h_dst;
  FeatureHistogram h_src;
  h_dst.Init(got.data(), &meta);
  h_src.Init(b_vals.data(), &meta);
  h_dst.Subtract(h_src);
  ExpectHistParity(got.data(), ref.data(), ref.size(), "SubtractSpecial");

  // Self-subtraction aliasing (dst == src): finite entries -> +0.0, Inf/NaN -> NaN.
  std::vector<hist_t> self_vals = a_vals;
  std::vector<hist_t> self_ref(a_vals.size());
  for (size_t i = 0; i < a_vals.size(); ++i) {
    volatile double va = a_vals[i];
    self_ref[i] = va - va;
  }
  FeatureHistogram h_self;
  h_self.Init(self_vals.data(), &meta);
  h_self.Subtract(h_self);
  ExpectHistParity(self_vals.data(), self_ref.data(), self_ref.size(), "SubtractSelfAlias");

  // Zero-length (num_bin == offset) must be a no-op and not touch memory.
  FeatureMetainfo empty_meta = meta;
  empty_meta.num_bin = 1;
  empty_meta.offset = 1;
  double guard = 42.0;
  FeatureHistogram h_empty_dst;
  FeatureHistogram h_empty_src;
  h_empty_dst.Init(&guard, &empty_meta);
  h_empty_src.Init(&guard, &empty_meta);
  h_empty_dst.Subtract(h_empty_src);
  EXPECT_EQ(DoubleBits(guard), DoubleBits(42.0));
}

TEST(HistogramSimdParity, MultiValHistMergeOrderSensitiveAndMultiTileParity) {
  // Exercises HistMergeDoubleRange across 1..8 threads and multi-tile bin counts (> 512 doubles
  // per thread range, e.g., num_bin = 2311 with 8 threads => 578+ doubles per range and 7 sources,
  // hitting the 4-way, 2-way, and 1-way merge paths across multiple tiles). Uses wide-exponent
  // signed inputs so double accumulation is non-associative and strictly tests ascending-tid order.
  const int prev_threads = OMP_NUM_THREADS();
  struct ThreadGuard {
    int prev;
    ~ThreadGuard() { OMP_SET_NUM_THREADS(prev); }
  } guard{prev_threads};

  constexpr double kSentinelVal = -9.87654321e100;
  const uint64_t kSentinelBits = DoubleBits(kSentinelVal);
  std::mt19937 rng(0x1199F022u);

  struct CaseSpec {
    int n_threads;
    int num_bin;
    data_size_t n;
    bool inject_specials;
  };
  const std::vector<CaseSpec> cases = {
      {1, 17, 200, false},
      {2, 259, 600, false},
      {3, 513, 1200, false},
      {5, 1301, 2500, false},
      {7, 1811, 3500, false},
      {8, 2311, 4500, false},  // >= 512 doubles per thread range AND 7 merge sources -> multi-tile 4+2+1 path
      {6, 515, 1800, true},    // IEEE special values: Inf, -Inf, qNaN, huge magnitudes
  };

#ifdef _OPENMP
  int max_blocks_seen = 0;
  int order_sensitive_cases = 0;
#endif

  for (const auto& tc : cases) {
    OMP_SET_NUM_THREADS(tc.n_threads);
    const int eff_threads = OMP_NUM_THREADS();

    MultiValBin* raw_bin = MultiValBin::CreateMultiValSparseBin(tc.n, tc.num_bin, 5.0);
    std::vector<std::vector<uint32_t>> rows(static_cast<size_t>(tc.n));
    for (data_size_t i = 0; i < tc.n; ++i) {
      const int len = 1 + static_cast<int>(rng() % 6);
      auto& r = rows[static_cast<size_t>(i)];
      // Always hit bin 1 so every block contributes to bin 1 (guarantees order sensitivity across blocks).
      r.push_back(1u);
      for (int k = 0; k < len; ++k) {
        r.push_back(static_cast<uint32_t>((rng() % (tc.num_bin - 1)) + 1));
      }
      std::sort(r.begin(), r.end());
      r.erase(std::unique(r.begin(), r.end()), r.end());
      raw_bin->PushOneRow(0, i, r);
    }
    raw_bin->FinishLoad();

    std::unique_ptr<MultiValBin> ref_bin(raw_bin->Clone());
    MultiValBinWrapper wrapper(raw_bin, tc.n, {}, 16);
    std::vector<std::unique_ptr<FeatureGroup>> empty_groups;
    wrapper.InitTrain({}, empty_groups, {}, nullptr, 0);

    std::uniform_real_distribution<double> mdist(0.5, 1.0);
    std::uniform_int_distribution<int> edist(-30, 30);
    std::vector<score_t> grads(static_cast<size_t>(tc.n));
    std::vector<score_t> hess(static_cast<size_t>(tc.n));
    for (data_size_t i = 0; i < tc.n; ++i) {
      const double sign = (rng() & 1u) ? 1.0 : -1.0;
      grads[static_cast<size_t>(i)] = static_cast<score_t>(sign * std::ldexp(mdist(rng), edist(rng)));
      hess[static_cast<size_t>(i)] = static_cast<score_t>(std::ldexp(mdist(rng), edist(rng)));
    }
    if (tc.inject_specials) {
      grads[0] = static_cast<score_t>(std::numeric_limits<float>::infinity());
      grads[1] = static_cast<score_t>(-std::numeric_limits<float>::infinity());
      grads[2] = static_cast<score_t>(std::numeric_limits<float>::quiet_NaN());
      grads[3] = static_cast<score_t>(std::numeric_limits<float>::max());
      hess[3] = static_cast<score_t>(std::numeric_limits<float>::max());
      grads[tc.n - 1] = static_cast<score_t>(-std::numeric_limits<float>::max());
    }

    const size_t n_elems = static_cast<size_t>(tc.num_bin) * 2;
    constexpr size_t kGuard = 5;  // deliberate odd double offset to test non-16B-aligned dst
    std::vector<hist_t, Common::AlignmentAllocator<hist_t, kAlignedSize>> hist_buf;
    std::vector<hist_t> got_buf(kGuard + n_elems + kGuard, kSentinelVal);
    wrapper.ConstructHistograms<false, false, false, 0>(
        nullptr, tc.n, grads.data(), hess.data(), &hist_buf, got_buf.data() + kGuard);

    for (size_t g = 0; g < kGuard; ++g) {
      ASSERT_EQ(DoubleBits(got_buf[g]), kSentinelBits) << "front merge sentinel clobbered";
      ASSERT_EQ(DoubleBits(got_buf[kGuard + n_elems + g]), kSentinelBits) << "tail merge sentinel clobbered";
    }

    const double num_elem = ref_bin->num_element_per_row();
    int min_block = std::min<int>(
        static_cast<int>(0.3f * tc.num_bin / (num_elem + kZeroThreshold)) + 1, 1024);
    min_block = std::max<int>(min_block, 32);
    int n_blocks = 1;
    data_size_t block_size = tc.n;
    Threading::BlockInfo<data_size_t>(eff_threads, tc.n, min_block, &n_blocks, &block_size);
#ifdef _OPENMP
    max_blocks_seen = std::max(max_blocks_seen, n_blocks);
#endif

    std::vector<std::vector<hist_t>> locals(static_cast<size_t>(n_blocks), std::vector<hist_t>(n_elems, 0.0));
    for (int b = 0; b < n_blocks; ++b) {
      const data_size_t s = b * block_size;
      const data_size_t e = std::min<data_size_t>(s + block_size, tc.n);
      auto& local = locals[static_cast<size_t>(b)];
      for (data_size_t i = s; i < e; ++i) {
        for (uint32_t bin_val : rows[static_cast<size_t>(i)]) {
          local[static_cast<size_t>(bin_val) * 2] += grads[static_cast<size_t>(i)];
          local[static_cast<size_t>(bin_val) * 2 + 1] += hess[static_cast<size_t>(i)];
        }
      }
    }

    std::vector<hist_t> ref = locals[0];
    for (int b = 1; b < n_blocks; ++b) {
      for (size_t k = 0; k < n_elems; ++k) {
        ref[k] += locals[static_cast<size_t>(b)][k];
      }
    }
    ExpectHistParity(got_buf.data() + kGuard, ref.data(), n_elems, "MultiValHistMerge");

#ifdef _OPENMP
    if (!tc.inject_specials && n_blocks >= 3) {
      std::vector<hist_t> rev_ref = locals[static_cast<size_t>(n_blocks - 1)];
      for (int b = n_blocks - 2; b >= 0; --b) {
        for (size_t k = 0; k < n_elems; ++k) {
          rev_ref[k] += locals[static_cast<size_t>(b)][k];
        }
      }
      if (std::memcmp(ref.data(), rev_ref.data(), n_elems * sizeof(hist_t)) != 0) {
        ++order_sensitive_cases;
      }
    }
#endif
  }

#ifdef _OPENMP
  EXPECT_GE(max_blocks_seen, 8) << "Expected 8-block merge (7 sources) to execute";
  EXPECT_GT(order_sensitive_cases, 0) << "Expected wide-exponent inputs to be merge-order sensitive";
#endif
}

}  // namespace
}  // namespace Falcata
