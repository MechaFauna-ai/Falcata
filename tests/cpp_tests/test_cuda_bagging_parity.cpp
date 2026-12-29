/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_bagging.hpp>
#include <Falcata/cuda/cuda_row_mult.hpp>
#include <Falcata/utils/row_mult.hpp>

namespace {

struct ScopedFalcataPlan {
  Falcata::FalcataPlan saved;
  ScopedFalcataPlan() : saved(Falcata::FalcataPlan::Get()) {}
  ~ScopedFalcataPlan() { Falcata::FalcataPlan::Mutable() = saved; }
};

// Exact host-side mirror of Philox4x32-10 in src/boosting/cuda/cuda_bagging.cu.
bool HostBagKeep(const Falcata::data_size_t row, const float bagging_fraction, const int iter, const uint32_t seed,
                 const uint32_t domain = 0u) {
  uint32_t cx = static_cast<uint32_t>(row);
  uint32_t cy = static_cast<uint32_t>(iter);
  uint32_t cz = 0u;
  uint32_t cw = domain;
  uint32_t kx = seed;
  uint32_t ky = 0x9E3779B9u;
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * static_cast<uint64_t>(cx);
    const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * static_cast<uint64_t>(cz);
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1);
    cx = hi1 ^ cy ^ kx;
    cy = lo1;
    cz = hi0 ^ cw ^ ky;
    cw = lo0;
    kx += 0x9E3779B9u;
    ky += 0xBB67AE85u;
  }
  const float u = static_cast<float>(cx >> 8) * 5.9604644775390625e-08f;
  return u < bagging_fraction;
}

std::pair<Falcata::data_size_t, std::vector<Falcata::data_size_t>> HostReferenceBag(
    const Falcata::data_size_t num_data, const double bagging_fraction, const int iter, const int seed) {
  std::vector<Falcata::data_size_t> out(static_cast<size_t>(num_data));
  const float frac_f = static_cast<float>(bagging_fraction);
  Falcata::data_size_t left = 0;
  Falcata::data_size_t right = num_data;
  for (Falcata::data_size_t i = 0; i < num_data; ++i) {
    if (HostBagKeep(i, frac_f, iter, static_cast<uint32_t>(seed))) {
      out[left++] = i;
    } else {
      out[--right] = i;
    }
  }
  return {left, std::move(out)};
}

}  // namespace

TEST(CUDABagging, BallotFusedMatchesHostAndUnfusedAcrossEdgeSizes) {
  ScopedFalcataPlan plan_guard;
  Falcata::CUDAVector<Falcata::data_size_t> scratch;
  Falcata::CUDAVector<Falcata::data_size_t> block_buffer;
  Falcata::CUDAVector<Falcata::data_size_t> out_fused;
  Falcata::CUDAVector<Falcata::data_size_t> out_unfused;

  Falcata::data_size_t* pinned_cnt = nullptr;
  Falcata::AllocatePinnedMappedHost(reinterpret_cast<void**>(&pinned_cnt), sizeof(Falcata::data_size_t), __FILE__,
                                    __LINE__);
  Falcata::data_size_t* mapped_cnt =
      static_cast<Falcata::data_size_t*>(Falcata::MappedHostDevicePointer(pinned_cnt));

  const std::vector<Falcata::data_size_t> sizes = {1, 31, 32, 33, 511, 512, 513, 1023, 1024, 1025, 100000};
  const std::vector<double> fracs = {0.0, 0.1, 0.5, 0.8, 0.99, 1.0};
  const std::vector<int> seeds = {0, 7, 42, std::numeric_limits<int>::max()};
  const std::vector<int> iters = {0, 1, 13};

  for (const Falcata::data_size_t n : sizes) {
    out_fused.ResizeDiscard(static_cast<size_t>(n));
    out_unfused.ResizeDiscard(static_cast<size_t>(n));
    for (const double frac : fracs) {
      const int seed = seeds[static_cast<size_t>(n) % seeds.size()];
      const int iter = iters[static_cast<size_t>(n + static_cast<int>(frac * 100)) % iters.size()];

      const auto [ref_cnt, ref_indices] = HostReferenceBag(n, frac, iter, seed);

      // Reference unfused GPU path (bagging_fused_scan = false)
      Falcata::FalcataPlan::Mutable().bagging_fused_scan = false;
      const Falcata::data_size_t unfused_cnt =
          Falcata::CUDABaggingSample(n, frac, iter, seed, &scratch, &block_buffer, out_unfused.RawData());
      ASSERT_EQ(unfused_cnt, ref_cnt) << "n=" << n << " frac=" << frac;
      ASSERT_EQ(out_unfused.ToHost(), ref_indices) << "n=" << n << " frac=" << frac;

      // Poison scratch and block_buffer before testing fused ballot path
      if (scratch.Size() > 0) scratch.SetValue(0x5A);
      if (block_buffer.Size() > 0) block_buffer.SetValue(0x5A);

      // Fused ballot path with mapped pinned readback
      Falcata::FalcataPlan::Mutable().bagging_fused_scan = true;
      Falcata::FalcataPlan::Mutable().readback_kernel = true;
      *pinned_cnt = -1;
      const Falcata::data_size_t fused_mapped_cnt = Falcata::CUDABaggingSample(
          n, frac, iter, seed, &scratch, &block_buffer, out_fused.RawData(), pinned_cnt, mapped_cnt);
      ASSERT_EQ(fused_mapped_cnt, ref_cnt) << "n=" << n << " frac=" << frac;
      ASSERT_EQ(out_fused.ToHost(), ref_indices) << "n=" << n << " frac=" << frac;

      // Fused ballot path with pinned async D2H fallback (readback_kernel = false)
      Falcata::FalcataPlan::Mutable().readback_kernel = false;
      *pinned_cnt = -1;
      const Falcata::data_size_t fused_pinned_cnt = Falcata::CUDABaggingSample(
          n, frac, iter, seed, &scratch, &block_buffer, out_fused.RawData(), pinned_cnt, mapped_cnt);
      ASSERT_EQ(fused_pinned_cnt, ref_cnt) << "n=" << n << " frac=" << frac;
      ASSERT_EQ(out_fused.ToHost(), ref_indices) << "n=" << n << " frac=" << frac;

      // Fused ballot path with default 7-arg synchronous pageable fallback
      const Falcata::data_size_t fused_default_cnt =
          Falcata::CUDABaggingSample(n, frac, iter, seed, &scratch, &block_buffer, out_fused.RawData());
      ASSERT_EQ(fused_default_cnt, ref_cnt) << "n=" << n << " frac=" << frac;
      ASSERT_EQ(out_fused.ToHost(), ref_indices) << "n=" << n << " frac=" << frac;
    }
  }

  // Verify shrink/grow reuse of scratch + block_buffer across multiple seeds & rounds
  Falcata::FalcataPlan::Mutable().bagging_fused_scan = true;
  Falcata::FalcataPlan::Mutable().readback_kernel = true;
  const std::vector<Falcata::data_size_t> seq = {100000, 33, 1025, 1, 513, 100000};
  for (size_t step = 0; step < seq.size(); ++step) {
    const Falcata::data_size_t n = seq[step];
    out_fused.ResizeDiscard(static_cast<size_t>(n));
    const int iter = static_cast<int>(step);
    const int seed = seeds[step % seeds.size()];
    const auto [ref_cnt, ref_indices] = HostReferenceBag(n, 0.5, iter, seed);
    const Falcata::data_size_t cnt = Falcata::CUDABaggingSample(
        n, 0.5, iter, seed, &scratch, &block_buffer, out_fused.RawData(), pinned_cnt, mapped_cnt);
    ASSERT_EQ(cnt, ref_cnt) << "step=" << step << " n=" << n;
    ASSERT_EQ(out_fused.ToHost(), ref_indices) << "step=" << step << " n=" << n;
  }

  EXPECT_EQ(Falcata::FreePinnedHost(pinned_cnt), cudaSuccess);
}

TEST(CUDABagging, MultiPassBlockBaseCarryMatchesUnfused) {
  ScopedFalcataPlan plan_guard;
  // 10 * 2^20 + 517 = 10,486,277 rows -> 10,241 tiles of 1024 -> 3 passes of 4096 in BaggingBlockBaseKernel
  // (exercises double-buffered warp_sums carry across even & odd passes plus partial int4 tail).
  const Falcata::data_size_t n = 10 * 1024 * 1024 + 517;
  Falcata::CUDAVector<Falcata::data_size_t> scratch;
  Falcata::CUDAVector<Falcata::data_size_t> block_buffer;
  Falcata::CUDAVector<Falcata::data_size_t> out_fused(static_cast<size_t>(n));
  Falcata::CUDAVector<Falcata::data_size_t> out_unfused(static_cast<size_t>(n));

  Falcata::data_size_t* pinned_cnt = nullptr;
  Falcata::AllocatePinnedMappedHost(reinterpret_cast<void**>(&pinned_cnt), sizeof(Falcata::data_size_t), __FILE__,
                                    __LINE__);
  Falcata::data_size_t* mapped_cnt =
      static_cast<Falcata::data_size_t*>(Falcata::MappedHostDevicePointer(pinned_cnt));

  for (const double frac : {0.1, 0.5, 0.99}) {
    Falcata::FalcataPlan::Mutable().bagging_fused_scan = false;
    const Falcata::data_size_t ref_cnt =
        Falcata::CUDABaggingSample(n, frac, 5, 17, &scratch, &block_buffer, out_unfused.RawData());
    const std::vector<Falcata::data_size_t> ref_indices = out_unfused.ToHost();

    Falcata::FalcataPlan::Mutable().bagging_fused_scan = true;
    Falcata::FalcataPlan::Mutable().readback_kernel = true;
    const Falcata::data_size_t got_cnt = Falcata::CUDABaggingSample(
        n, frac, 5, 17, &scratch, &block_buffer, out_fused.RawData(), pinned_cnt, mapped_cnt);
    ASSERT_EQ(got_cnt, ref_cnt) << "frac=" << frac;
    ASSERT_EQ(out_fused.ToHost(), ref_indices) << "frac=" << frac;
  }

  EXPECT_EQ(Falcata::FreePinnedHost(pinned_cnt), cudaSuccess);
}

TEST(CUDABagging, BalancedAndQueryBaggingMatchHostReferenceBitForBit) {
  ScopedFalcataPlan plan_guard;
  Falcata::CUDAVector<Falcata::data_size_t> scratch;
  Falcata::CUDAVector<Falcata::data_size_t> block_buffer;
  Falcata::CUDAVector<Falcata::data_size_t> out_fused;
  Falcata::CUDAVector<Falcata::data_size_t> out_unfused;

  Falcata::data_size_t* pinned_cnt = nullptr;
  Falcata::AllocatePinnedMappedHost(reinterpret_cast<void**>(&pinned_cnt), sizeof(Falcata::data_size_t), __FILE__,
                                    __LINE__);
  Falcata::data_size_t* mapped_cnt =
      static_cast<Falcata::data_size_t*>(Falcata::MappedHostDevicePointer(pinned_cnt));

  // 0. Edge cases: num_data == 0 and nonzero row_offset
  {
    ASSERT_EQ(Falcata::CUDABalancedBaggingSample(0, nullptr, 0.5, 0.5, 0, 1, &scratch, &block_buffer, nullptr), 0);
    ASSERT_EQ(Falcata::CUDABaggingByQuerySample(0, 0, nullptr, 0.5, 0, 1, &scratch, &block_buffer, nullptr), 0);
    const Falcata::data_size_t n_off = 1300;
    const Falcata::data_size_t row_off = 4097;
    std::vector<Falcata::label_t> h_labels(static_cast<size_t>(n_off));
    for (Falcata::data_size_t i = 0; i < n_off; ++i) {
      h_labels[static_cast<size_t>(i)] = (i % 3 == 0) ? 1.0f : 0.0f;
    }
    Falcata::CUDAVector<Falcata::label_t> d_labels;
    d_labels.InitFromHostVector(h_labels);
    out_fused.ResizeDiscard(static_cast<size_t>(n_off));
    out_unfused.ResizeDiscard(static_cast<size_t>(n_off));
    std::vector<Falcata::data_size_t> ref_indices(static_cast<size_t>(n_off));
    Falcata::data_size_t left = 0, right = n_off;
    for (Falcata::data_size_t i = 0; i < n_off; ++i) {
      const float frac = (h_labels[static_cast<size_t>(i)] > 0.0f) ? 0.85f : 0.35f;
      if (HostBagKeep(i + row_off, frac, 2, 55u)) {
        ref_indices[left++] = i;
      } else {
        ref_indices[--right] = i;
      }
    }
    Falcata::FalcataPlan::Mutable().bagging_fused_scan = false;
    ASSERT_EQ(Falcata::CUDABalancedBaggingSample(n_off, d_labels.RawDataReadOnly(), 0.85, 0.35, 2, 55, &scratch,
                                                 &block_buffer, out_unfused.RawData(), nullptr, nullptr, row_off),
              left);
    ASSERT_EQ(out_unfused.ToHost(), ref_indices);
    Falcata::FalcataPlan::Mutable().bagging_fused_scan = true;
    ASSERT_EQ(Falcata::CUDABalancedBaggingSample(n_off, d_labels.RawDataReadOnly(), 0.85, 0.35, 2, 55, &scratch,
                                                 &block_buffer, out_fused.RawData(), pinned_cnt, mapped_cnt, row_off),
              left);
    ASSERT_EQ(out_fused.ToHost(), ref_indices);
  }

  // 1. Balanced bagging across edge sizes and (pos_frac, neg_frac) combinations
  const std::vector<Falcata::data_size_t> sizes = {1, 33, 513, 1024, 1025, 25000};
  const std::vector<std::pair<double, double>> frac_pairs = {
      {1.0, 0.25}, {0.3, 1.0}, {0.8, 0.2}, {0.0, 1.0}, {1.0, 0.0}, {0.0, 0.0}, {1.0, 1.0}};
  for (const Falcata::data_size_t n : sizes) {
    std::vector<Falcata::label_t> h_labels(static_cast<size_t>(n));
    for (Falcata::data_size_t i = 0; i < n; ++i) {
      h_labels[static_cast<size_t>(i)] = ((i * 7 + 3) % 5 == 0) ? 1.0f : 0.0f;
    }
    Falcata::CUDAVector<Falcata::label_t> d_labels;
    d_labels.InitFromHostVector(h_labels);
    out_fused.ResizeDiscard(static_cast<size_t>(n));
    out_unfused.ResizeDiscard(static_cast<size_t>(n));
    for (size_t fp = 0; fp < frac_pairs.size(); ++fp) {
      const double pf = frac_pairs[fp].first;
      const double nf = frac_pairs[fp].second;
      const int iter = static_cast<int>(fp + 1);
      const int seed = 101 + static_cast<int>(fp);
      std::vector<Falcata::data_size_t> ref_indices(static_cast<size_t>(n));
      Falcata::data_size_t left = 0;
      Falcata::data_size_t right = n;
      for (Falcata::data_size_t i = 0; i < n; ++i) {
        const float frac = (h_labels[static_cast<size_t>(i)] > 0.0f) ? static_cast<float>(pf) : static_cast<float>(nf);
        if (HostBagKeep(i, frac, iter, static_cast<uint32_t>(seed))) {
          ref_indices[left++] = i;
        } else {
          ref_indices[--right] = i;
        }
      }
      Falcata::FalcataPlan::Mutable().bagging_fused_scan = false;
      const Falcata::data_size_t unfused_cnt = Falcata::CUDABalancedBaggingSample(
          n, d_labels.RawDataReadOnly(), pf, nf, iter, seed, &scratch, &block_buffer, out_unfused.RawData());
      ASSERT_EQ(unfused_cnt, left) << "n=" << n << " fp=" << fp;
      ASSERT_EQ(out_unfused.ToHost(), ref_indices) << "n=" << n << " fp=" << fp;

      Falcata::FalcataPlan::Mutable().bagging_fused_scan = true;
      Falcata::FalcataPlan::Mutable().readback_kernel = true;
      *pinned_cnt = -1;
      const Falcata::data_size_t fused_cnt = Falcata::CUDABalancedBaggingSample(
          n, d_labels.RawDataReadOnly(), pf, nf, iter, seed, &scratch, &block_buffer, out_fused.RawData(),
          pinned_cnt, mapped_cnt);
      ASSERT_EQ(fused_cnt, left) << "n=" << n << " fp=" << fp;
      ASSERT_EQ(out_fused.ToHost(), ref_indices) << "n=" << n << " fp=" << fp;
    }
  }

  // 2. Query bagging: single huge query (> 1024 rows), single-row queries, mixed sizes with empty queries
  const std::vector<std::vector<Falcata::data_size_t>> query_layouts = {
      {2500},
      {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
      {0, 5, 0, 1200, 0, 0, 33, 2100, 1, 0, 77, 513, 0},
  };
  for (size_t li = 0; li < query_layouts.size(); ++li) {
    const auto& qsizes = query_layouts[li];
    const Falcata::data_size_t num_q = static_cast<Falcata::data_size_t>(qsizes.size());
    std::vector<Falcata::data_size_t> h_qb(static_cast<size_t>(num_q) + 1, 0);
    for (Falcata::data_size_t q = 0; q < num_q; ++q) {
      h_qb[static_cast<size_t>(q) + 1] = h_qb[static_cast<size_t>(q)] + qsizes[static_cast<size_t>(q)];
    }
    const Falcata::data_size_t n = h_qb.back();
    Falcata::CUDAVector<Falcata::data_size_t> d_qb;
    d_qb.InitFromHostVector(h_qb);
    out_fused.ResizeDiscard(static_cast<size_t>(n));
    out_unfused.ResizeDiscard(static_cast<size_t>(n));

    for (const double frac : {0.0, 0.35, 0.7, 1.0}) {
      const int iter = 3 + static_cast<int>(li);
      const int seed = 77;
      std::vector<Falcata::data_size_t> ref_indices(static_cast<size_t>(n));
      Falcata::data_size_t left = 0;
      Falcata::data_size_t right = n;
      for (Falcata::data_size_t q = 0; q < num_q; ++q) {
        const bool keep = HostBagKeep(q, static_cast<float>(frac), iter, static_cast<uint32_t>(seed));
        for (Falcata::data_size_t i = h_qb[static_cast<size_t>(q)]; i < h_qb[static_cast<size_t>(q) + 1]; ++i) {
          if (keep) {
            ref_indices[left++] = i;
          } else {
            ref_indices[--right] = i;
          }
        }
      }
      Falcata::FalcataPlan::Mutable().bagging_fused_scan = false;
      const Falcata::data_size_t unfused_cnt = Falcata::CUDABaggingByQuerySample(
          n, num_q, d_qb.RawDataReadOnly(), frac, iter, seed, &scratch, &block_buffer, out_unfused.RawData());
      ASSERT_EQ(unfused_cnt, left) << "layout=" << li << " frac=" << frac;
      ASSERT_EQ(out_unfused.ToHost(), ref_indices) << "layout=" << li << " frac=" << frac;

      Falcata::FalcataPlan::Mutable().bagging_fused_scan = true;
      Falcata::FalcataPlan::Mutable().readback_kernel = true;
      *pinned_cnt = -1;
      const Falcata::data_size_t fused_cnt = Falcata::CUDABaggingByQuerySample(
          n, num_q, d_qb.RawDataReadOnly(), frac, iter, seed, &scratch, &block_buffer, out_fused.RawData(),
          pinned_cnt, mapped_cnt);
      ASSERT_EQ(fused_cnt, left) << "layout=" << li << " frac=" << frac;
      ASSERT_EQ(out_fused.ToHost(), ref_indices) << "layout=" << li << " frac=" << frac;
    }
  }

  // 3. CUDACompactRowMultWithBalancedBagging bit-for-bit parity
  {
    const Falcata::data_size_t n = 4099;
    std::vector<uint8_t> h_rm(static_cast<size_t>(n));
    std::vector<Falcata::label_t> h_labels(static_cast<size_t>(n));
    for (Falcata::data_size_t i = 0; i < n; ++i) {
      h_rm[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 4);
      h_labels[static_cast<size_t>(i)] = (i % 5 == 0) ? 1.0f : 0.0f;
    }
    Falcata::CUDAVector<uint8_t> d_rm, d_eff(static_cast<size_t>(n));
    Falcata::CUDAVector<Falcata::label_t> d_labels;
    d_rm.InitFromHostVector(h_rm);
    d_labels.InitFromHostVector(h_labels);
    out_fused.ResizeDiscard(static_cast<size_t>(n));

    Falcata::data_size_t* pinned_meta = nullptr;
    Falcata::AllocatePinnedMappedHost(reinterpret_cast<void**>(&pinned_meta), 2 * sizeof(Falcata::data_size_t),
                                      __FILE__, __LINE__);
    Falcata::data_size_t* mapped_meta =
        static_cast<Falcata::data_size_t*>(Falcata::MappedHostDevicePointer(pinned_meta));

    const double pf = 0.9, nf = 0.3;
    const int iter = 4, seed = 99;
    std::vector<uint8_t> ref_eff(static_cast<size_t>(n), 0u);
    std::vector<Falcata::data_size_t> ref_indices(static_cast<size_t>(n));
    Falcata::data_size_t left = 0, right = n, ref_first = 0;
    for (Falcata::data_size_t i = 0; i < n; ++i) {
      const uint8_t bm = h_rm[static_cast<size_t>(i)];
      const float frac = (h_labels[static_cast<size_t>(i)] > 0.0f) ? static_cast<float>(pf) : static_cast<float>(nf);
      if (bm > 0u && HostBagKeep(i, frac, iter, static_cast<uint32_t>(seed), 0x42414C42u)) {
        ref_eff[static_cast<size_t>(i)] = bm;
        if (left == 0) ref_first = i;
        ref_indices[left++] = i;
      } else {
        ref_indices[--right] = i;
      }
    }
    Falcata::data_size_t got_first = -1;
    const Falcata::data_size_t got_cnt = Falcata::CUDACompactRowMultWithBalancedBagging(
        d_rm.RawDataReadOnly(), d_labels.RawDataReadOnly(), n, pf, nf, iter, seed, d_eff.RawData(),
        &scratch, &block_buffer, out_fused.RawData(), pinned_meta, mapped_meta, &got_first);
    ASSERT_EQ(got_cnt, left);
    ASSERT_EQ(got_first, ref_first);
    ASSERT_EQ(d_eff.ToHost(), ref_eff);
    ASSERT_EQ(out_fused.ToHost(), ref_indices);

    // Empty resulting bag (pos_frac = 0, neg_frac = 0)
    Falcata::data_size_t empty_first = -1;
    const Falcata::data_size_t empty_cnt = Falcata::CUDACompactRowMultWithBalancedBagging(
        d_rm.RawDataReadOnly(), d_labels.RawDataReadOnly(), n, 0.0, 0.0, iter, seed, d_eff.RawData(),
        &scratch, &block_buffer, out_fused.RawData(), pinned_meta, mapped_meta, &empty_first);
    ASSERT_EQ(empty_cnt, 0);
    ASSERT_EQ(d_eff.ToHost(), std::vector<uint8_t>(static_cast<size_t>(n), 0u));
    EXPECT_EQ(Falcata::FreePinnedHost(pinned_meta), cudaSuccess);
  }

  EXPECT_EQ(Falcata::FreePinnedHost(pinned_cnt), cudaSuccess);
}

TEST(CUDABagging, SubsampleAndIter0BaggingUseIndependentDomains) {
  constexpr Falcata::data_size_t n = 8000;
  constexpr float sub_frac = 0.5f;
  constexpr double bag_frac = 0.5;
  const double expected = static_cast<double>(n) * static_cast<double>(sub_frac) * bag_frac;
  const double bound = 5.0 * std::sqrt(static_cast<double>(n) * 0.25 * 0.75);

  Falcata::CUDAVector<uint8_t> d_sub(static_cast<size_t>(n));
  Falcata::CUDAVector<uint8_t> d_eff(static_cast<size_t>(n));
  Falcata::CUDAVector<Falcata::data_size_t> scratch;
  Falcata::CUDAVector<Falcata::data_size_t> block_buffer;
  Falcata::CUDAVector<Falcata::data_size_t> out_indices(static_cast<size_t>(n));

  Falcata::data_size_t* pinned_meta = nullptr;
  Falcata::AllocatePinnedMappedHost(reinterpret_cast<void**>(&pinned_meta), 2 * sizeof(Falcata::data_size_t),
                                    __FILE__, __LINE__);
  Falcata::data_size_t* mapped_meta =
      static_cast<Falcata::data_size_t*>(Falcata::MappedHostDevicePointer(pinned_meta));

  for (const uint32_t seed : {0u, 3u, 42u}) {
    for (const int iter : {0, 2}) {
      const uint32_t stream_id = static_cast<uint32_t>(iter);
      std::vector<uint8_t> cpu_sub(static_cast<size_t>(n));
      Falcata::FillRowMultSubsampleCPU(cpu_sub.data(), n, sub_frac, seed, stream_id);
      Falcata::CUDAGenerateRowMultSubsample(d_sub.RawData(), n, sub_frac, seed, stream_id, nullptr);
      ASSERT_EQ(d_sub.ToHost(), cpu_sub) << "CPU/CUDA Subsample parity failed for seed=" << seed << " stream=" << stream_id;

      std::vector<uint8_t> ref_eff(static_cast<size_t>(n), 0u);
      std::vector<Falcata::data_size_t> ref_indices(static_cast<size_t>(n));
      Falcata::data_size_t left = 0;
      Falcata::data_size_t right = n;
      Falcata::data_size_t ref_first = 0;
      for (Falcata::data_size_t i = 0; i < n; ++i) {
        if (cpu_sub[static_cast<size_t>(i)] > 0u &&
            HostBagKeep(i, static_cast<float>(bag_frac), iter, seed, /*domain=*/0u)) {
          ref_eff[static_cast<size_t>(i)] = 1u;
          if (left == 0) ref_first = i;
          ref_indices[static_cast<size_t>(left++)] = i;
        } else {
          ref_indices[static_cast<size_t>(--right)] = i;
        }
      }

      Falcata::data_size_t first_active = -1;
      const Falcata::data_size_t got_cnt = Falcata::CUDACompactRowMultWithBagging(
          d_sub.RawDataReadOnly(), n, bag_frac, iter, static_cast<int>(seed), d_eff.RawData(),
          &scratch, &block_buffer, out_indices.RawData(), pinned_meta, mapped_meta, &first_active);
      ASSERT_EQ(got_cnt, left) << "seed=" << seed << " iter=" << iter;
      ASSERT_EQ(first_active, ref_first) << "seed=" << seed << " iter=" << iter;
      ASSERT_EQ(d_eff.ToHost(), ref_eff) << "seed=" << seed << " iter=" << iter;
      ASSERT_EQ(out_indices.ToHost(), ref_indices) << "seed=" << seed << " iter=" << iter;
      EXPECT_LT(std::fabs(static_cast<double>(got_cnt) - expected), bound)
          << "seed=" << seed << " iter=" << iter << " got=" << got_cnt << " expected=" << expected;
    }
  }

  // Subsample(1.0) composed with iter-0 bagging must match plain (nullptr) bagging bit-for-bit.
  Falcata::CUDAGenerateRowMultSubsample(d_sub.RawData(), n, 1.0f, /*seed=*/7u, /*stream_id=*/0u, nullptr);
  Falcata::CUDAVector<uint8_t> d_eff_plain(static_cast<size_t>(n));
  Falcata::CUDAVector<Falcata::data_size_t> out_plain(static_cast<size_t>(n));
  const Falcata::data_size_t cnt_sub1 = Falcata::CUDACompactRowMultWithBagging(
      d_sub.RawDataReadOnly(), n, bag_frac, /*iter=*/0, /*seed=*/7, d_eff.RawData(),
      &scratch, &block_buffer, out_indices.RawData(), pinned_meta, mapped_meta, nullptr);
  const Falcata::data_size_t cnt_plain = Falcata::CUDACompactRowMultWithBagging(
      nullptr, n, bag_frac, /*iter=*/0, /*seed=*/7, d_eff_plain.RawData(),
      &scratch, &block_buffer, out_plain.RawData(), pinned_meta, mapped_meta, nullptr);
  ASSERT_EQ(cnt_sub1, cnt_plain);
  ASSERT_EQ(d_eff.ToHost(), d_eff_plain.ToHost());
  ASSERT_EQ(out_indices.ToHost(), out_plain.ToHost());

  EXPECT_EQ(Falcata::FreePinnedHost(pinned_meta), cudaSuccess);
}
