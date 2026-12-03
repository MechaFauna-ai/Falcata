/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>

#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_bagging.hpp>

namespace {

struct ScopedFalcataPlan {
  Falcata::FalcataPlan saved;
  ScopedFalcataPlan() : saved(Falcata::FalcataPlan::Get()) {}
  ~ScopedFalcataPlan() { Falcata::FalcataPlan::Mutable() = saved; }
};

// Exact host-side mirror of Philox4x32-10 in src/boosting/cuda/cuda_bagging.cu.
bool HostBagKeep(const Falcata::data_size_t row, const float bagging_fraction, const int iter, const uint32_t seed) {
  uint32_t cx = static_cast<uint32_t>(row);
  uint32_t cy = static_cast<uint32_t>(iter);
  uint32_t cz = 0u;
  uint32_t cw = 0u;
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

  (void)cudaFreeHost(pinned_cnt);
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

  (void)cudaFreeHost(pinned_cnt);
}
