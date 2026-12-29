/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/bin.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using Falcata::Bin;
using Falcata::BinIterator;
using Falcata::data_size_t;

// a 4-bit dense bin (num_bin <= 16) keeps the odd rows' nibbles in a side
// buffer until FinishLoad merges it into the packed data
std::unique_ptr<Bin> Make4BitBin(data_size_t num_data) {
  return std::unique_ptr<Bin>(Bin::CreateDenseBin(num_data, 16));
}

std::vector<uint32_t> RawValues(const Bin& bin, data_size_t num_data) {
  std::unique_ptr<BinIterator> it(bin.GetIterator(0, 15, 0));
  std::vector<uint32_t> out;
  for (data_size_t i = 0; i < num_data; ++i) {
    out.push_back(it->RawGet(i));
  }
  return out;
}

}  // namespace

// Push after FinishLoad dereferenced the released side buffer for an odd row
// (and an even-row push cleared the odd neighbour's nibble).
TEST(DenseBin4Bit, PushAfterFinishLoadUpdatesInPlace) {
  auto bin = Make4BitBin(5);
  for (data_size_t i = 0; i < 5; ++i) {
    bin->Push(0, i, static_cast<uint32_t>(i + 1));
  }
  bin->FinishLoad();
  EXPECT_EQ(RawValues(*bin, 5), std::vector<uint32_t>({1, 2, 3, 4, 5}));
  bin->Push(0, 1, 9);
  bin->Push(0, 2, 15);
  bin->Push(0, 4, 0);
  EXPECT_EQ(RawValues(*bin, 5), std::vector<uint32_t>({1, 9, 15, 4, 0}));
}

// ReSize grew the packed data but not the side buffer, so an odd-row push past
// the original size wrote past the side buffer.
TEST(DenseBin4Bit, ReSizeGrowsTheSideBuffer) {
  auto bin = Make4BitBin(4);
  bin->Push(0, 1, 7);
  bin->ReSize(100);
  for (data_size_t i = 4; i < 100; ++i) {
    bin->Push(0, i, static_cast<uint32_t>(i % 16));
  }
  bin->FinishLoad();
  const auto values = RawValues(*bin, 100);
  EXPECT_EQ(values[1], 7u);
  for (data_size_t i = 4; i < 100; ++i) {
    EXPECT_EQ(values[i], static_cast<uint32_t>(i % 16)) << i;
  }
}

// Clone (the private copy constructor) copied the packed data but not the side
// buffer, so a clone taken before FinishLoad lost every odd row.
TEST(DenseBin4Bit, CloneBeforeFinishLoadKeepsOddRows) {
  auto bin = Make4BitBin(6);
  for (data_size_t i = 0; i < 6; ++i) {
    bin->Push(0, i, static_cast<uint32_t>(10 + i));
  }
  std::unique_ptr<Bin> clone(bin->Clone());
  clone->Push(0, 5, 3);
  clone->FinishLoad();
  bin->FinishLoad();
  EXPECT_EQ(RawValues(*clone, 6), std::vector<uint32_t>({10, 11, 12, 13, 14, 3}));
  EXPECT_EQ(RawValues(*bin, 6), std::vector<uint32_t>({10, 11, 12, 13, 14, 15}));
}

// MaxStoredBin scans every stored value of a loaded binary dataset (FeatureGroup::CheckLoadedBins): it must equal the
// element-wise maximum for every width, with the maximum in either nibble of a 4-bit byte, an odd row count, and
// sizes past the vectorized loop's blocks.
TEST(DenseBin, MaxStoredBinIsTheLargestStoredValue) {
  for (const int num_bin : {16, 255, 60000, 70000}) {
    for (const data_size_t n : {1, 2, 3, 31, 64, 1001}) {
      for (data_size_t at = 0; at < n; at += (n > 64 ? 97 : 1)) {
        std::unique_ptr<Bin> bin(Bin::CreateDenseBin(n, num_bin));
        const uint32_t top = static_cast<uint32_t>(num_bin - 1);
        for (data_size_t i = 0; i < n; ++i) {
          bin->Push(0, i, i == at ? top : static_cast<uint32_t>(i % 3));
        }
        bin->FinishLoad();
        EXPECT_EQ(bin->MaxStoredBin(), top) << "num_bin " << num_bin << " n " << n << " at " << at;
      }
    }
  }
  std::unique_ptr<Bin> zeros(Bin::CreateDenseBin(7, 16));
  zeros->FinishLoad();
  EXPECT_EQ(zeros->MaxStoredBin(), 0u);
}

// zero_init=false skips the upfront memset and 4-bit odd-nibble staging buffer
// for callers that immediately overwrite every entry (LoadFromMemory / CopySubrow).
TEST(DenseBin, UninitializedOverwritePathsMatchZeroInit) {
  for (const int num_bin : {16, 255, 60000, 70000}) {
    const data_size_t n = 1001;
    std::unique_ptr<Bin> src(Bin::CreateDenseBin(n, num_bin));
    for (data_size_t i = 0; i < n; ++i) {
      src->Push(0, i, static_cast<uint32_t>(i % num_bin));
    }
    src->FinishLoad();

    // 1. LoadFromMemory (contiguous and indexed odd-row copy) into zero_init=false bin
    std::unique_ptr<Bin> loaded(Bin::CreateDenseBin(n, num_bin, /*zero_init=*/false));
    loaded->LoadFromMemory(src->get_data(), {});
    std::unique_ptr<BinIterator> sit(src->GetIterator(0, static_cast<uint32_t>(num_bin - 1), 0));
    std::unique_ptr<BinIterator> lit(loaded->GetIterator(0, static_cast<uint32_t>(num_bin - 1), 0));
    for (data_size_t i = 0; i < n; ++i) {
      EXPECT_EQ(lit->RawGet(i), sit->RawGet(i)) << "num_bin=" << num_bin << " i=" << i;
    }

    // Indexed LoadFromMemory with an odd row count
    std::vector<data_size_t> odd_idx;
    for (data_size_t i = 0; i < n; i += 2) {
      odd_idx.push_back(i);  // 501 entries (odd)
    }
    std::unique_ptr<Bin> idx_loaded(
        Bin::CreateDenseBin(static_cast<data_size_t>(odd_idx.size()), num_bin, /*zero_init=*/false));
    idx_loaded->LoadFromMemory(src->get_data(), odd_idx);
    std::unique_ptr<BinIterator> ilit(idx_loaded->GetIterator(0, static_cast<uint32_t>(num_bin - 1), 0));
    for (size_t i = 0; i < odd_idx.size(); ++i) {
      EXPECT_EQ(ilit->RawGet(static_cast<data_size_t>(i)), sit->RawGet(odd_idx[i]));
    }

    // 2. CopySubrow (pre-poisoned buffer so partial-copy tail zeroing is actually exercised)
    std::vector<data_size_t> used;
    for (data_size_t i = 1; i < n; i += 2) {
      used.push_back(i);
    }
    const data_size_t sub_n = static_cast<data_size_t>(used.size());
    std::unique_ptr<Bin> sub(Bin::CreateDenseBin(sub_n + 5, num_bin, /*zero_init=*/false));
    const size_t raw_bytes = (num_bin <= 16) ? static_cast<size_t>((sub_n + 5 + 1) / 2)
                             : (num_bin <= 256) ? static_cast<size_t>(sub_n + 5)
                             : (num_bin <= 65536) ? static_cast<size_t>(sub_n + 5) * 2
                             : static_cast<size_t>(sub_n + 5) * 4;
    std::memset(sub->get_data(), 0x55, raw_bytes);
    sub->CopySubrow(src.get(), used.data(), sub_n);
    std::unique_ptr<BinIterator> subit(sub->GetIterator(0, static_cast<uint32_t>(num_bin - 1), 0));
    for (data_size_t i = 0; i < sub_n; ++i) {
      EXPECT_EQ(subit->RawGet(i), sit->RawGet(used[i])) << "num_bin=" << num_bin << " sub i=" << i;
    }
    for (data_size_t i = sub_n; i < sub_n + 5; ++i) {
      EXPECT_EQ(subit->RawGet(i), 0u) << "tail not zeroed at " << i;
    }

    // 3. ReSize retains capacity on shrink and in-place re-grow (no reallocation, zeros exposed tail)
    std::unique_ptr<Bin> clone(loaded->Clone());
    void* orig_ptr = clone->get_data();
    clone->ReSize(n - 20);
    EXPECT_EQ(clone->get_data(), orig_ptr);
    clone->ReSize(n);
    EXPECT_EQ(clone->get_data(), orig_ptr);
    std::unique_ptr<BinIterator> cit(clone->GetIterator(0, static_cast<uint32_t>(num_bin - 1), 0));
    EXPECT_EQ(cit->RawGet(n - 21), sit->RawGet(n - 21));
    for (data_size_t i = n - 20; i < n; ++i) {
      EXPECT_EQ(cit->RawGet(i), 0u) << "in-place regrow tail not zeroed at " << i;
    }
    clone->ReSize(n + 17);
    std::unique_ptr<BinIterator> git(clone->GetIterator(0, static_cast<uint32_t>(num_bin - 1), 0));
    EXPECT_EQ(git->RawGet(n - 21), sit->RawGet(n - 21));
    for (data_size_t i = n; i < n + 17; ++i) {
      EXPECT_EQ(git->RawGet(i), 0u);
    }
  }
}

// Verify SparseBin::FinishLoad across all thread-buffer layouts (single tid=0,
// single tid>0, sorted disjoint in-order with tid=0 lowest, sorted disjoint
// out-of-order tids, and overlapping/unsorted fallback) plus LoadFromMemory
// round-trip against an independent expected vector.
TEST(SparseBin, FinishLoadFastPathsAndFallback) {
  auto collect = [](const Bin& bin, data_size_t n) {
    std::unique_ptr<BinIterator> it(bin.GetIterator(1, 100, 0));
    std::vector<uint32_t> out(n);
    for (data_size_t i = 0; i < n; ++i) {
      out[i] = it->RawGet(i);
    }
    return out;
  };
  const data_size_t n = 40;
  // Independent expected output (no dependency on FinishLoad implementation)
  std::vector<uint32_t> expected(n, 0);
  for (data_size_t i = 0; i < n; i += 3) {
    expected[i] = static_cast<uint32_t>((i % 15) + 1);
  }

  // 1. Single non-empty buffer at tid == 0 + LoadFromMemory round-trip
  {
    std::unique_ptr<Bin> b(Bin::CreateSparseBin(n, 64));
    b->ReservePushThreads(4);
    for (data_size_t i = 0; i < n; i += 3) {
      b->Push(0, i, expected[i]);
    }
    b->FinishLoad();
    EXPECT_EQ(collect(*b, n), expected);

    struct VectorWriter : public Falcata::BinaryWriter {
      std::vector<char> data;
      size_t Write(const void* ptr, size_t bytes) override {
        const char* c = reinterpret_cast<const char*>(ptr);
        data.insert(data.end(), c, c + bytes);
        return bytes;
      }
    } writer;
    b->SaveBinaryToFile(&writer);
    std::unique_ptr<Bin> loaded(Bin::CreateSparseBin(n, 64));
    loaded->LoadFromMemory(writer.data.data(), {});
    EXPECT_EQ(collect(*loaded, n), expected);
  }
  // 2. Single non-empty buffer at tid > 0
  {
    std::unique_ptr<Bin> b(Bin::CreateSparseBin(n, 64));
    b->ReservePushThreads(4);
    for (data_size_t i = 0; i < n; i += 3) {
      b->Push(2, i, expected[i]);
    }
    b->FinishLoad();
    EXPECT_EQ(collect(*b, n), expected);
  }
  // 3. Disjoint sorted buffers in tid order (non_empty[0] == 0 fast path)
  {
    std::unique_ptr<Bin> b(Bin::CreateSparseBin(n, 64));
    b->ReservePushThreads(4);
    for (data_size_t i = 0; i < n; i += 3) {
      const int tid = (i < 15) ? 0 : ((i < 30) ? 1 : 2);
      b->Push(tid, i, expected[i]);
    }
    b->FinishLoad();
    EXPECT_EQ(collect(*b, n), expected);
  }
  // 4. Disjoint sorted buffers in non-zero-first tid order (merged path)
  {
    std::unique_ptr<Bin> b(Bin::CreateSparseBin(n, 64));
    b->ReservePushThreads(4);
    for (data_size_t i = 0; i < n; i += 3) {
      const int tid = (i < 15) ? 3 : ((i < 30) ? 0 : 1);
      b->Push(tid, i, expected[i]);
    }
    b->FinishLoad();
    EXPECT_EQ(collect(*b, n), expected);
  }
  // 5. Interleaved/unsorted fallback across threads
  {
    std::unique_ptr<Bin> b(Bin::CreateSparseBin(n, 64));
    b->ReservePushThreads(4);
    for (data_size_t i = n - 1; i >= 0; --i) {
      if (i % 3 == 0) {
        b->Push(i % 4, i, expected[i]);
      }
    }
    b->FinishLoad();
    EXPECT_EQ(collect(*b, n), expected);
  }
}

TEST(DenseBin, ConstructHistogramMatchesScalarReferenceBitIdentically) {
  for (const int num_bin : {16, 255, 1000, 70000}) {
    for (const data_size_t n : {0, 1, 2, 3, 4, 5, 17, 63, 64, 65, 70}) {
      const data_size_t alloc_n = n > 0 ? n : 1;
      std::unique_ptr<Bin> bin(Bin::CreateDenseBin(alloc_n, num_bin));
      std::vector<uint32_t> vals(alloc_n);
      for (data_size_t i = 0; i < alloc_n; ++i) {
        vals[i] = static_cast<uint32_t>((i * 7 + 3) % num_bin);
        bin->Push(0, i, vals[i]);
      }
      bin->FinishLoad();

      std::vector<Falcata::score_t> grads(alloc_n);
      std::vector<Falcata::score_t> hess(alloc_n);
      std::vector<data_size_t> indices(alloc_n);
      for (data_size_t i = 0; i < alloc_n; ++i) {
        grads[i] = static_cast<Falcata::score_t>((i % 13) * 0.125f - 0.75f);
        hess[i] = static_cast<Falcata::score_t>((i % 7 + 1) * 0.0625f);
        indices[i] = alloc_n - 1 - i;
      }

      // Direct (no indices)
      std::vector<Falcata::hist_t> got(static_cast<size_t>(num_bin) * 2, 0.0);
      std::vector<Falcata::hist_t> ref(static_cast<size_t>(num_bin) * 2, 0.0);
      bin->ConstructHistogram(0, n, grads.data(), hess.data(), got.data());
      for (data_size_t i = 0; i < n; ++i) {
        ref[static_cast<size_t>(vals[i]) * 2] += grads[i];
        ref[static_cast<size_t>(vals[i]) * 2 + 1] += hess[i];
      }
      ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(Falcata::hist_t)), 0)
          << "direct num_bin=" << num_bin << " n=" << n;

      // Indexed (with reversed indices)
      std::fill(got.begin(), got.end(), 0.0);
      std::fill(ref.begin(), ref.end(), 0.0);
      bin->ConstructHistogram(indices.data(), 0, n, grads.data(), hess.data(), got.data());
      for (data_size_t i = 0; i < n; ++i) {
        const uint32_t b = vals[indices[i]];
        ref[static_cast<size_t>(b) * 2] += grads[i];
        ref[static_cast<size_t>(b) * 2 + 1] += hess[i];
      }
      ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(Falcata::hist_t)), 0)
          << "indexed num_bin=" << num_bin << " n=" << n;
    }
  }
}

TEST(DenseBin, ConstructHistogramConstHessianMatchesScalarReferenceBitIdentically) {
  for (const int num_bin : {16, 255, 1000, 70000}) {
    for (const data_size_t n : {0, 1, 2, 3, 4, 5, 7, 17, 63, 64, 65, 70, 131}) {
      const data_size_t alloc_n = n > 0 ? n : 1;
      std::unique_ptr<Bin> bin(Bin::CreateDenseBin(alloc_n, num_bin));
      std::vector<uint32_t> vals(alloc_n);
      for (data_size_t i = 0; i < alloc_n; ++i) {
        vals[i] = static_cast<uint32_t>((i * 7 + 3) % num_bin);
        bin->Push(0, i, vals[i]);
      }
      bin->FinishLoad();

      std::vector<Falcata::score_t> grads(alloc_n);
      std::vector<Falcata::score_t> hess(alloc_n);
      std::vector<data_size_t> indices(alloc_n);
      for (data_size_t i = 0; i < alloc_n; ++i) {
        grads[i] = static_cast<Falcata::score_t>((i % 13) * 0.125f - 0.75f);
        hess[i] = static_cast<Falcata::score_t>((i % 7 + 1) * 0.0625f);
        indices[i] = alloc_n - 1 - i;
      }

      for (const data_size_t start : {0, 1, 2}) {
        if (start > n) {
          continue;
        }
        // Direct constant-hessian (USE_HESSIAN=false, USE_INDICES=false)
        std::vector<Falcata::hist_t> got(static_cast<size_t>(num_bin) * 2, 0.0);
        std::vector<Falcata::hist_t> ref(static_cast<size_t>(num_bin) * 2, 0.0);
        auto* ref_cnt = reinterpret_cast<Falcata::hist_cnt_t*>(ref.data() + 1);
        bin->ConstructHistogram(start, n, grads.data(), got.data());
        for (data_size_t i = start; i < n; ++i) {
          const size_t ti = static_cast<size_t>(vals[i]) * 2;
          ref[ti] += grads[i];
          ++ref_cnt[ti];
        }
        ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(Falcata::hist_t)), 0)
            << "const-hess direct num_bin=" << num_bin << " start=" << start << " n=" << n;

        // Indexed constant-hessian (USE_HESSIAN=false, USE_INDICES=true)
        std::fill(got.begin(), got.end(), 0.0);
        std::fill(ref.begin(), ref.end(), 0.0);
        bin->ConstructHistogram(indices.data(), start, n, grads.data(), got.data());
        for (data_size_t i = start; i < n; ++i) {
          const size_t ti = static_cast<size_t>(vals[indices[i]]) * 2;
          ref[ti] += grads[i];
          ++ref_cnt[ti];
        }
        ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(Falcata::hist_t)), 0)
            << "const-hess indexed num_bin=" << num_bin << " start=" << start << " n=" << n;

        // Direct non-const hessian with odd/even start (exercises 4-bit alignment peel)
        std::fill(got.begin(), got.end(), 0.0);
        std::fill(ref.begin(), ref.end(), 0.0);
        bin->ConstructHistogram(start, n, grads.data(), hess.data(), got.data());
        for (data_size_t i = start; i < n; ++i) {
          const size_t ti = static_cast<size_t>(vals[i]) * 2;
          ref[ti] += grads[i];
          ref[ti + 1] += hess[i];
        }
        ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(Falcata::hist_t)), 0)
            << "var-hess direct num_bin=" << num_bin << " start=" << start << " n=" << n;

        // Direct double-count constant-hessian fast path
        std::fill(got.begin(), got.end(), 0.0);
        std::fill(ref.begin(), ref.end(), 0.0);
        const bool direct_dbl = bin->ConstructHistogramDoubleCount(start, n, grads.data(), got.data());
#if (defined(__SSE2__) || (defined(_M_X64) && !defined(_M_ARM64EC)) || \
     (defined(_M_IX86_FP) && _M_IX86_FP >= 2)) && !defined(SCORE_T_USE_DOUBLE)
        ASSERT_TRUE(direct_dbl);
#endif
        if (direct_dbl) {
          for (data_size_t i = start; i < n; ++i) {
            const size_t ti = static_cast<size_t>(vals[i]) * 2;
            ref[ti] += grads[i];
            ref[ti + 1] += 1.0;
          }
          ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(Falcata::hist_t)), 0)
              << "dblcnt direct num_bin=" << num_bin << " start=" << start << " n=" << n;
        }

        // Indexed double-count constant-hessian fast path
        std::fill(got.begin(), got.end(), 0.0);
        std::fill(ref.begin(), ref.end(), 0.0);
        const bool idx_dbl =
            bin->ConstructHistogramDoubleCount(indices.data(), start, n, grads.data(), got.data());
#if (defined(__SSE2__) || (defined(_M_X64) && !defined(_M_ARM64EC)) || \
     (defined(_M_IX86_FP) && _M_IX86_FP >= 2)) && !defined(SCORE_T_USE_DOUBLE)
        // 4-bit bins (num_bin <= 16) decline the indexed fast path and keep
        // the scalar int-count loop (faster on hybrid-CPU E-cores).
        ASSERT_EQ(idx_dbl, num_bin > 16);
#endif
        if (idx_dbl) {
          for (data_size_t i = start; i < n; ++i) {
            const size_t ti = static_cast<size_t>(vals[indices[i]]) * 2;
            ref[ti] += grads[i];
            ref[ti + 1] += 1.0;
          }
          ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(Falcata::hist_t)), 0)
              << "dblcnt indexed num_bin=" << num_bin << " start=" << start << " n=" << n;
        }
      }
    }
  }
}

TEST(DenseBin, SplitMatchesReferenceAcrossMissingAndBoundaryModes) {
  using Falcata::MissingType;
  const data_size_t n = 40;
  for (const int num_bin : {16, 255}) {
    std::unique_ptr<Bin> bin(Bin::CreateDenseBin(n, num_bin));
    std::vector<uint32_t> vals(n);
    for (data_size_t i = 0; i < n; ++i) {
      vals[i] = static_cast<uint32_t>(i % 8);
      bin->Push(0, i, vals[i]);
    }
    bin->FinishLoad();
    std::vector<data_size_t> indices(n);
    for (data_size_t i = 0; i < n; ++i) indices[i] = i;

    for (const MissingType mt : {MissingType::None, MissingType::Zero, MissingType::NaN}) {
      for (const uint32_t mfb : {0u, 2u, 6u}) {
        for (const bool def_left : {false, true}) {
          for (const uint32_t min_bin : {1u, 3u}) {
            const uint32_t max_bin = (min_bin == 3u) ? 3u : 7u;
            for (const uint32_t thr : {0u, 3u, 7u}) {
              for (const data_size_t cnt : {0, n}) {
                std::vector<data_size_t> lte(cnt > 0 ? cnt : 1, -1);
                std::vector<data_size_t> gt(cnt > 0 ? cnt : 1, -1);
                const data_size_t got_lte = bin->Split(
                    min_bin, max_bin, 2u, mfb, mt, def_left, thr,
                    indices.data(), cnt, lte.data(), gt.data());
                const uint32_t th = thr + min_bin - (mfb == 0u ? 1u : 0u);
                const uint32_t t_zero = min_bin + 2u - (mfb == 0u ? 1u : 0u);
                std::vector<data_size_t> ref_lte, ref_gt;
                const bool mfb_is_zero = (mfb == 2u);
                const bool mfb_is_na = (max_bin == mfb + min_bin && mfb > 0u);
                for (data_size_t i = 0; i < cnt; ++i) {
                  const data_size_t idx = indices[i];
                  const uint32_t b = vals[idx];
                  bool go_left = false;
                  if (min_bin < max_bin) {
                    if ((mt == MissingType::Zero && !mfb_is_zero && b == t_zero) ||
                        (mt == MissingType::NaN && !mfb_is_na && b == max_bin)) {
                      go_left = def_left;
                    } else if (b < min_bin || b > max_bin) {
                      go_left = ((mt == MissingType::NaN && mfb_is_na) ||
                                 (mt == MissingType::Zero && mfb_is_zero)) ? def_left : (mfb <= thr);
                    } else {
                      go_left = (b <= th);
                    }
                  } else {
                    if (mt == MissingType::Zero && !mfb_is_zero && b == t_zero) {
                      go_left = def_left;
                    } else if (b != max_bin) {
                      go_left = ((mt == MissingType::NaN && mfb_is_na) ||
                                 (mt == MissingType::Zero && mfb_is_zero)) ? def_left : (mfb <= thr);
                    } else {
                      go_left = (mt == MissingType::NaN && !mfb_is_na) ? def_left : (max_bin <= th);
                    }
                  }
                  if (go_left) {
                    ref_lte.push_back(idx);
                  } else {
                    ref_gt.push_back(idx);
                  }
                }
                ASSERT_EQ(got_lte, static_cast<data_size_t>(ref_lte.size()));
                for (data_size_t i = 0; i < got_lte; ++i) EXPECT_EQ(lte[i], ref_lte[i]);
                for (size_t i = 0; i < ref_gt.size(); ++i) EXPECT_EQ(gt[i], ref_gt[i]);
              }
            }
          }
          // Also exercise the single-feature (USE_MIN_BIN=false) overload
          for (const uint32_t thr : {0u, 3u, 7u}) {
            std::vector<data_size_t> lte(n, -1), gt(n, -1);
            const data_size_t got_lte = bin->Split(
                7u, 2u, mfb, mt, def_left, thr, indices.data(), n, lte.data(), gt.data());
            const uint32_t th = thr + 1u - (mfb == 0u ? 1u : 0u);
            const uint32_t t_zero = 1u + 2u - (mfb == 0u ? 1u : 0u);
            const bool mfb_is_zero = (mfb == 2u);
            const bool mfb_is_na = (7u == mfb + 1u && mfb > 0u);
            std::vector<data_size_t> ref_lte, ref_gt;
            for (data_size_t i = 0; i < n; ++i) {
              const data_size_t idx = indices[i];
              const uint32_t b = vals[idx];
              bool go_left = false;
              if ((mt == MissingType::Zero && !mfb_is_zero && b == t_zero) ||
                  (mt == MissingType::NaN && !mfb_is_na && b == 7u)) {
                go_left = def_left;
              } else if (b == 0u) {
                go_left = ((mt == MissingType::NaN && mfb_is_na) ||
                           (mt == MissingType::Zero && mfb_is_zero)) ? def_left : (mfb <= thr);
              } else {
                go_left = (b <= th);
              }
              if (go_left) {
                ref_lte.push_back(idx);
              } else {
                ref_gt.push_back(idx);
              }
            }
            ASSERT_EQ(got_lte, static_cast<data_size_t>(ref_lte.size()));
            for (data_size_t i = 0; i < got_lte; ++i) EXPECT_EQ(lte[i], ref_lte[i]);
            for (size_t i = 0; i < ref_gt.size(); ++i) EXPECT_EQ(gt[i], ref_gt[i]);
          }
        }
      }
    }
  }
}

TEST(DenseBin, SplitPrefetchAndInPlaceMatchesReferenceAcrossWidths) {
  using Falcata::MissingType;
  const data_size_t n = 300;
  for (const int num_bin : {16, 255, 1000, 70000}) {
    std::unique_ptr<Bin> bin(Bin::CreateDenseBin(n, num_bin));
    std::vector<uint32_t> vals(n);
    for (data_size_t i = 0; i < n; ++i) {
      vals[i] = static_cast<uint32_t>((i * 13 + 5) % num_bin);
      bin->Push(0, i, vals[i]);
    }
    bin->FinishLoad();
    for (const data_size_t cnt : {0, 1, 15, 16, 31, 32, 33, 64, 65, n}) {
      std::vector<data_size_t> orig_indices(cnt);
      for (data_size_t i = 0; i < cnt; ++i) {
        orig_indices[i] = (i * 17) % n;
      }
      const uint32_t max_b = static_cast<uint32_t>(num_bin - 1);
      const uint32_t thr = max_b / 2;
      for (const bool in_place : {false, true}) {
        std::vector<data_size_t> buf = orig_indices;
        std::vector<data_size_t> lte_buf(cnt > 0 ? cnt : 1, -1);
        std::vector<data_size_t> gt_buf(cnt > 0 ? cnt : 1, -1);
        data_size_t* lte_ptr = in_place ? buf.data() : lte_buf.data();
        const data_size_t got_lte = bin->Split(
            max_b, 0u, 0u, MissingType::None, true, thr,
            buf.data(), cnt, lte_ptr, gt_buf.data());
        std::vector<data_size_t> ref_lte, ref_gt;
        for (data_size_t i = 0; i < cnt; ++i) {
          const data_size_t idx = orig_indices[i];
          const uint32_t b = vals[idx];
          const bool go_left = (b == 0u) || (b <= thr);
          if (go_left) {
            ref_lte.push_back(idx);
          } else {
            ref_gt.push_back(idx);
          }
        }
        ASSERT_EQ(got_lte, static_cast<data_size_t>(ref_lte.size()))
            << "num_bin=" << num_bin << " cnt=" << cnt << " in_place=" << in_place;
        for (data_size_t i = 0; i < got_lte; ++i) {
          EXPECT_EQ(lte_ptr[i], ref_lte[i]);
        }
        for (size_t i = 0; i < ref_gt.size(); ++i) {
          EXPECT_EQ(gt_buf[i], ref_gt[i]);
        }
      }
    }
  }
}

TEST(DenseBin, SplitCategoricalMatchesReferenceAcrossWidthsBitsetsAndInPlace) {
  const data_size_t n = 300;
  for (const int num_bin : {16, 255, 1000, 70000}) {
    std::unique_ptr<Bin> bin(Bin::CreateDenseBin(n, num_bin));
    std::vector<uint32_t> vals(n);
    for (data_size_t i = 0; i < n; ++i) {
      vals[i] = static_cast<uint32_t>((i * 29 + 1) % num_bin);
      bin->Push(0, i, vals[i]);
    }
    bin->FinishLoad();

    // Exercise n_threshold = 0, 1, 2 (<=2 fastpath), 4 & 8 (<=8 fastpath), 12 (>8 fallback)
    const std::vector<int> n_thrs = {0, 1, 2, 4, 8, 12};
    for (const int num_thr : n_thrs) {
      std::vector<uint32_t> bits(num_thr, 0u);
      for (int w = 0; w < num_thr; ++w) {
        bits[w] = 0x55AA33CCu ^ (static_cast<uint32_t>(w) * 0x11111111u);
      }
      for (const bool use_min_bin : {false, true}) {
        const uint32_t min_bin = use_min_bin ? 2u : 1u;
        const uint32_t max_bin = std::min<uint32_t>(static_cast<uint32_t>(num_bin - 1), min_bin + 400u);
        for (const uint32_t mfb : {0u, 3u, 35u}) {
          for (const data_size_t cnt : {0, 1, 17, 32, 65, n}) {
            std::vector<data_size_t> orig_indices(cnt);
            for (data_size_t i = 0; i < cnt; ++i) {
              orig_indices[i] = (i * 7) % n;
            }
            for (const bool in_place : {false, true}) {
              std::vector<data_size_t> buf = orig_indices;
              std::vector<data_size_t> lte_buf(cnt > 0 ? cnt : 1, -1);
              std::vector<data_size_t> gt_buf(cnt > 0 ? cnt : 1, -1);
              data_size_t* lte_ptr = in_place ? buf.data() : lte_buf.data();
              const data_size_t got_lte = use_min_bin
                  ? bin->SplitCategorical(min_bin, max_bin, mfb, bits.data(), num_thr,
                                          buf.data(), cnt, lte_ptr, gt_buf.data())
                  : bin->SplitCategorical(max_bin, mfb, bits.data(), num_thr,
                                          buf.data(), cnt, lte_ptr, gt_buf.data());
              const uint32_t offset = (mfb == 0u) ? 1u : 0u;
              const bool def_left =
                  (mfb > 0u) && Falcata::Common::FindInBitset(bits.data(), static_cast<size_t>(num_thr), mfb);
              std::vector<data_size_t> ref_lte, ref_gt;
              for (data_size_t i = 0; i < cnt; ++i) {
                const data_size_t idx = orig_indices[i];
                const uint32_t b = vals[idx];
                bool go_left = false;
                if (use_min_bin && (b < min_bin || b > max_bin)) {
                  go_left = def_left;
                } else if (!use_min_bin && b == 0u) {
                  go_left = def_left;
                } else {
                  go_left = Falcata::Common::FindInBitset(
                      bits.data(), static_cast<size_t>(num_thr), b - min_bin + offset);
                }
                if (go_left) {
                  ref_lte.push_back(idx);
                } else {
                  ref_gt.push_back(idx);
                }
              }
              ASSERT_EQ(got_lte, static_cast<data_size_t>(ref_lte.size()))
                  << "num_bin=" << num_bin << " num_thr=" << num_thr
                  << " use_min_bin=" << use_min_bin << " mfb=" << mfb
                  << " cnt=" << cnt << " in_place=" << in_place;
              for (data_size_t i = 0; i < got_lte; ++i) {
                EXPECT_EQ(lte_ptr[i], ref_lte[i]);
              }
              for (size_t i = 0; i < ref_gt.size(); ++i) {
                EXPECT_EQ(gt_buf[i], ref_gt[i]);
              }
            }
          }
        }
      }
    }
  }
}

// A packed column can have fewer bins than its width allows (genotypes without
// missing values use 3 of 4). Its histogram ends there, and the kernels added
// 0.0 to the bins behind it: those of the next feature, which another thread
// may be building, or memory past the buffer. The guard bins hold -0.0, which
// adding 0.0 turns into +0.0.
TEST(DenseSubByteBin, HistogramKernelsTouchOnlyBinsWithRows) {
  using Falcata::hist_t;
  using Falcata::score_t;
  const data_size_t num_data = 203;
  std::vector<score_t> grad(num_data), hess(num_data), ones(num_data, 1.0f);
  std::vector<int8_t> packed_gh(2 * num_data);
  std::vector<data_size_t> rows;
  for (data_size_t i = 0; i < num_data; ++i) {
    grad[i] = static_cast<score_t>(i % 7) - 3.25f;
    hess[i] = 0.5f + static_cast<score_t>(i % 3);
    packed_gh[2 * i] = static_cast<int8_t>(i % 3);
    packed_gh[2 * i + 1] = static_cast<int8_t>(i % 5);
    if (i % 4 != 1) {
      rows.push_back(i);
    }
  }
  const auto* quant = reinterpret_cast<const score_t*>(packed_gh.data());
  const data_size_t num_rows = static_cast<data_size_t>(rows.size());
  std::vector<score_t> row_grad(num_rows), row_hess(num_rows);
  for (data_size_t i = 0; i < num_rows; ++i) {
    row_grad[i] = grad[rows[i]];
    row_hess[i] = hess[rows[i]];
  }

  for (const int bits : {1, 2}) {
    for (int num_bin = 1; num_bin <= (1 << bits); ++num_bin) {
      std::unique_ptr<Bin> bin(Bin::CreateSubByteDenseBin(num_data, bits, true));
      std::unique_ptr<Bin> reference(Bin::CreateDenseBin(num_data, 256));  // one byte per row
      for (data_size_t i = 0; i < num_data; ++i) {
        const uint32_t value = static_cast<uint32_t>((i * 5 + i / 9) % num_bin);
        bin->Push(0, i, value);
        reference->Push(0, i, value);
      }
      bin->FinishLoad();
      reference->FinishLoad();
      constexpr int kEntries = 8;  // gradient and Hessian of the 4 bins that 2 bits can hold
      for (int kernel = 0; kernel < 12; ++kernel) {
        SCOPED_TRACE("bits=" + std::to_string(bits) + " num_bin=" + std::to_string(num_bin) +
                     " kernel=" + std::to_string(kernel));
        const auto build = [&](const Bin& b, hist_t* out) {
          switch (kernel) {
            case 0: b.ConstructHistogram(0, num_data, grad.data(), hess.data(), out); break;
            case 1: b.ConstructHistogram(rows.data(), 0, num_rows, row_grad.data(), row_hess.data(), out); break;
            case 2: b.ConstructHistogram(0, num_data, grad.data(), out); break;
            case 3: b.ConstructHistogram(rows.data(), 0, num_rows, row_grad.data(), out); break;
            // counts as doubles: optional in DenseBin, which gives the same sums with a Hessian of 1
            case 4:
              if (&b == reference.get()) {
                b.ConstructHistogram(0, num_data, grad.data(), ones.data(), out);
              } else {
                EXPECT_TRUE(b.ConstructHistogramDoubleCount(0, num_data, grad.data(), out));
              }
              break;
            case 5:
              if (&b == reference.get()) {
                b.ConstructHistogram(rows.data(), 0, num_rows, row_grad.data(), ones.data(), out);
              } else {
                EXPECT_TRUE(b.ConstructHistogramDoubleCount(rows.data(), 0, num_rows, row_grad.data(), out));
              }
              break;
            case 6: b.ConstructHistogramInt8(0, num_data, quant, quant, out); break;
            case 7: b.ConstructHistogramInt8(rows.data(), 0, num_rows, quant, quant, out); break;
            case 8: b.ConstructHistogramInt16(0, num_data, quant, quant, out); break;
            case 9: b.ConstructHistogramInt16(rows.data(), 0, num_rows, quant, out); break;
            case 10: b.ConstructHistogramInt32(0, num_data, quant, quant, out); break;
            default: b.ConstructHistogramInt32(rows.data(), 0, num_rows, quant, out); break;
          }
        };
        std::vector<hist_t> got(kEntries, 0.0), want(kEntries, 0.0);
        std::fill(got.begin() + 2 * num_bin, got.end(), -0.0);
        std::fill(want.begin() + 2 * num_bin, want.end(), -0.0);
        build(*bin, got.data());
        build(*reference, want.data());
        EXPECT_EQ(std::memcmp(got.data(), want.data(), kEntries * sizeof(hist_t)), 0);
      }
    }
  }
}
