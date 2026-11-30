/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/bin.h>

#include <cstring>
#include <memory>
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
                  if (go_left) ref_lte.push_back(idx); else ref_gt.push_back(idx);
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
              if (go_left) ref_lte.push_back(idx); else ref_gt.push_back(idx);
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
