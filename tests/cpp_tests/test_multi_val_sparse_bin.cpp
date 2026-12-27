/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <Falcata/bin.h>
#include <Falcata/train_share_states.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace {

using Falcata::data_size_t;
using Falcata::hist_t;
using Falcata::MultiValBin;
using Falcata::score_t;

// per-bin count of stored values, read back through the histogram (gradient 1)
std::vector<int> BinCounts(const MultiValBin& bin) {
  const data_size_t n = bin.num_data();
  std::vector<score_t> grad(n, 1.0f), hess(n, 1.0f);
  std::vector<hist_t> hist(2 * bin.num_bin(), 0.0);
  bin.ConstructHistogram(0, n, grad.data(), hess.data(), hist.data());
  std::vector<int> counts;
  for (int b = 0; b < bin.num_bin(); ++b) {
    counts.push_back(static_cast<int>(hist[2 * b]));
  }
  return counts;
}

}  // namespace

// The copy constructor behind Clone() copied data_ and row_ptr_ but not the
// loader state (t_data_, t_size_, offsets_), so PushOneRow on a clone taken
// before FinishLoad indexed the empty t_size_.
TEST(MultiValSparseBin, CloneBeforeFinishLoadCanStillLoad) {
  std::unique_ptr<MultiValBin> bin(MultiValBin::CreateMultiValSparseBin(4, 6, 1.0));
  bin->PushOneRow(0, 0, {1, 3});
  bin->PushOneRow(0, 1, {2});
  std::unique_ptr<MultiValBin> clone(bin->Clone());
  clone->PushOneRow(0, 2, {5});
  clone->PushOneRow(0, 3, {1});
  clone->FinishLoad();
  EXPECT_EQ(BinCounts(*clone), std::vector<int>({0, 2, 1, 1, 0, 1}));
  EXPECT_EQ(clone->offsets(), bin->offsets());
}

// CopySubcol advanced k while val >= upper[k] with no bound, so a stored bin at
// or past upper.back() read past the range vectors. Values past the last range
// are dropped like values in an unused range.
TEST(MultiValSparseBin, CopySubcolStopsAtTheLastRange) {
  std::unique_ptr<MultiValBin> full(MultiValBin::CreateMultiValSparseBin(3, 10, 1.0));
  full->PushOneRow(0, 0, {1, 6, 9});
  full->PushOneRow(0, 1, {4});
  full->PushOneRow(0, 2, {2, 8});
  full->FinishLoad();
  // keep bins [1, 5) as [1, 5) (delta 0); 6, 8 and 9 are past every range
  std::unique_ptr<MultiValBin> sub(full->CreateLike(3, 5, 1, 1.0, {}));
  sub->CopySubcol(full.get(), {0}, {1}, {5}, {0});
  EXPECT_EQ(BinCounts(*sub), std::vector<int>({0, 1, 1, 0, 1}));
}

TEST(MultiValSparseBin, ConstructHistogramBitIdenticalToScalarReference) {
  for (const int num_bin : {16, 1000, 70000}) {
    const data_size_t n = 60;  // exceeds 32/sizeof(VAL_T) prefetch distance for all VAL_T
    std::unique_ptr<MultiValBin> bin(MultiValBin::CreateMultiValSparseBin(n, num_bin, 8.0));
    std::vector<std::vector<uint32_t>> rows(n);
    // Cover row lengths 0..17 to hit 4x-unrolled SSE2 loop and all tail lengths 0..3.
    for (data_size_t i = 0; i < n; ++i) {
      const int len = static_cast<int>(i % 18);
      for (int k = 0; k < len; ++k) {
        const uint32_t b = static_cast<uint32_t>(((i * 19 + k * 7 + 1) % (num_bin - 1)) + 1);
        rows[i].push_back(b);
      }
      std::sort(rows[i].begin(), rows[i].end());
      rows[i].erase(std::unique(rows[i].begin(), rows[i].end()), rows[i].end());
      bin->PushOneRow(0, i, rows[i]);
    }
    bin->FinishLoad();

    std::vector<score_t> grads(n), hess(n);
    std::vector<data_size_t> indices(n);
    for (data_size_t i = 0; i < n; ++i) {
      grads[i] = static_cast<score_t>(((i % 17) - 8) * 0.13f + 0.07f);
      hess[i] = static_cast<score_t>((i % 11 + 1) * 0.09f);
      indices[i] = n - 1 - i;
    }
    std::vector<score_t> ordered_grads(n), ordered_hess(n);
    for (data_size_t i = 0; i < n; ++i) {
      ordered_grads[i] = grads[indices[i]];
      ordered_hess[i] = hess[indices[i]];
    }

    std::vector<hist_t> got(static_cast<size_t>(num_bin) * 2, 0.0);
    std::vector<hist_t> ref(static_cast<size_t>(num_bin) * 2, 0.0);

    // 1. Contiguous (USE_INDICES=false, USE_PREFETCH=false, ORDERED=false)
    bin->ConstructHistogram(0, n, grads.data(), hess.data(), got.data());
    for (data_size_t i = 0; i < n; ++i) {
      for (uint32_t b : rows[i]) {
        ref[static_cast<size_t>(b) * 2] += grads[i];
        ref[static_cast<size_t>(b) * 2 + 1] += hess[i];
      }
    }
    ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(hist_t)), 0)
        << "contiguous num_bin=" << num_bin;

    // 2. Indexed unordered (USE_INDICES=true, USE_PREFETCH=true, ORDERED=false)
    std::fill(got.begin(), got.end(), 0.0);
    std::fill(ref.begin(), ref.end(), 0.0);
    bin->ConstructHistogram(indices.data(), 0, n, grads.data(), hess.data(), got.data());
    for (data_size_t i = 0; i < n; ++i) {
      const data_size_t idx = indices[i];
      for (uint32_t b : rows[idx]) {
        ref[static_cast<size_t>(b) * 2] += grads[idx];
        ref[static_cast<size_t>(b) * 2 + 1] += hess[idx];
      }
    }
    ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(hist_t)), 0)
        << "indexed num_bin=" << num_bin;

    // 3. Indexed ordered (USE_INDICES=true, USE_PREFETCH=true, ORDERED=true)
    std::fill(got.begin(), got.end(), 0.0);
    bin->ConstructHistogramOrdered(indices.data(), 0, n, ordered_grads.data(), ordered_hess.data(), got.data());
    ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(hist_t)), 0)
        << "ordered num_bin=" << num_bin;
  }
}

TEST(MultiValSparseBin, CopySubrowMatchesScalarReference) {
  for (const int num_bin : {32, 1000, 70000}) {
    const data_size_t n = 120;
    std::unique_ptr<MultiValBin> full(MultiValBin::CreateMultiValSparseBin(n, num_bin, 4.0));
    std::vector<std::vector<uint32_t>> rows(n);
    for (data_size_t i = 0; i < n; ++i) {
      const int len = static_cast<int>(i % 7);
      for (int k = 0; k < len; ++k) {
        rows[i].push_back(static_cast<uint32_t>(((i * 11 + k * 5) % (num_bin - 1)) + 1));
      }
      full->PushOneRow(0, i, rows[i]);
    }
    full->FinishLoad();

    std::vector<data_size_t> used;
    for (data_size_t i = 0; i < n; i += 2) {
      used.push_back(i);
    }
    const data_size_t sub_n = static_cast<data_size_t>(used.size());
    std::unique_ptr<MultiValBin> sub(full->CreateLike(sub_n, num_bin, 1, 4.0, {}));
    sub->CopySubrow(full.get(), used.data(), sub_n);

    std::vector<score_t> grads(sub_n), hess(sub_n);
    for (data_size_t i = 0; i < sub_n; ++i) {
      grads[i] = static_cast<score_t>((i % 9 - 4) * 0.17f);
      hess[i] = static_cast<score_t>((i % 5 + 1) * 0.11f);
    }
    std::vector<hist_t> got(static_cast<size_t>(num_bin) * 2, 0.0);
    std::vector<hist_t> ref(static_cast<size_t>(num_bin) * 2, 0.0);
    sub->ConstructHistogram(0, sub_n, grads.data(), hess.data(), got.data());
    for (data_size_t i = 0; i < sub_n; ++i) {
      for (uint32_t b : rows[used[i]]) {
        ref[static_cast<size_t>(b) * 2] += grads[i];
        ref[static_cast<size_t>(b) * 2 + 1] += hess[i];
      }
    }
    ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(hist_t)), 0)
        << "num_bin=" << num_bin;
  }
}

TEST(MultiValDenseBin, CopySubrowAndSubcolBitIdenticalToReference) {
  for (const int max_feat_bin : {16, 300, 70000}) {
    const int n_feat = 5;
    std::vector<uint32_t> offsets(n_feat + 1, 0);
    for (int f = 0; f < n_feat; ++f) {
      offsets[f + 1] = offsets[f] + static_cast<uint32_t>(max_feat_bin);
    }
    const int num_bin = static_cast<int>(offsets.back());
    for (const data_size_t n : {64, 2500}) {  // covers n_block == 1 and n_block > 1
      std::unique_ptr<MultiValBin> full(MultiValBin::CreateMultiValDenseBin(n, num_bin, n_feat, offsets));
      std::vector<std::vector<uint32_t>> rows(n, std::vector<uint32_t>(n_feat));
      for (data_size_t i = 0; i < n; ++i) {
        for (int f = 0; f < n_feat; ++f) {
          rows[i][f] = static_cast<uint32_t>((i * (f + 3) + f) % max_feat_bin);
        }
        full->PushOneRow(0, i, rows[i]);
      }
      full->FinishLoad();

      std::vector<data_size_t> used;
      for (data_size_t i = 1; i < n; i += 2) {
        used.push_back(i);
      }
      const data_size_t sub_n = static_cast<data_size_t>(used.size());
      std::vector<score_t> grads(sub_n), hess(sub_n);
      for (data_size_t i = 0; i < sub_n; ++i) {
        grads[i] = static_cast<score_t>(((i % 13) - 6) * 0.19f);
        hess[i] = static_cast<score_t>((i % 7 + 1) * 0.07f);
      }

      // CopySubrow (exercises std::memcpy path)
      std::unique_ptr<MultiValBin> sub_row(full->CreateLike(sub_n, num_bin, n_feat, n_feat, offsets));
      sub_row->CopySubrow(full.get(), used.data(), sub_n);
      std::vector<hist_t> got(static_cast<size_t>(num_bin) * 2, 0.0);
      std::vector<hist_t> ref(static_cast<size_t>(num_bin) * 2, 0.0);
      sub_row->ConstructHistogram(0, sub_n, grads.data(), hess.data(), got.data());
      for (data_size_t i = 0; i < sub_n; ++i) {
        for (int f = 0; f < n_feat; ++f) {
          const size_t ti = static_cast<size_t>(rows[used[i]][f] + offsets[f]) * 2;
          ref[ti] += grads[i];
          ref[ti + 1] += hess[i];
        }
      }
      ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(hist_t)), 0)
          << "CopySubrow max_feat_bin=" << max_feat_bin << " n=" << n;

      // CopySubrowAndSubcol
      const std::vector<int> used_cols = {0, 2, 4};
      std::vector<uint32_t> sub_offsets = {0, static_cast<uint32_t>(max_feat_bin),
                                           static_cast<uint32_t>(2 * max_feat_bin),
                                           static_cast<uint32_t>(3 * max_feat_bin)};
      const int sub_num_bin = static_cast<int>(sub_offsets.back());
      std::unique_ptr<MultiValBin> sub_rc(
          full->CreateLike(sub_n, sub_num_bin, static_cast<int>(used_cols.size()),
                           static_cast<double>(used_cols.size()), sub_offsets));
      sub_rc->CopySubrowAndSubcol(full.get(), used.data(), sub_n, used_cols, {}, {}, {});
      std::vector<hist_t> got_rc(static_cast<size_t>(sub_num_bin) * 2, 0.0);
      std::vector<hist_t> ref_rc(static_cast<size_t>(sub_num_bin) * 2, 0.0);
      sub_rc->ConstructHistogram(0, sub_n, grads.data(), hess.data(), got_rc.data());
      for (data_size_t i = 0; i < sub_n; ++i) {
        for (size_t cf = 0; cf < used_cols.size(); ++cf) {
          const size_t ti = static_cast<size_t>(rows[used[i]][used_cols[cf]] + sub_offsets[cf]) * 2;
          ref_rc[ti] += grads[i];
          ref_rc[ti + 1] += hess[i];
        }
      }
      ASSERT_EQ(std::memcmp(got_rc.data(), ref_rc.data(), got_rc.size() * sizeof(hist_t)), 0)
          << "CopySubrowAndSubcol max_feat_bin=" << max_feat_bin << " n=" << n;
    }
  }
}

TEST(MultiValBinWrapperHist, FusedBuildAndSimdMergeBitIdenticalToScalarReference) {
  // Exercises n_data_block_ == 1, n_data_block_ == 2/3/4/5/8/16+ (all 4-way/2-way/1-way
  // HistMerge branches), multi-tile (>512 doubles) and non-aligned bin counts.
  const int prev_threads = OMP_NUM_THREADS();
  struct ThreadGuard {
    int prev;
    ~ThreadGuard() { OMP_SET_NUM_THREADS(prev); }
  } guard{prev_threads};

  for (const int n_threads : {1, 4, 8}) {
    OMP_SET_NUM_THREADS(n_threads);
    for (const int num_bin : {17, 259, 1031}) {
      for (const data_size_t n : {16, 64, 300, 1000, 4500}) {
        // Sparse MultiValBin with non-trivial bin counts and non-power-of-two grads
        MultiValBin* raw_bin = MultiValBin::CreateMultiValSparseBin(n, num_bin, 6.0);
        std::vector<std::vector<uint32_t>> rows(n);
        for (data_size_t i = 0; i < n; ++i) {
          const int len = 1 + static_cast<int>(i % 7);
          for (int k = 0; k < len; ++k) {
            rows[i].push_back(static_cast<uint32_t>(((i * 31 + k * 13) % (num_bin - 1)) + 1));
          }
          std::sort(rows[i].begin(), rows[i].end());
          rows[i].erase(std::unique(rows[i].begin(), rows[i].end()), rows[i].end());
          raw_bin->PushOneRow(0, i, rows[i]);
        }
        raw_bin->FinishLoad();

        // Clone to build exact scalar reference with the exact same block partitioning
        std::unique_ptr<MultiValBin> ref_bin(raw_bin->Clone());
        Falcata::MultiValBinWrapper wrapper(raw_bin, n, {}, 16);
        std::vector<std::unique_ptr<Falcata::FeatureGroup>> empty_groups;
        wrapper.InitTrain({}, empty_groups, {}, nullptr, 0);

        std::vector<score_t> grads(n), hess(n);
        for (data_size_t i = 0; i < n; ++i) {
          grads[i] = static_cast<score_t>(((i % 23) - 11) * 0.137f + 0.011f);
          hess[i] = static_cast<score_t>((i % 13 + 1) * 0.083f);
        }

        std::vector<hist_t, Falcata::Common::AlignmentAllocator<hist_t, Falcata::kAlignedSize>> hist_buf;
        std::vector<hist_t> got(static_cast<size_t>(num_bin) * 2, -999.0);
        wrapper.ConstructHistograms<false, false, false, 0>(
            nullptr, n, grads.data(), hess.data(), &hist_buf, got.data());

        // Compute scalar reference using the exact same BlockInfo partition and ascending tid merge
        const double num_elem = ref_bin->num_element_per_row();
        int min_block = std::min<int>(
            static_cast<int>(0.3f * num_bin / (num_elem + Falcata::kZeroThreshold)) + 1, 1024);
        min_block = std::max<int>(min_block, 32);
        int n_blocks = 1;
        data_size_t block_size = n;
        Falcata::Threading::BlockInfo<data_size_t>(n_threads, n, min_block, &n_blocks, &block_size);

        std::vector<hist_t> ref(static_cast<size_t>(num_bin) * 2, 0.0);
        for (int b = 0; b < n_blocks; ++b) {
          const data_size_t s = b * block_size;
          const data_size_t e = std::min<data_size_t>(s + block_size, n);
          std::vector<hist_t> local(static_cast<size_t>(num_bin) * 2, 0.0);
          for (data_size_t i = s; i < e; ++i) {
            for (uint32_t bin_val : rows[i]) {
              local[static_cast<size_t>(bin_val) * 2] += grads[i];
              local[static_cast<size_t>(bin_val) * 2 + 1] += hess[i];
            }
          }
          if (b == 0) {
            ref = local;
          } else {
            for (size_t k = 0; k < ref.size(); ++k) {
              ref[k] += local[k];
            }
          }
        }
        ASSERT_EQ(std::memcmp(got.data(), ref.data(), got.size() * sizeof(hist_t)), 0)
            << "n_threads=" << n_threads << " num_bin=" << num_bin << " n=" << n;
      }
    }
  }
}

TEST(MultiValBinWrapperHist, QuantizedSingleAndMultiBlockMatchesScalarReference) {
  const int prev_threads = OMP_NUM_THREADS();
  struct ThreadGuard {
    int prev;
    ~ThreadGuard() { OMP_SET_NUM_THREADS(prev); }
  } guard{prev_threads};

  // n=16 with num_grad_quant_bins=4 triggers inner_hist_bits==8 (16*4=64 < 256)
  // and n_data_block_==1; n=100 with 4 threads yields 4 blocks of 32
  // (32*4=128 < 256 -> n_data_block_>1 with inner_hist_bits==8); n=2000 triggers
  // n_data_block_>1 with inner_hist_bits==16.
  for (const int n_threads : {1, 4}) {
    OMP_SET_NUM_THREADS(n_threads);
    const int num_bin = 128;
    for (const data_size_t n : {16, 100, 2000}) {
      MultiValBin* raw_bin = MultiValBin::CreateMultiValSparseBin(n, num_bin, 4.0);
      std::vector<std::vector<uint32_t>> rows(n);
      for (data_size_t i = 0; i < n; ++i) {
        const int len = 1 + static_cast<int>(i % 5);
        for (int k = 0; k < len; ++k) {
          rows[i].push_back(static_cast<uint32_t>(((i * 17 + k * 7) % (num_bin - 1)) + 1));
        }
        std::sort(rows[i].begin(), rows[i].end());
        rows[i].erase(std::unique(rows[i].begin(), rows[i].end()), rows[i].end());
        raw_bin->PushOneRow(0, i, rows[i]);
      }
      raw_bin->FinishLoad();

      std::vector<int16_t> packed(n);
      for (data_size_t i = 0; i < n; ++i) {
        // High byte: signed quantized gradient; low byte: unsigned quantized hessian (< num_grad_quant_bins).
        const int8_t g = static_cast<int8_t>((i * 13) % 7 - 3);
        const uint8_t h = static_cast<uint8_t>(1 + (i % 3));
        packed[i] = static_cast<int16_t>(
            (static_cast<uint16_t>(static_cast<uint8_t>(g)) << 8) | h);
      }
      const score_t* packed_ptr = reinterpret_cast<const score_t*>(packed.data());

      // Exact scalar reference for 16-bit and 32-bit packed histograms
      std::vector<int32_t> ref16(num_bin, 0);
      std::vector<int64_t> ref32(num_bin, 0);
      for (data_size_t i = 0; i < n; ++i) {
        const int32_t p16 =
            (static_cast<int32_t>(static_cast<int8_t>(packed[i] >> 8)) * (int32_t{1} << 16)) |
            static_cast<int32_t>(packed[i] & 0xff);
        const int64_t p32 =
            (static_cast<int64_t>(static_cast<int8_t>(packed[i] >> 8)) * (int64_t{1} << 32)) |
            static_cast<int64_t>(packed[i] & 0xff);
        for (uint32_t b : rows[i]) {
          ref16[b] += p16;
          ref32[b] += p32;
        }
      }

      Falcata::MultiValBinWrapper wrapper(raw_bin, n, {}, /*num_grad_quant_bins=*/4);
      std::vector<std::unique_ptr<Falcata::FeatureGroup>> empty_groups;
      wrapper.InitTrain({}, empty_groups, {}, nullptr, 0);

      std::vector<hist_t, Falcata::Common::AlignmentAllocator<hist_t, Falcata::kAlignedSize>> hist_buf;
      std::vector<hist_t> got16(num_bin, 0.0);
      wrapper.ConstructHistograms<false, false, true, 16>(
          nullptr, n, packed_ptr, nullptr, &hist_buf, got16.data());
      const int32_t* g16 = reinterpret_cast<const int32_t*>(got16.data());
      ASSERT_EQ(std::vector<int32_t>(g16, g16 + num_bin), ref16)
          << "quant16 n_threads=" << n_threads << " n=" << n;

      std::vector<hist_t> got32(num_bin, 0.0);
      wrapper.ConstructHistograms<false, false, true, 32>(
          nullptr, n, packed_ptr, nullptr, &hist_buf, got32.data());
      const int64_t* g32 = reinterpret_cast<const int64_t*>(got32.data());
      ASSERT_EQ(std::vector<int64_t>(g32, g32 + num_bin), ref32)
          << "quant32 n_threads=" << n_threads << " n=" << n;
    }
  }
}

TEST(MultiValBinWrapperHist, OddUnalignedDenseAndSparseMatchScalar) {
  struct ThreadGuard {
    int prev;
    ~ThreadGuard() { OMP_SET_NUM_THREADS(prev); }
  } guard{OMP_NUM_THREADS()};
  constexpr int n = 4099;
  // Oversized teams leave LLVM libomp thread descriptors live at exit on small CI runners.
  const int max_team = std::clamp(guard.prev, 1, 14);
  for (int threads : {1, max_team}) {
    OMP_SET_NUM_THREADS(threads);
    for (int width : {3, 5, 7, 9, 15}) {
      for (bool sparse : {false, true}) {
        const int bins = width * 8;
        std::vector<uint32_t> offsets;
        for (int j = 0; j <= width; ++j) {
          offsets.push_back(j * 8);
        }
        auto* bin = sparse ? MultiValBin::CreateMultiValSparseBin(n, bins, width)
                           : MultiValBin::CreateMultiValDenseBin(n, bins, width, offsets);
        std::vector<score_t> grad(n + 1), hess(n + 1);
        std::vector<hist_t> expected(2 * bins, 0), subset(2 * bins, 0);
        std::vector<data_size_t> indices;
        std::vector<score_t> ordered_grad(1), ordered_hess(1);
        for (int i = 0; i < n; ++i) {
          // Dyadic values make the scalar reference independent of the parallel reduction order.
          grad[i + 1] = static_cast<score_t>((i % 17 - 8) * 0.125);
          hess[i + 1] = static_cast<score_t>((i % 13 + 1) * 0.25);
          if (i % 2 == 1) {
            indices.push_back(i);
            ordered_grad.push_back(grad[i + 1]);
            ordered_hess.push_back(hess[i + 1]);
          }
          std::vector<uint32_t> row;
          for (int j = 0; j < width; ++j) {
            if (sparse && (i + j) % 7 == 0) {
              continue;
            }
            const uint32_t value = 1 + (i * 31 + j * 13) % 7;
            const uint32_t global = offsets[j] + value;
            row.push_back(sparse ? global : value);
            if (i % 2 == 1) {
              subset[2 * global] += grad[i + 1];
              subset[2 * global + 1] += hess[i + 1];
            }
            expected[2 * global] += grad[i + 1];
            expected[2 * global + 1] += hess[i + 1];
          }
          bin->PushOneRow(0, i, row);
        }
        bin->FinishLoad();
        Falcata::MultiValBinWrapper wrapper(bin, n, {}, 16);
        std::vector<std::unique_ptr<Falcata::FeatureGroup>> groups;
        wrapper.InitTrain({}, groups, {}, nullptr, 0);
        std::vector<hist_t, Falcata::Common::AlignmentAllocator<hist_t, Falcata::kAlignedSize>> buffer;
        std::vector<hist_t> actual(2 * bins);
        wrapper.ConstructHistograms<false, false, false, 0>(
            nullptr, n, grad.data() + 1, hess.data() + 1, &buffer, actual.data());
        EXPECT_EQ(actual, expected) << threads << " threads, width=" << width << ", sparse=" << sparse;
        const auto count = static_cast<data_size_t>(indices.size());
        wrapper.ConstructHistograms<true, false, false, 0>(
            indices.data(), count, grad.data() + 1, hess.data() + 1, &buffer, actual.data());
        EXPECT_EQ(actual, subset);
        wrapper.ConstructHistograms<true, true, false, 0>(
            indices.data(), count, ordered_grad.data() + 1, ordered_hess.data() + 1, &buffer, actual.data());
        EXPECT_EQ(actual, subset);
      }
    }
  }
}
