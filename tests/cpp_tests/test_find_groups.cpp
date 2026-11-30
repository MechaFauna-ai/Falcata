/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <Falcata/bin.h>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <utility>
#include <vector>

namespace Falcata {
// Exclusive feature bundling's group search, defined in src/io/dataset.cpp.
std::vector<std::vector<int>> FindGroups(const std::vector<std::unique_ptr<BinMapper>>& bin_mappers,
                                         const std::vector<int>& find_order, int** sample_indices,
                                         const int* num_per_col, int num_sample_col, data_size_t total_sample_cnt,
                                         data_size_t num_data, bool is_use_gpu, bool is_sparse,
                                         std::vector<int8_t>* multi_val_group);
// The same search on the sets as FastFeatureBundling holds them: bitmaps, and arrays for the columns with fewer than
// min_bitmap_count rows.
std::vector<std::vector<int>> FindGroupsOnRowSetBitmaps(const std::vector<std::unique_ptr<BinMapper>>& bin_mappers,
                                                        const std::vector<int>& find_order, int** sample_indices,
                                                        const int* num_per_col, int num_sample_col,
                                                        data_size_t total_sample_cnt, data_size_t num_data,
                                                        bool is_use_gpu, bool is_sparse,
                                                        std::vector<int8_t>* multi_val_group, size_t min_bitmap_count);
bool EFBNoBundlingPossible(const std::vector<uint64_t>& bitmaps,
                           const std::vector<data_size_t>& cnt,
                           data_size_t total_sample_cnt, bool is_sparse);
bool EFBNoBundlingPossibleByCounts(
    const std::vector<std::unique_ptr<BinMapper>>& bin_mappers,
    const EFBSampleView& sample, data_size_t total_sample_cnt,
    const std::vector<int>& used_features, bool is_sparse);
bool BuildEffectiveRowSets(
    const std::vector<std::unique_ptr<BinMapper>>& bin_mappers,
    const EFBSampleView& sample, data_size_t total_sample_cnt,
    const std::vector<int>& used_features, std::vector<uint64_t>* bitmaps_out,
    std::vector<data_size_t>* cnt_out);
}  // namespace Falcata

using Falcata::BinMapper;
using Falcata::data_size_t;

namespace {

std::unique_ptr<BinMapper> MakeBinMapper(std::vector<double> values, data_size_t total) {
  std::unique_ptr<BinMapper> mapper(new BinMapper());
  mapper->FindBin(values.data(), static_cast<int>(values.size()), static_cast<size_t>(total), 255, 1, 1, false,
                  Falcata::BinType::NumericalBin, true, false, {});
  return mapper;
}

}  // namespace

// With device bundling (is_use_gpu) FindGroups keeps every group within 256
// bins. FeatureGroup sizes a group as 1 + sum(num_bin - (most_freq_bin == 0)),
// and so do FindGroups' candidate check and new-group count, but its merge
// update used default_bin instead of most_freq_bin. For features whose zero
// bin is 0 while their most frequent bin is not, every merge undercounted the
// group by one bin, so enough of them overfilled a group past 256.
TEST(FindGroups, DeviceBundlesStayWithin256Bins) {
  const data_size_t total = 20000;
  const int num_mostly_five = 80;
  const int rows_per_feature = 20;

  std::vector<std::unique_ptr<BinMapper>> mappers;
  std::vector<std::vector<int>> indices;

  // feature 0: sparse, 15 distinct nonzero values on rows [0, 200); most frequent bin is the zero bin
  {
    std::vector<double> values;
    std::vector<int> rows;
    for (int i = 0; i < 200; ++i) {
      values.push_back(1.0 + i % 15);
      rows.push_back(i);
    }
    mappers.push_back(MakeBinMapper(values, total));
    indices.push_back(rows);
  }
  // features 1..80: 5.0 everywhere except 20 own rows holding 1, 2 or 3, so the
  // zero (default) bin is bin 0 but the most frequent bin is 5.0's; the rows
  // FindGroups sees for them are the ones off the most frequent bin
  for (int k = 0; k < num_mostly_five; ++k) {
    std::vector<double> values(total, 5.0);
    std::vector<int> rows;
    const int first = 200 + k * rows_per_feature;
    for (int r = 0; r < rows_per_feature; ++r) {
      values[first + r] = 1.0 + r % 3;
      rows.push_back(first + r);
    }
    mappers.push_back(MakeBinMapper(values, total));
    indices.push_back(rows);
  }
  ASSERT_EQ(mappers[0]->GetMostFreqBin(), 0u);
  for (int f = 1; f <= num_mostly_five; ++f) {
    ASSERT_EQ(mappers[f]->GetDefaultBin(), 0u) << f;
    ASSERT_NE(mappers[f]->GetMostFreqBin(), 0u) << f;
  }

  const int num_col = static_cast<int>(mappers.size());
  std::vector<int*> index_ptrs;
  std::vector<int> num_per_col;
  std::vector<int> order;
  for (int f = 0; f < num_col; ++f) {
    index_ptrs.push_back(indices[f].data());
    num_per_col.push_back(static_cast<int>(indices[f].size()));
    order.push_back(f);
  }
  std::vector<int8_t> multi_val;
  const auto groups = Falcata::FindGroups(mappers, order, index_ptrs.data(), num_per_col.data(), num_col, total, total,
                                          true, false, &multi_val);

  size_t max_group_size = 0;
  for (const auto& group : groups) {
    int group_bins = 1;
    for (int f : group) {
      group_bins += mappers[f]->num_bin() - (mappers[f]->GetMostFreqBin() == 0 ? 1 : 0);
    }
    EXPECT_LE(group_bins, 256) << "a device bundle of " << group.size() << " features";
    max_group_size = std::max(max_group_size, group.size());
  }
  EXPECT_GT(max_group_size, 1u);  // the features do bundle
}

// FastFeatureBundling holds a column's row set as a bitmap, or as an array when it has fewer rows than the bitmap has
// words; the group search counts and marks either kind. Bitmaps only, arrays only, the mixed rule and the array
// interface must find the same groups, on columns from a few rows to most rows (some bundle, some conflict, some
// end in multi-value groups), for every device / sparsity setting.
TEST(FindGroups, BitmapAndArrayRowSetsGiveTheSameGroups) {
  const data_size_t total = 6000;  // 94 bitmap words
  const size_t words = (static_cast<size_t>(total) + 63) / 64;
  std::mt19937 gen(7);
  std::vector<std::unique_ptr<BinMapper>> mappers;
  std::vector<std::vector<int>> indices;
  const int counts[] = {3, 20, 60, 93, 94, 95, 150, 400, 1200, 3000, 5500};
  for (int f = 0; f < 120; ++f) {
    int n = counts[f % 11];
    std::vector<int> rows(total);
    for (int r = 0; r < total; ++r) {
      rows[r] = r;
    }
    if (f % 5 == 0) {
      // disjoint-ish blocks: these bundle
      std::rotate(rows.begin(), rows.begin() + (f * 97) % total, rows.end());
    } else if (f % 5 == 1) {
      // rows in the last 100 only (the partial last bitmap word and the one before): their conflicts decide
      n = std::min(n, 12);
      std::shuffle(rows.end() - 100, rows.end(), gen);
      std::rotate(rows.begin(), rows.end() - 100, rows.end());
    } else {
      std::shuffle(rows.begin(), rows.end(), gen);
    }
    rows.resize(n);
    std::sort(rows.begin(), rows.end());
    std::vector<double> values;
    for (int i = 0; i < n; ++i) {
      values.push_back(1.0 + (i + f) % 7);
    }
    mappers.push_back(MakeBinMapper(values, total));
    indices.push_back(rows);
  }
  const int num_col = static_cast<int>(mappers.size());
  std::vector<int*> index_ptrs;
  std::vector<int> num_per_col;
  std::vector<int> order;
  for (int f = 0; f < num_col; ++f) {
    index_ptrs.push_back(indices[f].data());
    num_per_col.push_back(static_cast<int>(indices[f].size()));
    order.push_back(f);
  }
  std::shuffle(order.begin(), order.end(), gen);
  bool bundled = false;
  for (int setting = 0; setting < 4; ++setting) {
    const bool is_use_gpu = setting & 1;
    const bool is_sparse = setting & 2;
    std::vector<int8_t> mv_ref;
    const auto ref = Falcata::FindGroups(mappers, order, index_ptrs.data(), num_per_col.data(), num_col, total, total,
                                         is_use_gpu, is_sparse, &mv_ref);
    for (size_t min_bitmap_count : {static_cast<size_t>(0), words, static_cast<size_t>(total) + 1}) {
      std::vector<int8_t> mv;
      const auto groups = Falcata::FindGroupsOnRowSetBitmaps(mappers, order, index_ptrs.data(), num_per_col.data(),
                                                             num_col, total, total, is_use_gpu, is_sparse, &mv,
                                                             min_bitmap_count);
      EXPECT_EQ(groups, ref) << "setting " << setting << ", min_bitmap_count " << min_bitmap_count;
      EXPECT_EQ(mv, mv_ref) << "setting " << setting << ", min_bitmap_count " << min_bitmap_count;
    }
    for (const auto& group : ref) {
      bundled = bundled || group.size() > 1;
    }
  }
  EXPECT_TRUE(bundled);  // the search does merge columns, so the conflict counts matter
}

// Two columns off their most frequent bin on one common sampled row must not share a single-value group: that row
// would keep the bin of only one of them, and the other's splits would route it wrongly. LightGBM tolerated
// total_sample_cnt / 10000 such rows per group (here 2); bundles are now exact. On the CPU second round (is_sparse)
// the pair may still share a group, but only a multi-value one, which keeps both bins.
TEST(FindGroups, ColumnsThatShareARowDoNotShareASingleValueGroup) {
  const data_size_t total = 20000;
  std::vector<std::unique_ptr<BinMapper>> mappers;
  std::vector<std::vector<int>> indices;
  // column 0: rows [0, 400); column 1: rows [399, 799) (row 399 in common); column 2: rows [1000, 1400) (exclusive)
  for (int first : {0, 399, 1000}) {
    std::vector<double> values(400, 1.0);
    std::vector<int> rows;
    for (int r = 0; r < 400; ++r) {
      rows.push_back(first + r);
    }
    mappers.push_back(MakeBinMapper(values, total));
    indices.push_back(rows);
  }
  std::vector<int*> index_ptrs;
  std::vector<int> num_per_col, order;
  for (int f = 0; f < 3; ++f) {
    index_ptrs.push_back(indices[f].data());
    num_per_col.push_back(static_cast<int>(indices[f].size()));
    order.push_back(f);
  }
  for (int setting = 0; setting < 4; ++setting) {
    const bool is_use_gpu = setting & 1;
    const bool is_sparse = setting & 2;
    std::vector<int8_t> multi_val;
    const auto groups = Falcata::FindGroups(mappers, order, index_ptrs.data(), num_per_col.data(), 3, total, total,
                                            is_use_gpu, is_sparse, &multi_val);
    ASSERT_EQ(groups.size(), multi_val.size());
    bool bundled = false;
    for (size_t g = 0; g < groups.size(); ++g) {
      const bool has0 = std::count(groups[g].begin(), groups[g].end(), 0) > 0;
      const bool has1 = std::count(groups[g].begin(), groups[g].end(), 1) > 0;
      EXPECT_FALSE(has0 && has1 && !multi_val[g]) << "setting " << setting;
      bundled = bundled || groups[g].size() > 1;
    }
    EXPECT_TRUE(bundled) << "setting " << setting;  // the exclusive column still bundles
  }
}

// FindBin sorts a copy: bundling pairs the sampled values with their row ids afterwards (the most-frequent-bin masks
// of FixSampleIndices), which an in-place sort scrambles.
TEST(FindBin, LeavesTheSampledValuesInPlace) {
  std::vector<double> values;
  for (int i = 0; i < 3000; ++i) {
    values.push_back(i % 7 == 0 ? std::nan("") : 0.5 + (i * 7919) % 13);
  }
  const std::vector<double> before = values;
  BinMapper mapper;
  mapper.FindBin(values.data(), static_cast<int>(values.size()), values.size() + 500, 255, 1, 1, false,
                 Falcata::BinType::NumericalBin, true, false, {});
  ASSERT_EQ(values.size(), before.size());
  for (size_t i = 0; i < values.size(); ++i) {
    if (std::isnan(before[i])) {
      EXPECT_TRUE(std::isnan(values[i])) << i;
    } else {
      EXPECT_EQ(values[i], before[i]) << i;
    }
  }
}

TEST(EFBNoBundlingPossible, SortedGate1AndEarlyExit) {
  const data_size_t S = 256;
  const size_t W = (static_cast<size_t>(S) + 63) / 64;
  auto make_bm = [&](const std::vector<std::vector<int>>& cols,
                     std::vector<data_size_t>* cnt_out) {
    std::vector<uint64_t> bm(cols.size() * W, 0);
    cnt_out->resize(cols.size());
    for (size_t f = 0; f < cols.size(); ++f) {
      (*cnt_out)[f] = static_cast<data_size_t>(cols[f].size());
      for (int r : cols[f]) {
        bm[f * W + (r >> 6)] |= 1ULL << (r & 63);
      }
    }
    return bm;
  };
  auto range_vec = [](int lo, int hi) {
    std::vector<int> v;
    for (int i = lo; i < hi; ++i) v.push_back(i);
    return v;
  };

  // 1. All features > 50% dense -> Gate 1 blocks every pair
  {
    std::vector<data_size_t> cnt;
    auto bm = make_bm({range_vec(0, 200), range_vec(50, 250), range_vec(0, 150)}, &cnt);
    EXPECT_TRUE(Falcata::EFBNoBundlingPossible(bm, cnt, S, false));
    EXPECT_TRUE(Falcata::EFBNoBundlingPossible(bm, cnt, S, true));
  }
  // 2. Sparse pair passes Gate 1 but collides at row 0 -> early exit returns true
  {
    std::vector<data_size_t> cnt;
    auto bm = make_bm({range_vec(0, 200), {0, 10, 20, 30}, {0, 40, 50, 60}}, &cnt);
    EXPECT_TRUE(Falcata::EFBNoBundlingPossible(bm, cnt, S, false));
    // Under is_sparse, dense_rate < 0.4 rejects certificate
    EXPECT_FALSE(Falcata::EFBNoBundlingPossible(bm, cnt, S, true));
  }
  // 3. Disjoint sparse pair (no conflict) -> certificate must be false
  {
    std::vector<data_size_t> cnt;
    auto bm = make_bm({range_vec(0, 200), {0, 10, 20, 30}, {1, 40, 50, 60}}, &cnt);
    EXPECT_FALSE(Falcata::EFBNoBundlingPossible(bm, cnt, S, false));
  }
  // 4. Single/empty feature
  {
    std::vector<data_size_t> cnt = {5};
    std::vector<uint64_t> bm(W, 1ULL);
    EXPECT_TRUE(Falcata::EFBNoBundlingPossible(bm, cnt, S, false));
    EXPECT_TRUE(Falcata::EFBNoBundlingPossible({}, {}, S, false));
  }
  // 5. Randomized multi-word differential against naive O(F^2 * W) reference
  {
    std::mt19937 rng(2026);
    const data_size_t bigS = 500;
    const size_t bigW = (static_cast<size_t>(bigS) + 63) / 64;
    for (int trial = 0; trial < 30; ++trial) {
      const int F = 40;
      std::vector<uint64_t> bm(static_cast<size_t>(F) * bigW, 0);
      std::vector<data_size_t> cnt(F, 0);
      for (int f = 0; f < F; ++f) {
        const double p = (f < 25) ? 0.65 : (0.04 + 0.02 * (trial % 6));
        for (int r = 0; r < bigS; ++r) {
          if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < p) {
            bm[static_cast<size_t>(f) * bigW + (r >> 6)] |= 1ULL << (r & 63);
            ++cnt[f];
          }
        }
      }
      for (bool is_sparse : {false, true}) {
        bool ref = true;
        if (is_sparse) {
          for (int f = 0; f < F; ++f) {
            if (static_cast<double>(cnt[f]) / bigS < 0.4) {
              ref = false;
              break;
            }
          }
        }
        for (int i = 0; i < F && ref; ++i) {
          for (int j = i + 1; j < F && ref; ++j) {
            if (static_cast<int64_t>(cnt[i]) + cnt[j] > bigS) continue;
            int64_t conflict = 0;
            for (size_t w = 0; w < bigW; ++w) {
              uint64_t ov = bm[static_cast<size_t>(i) * bigW + w] &
                            bm[static_cast<size_t>(j) * bigW + w];
              while (ov != 0) {
                ov &= (ov - 1);
                ++conflict;
              }
            }
            if (conflict == 0) {
              ref = false;
            }
          }
        }
        EXPECT_EQ(Falcata::EFBNoBundlingPossible(bm, cnt, bigS, is_sparse), ref)
            << "trial=" << trial << " is_sparse=" << is_sparse;
      }
    }
  }
}

// Verify EFBNoBundlingPossibleByCounts across default-bin, non-default
// MostFreqMask (with partial tail word), c == 0 fallback, is_sparse 0.4 gate,
// and filtered feature (fidx >= num_sample_col) bailout.
TEST(EFBNoBundlingPossible, CountGateMatchesBitmapCertificate) {
  class SimpleView : public Falcata::EFBSampleView {
   public:
    SimpleView(const std::vector<std::vector<int>>& idx,
               const std::vector<std::vector<double>>& vals)
        : idx_(idx), vals_(vals) {
      for (const auto& v : idx) counts_.push_back(static_cast<int>(v.size()));
    }
    int num_sample_col() const override { return static_cast<int>(idx_.size()); }
    const int* num_per_col() const override { return counts_.data(); }
    const int* Indices(int fidx, std::vector<int>*) const override {
      return idx_[fidx].data();
    }
    const uint64_t* MostFreqMask(int fidx, const BinMapper& mapper,
                                 std::vector<uint64_t>* buf) const override {
      const int n = counts_[fidx];
      buf->assign((static_cast<size_t>(n) + 63) / 64, 0);
      const uint32_t mfb = mapper.GetMostFreqBin();
      for (int j = 0; j < n; ++j) {
        if (mapper.ValueToBin(vals_[fidx][j]) == mfb) {
          (*buf)[j >> 6] |= 1ULL << (j & 63);
        }
      }
      return buf->data();
    }

   private:
    const std::vector<std::vector<int>>& idx_;
    const std::vector<std::vector<double>>& vals_;
    std::vector<int> counts_;
  };

  const data_size_t S = 200;  // 200 % 64 != 0 exercises partial tail word
  std::vector<std::unique_ptr<BinMapper>> mappers;
  std::vector<std::vector<int>> idxs;
  std::vector<std::vector<double>> vals;

  // Feature 0 & 1: dense continuous (default_bin == most_freq_bin, cnt = 190, 180)
  for (int f = 0; f < 2; ++f) {
    const int n = (f == 0) ? 190 : 180;
    std::vector<int> ix(n);
    std::vector<double> vl(n);
    for (int i = 0; i < n; ++i) {
      ix[i] = i;
      vl[i] = 1.0 + (i % 20);
    }
    mappers.push_back(MakeBinMapper(vl, S));
    idxs.push_back(std::move(ix));
    vals.push_back(std::move(vl));
  }
  // Feature 2: 90% constant 5.0 (most_freq_bin != default_bin, c = 20; 20 + 180 == 200 <= S)
  {
    std::vector<int> ix(S);
    std::vector<double> vl(S, 5.0);
    for (int i = 0; i < S; ++i) ix[i] = i;
    for (int i = 0; i < 20; ++i) vl[i] = 1.0 + (i % 4);
    mappers.push_back(MakeBinMapper(vl, S));
    ASSERT_NE(mappers.back()->GetDefaultBin(), mappers.back()->GetMostFreqBin());
    idxs.push_back(std::move(ix));
    vals.push_back(std::move(vl));
  }
  // Feature 3: 85% constant 5.0 (most_freq_bin != default_bin, c = 30; 30 + 190 = 220 > S)
  {
    std::vector<int> ix(S);
    std::vector<double> vl(S, 5.0);
    for (int i = 0; i < S; ++i) ix[i] = i;
    for (int i = 0; i < 30; ++i) vl[i] = 1.0 + (i % 4);
    mappers.push_back(MakeBinMapper(vl, S));
    ASSERT_NE(mappers.back()->GetDefaultBin(), mappers.back()->GetMostFreqBin());
    idxs.push_back(std::move(ix));
    vals.push_back(std::move(vl));
  }

  SimpleView view(idxs, vals);
  auto check_implies = [&](const std::vector<int>& used, bool is_sparse, bool expected_by_counts) {
    const bool by_cnt = Falcata::EFBNoBundlingPossibleByCounts(mappers, view, S, used, is_sparse);
    EXPECT_EQ(by_cnt, expected_by_counts);
    if (by_cnt) {
      std::vector<uint64_t> bm;
      std::vector<data_size_t> cnt;
      if (Falcata::BuildEffectiveRowSets(mappers, view, S, used, &bm, &cnt)) {
        EXPECT_TRUE(Falcata::EFBNoBundlingPossible(bm, cnt, S, is_sparse));
      }
    }
  };
  // {0, 1}: 190 + 180 = 370 > 200 -> true for both is_sparse=false/true
  check_implies({0, 1}, false, true);
  check_implies({0, 1}, true, true);
  // {0, 3}: 190 + 30 = 220 > 200 -> true for is_sparse=false, false for is_sparse=true (30/200 < 0.4)
  check_implies({0, 3}, false, true);
  check_implies({0, 3}, true, false);
  // {1, 2}: 180 + 20 = 200 <= 200 -> false
  check_implies({1, 2}, false, false);
  // {2, 3}: two non-default features (20 + 30 = 50 <= 200) -> false (exercises parallel non-default path)
  check_implies({2, 3}, false, false);
  // Filtered feature (fidx >= num_sample_col) -> false
  EXPECT_FALSE(Falcata::EFBNoBundlingPossibleByCounts(mappers, view, S, {0, 4}, false));
}
