/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <Falcata/dataset.h>
#include <Falcata/falcata_plan.h>

#include <Falcata/feature_group.h>
#include <Falcata/cuda/vector_cudahost.h>
#include <Falcata/utils/array_args.h>
#include <Falcata/utils/openmp_wrapper.h>
#include <Falcata/utils/threading.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Falcata {

const int Dataset::kSerializedReferenceVersionLength = 2;
const char* Dataset::serialized_reference_version = "v1";

// DELIBERATE: these two magic tokens keep the historical LightGBM spelling
// even though the project is now Falcata. They are the on-disk format markers
// of .dataset binaries -- renaming them makes every previously written binary
// dataset unreadable (and ours unreadable by stock LightGBM), for zero
// user-visible benefit: nobody sees these strings without hexdumping a file.
// Binary-dataset interchange with stock LightGBM is a feature we intend to
// keep. Rename them ONLY together with a deliberate format-version bump, at
// which point existing caches must be regenerated anyway.
// See docs/design/format-compatibility.md.
const char* Dataset::binary_file_token = "______LightGBM_Binary_File_Token______\n";
const char* Dataset::binary_serialized_reference_token = "______LightGBM_Binary_Serialized_Token______\n";

Dataset::Dataset() {
  data_filename_ = "noname";
  num_data_ = 0;
  is_finish_load_ = false;
  wait_for_manual_finish_ = false;
  has_raw_ = false;
  has_raw_double_ = false;
}

Dataset::Dataset(data_size_t num_data) {
  CHECK_GT(num_data, 0);
  data_filename_ = "noname";
  num_data_ = num_data;
  metadata_.Init(num_data_, NO_SPECIFIC, NO_SPECIFIC);
  is_finish_load_ = false;
  wait_for_manual_finish_ = false;
  group_bin_boundaries_.push_back(0);
  has_raw_ = false;
  has_raw_double_ = false;
}

Dataset::~Dataset() {}

std::vector<std::vector<int>> OneFeaturePerGroup(const std::vector<int>& used_features) {
  std::vector<std::vector<int>> features_in_group;
  features_in_group.resize(used_features.size());
  for (size_t i = 0; i < used_features.size(); ++i) {
    features_in_group[i].emplace_back(used_features[i]);
  }
  return features_in_group;
}

// Sampled rows on which two features of one single-value group may both be off
// their most frequent bin. Such a row keeps the bin of only one of them (the
// last pushed), so every other feature of the group is read at its most
// frequent bin there and the row goes to the wrong side of that feature's
// splits: training counts it in one leaf, prediction routes it to another.
// LightGBM tolerated total_sample_cnt / 10000 such rows per group; bundles are
// exact here: a feature joins a single-value group only if it conflicts with
// none of the group's sampled rows (on the CPU, the second round turns a group
// with any conflict into a multi-value group, which keeps every feature's bin).
constexpr data_size_t kEFBMaxConflictCnt = 0;

inline bool MaskBit(const uint64_t* mask, int j) {
  return ((mask[j >> 6] >> (j & 63)) & 1ULL) != 0;
}

// most_freq_mask: bit j set iff sample entry j bins to the most frequent bin
// (EFBSampleView::MostFreqMask); only read when default bin != most freq bin
std::vector<int> FixSampleIndices(const BinMapper* bin_mapper,
                                  int num_total_samples, int num_indices,
                                  const int* sample_indices,
                                  const uint64_t* most_freq_mask) {
  std::vector<int> ret;
  if (bin_mapper->GetDefaultBin() == bin_mapper->GetMostFreqBin()) {
    return ret;
  }
  int i = 0, j = 0;
  while (i < num_total_samples) {
    if (j < num_indices && sample_indices[j] < i) {
      ++j;
    } else if (j < num_indices && sample_indices[j] == i) {
      if (!MaskBit(most_freq_mask, j)) {
        ret.push_back(i);
      }
      ++i;
    } else {
      ret.push_back(i++);
    }
  }
  return ret;
}

// The classic view: per-column arrays of sampled values and row ids, as the
// samplers produce them; values[j] is the value of row indices[j]
// (BinMapper::FindBin leaves the arrays as they are).
class ArraysEFBSampleView : public EFBSampleView {
 public:
  ArraysEFBSampleView(int** sample_indices, double** sample_values,
                      const int* num_per_col, int num_sample_col)
      : sample_indices_(sample_indices), sample_values_(sample_values),
        num_per_col_(num_per_col), num_sample_col_(num_sample_col) {}
  int num_sample_col() const override { return num_sample_col_; }
  const int* num_per_col() const override { return num_per_col_; }
  const int* Indices(int fidx, std::vector<int>*) const override {
    return sample_indices_[fidx];
  }
  const uint64_t* MostFreqMask(int fidx, const BinMapper& mapper,
                               std::vector<uint64_t>* buf) const override {
    const int n = num_per_col_[fidx];
    buf->assign((static_cast<size_t>(n) + 63) / 64, 0);
    const uint32_t most_freq_bin = mapper.GetMostFreqBin();
    const double* values = sample_values_[fidx];
    for (int j = 0; j < n; ++j) {
      if (mapper.ValueToBin(values[j]) == most_freq_bin) {
        (*buf)[j >> 6] |= (1ULL << (j & 63));
      }
    }
    return buf->data();
  }

 private:
  int** sample_indices_;
  double** sample_values_;
  const int* num_per_col_;
  int num_sample_col_;
};

inline int PopCount64(uint64_t v) {
#if defined(_MSC_VER)
  v = v - ((v >> 1) & 0x5555555555555555ULL);
  v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
  v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
  return static_cast<int>((v * 0x0101010101010101ULL) >> 56);
#else
  return __builtin_popcountll(v);
#endif
}

// index of the lowest set bit; v != 0
inline int CountTrailingZeros64(uint64_t v) {
#if defined(_MSC_VER)
  return PopCount64((v & (0 - v)) - 1);
#else
  return __builtin_ctzll(v);
#endif
}

// The row-id sets the group search reads, per column: ascending sample row ids
// and their count. Each column's set is an array of row ids or one bitmap over
// the sample rows (an eighth of a byte per sampled cell). A group's conflict
// marks are a bitmap over the sample rows too, so a bitmap set is counted
// against them and marked in them a word at a time, and an array set one row
// at a time. A bitmap costs a pass over all words per (column, group) pair, an
// array one probe per row: a sparse column is cheaper as an array (see
// UseArraysForSparseSets).
struct EFBRowSets {
  int** arrays = nullptr;                 // [column] -> row ids; nullptr (or
                                          // a nullptr entry): the bitmap
  const uint64_t* bitmaps = nullptr;      // [position][words]
  const int* position = nullptr;          // [column] -> position in bitmaps
  size_t words = 0;
  const int* counts = nullptr;            // [column] -> number of row ids

  // Rows of column fidx already marked: -1 as soon as the count passes
  // max_cnt (max_cnt may be negative). The count only grows, so the word-wise
  // early exit gives the same result as the row-wise one: -1 iff the column
  // has a row and its total passes max_cnt, else the total.
  int ConflictCount(const std::vector<uint64_t>& mark, int fidx,
                    data_size_t max_cnt) const {
    const int n = counts[fidx];
    int ret = 0;
    if (n == 0) {
      return 0;
    }
    if (arrays != nullptr && arrays[fidx] != nullptr) {
      const int* indices = arrays[fidx];
      for (int i = 0; i < n; ++i) {
        if ((mark[indices[i] >> 6] >> (indices[i] & 63)) & 1ULL) {
          ++ret;
        }
        if (ret > max_cnt) {
          return -1;
        }
      }
      return ret;
    }
    const uint64_t* bm = bitmaps + static_cast<size_t>(position[fidx]) * words;
    for (size_t w = 0; w < words; ++w) {
      ret += PopCount64(mark[w] & bm[w]);
      if (ret > max_cnt) {
        return -1;
      }
    }
    return ret;
  }

  void MarkUsed(std::vector<uint64_t>* mark, int fidx) const {
    uint64_t* m = mark->data();
    if (counts[fidx] == 0) {
      return;
    }
    if (arrays != nullptr && arrays[fidx] != nullptr) {
      const int* indices = arrays[fidx];
      for (int i = 0; i < counts[fidx]; ++i) {
        m[indices[i] >> 6] |= 1ULL << (indices[i] & 63);
      }
      return;
    }
    const uint64_t* bm = bitmaps + static_cast<size_t>(position[fidx]) * words;
    for (size_t w = 0; w < words; ++w) {
      m[w] |= bm[w];
    }
  }
};

// Turns the bitmap sets of the sparse used features into row-id arrays: a set
// with fewer rows than its bitmap has words (min_bitmap_count = words: under
// one row per 64 sample rows) is counted and marked one row at a time, the
// others a word at a time. Where the default bin is the most frequent one the
// set is the sampled rows themselves (FixSampleIndices is a no-op), so with a
// sample view those are taken as they are, as master did; other sets (and all
// without a sample view) are read back from their bitmaps. With bitmaps only, a
// 200,000-row CSR matrix with 20 non-zeros per row spent about 2x (20,000
// columns) and 4x (80,000) master's single-thread construct time scanning
// near-empty bitmaps; with arrays only, dense sets were 8% slower than with
// bitmaps. An array never takes more memory than its bitmap.
void UseArraysForSparseSets(const std::vector<int>& used_features,
                            const uint64_t* bitmaps, const int* counts,
                            size_t words, size_t min_bitmap_count,
                            const std::vector<std::unique_ptr<BinMapper>>* bin_mappers,
                            const EFBSampleView* sample,
                            std::vector<std::vector<int>>* storage,
                            std::vector<int*>* arrays) {
  const int num_used = static_cast<int>(used_features.size());
  storage->assign(num_used, std::vector<int>());
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic, 64)
  for (int k = 0; k < num_used; ++k) {
    OMP_LOOP_EX_BEGIN();
    const int fidx = used_features[k];
    const size_t n = static_cast<size_t>(counts[fidx]);
    if (n == 0 || n >= min_bitmap_count) {
      continue;
    }
    std::vector<int>& rows = (*storage)[k];
    if (sample != nullptr) {
      const BinMapper* mapper = (*bin_mappers)[fidx].get();
      if (mapper->GetDefaultBin() == mapper->GetMostFreqBin()) {
        (*arrays)[fidx] = const_cast<int*>(sample->Indices(fidx, &rows));
        continue;
      }
    }
    rows.reserve(n);
    const uint64_t* bm = bitmaps + static_cast<size_t>(k) * words;
    for (size_t w = 0; w < words; ++w) {
      for (uint64_t v = bm[w]; v != 0; v &= v - 1) {
        rows.push_back(static_cast<int>(w * 64 + CountTrailingZeros64(v)));
      }
    }
    (*arrays)[fidx] = rows.data();
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

std::vector<std::vector<int>> FindGroups(
    const std::vector<std::unique_ptr<BinMapper>>& bin_mappers,
    const std::vector<int>& find_order, const EFBRowSets& row_sets,
    int num_sample_col, data_size_t total_sample_cnt,
    data_size_t num_data, bool is_use_gpu, bool is_sparse,
    std::vector<int8_t>* multi_val_group) {
  const int* num_per_col = row_sets.counts;
  const size_t mark_words = (static_cast<size_t>(total_sample_cnt) + 63) / 64;
  const int max_search_group = 100;
  const int max_bin_per_group = 256;
  const data_size_t single_val_max_conflict_cnt = kEFBMaxConflictCnt;
  multi_val_group->clear();

  Random rand(num_data);
  std::vector<std::vector<int>> features_in_group;
  std::vector<std::vector<uint64_t>> conflict_marks;
  std::vector<data_size_t> group_used_row_cnt;
  std::vector<data_size_t> group_total_data_cnt;
  std::vector<int> group_num_bin;

  // first round: fill the single val group
  for (auto fidx : find_order) {
    bool is_filtered_feature = fidx >= num_sample_col;
    const data_size_t cur_non_zero_cnt =
        is_filtered_feature ? 0 : num_per_col[fidx];
    std::vector<int> available_groups;
    for (int gid = 0; gid < static_cast<int>(features_in_group.size()); ++gid) {
      auto cur_num_bin = group_num_bin[gid] + bin_mappers[fidx]->num_bin() +
                         (bin_mappers[fidx]->GetMostFreqBin() == 0 ? -1 : 0);
      if (group_total_data_cnt[gid] + cur_non_zero_cnt <=
          total_sample_cnt + single_val_max_conflict_cnt) {
        if (!is_use_gpu || cur_num_bin <= max_bin_per_group) {
          available_groups.push_back(gid);
        }
      }
    }
    std::vector<int> search_groups;
    if (!available_groups.empty()) {
      int last = static_cast<int>(available_groups.size()) - 1;
      auto indices = rand.Sample(last, std::min(last, max_search_group - 1));
      // always push the last group
      search_groups.push_back(available_groups.back());
      for (auto idx : indices) {
        search_groups.push_back(available_groups[idx]);
      }
    }
    int best_gid = -1;
    int best_conflict_cnt = -1;
    for (auto gid : search_groups) {
      const data_size_t rest_max_cnt = single_val_max_conflict_cnt -
                                       group_total_data_cnt[gid] +
                                       group_used_row_cnt[gid];
      const data_size_t cnt =
          is_filtered_feature
              ? 0
              : row_sets.ConflictCount(conflict_marks[gid], fidx,
                                       rest_max_cnt);
      if (cnt >= 0 && cnt <= rest_max_cnt && cnt <= cur_non_zero_cnt / 2) {
        best_gid = gid;
        best_conflict_cnt = cnt;
        break;
      }
    }
    if (best_gid >= 0) {
      features_in_group[best_gid].push_back(fidx);
      group_total_data_cnt[best_gid] += cur_non_zero_cnt;
      group_used_row_cnt[best_gid] += cur_non_zero_cnt - best_conflict_cnt;
      if (!is_filtered_feature) {
        row_sets.MarkUsed(&conflict_marks[best_gid], fidx);
      }
      // same rule as the candidate count above and FeatureGroup itself: a
      // feature whose most-frequent bin is 0 shares the group's bin 0
      group_num_bin[best_gid] +=
          bin_mappers[fidx]->num_bin() +
          (bin_mappers[fidx]->GetMostFreqBin() == 0 ? -1 : 0);
    } else {
      features_in_group.emplace_back();
      features_in_group.back().push_back(fidx);
      conflict_marks.emplace_back(mark_words, 0);
      if (!is_filtered_feature) {
        row_sets.MarkUsed(&(conflict_marks.back()), fidx);
      }
      group_total_data_cnt.emplace_back(cur_non_zero_cnt);
      group_used_row_cnt.emplace_back(cur_non_zero_cnt);
      group_num_bin.push_back(
          1 + bin_mappers[fidx]->num_bin() +
          (bin_mappers[fidx]->GetMostFreqBin() == 0 ? -1 : 0));
    }
  }
  if (!is_sparse) {
    multi_val_group->resize(features_in_group.size(), false);
    return features_in_group;
  }
  std::vector<int> second_round_features;
  std::vector<std::vector<int>> features_in_group2;
  std::vector<std::vector<uint64_t>> conflict_marks2;

  const double dense_threshold = 0.4;
  for (int gid = 0; gid < static_cast<int>(features_in_group.size()); ++gid) {
    const double dense_rate =
        static_cast<double>(group_used_row_cnt[gid]) / total_sample_cnt;
    if (dense_rate >= dense_threshold) {
      features_in_group2.push_back(std::move(features_in_group[gid]));
      conflict_marks2.push_back(std::move(conflict_marks[gid]));
    } else {
      for (auto fidx : features_in_group[gid]) {
        second_round_features.push_back(fidx);
      }
    }
  }

  features_in_group = features_in_group2;
  conflict_marks = conflict_marks2;
  multi_val_group->resize(features_in_group.size(), false);
  if (!second_round_features.empty()) {
    features_in_group.emplace_back();
    conflict_marks.emplace_back(mark_words, 0);
    bool is_multi_val = is_use_gpu ? true : false;
    int conflict_cnt = 0;
    for (auto fidx : second_round_features) {
      features_in_group.back().push_back(fidx);
      if (!is_multi_val) {
        const int rest_max_cnt = single_val_max_conflict_cnt - conflict_cnt;
        const auto cnt =
            row_sets.ConflictCount(conflict_marks.back(), fidx, rest_max_cnt);
        conflict_cnt += cnt;
        if (cnt < 0 || conflict_cnt > single_val_max_conflict_cnt) {
          is_multi_val = true;
          continue;
        }
        row_sets.MarkUsed(&(conflict_marks.back()), fidx);
      }
    }
    multi_val_group->push_back(is_multi_val);
  }
  return features_in_group;
}

// The group search on per-column row-id arrays (the interface before the
// row sets could be bitmaps; tests/cpp_tests/test_find_groups.cpp calls it).
std::vector<std::vector<int>> FindGroups(
    const std::vector<std::unique_ptr<BinMapper>>& bin_mappers,
    const std::vector<int>& find_order, int** sample_indices,
    const int* num_per_col, int num_sample_col, data_size_t total_sample_cnt,
    data_size_t num_data, bool is_use_gpu, bool is_sparse,
    std::vector<int8_t>* multi_val_group) {
  EFBRowSets row_sets;
  row_sets.arrays = sample_indices;
  row_sets.counts = num_per_col;
  return FindGroups(bin_mappers, find_order, row_sets, num_sample_col,
                    total_sample_cnt, num_data, is_use_gpu, is_sparse,
                    multi_val_group);
}

// The same search with the sets held as FastFeatureBundling holds them: one
// bitmap per column of find_order, and as arrays (read back from the bitmaps)
// those with fewer than min_bitmap_count rows. 0: bitmaps only; the number of
// bitmap words: the rule FastFeatureBundling uses; above the sample count:
// arrays only. For tests/cpp_tests/test_find_groups.cpp.
std::vector<std::vector<int>> FindGroupsOnRowSetBitmaps(
    const std::vector<std::unique_ptr<BinMapper>>& bin_mappers,
    const std::vector<int>& find_order, int** sample_indices,
    const int* num_per_col, int num_sample_col, data_size_t total_sample_cnt,
    data_size_t num_data, bool is_use_gpu, bool is_sparse,
    std::vector<int8_t>* multi_val_group, size_t min_bitmap_count) {
  const size_t words = (static_cast<size_t>(total_sample_cnt) + 63) / 64;
  std::vector<int> columns;
  for (int fidx : find_order) {
    if (fidx < num_sample_col) {
      columns.push_back(fidx);
    }
  }
  std::vector<uint64_t> bitmaps(columns.size() * words, 0);
  std::vector<int> position(num_sample_col, -1);
  for (size_t k = 0; k < columns.size(); ++k) {
    const int fidx = columns[k];
    position[fidx] = static_cast<int>(k);
    uint64_t* bm = bitmaps.data() + k * words;
    for (int i = 0; i < num_per_col[fidx]; ++i) {
      bm[sample_indices[fidx][i] >> 6] |= 1ULL << (sample_indices[fidx][i] & 63);
    }
  }
  std::vector<std::vector<int>> storage;
  std::vector<int*> arrays(num_sample_col, nullptr);
  UseArraysForSparseSets(columns, bitmaps.data(), num_per_col, words,
                         min_bitmap_count, nullptr, nullptr, &storage, &arrays);
  EFBRowSets row_sets;
  row_sets.arrays = arrays.data();
  row_sets.bitmaps = bitmaps.data();
  row_sets.position = position.data();
  row_sets.words = words;
  row_sets.counts = num_per_col;
  return FindGroups(bin_mappers, find_order, row_sets, num_sample_col,
                    total_sample_cnt, num_data, is_use_gpu, is_sparse,
                    multi_val_group);
}

// Cheap certificate (from the already-collected sample) that FindGroups would
// put every used feature into its own group, i.e. EFB cannot bundle anything.
// When it holds, the expensive conflict-count group search can be skipped
// while preserving EXACTLY the resulting single-feature-per-group structure.
//
// Proof sketch: by induction all groups stay singletons, so a feature f could
// only ever merge with a singleton group {g}. The merge is accepted only if
//   (gate1)  cnt_g + cnt_f <= total_sample_cnt + max_conflict, and
//   (gate2)  conflict(f, g) <= rest_max_cnt(== max_conflict for singletons)
//            && conflict(f, g) <= cnt_f / 2.
// We compute the exact fixed per-feature non-default sample index sets (the
// same sets FixSampleIndices feeds to FindGroups) as bitmaps and reject the
// certificate as soon as any pair could merge in either processing order.
// The max-bin-per-group gate on GPU only further restricts merges, so it can
// be ignored conservatively. For the is_sparse second round we additionally
// require every singleton's dense rate >= 0.4 so the round is a no-op.
// The exact effective per-feature sample row-id sets (the sets
// FixSampleIndices feeds to FindGroups, or the original row ids where it
// returns nothing) of every used feature, as bitmaps, with their counts.
// False (nothing built) when a used feature has no sample column or the
// bitmaps would exceed 2 GB.
bool BuildEffectiveRowSets(
    const std::vector<std::unique_ptr<BinMapper>>& bin_mappers,
    const EFBSampleView& sample, data_size_t total_sample_cnt,
    const std::vector<int>& used_features, std::vector<uint64_t>* bitmaps_out,
    std::vector<data_size_t>* cnt_out) {
  const int num_sample_col = sample.num_sample_col();
  const int* num_per_col = sample.num_per_col();
  const int num_features = static_cast<int>(used_features.size());
  for (int fidx : used_features) {
    if (fidx >= num_sample_col) {
      // filtered features have zero conflicts and would always bundle
      return false;
    }
  }
  const size_t words_per_feature = (static_cast<size_t>(total_sample_cnt) + 63) / 64;
  const size_t bitmap_bytes = static_cast<size_t>(num_features) * words_per_feature * 8;
  if (bitmap_bytes > (static_cast<size_t>(1) << 31)) {
    return false;
  }
  std::vector<uint64_t>& bitmaps = *bitmaps_out;
  std::vector<data_size_t>& cnt = *cnt_out;
  bitmaps.assign(static_cast<size_t>(num_features) * words_per_feature, 0);
  cnt.assign(num_features, 0);
  OMP_INIT_EX();
  #pragma omp parallel num_threads(OMP_NUM_THREADS())
  {
  // per-thread buffers: a compact view materialises one column at a time
  std::vector<int> index_buf;
  std::vector<uint64_t> mask_buf;
  #pragma omp for schedule(static)
  for (int i = 0; i < num_features; ++i) {
    OMP_LOOP_EX_BEGIN();
    const int fidx = used_features[i];
    uint64_t* bm = bitmaps.data() + static_cast<size_t>(i) * words_per_feature;
    const BinMapper* mapper = bin_mappers[fidx].get();
    const int n = num_per_col[fidx];
    const int* indices = sample.Indices(fidx, &index_buf);
    if (mapper->GetDefaultBin() == mapper->GetMostFreqBin()) {
      // FixSampleIndices is a no-op: the original indices are used
      for (int j = 0; j < n; ++j) {
        bm[indices[j] >> 6] |= (1ULL << (indices[j] & 63));
      }
      cnt[i] = n;
    } else {
      // FixSampleIndices marks every row except sampled rows binned to the
      // most frequent bin
      std::fill(bm, bm + words_per_feature, ~0ULL);
      if ((total_sample_cnt & 63) != 0) {
        bm[words_per_feature - 1] = (1ULL << (total_sample_cnt & 63)) - 1;
      }
      const uint64_t* most_freq = sample.MostFreqMask(fidx, *mapper, &mask_buf);
      data_size_t c = total_sample_cnt;
      for (int j = 0; j < n; ++j) {
        if (MaskBit(most_freq, j)) {
          bm[indices[j] >> 6] &= ~(1ULL << (indices[j] & 63));
          --c;
        }
      }
      if (c == 0) {
        // FixSampleIndices returns an empty vector then, and FindGroups falls
        // back to the original indices and count
        std::fill(bm, bm + words_per_feature, 0);
        for (int j = 0; j < n; ++j) {
          bm[indices[j] >> 6] |= (1ULL << (indices[j] & 63));
        }
        cnt[i] = n;
      } else {
        cnt[i] = c;
      }
    }
    OMP_LOOP_EX_END();
  }
  }
  OMP_THROW_EX();
  return true;
}

// Count-only Gate-1 certificate that no two used features can merge, allowing
// FastFeatureBundling to skip BuildEffectiveRowSets and the pairwise bitmap
// scan completely. Holds iff every pair (i, j) satisfies
//   cnt[i] + cnt[j] > total_sample_cnt + kEFBMaxConflictCnt
// (equivalently min1 + min2 > total_sample_cnt + kEFBMaxConflictCnt), and when
// is_sparse, every feature has dense_rate >= 0.4. Runs in O(F) when every
// feature has default_bin == most_freq_bin; non-default features evaluate
// MostFreqMask in parallel with early cancellation.
bool EFBNoBundlingPossibleByCounts(
    const std::vector<std::unique_ptr<BinMapper>>& bin_mappers,
    const EFBSampleView& sample, data_size_t total_sample_cnt,
    const std::vector<int>& used_features, bool is_sparse) {
  const int num_features = static_cast<int>(used_features.size());
  if (num_features <= 1) {
    return true;
  }
  if (total_sample_cnt <= 0) {
    return false;
  }
  const int num_sample_col = sample.num_sample_col();
  const int* num_per_col = sample.num_per_col();
  const int64_t gate1_limit =
      static_cast<int64_t>(total_sample_cnt) + kEFBMaxConflictCnt;
  static constexpr data_size_t kMaxCnt = std::numeric_limits<data_size_t>::max();
  auto update_mins = [is_sparse, total_sample_cnt, gate1_limit](
                         data_size_t c, data_size_t* m1, data_size_t* m2) -> bool {
    if (is_sparse &&
        static_cast<double>(c) / total_sample_cnt < 0.4) {
      return false;
    }
    if (c < *m1) {
      *m2 = *m1;
      *m1 = c;
    } else if (c < *m2) {
      *m2 = c;
    }
    return *m2 == kMaxCnt || static_cast<int64_t>(*m1) + *m2 > gate1_limit;
  };
  data_size_t min1 = kMaxCnt;
  data_size_t min2 = kMaxCnt;
  std::vector<int> non_default_features;
  for (int i = 0; i < num_features; ++i) {
    const int fidx = used_features[i];
    if (fidx >= num_sample_col) {
      return false;
    }
    const BinMapper* mapper = bin_mappers[fidx].get();
    if (mapper->GetDefaultBin() == mapper->GetMostFreqBin()) {
      if (!update_mins(num_per_col[fidx], &min1, &min2)) {
        return false;
      }
    } else {
      non_default_features.push_back(fidx);
    }
  }
  if (!non_default_features.empty()) {
    const int num_non_default = static_cast<int>(non_default_features.size());
    const int num_threads = OMP_NUM_THREADS();
    std::vector<data_size_t> t_min1(num_threads, kMaxCnt);
    std::vector<data_size_t> t_min2(num_threads, kMaxCnt);
    std::atomic<bool> failed(false);
    const data_size_t base_min1 = min1;
    OMP_INIT_EX();
    #pragma omp parallel num_threads(num_threads) if (num_non_default >= 2)
    {
      const int tid = omp_get_thread_num();
      std::vector<uint64_t> mask_buf;
      data_size_t lm1 = kMaxCnt;
      data_size_t lm2 = kMaxCnt;
      #pragma omp for schedule(dynamic)
      for (int idx = 0; idx < num_non_default; ++idx) {
        OMP_LOOP_EX_BEGIN();
        if (failed.load(std::memory_order_relaxed)) {
          continue;
        }
        const int fidx = non_default_features[idx];
        const int n = num_per_col[fidx];
        const BinMapper* mapper = bin_mappers[fidx].get();
        const uint64_t* most_freq = sample.MostFreqMask(fidx, *mapper, &mask_buf);
        const size_t full_words = static_cast<size_t>(n) >> 6;
        data_size_t mf_cnt = 0;
        for (size_t w = 0; w < full_words; ++w) {
          mf_cnt += PopCount64(most_freq[w]);
        }
        const int rem = n & 63;
        if (rem != 0) {
          mf_cnt += PopCount64(most_freq[full_words] & ((1ULL << rem) - 1));
        }
        data_size_t c = total_sample_cnt - mf_cnt;
        if (c == 0) {
          c = n;
        }
        if ((base_min1 != kMaxCnt &&
             static_cast<int64_t>(base_min1) + c <= gate1_limit) ||
            !update_mins(c, &lm1, &lm2)) {
          failed.store(true, std::memory_order_relaxed);
        }
        OMP_LOOP_EX_END();
      }
      t_min1[tid] = lm1;
      t_min2[tid] = lm2;
    }
    OMP_THROW_EX();
    if (failed.load(std::memory_order_relaxed)) {
      return false;
    }
    for (int t = 0; t < num_threads; ++t) {
      if (t_min1[t] != kMaxCnt && !update_mins(t_min1[t], &min1, &min2)) {
        return false;
      }
      if (t_min2[t] != kMaxCnt && !update_mins(t_min2[t], &min1, &min2)) {
        return false;
      }
    }
  }
  return static_cast<int64_t>(min1) + min2 > gate1_limit;
}

// Cheap certificate (from the already-collected sample) that FindGroups would
// put every used feature into its own group, i.e. EFB cannot bundle anything.
// When it holds, the expensive conflict-count group search can be skipped
// while preserving EXACTLY the resulting single-feature-per-group structure.
//
// Proof sketch: by induction all groups stay singletons, so a feature f could
// only ever merge with a singleton group {g}. The merge is accepted only if
//   (gate1)  cnt_g + cnt_f <= total_sample_cnt + max_conflict, and
//   (gate2)  conflict(f, g) <= rest_max_cnt(== max_conflict for singletons)
//            && conflict(f, g) <= cnt_f / 2.
// The input is the exact effective per-feature row-id sets
// (BuildEffectiveRowSets) as bitmaps; the certificate is rejected as soon as
// any pair could merge in either processing order.
// The max-bin-per-group gate on GPU only further restricts merges, so it can
// be ignored conservatively. For the is_sparse second round we additionally
// require every singleton's dense rate >= 0.4 so the round is a no-op.
bool EFBNoBundlingPossible(const std::vector<uint64_t>& bitmaps,
                           const std::vector<data_size_t>& cnt,
                           data_size_t total_sample_cnt, bool is_sparse) {
  const int num_features = static_cast<int>(cnt.size());
  if (num_features <= 1) {
    return true;
  }
  if (total_sample_cnt <= 0) {
    return false;
  }
  const size_t words_per_feature = (static_cast<size_t>(total_sample_cnt) + 63) / 64;
  const data_size_t max_conflict = kEFBMaxConflictCnt;
  if (is_sparse) {
    // second round of FindGroups must be a no-op: it regroups (and merges)
    // groups whose dense rate is below the 0.4 threshold
    for (int i = 0; i < num_features; ++i) {
      const double dense_rate =
          static_cast<double>(cnt[i]) / total_sample_cnt;
      if (dense_rate < 0.4) {
        return false;
      }
    }
  }
  // Sort features by ascending count so Gate 1 (cnt[i] + cnt[j] > gate1_limit)
  // terminates both inner and outer loops as soon as pairs exceed the limit.
  const int64_t gate1_limit =
      static_cast<int64_t>(total_sample_cnt) + max_conflict;
  std::vector<int> order(num_features);
  for (int i = 0; i < num_features; ++i) {
    order[i] = i;
  }
  std::sort(order.begin(), order.end(),
            [&cnt](int a, int b) { return cnt[a] < cnt[b]; });
  int max_a = 0;
  while (max_a + 1 < num_features &&
         static_cast<int64_t>(cnt[order[max_a]]) + cnt[order[max_a + 1]] <= gate1_limit) {
    ++max_a;
  }
  if (max_a == 0) {
    return true;
  }
  std::atomic<bool> no_merge_possible(true);
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic)
  for (int a = 0; a < max_a; ++a) {
    if (!no_merge_possible.load(std::memory_order_relaxed)) {
      continue;
    }
    const int i = order[a];
    const data_size_t cnt_i = cnt[i];
    const uint64_t* bm_i = bitmaps.data() + static_cast<size_t>(i) * words_per_feature;
    for (int b = a + 1; b < num_features; ++b) {
      const int j = order[b];
      const data_size_t cnt_j = cnt[j];
      if (static_cast<int64_t>(cnt_i) + cnt_j > gate1_limit) {
        break;  // all subsequent b' > b also fail Gate 1
      }
      if ((b & 15) == 0 && !no_merge_possible.load(std::memory_order_relaxed)) {
        break;
      }
      const uint64_t* bm_j = bitmaps.data() + static_cast<size_t>(j) * words_per_feature;
      const int64_t pair_max_conflict =
          std::min<int64_t>(max_conflict, std::max(cnt_i, cnt_j) / 2);
      int64_t conflict = 0;
      for (size_t w = 0; w < words_per_feature; ++w) {
        const uint64_t overlap = bm_i[w] & bm_j[w];
        if (overlap != 0) {
          conflict += PopCount64(overlap);
          if (conflict > pair_max_conflict) {
            break;
          }
        }
      }
      // accepted in at least one processing order?
      if (conflict <= pair_max_conflict) {
        no_merge_possible.store(false, std::memory_order_relaxed);
        break;
      }
    }
  }
  return no_merge_possible.load();
}

// the exact structure FindGroups+FastFeatureBundling produce when nothing
// bundles: one feature per group in used_features order, then the same
// deterministic shuffle FastFeatureBundling applies
std::vector<std::vector<int>> SingleFeatureGroupsShuffled(
    const std::vector<int>& used_features, data_size_t num_data,
    std::vector<int8_t>* multi_val_group) {
  auto features_in_group = OneFeaturePerGroup(used_features);
  std::vector<int8_t> group_is_multi_val(used_features.size(), 0);
  const int num_group = static_cast<int>(features_in_group.size());
  Random tmp_rand(num_data);
  for (int i = 0; i < num_group - 1; ++i) {
    int j = tmp_rand.NextShort(i + 1, num_group);
    std::swap(features_in_group[i], features_in_group[j]);
    std::swap(group_is_multi_val[i], group_is_multi_val[j]);
  }
  *multi_val_group = group_is_multi_val;
  return features_in_group;
}

std::vector<std::vector<int>> FastFeatureBundling(
    const std::vector<std::unique_ptr<BinMapper>>& bin_mappers,
    const EFBSampleView& sample, data_size_t total_sample_cnt,
    const std::vector<int>& used_features, data_size_t num_data,
    bool is_use_gpu, bool is_sparse, std::vector<int8_t>* multi_val_group) {
  Common::FunctionTimer fun_timer("Dataset::FastFeatureBundling", global_timer);
  const int num_sample_col = sample.num_sample_col();
  const int* num_per_col = sample.num_per_col();
  const bool precheck_enabled = FalcataPlan::ReadEFBPrecheck();
  const bool precheck_verify = FalcataVerifyEnabled();
  // O(F) count-only fast path: if Gate 1 alone blocks every pair of features,
  // skip BuildEffectiveRowSets and the pairwise bitmap scan completely.
  const bool count_precheck_fired =
      precheck_enabled &&
      (used_features.size() <= 1 ||
       EFBNoBundlingPossibleByCounts(bin_mappers, sample, total_sample_cnt,
                                     used_features, is_sparse));
  if (count_precheck_fired && !precheck_verify) {
    Log::Debug("EFB precheck: no bundling possible (count gate), skipping group search "
               "(disable with FALCATA_EFB_PRECHECK=0)");
    return SingleFeatureGroupsShuffled(used_features, num_data,
                                       multi_val_group);
  }
  // The effective row-id sets of all used features as bitmaps: the precheck's
  // input and, if it does not fire, the group search's (counted against and
  // marked into the groups' conflict bitmaps a word at a time), so bundling
  // never holds the sets as index arrays for all features together. Not built
  // for a single feature (nothing to bundle).
  std::vector<uint64_t> set_bitmaps;
  std::vector<data_size_t> set_counts;
  const bool have_set_bitmaps =
      used_features.size() > 1 &&
      BuildEffectiveRowSets(bin_mappers, sample, total_sample_cnt,
                            used_features, &set_bitmaps, &set_counts);
  const bool precheck_fired =
      count_precheck_fired ||
      (precheck_enabled && have_set_bitmaps &&
       EFBNoBundlingPossible(set_bitmaps, set_counts,
                             total_sample_cnt, is_sparse));
  if (precheck_fired && !precheck_verify) {
    Log::Debug("EFB precheck: no bundling possible, skipping group search "
               "(disable with FALCATA_EFB_PRECHECK=0)");
    return SingleFeatureGroupsShuffled(used_features, num_data,
                                       multi_val_group);
  }
  std::vector<size_t> feature_non_zero_cnt;
  feature_non_zero_cnt.reserve(used_features.size());
  // put dense feature first
  for (auto fidx : used_features) {
    if (fidx < num_sample_col) {
      feature_non_zero_cnt.emplace_back(num_per_col[fidx]);
    } else {
      feature_non_zero_cnt.emplace_back(0);
    }
  }
  // sort by non zero cnt
  std::vector<int> sorted_idx;
  sorted_idx.reserve(used_features.size());
  for (int i = 0; i < static_cast<int>(used_features.size()); ++i) {
    sorted_idx.emplace_back(i);
  }
  // sort by non zero cnt, bigger first
  std::stable_sort(sorted_idx.begin(), sorted_idx.end(),
                   [&feature_non_zero_cnt](int a, int b) {
                     return feature_non_zero_cnt[a] > feature_non_zero_cnt[b];
                   });

  std::vector<int> feature_order_by_cnt;
  feature_order_by_cnt.reserve(sorted_idx.size());
  for (auto sidx : sorted_idx) {
    feature_order_by_cnt.push_back(used_features[sidx]);
  }

  // the row-id sets the group search works on: the fixed set where the default
  // bin is not the most frequent one, else the sampled non-zero rows
  std::vector<int> tmp_num_per_col(num_sample_col, 0);
  std::vector<int> set_position(num_sample_col, -1);
  std::vector<std::vector<int>> tmp_indices;
  std::vector<int*> group_indices;
  EFBRowSets row_sets;
  if (have_set_bitmaps) {
    for (size_t k = 0; k < used_features.size(); ++k) {
      set_position[used_features[k]] = static_cast<int>(k);
      tmp_num_per_col[used_features[k]] = static_cast<int>(set_counts[k]);
    }
    row_sets.bitmaps = set_bitmaps.data();
    row_sets.position = set_position.data();
    row_sets.words = (static_cast<size_t>(total_sample_cnt) + 63) / 64;
    group_indices.assign(num_sample_col, nullptr);
    UseArraysForSparseSets(used_features, set_bitmaps.data(),
                           tmp_num_per_col.data(), row_sets.words,
                           row_sets.words, &bin_mappers, &sample,
                           &tmp_indices, &group_indices);
    row_sets.arrays = group_indices.data();
  } else {
    // as index arrays (filtered features, or bitmaps above their cap);
    // features are independent here, so they are prepared in parallel
    const int num_used = static_cast<int>(used_features.size());
    tmp_indices.resize(num_used);
    group_indices.assign(num_sample_col, nullptr);
    OMP_INIT_EX();
    #pragma omp parallel num_threads(OMP_NUM_THREADS())
    {
    std::vector<uint64_t> mask_buf;
    #pragma omp for schedule(dynamic)
    for (int k = 0; k < num_used; ++k) {
      OMP_LOOP_EX_BEGIN();
      const int fidx = used_features[k];
      if (fidx < num_sample_col) {
        const BinMapper* mapper = bin_mappers[fidx].get();
        const int* indices = sample.Indices(fidx, &tmp_indices[k]);
        std::vector<int> ret;
        if (mapper->GetDefaultBin() != mapper->GetMostFreqBin()) {
          ret = FixSampleIndices(
              mapper, static_cast<int>(total_sample_cnt), num_per_col[fidx],
              indices, sample.MostFreqMask(fidx, *mapper, &mask_buf));
        }
        if (!ret.empty()) {
          tmp_indices[k].swap(ret);
          tmp_num_per_col[fidx] = static_cast<int>(tmp_indices[k].size());
          group_indices[fidx] = tmp_indices[k].data();
        } else {
          tmp_num_per_col[fidx] = num_per_col[fidx];
          group_indices[fidx] = const_cast<int*>(indices);
        }
      }
      OMP_LOOP_EX_END();
    }
    }
    OMP_THROW_EX();
    row_sets.arrays = group_indices.data();
  }
  row_sets.counts = tmp_num_per_col.data();
  std::vector<int8_t> group_is_multi_val, group_is_multi_val2;
  auto features_in_group =
      FindGroups(bin_mappers, used_features, row_sets, num_sample_col,
                 total_sample_cnt, num_data, is_use_gpu, is_sparse,
                 &group_is_multi_val);
  auto group2 =
      FindGroups(bin_mappers, feature_order_by_cnt, row_sets, num_sample_col,
                 total_sample_cnt, num_data, is_use_gpu, is_sparse,
                 &group_is_multi_val2);

  if (features_in_group.size() > group2.size()) {
    features_in_group = group2;
    group_is_multi_val = group_is_multi_val2;
  }
  // shuffle groups
  int num_group = static_cast<int>(features_in_group.size());
  Random tmp_rand(num_data);
  for (int i = 0; i < num_group - 1; ++i) {
    int j = tmp_rand.NextShort(i + 1, num_group);
    std::swap(features_in_group[i], features_in_group[j]);
    // Using std::swap for vector<bool> will cause the wrong result.
    std::swap(group_is_multi_val[i], group_is_multi_val[j]);
  }
  if (precheck_verify) {
    if (precheck_fired) {
      std::vector<int8_t> precheck_multi_val;
      auto precheck_groups = SingleFeatureGroupsShuffled(
          used_features, num_data, &precheck_multi_val);
      bool identical = precheck_groups == features_in_group &&
                       precheck_multi_val.size() == group_is_multi_val.size();
      if (identical) {
        for (size_t i = 0; i < precheck_multi_val.size(); ++i) {
          if (precheck_multi_val[i] != group_is_multi_val[i]) {
            identical = false;
            break;
          }
        }
      }
      if (!identical) {
        Log::Fatal("EFB precheck verify: precheck fired but group structure "
                   "differs from the full group search");
      }
      Log::Info("EFB precheck verify: fired, structure identical (%d groups)",
                num_group);
    } else {
      Log::Info("EFB precheck verify: did not fire (%d groups from full "
                "search, precheck enabled=%d)",
                num_group, static_cast<int>(precheck_enabled));
    }
  }
  *multi_val_group = group_is_multi_val;
  return features_in_group;
}

#ifdef USE_CUDA
namespace {
// Page-locking individual FeatureGroup host buffers via cudaHostAlloc incurs
// per-group OS/hypervisor DMA mapping overhead (hundreds of ms to >1s on wide
// datasets on cloud GPU VMs). For num_groups >= 4, CUDAColumnData::TryInitDenseColumnBatches
// batches dense columns (<= 64 MiB each, using a double-buffered pinned staging ring
// from 32 MiB up), and even on fallback uploads avoiding dozens-to-thousands of
// per-group cudaHostAlloc calls is a net construct + first-train win. pin_bins:auto
// therefore page-locks only when num_groups < 4 (where TryInitDenseColumnBatches
// skips batching) and total size <= kCUDAPerColumnMaxBytes.
inline bool ShouldPinHostBins(size_t num_groups, data_size_t num_data) {
  const int pin_bins = FalcataPlan::ReadPinBins();
  return pin_bins == FalcataPlan::kPinBinsAlways ||
         (pin_bins == FalcataPlan::kPinBinsAuto &&
          num_groups < 4 &&
          num_groups * static_cast<size_t>(num_data) <= kCUDAPerColumnMaxBytes);
}

// Whether pageable host bins should ask for huge pages: only for a GPU that shares the host's memory, where
// CUDAColumnData can use huge-page columns in place. On any other GPU the request only costs: with Linux's default
// defrag=madvise, every first touch stops to compact memory once free memory is fragmented, on all threads at once.
// Decided once per Dataset for its own GPU, not in CHAllocator, whose threads may have another device selected.
inline bool ShouldUseHugePageHostBins(bool pinned, const std::string& device_type, int gpu_device_id,
                                      data_size_t num_data) {
  constexpr size_t kMaxBinBytes = sizeof(uint32_t);
  const size_t huge_page_bytes = HostHugePageBytes();
  return !pinned && device_type == std::string("cuda") && huge_page_bytes > 0 &&
         static_cast<size_t>(num_data) * kMaxBinBytes >= huge_page_bytes &&
         GetCUDAHardware(gpu_device_id).shares_host_memory;
}
}  // namespace
#endif  // USE_CUDA

void Dataset::Construct(std::vector<std::unique_ptr<BinMapper>>* bin_mappers,
                        int num_total_features,
                        const std::vector<std::vector<double>>& forced_bins,
                        int** sample_non_zero_indices,
                        double** sample_values,
                        const int* num_per_col,
                        int num_sample_col,
                        size_t total_sample_cnt,
                        const Config& io_config,
                        bool optimistic_gpu_efb) {
  const ArraysEFBSampleView sample(sample_non_zero_indices, sample_values,
                                   num_per_col, num_sample_col);
  Construct(bin_mappers, num_total_features, forced_bins, sample,
            total_sample_cnt, io_config, optimistic_gpu_efb);
}

void Dataset::Construct(std::vector<std::unique_ptr<BinMapper>>* bin_mappers,
                        int num_total_features,
                        const std::vector<std::vector<double>>& forced_bins,
                        const EFBSampleView& sample,
                        size_t total_sample_cnt,
                        const Config& io_config,
                        bool optimistic_gpu_efb) {
  num_total_features_ = num_total_features;
  CHECK_EQ(num_total_features_, static_cast<int>(bin_mappers->size()));
  // get num_features
  std::vector<int> used_features;
  auto& ref_bin_mappers = *bin_mappers;
  for (int i = 0; i < static_cast<int>(bin_mappers->size()); ++i) {
    if (ref_bin_mappers[i] != nullptr && !ref_bin_mappers[i]->is_trivial()) {
      used_features.emplace_back(i);
    }
  }
  if (used_features.empty()) {
    Log::Warning(
        "There are no meaningful features which satisfy the provided configuration. "
        "Decreasing Dataset parameters min_data_in_bin or min_data_in_leaf and re-constructing "
        "Dataset might resolve this warning.");
  }
  auto features_in_group = OneFeaturePerGroup(used_features);

  stage_efb_enable_sparse_ = io_config.is_enable_sparse;
  auto is_sparse = io_config.is_enable_sparse;
  const bool is_device_bins =
      io_config.device_type == std::string("cuda") || io_config.device_type == std::string("metal");
  if (is_device_bins) {
    if (io_config.device_type == std::string("cuda")) {
      FLC_config_::current_device = lgbm_device_cuda;
    }
    if (is_sparse) {
      // The GPU kernels address dense bins, so sparse bin storage
      // never engages on this device. That only deserves a mention when the
      // data actually has columns sparse enough to have used it -- for dense
      // data disabling the flag changes nothing.
      is_sparse = false;
      for (const int fidx : used_features) {
        if (ref_bin_mappers[fidx]->sparse_rate() >= kSparseThreshold) {
          Log::Info(
              "Sparse columns are stored dense on %s; memory use may be "
              "higher than the CPU path for this dataset.",
              io_config.device_type == std::string("cuda") ? "CUDA" : "Metal");
          break;
        }
      }
    }
  }
  force_dense_efb_output_ = is_device_bins && !is_sparse;

  std::vector<int8_t> group_is_multi_val(used_features.size(), 0);
  bool stage_efb_verify = false;
  if (io_config.enable_bundle && !used_features.empty()) {
    bool lgbm_is_gpu_used = is_device_bins;
    features_in_group = FastFeatureBundling(
        *bin_mappers, sample, static_cast<data_size_t>(total_sample_cnt),
        used_features, num_data_, lgbm_is_gpu_used,
        is_sparse, &group_is_multi_val);
    if (static_cast<size_t>(num_data_) > total_sample_cnt) {
      // The group search proved exclusivity only on the sampled rows. Verify
      // multi-feature single-value groups across all rows so any out-of-sample
      // collisions are split into separate exact groups (#634).
      stage_efb_verify = true;
    }
  }
#ifdef USE_CUDA
  const bool use_optimistic_gpu_efb =
      stage_efb_verify &&
      optimistic_gpu_efb &&
      io_config.device_type == std::string("cuda") &&
      FalcataPlan::Get().gpu_construct &&
      !io_config.linear_tree &&
      io_config.split_axis != std::string("sparse_oblique");
#else
  (void)optimistic_gpu_efb;
  const bool use_optimistic_gpu_efb = false;
#endif  // USE_CUDA

  num_features_ = 0;
  for (const auto& fs : features_in_group) {
    num_features_ += static_cast<int>(fs.size());
  }
  int cur_fidx = 0;
  used_feature_map_ = std::vector<int>(num_total_features_, -1);
  num_groups_ = static_cast<int>(features_in_group.size());
  real_feature_idx_.resize(num_features_);
  feature2group_.resize(num_features_);
  feature2subfeature_.resize(num_features_);
  feature_need_push_zeros_.clear();
  group_bin_boundaries_.clear();
  uint64_t num_total_bin = 0;
  group_bin_boundaries_.push_back(num_total_bin);
  group_feature_start_.resize(num_groups_);
  group_feature_cnt_.resize(num_groups_);
  std::vector<std::vector<std::unique_ptr<BinMapper>>> group_bin_mappers(
      num_groups_);
  for (int i = 0; i < num_groups_; ++i) {
    auto cur_features = features_in_group[i];
    int cur_cnt_features = static_cast<int>(cur_features.size());
    group_feature_start_[i] = cur_fidx;
    group_feature_cnt_[i] = cur_cnt_features;
    // get bin_mappers
    std::vector<std::unique_ptr<BinMapper>>& cur_bin_mappers =
        group_bin_mappers[i];
    for (int j = 0; j < cur_cnt_features; ++j) {
      int real_fidx = cur_features[j];
      used_feature_map_[real_fidx] = cur_fidx;
      real_feature_idx_[cur_fidx] = real_fidx;
      feature2group_[cur_fidx] = i;
      feature2subfeature_[cur_fidx] = j;
      cur_bin_mappers.emplace_back(ref_bin_mappers[real_fidx].release());
      if (cur_bin_mappers.back()->GetDefaultBin() !=
          cur_bin_mappers.back()->GetMostFreqBin()) {
        feature_need_push_zeros_.push_back(cur_fidx);
      }
      ++cur_fidx;
    }
  }
  // creating the groups zero-fills (and on CUDA page-locks) the full bin
  // storage; do it in parallel, the groups are independent
  num_threads_ = io_config.num_threads;
  const ScopedOmpPinCurrent pin_guard;
  feature_groups_ = std::vector<std::unique_ptr<FeatureGroup>>(num_groups_);
  const int outer_num_threads = OMP_NUM_THREADS();
#ifdef USE_CUDA
  const bool should_pin = ShouldPinHostBins(static_cast<size_t>(num_groups_), num_data_);
  const bool huge_pages =
      ShouldUseHugePageHostBins(should_pin, io_config.device_type, io_config.gpu_device_id, num_data_);
#endif  // USE_CUDA
  OMP_INIT_EX();
  #pragma omp parallel num_threads(outer_num_threads)
  {
    #pragma omp for schedule(dynamic)
    for (int i = 0; i < num_groups_; ++i) {
      OMP_LOOP_EX_BEGIN();
#ifdef USE_CUDA
      const bool stage_now =
          stage_efb_verify && !use_optimistic_gpu_efb &&
          group_is_multi_val[i] <= 0 && group_bin_mappers[i].size() > 1;
      // Temporary per-subfeature EFB staging bins are discarded in FinishLoad,
      // so skip cudaHostAlloc pinning for them and allow SparseBin storage.
      FLC_config_::ScopedPinHostAllocs pin_guard(should_pin && !stage_now, huge_pages);
#endif  // USE_CUDA
      feature_groups_[i].reset(new FeatureGroup(
          static_cast<int>(group_bin_mappers[i].size()), group_is_multi_val[i],
          &group_bin_mappers[i], num_data_, i, stage_efb_verify,
          stage_efb_enable_sparse_, use_optimistic_gpu_efb));
      feature_groups_[i]->ReservePushThreads(outer_num_threads);
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
  for (int i = 0; i < num_groups_; ++i) {
    num_total_bin += feature_groups_[i]->num_total_bin_;
    group_bin_boundaries_.push_back(num_total_bin);
  }
  if (!io_config.max_bin_by_feature.empty()) {
    CHECK_EQ(static_cast<size_t>(num_total_features_),
             io_config.max_bin_by_feature.size());
    CHECK_GT(*(std::min_element(io_config.max_bin_by_feature.begin(),
                                io_config.max_bin_by_feature.end())), 1);
    max_bin_by_feature_.resize(num_total_features_);
    max_bin_by_feature_.assign(io_config.max_bin_by_feature.begin(),
                               io_config.max_bin_by_feature.end());
  }
  forced_bin_bounds_ = forced_bins;
  max_bin_ = io_config.max_bin;
  min_data_in_bin_ = io_config.min_data_in_bin;
  bin_construct_sample_cnt_ = io_config.bin_construct_sample_cnt;
  use_missing_ = io_config.use_missing;
  zero_as_missing_ = io_config.zero_as_missing;
  has_raw_ = false;
  has_raw_double_ = false;
  if (io_config.linear_tree || io_config.split_axis == std::string("sparse_oblique")) {
    has_raw_ = true;
  }
  if (io_config.split_axis == std::string("sparse_oblique")) {
    has_raw_double_ = true;
  }
  numeric_feature_map_ = std::vector<int>(num_features_, -1);
  num_numeric_features_ = 0;
  for (int i = 0; i < num_features_; ++i) {
    if (FeatureBinMapper(i)->bin_type() == BinType::NumericalBin) {
      numeric_feature_map_[i] = num_numeric_features_;
      ++num_numeric_features_;
    }
  }
  device_type_ = io_config.device_type;
  gpu_device_id_ = io_config.gpu_device_id;
  cuda_compressed_sparse_columns_ = io_config.cuda_compressed_sparse_columns;
  {
    const FalcataPlan plan = FalcataPlan::FromConfig(io_config);
    cuda_zerocopy_cols_ = plan.zerocopy_cols_explicit ? plan.zerocopy_cols : -1;
  }
}

template <typename T, bool IS_FLOAT16>
void Dataset::PushDenseSmallIntRows(const T* data, int32_t nrow, int32_t ncol,
                                    int is_row_major, data_size_t start_row,
                                    double missing_sentinel) {
  if (is_finish_load_) {
    return;
  }
  const int num_cols = std::min(ncol, num_total_features_);
  // per column: the Bin to push into and a fully encoded value->bin table
  // (most-freq skip, offset and multi-val adjustment folded in);
  // unsigned values (incl. half bit patterns) index the table directly
  constexpr int64_t kLutSize = static_cast<int64_t>(1) << (8 * sizeof(T));
  constexpr int64_t kLutOffset = std::is_signed<T>::value ? kLutSize / 2 : 0;
  // Building a table costs kLutSize ValueToBin calls per column; binning each
  // value directly costs nrow. For 16-bit types (65536 entries per column) a
  // small call, e.g. one chunk of a chunked push, is far cheaper without it.
  const bool use_lut = 2 * static_cast<int64_t>(nrow) >= kLutSize;
  std::vector<uint32_t> lut(use_lut ? static_cast<size_t>(num_cols) * kLutSize : 0, Bin::kSkipBin);
  std::vector<Bin*> targets(num_cols, nullptr);
  std::vector<FeatureGroup*> col_group(num_cols, nullptr);
  std::vector<int> col_sub_feature(num_cols, 0);
  std::vector<const BinMapper*> col_mapper(num_cols, nullptr);
  // the encoded bin of one raw value of column col (most-freq skip, offset
  // and multi-val adjustment folded in)
  auto encode = [&](int col, T raw) -> uint32_t {
    double value = IS_FLOAT16
        ? static_cast<double>(Common::HalfBitsToFloat(static_cast<uint16_t>(raw)))
        : static_cast<double>(raw);
    if (value == missing_sentinel) {
      // declared missing sentinel (never matches the default NaN): bin the
      // raw value exactly as the NaN it stands for
      value = std::numeric_limits<double>::quiet_NaN();
    }
    return col_group[col]->EncodeBinForPush(col_sub_feature[col], col_mapper[col]->ValueToBin(value));
  };
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int col = 0; col < num_cols; ++col) {
    const int feature_idx = used_feature_map_[col];
    if (feature_idx < 0) {
      continue;
    }
    col_sub_feature[col] = feature2subfeature_[feature_idx];
    col_group[col] = feature_groups_[feature2group_[feature_idx]].get();
    col_mapper[col] = FeatureBinMapper(feature_idx);
    targets[col] = col_group[col]->PushTargetBin(col_sub_feature[col]);
    if (use_lut) {
      uint32_t* col_lut = lut.data() + static_cast<size_t>(col) * kLutSize;
      for (int64_t v = 0; v < kLutSize; ++v) {
        col_lut[v] = encode(col, static_cast<T>(v - kLutOffset));
      }
    }
  }
  // tiles keep the strided per-column reads of row-major data cache-resident
  constexpr int32_t kTileRows = 512;
  const int32_t num_tiles = (nrow + kTileRows - 1) / kTileRows;
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int32_t tile = 0; tile < num_tiles; ++tile) {
    OMP_LOOP_EX_BEGIN();
    const int tid = omp_get_thread_num();
    const int32_t r0 = tile * kTileRows;
    const int32_t r1 = std::min(nrow, r0 + kTileRows);
    uint32_t bins[kTileRows];
    for (int col = 0; col < num_cols; ++col) {
      Bin* bin_data = targets[col];
      if (bin_data == nullptr) {
        continue;
      }
      if (!use_lut) {
        for (int32_t r = r0; r < r1; ++r) {
          bins[r - r0] = encode(col, is_row_major ? data[static_cast<size_t>(r) * ncol + col]
                                                  : data[static_cast<size_t>(nrow) * col + r]);
        }
      } else if (is_row_major) {
        const uint32_t* col_lut = lut.data() + static_cast<size_t>(col) * kLutSize + kLutOffset;
        for (int32_t r = r0; r < r1; ++r) {
          bins[r - r0] = col_lut[data[static_cast<size_t>(r) * ncol + col]];
        }
      } else {
        const uint32_t* col_lut = lut.data() + static_cast<size_t>(col) * kLutSize + kLutOffset;
        const T* col_ptr = data + static_cast<size_t>(nrow) * col;
        for (int32_t r = r0; r < r1; ++r) {
          bins[r - r0] = col_lut[col_ptr[r]];
        }
      }
      bin_data->PushBlock(tid, start_row + r0, r1 - r0, bins);
    }
    if (has_raw_) {
      for (int col = 0; col < num_cols; ++col) {
        const int feature_idx = used_feature_map_[col];
        if (feature_idx < 0 || numeric_feature_map_[feature_idx] < 0) {
          continue;
        }
        const int num_idx = numeric_feature_map_[feature_idx];
        float* raw = raw_data_[num_idx].data();
        double* raw_d = has_raw_double_ ? raw_data_double_[num_idx].data() : nullptr;
        for (int32_t r = r0; r < r1; ++r) {
          const T value = is_row_major ? data[static_cast<size_t>(r) * ncol + col]
                                       : data[static_cast<size_t>(nrow) * col + r];
          const double dv = IS_FLOAT16 ? static_cast<double>(Common::HalfBitsToFloat(static_cast<uint16_t>(value)))
                                       : static_cast<double>(value);
          raw[start_row + r] = static_cast<float>(dv);
          if (raw_d != nullptr) {
            raw_d[start_row + r] = dv;
          }
        }
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
}

template void Dataset::PushDenseSmallIntRows<int8_t>(const int8_t* data, int32_t nrow, int32_t ncol,
                                                     int is_row_major, data_size_t start_row,
                                                     double missing_sentinel);
template void Dataset::PushDenseSmallIntRows<int16_t>(const int16_t* data, int32_t nrow, int32_t ncol,
                                                      int is_row_major, data_size_t start_row,
                                                      double missing_sentinel);
template void Dataset::PushDenseSmallIntRows<uint8_t>(const uint8_t* data, int32_t nrow, int32_t ncol,
                                                      int is_row_major, data_size_t start_row,
                                                      double missing_sentinel);
template void Dataset::PushDenseSmallIntRows<uint16_t>(const uint16_t* data, int32_t nrow, int32_t ncol,
                                                       int is_row_major, data_size_t start_row,
                                                       double missing_sentinel);
template void Dataset::PushDenseSmallIntRows<uint16_t, true>(const uint16_t* data, int32_t nrow, int32_t ncol,
                                                             int is_row_major, data_size_t start_row,
                                                             double missing_sentinel);

template <typename T>
void Dataset::PushDenseFloatRows(const T* data, int32_t nrow, int32_t ncol,
                                 int is_row_major, data_size_t start_row) {
  if (is_finish_load_ || nrow <= 0 || ncol <= 0) {
    return;
  }
  const int num_cols = std::min(ncol, num_total_features_);
  struct ColPushInfo {
    Bin* target = nullptr;
    const BinMapper* mapper = nullptr;
    uint32_t most_freq_bin = 0;
    uint32_t bin_add_offset = 0;
    int raw_feat_idx = -1;
  };
  std::vector<ColPushInfo> col_info(num_cols);
  for (int col = 0; col < num_cols; ++col) {
    const int feature_idx = used_feature_map_[col];
    if (feature_idx < 0) {
      continue;
    }
    const int sub = feature2subfeature_[feature_idx];
    FeatureGroup* grp = feature_groups_[feature2group_[feature_idx]].get();
    const BinMapper* mapper = FeatureBinMapper(feature_idx);
    const uint32_t mfb = mapper->GetMostFreqBin();
    const uint32_t base_off = grp->UseMultiBinForPush() ? 1u : grp->bin_offsets_[sub];
    col_info[col].target = grp->PushTargetBin(sub);
    col_info[col].mapper = mapper;
    col_info[col].most_freq_bin = mfb;
    col_info[col].bin_add_offset = (mfb == 0u) ? (base_off - 1u) : base_off;
    if (has_raw_) {
      col_info[col].raw_feat_idx = numeric_feature_map_[feature_idx];
    }
  }

  const ScopedOmpPinCurrent pin_guard;
  const int num_threads = OMP_NUM_THREADS();
  if (streaming_num_threads_ == 0) {
    ReservePushThreads(num_threads);
  }
  const int64_t nrow64 = static_cast<int64_t>(nrow);
  const int64_t target_tiles = static_cast<int64_t>(num_threads) * 4;
  if (is_row_major) {
    // 2D L1-resident row x col tile: keeps both the row-major source tile
    // (32 KB) and each column's BinMapper upper-bound table (<= 2 KB for
    // max_bin <= 255) hot in L1 cache while issuing contiguous PushBlock writes.
    constexpr int32_t kMaxRowTile = (sizeof(T) <= 4) ? 128 : 64;
    constexpr int kColTile = 64;
    const int64_t tile_rows64 = std::min<int64_t>(
        kMaxRowTile,
        std::max<int64_t>(16, (nrow64 + target_tiles - 1) / target_tiles));
    const int64_t num_tiles = (nrow64 + tile_rows64 - 1) / tile_rows64;
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (int64_t tile = 0; tile < num_tiles; ++tile) {
      OMP_LOOP_EX_BEGIN();
      const int tid = omp_get_thread_num();
      const int32_t r0 = static_cast<int32_t>(tile * tile_rows64);
      const int32_t rb = static_cast<int32_t>(std::min<int64_t>(nrow64 - r0, tile_rows64));
      T tile_buf[kColTile][kMaxRowTile];
      uint32_t bins[kMaxRowTile];
      for (int c0 = 0; c0 < num_cols; c0 += kColTile) {
        const int cb = std::min(kColTile, num_cols - c0);
        bool any_active = false;
        for (int c = 0; c < cb; ++c) {
          if (col_info[c0 + c].target != nullptr) {
            any_active = true;
            break;
          }
        }
        if (!any_active) {
          continue;
        }
        for (int32_t r = 0; r < rb; ++r) {
          const T* row_ptr = data + static_cast<size_t>(r0 + r) * ncol + c0;
          for (int c = 0; c < cb; ++c) {
            tile_buf[c][r] = row_ptr[c];
          }
        }
        for (int c = 0; c < cb; ++c) {
          const ColPushInfo& info = col_info[c0 + c];
          if (info.target == nullptr) {
            continue;
          }
          const BinMapper* mapper = info.mapper;
          const uint32_t mfb = info.most_freq_bin;
          const uint32_t add_off = info.bin_add_offset;
          const T* vals = tile_buf[c];
          for (int32_t r = 0; r < rb; ++r) {
            const uint32_t b = mapper->ValueToBin(static_cast<double>(vals[r]));
            bins[r] = (b == mfb) ? Bin::kSkipBin : (b + add_off);
          }
          info.target->PushBlock(tid, start_row + r0, rb, bins);
          if (has_raw_ && info.raw_feat_idx >= 0) {
            float* raw = raw_data_[info.raw_feat_idx].data() + start_row + r0;
            for (int32_t r = 0; r < rb; ++r) {
              raw[r] = static_cast<float>(vals[r]);
            }
            if (has_raw_double_) {
              double* raw_d = raw_data_double_[info.raw_feat_idx].data() + start_row + r0;
              for (int32_t r = 0; r < rb; ++r) {
                raw_d[r] = static_cast<double>(vals[r]);
              }
            }
          }
        }
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  } else {
    constexpr int32_t kMaxRowTile = 512;
    const int64_t tile_rows64 = std::min<int64_t>(
        kMaxRowTile,
        std::max<int64_t>(32, (nrow64 + target_tiles - 1) / target_tiles));
    const int64_t num_tiles = (nrow64 + tile_rows64 - 1) / tile_rows64;
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (int64_t tile = 0; tile < num_tiles; ++tile) {
      OMP_LOOP_EX_BEGIN();
      const int tid = omp_get_thread_num();
      const int32_t r0 = static_cast<int32_t>(tile * tile_rows64);
      const int32_t rb = static_cast<int32_t>(std::min<int64_t>(nrow64 - r0, tile_rows64));
      uint32_t bins[kMaxRowTile];
      for (int col = 0; col < num_cols; ++col) {
        const ColPushInfo& info = col_info[col];
        if (info.target == nullptr) {
          continue;
        }
        const BinMapper* mapper = info.mapper;
        const uint32_t mfb = info.most_freq_bin;
        const uint32_t add_off = info.bin_add_offset;
        const T* vals = data + static_cast<size_t>(nrow) * col + r0;
        for (int32_t r = 0; r < rb; ++r) {
          const uint32_t b = mapper->ValueToBin(static_cast<double>(vals[r]));
          bins[r] = (b == mfb) ? Bin::kSkipBin : (b + add_off);
        }
        info.target->PushBlock(tid, start_row + r0, rb, bins);
        if (has_raw_ && info.raw_feat_idx >= 0) {
          float* raw = raw_data_[info.raw_feat_idx].data() + start_row + r0;
          for (int32_t r = 0; r < rb; ++r) {
            raw[r] = static_cast<float>(vals[r]);
          }
          if (has_raw_double_) {
            double* raw_d = raw_data_double_[info.raw_feat_idx].data() + start_row + r0;
            for (int32_t r = 0; r < rb; ++r) {
              raw_d[r] = static_cast<double>(vals[r]);
            }
          }
        }
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }
}

template void Dataset::PushDenseFloatRows<float>(const float* data, int32_t nrow, int32_t ncol,
                                                 int is_row_major, data_size_t start_row);
template void Dataset::PushDenseFloatRows<double>(const double* data, int32_t nrow, int32_t ncol,
                                                  int is_row_major, data_size_t start_row);

template <typename IndPtrT, typename DataT>
void Dataset::PushCSRRows(const IndPtrT* indptr, const int32_t* indices, const DataT* data,
                          int32_t nrow, data_size_t start_row, int push_threads, int tid_offset) {
  if (is_finish_load_ || nrow <= 0 || num_total_features_ <= 0) {
    return;
  }
  struct CSRColInfo {
    Bin* target = nullptr;
    const BinMapper* mapper = nullptr;
    uint32_t most_freq_bin = 0;
    uint32_t bin_add_offset = 0;
  };
  struct ZeroPushEntry {
    int feature_idx;
    Bin* target;
    uint32_t zero_bin;
  };

  std::vector<CSRColInfo> col_info(static_cast<size_t>(num_total_features_));
  std::vector<float*> col_raw_ptrs;
  std::vector<double*> col_raw_double_ptrs;
  if (has_raw_) {
    col_raw_ptrs.assign(static_cast<size_t>(num_total_features_), nullptr);
    if (has_raw_double_) {
      col_raw_double_ptrs.assign(static_cast<size_t>(num_total_features_), nullptr);
    }
  }
  for (int col = 0; col < num_total_features_; ++col) {
    const ColumnPushHandle h = GetColumnPushHandle(col);
    if (h.target == nullptr) {
      continue;
    }
    col_info[static_cast<size_t>(col)] = {h.target, h.mapper, h.most_freq_bin, h.bin_add_offset};
    if (has_raw_) {
      col_raw_ptrs[static_cast<size_t>(col)] = h.raw_data;
      if (has_raw_double_) {
        col_raw_double_ptrs[static_cast<size_t>(col)] = h.raw_data_double;
      }
    }
  }

  std::vector<ZeroPushEntry> zero_push_entries;
  if (!feature_need_push_zeros_.empty()) {
    zero_push_entries.reserve(feature_need_push_zeros_.size());
    for (int fidx : feature_need_push_zeros_) {
      const int real_col = real_feature_idx_[static_cast<size_t>(fidx)];
      const ColumnPushHandle h = GetColumnPushHandle(real_col);
      if (h.target != nullptr) {
        const uint32_t zb = h.EncodeValue(0.0);
        if (zb != Bin::kSkipBin) {
          zero_push_entries.push_back({fidx, h.target, zb});
        }
      }
    }
  }

  const int n_threads = std::max(1, push_threads);
  const uint32_t num_total_u32 = static_cast<uint32_t>(num_total_features_);
  const CSRColInfo* col_info_ptr = col_info.data();
  const int* used_map_ptr = used_feature_map_.data();
  float* const* raw_ptrs = col_raw_ptrs.empty() ? nullptr : col_raw_ptrs.data();
  double* const* raw_double_ptrs = col_raw_double_ptrs.empty() ? nullptr : col_raw_double_ptrs.data();
  const int num_feat = num_features_;
  const bool need_zeros = !zero_push_entries.empty();

  auto dispatch = [&](auto need_zeros_tag, auto has_raw_tag) {
    constexpr bool kNeedZeros = decltype(need_zeros_tag)::value;
    constexpr bool kHasRaw = decltype(has_raw_tag)::value;
    // MSVC does not capture a name that a generic lambda uses only in an OpenMP clause
    // (C2065), so read it in the body first.
    [[maybe_unused]] const int team_threads = n_threads;
    OMP_INIT_EX();
    #pragma omp parallel num_threads(team_threads)
    {
      RowPushScratch scratch;
      (void)scratch;
      const int internal_tid = omp_get_thread_num() + tid_offset;
      #pragma omp for schedule(static)
      for (int32_t i = 0; i < nrow; ++i) {
        OMP_LOOP_EX_BEGIN();
        const data_size_t row_idx = start_row + i;
        if constexpr (kNeedZeros) {
          scratch.Prepare(num_feat);
        }
        const int64_t start = static_cast<int64_t>(indptr[i]);
        const int64_t end = static_cast<int64_t>(indptr[i + 1]);
        for (int64_t k = start; k < end; ++k) {
          const int32_t col = indices[k];
          if (static_cast<uint32_t>(col) >= num_total_u32) {
            continue;
          }
          const CSRColInfo& info = col_info_ptr[col];
          if (info.target == nullptr) {
            continue;
          }
          if constexpr (kNeedZeros) {
            scratch.Mark(used_map_ptr[col]);
          }
          const double val = static_cast<double>(data[k]);
          const uint32_t b = info.mapper->ValueToBin(val);
          if (b != info.most_freq_bin) {
            info.target->Push(internal_tid, row_idx, b + info.bin_add_offset);
          }
          if constexpr (kHasRaw) {
            float* raw = raw_ptrs[col];
            if (raw != nullptr) {
              raw[row_idx] = static_cast<float>(val);
            }
            if (raw_double_ptrs != nullptr) {
              double* raw_d = raw_double_ptrs[col];
              if (raw_d != nullptr) {
                raw_d[row_idx] = val;
              }
            }
          }
        }
        if constexpr (kNeedZeros) {
          for (const auto& zp : zero_push_entries) {
            if (!scratch.IsMarked(zp.feature_idx)) {
              zp.target->Push(internal_tid, row_idx, zp.zero_bin);
            }
          }
        }
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  };

  if (!need_zeros && !has_raw_) {
    dispatch(std::false_type{}, std::false_type{});
  } else if (need_zeros && !has_raw_) {
    dispatch(std::true_type{}, std::false_type{});
  } else if (!need_zeros && has_raw_) {
    dispatch(std::false_type{}, std::true_type{});
  } else {
    dispatch(std::true_type{}, std::true_type{});
  }
}

template void Dataset::PushCSRRows<int32_t, float>(const int32_t* indptr, const int32_t* indices,
                                                   const float* data, int32_t nrow,
                                                   data_size_t start_row, int push_threads,
                                                   int tid_offset);
template void Dataset::PushCSRRows<int64_t, float>(const int64_t* indptr, const int32_t* indices,
                                                   const float* data, int32_t nrow,
                                                   data_size_t start_row, int push_threads,
                                                   int tid_offset);
template void Dataset::PushCSRRows<int32_t, double>(const int32_t* indptr, const int32_t* indices,
                                                    const double* data, int32_t nrow,
                                                    data_size_t start_row, int push_threads,
                                                    int tid_offset);
template void Dataset::PushCSRRows<int64_t, double>(const int64_t* indptr, const int32_t* indices,
                                                    const double* data, int32_t nrow,
                                                    data_size_t start_row, int push_threads,
                                                    int tid_offset);

#ifdef USE_CUDA
void Dataset::MaterializeStagedEFBForHostPush(
    const std::vector<uint32_t>* gpu_collided_groups,
    bool clear_non_collided_bins) {
  if (num_groups_ <= 0) {
    return;
  }
  bool any_pending = false;
  for (int g = 0; g < num_groups_; ++g) {
    if (feature_groups_[g]->efb_verify_pending()) {
      any_pending = true;
      break;
    }
  }
  if (!any_pending && !clear_non_collided_bins) {
    return;
  }
  if (gpu_collided_groups != nullptr) {
    CHECK_EQ(static_cast<int>(gpu_collided_groups->size()), num_groups_);
    // Colliding bundles will eject features and change group numbering, so
    // any pre-ejection GPU verify capture no longer maps 1:1 to final groups.
    gpu_bin_verify_data_.clear();
    gpu_bin_verify_data_.shrink_to_fit();
  }
  const int outer_num_threads = OMP_NUM_THREADS();
  OMP_INIT_EX();
  #pragma omp parallel num_threads(outer_num_threads)
  {
    // Staging bins are temporary and discarded in FinishLoad: never pin them.
    FLC_config_::ScopedPinHostAllocs pin_guard(false);
    #pragma omp for schedule(dynamic)
    for (int g = 0; g < num_groups_; ++g) {
      OMP_LOOP_EX_BEGIN();
      if (feature_groups_[g]->efb_verify_pending()) {
        if (gpu_collided_groups == nullptr ||
            (*gpu_collided_groups)[static_cast<size_t>(g)] != 0u) {
          feature_groups_[g]->ConvertPendingEFBToStaged(
              num_data_, stage_efb_enable_sparse_, outer_num_threads);
        } else {
          feature_groups_[g]->ClearPendingEFBVerify();
          if (clear_non_collided_bins) {
            feature_groups_[g]->ZeroBinDataForReplay();
          }
        }
      } else if (clear_non_collided_bins) {
        feature_groups_[g]->ZeroBinDataForReplay();
      }
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
}
#endif  // USE_CUDA

void Dataset::FinishLoad() {
  if (is_finish_load_) {
    return;
  }
  if (num_groups_ > 0) {
    // Multi-val (and staged EFB) groups parallelize across their sub-features internally;
    // run them outside the parallel region so OpenMP does not serialize their inner loop.
    bool has_staged_efb = false;
    for (int i = 0; i < num_groups_; ++i) {
      // Every optimistically deferred EFB bundle must have been verified either
      // on the GPU (zero collisions) or materialized for host staging above.
      CHECK(!feature_groups_[i]->efb_verify_pending());
      if (feature_groups_[i]->UseMultiBinForPush()) {
        feature_groups_[i]->FinishLoad();
        if (feature_groups_[i]->efb_stage_separate()) {
          has_staged_efb = true;
        }
      }
    }
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic)
    for (int i = 0; i < num_groups_; ++i) {
      OMP_LOOP_EX_BEGIN();
      if (!feature_groups_[i]->UseMultiBinForPush()) {
        feature_groups_[i]->FinishLoad();
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();

    if (has_staged_efb) {
      // Verify staged single-value EFB bundles in parallel over all num_data_ rows (#634).
      std::vector<int> staged_groups;
      for (int g = 0; g < num_groups_; ++g) {
        if (feature_groups_[g]->efb_stage_separate()) {
          staged_groups.push_back(g);
        }
      }
      struct StagedResult {
        std::vector<std::unique_ptr<FeatureGroup>> ejected_groups;
        std::vector<int> kept_subs;
        std::vector<int> ejected_subs;
      };
      std::vector<StagedResult> staged_results(static_cast<size_t>(num_groups_));
      [[maybe_unused]] const int verify_threads = OMP_NUM_THREADS();
      const int num_staged = static_cast<int>(staged_groups.size());
#ifdef USE_CUDA
      const bool should_pin_verify =
          ShouldPinHostBins(static_cast<size_t>(num_groups_), num_data_);
      const bool huge_pages_verify =
          ShouldUseHugePageHostBins(should_pin_verify, device_type_, gpu_device_id_, num_data_);
#endif  // USE_CUDA
      if (num_staged == 1) {
#ifdef USE_CUDA
        FLC_config_::ScopedPinHostAllocs pin_guard(should_pin_verify, huge_pages_verify);
#endif  // USE_CUDA
        const int g = staged_groups[0];
        auto& res = staged_results[static_cast<size_t>(g)];
        feature_groups_[g]->FinalizeStagedEFBBundle(
            num_data_, force_dense_efb_output_,
            &res.ejected_groups, &res.kept_subs, &res.ejected_subs);
      } else {
        OMP_INIT_EX();
        #pragma omp parallel num_threads(verify_threads)
        {
#ifdef USE_CUDA
          FLC_config_::ScopedPinHostAllocs pin_guard(should_pin_verify, huge_pages_verify);
#endif  // USE_CUDA
          #pragma omp for schedule(dynamic)
          for (int idx = 0; idx < num_staged; ++idx) {
            OMP_LOOP_EX_BEGIN();
            const int g = staged_groups[idx];
            auto& res = staged_results[static_cast<size_t>(g)];
            feature_groups_[g]->FinalizeStagedEFBBundle(
                num_data_, force_dense_efb_output_,
                &res.ejected_groups, &res.kept_subs, &res.ejected_subs);
            OMP_LOOP_EX_END();
          }
        }
        OMP_THROW_EX();
      }

      std::vector<std::unique_ptr<FeatureGroup>> new_groups;
      std::vector<std::vector<int>> new_group_old_fidx;
      new_groups.reserve(static_cast<size_t>(num_groups_));
      new_group_old_fidx.reserve(static_cast<size_t>(num_groups_));
      int total_ejected = 0;
      for (int g = 0; g < num_groups_; ++g) {
        const int f_start = group_feature_start_[g];
        const int f_cnt = group_feature_cnt_[g];
        auto& res = staged_results[static_cast<size_t>(g)];
        if (res.kept_subs.empty()) {
          std::vector<int> old_fidxs;
          old_fidxs.reserve(static_cast<size_t>(f_cnt));
          for (int sub = 0; sub < f_cnt; ++sub) {
            old_fidxs.push_back(f_start + sub);
          }
          new_groups.emplace_back(std::move(feature_groups_[g]));
          new_group_old_fidx.emplace_back(std::move(old_fidxs));
          continue;
        }
        std::vector<int> kept_old_fidxs;
        kept_old_fidxs.reserve(res.kept_subs.size());
        for (int sub : res.kept_subs) {
          kept_old_fidxs.push_back(f_start + sub);
        }
        new_groups.emplace_back(std::move(feature_groups_[g]));
        new_group_old_fidx.emplace_back(std::move(kept_old_fidxs));
        for (size_t e = 0; e < res.ejected_groups.size(); ++e) {
          new_groups.emplace_back(std::move(res.ejected_groups[e]));
          new_group_old_fidx.push_back({f_start + res.ejected_subs[e]});
          ++total_ejected;
        }
      }
      Log::Debug("Verified %zu staged EFB bundle(s) across %d rows (%d feature(s) ejected).",
                 staged_groups.size(), num_data_, total_ejected);
      feature_groups_ = std::move(new_groups);
      if (total_ejected > 0) {
        Log::Info("Feature bundling split %d feature(s) with out-of-sample "
                  "collisions into separate exact groups.", total_ejected);
        const std::vector<int> old_real_feature_idx = real_feature_idx_;
        const std::vector<int> old_numeric_feature_map = numeric_feature_map_;
        std::vector<std::vector<float>> old_raw_data;
        if (has_raw_ && !raw_data_.empty()) {
          old_raw_data = std::move(raw_data_);
          raw_data_.resize(old_raw_data.size());
        }
        std::vector<std::vector<double>> old_raw_data_double;
        if (has_raw_double_ && !raw_data_double_.empty()) {
          old_raw_data_double = std::move(raw_data_double_);
          raw_data_double_.resize(old_raw_data_double.size());
        }
        num_groups_ = static_cast<int>(feature_groups_.size());
        group_feature_start_.resize(num_groups_);
        group_feature_cnt_.resize(num_groups_);
        group_bin_boundaries_.clear();
        uint64_t num_total_bin = 0;
        group_bin_boundaries_.push_back(num_total_bin);
        used_feature_map_.assign(num_total_features_, -1);
        feature_need_push_zeros_.clear();
        numeric_feature_map_.assign(num_features_, -1);
        num_numeric_features_ = 0;
        int cur_fidx = 0;
        for (int g = 0; g < num_groups_; ++g) {
          const auto& old_fidxs = new_group_old_fidx[static_cast<size_t>(g)];
          const int cnt = static_cast<int>(old_fidxs.size());
          group_feature_start_[g] = cur_fidx;
          group_feature_cnt_[g] = cnt;
          for (int sub = 0; sub < cnt; ++sub) {
            const int old_fidx = old_fidxs[static_cast<size_t>(sub)];
            const int real_fidx = old_real_feature_idx[static_cast<size_t>(old_fidx)];
            used_feature_map_[real_fidx] = cur_fidx;
            real_feature_idx_[cur_fidx] = real_fidx;
            feature2group_[cur_fidx] = g;
            feature2subfeature_[cur_fidx] = sub;
            const BinMapper* mapper = feature_groups_[g]->bin_mappers_[sub].get();
            if (mapper->GetDefaultBin() != mapper->GetMostFreqBin()) {
              feature_need_push_zeros_.push_back(cur_fidx);
            }
            if (mapper->bin_type() == BinType::NumericalBin) {
              if (!old_raw_data.empty()) {
                const int old_num_idx = old_numeric_feature_map[static_cast<size_t>(old_fidx)];
                CHECK_GE(old_num_idx, 0);
                raw_data_[static_cast<size_t>(num_numeric_features_)] =
                    std::move(old_raw_data[static_cast<size_t>(old_num_idx)]);
              }
              if (!old_raw_data_double.empty()) {
                const int old_num_idx = old_numeric_feature_map[static_cast<size_t>(old_fidx)];
                CHECK_GE(old_num_idx, 0);
                raw_data_double_[static_cast<size_t>(num_numeric_features_)] =
                    std::move(old_raw_data_double[static_cast<size_t>(old_num_idx)]);
              }
              numeric_feature_map_[cur_fidx] = num_numeric_features_;
              ++num_numeric_features_;
            }
            ++cur_fidx;
          }
          num_total_bin += feature_groups_[g]->num_total_bin_;
          group_bin_boundaries_.push_back(num_total_bin);
        }
        CHECK_EQ(cur_fidx, num_features_);
      }
    }
  }
  metadata_.FinishLoad();

  #ifdef USE_CUDA
  if (!gpu_bin_verify_data_.empty()) {
    // FALCATA_GPU_CONSTRUCT_VERIFY=1: the GPU binner captured its result and
    // the host path ran as usual; the final storage must be byte-identical
    int num_bad_groups = 0;
    for (int i = 0; i < num_groups_; ++i) {
      const std::vector<uint8_t>& expected = gpu_bin_verify_data_[i];
      if (expected.empty()) {
        continue;
      }
      const void* actual = feature_groups_[i]->bin_data_->get_data();
      if (std::memcmp(expected.data(), actual, expected.size()) != 0) {
        ++num_bad_groups;
        if (num_bad_groups <= 5) {
          Log::Warning("GPU construct verify: group %d bins differ from the "
                       "host path", i);
        }
      }
    }
    const int num_verified = static_cast<int>(gpu_bin_verify_data_.size());
    gpu_bin_verify_data_.clear();
    gpu_bin_verify_data_.shrink_to_fit();
    if (num_bad_groups > 0) {
      Log::Fatal("GPU construct verify: %d of %d groups differ from the host "
                 "path", num_bad_groups, num_verified);
    }
    Log::Info("GPU construct verify: %d groups byte-identical to the host "
              "path", num_verified);
  }
  #endif  // USE_CUDA

  #ifdef USE_CUDA
  // Columns upload on first use (EnsureCUDAColumnData). Metadata is small
  // and several call sites read it without touching columns, so it stays
  // eager.
  ReleaseCUDAColumnData();
  if (device_type_ == std::string("cuda")) {
    metadata_.CreateCUDAMetadata(gpu_device_id_);
  }
  #endif  // USE_CUDA
  is_finish_load_ = true;
}

void PushDataToMultiValBin(
    data_size_t num_data, const std::vector<uint32_t> most_freq_bins,
    const std::vector<uint32_t> offsets,
    std::vector<std::vector<std::unique_ptr<BinIterator>>>* iters,
    MultiValBin* ret) {
  Common::FunctionTimer fun_time("Dataset::PushDataToMultiValBin",
                                 global_timer);
  const int num_threads = std::max<int>(1, static_cast<int>(iters->size()));
  if (ret->IsSparse()) {
    Threading::ForWithNumThreads<data_size_t>(
        num_threads, 0, num_data, 1024, [&](int tid, data_size_t start, data_size_t end) {
          std::vector<uint32_t> cur_data;
          cur_data.reserve(most_freq_bins.size());
          for (size_t j = 0; j < most_freq_bins.size(); ++j) {
            (*iters)[tid][j]->Reset(start);
          }
          for (data_size_t i = start; i < end; ++i) {
            cur_data.clear();
            for (size_t j = 0; j < most_freq_bins.size(); ++j) {
              // for sparse multi value bin, we store the feature bin values with offset added
              auto cur_bin = (*iters)[tid][j]->Get(i);
              if (cur_bin == most_freq_bins[j]) {
                continue;
              }
              cur_bin += offsets[j];
              if (most_freq_bins[j] == 0) {
                cur_bin -= 1;
              }
              cur_data.push_back(cur_bin);
            }
            ret->PushOneRow(tid, i, cur_data);
          }
        });
  } else {
    Threading::ForWithNumThreads<data_size_t>(
        num_threads, 0, num_data, 1024, [&](int tid, data_size_t start, data_size_t end) {
          std::vector<uint32_t> cur_data(most_freq_bins.size(), 0);
          for (size_t j = 0; j < most_freq_bins.size(); ++j) {
            (*iters)[tid][j]->Reset(start);
          }
          for (data_size_t i = start; i < end; ++i) {
            for (size_t j = 0; j < most_freq_bins.size(); ++j) {
              // for dense multi value bin, the feature bin values without offsets are used
              auto cur_bin = (*iters)[tid][j]->Get(i);
              cur_data[j] = cur_bin;
            }
            ret->PushOneRow(tid, i, cur_data);
          }
        });
  }
}

// A sparse multi-value bin picks its row index type (uint16/uint32/size_t) from the sparse rate of
// the bin-construction SAMPLE. When the sample underestimates the entries (a small
// bin_construct_sample_cnt, or a sample that missed the dense part of a column), the pushed
// entries do not fit: rebuild once, sized from the exact count.
void RebuildIfIndexTooNarrow(data_size_t num_data, const std::vector<uint32_t>& most_freq_bins,
                             const std::vector<uint32_t>& offsets,
                             std::vector<std::vector<std::unique_ptr<BinIterator>>>* iters,
                             std::unique_ptr<MultiValBin>* bin) {
  uint64_t num_entries = 0;
  if ((*bin)->PushedEntriesFit(&num_entries)) {
    return;
  }
  const double per_row = static_cast<double>(num_entries) / std::max<data_size_t>(1, num_data);
  Log::Debug("Sparse multi-value bin: %s entries outgrow the estimated index type, rebuilding",
             std::to_string(num_entries).c_str());
  bin->reset(MultiValBin::CreateMultiValSparseBin(num_data, (*bin)->num_bin(), per_row));
  PushDataToMultiValBin(num_data, most_freq_bins, offsets, iters, bin->get());
}

MultiValBin* Dataset::GetMultiBinFromSparseFeatures(const std::vector<uint32_t>& offsets) const {
  Common::FunctionTimer fun_time("Dataset::GetMultiBinFromSparseFeatures",
                                 global_timer);
  int multi_group_id = -1;
  for (int i = 0; i < num_groups_; ++i) {
    if (feature_groups_[i]->is_multi_val_) {
      if (multi_group_id < 0) {
        multi_group_id = i;
      } else {
        Log::Fatal("Bug. There should be only one multi-val group.");
      }
    }
  }
  if (multi_group_id < 0) {
    return nullptr;
  }
  const int num_feature = feature_groups_[multi_group_id]->num_feature_;
  const ScopedOmpPinCurrent pin_guard;
  const int num_threads = OMP_NUM_THREADS();

  std::vector<std::vector<std::unique_ptr<BinIterator>>> iters(num_threads);
  std::vector<uint32_t> most_freq_bins;
  double sum_sparse_rate = 0;
  for (int i = 0; i < num_feature; ++i) {
#pragma omp parallel for num_threads(num_threads) schedule(static, 1)
    for (int tid = 0; tid < num_threads; ++tid) {
      iters[tid].emplace_back(
          feature_groups_[multi_group_id]->SubFeatureIterator(i));
    }
    most_freq_bins.push_back(
        feature_groups_[multi_group_id]->bin_mappers_[i]->GetMostFreqBin());
    sum_sparse_rate +=
        feature_groups_[multi_group_id]->bin_mappers_[i]->sparse_rate();
  }
  sum_sparse_rate /= num_feature;
  Log::Debug("Dataset::GetMultiBinFromSparseFeatures: sparse rate %f",
             sum_sparse_rate);
  std::unique_ptr<MultiValBin> ret;
  ret.reset(MultiValBin::CreateMultiValBin(num_data_, offsets.back(),
                                           num_feature, sum_sparse_rate, offsets));
  PushDataToMultiValBin(num_data_, most_freq_bins, offsets, &iters, ret.get());
  RebuildIfIndexTooNarrow(num_data_, most_freq_bins, offsets, &iters, &ret);
  ret->FinishLoad();
  return ret.release();
}

MultiValBin* Dataset::GetMultiBinFromAllFeatures(const std::vector<uint32_t>& offsets,
                                                 double sparse_threshold) const {
  Common::FunctionTimer fun_time("Dataset::GetMultiBinFromAllFeatures",
                                 global_timer);
  const ScopedOmpPinCurrent pin_guard;
  const int num_threads = OMP_NUM_THREADS();
  double sum_dense_ratio = 0;

  std::unique_ptr<MultiValBin> ret;
  std::vector<std::vector<std::unique_ptr<BinIterator>>> iters(num_threads);
  std::vector<uint32_t> most_freq_bins;
  int ncol = 0;
  for (int gid = 0; gid < num_groups_; ++gid) {
    if (feature_groups_[gid]->is_multi_val_) {
      ncol += feature_groups_[gid]->num_feature_;
    } else {
      ++ncol;
    }
    for (int fid = 0; fid < feature_groups_[gid]->num_feature_; ++fid) {
      const auto& bin_mapper = feature_groups_[gid]->bin_mappers_[fid];
      sum_dense_ratio += 1.0f - bin_mapper->sparse_rate();
    }
  }
  sum_dense_ratio /= ncol;
  for (int gid = 0; gid < num_groups_; ++gid) {
    if (feature_groups_[gid]->is_multi_val_) {
      for (int fid = 0; fid < feature_groups_[gid]->num_feature_; ++fid) {
        const auto& bin_mapper = feature_groups_[gid]->bin_mappers_[fid];
        most_freq_bins.push_back(bin_mapper->GetMostFreqBin());
#pragma omp parallel for num_threads(num_threads) schedule(static, 1)
        for (int tid = 0; tid < num_threads; ++tid) {
          iters[tid].emplace_back(
              feature_groups_[gid]->SubFeatureIterator(fid));
        }
      }
    } else {
      most_freq_bins.push_back(0);
      for (int tid = 0; tid < num_threads; ++tid) {
        iters[tid].emplace_back(feature_groups_[gid]->FeatureGroupIterator());
      }
    }
  }
  CHECK(static_cast<int>(most_freq_bins.size()) == ncol);
  Log::Debug("Dataset::GetMultiBinFromAllFeatures: sparse rate %f",
             1.0 - sum_dense_ratio);
  ret.reset(MultiValBin::CreateMultiValBin(
      num_data_, offsets.back(), static_cast<int>(most_freq_bins.size()),
      1.0 - sum_dense_ratio, offsets, sparse_threshold));
  PushDataToMultiValBin(num_data_, most_freq_bins, offsets, &iters, ret.get());
  RebuildIfIndexTooNarrow(num_data_, most_freq_bins, offsets, &iters, &ret);
  ret->FinishLoad();
  return ret.release();
}

namespace {
// cuda_plan key dense_rowdata: the dense row-wise bin is taken while it needs at most this share of the device's TOTAL
// memory (the training matrix is one of several per-tree device buffers: compact views, histograms, partitions).
// Total, not free, memory: the layout must not depend on what else runs on the GPU.
constexpr double kDenseRowDataMaxDeviceShare = 0.25;
}  // namespace

double Dataset::DenseRowWiseBytes(int64_t num_rows) const {
  int max_num_bin = 0;
  int64_t num_columns = 0;
  for (int gid = 0; gid < num_groups_; ++gid) {
    const FeatureGroup* group = feature_groups_[gid].get();
    if (group->is_multi_val_) {
      num_columns += group->num_feature_;
      for (int fid = 0; fid < group->num_feature_; ++fid) {
        max_num_bin = std::max(max_num_bin, group->bin_mappers_[fid]->num_bin());
      }
    } else {
      num_columns += 1;
      max_num_bin = std::max(max_num_bin, group->num_total_bin_);
    }
  }
  const double value_bytes = max_num_bin <= 256 ? 1.0 : (max_num_bin <= 65536 ? 2.0 : 4.0);
  return static_cast<double>(num_rows) * static_cast<double>(num_columns) * value_bytes;
}

bool Dataset::DenseRowDataFits(double dense_bytes, size_t device_total_memory) {
  return device_total_memory > 0 &&
         dense_bytes <= kDenseRowDataMaxDeviceShare * static_cast<double>(device_total_memory);
}

size_t Dataset::DeviceTotalMemory(int device_id) {
#ifdef USE_CUDA
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return prop.totalGlobalMem;
#else
  (void)device_id;
  return 0;
#endif  // USE_CUDA
}

double Dataset::RowWiseSparseThreshold(bool use_quantized_grad, bool is_cuda_tree_learner) const {
  const double host_threshold = MultiValBin::multi_val_bin_sparse_threshold;
#ifdef USE_CUDA
  // cuda_plan key dense_rowdata: the GPU's batched level, device-tree, and oblivious kernels read the dense
  // row-wise bin and skip the host MultiValSparseBin build (CUDARowData transposes directly on device from
  // CUDAColumnData); the sparse row-wise bin forces a costly host MultiValSparseBin construction and per-leaf
  // sparse histogram kernels on datasets with average sparse_rate >= 0.25.
  // - Quantized training (integer histograms) stays dense at any sparse_rate while the dense bin fits within
  //   kDenseRowDataMaxDeviceShare of total device memory.
  // - Non-quantized training uses dense up to kNonQuantDenseRowDataSparseThreshold (0.65 average sparse_rate,
  //   i.e. share of rows in each feature's most frequent bin, near the CSR vs dense memory/bandwidth crossover)
  //   while the dense bin fits; genuinely sparse matrices (average sparse_rate >= 0.65) keep the sparse row-wise
  //   bin so non-quantized histograms do not scan mostly default-bin entries.
  static constexpr double kNonQuantDenseRowDataSparseThreshold = 0.65;
  if (!is_cuda_tree_learner || device_type_ != std::string("cuda") ||
      !FalcataPlan::Get().dense_rowdata) {
    return host_threshold;
  }
  // One GPU: this Dataset's rows on the total memory of this Dataset's gpu_device_id_ (unreadable memory: 0, the
  // sparse bin). Multi-GPU ranks: the outcome decided once for the whole training (NCCLGBDT::Init ->
  // SetDenseRowDataFits), because every rank must lay out the same row-wise bin: the histogram all-reduce
  // exchanges num_total_bin_ values per rank, and the dense and sparse layouts run different collective sequences
  // (batched level flow vs per-leaf).
  const bool fits = dense_rowdata_fits_ >= 0
      ? dense_rowdata_fits_ == 1
      : DenseRowDataFits(DenseRowWiseBytes(num_data_), DeviceTotalMemory(gpu_device_id_ >= 0 ? gpu_device_id_ : 0));
  if (fits) {
    return use_quantized_grad ? std::numeric_limits<double>::infinity()
                              : std::max(host_threshold, kNonQuantDenseRowDataSparseThreshold);
  }
#else
  (void)use_quantized_grad;
  (void)is_cuda_tree_learner;
#endif  // USE_CUDA
  return host_threshold;
}

#ifdef USE_CUDA
bool Dataset::CanSkipHostMultiValBinForCUDA(double row_wise_sparse_threshold) const {
  if (!FalcataPlan::Get().fast_rowdata) {
    return false;
  }
  if (FalcataVerifyEnabled()) {
    // verification needs the multi-val bin path as the reference
    return false;
  }
  // CUDARowData's fast build handles dense non-multi-val groups only, and the
  // skip is valid only when GetMultiBinFromAllFeatures would produce a dense
  // multi-val bin; replicate its sparsity decision exactly
  double sum_dense_ratio = 0;
  int ncol = 0;
  for (int gid = 0; gid < num_groups_; ++gid) {
    if (feature_groups_[gid]->is_multi_val_) {
      return false;
    }
    ++ncol;
    for (int fid = 0; fid < feature_groups_[gid]->num_feature_; ++fid) {
      sum_dense_ratio += 1.0f - feature_groups_[gid]->bin_mappers_[fid]->sparse_rate();
    }
    uint8_t bit_type = 0;
    bool is_sparse = false;
    BinIterator* bin_iterator = nullptr;
    GetColWiseData(gid, -1, &bit_type, &is_sparse, &bin_iterator);
    if (bin_iterator != nullptr) {
      delete bin_iterator;
    }
    if (is_sparse) {
      return false;
    }
  }
  sum_dense_ratio /= ncol;
  return (1.0 - sum_dense_ratio) < row_wise_sparse_threshold;
}
#endif  // USE_CUDA

namespace {
// Test seam for Dataset::GetShareStates timing branch: 0 = measure, 1 = force col-wise, 2 = force row-wise.
std::atomic<int> g_share_state_timing_override{0};
}  // namespace

void Dataset::SetShareStateTimingOverrideForTest(int mode) {
  g_share_state_timing_override.store(mode, std::memory_order_relaxed);
}

template <bool USE_QUANT_GRAD, int HIST_BITS>
TrainingShareStates* Dataset::GetShareStates(
    score_t* gradients, score_t* hessians,
    const std::vector<int8_t>& is_feature_used, bool is_constant_hessian,
    bool force_col_wise, bool force_row_wise,
    const int num_grad_quant_bins, bool is_cuda_tree_learner,
    bool deterministic) const {
  Common::FunctionTimer fun_timer("Dataset::TestMultiThreadingMethod",
                                  global_timer);
  // one row-wise layout decision for the offsets, the host bin and the skip below (cuda_plan key dense_rowdata)
  const double row_wise_sparse_threshold = RowWiseSparseThreshold(USE_QUANT_GRAD, is_cuda_tree_learner);
  if (force_col_wise && force_row_wise) {
    Log::Fatal(
        "Cannot set both of `force_col_wise` and `force_row_wise` to `true` at "
        "the same time");
  }
  if (num_groups_ <= 0) {
    TrainingShareStates* share_state = new TrainingShareStates();
    share_state->is_col_wise = true;
    share_state->is_constant_hessian = is_constant_hessian;
    return share_state;
  }
  // When deterministic=true on CPU and neither explicit layout is set, choose
  // col-wise directly without running the timing test.
  if (force_col_wise || (!is_cuda_tree_learner && deterministic && !force_row_wise)) {
    if (!force_col_wise) {
      Log::Info(
          "deterministic=true: choosing col-wise multi-threading without timing test "
          "(set `force_col_wise=true` or `force_row_wise=true` to override).");
    }
    TrainingShareStates* share_state = new TrainingShareStates();
    std::vector<uint32_t> offsets;
    share_state->CalcBinOffsets(
      feature_groups_, &offsets, true);
    share_state->SetMultiValBin(GetMultiBinFromSparseFeatures(offsets),
      num_data_, feature_groups_, false, true, num_grad_quant_bins);
    share_state->is_col_wise = true;
    share_state->is_constant_hessian = is_constant_hessian;
    return share_state;
  } else if (force_row_wise) {
    TrainingShareStates* share_state = new TrainingShareStates();
    std::vector<uint32_t> offsets;
    share_state->CalcBinOffsets(
      feature_groups_, &offsets, false, row_wise_sparse_threshold);
    #ifdef USE_CUDA
    // On the CUDA path the host multi-val bin exists only to feed
    // CUDARowData::Init, which can build the row-wise data directly from the
    // column bins; skip the expensive (and memory-hungry) host build then.
    const bool skip_multi_val_bin = is_cuda_tree_learner &&
      device_type_ == std::string("cuda") && CanSkipHostMultiValBinForCUDA(row_wise_sparse_threshold);
    if (skip_multi_val_bin) {
      Log::Debug("Dataset::GetShareStates: skipping host multi-val bin build for CUDA (disable with FALCATA_FAST_ROWDATA=0)");
    } else {
      share_state->SetMultiValBin(GetMultiBinFromAllFeatures(offsets, row_wise_sparse_threshold), num_data_,
        feature_groups_, false, false, num_grad_quant_bins);
    }
    #else
    (void)is_cuda_tree_learner;
    share_state->SetMultiValBin(GetMultiBinFromAllFeatures(offsets, row_wise_sparse_threshold), num_data_,
      feature_groups_, false, false, num_grad_quant_bins);
    #endif  // USE_CUDA
    share_state->is_col_wise = false;
    share_state->is_constant_hessian = is_constant_hessian;
    return share_state;
  } else {
    std::unique_ptr<TrainingShareStates> col_wise_state;
    std::unique_ptr<TrainingShareStates> row_wise_state;
    col_wise_state.reset(new TrainingShareStates());
    row_wise_state.reset(new TrainingShareStates());

    std::chrono::duration<double, std::milli> col_wise_init_time, row_wise_init_time;
    auto start_time = std::chrono::steady_clock::now();
    std::vector<uint32_t> col_wise_offsets;
    col_wise_state->CalcBinOffsets(feature_groups_, &col_wise_offsets, true);
    col_wise_state->SetMultiValBin(GetMultiBinFromSparseFeatures(col_wise_offsets), num_data_,
      feature_groups_, false, true, num_grad_quant_bins);
    col_wise_init_time = std::chrono::steady_clock::now() - start_time;

    start_time = std::chrono::steady_clock::now();
    std::vector<uint32_t> row_wise_offsets;
    row_wise_state->CalcBinOffsets(feature_groups_, &row_wise_offsets, false, row_wise_sparse_threshold);
    row_wise_state->SetMultiValBin(GetMultiBinFromAllFeatures(row_wise_offsets, row_wise_sparse_threshold), num_data_,
      feature_groups_, false, false, num_grad_quant_bins);
    row_wise_init_time = std::chrono::steady_clock::now() - start_time;

    uint64_t max_total_bin = std::max<uint64_t>(row_wise_state->num_hist_total_bin(),
      col_wise_state->num_hist_total_bin());
    std::vector<hist_t, Common::AlignmentAllocator<hist_t, kAlignedSize>>
        hist_data(max_total_bin * 2);

    Log::Debug(
      "init for col-wise cost %f seconds, init for row-wise cost %f seconds",
      col_wise_init_time.count() * 1e-3, row_wise_init_time.count() * 1e-3);

    col_wise_state->is_col_wise = true;
    col_wise_state->is_constant_hessian = is_constant_hessian;
    InitTrain(is_feature_used, col_wise_state.get());
    row_wise_state->is_col_wise = false;
    row_wise_state->is_constant_hessian = is_constant_hessian;
    InitTrain(is_feature_used, row_wise_state.get());
    std::chrono::duration<double, std::milli> col_wise_time, row_wise_time;
    start_time = std::chrono::steady_clock::now();
    ConstructHistograms<USE_QUANT_GRAD, HIST_BITS>(is_feature_used, nullptr, num_data_, gradients,
                        hessians, gradients, hessians, col_wise_state.get(),
                        hist_data.data());
    col_wise_time = std::chrono::steady_clock::now() - start_time;
    start_time = std::chrono::steady_clock::now();
    ConstructHistograms<USE_QUANT_GRAD, HIST_BITS>(is_feature_used, nullptr, num_data_, gradients,
                        hessians, gradients, hessians, row_wise_state.get(),
                        hist_data.data());
    row_wise_time = std::chrono::steady_clock::now() - start_time;

    const int timing_override = g_share_state_timing_override.load(std::memory_order_relaxed);
    const bool choose_col_wise =
        (timing_override == 1) ? true
        : (timing_override == 2) ? false
        : (col_wise_time < row_wise_time);
    if (choose_col_wise) {
      auto overhead_cost = row_wise_init_time + row_wise_time + col_wise_time;
      Log::Info(
          "Auto-choosing col-wise multi-threading, the overhead of testing was "
          "%f seconds.\n"
          "You can set `force_col_wise=true` to remove the overhead.",
          overhead_cost.count() * 1e-3);
      return col_wise_state.release();
    } else {
      auto overhead_cost = col_wise_init_time + row_wise_time + col_wise_time;
      Log::Info(
          "Auto-choosing row-wise multi-threading, the overhead of testing was "
          "%f seconds.\n"
          "You can set `force_row_wise=true` to remove the overhead.\n"
          "And if memory is not enough, you can set `force_col_wise=true`.",
          overhead_cost.count() * 1e-3);
      if (row_wise_state->IsSparseRowwise()) {
        Log::Debug("Using Sparse Multi-Val Bin");
      } else {
        Log::Debug("Using Dense Multi-Val Bin");
      }
      return row_wise_state.release();
    }
  }
}

template TrainingShareStates* Dataset::GetShareStates<false, 0>(
    score_t* gradients, score_t* hessians,
    const std::vector<int8_t>& is_feature_used, bool is_constant_hessian,
    bool force_col_wise, bool force_row_wise,
    const int num_grad_quant_bins, bool is_cuda_tree_learner,
    bool deterministic) const;

template TrainingShareStates* Dataset::GetShareStates<true, 16>(
    score_t* gradients, score_t* hessians,
    const std::vector<int8_t>& is_feature_used, bool is_constant_hessian,
    bool force_col_wise, bool force_row_wise,
    const int num_grad_quant_bins, bool is_cuda_tree_learner,
    bool deterministic) const;

template TrainingShareStates* Dataset::GetShareStates<true, 32>(
    score_t* gradients, score_t* hessians,
    const std::vector<int8_t>& is_feature_used, bool is_constant_hessian,
    bool force_col_wise, bool force_row_wise,
    const int num_grad_quant_bins, bool is_cuda_tree_learner,
    bool deterministic) const;

#ifdef USE_CUDA
bool Dataset::CurrentFeatureGroupsBorrowedLocked() const {
  return feature_groups_borrowed_by_retired_ ||
         (cuda_column_data_ != nullptr && cuda_column_data_->num_aliased_host_columns() > 0);
}

void Dataset::ReclaimUnobservedAliasLocked() const {
  if (cuda_column_data_ != nullptr &&
      cuda_column_data_->num_aliased_host_columns() > 0 &&
      !cuda_column_data_->has_external_consumers()) {
    cuda_column_data_.reset(nullptr);
  }
}

void Dataset::RetireOrReclaimLocked(std::unique_ptr<CUDAColumnData>* slot) const {
  if (*slot == nullptr) {
    return;
  }
  if ((*slot)->has_external_consumers()) {
    if ((*slot)->num_aliased_host_columns() > 0) {
      feature_groups_borrowed_by_retired_ = true;
    }
    retired_cuda_column_data_.push_back(std::move(*slot));
  } else {
    slot->reset(nullptr);
  }
}

void Dataset::RetireAliasedCUDAColumnDataLocked(bool replace_feature_groups,
                                                data_size_t new_num_data,
                                                bool preserve_prefix_rows) {
  ReclaimUnobservedAliasLocked();
  if (!CurrentFeatureGroupsBorrowedLocked()) {
    return;
  }
  const size_t old_count = feature_groups_.size();
  // Build any replacement FeatureGroups and reserve retirement storage BEFORE
  // mutating ownership so an allocation failure leaves Dataset state intact.
  std::vector<std::unique_ptr<FeatureGroup>> replacement_groups;
  if (replace_feature_groups && old_count > 0) {
    const data_size_t target_rows = (new_num_data >= 0) ? new_num_data : num_data_;
    const data_size_t keep_rows = preserve_prefix_rows ? std::min(num_data_, target_rows) : 0;
    std::vector<data_size_t> prefix_indices;
    if (keep_rows > 0) {
      prefix_indices.resize(static_cast<size_t>(keep_rows));
      for (data_size_t r = 0; r < keep_rows; ++r) {
        prefix_indices[static_cast<size_t>(r)] = r;
      }
    }
    const bool should_pin = ShouldPinHostBins(old_count, target_rows);
    const bool huge_pages = ShouldUseHugePageHostBins(should_pin, device_type_, gpu_device_id_, target_rows);
    const bool use_parallel_alloc =
        !(FLC_config_::current_device == lgbm_device_cuda && should_pin);
    const int outer_num_threads = OMP_NUM_THREADS();
    replacement_groups.resize(old_count);
    OMP_INIT_EX();
#pragma omp parallel num_threads(outer_num_threads) if (use_parallel_alloc)
    {
      FLC_config_::ScopedPinHostAllocs pin_guard(should_pin, huge_pages);
#pragma omp for schedule(static)
      for (int g = 0; g < static_cast<int>(old_count); ++g) {
        OMP_LOOP_EX_BEGIN();
        const FeatureGroup* old_fg = feature_groups_[static_cast<size_t>(g)].get();
        replacement_groups[static_cast<size_t>(g)].reset(
            new FeatureGroup(*old_fg, target_rows, /*zero_init=*/preserve_prefix_rows));
        replacement_groups[static_cast<size_t>(g)]->ReservePushThreads(outer_num_threads);
        if (keep_rows > 0) {
          replacement_groups[static_cast<size_t>(g)]->CopySubrow(old_fg, prefix_indices.data(), keep_rows);
        }
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  }
  if (cuda_column_data_ != nullptr && !cuda_column_data_->has_external_consumers()) {
    cuda_column_data_.reset(nullptr);
  }
  if (cuda_column_data_ != nullptr) {
    retired_cuda_column_data_.reserve(retired_cuda_column_data_.size() + 1);
  }
  retired_feature_groups_.reserve(retired_feature_groups_.size() + old_count);

  // Commit phase (noexcept moves only): keep every CUDAColumnData and its borrowed
  // host FeatureGroup storage alive and immutable at its original address until ~Dataset()
  // (so external consumers such as InitViewOf(), CUDADataPartition, and cached
  // dense_8bit_col_ptrs_ never dangle).
  if (cuda_column_data_ != nullptr) {
    retired_cuda_column_data_.push_back(std::move(cuda_column_data_));
  }
  for (auto& fg : feature_groups_) {
    retired_feature_groups_.push_back(std::move(fg));
  }
  feature_groups_ = std::move(replacement_groups);
  feature_groups_borrowed_by_retired_ = false;
}
#endif  // USE_CUDA

void Dataset::CopyFeatureMapperFrom(const Dataset* dataset) {
#ifdef USE_CUDA
  std::lock_guard<std::mutex> cuda_lock(cuda_column_data_mutex_);
  RetireAliasedCUDAColumnDataLocked(/*replace_feature_groups=*/false, -1, false);
  RetireOrReclaimLocked(&cuda_column_data_);
  RetireOrReclaimLocked(&reusable_subrow_column_data_);
#endif  // USE_CUDA
  feature_groups_.clear();
  num_features_ = dataset->num_features_;
  num_groups_ = dataset->num_groups_;
  has_raw_ = dataset->has_raw();
  has_raw_double_ = dataset->has_raw_double();
  // numeric_feature_map_ is not copied here: CopySubrow/CopySubrowToDevice,
  // which every caller runs next, copy it with the rows.
  // copy feature bin mapper data (CopySubrow/CopySubrowToDevice overwrites all dense bins next)
  num_threads_ = dataset->num_threads();
  const ScopedOmpPinCurrent pin_guard;
  feature_groups_.resize(num_groups_);
  const int outer_num_threads = OMP_NUM_THREADS();
  [[maybe_unused]] bool use_parallel_alloc = true;
#ifdef USE_CUDA
  const bool should_pin = ShouldPinHostBins(static_cast<size_t>(num_groups_), num_data_);
  const bool huge_pages =
      ShouldUseHugePageHostBins(should_pin, dataset->device_type_, dataset->gpu_device_id_, num_data_);
  // cudaHostAlloc serializes inside the CUDA driver; avoid thread contention when pinning.
  if (FLC_config_::current_device == lgbm_device_cuda && should_pin) {
    use_parallel_alloc = false;
  }
#endif  // USE_CUDA
  OMP_INIT_EX();
  #pragma omp parallel num_threads(outer_num_threads) if (use_parallel_alloc)
  {
#ifdef USE_CUDA
    FLC_config_::ScopedPinHostAllocs pin_guard(should_pin, huge_pages);
#endif  // USE_CUDA
    #pragma omp for schedule(dynamic)
    for (int i = 0; i < num_groups_; ++i) {
      OMP_LOOP_EX_BEGIN();
      feature_groups_[i].reset(
          new FeatureGroup(*dataset->feature_groups_[i], num_data_, /*zero_init=*/false));
      feature_groups_[i]->ReservePushThreads(outer_num_threads);
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
  feature_groups_.shrink_to_fit();
  used_feature_map_ = dataset->used_feature_map_;
  num_total_features_ = dataset->num_total_features_;
  feature_names_ = dataset->feature_names_;
  label_idx_ = dataset->label_idx_;
  real_feature_idx_ = dataset->real_feature_idx_;
  feature2group_ = dataset->feature2group_;
  feature2subfeature_ = dataset->feature2subfeature_;
  group_bin_boundaries_ = dataset->group_bin_boundaries_;
  group_feature_start_ = dataset->group_feature_start_;
  group_feature_cnt_ = dataset->group_feature_cnt_;
  forced_bin_bounds_ = dataset->forced_bin_bounds_;
  feature_need_push_zeros_ = dataset->feature_need_push_zeros_;
  max_bin_ = dataset->max_bin_;
  min_data_in_bin_ = dataset->min_data_in_bin_;
  bin_construct_sample_cnt_ = dataset->bin_construct_sample_cnt_;
  use_missing_ = dataset->use_missing_;
  zero_as_missing_ = dataset->zero_as_missing_;
  parser_config_str_ = dataset->parser_config_str_;
}

void Dataset::CreateValid(const Dataset* dataset, bool force_dense, int zerocopy_cols_override) {
#ifdef USE_CUDA
  std::lock_guard<std::mutex> cuda_lock(cuda_column_data_mutex_);
  RetireAliasedCUDAColumnDataLocked(/*replace_feature_groups=*/false, -1, false);
  RetireOrReclaimLocked(&cuda_column_data_);
  RetireOrReclaimLocked(&reusable_subrow_column_data_);
#endif  // USE_CUDA
  feature_groups_.clear();
  num_features_ = dataset->num_features_;
  num_groups_ = num_features_;
  max_bin_ = dataset->max_bin_;
  min_data_in_bin_ = dataset->min_data_in_bin_;
  bin_construct_sample_cnt_ = dataset->bin_construct_sample_cnt_;
  use_missing_ = dataset->use_missing_;
  zero_as_missing_ = dataset->zero_as_missing_;
  feature2group_.clear();
  feature2subfeature_.clear();
  has_raw_ = dataset->has_raw();
  has_raw_double_ = dataset->has_raw_double();
  numeric_feature_map_ = dataset->numeric_feature_map_;
  num_numeric_features_ = dataset->num_numeric_features_;
  // copy feature bin mapper data
  feature_need_push_zeros_.clear();
  group_bin_boundaries_.clear();
  uint64_t num_total_bin = 0;
  group_bin_boundaries_.push_back(num_total_bin);
  group_feature_start_.resize(num_groups_);
  group_feature_cnt_.resize(num_groups_);
  num_threads_ = dataset->num_threads();
  const ScopedOmpPinCurrent pin_guard;
  feature_groups_.resize(num_features_);
  const int outer_num_threads = OMP_NUM_THREADS();
  [[maybe_unused]] bool use_parallel_alloc = true;
#ifdef USE_CUDA
  const bool should_pin = ShouldPinHostBins(static_cast<size_t>(num_features_), num_data_);
  const bool huge_pages =
      ShouldUseHugePageHostBins(should_pin, dataset->device_type_, dataset->gpu_device_id_, num_data_);
  // cudaHostAlloc serializes inside the CUDA driver; avoid thread contention when pinning.
  if (FLC_config_::current_device == lgbm_device_cuda && should_pin) {
    use_parallel_alloc = false;
  }
#endif  // USE_CUDA
  const bool use_force_dense = force_dense && (dataset->device_type_ == std::string("cuda"));
  OMP_INIT_EX();
  #pragma omp parallel num_threads(outer_num_threads) if (use_parallel_alloc)
  {
#ifdef USE_CUDA
    FLC_config_::ScopedPinHostAllocs pin_guard(should_pin, huge_pages);
#endif  // USE_CUDA
    #pragma omp for schedule(dynamic)
    for (int i = 0; i < num_features_; ++i) {
      OMP_LOOP_EX_BEGIN();
      std::vector<std::unique_ptr<BinMapper>> bin_mappers;
      bin_mappers.emplace_back(new BinMapper(*(dataset->FeatureBinMapper(i))));
      feature_groups_[i].reset(new FeatureGroup(&bin_mappers, num_data_, use_force_dense));
      feature_groups_[i]->ReservePushThreads(outer_num_threads);
      OMP_LOOP_EX_END();
    }
  }
  OMP_THROW_EX();
  feature2group_.reserve(num_features_);
  feature2subfeature_.reserve(num_features_);
  group_bin_boundaries_.reserve(num_features_ + 1);
  for (int i = 0; i < num_features_; ++i) {
    const BinMapper* mapper = feature_groups_[i]->bin_mappers_[0].get();
    if (mapper->GetDefaultBin() != mapper->GetMostFreqBin()) {
      feature_need_push_zeros_.push_back(i);
    }
    feature2group_.push_back(i);
    feature2subfeature_.push_back(0);
    num_total_bin += feature_groups_[i]->num_total_bin_;
    group_bin_boundaries_.push_back(num_total_bin);
    group_feature_start_[i] = i;
    group_feature_cnt_[i] = 1;
  }

  feature_groups_.shrink_to_fit();
  used_feature_map_ = dataset->used_feature_map_;
  num_total_features_ = dataset->num_total_features_;
  feature_names_ = dataset->feature_names_;
  label_idx_ = dataset->label_idx_;
  real_feature_idx_ = dataset->real_feature_idx_;
  forced_bin_bounds_ = dataset->forced_bin_bounds_;
  device_type_ = dataset->device_type_;
  gpu_device_id_ = dataset->gpu_device_id_;
  cuda_compressed_sparse_columns_ = dataset->cuda_compressed_sparse_columns_;
  cuda_zerocopy_cols_ = (zerocopy_cols_override >= 0) ? zerocopy_cols_override : dataset->cuda_zerocopy_cols_;
}

void Dataset::ReSize(data_size_t num_data) {
  if (num_data_ != num_data) {
#ifdef USE_CUDA
    std::lock_guard<std::mutex> cuda_lock(cuda_column_data_mutex_);
    ReclaimUnobservedAliasLocked();
    if (CurrentFeatureGroupsBorrowedLocked()) {
      RetireAliasedCUDAColumnDataLocked(/*replace_feature_groups=*/true, num_data, /*preserve_prefix_rows=*/true);
      num_data_ = num_data;
      return;
    }
    if (cuda_column_data_ != nullptr) {
      if (cuda_column_data_->is_copy_subrow_target()) {
        // Stash reusable CopySubrow target so a subsequent CopySubrow() keeps allocation reuse,
        // while any direct cuda_column_data() access before CopySubrow() rebuilds with the new row count.
        reusable_subrow_column_data_ = std::move(cuda_column_data_);
      } else {
        RetireOrReclaimLocked(&cuda_column_data_);
      }
    }
#endif  // USE_CUDA
    num_data_ = num_data;
    OMP_INIT_EX();
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int group = 0; group < num_groups_; ++group) {
      OMP_LOOP_EX_BEGIN();
      feature_groups_[group]->ReSize(num_data_);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }
}


void Dataset::CopySubrowHostPart(const Dataset* fullset, const data_size_t* used_indices, data_size_t num_used_indices, bool need_meta_data) {
  CHECK(fullset != this);
  CHECK_EQ(num_used_indices, num_data_);
#ifdef USE_CUDA
  std::lock_guard<std::mutex> cuda_lock(cuda_column_data_mutex_);
  if (CurrentFeatureGroupsBorrowedLocked()) {
    RetireAliasedCUDAColumnDataLocked(/*replace_feature_groups=*/true, num_data_, /*preserve_prefix_rows=*/false);
  }
#endif  // USE_CUDA

  std::vector<int> group_ids, subfeature_ids;
  group_ids.reserve(num_features_);
  subfeature_ids.reserve(num_features_);
  for (int group = 0; group < num_groups_; ++group) {
    if (fullset->IsMultiGroup(group)) {
      for (int sub_feature = 0; sub_feature <
          fullset->feature_groups_[group]->num_feature_; ++sub_feature) {
        group_ids.emplace_back(group);
        subfeature_ids.emplace_back(sub_feature);
      }
    } else {
      group_ids.emplace_back(group);
      subfeature_ids.emplace_back(-1);
    }
  }
  int num_copy_tasks = static_cast<int>(group_ids.size());

  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic)
  for (int task_id = 0; task_id < num_copy_tasks; ++task_id) {
    OMP_LOOP_EX_BEGIN();
    int group = group_ids[task_id];
    int subfeature = subfeature_ids[task_id];
    feature_groups_[group]->CopySubrowByCol(fullset->feature_groups_[group].get(),
                                            used_indices, num_used_indices, subfeature);
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  if (need_meta_data) {
    metadata_.Init(fullset->metadata_, used_indices, num_used_indices);
  }
  is_finish_load_ = true;
  numeric_feature_map_ = fullset->numeric_feature_map_;
  num_numeric_features_ = fullset->num_numeric_features_;
  if (has_raw_) {
    has_raw_double_ = fullset->has_raw_double_;
    ResizeRaw(num_used_indices);
    // feature-major: each thread writes a contiguous stretch of one column
    // and gathers from the matching (sorted-index) source column; one team
    // for all features (bagging and GOSS call this every iteration)
#pragma omp parallel num_threads(OMP_NUM_THREADS())
    for (int j = 0; j < num_numeric_features_; ++j) {
      float* dst = raw_data_[j].data();
      const float* src = fullset->raw_data_[j].data();
      double* dst_d = (has_raw_double_ && fullset->has_raw_double_) ? raw_data_double_[j].data() : nullptr;
      const double* src_d = (has_raw_double_ && fullset->has_raw_double_) ? fullset->raw_data_double_[j].data() : nullptr;
#pragma omp for schedule(static) nowait
      for (int i = 0; i < num_used_indices; ++i) {
        dst[i] = src[used_indices[i]];
        if (dst_d != nullptr) {
          dst_d[i] = src_d[used_indices[i]];
        }
      }
    }
  }
  ++field_version_;
}

void Dataset::CopySubrow(const Dataset* fullset,
                         const data_size_t* used_indices,
                         data_size_t num_used_indices, bool need_meta_data,
                         int zerocopy_cols_override) {
  CopySubrowHostPart(fullset, used_indices, num_used_indices, need_meta_data);

  // update CUDA storage for column data and metadata
  device_type_ = fullset->device_type_;
  gpu_device_id_ = fullset->gpu_device_id_;
  cuda_compressed_sparse_columns_ = fullset->cuda_compressed_sparse_columns_;
  cuda_zerocopy_cols_ = (zerocopy_cols_override >= 0) ? zerocopy_cols_override : fullset->cuda_zerocopy_cols_;

  #ifdef USE_CUDA
  if (device_type_ == std::string("cuda")) {
    // Lock both parent and child deadlock-free: protects parent's resident columns for the
    // duration of the synchronous gather without marking parent as externally observed.
    std::scoped_lock cuda_locks(fullset->cuda_column_data_mutex_, cuda_column_data_mutex_);
    const CUDAColumnData* full_cols = fullset->cuda_column_data_.get();
    if (full_cols != nullptr && !full_cols->has_compressed_sparse_columns()) {
      // Parent already resident: gather on the device and reuse this
      // subset's existing allocation when capacity, device, layout, and
      // allocation mode are compatible (never reallocating in-place over an
      // allocation an external consumer may reference). Incompatible or
      // Init()-populated targets are retired if observed or reclaimed otherwise.
      if (cuda_column_data_ == nullptr && reusable_subrow_column_data_ != nullptr) {
        if (reusable_subrow_column_data_->CanReuseForCopySubrow(full_cols, num_used_indices)) {
          cuda_column_data_ = std::move(reusable_subrow_column_data_);
        } else {
          RetireOrReclaimLocked(&reusable_subrow_column_data_);
        }
      }
      if (cuda_column_data_ == nullptr ||
          !cuda_column_data_->CanReuseForCopySubrow(full_cols, num_used_indices)) {
        RetireOrReclaimLocked(&cuda_column_data_);
        cuda_column_data_.reset(new CUDAColumnData(num_used_indices, gpu_device_id_));
        metadata_.CreateCUDAMetadata(gpu_device_id_);
      }
      cuda_column_data_->CopySubrow(full_cols, used_indices, num_used_indices);
    } else {
      // Parent is host-only: leave it that way. The child uploads its own
      // rows on first device use, so subsetting a freshly loaded dataset
      // never needs two copies resident. A parent with compressed sparse
      // columns takes this path too: the device gather reads dense columns.
      // Retire any existing live or stashed device columns that have external
      // consumers (handed-out raw pointers or active InitViewOf() views) so they
      // remain valid until ~Dataset(); reclaim unreferenced allocations.
      metadata_.CreateCUDAMetadata(gpu_device_id_);
      RetireOrReclaimLocked(&cuda_column_data_);
      RetireOrReclaimLocked(&reusable_subrow_column_data_);
    }
  }
  #endif  // USE_CUDA
}

void Dataset::CopySubrowToDevice(const Dataset* fullset,
                                 const data_size_t* used_indices,
                                 data_size_t num_used_indices, bool need_meta_data,
                                 int gpu_device_id) {
  CopySubrowHostPart(fullset, used_indices, num_used_indices, need_meta_data);

  // update CUDA storage for column data and metadata
  device_type_ = fullset->device_type_;
  gpu_device_id_ = gpu_device_id;
  cuda_compressed_sparse_columns_ = fullset->cuda_compressed_sparse_columns_;
  cuda_zerocopy_cols_ = fullset->cuda_zerocopy_cols_;

  #ifdef USE_CUDA
  if (device_type_ == std::string("cuda")) {
    // Build this subset's device columns from the HOST-side copy that
    // CopySubrowHostPart just produced, NOT from `fullset`'s device buffers.
    // This is the MULTI-GPU path: `fullset` lives on another GPU, and a kernel
    // dereferencing a foreign device pointer is an illegal memory access
    // unless peer access is enabled -- nothing in this codebase enables it,
    // and the driver refuses P2P outright on GeForce parts, so the
    // device-to-device CopySubrow could never work across devices. It cost an
    // illegal access in cuda_column_data.cpp on the first real 2-GPU run.
    // (Single-device bagging keeps using the fast Dataset::CopySubrow.)
    {
      std::lock_guard<std::mutex> cuda_lock(cuda_column_data_mutex_);
      CreateCUDAColumnData();
    }
    metadata_.CreateCUDAMetadata(gpu_device_id_);
  }
  #endif  // USE_CUDA
}

#ifndef LGB_R_BUILD
bool Dataset::SetFieldFromArrow(const char* field_name, struct ArrowArrayStream* stream) {
  std::string name(field_name);
  name = Common::Trim(name);
  if (name == std::string("label") || name == std::string("target")) {
    metadata_.SetLabel(stream);
    ++target_version_;
  } else if (name == std::string("weight") || name == std::string("weights")) {
    metadata_.SetWeights(stream);
    ++target_version_;
  } else if (name == std::string("init_score")) {
    metadata_.SetInitScore(stream);
  } else if (name == std::string("query") || name == std::string("group")) {
    metadata_.SetQuery(stream);
  } else {
    return false;
  }
  ++field_version_;
  return true;
}

bool Dataset::SetFieldFromArrow(const char* field_name, int64_t n_chunks,
                                struct ArrowArray* chunks, struct ArrowSchema* schema) {
  std::string name(field_name);
  name = Common::Trim(name);
  if (name == std::string("label") || name == std::string("target")) {
    metadata_.SetLabel(n_chunks, chunks, schema);
    ++target_version_;
  } else if (name == std::string("weight") || name == std::string("weights")) {
    metadata_.SetWeights(n_chunks, chunks, schema);
    ++target_version_;
  } else if (name == std::string("init_score")) {
    metadata_.SetInitScore(n_chunks, chunks, schema);
  } else if (name == std::string("query") || name == std::string("group")) {
    metadata_.SetQuery(n_chunks, chunks, schema);
  } else {
    return false;
  }
  ++field_version_;
  return true;
}
#endif  // LGB_R_BUILD

bool Dataset::SetFloatField(const char* field_name, const float* field_data,
                            data_size_t num_element) {
  std::string name(field_name);
  name = Common::Trim(name);
  if (name == std::string("label") || name == std::string("target")) {
#ifdef LABEL_T_USE_DOUBLE
    Log::Fatal("Don't support LABEL_T_USE_DOUBLE");
#else
    metadata_.SetLabel(field_data, num_element);
    ++target_version_;
#endif
  } else if (name == std::string("weight") || name == std::string("weights")) {
#ifdef LABEL_T_USE_DOUBLE
    Log::Fatal("Don't support LABEL_T_USE_DOUBLE");
#else
    metadata_.SetWeights(field_data, num_element);
    ++target_version_;
#endif
  } else if (name == std::string("label_upper_bound")) {
#ifdef LABEL_T_USE_DOUBLE
    Log::Fatal("Don't support LABEL_T_USE_DOUBLE");
#else
    metadata_.SetLabelUpperBound(field_data, num_element);
#endif
  } else {
    return false;
  }
  ++field_version_;
  return true;
}

void Dataset::RestoreLabel(Metadata::StashedLabel* stash, uint64_t field_version, uint64_t target_version) {
  metadata_.RestoreLabel(stash);
  field_version_ = field_version;
  target_version_ = target_version;
}

bool Dataset::SetDoubleField(const char* field_name, const double* field_data,
                             data_size_t num_element) {
  std::string name(field_name);
  name = Common::Trim(name);
  if (name == std::string("init_score")) {
    metadata_.SetInitScore(field_data, num_element);
    metadata_.SetInitScoreIsOffset(false);
  } else if (name == std::string("offset")) {
    for (data_size_t i = 0; i < num_element; ++i) {
      if (!std::isfinite(field_data[i])) {
        Log::Fatal("offset must contain finite values, found %g at index %d", field_data[i], i);
      }
    }
    metadata_.SetInitScore(field_data, num_element);
    metadata_.SetInitScoreIsOffset(num_element > 0);
  } else if (name == std::string("exposure")) {
    std::vector<double> log_exp(static_cast<size_t>(num_element));
    for (data_size_t i = 0; i < num_element; ++i) {
      if (!std::isfinite(field_data[i]) || !(field_data[i] > 0.0)) {
        Log::Fatal("exposure must contain finite strictly positive values, found %g at index %d", field_data[i], i);
      }
      log_exp[static_cast<size_t>(i)] = std::log(field_data[i]);
    }
    metadata_.SetInitScore(log_exp.data(), num_element);
    metadata_.SetInitScoreIsOffset(num_element > 0);
  } else {
    return false;
  }
  ++field_version_;
  return true;
}

bool Dataset::SetIntField(const char* field_name, const int* field_data,
                          data_size_t num_element) {
  std::string name(field_name);
  name = Common::Trim(name);
  if (name == std::string("query") || name == std::string("group")) {
    metadata_.SetQuery(field_data, num_element);
  } else if (name == std::string("position")) {
    metadata_.SetPosition(field_data, num_element);
  } else if (name == std::string("era")) {
    metadata_.SetEra(field_data, num_element);
  } else if (name == std::string("constraint_group")) {
    metadata_.SetConstraintGroup(field_data, num_element);
  } else {
    return false;
  }
  ++field_version_;
  return true;
}

bool Dataset::GetFloatField(const char* field_name, data_size_t* out_len,
                            const float** out_ptr) {
  std::string name(field_name);
  name = Common::Trim(name);
  if (name == std::string("label") || name == std::string("target")) {
#ifdef LABEL_T_USE_DOUBLE
    Log::Fatal("Don't support LABEL_T_USE_DOUBLE");
#else
    *out_ptr = metadata_.label();
    *out_len = num_data_;
#endif
  } else if (name == std::string("label_matrix")) {
#ifdef LABEL_T_USE_DOUBLE
    Log::Fatal("Don't support LABEL_T_USE_DOUBLE");
#else
    const size_t label_size = metadata_.label_size();
    if (label_size > static_cast<size_t>(std::numeric_limits<data_size_t>::max())) {
      Log::Fatal("The label matrix has too many values (%zu) to return as one field.", label_size);
    }
    *out_ptr = metadata_.LabelWithMissing();
    *out_len = static_cast<data_size_t>(label_size);
#endif
  } else if (name == std::string("weight") || name == std::string("weights")) {
#ifdef LABEL_T_USE_DOUBLE
    Log::Fatal("Don't support LABEL_T_USE_DOUBLE");
#else
    *out_ptr = metadata_.weights();
    *out_len = num_data_;
#endif
  } else if (name == std::string("label_upper_bound")) {
#ifdef LABEL_T_USE_DOUBLE
    Log::Fatal("Don't support LABEL_T_USE_DOUBLE");
#else
    *out_ptr = metadata_.label_upper_bound();
    *out_len = (*out_ptr != nullptr) ? num_data_ : 0;
#endif
  } else {
    return false;
  }
  return true;
}

bool Dataset::GetDoubleField(const char* field_name, data_size_t* out_len,
                             const double** out_ptr) {
  std::string name(field_name);
  name = Common::Trim(name);
  if (name == std::string("init_score")) {
    *out_ptr = metadata_.init_score();
    *out_len = static_cast<data_size_t>(metadata_.num_init_score());
  } else if (name == std::string("offset")) {
    if (metadata_.init_score_is_offset()) {
      *out_ptr = metadata_.init_score();
      *out_len = static_cast<data_size_t>(metadata_.num_init_score());
    } else {
      *out_ptr = nullptr;
      *out_len = 0;
    }
  } else {
    return false;
  }
  return true;
}

bool Dataset::GetIntField(const char* field_name, data_size_t* out_len,
                          const int** out_ptr) {
  std::string name(field_name);
  name = Common::Trim(name);
  if (name == std::string("query") || name == std::string("group")) {
    *out_ptr = metadata_.query_boundaries();
    *out_len = metadata_.num_queries() + 1;
  } else if (name == std::string("position")) {
    *out_ptr = metadata_.positions();
    *out_len = (*out_ptr != nullptr) ? num_data_ : 0;
  } else if (name == std::string("era")) {
    *out_ptr = metadata_.eras();
    *out_len = (*out_ptr != nullptr) ? num_data_ : 0;
  } else if (name == std::string("constraint_group")) {
    *out_ptr = metadata_.constraint_groups();
    *out_len = (*out_ptr != nullptr) ? num_data_ : 0;
  } else {
    return false;
  }
  return true;
}

void Dataset::SaveBinaryFile(const char* bin_filename) {
  if (has_raw_double_) {
    Log::Fatal("Dataset::SaveBinaryFile does not support split_axis=sparse_oblique "
               "(double-precision raw feature columns).");
  }
  if (bin_filename != nullptr && std::string(bin_filename) == data_filename_) {
    Log::Warning("Binary file %s already exists", bin_filename);
    return;
  }
  // if not pass a filename, just append ".bin" of original file
  std::string bin_filename_str(data_filename_);
  if (bin_filename == nullptr || bin_filename[0] == '\0') {
    bin_filename_str.append(".bin");
    bin_filename = bin_filename_str.c_str();
  }
  bool is_file_existed = false;

  if (VirtualFileWriter::Exists(bin_filename)) {
    is_file_existed = true;
    Log::Warning("File %s exists, cannot save binary to it", bin_filename);
  }

  if (!is_file_existed) {
    auto writer = VirtualFileWriter::Make(bin_filename);
    if (!writer->Init()) {
      Log::Fatal("Cannot write binary data to %s ", bin_filename);
    }
    Log::Info("Saving data to binary file %s", bin_filename);
    size_t size_of_token = std::strlen(binary_file_token);
    writer->AlignedWrite(binary_file_token, size_of_token);

    // Write the basic header information for the dataset
    SerializeHeader(writer.get());

    // get size of meta data
    size_t size_of_metadata = metadata_.SizesInByte();
    writer->Write(&size_of_metadata, sizeof(size_of_metadata));
    // write meta data
    metadata_.SaveBinaryToFile(writer.get());

    // write feature data
    for (int i = 0; i < num_groups_; ++i) {
      // get size of feature
      size_t size_of_feature = feature_groups_[i]->SizesInByte();
      writer->Write(&size_of_feature, sizeof(size_of_feature));
      // write feature
      feature_groups_[i]->SerializeToBinary(writer.get());
    }

    // write raw data; use row-major order so we can read row-by-row
    if (has_raw_) {
      // one Write per row instead of one per value (same bytes, same order)
      std::vector<float> row;
      row.reserve(num_features_);
      for (int i = 0; i < num_data_; ++i) {
        row.clear();
        for (int j = 0; j < num_features_; ++j) {
          int feat_ind = numeric_feature_map_[j];
          if (feat_ind > -1) {
            row.push_back(raw_data_[feat_ind][i]);
          }
        }
        if (!row.empty()) {
          writer->Write(row.data(), sizeof(float) * row.size());
        }
      }
    }
    if (!writer->Close()) {
      Log::Fatal("Cannot write binary data to %s (disk full or I/O error); the file is incomplete", bin_filename);
    }
  }
}

void Dataset::SerializeReference(ByteBuffer* buffer) {
  Log::Info("Saving data reference to binary buffer");

  // Calculate approximate size of output and reserve space
  size_t size_of_token = std::strlen(binary_serialized_reference_token);
  size_t initial_capacity = size_of_token + GetSerializedHeaderSize();
  // write feature group definitions
  for (int i = 0; i < num_groups_; ++i) {
    initial_capacity += feature_groups_[i]->SizesInByte(/* include_data */ false);
  }

  // Give a little extra just in case, to avoid unnecessary resizes
  buffer->Reserve(static_cast<size_t>(1.1 * static_cast<double>(initial_capacity)));

  // Write token that marks the data as binary reference, and the version
  buffer->AlignedWrite(binary_serialized_reference_token, size_of_token);
  buffer->AlignedWrite(serialized_reference_version, kSerializedReferenceVersionLength);

  // Write the basic definition of the overall dataset
  SerializeHeader(buffer);

  // write feature group definitions
  for (int i = 0; i < num_groups_; ++i) {
    // get size of feature
    size_t size_of_feature = feature_groups_[i]->SizesInByte(false);
    buffer->Write(&size_of_feature, sizeof(size_of_feature));
    // write feature
    feature_groups_[i]->SerializeToBinary(buffer, /* include_data */ false);
  }
}

size_t Dataset::GetSerializedHeaderSize() {
  size_t size_of_header =
    VirtualFileWriter::AlignedSize(sizeof(num_data_)) +
    VirtualFileWriter::AlignedSize(sizeof(num_features_)) +
    VirtualFileWriter::AlignedSize(sizeof(num_total_features_)) +
    VirtualFileWriter::AlignedSize(sizeof(int) * num_total_features_) +
    VirtualFileWriter::AlignedSize(sizeof(label_idx_)) +
    VirtualFileWriter::AlignedSize(sizeof(num_groups_)) +
    3 * VirtualFileWriter::AlignedSize(sizeof(int) * num_features_) +
    sizeof(uint64_t) * (num_groups_ + 1) +
    2 * VirtualFileWriter::AlignedSize(sizeof(int) * num_groups_) +
    VirtualFileWriter::AlignedSize(sizeof(int32_t) * num_total_features_) +
    VirtualFileWriter::AlignedSize(sizeof(int)) * 3 +
    VirtualFileWriter::AlignedSize(sizeof(bool)) * 3;
  // size of feature names and forced bins
  for (int i = 0; i < num_total_features_; ++i) {
    size_of_header +=
      VirtualFileWriter::AlignedSize(feature_names_[i].size()) +
      VirtualFileWriter::AlignedSize(sizeof(int)) +
      forced_bin_bounds_[i].size() * sizeof(double) +
      VirtualFileWriter::AlignedSize(sizeof(int));
  }

  return size_of_header;
}

void Dataset::SerializeHeader(BinaryWriter* writer) {
  size_t size_of_header = GetSerializedHeaderSize();
  writer->Write(&size_of_header, sizeof(size_of_header));

  // write header
  writer->AlignedWrite(&num_data_, sizeof(num_data_));
  writer->AlignedWrite(&num_features_, sizeof(num_features_));
  writer->AlignedWrite(&num_total_features_, sizeof(num_total_features_));
  writer->AlignedWrite(&label_idx_, sizeof(label_idx_));
  writer->AlignedWrite(&max_bin_, sizeof(max_bin_));
  writer->AlignedWrite(&bin_construct_sample_cnt_,
    sizeof(bin_construct_sample_cnt_));
  writer->AlignedWrite(&min_data_in_bin_, sizeof(min_data_in_bin_));
  writer->AlignedWrite(&use_missing_, sizeof(use_missing_));
  writer->AlignedWrite(&zero_as_missing_, sizeof(zero_as_missing_));
  writer->AlignedWrite(&has_raw_, sizeof(has_raw_));
  writer->AlignedWrite(used_feature_map_.data(),
    sizeof(int) * num_total_features_);
  writer->AlignedWrite(&num_groups_, sizeof(num_groups_));
  writer->AlignedWrite(real_feature_idx_.data(), sizeof(int) * num_features_);
  writer->AlignedWrite(feature2group_.data(), sizeof(int) * num_features_);
  writer->AlignedWrite(feature2subfeature_.data(),
    sizeof(int) * num_features_);
  writer->Write(group_bin_boundaries_.data(),
    sizeof(uint64_t) * (num_groups_ + 1));
  writer->AlignedWrite(group_feature_start_.data(),
    sizeof(int) * num_groups_);
  writer->AlignedWrite(group_feature_cnt_.data(), sizeof(int) * num_groups_);
  if (max_bin_by_feature_.empty()) {
    ArrayArgs<int32_t>::Assign(&max_bin_by_feature_, -1, num_total_features_);
  }
  writer->AlignedWrite(max_bin_by_feature_.data(),
    sizeof(int32_t) * num_total_features_);
  if (ArrayArgs<int32_t>::CheckAll(max_bin_by_feature_, -1)) {
    max_bin_by_feature_.clear();
  }
  // write feature names
  for (int i = 0; i < num_total_features_; ++i) {
    int str_len = static_cast<int>(feature_names_[i].size());
    writer->AlignedWrite(&str_len, sizeof(int));
    const char* c_str = feature_names_[i].c_str();
    writer->AlignedWrite(c_str, sizeof(char) * str_len);
  }
  // write forced bins
  for (int i = 0; i < num_total_features_; ++i) {
    int num_bounds = static_cast<int>(forced_bin_bounds_[i].size());
    writer->AlignedWrite(&num_bounds, sizeof(int));

    for (size_t j = 0; j < forced_bin_bounds_[i].size(); ++j) {
      writer->Write(&forced_bin_bounds_[i][j], sizeof(double));
    }
  }
}

void Dataset::DumpTextFile(const char* text_filename) {
  FILE* file = NULL;
#if _MSC_VER
  fopen_s(&file, text_filename, "wt");
#else
  file = fopen(text_filename, "wt");
#endif
  if (file == NULL) {
    Log::Fatal("Could not open %s to dump the dataset", text_filename);
  }
  fprintf(file, "num_features: %d\n", num_features_);
  fprintf(file, "num_total_features: %d\n", num_total_features_);
  fprintf(file, "num_groups: %d\n", num_groups_);
  fprintf(file, "num_data: %d\n", num_data_);
  fprintf(file, "feature_names: ");
  for (auto n : feature_names_) {
    fprintf(file, "%s, ", n.c_str());
  }
  fprintf(file, "\nmax_bin_by_feature: ");
  for (auto i : max_bin_by_feature_) {
    fprintf(file, "%d, ", i);
  }
  fprintf(file, "\nforced_bins: ");
  for (int i = 0; i < num_total_features_; ++i) {
    fprintf(file, "\nfeature %d: ", i);
    for (size_t j = 0; j < forced_bin_bounds_[i].size(); ++j) {
      fprintf(file, "%lf, ", forced_bin_bounds_[i][j]);
    }
  }
  std::vector<std::unique_ptr<BinIterator>> iterators;
  iterators.reserve(num_features_);
  for (int j = 0; j < num_features_; ++j) {
    auto group_idx = feature2group_[j];
    auto sub_idx = feature2subfeature_[j];
    iterators.emplace_back(
        feature_groups_[group_idx]->SubFeatureIterator(sub_idx));
  }
  for (data_size_t i = 0; i < num_data_; ++i) {
    fprintf(file, "\n");
    for (int j = 0; j < num_total_features_; ++j) {
      auto inner_feature_idx = used_feature_map_[j];
      if (inner_feature_idx < 0) {
        fprintf(file, "NA, ");
      } else {
        fprintf(file, "%d, ", iterators[inner_feature_idx]->Get(i));
      }
    }
  }
  // fprintf only buffers: a full disk shows up in the stream's error flag or the final flush
  const bool write_failed = ferror(file) != 0;
  if (fclose(file) != 0 || write_failed) {
    Log::Fatal("Cannot write the dataset dump to %s (disk full or I/O error); the file is incomplete", text_filename);
  }
}

void Dataset::InitTrain(const std::vector<int8_t>& is_feature_used,
                        TrainingShareStates* share_state) const {
  Common::FunctionTimer fun_time("Dataset::InitTrain", global_timer);
  share_state->InitTrain(group_feature_start_,
        feature_groups_,
        is_feature_used);
}

template <bool USE_INDICES, bool ORDERED, bool USE_QUANT_GRAD, int HIST_BITS>
void Dataset::ConstructHistogramsMultiVal(const data_size_t* data_indices,
                                          data_size_t num_data,
                                          const score_t* gradients,
                                          const score_t* hessians,
                                          TrainingShareStates* share_state,
                                          hist_t* hist_data) const {
  Common::FunctionTimer fun_time("Dataset::ConstructHistogramsMultiVal",
                                 global_timer);
  share_state->ConstructHistograms<USE_INDICES, ORDERED, USE_QUANT_GRAD, HIST_BITS>(
      data_indices, num_data, gradients, hessians, hist_data);
}

void Dataset::ConstructHistogramsForFeatureList(
    const std::vector<int>& inner_features,
    const data_size_t* data_indices, data_size_t num_data,
    const score_t* gradients, const score_t* hessians,
    score_t* ordered_gradients, score_t* ordered_hessians,
    TrainingShareStates* share_state, hist_t* hist_data) const {
  if (inner_features.empty() || num_data <= 0) return;
  auto& used_dense_group = share_state->used_dense_group_scratch();
  used_dense_group.clear();
  int multi_val_group_id = -1;
  for (int fidx : inner_features) {
    const int group = feature2group_[fidx];
    if (feature_groups_[group]->is_multi_val_) {
      multi_val_group_id = group;
    } else if (used_dense_group.empty() || used_dense_group.back() != group) {
      used_dense_group.push_back(group);
    }
  }
  if (used_dense_group.size() > 1) {
    std::sort(used_dense_group.begin(), used_dense_group.end());
    used_dense_group.erase(std::unique(used_dense_group.begin(), used_dense_group.end()),
                           used_dense_group.end());
  }
  const int num_used_dense_group = static_cast<int>(used_dense_group.size());
  const bool use_indices = (data_indices != nullptr);
  const bool use_hessian = !share_state->is_constant_hessian;
  const score_t* ptr_ordered_grad = gradients;
  const score_t* ptr_ordered_hess = hessians;
  if (num_used_dense_group > 0) {
    if (use_indices) {
      if (use_hessian) {
        for (data_size_t i = 0; i < num_data; ++i) {
          const data_size_t idx = data_indices[i];
          ordered_gradients[i] = gradients[idx];
          ordered_hessians[i] = hessians[idx];
        }
        ptr_ordered_grad = ordered_gradients;
        ptr_ordered_hess = ordered_hessians;
      } else {
        for (data_size_t i = 0; i < num_data; ++i) {
          ordered_gradients[i] = gradients[data_indices[i]];
        }
        ptr_ordered_grad = ordered_gradients;
      }
    }
    const int hist_threads = share_state->num_threads;
    OMP_INIT_EX();
    #pragma omp parallel for schedule(static) num_threads(hist_threads) if (num_used_dense_group >= 4)
    for (int gi = 0; gi < num_used_dense_group; ++gi) {
      OMP_LOOP_EX_BEGIN();
      const int group = used_dense_group[gi];
      const int num_bin = feature_groups_[group]->num_total_bin_;
      hist_t* data_ptr = hist_data + group_bin_boundaries_[group] * 2;
      std::memset(reinterpret_cast<void*>(data_ptr), 0, num_bin * kHistEntrySize);
      if (use_hessian) {
        if (use_indices) {
          feature_groups_[group]->bin_data_->ConstructHistogram(
              data_indices, 0, num_data, ptr_ordered_grad, ptr_ordered_hess, data_ptr);
        } else {
          feature_groups_[group]->bin_data_->ConstructHistogram(
              0, num_data, ptr_ordered_grad, ptr_ordered_hess, data_ptr);
        }
      } else {
        bool used_double_count = false;
        if (use_indices) {
          used_double_count = feature_groups_[group]->bin_data_->ConstructHistogramDoubleCount(
              data_indices, 0, num_data, ptr_ordered_grad, data_ptr);
          if (!used_double_count) {
            feature_groups_[group]->bin_data_->ConstructHistogram(
                data_indices, 0, num_data, ptr_ordered_grad, data_ptr);
          }
        } else {
          used_double_count = feature_groups_[group]->bin_data_->ConstructHistogramDoubleCount(
              0, num_data, ptr_ordered_grad, data_ptr);
          if (!used_double_count) {
            feature_groups_[group]->bin_data_->ConstructHistogram(
                0, num_data, ptr_ordered_grad, data_ptr);
          }
        }
        if (used_double_count) {
          const double const_hess = static_cast<double>(hessians[0]);
          for (int i = 0; i < num_bin * 2; i += 2) {
            data_ptr[i + 1] *= const_hess;
          }
        } else {
          auto cnt_dst = reinterpret_cast<hist_cnt_t*>(data_ptr + 1);
          for (int i = 0; i < num_bin * 2; i += 2) {
            data_ptr[i + 1] = static_cast<double>(cnt_dst[i]) * hessians[0];
          }
        }
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }
  if (multi_val_group_id >= 0) {
    hist_t* mv_ptr = hist_data + group_bin_boundaries_[multi_val_group_id] * 2;
    if (use_indices) {
      if (num_used_dense_group > 0) {
        ConstructHistogramsMultiVal<true, true, false, 0>(
            data_indices, num_data, ptr_ordered_grad, ptr_ordered_hess, share_state, mv_ptr);
      } else {
        ConstructHistogramsMultiVal<true, false, false, 0>(
            data_indices, num_data, gradients, hessians, share_state, mv_ptr);
      }
    } else {
      ConstructHistogramsMultiVal<false, false, false, 0>(
          data_indices, num_data, gradients, hessians, share_state, mv_ptr);
    }
  }
}

template <bool USE_INDICES, bool USE_HESSIAN, bool USE_QUANT_GRAD, int HIST_BITS>
void Dataset::ConstructHistogramsInner(
    const std::vector<int8_t>& is_feature_used, const data_size_t* data_indices,
    data_size_t num_data, const score_t* gradients, const score_t* hessians,
    score_t* ordered_gradients, score_t* ordered_hessians,
    TrainingShareStates* share_state, hist_t* hist_data) const {
  if (!share_state->is_col_wise) {
    return ConstructHistogramsMultiVal<USE_INDICES, false, USE_QUANT_GRAD, HIST_BITS>(
        data_indices, num_data, gradients, hessians, share_state, hist_data);
  }
  auto& used_dense_group = share_state->used_dense_group_scratch();
  used_dense_group.clear();
  int multi_val_groud_id = -1;
  if (static_cast<int>(used_dense_group.capacity()) < num_groups_) {
    used_dense_group.reserve(num_groups_);
  }
  for (int group = 0; group < num_groups_; ++group) {
    const int f_start = group_feature_start_[group];
    const int f_cnt = group_feature_cnt_[group];
    bool is_group_used = false;
    for (int j = 0; j < f_cnt; ++j) {
      const int fidx = f_start + j;
      if (is_feature_used[fidx]) {
        is_group_used = true;
        break;
      }
    }
    if (is_group_used) {
      if (feature_groups_[group]->is_multi_val_) {
        multi_val_groud_id = group;
      } else {
        used_dense_group.push_back(group);
      }
    }
  }
  int num_used_dense_group = static_cast<int>(used_dense_group.size());
  global_timer.Start("Dataset::dense_bin_histogram");
  auto ptr_ordered_grad = gradients;
  auto ptr_ordered_hess = hessians;
  if (num_used_dense_group > 0) {
    constexpr data_size_t kGatherPrefetchOffset = 16;
    auto gather_range = [&](data_size_t start, data_size_t end) {
      if (start >= end) {
        return;
      }
      if constexpr (USE_QUANT_GRAD) {
        if constexpr (USE_INDICES) {
          int16_t* ordered_gradients_and_hessians = reinterpret_cast<int16_t*>(ordered_gradients);
          const int16_t* gradients_and_hessians = reinterpret_cast<const int16_t*>(gradients);
          data_size_t i = start;
          const data_size_t pf_end = end - kGatherPrefetchOffset;
          for (; i < pf_end; ++i) {
            PREFETCH_T0(gradients_and_hessians + data_indices[i + kGatherPrefetchOffset]);
            ordered_gradients_and_hessians[i] = gradients_and_hessians[data_indices[i]];
          }
          for (; i < end; ++i) {
            ordered_gradients_and_hessians[i] = gradients_and_hessians[data_indices[i]];
          }
        }
      } else {
        if constexpr (USE_INDICES) {
          if constexpr (USE_HESSIAN) {
            data_size_t i = start;
            const data_size_t pf_end = end - kGatherPrefetchOffset;
            for (; i < pf_end; ++i) {
              const data_size_t pf_idx = data_indices[i + kGatherPrefetchOffset];
              PREFETCH_T0(gradients + pf_idx);
              PREFETCH_T0(hessians + pf_idx);
              const data_size_t idx = data_indices[i];
              ordered_gradients[i] = gradients[idx];
              ordered_hessians[i] = hessians[idx];
            }
            for (; i < end; ++i) {
              const data_size_t idx = data_indices[i];
              ordered_gradients[i] = gradients[idx];
              ordered_hessians[i] = hessians[idx];
            }
          } else {
            data_size_t i = start;
            const data_size_t pf_end = end - kGatherPrefetchOffset;
            for (; i < pf_end; ++i) {
              PREFETCH_T0(gradients + data_indices[i + kGatherPrefetchOffset]);
              ordered_gradients[i] = gradients[data_indices[i]];
            }
            for (; i < end; ++i) {
              ordered_gradients[i] = gradients[data_indices[i]];
            }
          }
        }
      }
    };
    if constexpr (USE_INDICES) {
      if constexpr (USE_QUANT_GRAD) {
        ptr_ordered_grad = reinterpret_cast<const score_t*>(ordered_gradients);
        ptr_ordered_hess = nullptr;
      } else {
        ptr_ordered_grad = ordered_gradients;
        if constexpr (USE_HESSIAN) {
          ptr_ordered_hess = ordered_hessians;
        }
      }
    }

    auto build_group = [&](int gi) {
      int group = used_dense_group[gi];
      const int num_bin = feature_groups_[group]->num_total_bin_;
      if (USE_QUANT_GRAD) {
        if (HIST_BITS == 16) {
          auto data_ptr = reinterpret_cast<hist_t*>(reinterpret_cast<int32_t*>(hist_data) + group_bin_boundaries_[group]);
          std::memset(reinterpret_cast<void*>(data_ptr), 0,
                      num_bin * kInt16HistEntrySize);
          if (USE_HESSIAN) {
            if (USE_INDICES) {
              feature_groups_[group]->bin_data_->ConstructHistogramInt16(
                  data_indices, 0, num_data, ptr_ordered_grad, ptr_ordered_hess,
                  data_ptr);
            } else {
              feature_groups_[group]->bin_data_->ConstructHistogramInt16(
                  0, num_data, ptr_ordered_grad, ptr_ordered_hess, data_ptr);
            }
          } else {
            if (USE_INDICES) {
              feature_groups_[group]->bin_data_->ConstructHistogramInt16(
                  data_indices, 0, num_data, ptr_ordered_grad,
                  data_ptr);
            } else {
              feature_groups_[group]->bin_data_->ConstructHistogramInt16(
                  0, num_data, ptr_ordered_grad, data_ptr);
            }
          }
        } else {
          auto data_ptr = hist_data + group_bin_boundaries_[group];
          std::memset(reinterpret_cast<void*>(data_ptr), 0,
                      num_bin * kInt32HistEntrySize);
          if (USE_HESSIAN) {
            if (USE_INDICES) {
              feature_groups_[group]->bin_data_->ConstructHistogramInt32(
                  data_indices, 0, num_data, ptr_ordered_grad, ptr_ordered_hess,
                  data_ptr);
            } else {
              feature_groups_[group]->bin_data_->ConstructHistogramInt32(
                  0, num_data, ptr_ordered_grad, ptr_ordered_hess, data_ptr);
            }
          } else {
            if (USE_INDICES) {
              feature_groups_[group]->bin_data_->ConstructHistogramInt32(
                  data_indices, 0, num_data, ptr_ordered_grad,
                  data_ptr);
            } else {
              feature_groups_[group]->bin_data_->ConstructHistogramInt32(
                  0, num_data, ptr_ordered_grad, data_ptr);
            }
          }
        }
      } else {
        auto data_ptr = hist_data + group_bin_boundaries_[group] * 2;
        std::memset(reinterpret_cast<void*>(data_ptr), 0,
                    num_bin * kHistEntrySize);
        if (USE_HESSIAN) {
          if (USE_INDICES) {
            feature_groups_[group]->bin_data_->ConstructHistogram(
                data_indices, 0, num_data, ptr_ordered_grad, ptr_ordered_hess,
                data_ptr);
          } else {
            feature_groups_[group]->bin_data_->ConstructHistogram(
                0, num_data, ptr_ordered_grad, ptr_ordered_hess, data_ptr);
          }
        } else {
          bool used_double_count = false;
          if (USE_INDICES) {
            used_double_count =
                feature_groups_[group]->bin_data_->ConstructHistogramDoubleCount(
                    data_indices, 0, num_data, ptr_ordered_grad, data_ptr);
            if (!used_double_count) {
              feature_groups_[group]->bin_data_->ConstructHistogram(
                  data_indices, 0, num_data, ptr_ordered_grad, data_ptr);
            }
          } else {
            used_double_count =
                feature_groups_[group]->bin_data_->ConstructHistogramDoubleCount(
                    0, num_data, ptr_ordered_grad, data_ptr);
            if (!used_double_count) {
              feature_groups_[group]->bin_data_->ConstructHistogram(
                  0, num_data, ptr_ordered_grad, data_ptr);
            }
          }
          if (used_double_count) {
            const double const_hess = static_cast<double>(hessians[0]);
            for (int i = 0; i < num_bin * 2; i += 2) {
              data_ptr[i + 1] *= const_hess;
            }
          } else {
            auto cnt_dst = reinterpret_cast<hist_cnt_t*>(data_ptr + 1);
            for (int i = 0; i < num_bin * 2; i += 2) {
              data_ptr[i + 1] = static_cast<double>(cnt_dst[i]) * hessians[0];
            }
          }
        }
      }
    };

    const int hist_threads = share_state->num_threads;
    const bool parallel_gather = USE_INDICES && num_data >= 1024;
    if (hist_threads <= 1 || (!parallel_gather && num_used_dense_group <= 1)) {
      if constexpr (USE_INDICES) {
        gather_range(0, num_data);
      }
      for (int gi = 0; gi < num_used_dense_group; ++gi) {
        build_group(gi);
      }
    } else if (!parallel_gather) {
      if constexpr (USE_INDICES) {
        gather_range(0, num_data);
      }
      OMP_INIT_EX();
      #pragma omp parallel for schedule(static) num_threads(hist_threads)
      for (int gi = 0; gi < num_used_dense_group; ++gi) {
        OMP_LOOP_EX_BEGIN();
        build_group(gi);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    } else {
      int n_gather_block = 1;
      int64_t gather_block_size = static_cast<int64_t>(num_data);
      Threading::BlockInfo<int64_t>(
          hist_threads, static_cast<int64_t>(num_data), 512,
          &n_gather_block, &gather_block_size);
      OMP_INIT_EX();
      #pragma omp parallel num_threads(hist_threads)
      {
        #pragma omp for schedule(static, 1)
        for (int b = 0; b < n_gather_block; ++b) {
          const int64_t start64 = static_cast<int64_t>(b) * gather_block_size;
          if (start64 < num_data) {
            const data_size_t start = static_cast<data_size_t>(start64);
            const data_size_t end = static_cast<data_size_t>(
                std::min<int64_t>(start64 + gather_block_size, num_data));
            gather_range(start, end);
          }
        }
        #pragma omp for schedule(static)
        for (int gi = 0; gi < num_used_dense_group; ++gi) {
          OMP_LOOP_EX_BEGIN();
          build_group(gi);
          OMP_LOOP_EX_END();
        }
      }
      OMP_THROW_EX();
    }
  }
  global_timer.Stop("Dataset::dense_bin_histogram");
  if (multi_val_groud_id >= 0) {
    if (USE_QUANT_GRAD) {
      if (HIST_BITS == 32) {
        int32_t* hist_data_ptr = reinterpret_cast<int32_t*>(hist_data);
        if (num_used_dense_group > 0) {
          ConstructHistogramsMultiVal<USE_INDICES, true, USE_QUANT_GRAD, HIST_BITS>(
              data_indices, num_data, ptr_ordered_grad, ptr_ordered_hess,
              share_state,
              reinterpret_cast<hist_t*>(hist_data_ptr + group_bin_boundaries_[multi_val_groud_id] * 2));
        } else {
          ConstructHistogramsMultiVal<USE_INDICES, false, USE_QUANT_GRAD, HIST_BITS>(
              data_indices, num_data, gradients, hessians, share_state,
              reinterpret_cast<hist_t*>(hist_data_ptr + group_bin_boundaries_[multi_val_groud_id] * 2));
        }
      } else if (HIST_BITS == 16) {
        int16_t* hist_data_ptr = reinterpret_cast<int16_t*>(hist_data);
        if (num_used_dense_group > 0) {
          ConstructHistogramsMultiVal<USE_INDICES, true, USE_QUANT_GRAD, HIST_BITS>(
              data_indices, num_data, ptr_ordered_grad, ptr_ordered_hess,
              share_state,
              reinterpret_cast<hist_t*>(hist_data_ptr + group_bin_boundaries_[multi_val_groud_id] * 2));
        } else {
          ConstructHistogramsMultiVal<USE_INDICES, false, USE_QUANT_GRAD, HIST_BITS>(
              data_indices, num_data, gradients, hessians, share_state,
              reinterpret_cast<hist_t*>(hist_data_ptr + group_bin_boundaries_[multi_val_groud_id] * 2));
        }
      }
    } else {
      if (num_used_dense_group > 0) {
        ConstructHistogramsMultiVal<USE_INDICES, true, USE_QUANT_GRAD, HIST_BITS>(
            data_indices, num_data, ptr_ordered_grad, ptr_ordered_hess,
            share_state,
            hist_data + group_bin_boundaries_[multi_val_groud_id] * 2);
      } else {
        ConstructHistogramsMultiVal<USE_INDICES, false, USE_QUANT_GRAD, HIST_BITS>(
            data_indices, num_data, gradients, hessians, share_state,
            hist_data + group_bin_boundaries_[multi_val_groud_id] * 2);
      }
    }
  }
}

// explicitly initialize template methods, for cross module call
#define CONSTRUCT_HISTOGRAMS_INNER_PARMA \
  const std::vector<int8_t>& is_feature_used, const data_size_t* data_indices, \
  data_size_t num_data, const score_t* gradients, const score_t* hessians, \
  score_t* ordered_gradients, score_t* ordered_hessians, \
  TrainingShareStates* share_state, hist_t* hist_data

// explicitly initialize template methods, for cross module call
template void Dataset::ConstructHistogramsInner<true, true, false, 0>(CONSTRUCT_HISTOGRAMS_INNER_PARMA) const;

template void Dataset::ConstructHistogramsInner<true, false, false, 0>(CONSTRUCT_HISTOGRAMS_INNER_PARMA) const;

template void Dataset::ConstructHistogramsInner<false, true, false, 0>(CONSTRUCT_HISTOGRAMS_INNER_PARMA) const;

template void Dataset::ConstructHistogramsInner<false, false, false, 0>(CONSTRUCT_HISTOGRAMS_INNER_PARMA) const;

template void Dataset::ConstructHistogramsInner<true, true, true, 16>(CONSTRUCT_HISTOGRAMS_INNER_PARMA) const;

template void Dataset::ConstructHistogramsInner<true, false, true, 16>(CONSTRUCT_HISTOGRAMS_INNER_PARMA) const;

template void Dataset::ConstructHistogramsInner<false, true, true, 16>(CONSTRUCT_HISTOGRAMS_INNER_PARMA) const;

template void Dataset::ConstructHistogramsInner<false, false, true, 16>(CONSTRUCT_HISTOGRAMS_INNER_PARMA) const;

template void Dataset::ConstructHistogramsInner<true, true, true, 32>(CONSTRUCT_HISTOGRAMS_INNER_PARMA) const;

template void Dataset::ConstructHistogramsInner<true, false, true, 32>(CONSTRUCT_HISTOGRAMS_INNER_PARMA) const;

template void Dataset::ConstructHistogramsInner<false, true, true, 32>(CONSTRUCT_HISTOGRAMS_INNER_PARMA) const;

template void Dataset::ConstructHistogramsInner<false, false, true, 32>(CONSTRUCT_HISTOGRAMS_INNER_PARMA) const;

void Dataset::FixHistogram(int feature_idx, double sum_gradient,
                           double sum_hessian, hist_t* data) const {
  const int group = feature2group_[feature_idx];
  const int sub_feature = feature2subfeature_[feature_idx];
  const BinMapper* bin_mapper =
      feature_groups_[group]->bin_mappers_[sub_feature].get();
  const int most_freq_bin = bin_mapper->GetMostFreqBin();
  if (most_freq_bin > 0) {
    const int num_bin = bin_mapper->num_bin();
    GET_GRAD(data, most_freq_bin) = sum_gradient;
    GET_HESS(data, most_freq_bin) = sum_hessian;
    for (int i = 0; i < num_bin; ++i) {
      if (i != most_freq_bin) {
        GET_GRAD(data, most_freq_bin) -= GET_GRAD(data, i);
        GET_HESS(data, most_freq_bin) -= GET_HESS(data, i);
      }
    }
  }
}

template <typename PACKED_HIST_BIN_T, typename PACKED_HIST_ACC_T, int HIST_BITS_BIN, int HIST_BITS_ACC>
void Dataset::FixHistogramInt(int feature_idx, int64_t int_sum_gradient_and_hessian, hist_t* data) const {
  const int group = feature2group_[feature_idx];
  const int sub_feature = feature2subfeature_[feature_idx];
  const BinMapper* bin_mapper =
      feature_groups_[group]->bin_mappers_[sub_feature].get();
  const int most_freq_bin = bin_mapper->GetMostFreqBin();
  PACKED_HIST_BIN_T* data_ptr = reinterpret_cast<PACKED_HIST_BIN_T*>(data);
  PACKED_HIST_ACC_T int_sum_gradient_and_hessian_local = HIST_BITS_ACC == 16 ?
    ((static_cast<int32_t>(int_sum_gradient_and_hessian >> 32) << 16) |
    static_cast<int32_t>(int_sum_gradient_and_hessian & 0x0000ffff)) :
    int_sum_gradient_and_hessian;
  if (most_freq_bin > 0) {
    const int num_bin = bin_mapper->num_bin();
    if (HIST_BITS_BIN == HIST_BITS_ACC) {
      for (int i = 0; i < num_bin; ++i) {
        if (i != most_freq_bin) {
          int_sum_gradient_and_hessian_local -= data_ptr[i];
        }
      }
      data_ptr[most_freq_bin] = int_sum_gradient_and_hessian_local;
    } else {
      CHECK_EQ(HIST_BITS_ACC, 32);
      CHECK_EQ(HIST_BITS_BIN, 16);
      for (int i = 0; i < num_bin; ++i) {
        if (i != most_freq_bin) {
          const PACKED_HIST_BIN_T packed_hist = data_ptr[i];
          const PACKED_HIST_ACC_T packed_hist_acc = (static_cast<int64_t>(static_cast<int16_t>(packed_hist >> 16)) << 32) |
            static_cast<int64_t>(packed_hist & 0x0000ffff);
          int_sum_gradient_and_hessian_local -= packed_hist_acc;
        }
      }
      PACKED_HIST_BIN_T int_sum_gradient_and_hessian_local_bin =
        (static_cast<int32_t>(int_sum_gradient_and_hessian_local >> 32) << 16) | static_cast<int32_t>(int_sum_gradient_and_hessian_local & 0x0000ffff);
      data_ptr[most_freq_bin] = int_sum_gradient_and_hessian_local_bin;
    }
  }
}

template void Dataset::FixHistogramInt<int64_t, int64_t, 32, 32>(int feature_idx, int64_t int_sum_gradient_and_hessian, hist_t* data) const;

template void Dataset::FixHistogramInt<int32_t, int32_t, 16, 16>(int feature_idx, int64_t int_sum_gradient_and_hessian, hist_t* data) const;

template <typename T>
void PushVector(std::vector<T>* dest, const std::vector<T>& src) {
  dest->reserve(dest->size() + src.size());
  for (auto i : src) {
    dest->push_back(i);
  }
}

template <typename T>
void PushOffset(std::vector<T>* dest, const std::vector<T>& src,
                const T& offset) {
  dest->reserve(dest->size() + src.size());
  for (auto i : src) {
    dest->push_back(i + offset);
  }
}

template <typename T>
void PushClearIfEmpty(std::vector<T>* dest, const size_t dest_len,
                      const std::vector<T>& src, const size_t src_len,
                      const T& deflt) {
  if (!dest->empty() && !src.empty()) {
    PushVector(dest, src);
  } else if (!dest->empty() && src.empty()) {
    for (size_t i = 0; i < src_len; ++i) {
      dest->push_back(deflt);
    }
  } else if (dest->empty() && !src.empty()) {
    for (size_t i = 0; i < dest_len; ++i) {
      dest->push_back(deflt);
    }
    PushVector(dest, src);
  }
}

void Dataset::AddFeaturesFrom(Dataset* other) {
  if (other == this) {
    // the merge appends other's per-feature vectors to this one's while iterating them
    Log::Fatal("Cannot add features from a Dataset to itself");
  }
  if (other->num_data_ != num_data_) {
    Log::Fatal(
        "Cannot add features from other Dataset with a different number of "
        "rows");
  }
  if (other->has_raw_ != has_raw_) {
    Log::Fatal("Can only add features from other Dataset if both or neither have raw data.");
  }
  int mv_gid = -1;
  int other_mv_gid = -1;
  for (int i = 0; i < num_groups_; ++i) {
    if (IsMultiGroup(i)) {
      mv_gid = i;
    }
  }
  for (int i = 0; i < other->num_groups_; ++i) {
    if (other->IsMultiGroup(i)) {
      other_mv_gid = i;
    }
  }
  // Only one multi-val group, just simply merge
  if (mv_gid < 0 || other_mv_gid < 0) {
    PushVector(&feature2subfeature_, other->feature2subfeature_);
    PushVector(&group_feature_cnt_, other->group_feature_cnt_);
    feature_groups_.reserve(other->feature_groups_.size());
    for (auto& fg : other->feature_groups_) {
      const int cur_group_id = static_cast<int>(feature_groups_.size());
      feature_groups_.emplace_back(new FeatureGroup(*fg, true, cur_group_id));
    }
    for (auto feature_idx : other->used_feature_map_) {
      if (feature_idx >= 0) {
        used_feature_map_.push_back(feature_idx + num_features_);
      } else {
        used_feature_map_.push_back(-1);  // Unused feature.
      }
    }
    PushOffset(&real_feature_idx_, other->real_feature_idx_,
               num_total_features_);
    PushOffset(&feature2group_, other->feature2group_, num_groups_);
    auto bin_offset = group_bin_boundaries_.back();
    // Skip the leading 0 when copying group_bin_boundaries.
    for (auto i = other->group_bin_boundaries_.begin() + 1;
         i < other->group_bin_boundaries_.end(); ++i) {
      group_bin_boundaries_.push_back(*i + bin_offset);
    }
    PushOffset(&group_feature_start_, other->group_feature_start_,
               num_features_);
    num_groups_ += other->num_groups_;
    num_features_ += other->num_features_;
  } else {
    std::vector<std::vector<int>> features_in_group;
    for (int i = 0; i < num_groups_; ++i) {
      int f_start = group_feature_start_[i];
      int f_cnt = group_feature_cnt_[i];
      features_in_group.emplace_back();
      for (int j = 0; j < f_cnt; ++j) {
        const int real_fidx = real_feature_idx_[f_start + j];
        features_in_group.back().push_back(real_fidx);
      }
    }
    feature_groups_[mv_gid]->AddFeaturesFrom(
        other->feature_groups_[other_mv_gid].get(), mv_gid);
    for (int i = 0; i < other->num_groups_; ++i) {
      int f_start = other->group_feature_start_[i];
      int f_cnt = other->group_feature_cnt_[i];
      if (i == other_mv_gid) {
        for (int j = 0; j < f_cnt; ++j) {
          const int real_fidx = other->real_feature_idx_[f_start + j] + num_total_features_;
          features_in_group[mv_gid].push_back(real_fidx);
        }
      } else {
        features_in_group.emplace_back();
        for (int j = 0; j < f_cnt; ++j) {
          const int real_fidx = other->real_feature_idx_[f_start + j] + num_total_features_;
          features_in_group.back().push_back(real_fidx);
        }
        feature_groups_.emplace_back(
            new FeatureGroup(*other->feature_groups_[i], false, -1));
      }
    }
    // regenerate other fields
    num_groups_ += other->num_groups_ - 1;
    CHECK(num_groups_ == static_cast<int>(features_in_group.size()));
    num_features_ += other->num_features_;
    int cur_fidx = 0;
    used_feature_map_ =
      std::vector<int>(num_total_features_ + other->num_total_features_, -1);
    real_feature_idx_.resize(num_features_);
    feature2group_.resize(num_features_);
    feature2subfeature_.resize(num_features_);
    group_feature_start_.resize(num_groups_);
    group_feature_cnt_.resize(num_groups_);

    group_bin_boundaries_.clear();
    uint64_t num_total_bin = 0;
    group_bin_boundaries_.push_back(num_total_bin);
    for (int i = 0; i < num_groups_; ++i) {
      auto cur_features = features_in_group[i];
      int cur_cnt_features = static_cast<int>(cur_features.size());
      group_feature_start_[i] = cur_fidx;
      group_feature_cnt_[i] = cur_cnt_features;
      for (int j = 0; j < cur_cnt_features; ++j) {
        int real_fidx = cur_features[j];
        used_feature_map_[real_fidx] = cur_fidx;
        real_feature_idx_[cur_fidx] = real_fidx;
        feature2group_[cur_fidx] = i;
        feature2subfeature_[cur_fidx] = j;
        ++cur_fidx;
      }
      num_total_bin += feature_groups_[i]->num_total_bin_;
      group_bin_boundaries_.push_back(num_total_bin);
    }
  }
  std::unordered_set<std::string> feature_names_set;
  for (const auto& val : feature_names_) {
    feature_names_set.emplace(val);
  }
  for (const auto& val : other->feature_names_) {
    std::string new_name = val;
    int cnt = 2;
    while (feature_names_set.count(new_name)) {
      new_name = "D" + std::to_string(cnt) + "_" + val;
      ++cnt;
    }
    if (new_name != val) {
      Log::Warning(
        "Find the same feature name (%s) in Dataset::AddFeaturesFrom, change "
        "its name to (%s)",
        val.c_str(), new_name.c_str());
    }
    feature_names_set.emplace(new_name);
    feature_names_.push_back(new_name);
  }
  PushVector(&forced_bin_bounds_, other->forced_bin_bounds_);
  PushClearIfEmpty(&max_bin_by_feature_, num_total_features_,
                   other->max_bin_by_feature_, other->num_total_features_, -1);
  num_total_features_ += other->num_total_features_;
  for (size_t i = 0; i < (other->numeric_feature_map_).size(); ++i) {
    int feat_ind = other->numeric_feature_map_[i];
    if (feat_ind > -1) {
      numeric_feature_map_.push_back(feat_ind + num_numeric_features_);
    } else {
      numeric_feature_map_.push_back(-1);
    }
  }
  num_numeric_features_ += other->num_numeric_features_;
  if (has_raw_) {
    for (int i = 0; i < other->num_numeric_features_; ++i) {
      raw_data_.push_back(other->raw_data_[i]);
    }
    if (has_raw_double_) {
      if (other->has_raw_double_) {
        for (int i = 0; i < other->num_numeric_features_; ++i) {
          raw_data_double_.push_back(other->raw_data_double_[i]);
        }
      } else {
        for (int i = 0; i < other->num_numeric_features_; ++i) {
          std::vector<double> col_d(other->raw_data_[i].size());
          for (size_t r = 0; r < other->raw_data_[i].size(); ++r) {
            col_d[r] = static_cast<double>(other->raw_data_[i][r]);
          }
          raw_data_double_.push_back(std::move(col_d));
        }
      }
    }
  }
  #ifdef USE_CUDA
  // The columns just changed shape: the next use rebuilds them. A Booster
  // set up on this Dataset keeps a pointer to the old ones (its data
  // partition and tree learner), so they are retired, not freed, and live
  // as long as the Dataset.
  {
    std::lock_guard<std::mutex> lock(cuda_column_data_mutex_);
    RetireOrReclaimLocked(&cuda_column_data_);
    RetireOrReclaimLocked(&reusable_subrow_column_data_);
  }
  #endif  // USE_CUDA
}

const void* Dataset::GetColWiseData(
  const int feature_group_index,
  const int sub_feature_index,
  uint8_t* bit_type,
  bool* is_sparse,
  std::vector<BinIterator*>* bin_iterator,
  const int num_threads) const {
  return feature_groups_[feature_group_index]->GetColWiseData(sub_feature_index, bit_type, is_sparse, bin_iterator, num_threads);
}

const void* Dataset::GetColWiseData(
  const int feature_group_index,
  const int sub_feature_index,
  uint8_t* bit_type,
  bool* is_sparse,
  BinIterator** bin_iterator) const {
  return feature_groups_[feature_group_index]->GetColWiseData(sub_feature_index, bit_type, is_sparse, bin_iterator);
}

void Dataset::EnsureCUDAColumnData() const {
  #ifdef USE_CUDA
  if (device_type_ != std::string("cuda")) {
    return;
  }
  // The check is inside the lock. Ranks share one Dataset on the NCCL
  // path (NCCLGBDT::Init -> RunPerDevice -> CUDADataPartition), so this
  // runs concurrently; an unsynchronized read here is a data race. Every
  // caller is an Init/Reset path rather than a per-level loop, so an
  // uncontended lock costs nothing measurable.
  std::lock_guard<std::mutex> lock(cuda_column_data_mutex_);
  if (cuda_column_data_ == nullptr) {
    CreateCUDAColumnData();
  }
  #endif  // USE_CUDA
}

#ifdef USE_CUDA
const CUDAColumnData* Dataset::cuda_column_data() const {
  if (device_type_ != std::string("cuda")) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(cuda_column_data_mutex_);
  if (cuda_column_data_ == nullptr) {
    CreateCUDAColumnData();
  }
  if (cuda_column_data_ != nullptr) {
    cuda_column_data_->mark_pointer_handed_out();
  }
  return cuda_column_data_.get();
}
#endif  // USE_CUDA

void Dataset::ReleaseCUDAColumnData() {
  #ifdef USE_CUDA
  std::lock_guard<std::mutex> lock(cuda_column_data_mutex_);
  cuda_column_data_.reset(nullptr);
  reusable_subrow_column_data_.reset(nullptr);
  #endif  // USE_CUDA
}

#ifdef USE_CUDA
void Dataset::CreateCUDAColumnData() const {
  // Built into a local and published at the end: cuda_column_data_ must
  // never be observable between allocation and Init, or a reader sees a
  // non-null object with no columns in it.
  std::unique_ptr<CUDAColumnData> column_data_holder(
      new CUDAColumnData(num_data_, gpu_device_id_));
  column_data_holder->set_compress_sparse_columns(cuda_compressed_sparse_columns_);
  int num_columns = 0;
  std::vector<const void*> column_data;
  std::vector<BinIterator*> column_bin_iterator;
  std::vector<uint8_t> column_bit_type;
  int feature_index = 0;
  std::vector<int> feature_to_column(num_features_, -1);
  std::vector<uint32_t> feature_max_bins(num_features_, 0);
  std::vector<uint32_t> feature_min_bins(num_features_, 0);
  std::vector<uint32_t> feature_offsets(num_features_, 0);
  std::vector<uint32_t> feature_most_freq_bins(num_features_, 0);
  std::vector<uint32_t> feature_default_bin(num_features_, 0);
  std::vector<uint8_t> feature_missing_is_zero(num_features_, 0);
  std::vector<uint8_t> feature_missing_is_na(num_features_, 0);
  std::vector<uint8_t> feature_mfb_is_zero(num_features_, 0);
  std::vector<uint8_t> feature_mfb_is_na(num_features_, 0);
  for (int feature_group_index = 0; feature_group_index < num_groups_; ++feature_group_index) {
    if (feature_groups_[feature_group_index]->is_multi_val_) {
      for (int sub_feature_index = 0; sub_feature_index < feature_groups_[feature_group_index]->num_feature_; ++sub_feature_index) {
        uint8_t bit_type = 0;
        bool is_sparse = false;
        BinIterator* bin_iterator = nullptr;
        const void* one_column_data = GetColWiseData(feature_group_index,
                                                     sub_feature_index,
                                                     &bit_type,
                                                     &is_sparse,
                                                     &bin_iterator);
        column_data.emplace_back(one_column_data);
        column_bin_iterator.emplace_back(bin_iterator);
        column_bit_type.emplace_back(bit_type);
        feature_to_column[feature_index] = num_columns;
        ++num_columns;
        const BinMapper* feature_bin_mapper = FeatureBinMapper(feature_index);
        feature_max_bins[feature_index] = feature_max_bin(feature_index);
        feature_min_bins[feature_index] = feature_min_bin(feature_index);
        const uint32_t most_freq_bin = feature_bin_mapper->GetMostFreqBin();
        feature_offsets[feature_index] = static_cast<uint32_t>(most_freq_bin == 0);
        feature_most_freq_bins[feature_index] = most_freq_bin;
        feature_default_bin[feature_index] = feature_bin_mapper->GetDefaultBin();
        if (feature_bin_mapper->missing_type() == MissingType::Zero) {
          feature_missing_is_zero[feature_index] = 1;
          feature_missing_is_na[feature_index] = 0;
          if (feature_default_bin[feature_index] == feature_most_freq_bins[feature_index]) {
            feature_mfb_is_zero[feature_index] = 1;
          } else {
            feature_mfb_is_zero[feature_index] = 0;
          }
          feature_mfb_is_na[feature_index] = 0;
        } else if (feature_bin_mapper->missing_type() == MissingType::NaN) {
          feature_missing_is_zero[feature_index] = 0;
          feature_missing_is_na[feature_index] = 1;
          feature_mfb_is_zero[feature_index] = 0;
          if (feature_most_freq_bins[feature_index] + feature_min_bins[feature_index] == feature_max_bins[feature_index] &&
              feature_most_freq_bins[feature_index] > 0) {
            feature_mfb_is_na[feature_index] = 1;
          } else {
            feature_mfb_is_na[feature_index] = 0;
          }
        } else {
          feature_missing_is_zero[feature_index] = 0;
          feature_missing_is_na[feature_index] = 0;
          feature_mfb_is_zero[feature_index] = 0;
          feature_mfb_is_na[feature_index] = 0;
        }
        ++feature_index;
      }
    } else {
      uint8_t bit_type = 0;
      bool is_sparse = false;
      BinIterator* bin_iterator = nullptr;
      const void* one_column_data = GetColWiseData(feature_group_index,
                                                   -1,
                                                   &bit_type,
                                                   &is_sparse,
                                                   &bin_iterator);
      column_data.emplace_back(one_column_data);
      column_bin_iterator.emplace_back(bin_iterator);
      column_bit_type.emplace_back(bit_type);
      for (int sub_feature_index = 0; sub_feature_index < feature_groups_[feature_group_index]->num_feature_; ++sub_feature_index) {
        feature_to_column[feature_index] = num_columns;
        const BinMapper* feature_bin_mapper = FeatureBinMapper(feature_index);
        feature_max_bins[feature_index] = feature_max_bin(feature_index);
        feature_min_bins[feature_index] = feature_min_bin(feature_index);
        const uint32_t most_freq_bin = feature_bin_mapper->GetMostFreqBin();
        feature_offsets[feature_index] = static_cast<uint32_t>(most_freq_bin == 0);
        feature_most_freq_bins[feature_index] = most_freq_bin;
        feature_default_bin[feature_index] = feature_bin_mapper->GetDefaultBin();
        if (feature_bin_mapper->missing_type() == MissingType::Zero) {
          feature_missing_is_zero[feature_index] = 1;
          feature_missing_is_na[feature_index] = 0;
          if (feature_default_bin[feature_index] == feature_most_freq_bins[feature_index]) {
            feature_mfb_is_zero[feature_index] = 1;
          } else {
            feature_mfb_is_zero[feature_index] = 0;
          }
          feature_mfb_is_na[feature_index] = 0;
        } else if (feature_bin_mapper->missing_type() == MissingType::NaN) {
          feature_missing_is_zero[feature_index] = 0;
          feature_missing_is_na[feature_index] = 1;
          feature_mfb_is_zero[feature_index] = 0;
          if (feature_most_freq_bins[feature_index] + feature_min_bins[feature_index] == feature_max_bins[feature_index] &&
              feature_most_freq_bins[feature_index] > 0) {
            feature_mfb_is_na[feature_index] = 1;
          } else {
            feature_mfb_is_na[feature_index] = 0;
          }
        } else {
          feature_missing_is_zero[feature_index] = 0;
          feature_missing_is_na[feature_index] = 0;
          feature_mfb_is_zero[feature_index] = 0;
          feature_mfb_is_na[feature_index] = 0;
        }
        ++feature_index;
      }
      ++num_columns;
    }
  }
  const int zerocopy_cols = (cuda_zerocopy_cols_ >= 0)
                                ? cuda_zerocopy_cols_
                                : FalcataPlan::ReadZeroCopyCols();
  const bool allow_zero_copy_host_alias =
      zerocopy_cols == FalcataPlan::kZeroCopyColsAlways ||
      (zerocopy_cols == FalcataPlan::kZeroCopyColsAuto &&
       !GetCUDAHardware(gpu_device_id_).ats_bandwidth_cliff);
  column_data_holder->Init(num_columns,
                           column_data,
                           column_bin_iterator,
                           column_bit_type,
                           feature_max_bins,
                           feature_min_bins,
                           feature_offsets,
                           feature_most_freq_bins,
                           feature_default_bin,
                           feature_missing_is_zero,
                           feature_missing_is_na,
                           feature_mfb_is_zero,
                           feature_mfb_is_na,
                           feature_to_column,
                           allow_zero_copy_host_alias);
  RetireOrReclaimLocked(&cuda_column_data_);
  cuda_column_data_ = std::move(column_data_holder);
  RetireOrReclaimLocked(&reusable_subrow_column_data_);
}

#endif  // USE_CUDA

}  // namespace Falcata
