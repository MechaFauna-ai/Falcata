/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_CV_FOLDS_HPP_
#define FALCATA_SRC_IO_CV_FOLDS_HPP_

#include <Falcata/c_api.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Falcata {

namespace detail {

// Matches NumPy RandomState(seed) (MT19937 + bitmask rejection rk_interval) bit-for-bit
// so C++ native fold shuffling preserves exact backwards compatibility with historical seeds.
class FoldMT19937 {
 public:
  explicit FoldMT19937(uint64_t seed) : gen_(static_cast<uint32_t>(seed)) {}

  // Unbiased integer in [0, max_inclusive] using NumPy's exact rk_interval bitmask algorithm.
  uint64_t NextInterval(uint64_t max_inclusive) {
    if (max_inclusive == 0) {
      return 0;
    }
    uint64_t mask = max_inclusive;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    mask |= mask >> 32;
    if (max_inclusive <= UINT64_C(0xFFFFFFFF)) {
      const uint32_t m32 = static_cast<uint32_t>(mask);
      while (true) {
        const uint32_t v = gen_() & m32;
        if (v <= static_cast<uint32_t>(max_inclusive)) {
          return static_cast<uint64_t>(v);
        }
      }
    }
    while (true) {
      const uint64_t hi = static_cast<uint64_t>(gen_());
      const uint64_t lo = static_cast<uint64_t>(gen_());
      const uint64_t v = ((hi << 32) | lo) & mask;
      if (v <= max_inclusive) {
        return v;
      }
    }
  }

 private:
  std::mt19937 gen_;
};

template <typename T>
inline void ShuffleInPlace(std::vector<T>* vec, FoldMT19937* rng) {
  const size_t n = vec->size();
  for (size_t i = n; i > 1; --i) {
    const size_t j = static_cast<size_t>(rng->NextInterval(static_cast<uint64_t>(i - 1)));
    std::swap((*vec)[i - 1], (*vec)[j]);
  }
}

}  // namespace detail

inline void BuildFoldIds(int64_t num_data,
                         int32_t nfold,
                         int mode,
                         int shuffle,
                         uint64_t seed,
                         const double* labels,
                         const int64_t* groups,
                         int32_t* out_fold_ids) {
  if (num_data < 2) {
    Log::Fatal("FLC_BuildFoldIds: num_data (%" PRId64 ") must be >= 2", num_data);
  }
  if (nfold < 2 || static_cast<int64_t>(nfold) > num_data) {
    Log::Fatal("FLC_BuildFoldIds: nfold (%d) must be in [2, %" PRId64 "]", nfold, num_data);
  }
  CHECK_NOTNULL(out_fold_ids);

  detail::FoldMT19937 rng(seed);

  if (mode == C_API_CV_FOLD_KFOLD) {
    std::vector<int64_t> order(static_cast<size_t>(num_data));
    std::iota(order.begin(), order.end(), int64_t{0});
    if (shuffle != 0) {
      detail::ShuffleInPlace(&order, &rng);
    }
    const int64_t base = num_data / nfold;
    const int64_t rem = num_data % nfold;
    int64_t offset = 0;
    for (int32_t f = 0; f < nfold; ++f) {
      const int64_t sz = base + (f < rem ? 1 : 0);
      for (int64_t i = 0; i < sz; ++i) {
        out_fold_ids[order[static_cast<size_t>(offset + i)]] = f;
      }
      offset += sz;
    }
    return;
  }

  if (mode == C_API_CV_FOLD_STRATIFIED) {
    if (labels == nullptr) {
      Log::Fatal("FLC_BuildFoldIds: labels must be non-null for C_API_CV_FOLD_STRATIFIED");
    }
    // Collect row indices per distinct integer class label in first-appearance order
    // (matching sklearn.model_selection.StratifiedKFold >= 0.24).
    std::unordered_map<double, size_t> class_to_idx;
    std::vector<std::vector<int64_t>> class_rows;
    class_to_idx.reserve(64);
    for (int64_t i = 0; i < num_data; ++i) {
      double v = labels[i];
      if (!std::isfinite(v)) {
        Log::Fatal("FLC_BuildFoldIds: label must be finite for stratified CV (got non-finite at row %" PRId64 ")", i);
      }
      if (std::trunc(v) != v) {
        Log::Fatal(
            "FLC_BuildFoldIds: StratifiedKFold requires discrete integer class labels; got non-integer value %.17g "
            "at row %" PRId64 " (pass stratified=False for continuous regression targets)",
            v, i);
      }
      if (v == 0.0) {
        v = 0.0;
      }
      auto it = class_to_idx.find(v);
      if (it == class_to_idx.end()) {
        const size_t cid = class_rows.size();
        class_to_idx.emplace(v, cid);
        class_rows.emplace_back();
        class_rows.back().push_back(i);
      } else {
        class_rows[it->second].push_back(i);
      }
    }

    int64_t min_class_count = num_data;
    int64_t max_class_count = 0;
    for (const auto& rows : class_rows) {
      const int64_t sz = static_cast<int64_t>(rows.size());
      min_class_count = std::min<int64_t>(min_class_count, sz);
      max_class_count = std::max<int64_t>(max_class_count, sz);
    }
    if (max_class_count < static_cast<int64_t>(nfold)) {
      Log::Fatal(
          "FLC_BuildFoldIds: nfold=%d cannot be greater than the number of members in each class "
          "(largest class has only %" PRId64 " members; pass stratified=False for regression)",
          nfold, max_class_count);
    }
    if (min_class_count < static_cast<int64_t>(nfold)) {
      Log::Warning("The least populated class in y has only %" PRId64 " members, which is less than nfold=%d.",
                   min_class_count, nfold);
    }

    // Maintain balanced fold sizes: each class (in first-appearance order) gives floor(n_c / K) to every fold
    // plus +1 to the (n_c % K) folds with currently smallest total count (tie-break smallest fold index).
    // When shuffle != 0, shuffle the per-class fold labels (matching sklearn StratifiedKFold bit-for-bit).
    std::vector<int64_t> fold_sizes(static_cast<size_t>(nfold), 0);
    std::vector<int32_t> fold_order(static_cast<size_t>(nfold));
    std::vector<int64_t> per_fold(static_cast<size_t>(nfold));
    std::vector<int32_t> fold_lbl;
    for (const auto& rows : class_rows) {
      const int64_t nc = static_cast<int64_t>(rows.size());
      const int64_t base = nc / nfold;
      const int64_t rem = nc % nfold;

      std::iota(fold_order.begin(), fold_order.end(), int32_t{0});
      if (rem > 0) {
        std::stable_sort(fold_order.begin(), fold_order.end(),
                         [&](int32_t a, int32_t b) { return fold_sizes[a] < fold_sizes[b]; });
      }
      std::fill(per_fold.begin(), per_fold.end(), base);
      for (int64_t r = 0; r < rem; ++r) {
        per_fold[static_cast<size_t>(fold_order[static_cast<size_t>(r)])] += 1;
      }

      if (shuffle != 0) {
        fold_lbl.clear();
        fold_lbl.reserve(static_cast<size_t>(nc));
        for (int32_t f = 0; f < nfold; ++f) {
          fold_lbl.insert(fold_lbl.end(), static_cast<size_t>(per_fold[static_cast<size_t>(f)]), f);
          fold_sizes[static_cast<size_t>(f)] += per_fold[static_cast<size_t>(f)];
        }
        detail::ShuffleInPlace(&fold_lbl, &rng);
        for (int64_t j = 0; j < nc; ++j) {
          out_fold_ids[rows[static_cast<size_t>(j)]] = fold_lbl[static_cast<size_t>(j)];
        }
      } else {
        int64_t pos = 0;
        for (int32_t f = 0; f < nfold; ++f) {
          const int64_t take = per_fold[static_cast<size_t>(f)];
          for (int64_t j = 0; j < take; ++j) {
            out_fold_ids[rows[static_cast<size_t>(pos + j)]] = f;
          }
          pos += take;
          fold_sizes[static_cast<size_t>(f)] += take;
        }
      }
    }
    return;
  }

  if (mode == C_API_CV_FOLD_GROUP) {
    if (groups == nullptr) {
      Log::Fatal("FLC_BuildFoldIds: groups must be non-null for C_API_CV_FOLD_GROUP");
    }
    std::unordered_map<int64_t, int32_t> gid_to_compact;
    gid_to_compact.reserve(static_cast<size_t>(std::min<int64_t>(num_data, 1024)));
    std::vector<int64_t> unique_gids;
    std::vector<int64_t> group_counts;
    std::vector<int32_t> row_compact(static_cast<size_t>(num_data));

    for (int64_t i = 0; i < num_data; ++i) {
      const int64_t g = groups[i];
      auto it = gid_to_compact.find(g);
      if (it == gid_to_compact.end()) {
        if (unique_gids.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
          Log::Fatal("FLC_BuildFoldIds: number of unique groups exceeds int32 maximum");
        }
        const int32_t cid = static_cast<int32_t>(unique_gids.size());
        gid_to_compact.emplace(g, cid);
        unique_gids.push_back(g);
        group_counts.push_back(1);
        row_compact[static_cast<size_t>(i)] = cid;
      } else {
        group_counts[static_cast<size_t>(it->second)] += 1;
        row_compact[static_cast<size_t>(i)] = it->second;
      }
    }

    const size_t num_groups = unique_gids.size();
    if (num_groups < static_cast<size_t>(nfold)) {
      Log::Fatal("FLC_BuildFoldIds: number of unique groups (%zu) must be >= nfold (%d)", num_groups, nfold);
    }

    std::vector<int32_t> group_order(num_groups);
    std::iota(group_order.begin(), group_order.end(), int32_t{0});
    std::vector<int32_t> group_to_fold(num_groups, 0);

    if (shuffle != 0) {
      // Sort unique group IDs first so shuffle is independent of row arrival order.
      std::sort(group_order.begin(), group_order.end(),
                [&](int32_t a, int32_t b) { return unique_gids[a] < unique_gids[b]; });
      detail::ShuffleInPlace(&group_order, &rng);
      const size_t base = num_groups / static_cast<size_t>(nfold);
      const size_t rem = num_groups % static_cast<size_t>(nfold);
      size_t offset = 0;
      for (int32_t f = 0; f < nfold; ++f) {
        const size_t sz = base + (static_cast<size_t>(f) < rem ? 1 : 0);
        for (size_t j = 0; j < sz; ++j) {
          group_to_fold[static_cast<size_t>(group_order[offset + j])] = f;
        }
        offset += sz;
      }
    } else {
      // Match sklearn.model_selection.GroupKFold(shuffle=False) exact tie-breaking:
      // largest count first; among equal counts, largest group_id first.
      std::sort(group_order.begin(), group_order.end(), [&](int32_t a, int32_t b) {
        if (group_counts[a] != group_counts[b]) {
          return group_counts[a] > group_counts[b];
        }
        return unique_gids[a] > unique_gids[b];
      });

      if (nfold <= 64) {
        std::vector<int64_t> fold_sizes(static_cast<size_t>(nfold), 0);
        for (int32_t cid : group_order) {
          int32_t best_f = 0;
          int64_t best_sz = fold_sizes[0];
          for (int32_t f = 1; f < nfold; ++f) {
            if (fold_sizes[static_cast<size_t>(f)] < best_sz) {
              best_sz = fold_sizes[static_cast<size_t>(f)];
              best_f = f;
            }
          }
          group_to_fold[static_cast<size_t>(cid)] = best_f;
          fold_sizes[static_cast<size_t>(best_f)] += group_counts[static_cast<size_t>(cid)];
        }
      } else {
        using FoldEntry = std::pair<int64_t, int32_t>;
        std::priority_queue<FoldEntry, std::vector<FoldEntry>, std::greater<FoldEntry>> pq;
        for (int32_t f = 0; f < nfold; ++f) {
          pq.emplace(0, f);
        }
        for (int32_t cid : group_order) {
          const auto top = pq.top();
          pq.pop();
          group_to_fold[static_cast<size_t>(cid)] = top.second;
          pq.emplace(top.first + group_counts[static_cast<size_t>(cid)], top.second);
        }
      }
    }

    for (int64_t i = 0; i < num_data; ++i) {
      out_fold_ids[i] = group_to_fold[static_cast<size_t>(row_compact[static_cast<size_t>(i)])];
    }
    return;
  }

  Log::Fatal("FLC_BuildFoldIds: invalid mode %d (expected 0=KFOLD, 1=STRATIFIED, 2=GROUP)", mode);
}

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_CV_FOLDS_HPP_
