/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_SRC_BOOSTING_CUDA_NCCL_ROW_SPLIT_HPP_
#define FALCATA_SRC_BOOSTING_CUDA_NCCL_ROW_SPLIT_HPP_

#include <Falcata/meta.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace Falcata {

// The data-parallel multi-GPU row split, kept free of CUDA so tests/cpp_tests can pin it on a CPU build.
// The rows of one machine are cut into num_ranks consecutive chunks of ceil(num_data / num_ranks) rows, rank r taking
// [r * chunk, (r + 1) * chunk) clipped to num_data. num_ranks is the number of ranks that TRAIN on this machine (the
// NCCL topology's num_gpu(): num_gpu clamped to the device count, or the size of gpu_device_id_list), never the
// number of devices the machine has: dividing by the device count left the rows past num_ranks * chunk on no rank.
struct NCCLRowRange {
  data_size_t start;
  data_size_t end;
  data_size_t num_data() const { return end - start; }
};

// Rows of the largest rank's share (rank 0's): ceil(num_data / num_ranks).
inline data_size_t NCCLMaxNumDataPerRank(const data_size_t num_data, const int num_ranks) {
  const int64_t ranks = std::max(num_ranks, 1);
  return static_cast<data_size_t>((static_cast<int64_t>(num_data) + ranks - 1) / ranks);
}

// Rank `rank`'s rows. Every row lands on exactly one rank and the counts sum to num_data; a rank past the last row
// (num_data < num_ranks, or a short tail chunk) gets an empty range at num_data, never a negative count.
inline NCCLRowRange NCCLRankRowRange(const data_size_t num_data, const int num_ranks, const int rank) {
  const int64_t chunk = NCCLMaxNumDataPerRank(num_data, num_ranks);
  const int64_t start = std::min<int64_t>(chunk * rank, num_data);
  const int64_t end = std::min<int64_t>(start + chunk, num_data);
  return {static_cast<data_size_t>(start), static_cast<data_size_t>(end)};
}

// Whether the split leaves some rank without rows (num_data < num_ranks, or 9 rows over 4 ranks: 3, 3, 3, 0). An
// empty rank cannot train: its score updater divides by its row count and its kernels launch empty grids, so
// NCCLGBDT::Init refuses such a split.
inline bool NCCLAnyEmptyRank(const data_size_t num_data, const int num_ranks) {
  for (int rank = 0; rank < num_ranks; ++rank) {
    if (NCCLRankRowRange(num_data, num_ranks, rank).num_data() == 0) {
      return true;
    }
  }
  return false;
}

// Query-aligned data-parallel row split: partitions whole queries across num_ranks ranks so no
// query is ever cut in half across GPUs (required for ranking objectives and bagging_by_query).
// Returns false if fewer than num_ranks non-empty queries exist (cannot give every rank >= 1 row
// without splitting a query); otherwise fills rank's [start, end).
inline bool NCCLRankRowRangeQueryAligned(const data_size_t num_data,
                                         const data_size_t* query_boundaries,
                                         const data_size_t num_queries,
                                         const int num_ranks,
                                         const int rank,
                                         NCCLRowRange* out_range) {
  if (num_ranks <= 1 || query_boundaries == nullptr || num_queries <= 0) {
    *out_range = NCCLRankRowRange(num_data, num_ranks, rank);
    return out_range->num_data() > 0;
  }
  // Collect non-empty query end indices.
  data_size_t nonempty_q = 0;
  for (data_size_t q = 0; q < num_queries; ++q) {
    if (query_boundaries[q + 1] > query_boundaries[q]) {
      ++nonempty_q;
    }
  }
  if (nonempty_q < static_cast<data_size_t>(num_ranks)) {
    return false;
  }
  // Assign whole queries greedily to balance row count while reserving >= 1 non-empty query
  // for each remaining rank.
  data_size_t cur_q = 0;
  data_size_t rem_nonempty = nonempty_q;
  data_size_t prev_end = 0;
  for (int r = 0; r < num_ranks; ++r) {
    const int ranks_left = num_ranks - r;
    if (r == num_ranks - 1) {
      if (r == rank) {
        *out_range = {prev_end, num_data};
      }
      return (num_data > prev_end);
    }
    const data_size_t remaining_rows = num_data - prev_end;
    const int64_t target_rows = (static_cast<int64_t>(remaining_rows) + ranks_left - 1) / ranks_left;
    data_size_t taken_rows = 0;
    data_size_t taken_nonempty = 0;
    while (cur_q < num_queries) {
      const data_size_t q_len = query_boundaries[cur_q + 1] - query_boundaries[cur_q];
      const bool is_nonempty = (q_len > 0);
      // Must leave at least (ranks_left - 1) non-empty queries for subsequent ranks.
      if (is_nonempty && rem_nonempty - 1 < static_cast<data_size_t>(ranks_left - 1)) {
        break;
      }
      // Once this rank has >= 1 non-empty query, stop before crossing target if already closer.
      if (taken_nonempty > 0 && taken_rows + q_len > target_rows &&
          (taken_rows + q_len - target_rows) > (target_rows - taken_rows)) {
        break;
      }
      taken_rows += q_len;
      if (is_nonempty) {
        ++taken_nonempty;
        --rem_nonempty;
      }
      ++cur_q;
      if (taken_nonempty > 0 && taken_rows >= target_rows) {
        break;
      }
    }
    const data_size_t cur_end = query_boundaries[cur_q];
    if (r == rank) {
      *out_range = {prev_end, cur_end};
    }
    if (cur_end <= prev_end) {
      return false;
    }
    prev_end = cur_end;
  }
  return true;
}

// Element offset of row `row` of class `class_id` in a class-major buffer holding `num_rows` rows per class (the
// gradients, hessians and scores). Computed in size_t: num_class * num_data passes INT32_MAX on large multiclass data
// (100M rows x 22 classes), where the int product wrapped.
inline size_t NCCLClassMajorOffset(const int class_id, const data_size_t num_rows, const data_size_t row = 0) {
  return static_cast<size_t>(class_id) * static_cast<size_t>(num_rows) + static_cast<size_t>(row);
}

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_CUDA_NCCL_ROW_SPLIT_HPP_
