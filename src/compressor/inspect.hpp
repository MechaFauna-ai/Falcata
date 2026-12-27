/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_COMPRESSOR_INSPECT_HPP_
#define FALCATA_SRC_COMPRESSOR_INSPECT_HPP_

#include <cstdint>
#include <memory>

namespace Falcata {

class GBDT;

namespace Compressor {

constexpr int kInspectSummaryLen = 20;

/*!
 * \brief Inspect structural statistics of a GBDT ensemble in O(total_nodes).
 *
 * Writes 20 summary int64 values into \p out_summary:
 *   [0]  num_trees
 *   [1]  total_internal_nodes
 *   [2]  total_leaves
 *   [3]  min_leaves
 *   [4]  max_leaves
 *   [5]  max_depth
 *   [6]  num_features
 *   [7]  has_cat
 *   [8]  has_oblique
 *   [9]  is_linear
 *   [10] average_output
 *   [11] num_tree_per_iteration
 *   [12] leaf_value_dim
 *   [13] is_binary
 *   [14] num_trees_le_32
 *   [15] num_trees_33_64
 *   [16] num_trees_gt_64
 *   [17] total_splits
 *   [18] unique_thresholds
 *   [19] num_class
 *
 * If \p out_per_tree_leaves is non-null, writes per-tree leaf counts for up to
 * \p max_trees trees.
 */
void InspectBoosterStructure(const GBDT& gbdt,
                             int64_t* out_summary,
                             int32_t* out_per_tree_leaves,
                             int32_t max_trees);

/*!
 * \brief Clone a subset of trees from \p gbdt into a new standalone GBDT.
 */
std::unique_ptr<GBDT> ExtractTreeSubset(const GBDT& gbdt,
                                        const int32_t* tree_indices,
                                        int32_t num_indices,
                                        bool average_output);

/*!
 * \brief Apply \p gbdt's exact average_output divisor and ObjectiveFunction::ConvertOutput
 *        to a 1-D raw-score array (single output per row).
 */
void ConvertRawScores(const GBDT& gbdt,
                      const double* raw_scores,
                      int64_t nrow,
                      int64_t num_iteration,
                      int num_threads,
                      double* out_scores);

}  // namespace Compressor
}  // namespace Falcata

#endif  // FALCATA_SRC_COMPRESSOR_INSPECT_HPP_
