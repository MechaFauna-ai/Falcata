/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Born-Again Tree Ensembles (Vidal & Schiffer, ICML 2020):
 * Compiles an axis-aligned tree ensemble into a single, functionally identical
 * decision tree via dynamic programming over hyper-rectangles (with exact
 * depth-leaves / leaves-depth objectives and a fast lossless heuristic mode).
 */
#ifndef FALCATA_SRC_COMPRESSOR_BORN_AGAIN_HPP_
#define FALCATA_SRC_COMPRESSOR_BORN_AGAIN_HPP_

#include <cstdint>
#include <memory>
#include <string>

namespace Falcata {

class GBDT;

namespace Compressor {

enum class BornAgainMode : int {
  kSign = 0,   // Exact decision boundary F(x) > decision_threshold (binary classification)
  kExact = 1,  // Exact ensemble output F(x) within tolerance (regression or exact raw margin)
};

enum class BornAgainObjective : int {
  kDepthLeaves = 0,  // Minimize depth first, then number of leaves (Vidal & Schiffer DL)
  kLeavesDepth = 1,  // Minimize number of leaves first, then depth (Vidal & Schiffer LD)
  kHeuristic = 2,    // Fast lossless top-down heuristic (no exhaustive DP search)
};

struct BornAgainConfig {
  BornAgainMode mode = BornAgainMode::kSign;
  BornAgainObjective objective = BornAgainObjective::kDepthLeaves;
  double decision_threshold = 0.0;  // Raw-score boundary for kSign (0.0 == prob 0.5)
  double tolerance = 1e-9;          // Max value range inside a leaf for kExact
  int64_t max_dp_states = 500000;   // Safety cap on DP memoized states
  int64_t max_leaves = 1000000;     // Safety cap on emitted tree leaves
  double time_limit_s = 30.0;       // Wall-clock budget for DP search
  bool fallback_to_heuristic = true;
  bool post_prune = true;
};

struct BornAgainStats {
  int original_num_trees = 0;
  int original_num_nodes = 0;
  int original_num_leaves = 0;
  int original_max_depth = 0;
  int compressed_num_nodes = 0;
  int compressed_num_leaves = 0;
  int compressed_max_depth = 0;
  int active_features = 0;
  int total_unique_thresholds = 0;
  int64_t dp_states_visited = 0;
  int64_t dp_cache_hits = 0;
  int64_t pruned_merges = 0;
  bool exact_optimal = false;
  bool lossless = false;
  bool hit_budget = false;
  double compress_time_s = 0.0;
};

/*!
 * \brief Compile a GBDT ensemble into a single functionally equivalent Born-Again GBDT.
 * \param gbdt Source trained GBDT ensemble (single-output axis-aligned numerical trees).
 * \param config Born-Again compiler configuration.
 * \param out_stats Optional output statistics struct.
 * \return A new single-tree GBDT identical to `gbdt` under `config.mode`.
 */
std::unique_ptr<GBDT> CompressBornAgain(
    const GBDT& gbdt,
    const BornAgainConfig& config,
    BornAgainStats* out_stats = nullptr);

}  // namespace Compressor
}  // namespace Falcata

#endif  // FALCATA_SRC_COMPRESSOR_BORN_AGAIN_HPP_
