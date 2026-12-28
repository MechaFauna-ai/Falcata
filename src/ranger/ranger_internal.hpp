/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_RANGER_RANGER_INTERNAL_HPP_
#define FALCATA_SRC_RANGER_RANGER_INTERNAL_HPP_

#include <Falcata/ranger_forest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace Falcata {
namespace ranger_detail {

constexpr int32_t kMaxDepthCap = 32;

struct BinnedRangerData {
  int32_t n_rows = 0;
  int32_t n_features = 0;
  std::vector<uint8_t> bins;  // column-major [n_features, n_rows]
  std::vector<int32_t> num_bins;
  std::vector<int32_t> bin_offsets;
  std::vector<double> bin_bounds;
  std::vector<uint8_t> is_categorical;
  // Smallest and largest training value of every bin; only with sklearn_rules.
  std::vector<int32_t> value_offsets;  // [n_features + 1] into value_lo / value_hi
  std::vector<float> value_lo;
  std::vector<float> value_hi;

  // Threshold of a split after ``bin``; ``next_bin`` is the next bin with rows of the node, or the missing bin. With
  // sklearn_rules it is the middle between the two neighbouring values, so that rows that did not train the node fall on
  // the nearer side. Without a next bin, every value goes left.
  double SplitThreshold(int32_t feature, uint8_t bin, uint8_t next_bin) const {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const size_t f = static_cast<size_t>(feature);
    if (value_offsets.empty()) {
      const int32_t n_bounds = bin_offsets[f + 1] - bin_offsets[f];
      return bin < n_bounds ? bin_bounds[static_cast<size_t>(bin_offsets[f] + bin)] : kInf;
    }
    if (next_bin == kRangerMissingBin) return kInf;
    return 0.5 * (static_cast<double>(value_hi[static_cast<size_t>(value_offsets[f] + bin)]) +
                  static_cast<double>(value_lo[static_cast<size_t>(value_offsets[f] + next_bin)]));
  }

  // Stores a split of a feature that is used as a number. Prediction compares the values of numeric features with the
  // threshold, and the bins of categories (their codes) with split_bin, whose code must be the threshold.
  void SetNumericSplit(int32_t feature, uint8_t bin, uint8_t next_bin, int32_t node, RangerTree* tree) const {
    const size_t f = static_cast<size_t>(feature);
    double threshold = SplitThreshold(feature, bin, next_bin);
    if (is_categorical[f] != 0u && !value_offsets.empty()) {
      // the last category up to the threshold; the node has no rows of those after ``bin``
      const double* codes = bin_bounds.data() + bin_offsets[f];
      const int32_t n_codes = bin_offsets[f + 1] - bin_offsets[f];
      while (bin + 1 < n_codes && codes[bin + 1] <= threshold) ++bin;
      threshold = codes[bin];
    }
    tree->split_bin[static_cast<size_t>(node)] = bin;
    tree->split_threshold[static_cast<size_t>(node)] = threshold;
  }
};

// ``fit_rows`` (optional, [n_rows]) limits the rows that decide the bin boundaries of numeric features; every row is
// binned.
BinnedRangerData BinRangerFeatures(const RangerFitInput& input, int32_t max_bin, int32_t n_threads,
                                   const uint8_t* fit_rows = nullptr);

// Fills ``value_offsets``, ``value_lo`` and ``value_hi`` from the rows in ``fit_rows`` (null: all).
void ComputeBinValueRanges(const RangerFitInput& input, int32_t n_threads, const uint8_t* fit_rows,
                           BinnedRangerData* binned);

// Whether a tree can draw the row. With sklearn_rules a class weight of 0 leaves the rows of the class out.
bool CanDraw(const RangerFitInput& input, const RangerParams& params, int32_t row);

// Bins the features for FitRangerForest. With sklearn_rules, rows that no tree can draw have no part in the bins.
BinnedRangerData BinForForest(const RangerFitInput& input, const RangerParams& params, int32_t n_threads);

// Side of missing values at a split. ``tried`` is the better side for those of the node. Without any, sklearn_rules
// send a missing value met later to the child with more rows.
inline uint8_t MissingSide(const RangerParams& params, bool node_has_missing, uint8_t tried, int32_t n_left,
                           int32_t n_right) {
  if (params.sklearn_rules == 0 || node_has_missing) return tried;
  return n_left > n_right ? 1u : 0u;
}

void SampleTreeRows(const RangerFitInput& input,
                    const RangerParams& params,
                    int32_t tree_id,
                    std::vector<uint16_t>* out_inbag,
                    std::vector<int32_t>* out_active_rows);

// Candidates ``skip`` .. ``skip + mtry - 1`` of the node's random feature order; the features that are always tried come
// with ``skip == 0``. Empty when the order is exhausted. ``node_key`` is the node's id, or its GeurtsRootKey /
// GeurtsChildKey with sklearn_rules, so that the draws do not depend on the order in which the nodes are grown.
void SampleCandidateFeatures(const RangerFitInput& input,
                             const RangerParams& params,
                             int32_t tree_id,
                             uint64_t node_key,
                             int32_t mtry,
                             bool air_mode,
                             const std::vector<uint8_t>& always_mask,
                             const std::vector<int32_t>& always_list,
                             const std::vector<int32_t>& non_always_pool,
                             std::vector<int32_t>* out_cands,
                             int32_t skip = 0);

// Checks the options of the rules other than kRangerSplitGeurts and turns num_draws into a sample fraction.
RangerParams ResolveRangerParams(const RangerFitInput& input, const RangerParams& params);

// Normalized importances as in scikit-learn: those of each tree, averaged over the trees.
void AverageTreeImportances(const std::vector<std::vector<double>>& tree_importance, std::vector<double>* normalized);

void ComputeOOBAndPermImportance(const RangerFitInput& input,
                                 const RangerParams& params,
                                 const BinnedRangerData& binned,
                                 const std::vector<uint16_t>& inbag_all,
                                 RangerForestModel* model);

// kRangerSplitGeurts (geurts_forest.cpp, cuda/cuda_geurts_forest.cu, metal/metal_geurts_forest.mm)
std::unique_ptr<RangerForestModel> FitGeurtsForestCPU(const RangerFitInput& input, const RangerParams& params);
#ifdef USE_CUDA
std::unique_ptr<RangerForestModel> FitGeurtsForestCUDA(const RangerFitInput& input, const RangerParams& params);
#endif
#ifdef USE_METAL
bool ShouldUseMetalGeurts(const RangerFitInput& input, const RangerParams& params);
std::unique_ptr<RangerForestModel> FitGeurtsForestMetal(const RangerFitInput& input, const RangerParams& params);
bool MetalGeurtsVerifySoftFP64(const std::vector<double>& a,
                               const std::vector<double>& b,
                               const std::vector<float>& f,
                               const std::vector<int64_t>& iv,
                               size_t* out_first_bad_idx,
                               int* out_first_bad_op);
#endif

}  // namespace ranger_detail
}  // namespace Falcata

#endif  // FALCATA_SRC_RANGER_RANGER_INTERNAL_HPP_
