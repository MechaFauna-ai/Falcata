/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * QuickScorer (Lucchese et al., SIGIR 2015), v-QuickScorer (Lucchese et al., SIGIR 2016),
 * and RapidScorer (Ye et al., KDD 2018):
 * Drops per-tree pointer-chasing traversal by sorting thresholds per feature across
 * tree blocks, scanning each feature once with early exit, and using bitvectors
 * (+ AVX2 8-row SIMD, cross-tree threshold merging, and epitome masks) to locate
 * every tree's exit leaf losslessly.
 */
#ifndef FALCATA_SRC_COMPRESSOR_QUICKSCORER_HPP_
#define FALCATA_SRC_COMPRESSOR_QUICKSCORER_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "embedded_transform.hpp"

namespace Falcata {

class GBDT;
class ObjectiveFunction;

namespace Compressor {

enum class QuickScorerVariant : int {
  kQuickScorer = 0,   // Scalar threshold-sorted feature scanning + bitvector AND + ctzll
  kVQuickScorer = 1,  // AVX2 8-row SIMD vectorized QuickScorer
  kRapidScorer = 2,   // Cross-tree merged thresholds + epitome bitmasks + AVX2 8-row SIMD
};

struct QuickScorerConfig {
  QuickScorerVariant variant = QuickScorerVariant::kRapidScorer;
  int block_size = 0;  // Trees per bitvector block (<= 0 = auto adaptive L2 sizing; > 0 = explicit)
};

struct QuickScorerStats {
  int variant = 2;
  int original_num_trees = 0;
  int original_num_nodes = 0;
  int original_num_leaves = 0;
  int original_max_depth = 0;
  int num_blocks = 0;
  int num_single_word_trees = 0;
  int num_wide_trees = 0;
  int active_features = 0;
  int64_t total_splits = 0;
  int64_t unique_thresholds = 0;
  int64_t total_mask_updates = 0;
  int64_t memory_bytes = 0;
  bool used_avx2 = false;
  double compress_time_s = 0.0;
};

struct QuickScorerBlock {
  int num_trees = 0;
  int total_words = 0;
  bool all_single_word = true;

  // Per-tree leaf lookup table:
  //   - if all_single_word: tree_leaf_offset[t] + ctzll(bv[t])
  //   - else: word range [tree_word_offset[t], tree_word_offset[t] + tree_num_words[t])
  std::vector<int32_t> tree_word_offset;
  std::vector<int32_t> tree_num_words;
  std::vector<int32_t> tree_leaf_offset;
  std::vector<double> leaf_values;

  // Active features present in this block (original feature indices and model-compact indices).
  std::vector<int32_t> active_features;
  std::vector<int32_t> active_compact_features;

  // Unmerged (QuickScorer / v-QuickScorer) per-feature arrays with +INF sentinel per feature:
  std::vector<int32_t> feat_entry_begin;  // index into thresholds_f32 / thresholds_f64
  std::vector<float> thresholds_f32;
  std::vector<double> thresholds_f64;
  std::vector<uint16_t> entry_word_id;
  std::vector<uint64_t> entry_mask;

  // Merged (RapidScorer) per-feature unique thresholds (f32 and f64 views) with +INF sentinel:
  std::vector<int32_t> feat_merged_f32_begin;
  std::vector<float> merged_thr_f32;
  std::vector<int32_t> merged_upd_f32_begin;  // CSR offsets into merged_upd_f32_*
  std::vector<uint16_t> merged_upd_f32_wid;
  std::vector<uint64_t> merged_upd_f32_mask;

  std::vector<int32_t> feat_merged_f64_begin;
  std::vector<double> merged_thr_f64;
  std::vector<int32_t> merged_upd_f64_begin;
  std::vector<uint16_t> merged_upd_f64_wid;
  std::vector<uint64_t> merged_upd_f64_mask;

  // Pre-combined NaN-goes-right masks per active feature (respecting exact MissingType).
  std::vector<int32_t> feat_nan_begin;
  std::vector<int32_t> feat_nan_end;
  std::vector<uint16_t> nan_wid;
  std::vector<uint64_t> nan_mask;

  // Pre-combined Zero-goes-right masks per active feature (used only when has_zero_missing).
  bool has_zero_missing = false;
  std::vector<uint8_t> feat_has_zero_missing;
  std::vector<int32_t> feat_zero_begin;
  std::vector<int32_t> feat_zero_end;
  std::vector<uint16_t> zero_wid;
  std::vector<uint64_t> zero_mask;
};

class QuickScorerModel {
 public:
  QuickScorerModel() = default;
  ~QuickScorerModel() = default;

  void PredictFloat32(const float* data,
                      int64_t num_rows,
                      int num_cols,
                      bool raw_score,
                      int num_threads,
                      double* out) const;

  void PredictFloat64(const double* data,
                      int64_t num_rows,
                      int num_cols,
                      bool raw_score,
                      int num_threads,
                      double* out) const;

  const QuickScorerStats& stats() const { return stats_; }
  int num_features() const { return num_features_; }
  int64_t MemoryBytes() const;

 private:
  friend std::unique_ptr<QuickScorerModel> CompressQuickScorer(
      const GBDT& gbdt,
      const QuickScorerConfig& config,
      QuickScorerStats* out_stats);

  /*!
   * \brief Thresholds that float32 cannot represent, grouped by the float32 just below them, per active feature.
   *
   * PredictFloat64 rounds each value to a float32 that takes the same side of every threshold, so it can use the
   * float32 AVX2 kernels with identical results. Rounding up is right unless a threshold lies between the value and
   * the next float32 above it; these groups find those cases.
   */
  struct RoundingGroup {
    float below;         // the thresholds' float32 value, as the float32 kernels compare it
    double min_threshold;
    double max_threshold;
  };

  void BuildRoundingGroups();
  /*! \brief Round one row's active features for the float32 kernels; false if no float32 is right for some value. */
  bool RoundRowToFloat32(const double* row, float* out) const;
  /*! \brief PredictFloat32 / PredictFloat64 on rows that hold the model's own features (embedded transform applied) */
  void PredictFloat32Features(const float* data, int64_t num_rows, int num_cols, bool raw_score, int num_threads,
                              double* out) const;
  void PredictFloat64Scalar(const double* data, int64_t num_rows, int num_cols, bool raw_score, int num_threads,
                            double* out) const;

  int num_features_ = 0;
  double average_divisor_ = 1.0;
  double constant_bias_ = 0.0;
  QuickScorerVariant variant_ = QuickScorerVariant::kRapidScorer;
  std::string objective_str_;
  std::unique_ptr<ObjectiveFunction> objective_;
  std::vector<QuickScorerBlock> blocks_;
  std::vector<int32_t> model_active_features_;
  std::vector<int32_t> rounding_group_begin_;  // CSR offsets into rounding_groups_, by active feature
  std::vector<RoundingGroup> rounding_groups_;
  QuickScorerStats stats_;
  EmbeddedFeatureTransform embedded_transform_;
};

std::unique_ptr<QuickScorerModel> CompressQuickScorer(
    const GBDT& gbdt,
    const QuickScorerConfig& config,
    QuickScorerStats* out_stats = nullptr);

}  // namespace Compressor
}  // namespace Falcata

#endif  // FALCATA_SRC_COMPRESSOR_QUICKSCORER_HPP_
