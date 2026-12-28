/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_MANY_TARGET_MANY_TARGET_HPP_
#define FALCATA_SRC_MANY_TARGET_MANY_TARGET_HPP_

#include <cstdint>
#include <vector>

namespace Falcata {
namespace many_target {

struct Params {
  bool forest = false;
  int num_trees = 5000;
  double learning_rate = 0.01;
  int max_depth = 3;              // boosting only; forests grow to purity
  double feature_fraction = 0.1;  // per node
  double subsample = 0.9;         // boosting only; forests draw bootstrap samples
  int early_stop_window = 25;     // stop when the mean out-of-bag improvement of this many trees is negative; 0 = off
  uint64_t seed = 0;
  int gpu_device_id = 0;
  int max_concurrent_targets = 0;  // boosting on CUDA; 0 = chosen from the number of rows
  int num_repeats = 1;  // independent models per target; importances are averaged over them
  int num_threads = 0;
};

/*!
 * \brief The shared feature matrix as dense ranks, plus each feature's rows presorted by value.
 * The most frequent value of a feature is left out: its sums follow from the node totals, which on count data skips
 * the 80-95 % of cells that are zero.
 */
struct RankedFeatures {
  static constexpr uint32_t kEndOfRun = 0x80000000u;
  int num_rows = 0, num_features = 0;
  std::vector<uint16_t> codes;                    // [feature * num_rows + row]
  std::vector<uint32_t> entries;                  // row, with kEndOfRun on the last row of a run of equal values
  std::vector<int64_t> lo_begin, lo_end, hi_end;  // below the frequent value ascending, then above it descending
  void Build(const float* row_major, int rows, int features);
};

/*! \brief Regression targets, dense column-major or compressed sparse columns. */
class TargetSource {
 public:
  TargetSource(const float* values, const int64_t* indptr, const int32_t* indices, const int32_t* self, int rows,
               int targets)
      : values_(values), indptr_(indptr), indices_(indices), self_(self), rows_(rows), targets_(targets) {}
  int num_targets() const { return targets_; }
  int self_feature(int t) const { return self_ == nullptr ? -1 : self_[t]; }
  /*! \brief Write target t with mean 0 and variance 1 (importances are normalised per target, so scale is free). */
  void Standardized(int t, float* out) const;

 private:
  const float* values_;
  const int64_t* indptr_;
  const int32_t* indices_;
  const int32_t* self_;
  int rows_, targets_;
};

/*
 * All four write the mean importance over p.num_repeats independent models per target, and their total number of trees.
 * Repeat k of target t draws from the same random stream as target t + k * num_targets would, so one call with repeats
 * equals a call on that many copies of the targets.
 */
void BoostCPU(const RankedFeatures& x, const TargetSource& y, const Params& p, float* out_importance, int* out_trees);
void ForestCPU(const RankedFeatures& x, const TargetSource& y, const Params& p, float* out_importance, int* out_trees);
#ifdef USE_CUDA
void BoostCUDA(const RankedFeatures& x, const TargetSource& y, const Params& p, float* out_importance, int* out_trees);
void ForestCUDA(const RankedFeatures& x, const TargetSource& y, const Params& p, float* out_importance, int* out_trees);
#endif
#ifdef USE_METAL
void BoostMetal(const RankedFeatures& x, const TargetSource& y, const Params& p, float* out_importance, int* out_trees);
void ForestMetal(const RankedFeatures& x, const TargetSource& y, const Params& p, float* out_importance, int* out_trees);
#endif

}  // namespace many_target
}  // namespace Falcata

#endif  // FALCATA_SRC_MANY_TARGET_MANY_TARGET_HPP_
