/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_SURVIVAL_FOREST_H_
#define FALCATA_INCLUDE_FALCATA_SURVIVAL_FOREST_H_

#include <Falcata/meta.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace Falcata {

constexpr int32_t kSurvivalCriterionLogRank = 0;       // Exact Mantel-Haenszel log-rank test (Ishwaran et al., 2008)
constexpr int32_t kSurvivalCriterionLogRankScore = 1;  // Martingale / log-rank score (Hothorn & Lausen, 2003)
constexpr int32_t kSurvivalCriterionBreslow = 2;       // Gehan-Breslow / risk-set-weighted log-rank
constexpr int32_t kSurvivalCriterionCIndex = 3;        // Exact Harrell's C-index split rule (Schmid et al., 2016)
constexpr int32_t kSurvivalCriterionMaxstat = 4;       // Maximally selected rank statistics (Wright et al., 2017)

constexpr int32_t kSurvivalMaxDepth = 20;
constexpr int32_t kSurvivalMaxBins = 255;     // 0..254 finite bins, 255 = NaN bin
constexpr uint8_t kSurvivalMissingBin = 255u;
constexpr int32_t kSurvivalMaxTimeGridCap = 4096;
constexpr int32_t kSurvivalMaxSampleRetries = 16;
constexpr int32_t kSurvivalMaxFeatureNameLen = 1 << 20;

#ifdef USE_CUDA
struct CUDADeviceSurvivalForest;
struct CUDADeviceSurvivalForestDeleter {
  void operator()(CUDADeviceSurvivalForest* ptr) const noexcept;
};
#endif  // USE_CUDA

#ifdef USE_METAL
struct MetalDeviceSurvivalForest;
struct MetalDeviceSurvivalForestDeleter {
  void operator()(MetalDeviceSurvivalForest* ptr) const noexcept;
};
#endif  // USE_METAL

struct SurvivalForestConfig {
  int32_t num_trees = 100;
  int32_t max_depth = 10;
  int32_t max_leaves = 64;
  int32_t max_bins = 255;
  int32_t max_time_grid = 256;  // 0 = all unique event times (up to kSurvivalMaxTimeGridCap)
  int32_t min_samples_leaf = 10;
  int32_t min_events_leaf = 3;
  int32_t criterion = kSurvivalCriterionLogRank;
  int32_t bootstrap = 1;              // 1 = bootstrap with replacement (size N); 0 = subsample without replacement
  double subsample_fraction = 0.632;  // Used when bootstrap == 0
  double colsample_fraction = 0.0;    // 0.0 = default sqrt(P) / P rule; else (0, 1]
  int32_t honest = 0;                 // 1 = strictly disjoint structure / estimation split per tree
  double honest_fraction = 0.5;
  int32_t compute_oob = 0;            // 1 = compute out-of-bag risk predictions & OOB C-index
  int32_t use_cuda = 0;
  int32_t gpu_device_id = 0;
  uint64_t seed = 42;
  int32_t num_threads = 0;
  // Maximally selected rank statistics (criterion == kSurvivalCriterionMaxstat) options.
  double maxstat_minprop = 0.1;  // Trim candidate splits outside [minprop, 1 - minprop]
  double maxstat_alpha = 0.5;    // Significance threshold (adjusted p <= alpha; 1.0 = no threshold)
  // Optional multi-omics feature blocks (blockForest, Hornung & Wright 2019).
  // Empty feature_blocks disables block mode and uses uniform colsample_fraction.
  std::vector<int32_t> feature_blocks;  // length ncol; block id in [0, num_blocks)
  std::vector<double> block_weights;    // empty (all 1.0) or length num_blocks (>= 0, at least one > 0)
  std::vector<int32_t> block_mtry;      // empty (ceil(sqrt(|B_b|))) or length num_blocks
};

// Precomputed multi-omics feature block sampling plan shared by CPU and CUDA.
struct SurvivalBlockPlan {
  bool enabled = false;
  int32_t ncol = 0;
  int32_t total_mtry = 0;
  std::vector<std::vector<int32_t>> block_features;  // features belonging to each block
  std::vector<int32_t> block_mtry;                   // sampled feature count per block
  std::vector<double> feat_weight;                   // length ncol; split-score multiplier per feature
};

// Build and validate a SurvivalBlockPlan from SurvivalForestConfig.
void BuildSurvivalBlockPlan(const SurvivalForestConfig& cfg,
                            int32_t ncol,
                            SurvivalBlockPlan* out_plan);

// Deterministic per-node feature sampling (uniform or per-block) shared identically by CPU and CUDA.
void SampleNodeFeaturesDeterministic(uint32_t key_lo, uint32_t key_hi,
                                     int32_t tree_id, int32_t node_id,
                                     const SurvivalBlockPlan& plan,
                                     int32_t* out_feats,
                                     std::vector<std::pair<uint32_t, int32_t>>* scratch);

struct SurvivalForestModel {
  int32_t num_trees = 0;
  int32_t num_features = 0;
  int32_t num_times = 0;
  int32_t num_leaves_total = 0;
  int32_t max_depth = 10;
  int32_t max_leaves = 64;
  int32_t max_bins = 255;
  int32_t max_time_grid = 256;
  int32_t min_samples_leaf = 10;
  int32_t min_events_leaf = 3;
  int32_t criterion = kSurvivalCriterionLogRank;
  int32_t bootstrap = 1;
  double subsample_fraction = 0.632;
  double colsample_fraction = 0.0;
  int32_t honest = 0;
  double honest_fraction = 0.5;
  int32_t device_id = 0;
  bool trained_on_cuda = false;
  uint64_t seed = 42;

  // Strictly increasing survival evaluation grid t_0 < t_1 < ... < t_{M-1} (length num_times).
  std::vector<double> time_grid;

  // Compact CSR node arrays across all trees: tree t owns nodes
  // [tree_node_offsets[t], tree_node_offsets[t + 1]).
  // Within each tree, local node 0 is the root; node_left / node_right store
  // local node indices (-1 for leaves).
  std::vector<int32_t> tree_node_offsets;  // length num_trees + 1
  std::vector<int32_t> node_feature;       // -1 if leaf, else [0, num_features)
  std::vector<int32_t> node_left;          // local child index, -1 if leaf
  std::vector<int32_t> node_right;         // local child index, -1 if leaf
  std::vector<float> node_threshold;       // x <= threshold goes left
  std::vector<uint8_t> node_default_left;  // 1 = NaN goes left, 0 = NaN goes right
  std::vector<int32_t> node_leaf_id;       // >= 0 for leaves, -1 for internal nodes

  // Per-leaf exact uncoarsened Nelson-Aalen CHF, Kaplan-Meier survival function, and scalar mortality risk.
  // leaf_chf and leaf_surv have shape [num_leaves_total * num_times] (row-major).
  std::vector<double> leaf_mortality;  // length num_leaves_total; sum_m leaf_chf[l, m]
  std::vector<float> leaf_chf;         // length num_leaves_total * num_times (monotone non-decreasing >= 0)
  std::vector<float> leaf_surv;        // length num_leaves_total * num_times (monotone non-increasing in [0, 1])

  // Split-score-weighted feature importances (length num_features).
  std::vector<double> feature_importances;

  // Optional out-of-bag training risk predictions and OOB Harrell's C-index (empty / NaN if not computed).
  std::vector<double> oob_risk;
  double oob_c_index = 0.0;
  bool has_oob = false;

  // Optional feature names preserved across binary serialization (guarded by sync_mutex).
  std::vector<std::string> feature_names;

  // Guards lazy device upload and feature_names access across concurrent callers.
  mutable std::mutex sync_mutex;
#ifdef USE_CUDA
  mutable std::unique_ptr<CUDADeviceSurvivalForest, CUDADeviceSurvivalForestDeleter> device_forest;
#endif  // USE_CUDA
#ifdef USE_METAL
  mutable std::unique_ptr<MetalDeviceSurvivalForest, MetalDeviceSurvivalForestDeleter> metal_forest;
#endif  // USE_METAL
};

// Preprocessed binned dataset sorted in descending survival time order (largest time first).
struct SurvivalBinnedData {
  int32_t nrow = 0;
  int32_t ncol = 0;
  int32_t max_bins = 255;
  int32_t num_time_groups = 0;
  int32_t num_times = 0;
  bool is_unweighted = true;

  // Column-major quantized bins in descending-time row order:
  // binned_cols[f * nrow + desc_row] in [0..feat_bin_counts[f]-1] or 255 (NaN).
  std::vector<uint8_t> binned_cols;
  std::vector<int32_t> feat_bin_counts;    // length ncol
  std::vector<int64_t> feat_edge_offsets;  // length ncol + 1
  std::vector<float> feat_bin_edges;       // threshold for bin b is edges[off + b]

  // Descending-time-ordered survival arrays (length nrow).
  std::vector<int32_t> desc_to_orig;       // desc_row -> original row index
  std::vector<int32_t> orig_to_desc;       // original row index -> desc_row
  std::vector<int32_t> time_group;         // non-decreasing group id in [0..num_time_groups-1]
  std::vector<double> desc_time;           // survival time in descending-time order
  std::vector<uint8_t> event;              // 0 or 1
  std::vector<double> weight;              // normalized positive weights (0 if original weight == 0)

  // Strictly increasing evaluation grid (length num_times).
  std::vector<double> time_grid;

  // Global fallback exact Nelson-Aalen CHF and Kaplan-Meier survival curves (length num_times).
  std::vector<float> root_chf;
  std::vector<float> root_surv;
  double root_mortality = 0.0;
};

struct SurvivalRowMult {
  int32_t desc_row;
  int32_t mult;
};

// Compute exact uncoarsened Nelson-Aalen CHF, Kaplan-Meier survival curve, and mortality
// evaluated on binned.time_grid from descending-time-ordered rows.
void ComputeExactSurvivalCurve(const SurvivalBinnedData& binned,
                               const SurvivalRowMult* rows,
                               int32_t n_rows,
                               float* out_chf,
                               float* out_surv,
                               double* out_mortality);

// Populate per-leaf curves from strictly descending-time estimation rows with strict ancestor
// backoff (for honest trees, never touching structure rows).
void PopulateTreeLeafCurvesWithAncestorBackoff(
    const SurvivalBinnedData& binned,
    const std::vector<int32_t>& node_feature,
    const std::vector<int32_t>& node_split_bin,
    const std::vector<uint8_t>& node_default_left,
    const std::vector<int32_t>& node_left,
    const std::vector<int32_t>& node_right,
    const std::vector<int32_t>& node_leaf_local_id,
    int32_t num_leaves,
    const std::vector<SurvivalRowMult>& est_rows,
    std::vector<float>* leaf_chf,
    std::vector<float>* leaf_surv,
    std::vector<double>* leaf_mortality);

// Deterministic per-tree sampling (with bounded retry and strict disjointness in honest mode)
// shared identically by CPU, CUDA, and OOB reconstruction.
// Sets *out_attempt to >= 0 for the winning Philox retry attempt, or -1 for deterministic fallback.
void SampleTreeRowsDeterministic(const SurvivalBinnedData& binned,
                                 const SurvivalForestConfig& cfg,
                                 int32_t tree_id,
                                 std::vector<SurvivalRowMult>* out_struct_rows,
                                 std::vector<SurvivalRowMult>* out_est_rows,
                                 std::vector<uint8_t>* out_in_bag_orig,
                                 int32_t* out_attempt);

// Validate a SurvivalForestModel for internal structural and numerical invariants.
void ValidateSurvivalForestModel(const SurvivalForestModel& model, const char* context);

// Fit a Random Survival Forest natively on CPU or CUDA.
void FitSurvivalForest(const float* data_row_major,
                       int64_t nrow,
                       int32_t ncol,
                       const double* time,
                       const uint8_t* event,
                       const double* sample_weight,
                       const SurvivalForestConfig& cfg,
                       std::unique_ptr<SurvivalForestModel>* out_model);

// Predict scalar ensemble mortality risk (higher = higher risk / shorter survival) on CPU or CUDA.
void PredictSurvivalForestRisk(const SurvivalForestModel& model,
                               const float* data_row_major,
                               int64_t nrow,
                               int32_t ncol,
                               int32_t use_cuda,
                               int32_t num_threads,
                               double* out_risk);

// Predict ensemble Nelson-Aalen Cumulative Hazard Function [nrow * num_times] on CPU or CUDA.
void PredictSurvivalForestCHF(const SurvivalForestModel& model,
                              const float* data_row_major,
                              int64_t nrow,
                              int32_t ncol,
                              int32_t use_cuda,
                              int32_t num_threads,
                              double* out_chf);

// Predict ensemble Kaplan-Meier Survival Function [nrow * num_times] on CPU or CUDA.
void PredictSurvivalForestSurvival(const SurvivalForestModel& model,
                                   const float* data_row_major,
                                   int64_t nrow,
                                   int32_t ncol,
                                   int32_t use_cuda,
                                   int32_t num_threads,
                                   double* out_surv);

// Compute exact O(N log N) Harrell's Concordance Index (higher risk = shorter survival).
// Follows Harrell / scikit-survival convention: tied (event, censored) pairs at the same
// time are comparable (censored subject outlives the event); tied (event, event) pairs are excluded.
// Supports optional non-negative sample_weight (nullptr = unweighted).
double ComputeSurvivalConcordanceIndex(const double* time,
                                       const uint8_t* event,
                                       const double* risk_score,
                                       const double* sample_weight,
                                       int64_t nrow);

// Compute exact O(N log N) Uno et al. (2011) IPCW Concordance Index.
// Uses training data to estimate censoring distribution G(t) via reverse Kaplan-Meier.
// If tau > 0 and finite, restricts evaluated events to test_time < tau (matching scikit-survival).
double ComputeSurvivalUnoConcordanceIndex(const double* train_time,
                                          const uint8_t* train_event,
                                          int64_t nrow_train,
                                          const double* test_time,
                                          const uint8_t* test_event,
                                          const double* risk_score,
                                          int64_t nrow_test,
                                          double tau);

// Compute Breslow cumulative baseline hazard H_0(t) from Cox log-risk scores eta_i = f(x_i)
// on unique training event times (optionally capped to max_time_grid knots when > 0).
void ComputeSurvivalBreslowBaseline(const double* train_time,
                                    const uint8_t* train_event,
                                    const double* train_log_risk,
                                    const double* sample_weight,
                                    int64_t nrow_train,
                                    int32_t max_time_grid,
                                    std::vector<double>* out_time_grid,
                                    std::vector<double>* out_baseline_chf);

// Compute Graf et al. (1999) IPCW Integrated Brier Score across time_grid[0..num_times-1].
// surv_probs is row-major [nrow_test * num_times] predicted survival probabilities in [0, 1].
double ComputeSurvivalIntegratedBrierScore(const double* train_time,
                                           const uint8_t* train_event,
                                           int64_t nrow_train,
                                           const double* test_time,
                                           const uint8_t* test_event,
                                           int64_t nrow_test,
                                           const double* surv_probs,
                                           const double* time_grid,
                                           int32_t num_times);

// Exact binary serialization ("FLSF" v1 native-endian format).
size_t ComputeSurvivalForestSerializedBytes(const SurvivalForestModel& model);
void SerializeSurvivalForest(const SurvivalForestModel& model, std::string* out_bytes);
void DeserializeSurvivalForest(const char* buffer,
                               size_t buffer_len,
                               int32_t gpu_device_id,
                               std::unique_ptr<SurvivalForestModel>* out_model);
void SaveSurvivalForestToFile(const SurvivalForestModel& model, const char* filename);
void LoadSurvivalForestFromFile(const char* filename,
                                int32_t gpu_device_id,
                                std::unique_ptr<SurvivalForestModel>* out_model);

#ifdef USE_CUDA
// Internal CUDA entrypoints invoked by survival_forest.cpp.
void FitSurvivalForestCUDA(const SurvivalBinnedData& binned,
                           const SurvivalForestConfig& cfg,
                           int32_t num_threads,
                           SurvivalForestModel* model,
                           std::vector<int32_t>* out_tree_attempts);

void PredictSurvivalForestRiskCUDA(const SurvivalForestModel& model,
                                   const float* data_row_major,
                                   int64_t nrow,
                                   int32_t ncol,
                                   double* out_risk);

void PredictSurvivalForestCurveCUDA(const SurvivalForestModel& model,
                                    const float* data_row_major,
                                    int64_t nrow,
                                    int32_t ncol,
                                    bool survival_mode,
                                    double* out_curve);
#endif  // USE_CUDA

#ifdef USE_METAL
void FitSurvivalForestMetal(const SurvivalBinnedData& binned,
                            const SurvivalForestConfig& cfg,
                            int32_t num_threads,
                            SurvivalForestModel* model,
                            std::vector<int32_t>* out_tree_attempts);

void PredictSurvivalForestRiskMetal(const SurvivalForestModel& model,
                                    const float* data_row_major,
                                    int64_t nrow,
                                    int32_t ncol,
                                    double* out_risk);

void PredictSurvivalForestCurveMetal(const SurvivalForestModel& model,
                                     const float* data_row_major,
                                     int64_t nrow,
                                     int32_t ncol,
                                     bool survival_mode,
                                     int32_t num_threads,
                                     double* out_curve);
#endif  // USE_METAL

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_SURVIVAL_FOREST_H_
