/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_CAUSAL_FOREST_H_
#define FALCATA_INCLUDE_FALCATA_CAUSAL_FOREST_H_

#include <Falcata/meta.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace Falcata {

constexpr int32_t kCausalCriterionGRF = 0;
constexpr int32_t kCausalCriterionKL = 1;
constexpr int32_t kCausalCriterionEuclidean = 2;
constexpr int32_t kCausalCriterionChiSquared = 3;

constexpr int32_t kCausalAggGRF = 0;
constexpr int32_t kCausalAggTreeMean = 1;

constexpr int32_t kCausalMaxDepth = 20;
constexpr int32_t kCausalMaxBins = 255;  // 0..254 finite bins, 255 = NaN bin
constexpr uint8_t kCausalMissingBin = 255u;

#ifdef USE_CUDA
struct CUDADeviceCausalForest;
struct CUDADeviceCausalForestDeleter {
  void operator()(CUDADeviceCausalForest* ptr) const noexcept;
};
#endif  // USE_CUDA

#ifdef USE_METAL
struct MetalDeviceCausalForest;
struct MetalDeviceCausalForestDeleter {
  void operator()(MetalDeviceCausalForest* ptr) const noexcept;
};
#endif  // USE_METAL

struct CausalForestConfig {
  int32_t num_trees = 200;
  int32_t max_depth = 8;
  int32_t max_leaves = 64;
  int32_t max_bins = 255;
  int32_t min_samples_leaf = 10;
  int32_t min_treatment_leaf = 5;
  int32_t criterion = kCausalCriterionGRF;
  int32_t honest = 1;
  double honest_fraction = 0.5;
  double subsample_fraction = 0.5;
  double colsample_fraction = 1.0;
  double alpha_imbalance = 0.05;
  int32_t stabilize_splits = 1;
  int32_t normalization_penalty = 0;
  int32_t ci_group_size = 2;
  int32_t default_aggregation = kCausalAggGRF;
  int32_t use_cuda = 0;
  int32_t gpu_device_id = 0;
  uint64_t seed = 42;
  int32_t num_threads = 0;
};

struct CausalForestModel {
  int32_t num_trees = 0;
  int32_t num_features = 0;
  int32_t max_depth = 8;
  int32_t max_leaves = 64;
  int32_t max_bins = 255;
  int32_t min_samples_leaf = 10;
  int32_t min_treatment_leaf = 5;
  int32_t criterion = kCausalCriterionGRF;
  int32_t honest = 1;
  double honest_fraction = 0.5;
  double subsample_fraction = 0.5;
  double colsample_fraction = 1.0;
  double alpha_imbalance = 0.05;
  int32_t stabilize_splits = 1;
  int32_t normalization_penalty = 0;
  int32_t ci_group_size = 2;
  int32_t default_aggregation = kCausalAggGRF;
  int32_t is_binary_treatment = 1;
  int32_t has_binary_arm = 1;
  int32_t device_id = 0;
  bool trained_on_cuda = false;
  uint64_t seed = 42;
  double y_offset = 0.0;
  double w_offset = 0.0;
  double var_w_tol = 1e-12;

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

  // Leaf sufficient statistics (populated for valid leaves; 0 for internal or invalid leaves).
  // Normalized per-unit-weight averages (centered by w_offset / y_offset for GRF) allow exact
  // O(T*D) GRF forest-weighted CATE and exact single-pass influence-function BLB variance
  // without materializing an N_test x N_train kernel matrix.
  std::vector<double> node_leaf_tau;
  std::vector<double> node_leaf_mean_w;
  std::vector<double> node_leaf_mean_y;
  std::vector<double> node_leaf_mean_ww;
  std::vector<double> node_leaf_mean_wy;
  std::vector<double> node_leaf_weight;

  // Gain-weighted feature importances (length num_features).
  std::vector<double> feature_importances;

  // Guards lazy device upload for concurrent read-only prediction.
  mutable std::mutex sync_mutex;
#ifdef USE_CUDA
  mutable std::unique_ptr<CUDADeviceCausalForest, CUDADeviceCausalForestDeleter> device_forest;
#endif  // USE_CUDA
#ifdef USE_METAL
  mutable std::unique_ptr<MetalDeviceCausalForest, MetalDeviceCausalForestDeleter> metal_forest;
#endif  // USE_METAL
};

// Fit a GRF-style Causal Forest or YDF-style Uplift Forest natively on CPU or CUDA.
// If treatment_arm is non-null, it carries the original binary {0, 1} treatment indicator
// (e.g., before Robinson orthogonalization) so min_treatment_leaf arm constraints remain enforced.
void FitCausalForest(const float* data_row_major,
                     int64_t nrow,
                     int32_t ncol,
                     const double* y,
                     const double* treatment,
                     const double* sample_weight,
                     const uint8_t* treatment_arm,
                     const CausalForestConfig& cfg,
                     std::unique_ptr<CausalForestModel>* out_model);

// Predict CATE / uplift (and optional exact GRF influence-function BLB std error) on CPU or CUDA.
void PredictCausalForest(const CausalForestModel& model,
                         const float* data_row_major,
                         int64_t nrow,
                         int32_t ncol,
                         int32_t aggregation_mode,
                         int32_t use_cuda,
                         int32_t num_threads,
                         double* out_cate,
                         double* out_std);

// Predict CATE / uplift with two-sided (1 - alpha) asymptotic confidence intervals.
void PredictCausalForestInterval(const CausalForestModel& model,
                                 const float* data_row_major,
                                 int64_t nrow,
                                 int32_t ncol,
                                 int32_t aggregation_mode,
                                 double alpha,
                                 int32_t use_cuda,
                                 int32_t num_threads,
                                 double* out_cate,
                                 double* out_lower,
                                 double* out_upper);

// Estimate Sample Average Treatment Effect (SATE = mean_{x in X} tau(x)) and its exact
// joint half-sample BLB standard error and (1 - alpha) confidence interval on CPU or CUDA.
void EstimateCausalForestATE(const CausalForestModel& model,
                             const float* data_row_major,
                             int64_t nrow,
                             int32_t ncol,
                             int32_t aggregation_mode,
                             double alpha,
                             int32_t use_cuda,
                             int32_t num_threads,
                             double* out_ate,
                             double* out_se,
                             double* out_lower,
                             double* out_upper);

// Compute tie-invariant uplift evaluation metrics (Qini, AUUC, Uplift@k) natively in C++.
void ComputeUpliftMetrics(const double* y_true,
                          const double* uplift_pred,
                          const double* treatment,
                          int64_t nrow,
                          double k_fraction,
                          int32_t normalize,
                          double* out_qini,
                          double* out_auuc,
                          double* out_uplift_at_k);

// Exact binary serialization ("FLCF" v1 format).
size_t ComputeCausalForestSerializedBytes(const CausalForestModel& model);
void SerializeCausalForest(const CausalForestModel& model, std::string* out_bytes);
void DeserializeCausalForest(const char* buffer,
                             size_t buffer_len,
                             int32_t gpu_device_id,
                             std::unique_ptr<CausalForestModel>* out_model);
void SaveCausalForestToFile(const CausalForestModel& model, const char* filename);
void LoadCausalForestFromFile(const char* filename,
                              int32_t gpu_device_id,
                              std::unique_ptr<CausalForestModel>* out_model);

// Internal binned dataset shared between CPU and CUDA trainers.
struct CausalBinnedData {
  int32_t nrow = 0;
  int32_t ncol = 0;
  int32_t max_bins = 255;
  // Column-major quantized bins: binned_cols[f * nrow + row] in [0..num_bins[f]-1] or 255 (NaN).
  std::vector<uint8_t> binned_cols;
  // Per-feature bin counts and finite upper bin thresholds (CSR).
  std::vector<int32_t> feat_bin_counts;    // length ncol
  std::vector<int64_t> feat_edge_offsets;  // length ncol + 1
  std::vector<float> feat_bin_edges;       // threshold for bin b is edges[off + b] (x <= edge goes left)
};

#ifdef USE_CUDA
// Internal CUDA entrypoints invoked by causal_forest.cpp.
void FitCausalForestCUDA(const CausalBinnedData& binned,
                         const double* y_centered,
                         const double* w_centered,
                         const double* sample_weight,
                         const uint8_t* treatment_arm,
                         const CausalForestConfig& cfg,
                         bool is_binary_raw,
                         bool has_binary_arm,
                         double var_w_tol,
                         CausalForestModel* model);

void PredictCausalForestCUDA(const CausalForestModel& model,
                             const float* data_row_major,
                             int64_t nrow,
                             int32_t ncol,
                             int32_t aggregation_mode,
                             double* out_cate,
                             double* out_std);

void AccumulateATEInfluenceCUDA(const CausalForestModel& model,
                                const float* data_row_major,
                                int64_t nrow,
                                int32_t ncol,
                                int32_t aggregation_mode,
                                double* out_cate_sum,
                                int64_t* out_valid_rows,
                                std::vector<double>* out_tree_psi_sum,
                                std::vector<int64_t>* out_tree_valid_rows);
#endif  // USE_CUDA

#ifdef USE_METAL
void FitCausalForestMetal(const CausalBinnedData& binned,
                          const double* y_centered,
                          const double* w_centered,
                          const double* sample_weight,
                          const uint8_t* treatment_arm,
                          const CausalForestConfig& cfg,
                          bool is_binary_raw,
                          bool has_binary_arm,
                          double var_w_tol,
                          CausalForestModel* model);

void PredictCausalForestMetal(const CausalForestModel& model,
                              const float* data_row_major,
                              int64_t nrow,
                              int32_t ncol,
                              int32_t aggregation_mode,
                              int32_t num_threads,
                              double* out_cate,
                              double* out_std);

void AccumulateATEInfluenceMetal(const CausalForestModel& model,
                                 const float* data_row_major,
                                 int64_t nrow,
                                 int32_t ncol,
                                 int32_t aggregation_mode,
                                 int32_t num_threads,
                                 double* out_cate_sum,
                                 int64_t* out_valid_rows,
                                 std::vector<double>* out_tree_psi_sum,
                                 std::vector<int64_t>* out_tree_valid_rows);
#endif  // USE_METAL

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_CAUSAL_FOREST_H_
