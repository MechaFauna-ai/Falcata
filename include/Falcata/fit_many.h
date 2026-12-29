/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_FIT_MANY_H_
#define FALCATA_INCLUDE_FALCATA_FIT_MANY_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Falcata {

constexpr int kFitManyLearnerGBDT = 0;
constexpr int kFitManyLearnerRF = 1;
constexpr int kFitManyLearnerExtraTrees = 2;

constexpr int kFitManyTaskRegression = 0;
constexpr int kFitManyTaskBinary = 1;

constexpr uint8_t kFitManyMissingBin = 255u;

/*! \brief Hyperparameters for a batched fit_many run over one shared binned feature matrix. */
struct FitManyParams {
  int learner_type = kFitManyLearnerGBDT;  // 0=gbdt, 1=rf, 2=extra_trees
  int n_estimators = 100;
  int max_depth = 3;
  int min_child_samples = 2;
  double learning_rate = 0.05;
  double reg_lambda = 1.0;
  double min_split_gain = 0.0;
  double subsample = 1.0;       // (0, 1]; without-replacement subsample per tree when bootstrap=false
  int bootstrap = 0;            // 1 = with-replacement bootstrap multiplicities per tree
  double max_features = 1.0;    // <=0: sqrt(F_avail); (0, 1]: fraction; >1: exact integer count
  int early_stopping_window = 0;  // >0: stop GBDT when rolling mean OOB improvement over W rounds <= 0
  int device_type = 0;          // 0=auto, 1=cpu, 2=cuda, 3=metal
  int gpu_device_id = 0;
  int num_threads = 0;
  int keep_models = 0;
  int max_active_slots = 0;     // 0 = auto
};

/*! \brief Pre-binned column-major uint8 feature matrix shared across many models. */
struct FitManyBinnedMatrix {
  int32_t n_rows = 0;
  int32_t n_features = 0;
  int32_t max_bin = 254;
  // Column-major uint8 bins: bins[f * n_rows + r], value in [0, num_bins[f]-1] or kFitManyMissingBin (255).
  std::vector<uint8_t> bins;
  // Number of non-missing bins per feature (1..max_bin).
  std::vector<int32_t> num_bins;
  // 1 if feature f has any missing values (NaN), 0 otherwise.
  std::vector<uint8_t> has_missing;
  // CSR upper bounds per feature: bin_bounds[bin_offsets[f] + b] is upper threshold of bin b (length num_bins[f]-1).
  std::vector<int32_t> bin_offsets;
  std::vector<double> bin_bounds;
};

/*! \brief Compact flat representation of a single fitted tree (level-order binary heap layout). */
struct FitManyTree {
  int32_t max_depth = 0;
  // Heap size = (1 << (max_depth + 1)) - 1.
  // Internal node has feature[nid] >= 0; leaf node has feature[nid] == -1 and value[nid] holds leaf output.
  std::vector<int32_t> feature;   // original feature index (or >= n_features for virtual permuted feature)
  std::vector<uint8_t> bin_thr;   // split bin threshold: go left if bin <= bin_thr (or default_left if missing)
  std::vector<uint8_t> default_left;
  std::vector<double> value;      // leaf value (or split threshold in original float64 space for external prediction)
  std::vector<double> split_threshold;  // float64 threshold for external X_new prediction
  std::vector<int32_t> leaf_count;      // sample count reaching each node (used for iRF path weighting)
};

/*! \brief Optional retained ensemble collection returned when keep_models=1. */
struct FitManyModelSet {
  int32_t n_models = 0;
  int32_t n_features = 0;
  int32_t learner_type = 0;
  std::vector<int32_t> task_types;
  std::vector<double> base_scores;
  std::vector<int32_t> tree_offsets;  // length n_models + 1
  std::vector<FitManyTree> trees;
};

/*! \brief Inputs specifying T models sharing one FitManyBinnedMatrix. */
struct FitManyBatchInput {
  int32_t n_models = 0;
  // Column-major or row-major? Column-major by model: y[t * n_rows + r] (shape [T, N]) for contiguous per-model access.
  const float* y = nullptr;
  // Per-model task type (length T, 0=regression, 1=binary); nullptr => all regression.
  const int32_t* task_types = nullptr;
  // Per-model seed (length T); nullptr => 42 + t.
  const uint32_t* seeds = nullptr;
  // Per-model feature mask in CSR over [0, n_features_out) where f >= n_features denotes virtual permuted shadow of f - n_features.
  // If feature_mask_indptr == nullptr, every model uses all [0, n_features) except exclude_feature[t] if >= 0.
  const int32_t* feature_mask_indptr = nullptr;
  const int32_t* feature_mask_indices = nullptr;
  // Optional per-model excluded real feature index (length T, < 0 for none). Used when feature_mask_indptr == nullptr.
  const int32_t* exclude_feature = nullptr;
  // Total output feature width for importances (n_features, or 2*n_features when virtual permuted columns are used).
  int32_t n_features_out = 0;
  // Per-model permutation seed for virtual permuted columns (length T); nullptr => seeds[t] ^ 0x9E3779B9u.
  const uint32_t* perm_seeds = nullptr;
  // Optional continuous row weights:
  // row_weights_mode: 0 = none, 1 = shared [N], 2 = per-model [T, N] (model-major).
  int32_t row_weights_mode = 0;
  const float* row_weights = nullptr;
  // Optional test matrix (pre-binned or raw float32 row-major [n_test, n_features]) for streaming test predictions.
  int32_t n_test = 0;
  const float* x_test = nullptr;
  // Optional per-feature non-negative sampling weights (length n_features_out); nullptr => uniform Feistel sampling.
  const double* feature_weights = nullptr;
};

/*! \brief Streaming outputs filled by RunFitMany. */
struct FitManyOutput {
  // All importance arrays have shape [T, n_features_out], row-major by model.
  double* importances_gain = nullptr;      // normalized per model (sum to 1 if any split, else 0)
  double* importances_gain_raw = nullptr;  // unnormalized total gain
  double* importances_split = nullptr;     // total split count
  int32_t* n_iters = nullptr;              // length T: trees actually fitted per model
  double* out_oob_preds = nullptr;         // optional [T, N]: OOB predictions (NaN if row never OOB)
  double* out_train_preds = nullptr;       // optional [T, N]: final training predictions (response scale)
  double* out_test_preds = nullptr;        // optional [T, n_test]: streaming test predictions (response scale)
  double* out_peak_gpu_mb = nullptr;       // optional scalar: peak GPU allocation in MiB
  std::unique_ptr<FitManyModelSet> kept_models;
};

/*! \brief Bin a row-major float32 matrix X[n_rows, n_features] once into FitManyBinnedMatrix. */
void BinMatrixFitMany(const float* x_row_major,
                      int32_t n_rows,
                      int32_t n_features,
                      int32_t max_bin,
                      int32_t num_threads,
                      FitManyBinnedMatrix* out);

/*! \brief Run fit_many on CPU (OpenMP parallel across models, bit-deterministic per model). */
void RunFitManyCPU(const FitManyBinnedMatrix& binned,
                   const FitManyBatchInput& input,
                   const FitManyParams& params,
                   FitManyOutput* output);

#ifdef USE_CUDA
/*! \brief Run fit_many on CUDA with dynamic multi-slot batching and single-upload binned matrix. */
void RunFitManyCUDA(const FitManyBinnedMatrix& binned,
                    const FitManyBatchInput& input,
                    const FitManyParams& params,
                    FitManyOutput* output);
#endif  // USE_CUDA

#ifdef USE_METAL
/*! \brief Run fit_many on Apple Silicon Metal with dynamic multi-slot batching and single-upload binned matrix. */
void RunFitManyMetal(const FitManyBinnedMatrix& binned,
                     const FitManyBatchInput& input,
                     const FitManyParams& params,
                     FitManyOutput* output);
#endif  // USE_METAL

/*! \brief Predict with a retained FitManyModelSet on a row-major float32 matrix X[n_rows, n_features]. */
void PredictFitManyModelSet(const FitManyModelSet& model_set,
                            const float* x_row_major,
                            int32_t n_rows,
                            int32_t raw_score,
                            int32_t num_threads,
                            double* out_preds);  // shape [n_models, n_rows]

/*! \brief Compute the exact serialized byte length of a FitManyModelSet ("FLFM" v1 format). */
size_t ComputeFitManyModelSetSerializedBytes(const FitManyModelSet& model_set);

/*! \brief Serialize a FitManyModelSet into a binary buffer ("FLFM" v1 format). */
void SerializeFitManyModelSet(const FitManyModelSet& model_set, std::string* out_bytes);

/*! \brief Deserialize a FitManyModelSet from an "FLFM" v1 binary buffer. Corrupted buffers are refused. */
void DeserializeFitManyModelSet(const char* buffer,
                                size_t buffer_len,
                                std::unique_ptr<FitManyModelSet>* out_model_set);

/*! \brief CSR representation of all root-to-leaf decision paths exported from a FitManyModelSet. */
struct FitManyExportedPaths {
  int32_t n_paths = 0;
  std::vector<int32_t> model_idx;    // [n_paths] replicate / model index
  std::vector<int32_t> tree_idx;     // [n_paths] tree index within model
  std::vector<double> leaf_value;    // [n_paths] leaf prediction (probability for binary RF, mean for regression)
  std::vector<int32_t> leaf_weight;  // [n_paths] leaf sample multiplicity (size)
  std::vector<int32_t> indptr;       // [n_paths + 1] CSR offsets into features & signs
  std::vector<int32_t> features;     // sorted unique feature indices (or (feat, sign) entries) along root-to-leaf path
  std::vector<int8_t> signs;         // +1 for right branch (> threshold), -1 for left branch (<= threshold)
};

/*! \brief Candidate interaction recovered by Generalized Random Intersection Trees (gRIT). */
struct GeneralizedRITInteraction {
  std::vector<int32_t> items;  // feature indices (unsigned) or 2*f + (sign>0 ? 1 : 0) (signed)
  double stability = 0.0;      // fraction of bootstrap replicates in which gRIT recovered this interaction
  double prevalence = 0.0;     // weighted fraction of target-class leaf paths containing this interaction
  double precision = 0.0;      // weighted mean leaf_value over all leaf paths containing this interaction
};

/*! \brief Export all reachable root-to-leaf decision paths from a retained FitManyModelSet. */
void ExportFitManyPaths(const FitManyModelSet& model_set, FitManyExportedPaths* out);

/*! \brief Run Generalized Random Intersection Trees (Basu et al. 2018 PNAS) across B bootstrap replicates. */
void RunGeneralizedRIT(int32_t n_models,
                       int32_t n_paths,
                       const int32_t* path_model_idx,
                       const int32_t* path_leaf_weight,
                       const double* path_leaf_value,
                       const int32_t* path_indptr,
                       const int32_t* path_features,
                       const int8_t* path_signs,
                       double target_threshold,
                       int32_t signed_interactions,
                       int32_t n_rit_trees,
                       int32_t rit_depth,
                       int32_t n_child,
                       int32_t min_inter_size,
                       int32_t max_inter_size,
                       int32_t max_interactions,
                       uint32_t seed,
                       int32_t num_threads,
                       std::vector<GeneralizedRITInteraction>* out_interactions);

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_FIT_MANY_H_
