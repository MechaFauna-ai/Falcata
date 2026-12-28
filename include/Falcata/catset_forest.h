/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_CATSET_FOREST_H_
#define FALCATA_INCLUDE_FALCATA_CATSET_FOREST_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Falcata {

/*! \brief Objective types for CatSetForest. */
enum class CatSetObjective : int32_t {
  kRegression = 0,  // L2 squared error
  kBinary = 1,      // Binary logistic logloss
  kMulticlass = 2,  // Softmax cross-entropy
};

/*! \brief Ensemble training modes for CatSetForest. */
enum class CatSetBoostingType : int32_t {
  kGBDT = 0,  // Gradient Boosted Decision Trees
  kRF = 1,    // Random Forest (bootstrap / subsampling + averaged trees)
};

/*! \brief Split node types in CatSetForest. */
enum class CatSetSplitType : uint8_t {
  kLeaf = 0,
  kNumerical = 1,
  kCatSet = 2,
};

/*! \brief Configuration for native CPU/CUDA Categorical-Set Forests (arXiv:2009.09991). */
struct CatSetConfig {
  int32_t objective = 0;            // 0=regression, 1=binary, 2=multiclass
  int32_t boosting_type = 0;        // 0=gbdt, 1=rf
  int32_t num_class = 1;            // >=2 for multiclass, 1 for regression/binary
  int32_t num_trees = 100;          // boosting rounds (GBDT) or trees (RF)
  int32_t max_depth = 6;            // maximum tree depth (>=1, <=32)
  int32_t max_leaves = 31;          // maximum leaves per tree (>=2)
  int32_t max_bins = 255;           // quantile bins for numerical features ([2, 255])
  int32_t min_samples_leaf = 5;     // minimum rows per child leaf (>=1)
  double min_sum_hessian_leaf = 1e-3;
  double min_gain_to_split = 0.0;
  double learning_rate = 0.1;       // shrinkage for GBDT (>0)
  double lambda_l1 = 0.0;           // L1 leaf regularization (>=0)
  double lambda_l2 = 1.0;           // L2 leaf regularization (>=0)
  double subsample_fraction = 1.0;  // row sampling fraction in (0, 1]
  double colsample_fraction = 1.0;  // feature sampling fraction per tree in (0, 1]
  int32_t min_token_count = 2;      // min rows in node containing token (>=1)
  int32_t max_selected_items = 0;    // max mask cardinality (0 = unlimited)
  double item_sampling_ratio = 1.0;  // stochastic token subsampling per split in (0, 1]
  double min_item_frequency = 0.0;   // min fraction of node rows containing token in [0, 1)
  int32_t use_cuda = 0;             // 0=CPU, 1=CUDA
  int32_t gpu_device_id = 0;
  uint64_t seed = 42;
  int32_t num_threads = 0;          // <=0 means OpenMP default
};

/*! \brief Non-owning CSR view of one categorical-set feature column over nrow samples. */
struct CatSetColumnView {
  const int64_t* offsets = nullptr;  // length nrow + 1, offsets[0] == 0, non-decreasing
  const int32_t* tokens = nullptr;   // length offsets[nrow], token IDs in [0, vocab_size)
  int32_t vocab_size = 0;            // >= 1
};

/*! \brief Compact flat node in a Categorical-Set decision tree. */
struct CatSetNode {
  int32_t left_child = -1;       // -1 for leaf
  int32_t right_child = -1;      // -1 for leaf
  uint8_t split_type = 0;        // 0=leaf, 1=numerical, 2=catset
  uint8_t default_left = 1;      // numerical NaN routing: 1=left, 0=right
  uint16_t reserved = 0;
  int32_t feature_idx = -1;      // [0..num_num-1] if numerical, [0..num_set-1] if catset
  int32_t mask_word_offset = 0;  // start offset in tree.mask_words (catset split)
  int32_t mask_word_count = 0;   // number of uint64_t words in bitset mask (catset split)
  double threshold = 0.0;        // numerical split: x <= threshold -> left
  double value = 0.0;            // leaf value (if leaf) or split gain (if internal)
};

/*! \brief One decision tree supporting both numerical and categorical-set mask-intersection splits. */
struct CatSetTree {
  int32_t class_idx = 0;
  std::vector<CatSetNode> nodes;
  std::vector<uint64_t> mask_words;
};

/*! \brief Trained CPU/CUDA Categorical-Set Forest model. */
struct CatSetForestModel {
  CatSetConfig config;
  int32_t num_num_features = 0;
  int32_t num_set_features = 0;
  int32_t num_leaves_total = 0;
  std::vector<int32_t> vocab_sizes;          // length num_set_features
  std::vector<uint8_t> col_is_string;        // length num_set_features (1 if string-mapped vocab)
  std::vector<std::vector<std::string>> vocab_tokens;  // length num_set_features (ordered token strings)
  std::vector<double> base_scores;           // length 1 (reg/bin) or num_class (multiclass)
  std::vector<CatSetTree> trees;             // length num_trees * n_trees_per_round
  std::vector<double> feature_importances;   // length num_num_features + num_set_features
  std::vector<std::string> feature_names;    // optional metadata
};

/*! \brief Fit a CatSetForest model on CPU or CUDA. */
void FitCatSetForest(const float* num_data_row_major,
                     int64_t nrow,
                     int32_t num_num_features,
                     const CatSetColumnView* set_columns,
                     int32_t num_set_features,
                     const double* label,
                     const double* sample_weight,
                     const CatSetConfig& cfg,
                     std::unique_ptr<CatSetForestModel>* out_model);

/*!
 * \brief Predict with a fitted CatSetForest model on CPU or CUDA.
 *
 * Output buffer layout:
 * - regression / binary: ``nrow`` doubles (probabilities for binary unless ``raw_score != 0``)
 * - multiclass: ``nrow * num_class`` row-major doubles (softmax probabilities unless ``raw_score != 0``)
 */
void PredictCatSetForest(const CatSetForestModel& model,
                         const float* num_data_row_major,
                         int64_t nrow,
                         int32_t num_num_features,
                         const CatSetColumnView* set_columns,
                         int32_t num_set_features,
                         int32_t raw_score,
                         int32_t use_cuda,
                         int32_t num_threads,
                         double* out_preds);

/*! \brief Serialize a CatSetForestModel to binary bytes ("FLCS" v1 format). */
void SerializeCatSetForest(const CatSetForestModel& model, std::vector<char>* out_bytes);

/*! \brief Deserialize a CatSetForestModel from binary bytes ("FLCS" v1 format). */
void DeserializeCatSetForest(const char* buffer,
                             int64_t buffer_len,
                             std::unique_ptr<CatSetForestModel>* out_model);

/*! \brief Save a CatSetForestModel to a binary file. */
void SaveCatSetForestToFile(const CatSetForestModel& model, const char* filename);

/*! \brief Load a CatSetForestModel from a binary file. */
void LoadCatSetForestFromFile(const char* filename,
                              std::unique_ptr<CatSetForestModel>* out_model);

#ifdef USE_CUDA
/*! \brief Internal CUDA trainer entrypoint (called by FitCatSetForest when use_cuda == 1). */
void FitCatSetForestCUDA(const float* num_data_row_major,
                         int64_t nrow,
                         int32_t num_num_features,
                         const std::vector<std::vector<int64_t>>& dedup_offsets,
                         const std::vector<std::vector<int32_t>>& dedup_tokens,
                         const std::vector<int32_t>& vocab_sizes,
                         const std::vector<std::vector<double>>& num_bin_edges,
                         const std::vector<uint8_t>& num_binned_col_major,
                         const std::vector<int32_t>& num_bins_per_col,
                         const double* label,
                         const std::vector<double>& weights,
                         const CatSetConfig& cfg,
                         CatSetForestModel* model);

/*! \brief Internal CUDA batch predictor entrypoint (called by PredictCatSetForest when use_cuda == 1). */
void PredictCatSetForestCUDA(const CatSetForestModel& model,
                             const float* num_data_row_major,
                             int64_t nrow,
                             const CatSetColumnView* set_columns,
                             int32_t raw_score,
                             double* out_preds);
#endif  // USE_CUDA

#ifdef USE_METAL
/*! \brief Internal Metal trainer entrypoint (called by FitCatSetForest when resolved to Metal). */
void FitCatSetForestMetal(const float* num_data_row_major,
                          int64_t nrow,
                          int32_t num_num_features,
                          const std::vector<std::vector<int64_t>>& dedup_offsets,
                          const std::vector<std::vector<int32_t>>& dedup_tokens,
                          const std::vector<int32_t>& vocab_sizes,
                          const std::vector<std::vector<double>>& num_bin_edges,
                          const std::vector<uint8_t>& num_binned_col_major,
                          const std::vector<int32_t>& num_bins_per_col,
                          const double* label,
                          const std::vector<double>& weights,
                          const CatSetConfig& cfg,
                          CatSetForestModel* model);

/*! \brief Internal Metal batch predictor entrypoint (called by PredictCatSetForest when resolved to Metal). */
void PredictCatSetForestMetal(const CatSetForestModel& model,
                              const float* num_data_row_major,
                              int64_t nrow,
                              const CatSetColumnView* set_columns,
                              int32_t raw_score,
                              int32_t num_threads,
                              double* out_preds);
#endif  // USE_METAL

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_CATSET_FOREST_H_
