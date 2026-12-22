/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_EBM_H_
#define FALCATA_INCLUDE_FALCATA_EBM_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace Falcata {

enum class EBMObjective : int32_t {
  kRegression = 0,
  kBinary = 1,
  kMulticlass = 2,
};

struct EBMConfig {
  EBMObjective objective = EBMObjective::kRegression;
  int32_t num_class = 1;                  // 1 for regression/binary, >= 2 for multiclass
  int32_t max_bins = 256;                 // total main bins per feature incl. missing [2, 256]
  int32_t max_interaction_bins = 32;      // total interaction bins per feature incl. missing [2, 32]
  int32_t outer_bags = 8;                 // number of outer bagging models (>= 1)
  double validation_size = 0.15;          // fraction in [0, 0.5] held out per outer bag
  int32_t max_rounds = 2000;              // max cyclic rounds for main effects (>= 0)
  int32_t max_interaction_rounds = 500;   // max cyclic rounds for interactions (>= 0)
  int32_t early_stopping_rounds = 50;     // patience rounds (<= 0 disables early stopping)
  double learning_rate = 0.01;            // main-effect boosting shrinkage (> 0)
  double interaction_learning_rate = 0.01;  // interaction boosting shrinkage (> 0)
  int32_t max_leaves = 3;                 // max leaves per 1D main tree (>= 2)
  int32_t max_interaction_leaves = 4;     // max leaves per 2D interaction tree (>= 2)
  int32_t min_samples_leaf = 2;           // min training samples per leaf (>= 1)
  double min_hessian_leaf = 1e-3;         // min sum hessian per leaf (>= 0)
  double l2_reg = 1.0;                    // L2 leaf regularisation lambda (>= 0)
  int32_t max_interactions = 10;          // FAST auto-detected 2D interactions (>= 0)
  bool shuffle_features = true;           // permute term order each cyclic round
  bool purify = true;                     // exact f-ANOVA purification of 1D/2D shape tables
  bool use_cuda = false;                  // execute training/FAST/prediction on CUDA GPU
  int32_t gpu_device_id = 0;              // CUDA device id
  uint64_t seed = 42;                     // deterministic PRNG seed
  int32_t num_threads = 0;                // CPU OpenMP threads (<= 0 uses default)
  std::vector<int8_t> is_categorical;     // optional length ncol (0=num, 1=cat)
  std::vector<int8_t> monotone_constraints;  // optional length ncol (-1, 0, +1)
  // Optional explicit interaction pairs; if non-empty, overrides FAST selection.
  std::vector<std::pair<int32_t, int32_t>> explicit_interactions;
};

struct EBMFeatureBinning {
  bool is_categorical = false;
  // Number of finite/known bins V (valid indices 0..V-1); missing/other is bin V.
  // Total main bins = V + 1 (at least 1, at most 256).
  int32_t num_main_bins = 1;
  // Sorted finite upper bounds (length V - 1 for numerical with V >= 1) or
  // sorted integer category IDs (length V for categorical).
  std::vector<double> bin_edges;
  // Total interaction bins = V_inter + 1 (at least 1, at most 32).
  int32_t num_inter_bins = 1;
  // Exact many-to-one mapping from main bin [0, num_main_bins) to interaction bin [0, num_inter_bins).
  std::vector<uint8_t> main_to_inter;
};

struct EBMTerm {
  // Feature indices: length 1 for main effect, length 2 for pairwise interaction.
  std::vector<int32_t> features;
  // Dimensions of the shape table: [B_i] for 1D, [B_i_inter, B_j_inter] for 2D.
  std::vector<int32_t> bin_dims;
  // Total cells = product(bin_dims).
  int32_t num_cells = 0;
  // Shape table mean across outer bags: length num_cells * num_score_cols,
  // indexed as [cell * num_score_cols + class_idx].
  std::vector<double> scores;
  // Outer-bag standard deviation per cell & class: length num_cells * num_score_cols.
  std::vector<double> stds;
  // Training sample weights per cell: length num_cells.
  std::vector<double> bin_weights;
  // Weighted mean absolute contribution across training data.
  double importance = 0.0;
};

struct EBMModel {
  EBMObjective objective = EBMObjective::kRegression;
  int32_t num_features = 0;
  int32_t num_class = 1;       // 1 for regression/binary, K for multiclass
  int32_t num_score_cols = 1;  // 1 for regression/binary, K for multiclass
  int32_t outer_bags = 1;
  // Intercept vector of length num_score_cols (averaged across purified outer bags).
  std::vector<double> intercept;
  // Outer-bag std of intercept (length num_score_cols).
  std::vector<double> intercept_std;
  // Per-feature binning metadata (length num_features).
  std::vector<EBMFeatureBinning> features;
  // Additive terms: first num_features terms are 1D main effects (0..P-1),
  // followed by num_interactions 2D interaction terms.
  std::vector<EBMTerm> terms;
  // Training diagnostics: rounds completed per outer bag.
  std::vector<int32_t> main_best_rounds;
  std::vector<int32_t> interaction_best_rounds;
};

/*!
 * \brief Fit an Explainable Boosting Machine (EBM / GA2M) on CPU or CUDA.
 * \param data_row_major Dense row-major feature matrix [nrow x ncol]
 * \param labels Target array [nrow] (finite regression targets, {0,1} binary, or integer 0..K-1 multiclass)
 * \param weights Optional non-negative sample weights [nrow] (nullptr for uniform 1.0)
 * \param nrow Number of training rows (> 0)
 * \param ncol Number of features (> 0)
 * \param config Training configuration
 * \param out_model Output fitted EBM model
 */
void FitEBM(const float* data_row_major,
            const double* labels,
            const double* weights,
            int64_t nrow,
            int32_t ncol,
            const EBMConfig& config,
            std::unique_ptr<EBMModel>* out_model);

/*!
 * \brief Predict raw scores or probabilities from a fitted EBM model.
 * \param model Fitted EBM model
 * \param data_row_major Dense row-major feature matrix [nrow x model.num_features]
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of features (must match model.num_features)
 * \param raw_score If true, outputs raw additive margin; if false, applies link (sigmoid / softmax)
 * \param use_cuda If true, evaluate on CUDA GPU (requires USE_CUDA)
 * \param gpu_device_id CUDA device ID
 * \param num_threads CPU OpenMP threads (<= 0 uses default)
 * \param out_preds Output buffer of length nrow * model.num_score_cols
 */
void PredictEBM(const EBMModel& model,
                const float* data_row_major,
                int64_t nrow,
                int32_t ncol,
                bool raw_score,
                bool use_cuda,
                int32_t gpu_device_id,
                int32_t num_threads,
                double* out_preds);

/*!
 * \brief Compute exact per-term additive local explanations.
 *        For every row r and score column c:
 *          model.intercept[c] + sum_{t=0}^{T-1} out_contribs[(r * T + t) * C + c] == raw_score[r * C + c].
 * \param model Fitted EBM model
 * \param data_row_major Dense row-major feature matrix [nrow x model.num_features]
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of features (must match model.num_features)
 * \param use_cuda If true, evaluate on CUDA GPU (requires USE_CUDA)
 * \param gpu_device_id CUDA device ID
 * \param num_threads CPU OpenMP threads (<= 0 uses default)
 * \param out_contribs Output buffer of length nrow * model.terms.size() * model.num_score_cols
 */
void ExplainLocalEBM(const EBMModel& model,
                     const float* data_row_major,
                     int64_t nrow,
                     int32_t ncol,
                     bool use_cuda,
                     int32_t gpu_device_id,
                     int32_t num_threads,
                     double* out_contribs);

size_t ComputeEBMSerializedBytes(const EBMModel& model);
void SerializeEBM(const EBMModel& model, std::string* out_bytes);
void DeserializeEBM(const char* buffer, size_t buffer_len, std::unique_ptr<EBMModel>* out_model);
void SaveEBMToFile(const EBMModel& model, const std::string& filename);
void LoadEBMFromFile(const std::string& filename, std::unique_ptr<EBMModel>* out_model);

#ifdef USE_CUDA
namespace cuda_ebm {

void FitEBMMainEffectsCUDA(const uint8_t* x_main_col_major,
                           const double* labels,
                           const double* weights,
                           const uint8_t* bag_is_train,
                           const int32_t* num_main_bins,
                           const int32_t* main_bin_offsets,
                           const int8_t* is_categorical,
                           const int8_t* monotone_constraints,
                           const double* bag_init_scores,
                           int64_t nrow,
                           int32_t ncol,
                           int32_t total_main_bins,
                           const EBMConfig& config,
                           std::vector<double>* out_bag_main_shapes,
                           std::vector<int32_t>* out_best_rounds);

void DetectFastInteractionsCUDA(const uint8_t* x_inter_col_major,
                                const double* residual_grad,
                                const double* residual_hess,
                                const int32_t* num_inter_bins,
                                const std::vector<std::pair<int32_t, int32_t>>& candidate_pairs,
                                int64_t nrow,
                                int32_t num_score_cols,
                                const EBMConfig& config,
                                std::vector<double>* out_pair_scores);

void FitEBMInteractionsCUDA(const uint8_t* x_main_col_major,
                            const uint16_t* x_inter_pairs_col_major,
                            const double* labels,
                            const double* weights,
                            const uint8_t* bag_is_train,
                            const int32_t* main_bin_offsets,
                            const double* bag_init_scores,
                            const double* bag_main_shapes,
                            const std::vector<std::pair<int32_t, int32_t>>& interaction_pairs,
                            const int32_t* inter_bins_a,
                            const int32_t* inter_bins_b,
                            const int32_t* inter_cell_offsets,
                            int64_t nrow,
                            int32_t ncol,
                            int32_t total_main_bins,
                            int32_t total_inter_cells,
                            const EBMConfig& config,
                            std::vector<double>* out_bag_inter_shapes,
                            std::vector<int32_t>* out_best_rounds);

void PredictOrExplainEBMCUDA(const EBMModel& model,
                             const float* data_row_major,
                             int64_t nrow,
                             bool raw_score,
                             bool explain_local,
                             int32_t gpu_device_id,
                             double* out_buf);

}  // namespace cuda_ebm
#endif  // USE_CUDA

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_EBM_H_
