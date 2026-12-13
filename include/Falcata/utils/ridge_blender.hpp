/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_RIDGE_BLENDER_HPP_
#define FALCATA_INCLUDE_FALCATA_UTILS_RIDGE_BLENDER_HPP_

#include <cstdint>
#include <vector>

namespace Falcata {

/*! \brief Per-fold weighted sufficient statistics for Ridge ensemble blending. */
struct RidgeFoldStats {
  int num_folds = 0;
  int num_members = 0;
  std::vector<double> w_sum;   // [num_folds]
  std::vector<double> p_sum;   // [num_folds * K]
  std::vector<double> y_sum;   // [num_folds]
  std::vector<double> y_sq;    // [num_folds]
  std::vector<double> gram;    // [num_folds * K * K]
  std::vector<double> rhs;     // [num_folds * K]
};

/*! \brief Return the number of candidate alphas in the default C++ regularization grid. */
int RidgeBlendDefaultNumAlphas();

/*!
 * \brief Compute per-fold weighted sufficient statistics on CPU (OpenMP).
 *
 * Uses deterministic strided fold assignment ``fold = row % num_folds``.
 * Validates finiteness of ``member_preds``, ``y``, and non-negativity/finiteness
 * of ``sample_weight`` (if non-null). When ``p_ref`` is non-null, accumulates
 * shifted coordinates ``(P[r, j] - p_ref[j], y[r] - y_ref)`` for full FP64 stability
 * on large-offset targets and predictions.
 */
void RidgeBlendComputeFoldStatsCPU(const double* member_preds,
                                   const double* y,
                                   const double* sample_weight,
                                   const double* p_ref,
                                   double y_ref,
                                   int64_t num_rows,
                                   int num_members,
                                   int num_folds,
                                   RidgeFoldStats* out_stats);

#ifdef USE_CUDA
/*!
 * \brief Compute per-fold weighted sufficient statistics on CUDA in FP64.
 *
 * Accepts either host pointers or CUDA device pointers for ``member_preds``,
 * ``y``, and ``sample_weight`` (detected via ``cudaPointerGetAttributes``).
 */
void RidgeBlendComputeFoldStatsCUDA(const double* member_preds,
                                    const double* y,
                                    const double* sample_weight,
                                    const double* p_ref,
                                    double y_ref,
                                    int64_t num_rows,
                                    int num_members,
                                    int num_folds,
                                    RidgeFoldStats* out_stats);

/*!
 * \brief Compute weighted linear blend ``out[r] = dot(P[r], weights) + intercept`` on CUDA.
 *
 * Accepts host or device pointers for ``member_preds`` and ``out_preds``.
 */
void RidgeBlendPredictCUDA(const double* member_preds,
                           int64_t num_rows,
                           int num_members,
                           const double* weights,
                           double intercept,
                           double* out_preds);
#endif  // USE_CUDA

/*!
 * \brief Compute weighted linear blend ``out[r] = dot(P[r], weights) + intercept`` on CPU (OpenMP).
 */
void RidgeBlendPredictCPU(const double* member_preds,
                          int64_t num_rows,
                          int num_members,
                          const double* weights,
                          double intercept,
                          double* out_preds);

/*!
 * \brief Dispatch weighted linear blend prediction to GPU or CPU.
 *
 * \param device_type  0 = auto (CUDA if available and GPU present and work >= threshold, else CPU),
 *                     1 = CPU, 2 = CUDA (fatal if built without CUDA).
 */
void RidgeBlendPredict(const double* member_preds,
                       int64_t num_rows,
                       int num_members,
                       const double* weights,
                       double intercept,
                       int device_type,
                       double* out_preds);

/*!
 * \brief Fit lightweight Ridge ensemble weights and prune weak members in C++ / CUDA.
 *
 * Precomputes per-fold ``K x K`` Gram sufficient statistics in one pass (CUDA or OpenMP CPU),
 * selects the optimal L2 regularization ``alpha`` via exact ``cv_folds``-fold cross-validation,
 * prunes members whose relative weight share falls below ``min_weight``, and refits on the
 * surviving subset with zero extra scans over the rows.
 *
 * \param member_preds       row-major FP64 prediction matrix (num_rows x num_members)
 * \param y                  target vector (num_rows)
 * \param sample_weight      optional non-negative weights (num_rows; nullptr for uniform 1.0)
 * \param num_rows           number of validation/OOF rows (>= 1)
 * \param num_members        number of ensemble members K (>= 1)
 * \param alphas             candidate L2 regularization grid (nullptr for default 25-point logspace [1e-3, 1e5])
 * \param num_alphas         number of candidate alphas (ignored if alphas == nullptr)
 * \param non_negative       non-zero to constrain all weights >= 0 via exact Gram coordinate descent
 * \param min_weight         pruning threshold in [0, 1) on relative L1 weight share |w_j| / sum(|w|)
 * \param fit_intercept      non-zero to fit an unpenalized intercept
 * \param normalize_weights  non-zero to normalize final active weights to sum to 1.0
 * \param cv_folds           number of internal CV folds (>= 2)
 * \param max_iter           max coordinate descent sweeps for non_negative != 0
 * \param tol                coordinate descent convergence tolerance
 * \param device_type        0 = auto, 1 = CPU, 2 = CUDA
 * \param out_weights        output array of length num_members (0.0 for pruned members)
 * \param out_intercept      optional output intercept
 * \param out_kept_indices   optional output array of length num_members receiving kept member indices
 * \param out_num_kept       optional output count of kept members
 * \param out_best_alpha     optional output selected alpha
 * \param out_cv_scores_len  capacity of ``out_cv_scores`` and ``out_alphas`` buffers (must be >= effective num_alphas if either is non-null)
 * \param out_alphas         optional output array receiving the exact candidate alpha grid evaluated
 * \param out_cv_scores      optional output array receiving CV MSEs aligned with ``out_alphas``
 * \param out_elapsed_ms     optional output wall-clock milliseconds
 */
void RidgeBlendFit(const double* member_preds,
                   const double* y,
                   const double* sample_weight,
                   int64_t num_rows,
                   int num_members,
                   const double* alphas,
                   int num_alphas,
                   int non_negative,
                   double min_weight,
                   int fit_intercept,
                   int normalize_weights,
                   int cv_folds,
                   int max_iter,
                   double tol,
                   int device_type,
                   double* out_weights,
                   double* out_intercept,
                   int* out_kept_indices,
                   int* out_num_kept,
                   double* out_best_alpha,
                   int out_cv_scores_len,
                   double* out_alphas,
                   double* out_cv_scores,
                   double* out_elapsed_ms);

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_RIDGE_BLENDER_HPP_
