/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_CUDA_CUDA_ENSEMBLE_SELECTOR_HPP_
#define FALCATA_SRC_BOOSTING_CUDA_CUDA_ENSEMBLE_SELECTOR_HPP_

#include <cstdint>
#include <vector>

#include "../ensemble_pearson_selector.hpp"

namespace Falcata {

#ifdef USE_CUDA

void FitGroupBalancedBlendCUDA(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_candidates,
    const int* member_candidates,
    const int* member_groups,
    const double* member_weights,
    int num_members,
    const double* group_weights,
    int num_groups,
    bool standardize_members,
    bool standardize_groups,
    int device_id,
    double* out_weights,
    double* out_intercept,
    double* out_oof_pred,
    double* out_oof_loss);

void FitNonNegativeRidgeCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    double alpha,
    bool fit_intercept,
    bool simplex,
    int max_iter,
    double tol,
    int device_id,
    double* out_weights,
    double* out_intercept);

void FitNonNegativeLogisticCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    double alpha,
    bool fit_intercept,
    bool simplex,
    int max_iter,
    double tol,
    int device_id,
    double* out_weights,
    double* out_intercept,
    bool soft_labels = false);

void FitCaruanaGreedyCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    int metric_kind,
    int max_steps,
    int init_top_k,
    int device_id,
    double* out_weights,
    double* out_best_loss,
    bool allow_large_n_approx = false,
    bool soft_labels = false);

void SelectEnsembleWeightsCVCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int solver_kind,
    int eval_space,
    const double* alphas,
    int num_alphas,
    bool fit_intercept,
    int max_iter,
    double tol,
    int device_id,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_cv_loss,
    bool soft_labels = false);

void FitMulticlassTemperatureCVCUDA(
    const double* logits,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_classes,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int device_id,
    double* out_temperature,
    double* out_raw_cv_loss,
    double* out_cal_cv_loss,
    int* out_applied);

void SelectMulticlassEnsembleWeightsCVCalibratedExCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    bool simplex,
    const double* alphas,
    int num_alphas,
    bool fit_intercept,
    bool calibrate_temperature,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int forest_shares,
    double min_rel_softmax_gain,
    int device_id,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* out_temperature,
    int* out_temp_applied,
    int* out_class_shares);

pearson_selector::Selection SelectPearsonCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    pearson_selector::Method method,
    int top_k,
    std::vector<double> shrinkages,
    bool fit_intercept,
    int device_id);

void EnsembleSelectCoreCUDA(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_families,
    bool is_binary,
    double sigmoid,
    int method_kind,
    const double* alphas,
    int num_alphas,
    int top_k,
    int caruana_steps,
    bool fit_intercept,
    int threshold_metric,
    double threshold_beta,
    bool soft_labels,
    bool regression_guard,
    bool allow_non_finite,
    int device_id,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_oof_loss,
    int* out_pred_space,
    double* out_threshold_stats);

/*!
 * \brief Check if a pointer resides in CUDA device or managed memory (for C API helpers).
 */
bool IsCudaDevicePointer(const void* ptr, int* out_device_id = nullptr);

/*!
 * \brief Resolve and validate the target CUDA device ordinal across up to four input pointers.
 */
int ResolveEnsembleCudaDevicePtrs(
    const char* api_name,
    int requested_device,
    const void* p0,
    const void* p1 = nullptr,
    const void* p2 = nullptr,
    const void* p3 = nullptr);

/*!
 * \brief Copy a single column of a device row-major (n_rows, n_cols) double matrix to host.
 */
void CopyDeviceColumnToHost(const double* d_mat, int64_t n_rows, int n_cols, int col, int device_id, double* h_out);

/*!
 * \brief Allocate a device copy of a device/host (n_rows, n_cols) matrix and overwrite specified columns from host.
 */
void CopyDeviceMatrixWithUpdatedCols(
    const double* src_mat,
    int64_t n_rows,
    int n_cols,
    const std::vector<int>& cols,
    const std::vector<std::vector<double>>& col_vals,
    int device_id,
    double** out_d_mat);

void FreeDeviceMatrix(double* d_mat, int device_id) noexcept;

#endif  // USE_CUDA

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_CUDA_CUDA_ENSEMBLE_SELECTOR_HPP_
