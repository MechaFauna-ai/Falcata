/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_ENSEMBLE_L2_STACKER_HPP_
#define FALCATA_SRC_BOOSTING_ENSEMBLE_L2_STACKER_HPP_

#include <cstdint>
#include <vector>

namespace Falcata {

/*!
 * \brief Assemble the dense L2 residual-stacker meta-feature matrix row-by-row using the exact
 *        ``CompositeBoosting::ComputeL2RowCore`` formula (OpenMP-parallel across rows).
 *
 * For each row ``r``, computes ``fs[j] = (sig_scale != 1.0) ? (fam_margins[r, j] * sig_scale) : fam_margins[r, j]``,
 * ``z_l1`` (either ``dot(fs, weights) + intercept`` when ``weights != nullptr`` or ``z_l1_override[r]`` when
 * ``weights == nullptr``), and writes ``[z_l1, std(fs), min(fs), max(fs), max(fs) - min(fs), fs[0..K-1], raw_pass]``
 * quantized through IEEE-754 ``float`` into ``out_l2`` (width ``5 + n_families + n_top_cols``).
 */
void EnsembleBuildL2Matrix(const double* fam_margins,
                           int64_t n_rows,
                           int n_families,
                           const double* weights,
                           double intercept,
                           double sig_scale,
                           const double* z_l1_override,
                           const void* raw_cols,
                           int raw_dtype,
                           int n_raw_cols_total,
                           const int32_t* top_col_indices,
                           int n_top_cols,
                           int num_threads,
                           void* out_l2,
                           int out_dtype,
                           double* out_z_l1);

/*!
 * \brief Aggregate pre-extracted per-booster gain feature importance vectors and return the top
 *        ``max_cols`` non-excluded raw feature indices sorted by ``(-total_gain, col_idx)``.
 */
void EnsembleSelectTopRawColsByGain(const std::vector<std::vector<double>>& booster_gains,
                                    int num_raw_features,
                                    const int32_t* exclude_cols,
                                    int num_exclude_cols,
                                    int max_cols,
                                    int32_t* out_cols,
                                    int32_t* out_num_cols);

/*!
 * \brief Build outer-fold-isolated inner CV fold assignments on rows where
 *        ``outer_fold_ids[i] != outer_fold``, never inspecting ``y`` or ``group_ids`` on held-out
 *        outer rows.
 *
 * When ``inner_nfold == 0`` (auto) and at least 2 distinct outer folds remain in the training split,
 * remaps the remaining outer fold IDs to ``0..(K-1)`` to preserve group/time/stratified boundaries.
 * When ``inner_nfold >= 2`` (explicit), or when fewer than 2 outer folds remain in auto mode,
 * builds ``k`` folds via ``GroupKFold`` (if ``group_ids != nullptr``), stratified CV (if
 * ``is_classification != 0`` and every class has at least ``k`` rows), or deterministic modulo.
 */
void BuildNestedInnerFolds(const uint8_t* outer_fold_ids,
                           int64_t n_rows,
                           int outer_fold,
                           int inner_nfold,
                           const double* y,
                           const int64_t* group_ids,
                           int is_classification,
                           uint64_t seed,
                           uint8_t* out_inner_fids,
                           int* out_inner_nfold);

/*!
 * \brief Build a deterministic inner holdout mask for L2 residual stacker early stopping
 *        (group-aware when ``group_ids != nullptr``, binary-stratified when ``is_classification != 0``,
 *        else random permutation).
 *
 * Writes ``1`` for validation rows and ``0`` for inner training rows into ``out_is_valid[0..n_train-1]``.
 * If a valid split is infeasible (``n_train < 2`` or fewer than 2 unique groups when ``group_ids != nullptr``),
 * fills ``out_is_valid`` with zeros and sets ``*out_n_valid = 0`` (when non-null).
 */
void BuildL2InnerEarlyStopSplit(int64_t n_train,
                                const double* y_train,
                                const int64_t* group_ids,
                                int is_classification,
                                double valid_frac,
                                uint64_t seed,
                                uint8_t* out_is_valid,
                                int64_t* out_n_valid);

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_ENSEMBLE_L2_STACKER_HPP_
