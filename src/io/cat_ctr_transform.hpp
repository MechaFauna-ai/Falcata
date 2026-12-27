/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_CAT_CTR_TRANSFORM_HPP_
#define FALCATA_SRC_IO_CAT_CTR_TRANSFORM_HPP_

#include <Falcata/cat_ctr_pool.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace Falcata {

/*!
 * \brief Compute a tight, overflow-checked upper bound on the augmented column width
 *        (``raw_ncol + num_ctr_features``) produced by ``FitCatCTRPoolAndTransform`` with
 *        ``copy_orig=1`` and ``max_rsfc_specs=0``.
 */
int32_t EstimateMaxCatCTRAugCols(int32_t raw_ncol,
                                 int32_t num_clean_cats,
                                 int max_order,
                                 int max_pairs,
                                 int num_priors,
                                 int32_t num_classes);

/*!
 * \brief Fit a CatBoost-style 1-way + 2-way categorical CTR pool (plus optional v3 k-way RSFC
 *        Random Subset Feature Compression) and transform the training matrix without target
 *        leakage (fold-clean OOF when ``fold_ids != nullptr``, or multi-permutation Ordered
 *        Target Statistics when ``fold_ids == nullptr``).
 *
 * When ``num_cat_cols == 0`` and ``max_rsfc_specs > 0`` and zero RSFC subsets pass ``rsfc_min_gain``,
 * ``*out_pool`` is set to ``nullptr`` and ``*out_num_cols`` is set to ``copy_orig ? ncol : 0`` cleanly.
 */
void FitCatCTRPoolAndTransform(const void* data,
                               int data_type,
                               int64_t nrow,
                               int32_t ncol,
                               int is_row_major,
                               const int32_t* cat_cols,
                               int32_t num_cat_cols,
                               const double* y,
                               const double* sample_weight,
                               const uint8_t* fold_ids,
                               int max_order,
                               int max_pairs,
                               const double* priors,
                               int num_priors,
                               int n_perms,
                               uint64_t seed,
                               int num_threads,
                               int out_dtype,
                               int copy_orig,
                               void* out_ctr,
                               int64_t out_ctr_len,
                               int32_t* out_num_cols,
                               std::unique_ptr<EmbeddedCatCTRPool>* out_pool,
                               int32_t num_classes = 1,
                               const int32_t* num_cols = nullptr,
                               int32_t num_num_cols = 0,
                               int32_t max_rsfc_specs = 0,
                               double rsfc_min_gain = 0.015,
                               int use_cuda = 0,
                               int gpu_device_id = 0,
                               int pair_selection_mode = 0);

/*!
 * \brief Fit a CatBoost-style 1-way + 2-way categorical CTR pool and emit ``n_perms``
 *        separate strictly causal Ordered Target Statistics training views (one per random
 *        permutation, without cross-permutation averaging / LOO leakage).
 *
 * When ``use_cuda != 0`` (and built with CUDA), runs on GPU via CUB radix sort and segmented
 * exclusive prefix scan; otherwise runs on CPU with OpenMP, producing matching results.
 */
void FitCatCTROrderedPerms(const void* data,
                           int data_type,
                           int64_t nrow,
                           int32_t ncol,
                           int is_row_major,
                           const int32_t* cat_cols,
                           int32_t num_cat_cols,
                           const double* y,
                           int32_t num_classes,
                           const double* sample_weight,
                           int max_order,
                           int max_pairs,
                           const double* priors,
                           int num_priors,
                           int n_perms,
                           uint64_t seed,
                           int num_threads,
                           int use_cuda,
                           int gpu_device_id,
                           int out_dtype,
                           int copy_orig,
                           void* const* out_perms,
                           int64_t out_perm_len,
                           int32_t* out_num_cols,
                           std::unique_ptr<EmbeddedCatCTRPool>* out_pool,
                           int pair_selection_mode = 0);

#ifdef USE_CUDA
void ValidateCatCTRCUDADevice(int gpu_device_id);

void FitCatCTRCUDA(
    const void* data,
    int data_type,
    int64_t nrow,
    int32_t ncol,
    int is_row_major,
    const std::vector<std::vector<uint32_t>>& encoded_cols,
    const std::vector<std::pair<int32_t, int32_t>>& spec_local_pairs,
    const std::vector<std::vector<int32_t>>& rsfc_raw_cols,
    const std::vector<uint8_t>& col_is_num_rsfc,
    const std::vector<uint8_t>& col_is_binned_full,
    const std::vector<std::vector<double>>& col_bin_edges_by_raw,
    int32_t nt,
    bool is_multiclass,
    const double* y,
    const std::vector<int32_t>& y_cls,
    const double* sample_weight,
    const std::vector<double>& global_priors,
    const std::vector<double>& eff_priors,
    bool use_fold_oof,
    int F,
    const uint8_t* fold_ids,
    const int fold_to_idx[256],
    const std::vector<double>& fold_prior_other,
    const std::vector<double>& fold_count_scale,
    const std::vector<std::vector<int64_t>>& perms,
    int gpu_device_id,
    int num_threads,
    int out_dtype,
    int32_t out_width,
    int32_t ctr_col_offset,
    bool average_into_first,
    void* const* out_perms,
    std::vector<std::vector<uint64_t>>* spec_keys,
    std::vector<std::vector<float>>* spec_counts,
    std::vector<std::vector<float>>* spec_sums);
#endif  // USE_CUDA

/*!
 * \brief Transform an arbitrary raw feature matrix on CPU using a fitted EmbeddedCatCTRPool.
 */
void TransformCatCTRPoolCPU(const EmbeddedCatCTRPool& pool,
                            const void* data,
                            int data_type,
                            int64_t nrow,
                            int32_t ncol,
                            int is_row_major,
                            int copy_orig,
                            int out_dtype,
                            void* out,
                            int num_threads);

/*!
 * \brief Compute strictly nested fold-clean CatCTR features for a single outer CV fold
 *        ``target_fold`` using the exact fixed spec schema and priors of ``schema_pool``.
 *
 * Rows with ``outer_fold_ids[r] != target_fold`` receive inner ``inner_nfold``-fold OOF CTR
 * values computed exclusively from outer training rows; rows with ``outer_fold_ids[r] == target_fold``
 * receive full outer-training CTR values. Labels on ``target_fold`` are never read.
 */
void FitNestedCatCTRFold(const EmbeddedCatCTRPool& schema_pool,
                         const void* data,
                         int data_type,
                         int64_t nrow,
                         int32_t ncol,
                         int is_row_major,
                         const double* y,
                         const double* sample_weight,
                         const uint8_t* outer_fold_ids,
                         int target_fold,
                         int inner_nfold,
                         uint64_t seed,
                         int num_threads,
                         int out_dtype,
                         int copy_orig,
                         void* out_ctr,
                         int64_t out_ctr_len);

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_CAT_CTR_TRANSFORM_HPP_
