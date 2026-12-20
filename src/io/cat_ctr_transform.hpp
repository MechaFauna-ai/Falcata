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
                               double rsfc_min_gain = 0.015);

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

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_CAT_CTR_TRANSFORM_HPP_
