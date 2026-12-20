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
 * \brief Fit a CatBoost-style 1-way + 2-way categorical CTR pool and transform the training matrix
 *        without target leakage (fold-clean OOF when ``fold_ids != nullptr``, or multi-permutation
 *        Ordered Target Statistics when ``fold_ids == nullptr``).
 *
 * \param data Input raw feature matrix (float32 or float64, row-major or col-major).
 * \param data_type C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64.
 * \param nrow Number of rows (> 0).
 * \param ncol Number of raw input columns (> 0).
 * \param is_row_major Non-zero if ``data`` is row-major; 0 if col-major.
 * \param cat_cols Array of length ``num_cat_cols`` of raw categorical column indices in ``[0, ncol)``.
 * \param num_cat_cols Number of categorical columns (> 0).
 * \param y Target values of length ``nrow``.
 * \param sample_weight Optional non-negative sample weights of length ``nrow`` (nullable).
 * \param fold_ids Optional uint8 CV fold assignments of length ``nrow`` (nullable; enables fold-clean OOF CTR).
 * \param max_order 1 for 1-way only, 2 for 1-way + 2-way categorical combinations.
 * \param max_pairs Maximum number of 2-way combinations to generate (default 45).
 * \param priors Smoothing priors array (if null/empty, defaults to {1.0, 10.0}).
 * \param num_priors Number of smoothing priors.
 * \param n_perms Number of random permutations for Ordered Target Statistics when ``fold_ids == nullptr`` (default 4).
 * \param seed Deterministic RNG seed.
 * \param num_threads Number of OpenMP threads (<= 0 uses default).
 * \param out_dtype C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64 for ``out_ctr``.
 * \param copy_orig If non-zero, ``out_ctr`` has width ``ncol + K_ctr`` with ``[raw | ctr]``; else width ``K_ctr``.
 * \param out_ctr Pre-allocated output buffer (may be null only when querying output feature count via ``out_pool``).
 * \param out_pool Output fitted EmbeddedCatCTRPool with full-train sorted lookup tables for inference.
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
                               int32_t num_classes = 1);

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
