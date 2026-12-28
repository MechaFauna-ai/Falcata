/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_SPARSE_SVD_HPP_
#define FALCATA_SRC_IO_SPARSE_SVD_HPP_

#include <Falcata/feature_pool.h>

#include <cstdint>
#include <vector>

namespace Falcata {

/*!
 * \brief Orthonormalize the columns of a row-major matrix in place (modified Gram-Schmidt, two passes).
 *
 * A column whose remaining squared norm is not finite or at most 1e-24 becomes all zeros.
 * Allocates one temporary copy of the matrix.
 *
 * \param[in,out] mat Row-major matrix with ``rows * cols`` elements
 * \param rows Number of rows
 * \param cols Number of columns
 * \return ``cols``
 */
int32_t OrthonormalizeRowMajor(std::vector<double>* mat, int64_t rows, int32_t cols);

/*!
 * \brief Fit a strictly unsupervised, deterministic randomized Truncated SVD over the
 *        TF-IDF row-L2-normalized sparse indicator matrix of raw missingness flags,
 *        binary 0/1 indicators, and top-frequency categorical one-hot levels.
 *
 * Populates the v4 ``svd_*`` fields of ``pool`` (or leaves ``pool->svd_rank = 0`` if
 * ``nrow < 30`` or fewer than ``max(svd_rank + 2, 12)`` informative sparse indicators exist).
 *
 * \param data Input feature matrix (float32 or float64)
 * \param data_type C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64
 * \param nrow Number of rows
 * \param ncol Number of input columns
 * \param is_row_major Non-zero if row-major
 * \param num_cols Clean numeric column indices
 * \param cat_cols Clean categorical column indices
 * \param svd_rank Target SVD rank (0 = disabled, clamped to [1, 32])
 * \param max_terms Maximum sparse indicator vocabulary size (clamped to [16, 4096])
 * \param seed Deterministic SplitMix64 seed for Gaussian sketch
 * \param num_threads OpenMP thread count
 * \param[out] pool Target EmbeddedFeaturePool whose ``svd_*`` fields are populated
 */
void FitSparseSVDIntoFeaturePool(const void* data,
                                 int data_type,
                                 int64_t nrow,
                                 int32_t ncol,
                                 int is_row_major,
                                 const std::vector<int32_t>& num_cols,
                                 const std::vector<int32_t>& cat_cols,
                                 int32_t svd_rank,
                                 int32_t max_terms,
                                 uint64_t seed,
                                 int num_threads,
                                 EmbeddedFeaturePool* pool);

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_SPARSE_SVD_HPP_
