/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_FEATURE_POOL_TRANSFORM_HPP_
#define FALCATA_SRC_IO_FEATURE_POOL_TRANSFORM_HPP_

#include <Falcata/feature_pool.h>

#include <cstdint>
#include <memory>

namespace Falcata {

/*!
 * \brief Fit a native EmbeddedFeaturePool (pairwise numeric interactions + fold-clean empirical-Bayes
 *        group-by aggregations) and optionally transform the training matrix.
 *
 * If no candidate interaction or group-by pair exceeds the signal threshold, ``*out_pool`` is set to
 * ``nullptr`` and ``*out_num_cols`` is set to ``copy_orig ? ncol : 0`` without error.
 */
void FitFeaturePoolAndTransform(const void* data,
                                int data_type,
                                int64_t nrow,
                                int32_t ncol,
                                int is_row_major,
                                const int32_t* num_cols,
                                int32_t num_num_cols,
                                const int32_t* cat_cols,
                                int32_t num_cat_cols,
                                const double* y,
                                int32_t num_classes,
                                const uint8_t* fold_ids,
                                int32_t max_interactions,
                                int32_t max_groupby_pairs,
                                double groupby_prior,
                                double min_interaction_gain,
                                int num_threads,
                                int out_dtype,
                                int copy_orig,
                                void* out_buf,
                                int64_t out_buf_len,
                                int32_t* out_num_cols,
                                std::unique_ptr<EmbeddedFeaturePool>* out_pool);

/*!
 * \brief Fit a native EmbeddedFeaturePool v3 (2-stage top-48 interactions, fold-clean empirical-Bayes
 *        group-by aggregations with optional low-cardinality integer dual-view, native frequency encoding,
 *        and unsupervised binary/continuous row-wise statistical summaries).
 */
void FitFeaturePoolAndTransformV3(const void* data,
                                  int data_type,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int is_row_major,
                                  const int32_t* num_cols,
                                  int32_t num_num_cols,
                                  const int32_t* cat_cols,
                                  int32_t num_cat_cols,
                                  const double* y,
                                  int32_t num_classes,
                                  const uint8_t* fold_ids,
                                  int32_t max_interactions,
                                  int32_t max_groupby_pairs,
                                  double groupby_prior,
                                  double min_interaction_gain,
                                  int32_t max_freq_cols,
                                  int enable_row_stats,
                                  int enable_low_card_int_groupby,
                                  int num_threads,
                                  int out_dtype,
                                  int copy_orig,
                                  void* out_buf,
                                  int64_t out_buf_len,
                                  int32_t* out_num_cols,
                                  std::unique_ptr<EmbeddedFeaturePool>* out_pool);

/*!
 * \brief Fit a native EmbeddedFeaturePool v4 (adds per-column min_freq_cardinality filtering and
 *        unsupervised TF-IDF row-L2-normalized sparse Truncated SVD over missingness + binary +
 *        top-frequency categorical one-hot indicators).
 */
void FitFeaturePoolAndTransformV4(const void* data,
                                  int data_type,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int is_row_major,
                                  const int32_t* num_cols,
                                  int32_t num_num_cols,
                                  const int32_t* cat_cols,
                                  int32_t num_cat_cols,
                                  const double* y,
                                  int32_t num_classes,
                                  const uint8_t* fold_ids,
                                  int32_t max_interactions,
                                  int32_t max_groupby_pairs,
                                  double groupby_prior,
                                  double min_interaction_gain,
                                  int32_t max_freq_cols,
                                  int32_t min_freq_cardinality,
                                  int enable_row_stats,
                                  int enable_low_card_int_groupby,
                                  int32_t svd_rank,
                                  int32_t svd_max_terms,
                                  uint64_t svd_seed,
                                  int num_threads,
                                  int out_dtype,
                                  int copy_orig,
                                  void* out_buf,
                                  int64_t out_buf_len,
                                  int32_t* out_num_cols,
                                  std::unique_ptr<EmbeddedFeaturePool>* out_pool);

/*!
 * \brief Transform an arbitrary dense feature matrix on CPU using a fitted EmbeddedFeaturePool.
 */
void TransformFeaturePoolCPU(const EmbeddedFeaturePool& pool,
                             const void* data,
                             int data_type,
                             int64_t nrow,
                             int32_t ncol,
                             int is_row_major,
                             int copy_orig,
                             int out_dtype,
                             void* out,
                             int64_t out_len,
                             int num_threads);

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_FEATURE_POOL_TRANSFORM_HPP_
