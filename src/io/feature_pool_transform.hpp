/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_FEATURE_POOL_TRANSFORM_HPP_
#define FALCATA_SRC_IO_FEATURE_POOL_TRANSFORM_HPP_

#include <Falcata/feature_pool.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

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
                                std::unique_ptr<EmbeddedFeaturePool>* out_pool,
                                int use_cuda = 0,
                                int gpu_device_id = 0);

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
                                  std::unique_ptr<EmbeddedFeaturePool>* out_pool,
                                  int use_cuda = 0,
                                  int gpu_device_id = 0);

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
                                  std::unique_ptr<EmbeddedFeaturePool>* out_pool,
                                  int use_cuda = 0,
                                  int gpu_device_id = 0);

#ifdef USE_CUDA
void ValidateFeaturePoolCUDADevice(int gpu_device_id);

struct FPInterCandGPU {
  int32_t ia;
  int32_t ib;
  int32_t op;
  uint8_t swap_ab;
};

struct FPInterSpecGPU {
  int32_t c0;
  int32_t c1;
  int32_t op;
};

struct FPGroupBySpecGPU {
  int32_t cat_col;
  int32_t num_col;
  std::vector<double> bin_edges;
};

void ScreenFeaturePoolInteractionsCUDA(
    const std::vector<std::vector<double>>& top_sub,
    const std::vector<double>& y_sub,
    const std::vector<int32_t>& cls_sub,
    int32_t num_classes,
    bool is_binary_y,
    const std::vector<int64_t>& eval_idx,
    const std::vector<int64_t>& hist_idx,
    bool use_nested_folds,
    const std::vector<int16_t>& sub_folds,
    int F,
    uint64_t split_seed,
    const std::vector<FPInterCandGPU>& cands,
    int gpu_device_id,
    std::vector<uint8_t>* out_valid,
    std::vector<double>* out_lin_scores,
    std::vector<uint8_t>* out_lin_ok,
    std::vector<double>* out_hist_scores,
    std::vector<uint8_t>* out_hist_ok);

void ScreenFeaturePoolGroupByCUDA(
    const std::vector<std::vector<uint32_t>>& cat_sub_codes,
    const std::vector<std::vector<double>>& gb_num_sub,
    const std::vector<std::pair<size_t, size_t>>& gb_pairs,
    double groupby_prior,
    int gpu_device_id,
    std::vector<double>* out_r2);

void FitAndMaterializeFeaturePoolCUDA(
    const void* data,
    int data_type,
    int64_t nrow,
    int32_t ncol,
    int is_row_major,
    const std::vector<FPInterSpecGPU>& selected_inters,
    const std::vector<FPGroupBySpecGPU>& selected_gbs,
    double groupby_prior,
    const std::vector<int32_t>& selected_freq_cols,
    const std::vector<int32_t>& selected_row_bin_cols,
    const std::vector<int32_t>& selected_row_num_cols,
    const EmbeddedFeaturePool& svd_holder,
    bool use_fold_oof,
    int F,
    const uint8_t* fold_ids,
    const int fold_to_idx[256],
    int gpu_device_id,
    int num_threads,
    int out_dtype,
    int copy_orig,
    void* out_buf,
    int32_t out_width,
    int32_t fp_col_off,
    std::vector<double>* gb_gmean,
    std::vector<double>* gb_gstd,
    std::vector<std::vector<uint32_t>>* gb_keys,
    std::vector<std::vector<double>>* gb_means,
    std::vector<std::vector<double>>* gb_stds,
    std::vector<std::vector<uint32_t>>* freq_keys_per,
    std::vector<std::vector<double>>* freq_vals_per,
    std::vector<double>* row_bin_idf,
    std::vector<double>* row_num_mean,
    std::vector<double>* row_num_inv_std);
#endif  // USE_CUDA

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
