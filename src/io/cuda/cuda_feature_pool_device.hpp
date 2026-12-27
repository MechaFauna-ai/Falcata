/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_CUDA_CUDA_FEATURE_POOL_DEVICE_HPP_
#define FALCATA_SRC_IO_CUDA_CUDA_FEATURE_POOL_DEVICE_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/feature_pool.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace Falcata {

/*!
 * \brief Device-resident packed copy of an EmbeddedFeaturePool, uploaded once per
 *        (Booster, CUDA device) and reused across all CUDA predict calls.
 */
class CUDADeviceFeaturePool {
 public:
  CUDADeviceFeaturePool(const EmbeddedFeaturePool& host_pool, int device_id);

  int device_id() const { return device_id_; }
  int32_t num_input_features() const { return num_input_features_; }
  int32_t num_generated_features() const { return num_generated_features_; }
  int32_t total_augmented_features() const { return num_input_features_ + num_generated_features_; }
  int32_t num_interactions() const { return num_interactions_; }
  int32_t num_groupby() const { return num_groupby_; }
  int32_t gb_features_per_spec() const { return gb_features_per_spec_; }
  int32_t num_freq() const { return num_freq_; }
  int32_t num_row_bin_cols() const { return num_row_bin_cols_; }
  int32_t num_row_num_cols() const { return num_row_num_cols_; }
  int32_t num_row_stats() const { return num_row_stats_; }
  int32_t svd_rank() const { return svd_rank_; }
  int32_t svd_num_na_cols() const { return svd_num_na_cols_; }
  int32_t svd_num_bin_cols() const { return svd_num_bin_cols_; }
  int32_t svd_num_cat_cols() const { return svd_num_cat_cols_; }
  double groupby_prior() const { return groupby_prior_; }
  int64_t Bytes() const { return static_cast<int64_t>(device_buf_.Size()); }

  const int32_t* d_inter_col0() const { return d_inter_col0_; }
  const int32_t* d_inter_col1() const { return d_inter_col1_; }
  const int32_t* d_inter_op() const { return d_inter_op_; }
  const int32_t* d_gb_cat_col() const { return d_gb_cat_col_; }
  const int32_t* d_gb_num_col() const { return d_gb_num_col_; }
  const double* d_gb_global_mean() const { return d_gb_global_mean_; }
  const double* d_gb_global_std() const { return d_gb_global_std_; }
  const int64_t* d_gb_table_offsets() const { return d_gb_table_offsets_; }
  const uint32_t* d_gb_table_keys() const { return d_gb_table_keys_; }
  const double* d_gb_table_mean() const { return d_gb_table_mean_; }
  const double* d_gb_table_std() const { return d_gb_table_std_; }
  const int64_t* d_gb_bin_offsets() const { return d_gb_bin_offsets_; }
  const double* d_gb_bin_edges() const { return d_gb_bin_edges_; }
  const int32_t* d_freq_col() const { return d_freq_col_; }
  const int64_t* d_freq_offsets() const { return d_freq_offsets_; }
  const uint32_t* d_freq_keys() const { return d_freq_keys_; }
  const double* d_freq_vals() const { return d_freq_vals_; }
  const int32_t* d_row_bin_cols() const { return d_row_bin_cols_; }
  const double* d_row_bin_idf() const { return d_row_bin_idf_; }
  const int32_t* d_row_num_cols() const { return d_row_num_cols_; }
  const double* d_row_num_mean() const { return d_row_num_mean_; }
  const double* d_row_num_inv_std() const { return d_row_num_inv_std_; }
  const int32_t* d_svd_na_cols() const { return d_svd_na_cols_; }
  const int32_t* d_svd_bin_cols() const { return d_svd_bin_cols_; }
  const int32_t* d_svd_cat_cols() const { return d_svd_cat_cols_; }
  const int64_t* d_svd_cat_offsets() const { return d_svd_cat_offsets_; }
  const uint32_t* d_svd_cat_keys() const { return d_svd_cat_keys_; }
  const int32_t* d_svd_cat_term_ids() const { return d_svd_cat_term_ids_; }
  const double* d_svd_weights() const { return d_svd_weights_; }
  const double* d_svd_V() const { return d_svd_V_; }

 private:
  int device_id_ = -1;
  int32_t num_input_features_ = 0;
  int32_t num_generated_features_ = 0;
  int32_t num_interactions_ = 0;
  int32_t num_groupby_ = 0;
  int32_t gb_features_per_spec_ = EmbeddedFeaturePool::kGroupByFeaturesV2;
  int32_t num_freq_ = 0;
  int32_t num_row_bin_cols_ = 0;
  int32_t num_row_num_cols_ = 0;
  int32_t num_row_stats_ = 0;
  int32_t svd_rank_ = 0;
  int32_t svd_num_na_cols_ = 0;
  int32_t svd_num_bin_cols_ = 0;
  int32_t svd_num_cat_cols_ = 0;
  double groupby_prior_ = 5.0;
  CUDAVector<uint8_t> device_buf_;
  const int32_t* d_inter_col0_ = nullptr;
  const int32_t* d_inter_col1_ = nullptr;
  const int32_t* d_inter_op_ = nullptr;
  const int32_t* d_gb_cat_col_ = nullptr;
  const int32_t* d_gb_num_col_ = nullptr;
  const double* d_gb_global_mean_ = nullptr;
  const double* d_gb_global_std_ = nullptr;
  const int64_t* d_gb_table_offsets_ = nullptr;
  const uint32_t* d_gb_table_keys_ = nullptr;
  const double* d_gb_table_mean_ = nullptr;
  const double* d_gb_table_std_ = nullptr;
  const int64_t* d_gb_bin_offsets_ = nullptr;
  const double* d_gb_bin_edges_ = nullptr;
  const int32_t* d_freq_col_ = nullptr;
  const int64_t* d_freq_offsets_ = nullptr;
  const uint32_t* d_freq_keys_ = nullptr;
  const double* d_freq_vals_ = nullptr;
  const int32_t* d_row_bin_cols_ = nullptr;
  const double* d_row_bin_idf_ = nullptr;
  const int32_t* d_row_num_cols_ = nullptr;
  const double* d_row_num_mean_ = nullptr;
  const double* d_row_num_inv_std_ = nullptr;
  const int32_t* d_svd_na_cols_ = nullptr;
  const int32_t* d_svd_bin_cols_ = nullptr;
  const int32_t* d_svd_cat_cols_ = nullptr;
  const int64_t* d_svd_cat_offsets_ = nullptr;
  const uint32_t* d_svd_cat_keys_ = nullptr;
  const int32_t* d_svd_cat_term_ids_ = nullptr;
  const double* d_svd_weights_ = nullptr;
  const double* d_svd_V_ = nullptr;
};

/*!
 * \brief Launch the fused CUDA feature-pool transform directly from device buffer ``d_src``
 *        (``nrow x num_input_features``) into contiguous row-major ``d_dst``
 *        (``nrow x (num_input_features + num_generated_features)``) on ``stream``.
 */
void LaunchEmbeddedFeaturePoolTransformCUDA(const CUDADeviceFeaturePool& dev_pool,
                                            const void* d_src,
                                            int data_type,
                                            int64_t nrow,
                                            int64_t row_stride,
                                            int64_t col_stride,
                                            void* d_dst,
                                            cudaStream_t stream);

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_IO_CUDA_CUDA_FEATURE_POOL_DEVICE_HPP_
