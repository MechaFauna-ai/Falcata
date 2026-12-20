/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_CUDA_CUDA_CAT_CTR_DEVICE_HPP_
#define FALCATA_SRC_IO_CUDA_CUDA_CAT_CTR_DEVICE_HPP_

#ifdef USE_CUDA

#include <Falcata/cat_ctr_pool.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <cuda_runtime.h>

#include <cstdint>

namespace Falcata {

/*!
 * \brief Device-resident packed copy of an EmbeddedCatCTRPool, uploaded once per
 *        (Booster, CUDA device) and reused across all CUDA predict calls.
 */
class CUDADeviceCatCTRPool {
 public:
  CUDADeviceCatCTRPool(const EmbeddedCatCTRPool& host_pool, int device_id);

  int device_id() const { return device_id_; }
  int32_t num_raw_features() const { return num_raw_features_; }
  int32_t num_ctr_features() const { return num_ctr_features_; }
  int32_t num_specs() const { return num_specs_; }
  int32_t num_priors() const { return num_priors_; }
  int32_t num_targets() const { return num_targets_; }
  bool has_rsfc() const { return has_rsfc_; }
  double global_prior() const { return global_prior_; }
  int64_t Bytes() const { return static_cast<int64_t>(device_buf_.Size()); }

  const int32_t* d_spec_col0() const { return d_spec_col0_; }
  const int32_t* d_spec_col1() const { return d_spec_col1_; }
  const int64_t* d_table_offsets() const { return d_table_offsets_; }
  const uint64_t* d_table_keys() const { return d_table_keys_; }
  const float* d_table_counts() const { return d_table_counts_; }
  const float* d_table_sums() const { return d_table_sums_; }
  const double* d_priors() const { return d_priors_; }
  const double* d_global_priors() const { return d_global_priors_; }
  const int64_t* d_rsfc_spec_offsets() const { return d_rsfc_spec_offsets_; }
  const int32_t* d_rsfc_spec_cols() const { return d_rsfc_spec_cols_; }
  const int64_t* d_col_bin_offsets() const { return d_col_bin_offsets_; }
  const double* d_col_bin_edges() const { return d_col_bin_edges_; }

 private:
  int device_id_ = -1;
  int32_t num_raw_features_ = 0;
  int32_t num_ctr_features_ = 0;
  int32_t num_specs_ = 0;
  int32_t num_priors_ = 0;
  int32_t num_targets_ = 1;
  bool has_rsfc_ = false;
  double global_prior_ = 0.0;
  CUDAVector<uint8_t> device_buf_;
  const int32_t* d_spec_col0_ = nullptr;
  const int32_t* d_spec_col1_ = nullptr;
  const int64_t* d_table_offsets_ = nullptr;
  const uint64_t* d_table_keys_ = nullptr;
  const float* d_table_counts_ = nullptr;
  const float* d_table_sums_ = nullptr;
  const double* d_priors_ = nullptr;
  const double* d_global_priors_ = nullptr;
  const int64_t* d_rsfc_spec_offsets_ = nullptr;
  const int32_t* d_rsfc_spec_cols_ = nullptr;
  const int64_t* d_col_bin_offsets_ = nullptr;
  const double* d_col_bin_edges_ = nullptr;
};

/*!
 * \brief Launch the fused CUDA categorical CTR lookup transform directly from a device input
 *        buffer ``d_src`` (``nrow x num_raw_features``) into a contiguous row-major device
 *        buffer ``d_dst`` (``nrow x (num_raw_features + num_ctr_features)``) of the same
 *        float32/float64 element type on ``stream``.
 */
void LaunchEmbeddedCatCTRTransformCUDA(const CUDADeviceCatCTRPool& dev_pool,
                                       const void* d_src,
                                       int data_type,
                                       int64_t nrow,
                                       int64_t row_stride,
                                       int64_t col_stride,
                                       void* d_dst,
                                       cudaStream_t stream);

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_IO_CUDA_CUDA_CAT_CTR_DEVICE_HPP_
