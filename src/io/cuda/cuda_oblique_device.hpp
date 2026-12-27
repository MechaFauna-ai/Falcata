/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_CUDA_CUDA_OBLIQUE_DEVICE_HPP_
#define FALCATA_SRC_IO_CUDA_CUDA_OBLIQUE_DEVICE_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/oblique_pool.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace Falcata {

/*!
 * \brief Device-resident packed copy of an EmbeddedObliquePool, uploaded once per
 *        (Booster, CUDA device) and reused across all CUDA predict calls with zero
 *        per-call metadata copies.
 */
class CUDADeviceObliquePool {
 public:
  CUDADeviceObliquePool(const EmbeddedObliquePool& host_pool, int device_id);

  int device_id() const { return device_id_; }
  int32_t num_raw_features() const { return num_raw_features_; }
  int32_t num_proj() const { return num_proj_; }
  int32_t na_summary_blocks() const { return na_summary_blocks_; }
  int32_t na_raw_limit() const { return na_raw_limit_; }
  int32_t num_na_features() const { return (na_summary_blocks_ > 0) ? (1 + na_summary_blocks_) : 0; }
  int32_t total_appended_features() const { return num_proj_ + num_na_features(); }
  int32_t total_augmented_features() const { return num_raw_features_ + total_appended_features(); }
  int64_t total_terms() const { return total_terms_; }
  int64_t Bytes() const { return static_cast<int64_t>(device_buf_.Size()); }

  const int64_t* d_offsets() const { return d_offsets_; }
  const int32_t* d_cols() const { return d_cols_; }
  const float* d_weights() const { return d_weights_; }
  const float* d_center() const { return d_center_; }
  const float* d_scale() const { return d_scale_; }
  const int64_t* d_rg_offsets() const { return d_rg_offsets_; }
  const float* d_rg_knots_x() const { return d_rg_knots_x_; }
  const float* d_rg_knots_z() const { return d_rg_knots_z_; }
  bool has_rank_gauss() const { return d_rg_offsets_ != nullptr; }

 private:
  int device_id_ = -1;
  int32_t num_raw_features_ = 0;
  int32_t num_proj_ = 0;
  int32_t na_summary_blocks_ = 0;
  int32_t na_raw_limit_ = 0;
  int64_t total_terms_ = 0;
  CUDAVector<uint8_t> device_buf_;
  const int64_t* d_offsets_ = nullptr;
  const int32_t* d_cols_ = nullptr;
  const float* d_weights_ = nullptr;
  const float* d_center_ = nullptr;
  const float* d_scale_ = nullptr;
  const int64_t* d_rg_offsets_ = nullptr;
  const float* d_rg_knots_x_ = nullptr;
  const float* d_rg_knots_z_ = nullptr;
};

/*!
 * \brief Launch the fused CUDA oblique projection transform directly from a device input
 *        buffer ``d_src`` (``nrow x num_raw_features``) into a contiguous row-major device
 *        buffer ``d_dst`` (``nrow x (num_raw_features + num_proj)``) of the same float32/float64
 *        element type on ``stream``, using cached device pool metadata.
 */
void LaunchEmbeddedObliqueTransformCUDA(const CUDADeviceObliquePool& dev_pool,
                                        const void* d_src,
                                        int data_type,
                                        int64_t nrow,
                                        int64_t row_stride,
                                        int64_t col_stride,
                                        void* d_dst,
                                        cudaStream_t stream);

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_IO_CUDA_CUDA_OBLIQUE_DEVICE_HPP_
