/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_METAL_METAL_FEATURE_POOL_HPP_
#define FALCATA_SRC_IO_METAL_METAL_FEATURE_POOL_HPP_

#ifdef USE_METAL

#include <Falcata/feature_pool.h>

#include <cstdint>
#include <memory>

namespace Falcata {

class MetalDeviceCatCTRPool;
class MetalPredictor;
struct MetalEarlyStopConfig;
struct MetalPredictStats;

/*!
 * \brief Cached Apple Metal device representation of an EmbeddedFeaturePool.
 * Safe to hold from plain C++ translation units (uses opaque Impl).
 */
class MetalDeviceFeaturePool {
 public:
  explicit MetalDeviceFeaturePool(const EmbeddedFeaturePool& host_pool);
  ~MetalDeviceFeaturePool();

  MetalDeviceFeaturePool(const MetalDeviceFeaturePool&) = delete;
  MetalDeviceFeaturePool& operator=(const MetalDeviceFeaturePool&) = delete;

  int32_t num_input_features() const;
  int32_t num_generated_features() const;

  struct Impl;
  const Impl* impl() const { return impl_.get(); }

 private:
  std::unique_ptr<Impl> impl_;
};

/*!
 * \brief Return true if Metal can execute FeaturePool transform for the given shape/types.
 */
bool CanTransformFeaturePoolMetal(const EmbeddedFeaturePool& pool,
                                  int64_t nrow,
                                  int32_t ncol,
                                  int data_type,
                                  int copy_orig,
                                  int out_dtype);

/*!
 * \brief Transform an arbitrary dense feature matrix on Apple Metal GPU using a fitted EmbeddedFeaturePool.
 */
void TransformFeaturePoolMetal(const EmbeddedFeaturePool& pool,
                               const void* data,
                               int data_type,
                               int64_t nrow,
                               int32_t ncol,
                               int is_row_major,
                               int copy_orig,
                               int out_dtype,
                               void* out,
                               int64_t out_len);

/*!
 * \brief Encode FeaturePool transform onto an existing MTLCommandBuffer (for embedded Booster Metal predict).
 *
 * When ``copy_orig == 0`` and ``dst_mtl_buf == src_mtl_buf``, appends generated features in-place at
 * column offset ``num_input_features`` within each ``out_width``-strided row.
 */
void EncodeFeaturePoolTransformMetal(const MetalDeviceFeaturePool& dev_pool,
                                     void* cmd_buf,
                                     void* src_mtl_buf,
                                     int64_t src_byte_offset,
                                     int data_type,
                                     int64_t nrow,
                                     int64_t row_stride,
                                     int64_t col_stride,
                                     int copy_orig,
                                     int out_dtype,
                                     int32_t out_width,
                                     void* dst_mtl_buf,
                                     int64_t dst_byte_offset,
                                     bool force_exact_fp64 = false);

/*!
 * \brief End-to-end GPU execution of embedded CatCTRPool and/or FeaturePool + MetalPredictor.
 *
 * Keeps all augmented feature chunks in device-private Metal memory and feeds them straight into
 * ``MetalPredictor::PredictMTLBuffer`` without copying augmented rows back to the CPU.
 */
void PredictWithEmbeddedPoolsMetal(const MetalDeviceCatCTRPool* dev_ctr_pool,
                                   const MetalDeviceFeaturePool* dev_fp_pool,
                                   MetalPredictor* predictor,
                                   const void* data,
                                   int data_type,
                                   int32_t nrow,
                                   int32_t ncol,
                                   int is_row_major,
                                   int32_t total_features,
                                   bool use_f32_embed,
                                   int predict_type,
                                   int start_iteration,
                                   int num_iteration,
                                   bool deterministic,
                                   const MetalEarlyStopConfig& early_stop,
                                   int64_t per_row_out,
                                   double* out_result,
                                   MetalPredictStats* out_stats);

}  // namespace Falcata

#endif  // USE_METAL
#endif  // FALCATA_SRC_IO_METAL_METAL_FEATURE_POOL_HPP_
