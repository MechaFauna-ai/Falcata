/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_METAL_METAL_CAT_CTR_HPP_
#define FALCATA_SRC_IO_METAL_METAL_CAT_CTR_HPP_

#ifdef USE_METAL

#include <Falcata/cat_ctr_pool.h>

#include <cstdint>
#include <memory>

namespace Falcata {

/*!
 * \brief Cached Apple Metal device representation of an EmbeddedCatCTRPool.
 * Safe to hold from plain C++ translation units (uses opaque Impl).
 */
class MetalDeviceCatCTRPool {
 public:
  explicit MetalDeviceCatCTRPool(const EmbeddedCatCTRPool& host_pool);
  ~MetalDeviceCatCTRPool();

  MetalDeviceCatCTRPool(const MetalDeviceCatCTRPool&) = delete;
  MetalDeviceCatCTRPool& operator=(const MetalDeviceCatCTRPool&) = delete;

  int32_t num_raw_features() const;
  int32_t num_ctr_features() const;
  int32_t num_specs() const;
  int32_t num_priors() const;
  int32_t num_targets() const;
  bool has_rsfc() const;

  struct Impl;
  const Impl* impl() const { return impl_.get(); }

 private:
  std::unique_ptr<Impl> impl_;
};

/*!
 * \brief Return true if Metal can execute CatCTRPool transform for the given shape/types.
 */
bool CanTransformCatCTRMetal(const EmbeddedCatCTRPool& pool,
                             int64_t nrow,
                             int32_t ncol,
                             int data_type,
                             int copy_orig,
                             int out_dtype);

/*!
 * \brief Transform an arbitrary dense feature matrix on Apple Metal GPU using a fitted EmbeddedCatCTRPool.
 */
void TransformCatCTRPoolMetal(const EmbeddedCatCTRPool& pool,
                              const void* data,
                              int data_type,
                              int64_t nrow,
                              int32_t ncol,
                              int is_row_major,
                              int copy_orig,
                              int out_dtype,
                              void* out);

/*!
 * \brief Encode CatCTRPool transform onto an existing MTLCommandBuffer (for embedded Booster Metal predict).
 *
 * Writes ``[raw (if copy_orig != 0) | ctr]`` into ``dst_mtl_buf`` with row stride ``out_width`` elements.
 */
void EncodeCatCTRTransformMetal(const MetalDeviceCatCTRPool& dev_pool,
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

}  // namespace Falcata

#endif  // USE_METAL
#endif  // FALCATA_SRC_IO_METAL_METAL_CAT_CTR_HPP_
