/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_CUDA_CUDA_POOL_TRANSFORM_HPP_
#define FALCATA_SRC_IO_CUDA_CUDA_POOL_TRANSFORM_HPP_

#ifdef USE_CUDA

#include <Falcata/cat_ctr_pool.h>
#include <Falcata/feature_pool.h>

#include <cstdint>

namespace Falcata {

/*!
 * \brief TransformCatCTRPoolCPU on a CUDA device, for host input and output.
 *
 * Sends the rows in chunks through the kernels that Booster prediction uses for an embedded pool. The kernels write
 * the type they read, so they run in float64 unless both the input and the output are float32.
 */
void TransformCatCTRPoolCUDA(const EmbeddedCatCTRPool& pool,
                             const void* data,
                             int data_type,
                             int64_t nrow,
                             int32_t ncol,
                             int is_row_major,
                             int copy_orig,
                             int out_dtype,
                             void* out,
                             int num_threads,
                             int gpu_device_id);

/*! \brief TransformFeaturePoolCPU on a CUDA device, for host input and output; see TransformCatCTRPoolCUDA. */
void TransformFeaturePoolCUDA(const EmbeddedFeaturePool& pool,
                              const void* data,
                              int data_type,
                              int64_t nrow,
                              int32_t ncol,
                              int is_row_major,
                              int copy_orig,
                              int out_dtype,
                              void* out,
                              int64_t out_len,
                              int num_threads,
                              int gpu_device_id);

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_IO_CUDA_CUDA_POOL_TRANSFORM_HPP_
