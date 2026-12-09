/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/c_api.h>

#include "c_api_internal.hpp"
#include "io/oblique_transform.hpp"

using Falcata::FLC_APIHandleException;

int FLC_ObliqueTransform(const void* data,
                         int data_type,
                         int64_t nrow,
                         int32_t ncol,
                         int64_t row_stride,
                         int64_t col_stride,
                         int32_t num_proj,
                         const int64_t* proj_offsets,
                         const int32_t* proj_cols,
                         const float* proj_weights,
                         const float* center,
                         const float* scale,
                         int copy_orig,
                         int out_dtype,
                         void* out,
                         int num_threads) {
  API_BEGIN();
  Falcata::ObliqueTransform(data, data_type, nrow, ncol, row_stride, col_stride, num_proj,
                            proj_offsets, proj_cols, proj_weights, center, scale,
                            copy_orig, out_dtype, out, num_threads);
  API_END();
}
