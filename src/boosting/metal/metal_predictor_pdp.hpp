/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_METAL_METAL_PREDICTOR_PDP_HPP_
#define FALCATA_SRC_BOOSTING_METAL_METAL_PREDICTOR_PDP_HPP_

#ifdef USE_METAL

#include <Falcata/boosting.h>

#include <cstdint>

namespace Falcata {

/*!
 * \brief Compute Friedman tree recursion or brute-force partial dependence on Apple Metal.
 *
 * Falls back cleanly with a warning to the CPU Boosting implementation for unsupported
 * model types (linear trees, embedded pools, host-only output conversions, or depth >= 63).
 */
void MetalPartialDependence(const Boosting* boosting,
                            const Boosting::PredictRange& range,
                            const int32_t* target_features,
                            int32_t num_target_features,
                            const double* grid_values,
                            int32_t num_grid_points,
                            const void* data,
                            int data_type,
                            int64_t num_row,
                            int32_t num_col,
                            int64_t row_stride,
                            int64_t col_stride,
                            const double* sample_weight,
                            int method,
                            bool raw_score,
                            double* out);

}  // namespace Falcata

#endif  // USE_METAL
#endif  // FALCATA_SRC_BOOSTING_METAL_METAL_PREDICTOR_PDP_HPP_
