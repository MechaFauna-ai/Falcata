/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_IO_METAL_METAL_ROW_MULT_HPP_
#define FALCATA_SRC_IO_METAL_METAL_ROW_MULT_HPP_

#include <Falcata/meta.h>

#include <cstdint>

#include <Falcata/utils/row_mult.hpp>

namespace Falcata {

#ifdef USE_METAL

void BuildRowMultMetal(RowMultPolicy policy,
                       int32_t num_data,
                       const label_t* labels,
                       const uint8_t* fold_ids,
                       uint8_t holdout_fold,
                       double param,
                       bool stochastic,
                       uint32_t seed,
                       uint32_t stream_id,
                       uint8_t* out_row_mult);

#endif  // USE_METAL

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_METAL_METAL_ROW_MULT_HPP_
