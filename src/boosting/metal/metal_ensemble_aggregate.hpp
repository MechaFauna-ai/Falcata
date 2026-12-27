/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_BOOSTING_METAL_METAL_ENSEMBLE_AGGREGATE_HPP_
#define FALCATA_SRC_BOOSTING_METAL_METAL_ENSEMBLE_AGGREGATE_HPP_

#ifdef USE_METAL

#include <cstdint>

namespace Falcata {

/*!
 * \brief Native Metal GPU double-double ensemble prediction aggregation for
 *        margin_mean, prob_mean, and members modes on Apple Silicon unified memory.
 * \return true if executed on Metal GPU; false if caller should use CPU fallback
 *         (e.g. rank_mean, small workloads, or extreme parameter scales).
 */
bool EnsembleAggregatePredictionsMetal(const double* raw_margins,
                                       int64_t nrow,
                                       int32_t num_members,
                                       int agg_mode,
                                       int is_binary,
                                       int raw_score,
                                       const double* weights,
                                       const double* prior_deltas,
                                       const double* sigmoids,
                                       const double* member_scales,
                                       double* out);

}  // namespace Falcata

#endif  // USE_METAL

#endif  // FALCATA_SRC_BOOSTING_METAL_METAL_ENSEMBLE_AGGREGATE_HPP_
