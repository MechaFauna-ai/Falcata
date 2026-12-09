/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include "cuda_multiclass_objective_lean.cuh"

namespace Falcata {

namespace cuda_multiclass_detail {

template bool LaunchMulticlassSoftmaxRegistersLeanByWeight<false>(
    bool, const double*, const label_t*, const label_t*, double, int, data_size_t, score_t*, score_t*, score_t*);

}  // namespace cuda_multiclass_detail

}  // namespace Falcata

#endif  // USE_CUDA
