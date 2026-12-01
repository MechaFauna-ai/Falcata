/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor_pairwise.cuh"

#ifdef USE_CUDA

namespace Falcata {

namespace cuda_predictor_detail {

template void LaunchPredictPairwiseByCat<float, float, false>(const DeviceForestView<float>&, const DeviceRows<float>&,
                                                              int, int, int, const PairwisePlan&, double*, double*,
                                                              cudaStream_t);

}  // namespace cuda_predictor_detail

}  // namespace Falcata

#endif  // USE_CUDA
