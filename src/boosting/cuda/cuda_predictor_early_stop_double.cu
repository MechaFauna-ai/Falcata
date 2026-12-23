/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor_early_stop.cuh"

#ifdef USE_CUDA

namespace Falcata {

namespace cuda_predictor_detail {

template void LaunchPredictEarlyStopByCat<double, double, false>(const DeviceForestView<double>&,
                                                                 const DeviceRows<double>&, int, int, int,
                                                                 const EarlyStopPlan&, const EarlyStopConfig&,
                                                                 const ScalarOutputConversion&, double*, cudaStream_t);

}  // namespace cuda_predictor_detail

}  // namespace Falcata

#endif  // USE_CUDA
