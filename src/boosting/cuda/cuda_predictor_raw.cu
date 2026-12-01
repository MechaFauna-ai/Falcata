/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor_raw.cuh"

#ifdef USE_CUDA

namespace Falcata {

template void LaunchPredictRawKernel<float, float>(const DeviceForestView<float>&, const DeviceRows<float>&, int, int,
                                                   int, int, bool, const PredictPlan&, double*, cudaStream_t);
template void LaunchPredictRawKernel<double, double>(const DeviceForestView<double>&, const DeviceRows<double>&, int,
                                                     int, int, int, bool, const PredictPlan&, double*, cudaStream_t);

}  // namespace Falcata

#endif  // USE_CUDA
