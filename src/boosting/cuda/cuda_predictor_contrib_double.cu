/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor_contrib.cuh"

#ifdef USE_CUDA

namespace Falcata {

template void LaunchPredictContribKernel<double, double>(const DeviceForestView<double>&, const DeviceRows<double>&,
                                                         int, int, int, int, const ContribPlan&, double, double*,
                                                         void*, cudaStream_t);

template void LaunchPredictInteractionsKernel<double, double>(const DeviceForestView<double>&,
                                                              const DeviceRows<double>&, int, int, int, int,
                                                              const ContribPlan&, double, double*, void*, cudaStream_t);

}  // namespace Falcata

#endif  // USE_CUDA
