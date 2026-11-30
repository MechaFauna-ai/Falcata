/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_histogram_constructor_kernels.cuh"

namespace Falcata {

template void CUDAHistogramConstructor::LaunchConstructHistogramBatchedQuantInner0<DP_SHARED_HIST_SIZE, uint8_t>(const CUDAHybridPairDescriptor*, const int, const data_size_t, const data_size_t*);
template void CUDAHistogramConstructor::LaunchConstructHistogramBatchedQuantInner0<SP_SHARED_HIST_SIZE, uint8_t>(const CUDAHybridPairDescriptor*, const int, const data_size_t, const data_size_t*);

template bool TryEnsureQuantDenseDynSharedMemoryForBin<uint8_t>(size_t);

}  // namespace Falcata

#endif  // USE_CUDA
