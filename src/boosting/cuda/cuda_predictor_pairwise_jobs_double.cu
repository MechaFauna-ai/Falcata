/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#include "cuda_predictor_pairwise.cuh"

#ifdef USE_CUDA

namespace Falcata {

template void LaunchPredictPairwiseJobs<double>(const PairwiseJob<double>*, int, const PairwiseJob<double>*, bool, bool,
                                                bool, size_t, cudaStream_t);

}  // namespace Falcata

#endif  // USE_CUDA
