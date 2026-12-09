/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
// Batched per-level quantized split finder (default fast path: no L1 or path smoothing).
#ifdef USE_CUDA

#include "cuda_best_split_finder_level.cuh"

namespace Falcata {

template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelKernelInner<false>(
  dim3, const int*, const int*, const CUDAHybridPairDescriptor*, const score_t*, const score_t*, bool);

}  // namespace Falcata

#endif  // USE_CUDA
