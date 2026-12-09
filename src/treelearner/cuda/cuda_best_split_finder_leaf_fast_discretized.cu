/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
// Per-leaf quantized (discretized) split finder (default fast path: no extra_trees, L1, or path smoothing).
#ifdef USE_CUDA

#include "cuda_best_split_finder_kernels.cuh"

namespace Falcata {

template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLeafKernelInner<false>(
  LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);

}  // namespace Falcata

#endif  // USE_CUDA
