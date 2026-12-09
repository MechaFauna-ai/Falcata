/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
// Per-leaf non-quantized FP64 split finder (special/regularized path: extra_trees, L1, and/or path smoothing).
// Also owns the FP64-only thread-per-task and global-memory fallback kernels for regularized configs.
#ifdef USE_CUDA

#include "cuda_best_split_finder_kernels.cuh"

namespace Falcata {

template void CUDABestSplitFinder::LaunchFindBestSplitsForLeafKernelInner<true, double>(
  LaunchFindBestSplitsForLeafKernel_PARAMS);

}  // namespace Falcata

#endif  // USE_CUDA
