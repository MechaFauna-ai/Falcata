/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
// FP64 (GAIN_T=double) warp-level quantized split finder kernels and launcher.
#ifdef USE_CUDA
#if !defined(__HIP_PLATFORM_AMD__)

#include "cuda_best_split_finder_warp.cuh"

namespace Falcata {

template int CUDABestSplitFinder::WarpFindWideBlocksPerSM<double>() const;
template void CUDABestSplitFinder::LaunchFindBestSplitsDiscretizedForLevelWarpKernelInner<double>(
  unsigned int, bool, int, int, int, const int*, const CUDAHybridPairDescriptor*, int,
  const score_t*, const score_t*, bool, bool);

}  // namespace Falcata

#endif  // !defined(__HIP_PLATFORM_AMD__)
#endif  // USE_CUDA
