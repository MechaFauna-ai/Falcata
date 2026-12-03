/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_histogram_constructor_pair_joint_common.cuh"

#include <type_traits>

namespace Falcata {

PairJointKernelFn PairJointCode5WordKernel(const bool flat, const int epilogue_mode, const int code_bits) {
  auto select = [&](auto bits_tag) -> PairJointKernelFn {
    constexpr int BITS = decltype(bits_tag)::value;
    if (!flat) {
      return CUDAConstructDiscretizedHistogramPairJointCode5WordKernel<4, false, 0, BITS>;
    }
    if (epilogue_mode == 2) {
      return CUDAConstructDiscretizedHistogramPairJointCode5WordKernel<5, true, 2, BITS>;
    }
    if (epilogue_mode == 1) {
      return CUDAConstructDiscretizedHistogramPairJointCode5WordKernel<5, true, 1, BITS>;
    }
    return CUDAConstructDiscretizedHistogramPairJointCode5WordKernel<5, true, 0, BITS>;
  };
  if (code_bits == kCodeRadix) return select(std::integral_constant<int, kCodeRadix>{});
  if (code_bits == 6) return select(std::integral_constant<int, 6>{});
  return select(std::integral_constant<int, 5>{});
}

PairJointKernelFn PairJointCode5WordKernelDirect(const bool flat, const int epilogue_mode, const int code_bits) {
  auto select = [&](auto bits_tag) -> PairJointKernelFn {
    constexpr int BITS = decltype(bits_tag)::value;
    if (!flat) {
      return CUDAConstructDiscretizedHistogramPairJointCode5WordKernel<4, false, 0, BITS, false, true>;
    }
    if (epilogue_mode == 2) {
      return CUDAConstructDiscretizedHistogramPairJointCode5WordKernel<5, true, 2, BITS, false, true>;
    }
    if (epilogue_mode == 1) {
      return CUDAConstructDiscretizedHistogramPairJointCode5WordKernel<5, true, 1, BITS, false, true>;
    }
    return CUDAConstructDiscretizedHistogramPairJointCode5WordKernel<5, true, 0, BITS, false, true>;
  };
  if (code_bits == kCodeRadix) return select(std::integral_constant<int, kCodeRadix>{});
  if (code_bits == 6) return select(std::integral_constant<int, 6>{});
  return select(std::integral_constant<int, 5>{});
}

}  // namespace Falcata

#endif  // USE_CUDA
