/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_METAL_SPECIALIZED_DEVICE_HPP_
#define FALCATA_SRC_METAL_SPECIALIZED_DEVICE_HPP_

#include <Falcata/utils/log.h>

#include <cstdint>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <Falcata/cuda/cuda_driver_shim.hpp>
#endif

#ifdef USE_METAL
#include "metal_context.hpp"
#endif

namespace Falcata {

/*!
 * \brief Unified execution backend encoding for specialized estimators.
 *
 * Preserves 100% C ABI compatibility with existing ``use_cuda`` integer parameters:
 * - 0: CPU
 * - 1: CUDA
 * - 2: Metal (Apple Silicon)
 * - 3: Auto (resolved in C++ core: CUDA -> Metal -> CPU)
 */
enum class SpecializedDevice : int32_t {
  kCPU = 0,
  kCUDA = 1,
  kMetal = 2,
  kAuto = 3,
};

inline SpecializedDevice ResolveSpecializedDevice(int32_t raw_mode, const char* context) {
  switch (raw_mode) {
    case 0:
      return SpecializedDevice::kCPU;
    case 1:
#ifdef USE_CUDA
      return SpecializedDevice::kCUDA;
#else
      Log::Fatal("%s: CUDA device requested, but Falcata was built without USE_CUDA.", context);
      return SpecializedDevice::kCPU;
#endif
    case 2:
#ifdef USE_METAL
      if (!metal::HasMetalDevice()) {
        Log::Fatal("%s: Metal device requested, but no Apple Silicon Metal GPU device is available.", context);
      }
      return SpecializedDevice::kMetal;
#else
      Log::Fatal("%s: Metal device requested, but Falcata was built without USE_METAL.", context);
      return SpecializedDevice::kCPU;
#endif
    case 3: {
#ifdef USE_CUDA
      if (CudaDriverShim::MissingDriverMessage() == nullptr) {
        int count = 0;
        if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
          return SpecializedDevice::kCUDA;
        }
        (void)cudaGetLastError();
      }
#endif
#ifdef USE_METAL
      if (metal::HasMetalDevice()) {
        return SpecializedDevice::kMetal;
      }
#endif
      return SpecializedDevice::kCPU;
    }
    default:
      Log::Fatal("%s: invalid device mode %d (expected 0=cpu, 1=cuda, 2=metal, 3=auto).",
                 context, raw_mode);
      return SpecializedDevice::kCPU;
  }
}

}  // namespace Falcata

#endif  // FALCATA_SRC_METAL_SPECIALIZED_DEVICE_HPP_
