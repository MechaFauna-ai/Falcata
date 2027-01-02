/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Per-kernel GPU times for FALCATA_METAL_KERNEL_PROFILE=1 (Objective-C++ only). Apple GPUs sample
 * timestamps only at encoder boundaries, so profiling gives every dispatch its own encoder. That adds
 * overhead and turns off concurrent dispatch: use the numbers to compare kernels, not as fit times.
 */
#ifndef FALCATA_SRC_METAL_METAL_KERNEL_PROFILE_HPP_
#define FALCATA_SRC_METAL_METAL_KERNEL_PROFILE_HPP_

#ifdef USE_METAL

#import <Metal/Metal.h>

namespace Falcata {
namespace metal {

/*! \brief Whether FALCATA_METAL_KERNEL_PROFILE=1 is set. */
bool KernelProfileEnabled();

/*! \brief Remember the kernel name of a pipeline state, for the report. */
void KernelProfileName(id<MTLComputePipelineState> pso, const char* name);

/*! \brief A compute encoder for cb: a plain one, or a timing proxy when profiling. */
id<MTLComputeCommandEncoder> NewComputeEncoder(id<MTLCommandBuffer> cb, MTLDispatchType type);

}  // namespace metal
}  // namespace Falcata

#endif  // USE_METAL
#endif  // FALCATA_SRC_METAL_METAL_KERNEL_PROFILE_HPP_
