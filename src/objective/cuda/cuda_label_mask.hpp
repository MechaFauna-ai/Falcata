/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_LABEL_MASK_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_LABEL_MASK_HPP_

#ifdef USE_CUDA

#include <Falcata/meta.h>
#include <Falcata/cuda/cuda_utils.hu>

#include <cstddef>
#include <cstdint>

namespace Falcata {

/*!
 * \brief Device version of ZeroMissingLabelGradients: zero the gradient and the Hessian of every missing label among
 *        labels [label_offset, label_offset + count). One thread per mask word, so fully labelled stretches cost one
 *        32-bit read per 32 labels. Asynchronous on ``stream``; a null mask is a no-op.
 */
void LaunchZeroMissingLabelGradients(const uint32_t* mask, size_t label_offset, size_t count,
                                     score_t* gradients, score_t* hessians, cudaStream_t stream);

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_LABEL_MASK_HPP_
