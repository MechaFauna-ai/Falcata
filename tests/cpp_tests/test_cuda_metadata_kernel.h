/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_TESTS_CPP_TESTS_TEST_CUDA_METADATA_KERNEL_H_
#define FALCATA_TESTS_CPP_TESTS_TEST_CUDA_METADATA_KERNEL_H_

#ifndef USE_ROCM
#include <cuda_runtime.h>
#endif
#include <Falcata/cuda/cuda_rocm_interop.h>
#include <Falcata/meta.h>

namespace FalcataTest {

void LaunchReadWeights(const Falcata::label_t* weights, Falcata::label_t* output, cudaStream_t stream);

}  // namespace FalcataTest

#endif  // FALCATA_TESTS_CPP_TESTS_TEST_CUDA_METADATA_KERNEL_H_
