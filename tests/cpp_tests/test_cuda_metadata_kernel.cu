/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "test_cuda_metadata_kernel.h"

namespace {

__global__ void ReadWeights(const Falcata::label_t* weights, Falcata::label_t* output) {
  output[threadIdx.x] = weights[threadIdx.x];
}

}  // namespace

namespace FalcataTest {

void LaunchReadWeights(const Falcata::label_t* weights, Falcata::label_t* output, cudaStream_t stream) {
  ReadWeights<<<1, 4, 0, stream>>>(weights, output);
}

}  // namespace FalcataTest
