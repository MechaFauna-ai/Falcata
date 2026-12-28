/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_label_mask.hpp"

#include <Falcata/utils/label_mask.h>

#include <algorithm>

namespace Falcata {

__global__ void ZeroMissingLabelGradientsKernel(const uint32_t* __restrict__ mask,
                                                const size_t label_offset,
                                                const size_t count,
                                                const size_t first_word,
                                                const size_t num_words,
                                                score_t* __restrict__ gradients,
                                                score_t* __restrict__ hessians) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t w = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < num_words; w += stride) {
    uint32_t bits = mask[first_word + w];
    const size_t word_begin = (first_word + w) * kLabelMaskBits;
    while (bits != 0u) {
      const int bit = __ffs(static_cast<int>(bits)) - 1;
      bits &= bits - 1u;
      const size_t index = word_begin + static_cast<size_t>(bit);
      if (index >= label_offset && index < label_offset + count) {
        gradients[index - label_offset] = 0.0f;
        hessians[index - label_offset] = 0.0f;
      }
    }
  }
}

void LaunchZeroMissingLabelGradients(const uint32_t* mask, const size_t label_offset, const size_t count,
                                     score_t* gradients, score_t* hessians, cudaStream_t stream) {
  if (mask == nullptr || count == 0) {
    return;
  }
  constexpr size_t kBlockSize = 256;
  constexpr size_t kMaxBlocks = 1u << 20;
  const size_t first_word = label_offset / kLabelMaskBits;
  const size_t num_words = LabelMaskWords(label_offset + count) - first_word;
  const int num_blocks = static_cast<int>(std::min(kMaxBlocks, (num_words + kBlockSize - 1) / kBlockSize));
  ZeroMissingLabelGradientsKernel<<<num_blocks, static_cast<int>(kBlockSize), 0, stream>>>(
      mask, label_offset, count, first_word, num_words, gradients, hessians);
}

}  // namespace Falcata

#endif  // USE_CUDA
