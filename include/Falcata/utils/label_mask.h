/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_LABEL_MASK_H_
#define FALCATA_INCLUDE_FALCATA_UTILS_LABEL_MASK_H_

#include <Falcata/meta.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define FALCATA_LABEL_MASK_HD __host__ __device__
#else
#define FALCATA_LABEL_MASK_HD
#endif

namespace Falcata {

/*! \brief Bits per word of the missing-label bitmask (Metadata::label_missing) */
constexpr size_t kLabelMaskBits = 32;

/*! \brief Words of a missing-label bitmask over ``num_labels`` column-major labels */
FALCATA_LABEL_MASK_HD inline size_t LabelMaskWords(size_t num_labels) {
  return (num_labels + kLabelMaskBits - 1) / kLabelMaskBits;
}

/*! \brief True if label ``index`` (column-major [target * num_data + row]) was given as NaN; false for a null mask */
FALCATA_LABEL_MASK_HD inline bool IsLabelMissing(const uint32_t* mask, size_t index) {
  return mask != nullptr && ((mask[index / kLabelMaskBits] >> (index % kLabelMaskBits)) & 1u) != 0u;
}

/*!
 * \brief Zero the gradient and the Hessian of every missing label among labels [label_offset, label_offset + count);
 *        gradients[0] and hessians[0] belong to label ``label_offset``. A null mask is a no-op.
 */
inline void ZeroMissingLabelGradients(const uint32_t* mask, size_t label_offset, size_t count,
                                      score_t* gradients, score_t* hessians) {
  if (mask == nullptr || count == 0) {
    return;
  }
  const int64_t first_word = static_cast<int64_t>(label_offset / kLabelMaskBits);
  const int64_t end_word = static_cast<int64_t>(LabelMaskWords(label_offset + count));
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (count >= 4096)
  for (int64_t word = first_word; word < end_word; ++word) {
    if (mask[word] == 0u) {
      continue;
    }
    const size_t word_begin = static_cast<size_t>(word) * kLabelMaskBits;
    const size_t begin = std::max(word_begin, label_offset);
    const size_t end = std::min(word_begin + kLabelMaskBits, label_offset + count);
    for (size_t index = begin; index < end; ++index) {
      if (((mask[word] >> (index - word_begin)) & 1u) != 0u) {
        gradients[index - label_offset] = 0.0f;
        hessians[index - label_offset] = 0.0f;
      }
    }
  }
}

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_LABEL_MASK_H_
