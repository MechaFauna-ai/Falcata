/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_QUANTIZED_RARE_CLASS_HPP_
#define FALCATA_SRC_TREELEARNER_QUANTIZED_RARE_CLASS_HPP_

#include <Falcata/config.h>
#include <Falcata/dataset.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace Falcata {

// Rare-class fixedpoint override:
// On two-class binary data where the rarer class accounts for at most 10% of
// training rows with weight > 0 (full training set, not per bag), the default
// gap-gated outlier-robust scale clips the rare class's gradients and produces
// models worse than predicting the base rate. When active, fixedpoint training
// uses robust_scale=off, quant_bins=256 (still capped by CUDA's int32
// histogram ceiling for large datasets), and quant_train_renew_leaf=true.
//
// Any explicit user setting for robust_scale, quant_bins, or
// quant_train_renew_leaf always wins independently.
//
// Known limits:
// - Rows with differing weights within a class are not covered by row counts.
// - Very unequal class weights with similar row counts can still produce an
//   empty model (tracked separately).
constexpr int kRareClassQuantBins = 256;
constexpr int64_t kRareClassShareDenom = 10;  // minority * 10 <= total (<= 10%)

inline void CountBinaryClassRowsWithPositiveWeight(const Metadata& meta,
                                                   data_size_t num_data,
                                                   int64_t* out_pos,
                                                   int64_t* out_total,
                                                   const uint8_t* row_mult = nullptr,
                                                   data_size_t row_mult_len = 0) {
  *out_pos = 0;
  *out_total = 0;
  if (num_data <= 0) {
    return;
  }
  const label_t* labels = meta.label();
  if (labels == nullptr) {
    return;
  }
  const label_t* weights = meta.weights();
  const bool use_mult = (row_mult != nullptr && row_mult_len >= num_data);
  int64_t pos = 0;
  int64_t total = 0;
  if (weights != nullptr || use_mult) {
    for (data_size_t i = 0; i < num_data; ++i) {
      if (use_mult && row_mult[i] == 0) {
        continue;
      }
      if (weights != nullptr && !(weights[i] > 0)) {
        continue;
      }
      ++total;
      if (labels[i] > 0) {
        ++pos;
      }
    }
  } else {
    total = static_cast<int64_t>(num_data);
    for (data_size_t i = 0; i < num_data; ++i) {
      if (labels[i] > 0) {
        ++pos;
      }
    }
  }
  *out_pos = pos;
  *out_total = total;
}

inline bool IsRareBinaryClassFromCounts(int64_t pos, int64_t total) {
  if (total <= 0) {
    return false;
  }
  const int64_t minority = std::min(pos, total - pos);
  return minority > 0 && minority * kRareClassShareDenom <= total;
}

inline bool IsRareBinaryLabels(const Metadata& meta,
                               data_size_t num_data,
                               const uint8_t* row_mult = nullptr,
                               data_size_t row_mult_len = 0) {
  int64_t pos = 0;
  int64_t total = 0;
  CountBinaryClassRowsWithPositiveWeight(meta, num_data, &pos, &total, row_mult, row_mult_len);
  return IsRareBinaryClassFromCounts(pos, total);
}

inline bool IsRareBinaryLabels(const Dataset* train_data,
                               data_size_t num_data,
                               const uint8_t* row_mult = nullptr,
                               data_size_t row_mult_len = 0) {
  if (train_data == nullptr) {
    return false;
  }
  return IsRareBinaryLabels(train_data->metadata(), num_data, row_mult, row_mult_len);
}

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_QUANTIZED_RARE_CLASS_HPP_
