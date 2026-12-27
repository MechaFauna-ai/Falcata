/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Lossless Entropy Encoding of Tree Ensembles (Painsky & Rosset, IEEE TPAMI 2019):
 * Bit-for-bit lossless compression using depth-conditioned topology arithmetic coding,
 * depth-conditioned feature arithmetic coding, path-interval-narrowed threshold coding,
 * and IEEE-754 exponent/dictionary leaf entropy coding.
 */
#ifndef FALCATA_SRC_COMPRESSOR_LOSSLESS_ENCODING_HPP_
#define FALCATA_SRC_COMPRESSOR_LOSSLESS_ENCODING_HPP_

#include <cstdint>
#include <memory>
#include <string>

namespace Falcata {

class GBDT;

namespace Compressor {

struct LosslessEncodingConfig {
  bool use_interval_narrowing = true;  // Painsky & Rosset path-constrained threshold interval coding
  bool use_depth_conditioning = true;  // Condition topology & feature distributions on depth
};

struct LosslessEncodingStats {
  int original_num_trees = 0;
  int original_num_nodes = 0;
  int original_num_leaves = 0;
  int original_max_depth = 0;
  int64_t meta_bytes = 0;
  int64_t topology_bytes = 0;
  int64_t feature_bytes = 0;
  int64_t decision_bytes = 0;
  int64_t threshold_dict_bytes = 0;
  int64_t threshold_idx_bytes = 0;
  int64_t leaf_bytes = 0;
  int64_t total_compressed_bytes = 0;
  int64_t unique_thresholds = 0;
  int64_t unique_leaves = 0;
  bool used_leaf_dict = false;
  double compress_time_s = 0.0;
};

/*!
 * \brief Compress a single-output axis-aligned GBDT losslessly into an entropy-coded byte stream.
 */
std::string CompressLosslessEncoding(
    const GBDT& gbdt,
    const LosslessEncodingConfig& config,
    LosslessEncodingStats* out_stats = nullptr);

/*!
 * \brief Losslessly decompress an entropy-coded byte stream back into a bit-identical GBDT.
 */
std::unique_ptr<GBDT> DecompressLosslessEncoding(
    const std::string& payload,
    double* out_decompress_time_s = nullptr);

}  // namespace Compressor
}  // namespace Falcata

#endif  // FALCATA_SRC_COMPRESSOR_LOSSLESS_ENCODING_HPP_
