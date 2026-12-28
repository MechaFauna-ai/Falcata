/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_METAL_METAL_VECTOR_PREDICTOR_HPP_
#define FALCATA_SRC_BOOSTING_METAL_METAL_VECTOR_PREDICTOR_HPP_

#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <cstdint>
#include <memory>

#include "metal_predictor.hpp"

namespace Falcata {
class GBDT;

#ifdef USE_METAL

/*!
 * \brief Apple Silicon Metal GPU predictor for vector-leaf models (leaf_value_dim > 1).
 *
 * Supports C_API_PREDICT_NORMAL, C_API_PREDICT_RAW_SCORE, and C_API_PREDICT_LEAF_INDEX
 * for float32 and float64 dense row-major inputs, in both fast double-double mode and
 * bit-exact IEEE-754 binary64 deterministic mode (f64_add_bits in exact tree order).
 */
class MetalVectorPredictor {
 public:
  explicit MetalVectorPredictor(const GBDT* gbdt);
  ~MetalVectorPredictor();

  static bool IsAvailable();
  static bool ValidateAllPipelines();

  bool CanPredict(int predict_type, int num_iteration) const;

  void Predict(const void* data, int data_type, int32_t nrow, int32_t ncol,
               int predict_type, int start_iteration, int num_iteration,
               bool deterministic, double* out_result,
               MetalPredictStats* out_stats = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#endif  // USE_METAL

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_METAL_METAL_VECTOR_PREDICTOR_HPP_
