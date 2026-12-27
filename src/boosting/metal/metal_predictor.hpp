/*!
 * Copyright (c) 2026 Falcata contributors. Licensed under the MIT License.
 * See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_METAL_METAL_PREDICTOR_HPP_
#define FALCATA_SRC_BOOSTING_METAL_METAL_PREDICTOR_HPP_

#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <cstdint>
#include <memory>

namespace Falcata {
class GBDT;

#ifdef USE_METAL
class MetalPredictor {
 public:
  explicit MetalPredictor(const GBDT* gbdt);
  ~MetalPredictor();

  static bool IsAvailable();

  void Predict(const void* data, int data_type, int32_t nrow, int32_t ncol,
               int predict_type, int start_iteration, int num_iteration,
               bool deterministic, double* out_result);

  bool CanPredict(int predict_type, int num_iteration) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif  // USE_METAL

}  // namespace Falcata
#endif
