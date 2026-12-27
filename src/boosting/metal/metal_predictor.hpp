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
struct MetalEarlyStopConfig {
  int mode = 0;  // 0 = none, 1 = binary, 2 = multiclass
  int round_period = 0;
  double margin_threshold = 0.0;
};

class MetalPredictor {
 public:
  explicit MetalPredictor(const GBDT* gbdt);
  ~MetalPredictor();

  static bool IsAvailable();
  static bool ValidateAllPipelines();

  void Predict(const void* data, int data_type, int32_t nrow, int32_t ncol,
               int is_row_major, int predict_type, int start_iteration, int num_iteration,
               bool deterministic, const MetalEarlyStopConfig& early_stop,
               double* out_result);

  bool CanPredict(int predict_type, int num_iteration) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif  // USE_METAL

}  // namespace Falcata
#endif
