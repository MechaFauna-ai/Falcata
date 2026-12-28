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
#include <string>

namespace Falcata {
class GBDT;

#ifdef USE_METAL
struct MetalPredictStats {
  int64_t metal_rows = 0;
  int64_t cpu_rows = 0;
  std::string fallback_reason;
};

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
               double* out_result, MetalPredictStats* out_stats = nullptr);

  void PredictLeaf(const void* data, int data_type, int32_t nrow, int32_t ncol,
                   int is_row_major, int start_iteration, int num_iteration,
                   int32_t* out_result, MetalPredictStats* out_stats = nullptr);

  void PredictMTLBuffer(void* in_mtl_buffer, int64_t in_byte_offset, int data_type,
                        int32_t nrow, int32_t ncol, int is_row_major,
                        int predict_type, int start_iteration, int num_iteration,
                        bool deterministic, const MetalEarlyStopConfig& early_stop,
                        void* out_mtl_buffer, int64_t out_byte_offset, int out_data_type,
                        void* out_host_result, MetalPredictStats* out_stats = nullptr);

  bool CanPredict(int predict_type, int num_iteration) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif  // USE_METAL

}  // namespace Falcata
#endif
