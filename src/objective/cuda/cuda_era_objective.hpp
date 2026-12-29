/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_ERA_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_ERA_OBJECTIVE_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_objective_function.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../era_objective.hpp"

namespace Falcata {

class CUDAEraObjective : public CUDAObjectiveInterface<EraObjective> {
 public:
  static constexpr int kStatsBlockSize = 256;
  static constexpr int kCombineBlockSize = 256;
  static constexpr int kGradBlockSize = 256;

  explicit CUDAEraObjective(const Config& config, Mode mode);
  explicit CUDAEraObjective(const std::vector<std::string>& strs, Mode mode);
  ~CUDAEraObjective() override;

  void Init(const Metadata& metadata, data_size_t num_data) override;

  void ZeroMissingLabelNoise(score_t* gradients) const override;

  void InitGlobalEras(const Metadata& global_metadata,
                      data_size_t global_num_data,
                      const Metadata& local_metadata,
                      data_size_t local_start,
                      data_size_t local_num_data);

 private:
  /*! \brief Build the shared per-era block schedule and upload packed per-target statistics to the device */
  void UploadPackedTargets(const Metadata& metadata);

  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const override;

  const data_size_t* cuda_eras_ = nullptr;
  CUDAVector<label_t> cuda_packed_weights_;
  bool use_per_target_weights_ = false;
  CUDAVector<data_size_t> cuda_era_rows_;
  CUDAVector<data_size_t> cuda_block_starts_;
  CUDAVector<data_size_t> cuda_block_ends_;
  CUDAVector<int32_t> cuda_block_era_;
  CUDAVector<int32_t> cuda_era_block_offsets_;
  CUDAVector<double> cuda_y_hat_;                // [num_target_ * num_data_]
  CUDAVector<uint8_t> cuda_era_valid_;           // [num_target_ * num_eras_]
  CUDAVector<data_size_t> cuda_era_ref_row_;     // [num_target_ * num_eras_]
  CUDAVector<double> cuda_era_wsum_;             // [num_target_ * num_eras_]
  CUDAVector<int32_t> cuda_num_valid_eras_;      // [num_target_]
  CUDAVector<double> cuda_total_valid_weight_;   // [num_target_]
  CUDAVector<uint8_t> cuda_can_train_;           // [num_target_]
  int32_t total_stats_blocks_ = 0;

  mutable CUDAVector<double> cuda_block_partials_;  // [num_target_ * max(1, total_stats_blocks_) * 2]
  mutable CUDAVector<double> cuda_era_smean_;       // [num_target_ * max(1, num_eras_)]
  mutable CUDAVector<double> cuda_era_vc_;          // [num_target_ * max(1, num_eras_) * 2]
  mutable CUDAVector<double> cuda_era_params_;      // [num_target_ * max(1, num_eras_) * 4]
  bool use_global_eras_ = false;
};

class CUDAEraCorrObjective : public CUDAEraObjective {
 public:
  explicit CUDAEraCorrObjective(const Config& config) : CUDAEraObjective(config, Mode::kEraCorr) {}
  explicit CUDAEraCorrObjective(const std::vector<std::string>& strs) : CUDAEraObjective(strs, Mode::kEraCorr) {}
};

class CUDAEraSharpeObjective : public CUDAEraObjective {
 public:
  explicit CUDAEraSharpeObjective(const Config& config) : CUDAEraObjective(config, Mode::kEraSharpe) {}
  explicit CUDAEraSharpeObjective(const std::vector<std::string>& strs) : CUDAEraObjective(strs, Mode::kEraSharpe) {}
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_ERA_OBJECTIVE_HPP_
