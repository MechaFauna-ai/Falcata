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
  static constexpr int kGradBlockSize = 256;

  explicit CUDAEraObjective(const Config& config, Mode mode);
  explicit CUDAEraObjective(const std::vector<std::string>& strs, Mode mode);
  ~CUDAEraObjective() override;

  void InitTarget(const Metadata& metadata, data_size_t num_data, int target, bool require_valid) override;

  void ZeroMissingLabelNoise(score_t* gradients) const override;

  void InitGlobalEras(const Metadata& global_metadata,
                      data_size_t global_num_data,
                      const Metadata& local_metadata,
                      data_size_t local_start,
                      data_size_t local_num_data);

 protected:
  std::unique_ptr<EraObjective> NewTarget() const override;

 private:
  /*! \brief Build the per-era block schedule and copy the per-era statistics to the device */
  void UploadTarget();

  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const override;

  const data_size_t* cuda_eras_ = nullptr;
  CUDAVector<label_t> cuda_masked_weights_;
  CUDAVector<data_size_t> cuda_era_rows_;
  CUDAVector<data_size_t> cuda_block_starts_;
  CUDAVector<data_size_t> cuda_block_ends_;
  CUDAVector<int32_t> cuda_block_era_;
  std::vector<int32_t> era_block_offsets_;
  CUDAVector<double> cuda_y_hat_;
  CUDAVector<uint8_t> cuda_era_valid_;
  CUDAVector<data_size_t> cuda_era_ref_row_;
  int32_t total_stats_blocks_ = 0;

  mutable CUDAVector<double> cuda_block_partials_;  // [total_stats_blocks_ * 2]
  mutable CUDAVector<double> cuda_era_smean_;       // [num_eras_]
  mutable CUDAVector<double> cuda_era_vc_;          // [num_eras_ * 2] for multi-GPU NCCL reduction
  mutable CUDAVector<double> cuda_era_params_;      // [num_eras_ * 4]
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
