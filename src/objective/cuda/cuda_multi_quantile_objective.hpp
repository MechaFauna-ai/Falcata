/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_MULTI_QUANTILE_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_MULTI_QUANTILE_OBJECTIVE_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_objective_function.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <string>
#include <vector>

#include "../multi_quantile_objective.hpp"

namespace Falcata {

/*! \brief GPU-native multi-quantile (pinball loss) objective supporting both scalar and vector-leaf trees. */
class CUDAMultiQuantileLoss : public CUDAObjectiveInterface<MultiQuantileLoss> {
 public:
  explicit CUDAMultiQuantileLoss(const Config& config);

  explicit CUDAMultiQuantileLoss(const std::vector<std::string>& strs);

  ~CUDAMultiQuantileLoss() override;

  void Init(const Metadata& metadata, data_size_t num_data) override;

  void RenewTreeOutputCUDAForClass(
      int class_id,
      const double* score,
      const data_size_t* data_indices_in_leaf,
      const data_size_t* num_data_in_leaf,
      const data_size_t* data_start_in_leaf,
      int num_leaves,
      double* leaf_value) const override;

  void RenewTreeOutputVectorCUDA(
      const double* score,
      const data_size_t* data_indices_in_leaf,
      const data_size_t* num_data_in_leaf,
      const data_size_t* data_start_in_leaf,
      int num_leaves,
      int leaf_value_dim,
      double* leaf_values_vec,
      double* leaf_value_scalar = nullptr) const override;

  void ZeroMissingLabelNoise(score_t* gradients) const override;

 protected:
  void LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const override;

  void LaunchRenewTreeOutputCUDAKernel(
      const double* score,
      const data_size_t* data_indices_in_leaf,
      const data_size_t* num_data_in_leaf,
      const data_size_t* data_start_in_leaf,
      const int num_leaves,
      double* leaf_value) const override;

 private:
  void LaunchRenewQuantileChannel(
      int class_id,
      const double* score_k,
      const data_size_t* data_indices_in_leaf,
      const data_size_t* num_data_in_leaf,
      const data_size_t* data_start_in_leaf,
      int num_leaves,
      int leaf_stride,
      int leaf_offset,
      double* leaf_out,
      double* leaf_scalar_out = nullptr) const;

  int num_gpu_ = 1;
  CUDAVector<double> cuda_alphas_;
  mutable CUDAVector<data_size_t> cuda_data_indices_buffer_;
  mutable CUDAVector<double> cuda_residual_buffer_;
  mutable CUDAVector<double> cuda_weights_prefix_sum_;
  mutable CUDAVector<label_t> cuda_weight_by_leaf_buffer_;
  bool deterministic_ = false;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_MULTI_QUANTILE_OBJECTIVE_HPP_
