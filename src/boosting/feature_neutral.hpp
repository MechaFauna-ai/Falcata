/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_BOOSTING_FEATURE_NEUTRAL_HPP_
#define FALCATA_SRC_BOOSTING_FEATURE_NEUTRAL_HPP_

#include <Falcata/config.h>
#include <Falcata/dataset.h>

#ifdef USE_CUDA
#include <Falcata/cuda/cuda_utils.hu>
#endif  // USE_CUDA

#include <algorithm>
#include <cstdint>
#include <vector>

namespace Falcata {

/*!
 * \brief In-training feature-neutral boosting regularizer (global or per-era).
 *
 * Adds a quadratic linear-feature-exposure penalty directly to the boosting objective:
 *   Omega_fn(s) = (lambda / (2 * gamma)) * W * sum_{j=1}^{P_fn} c_j(s)^2
 * where x_hat_j are standardized numerical features (zero weighted mean, unit weighted
 * variance, NaNs imputed to 0), c_j(s) = (1/W) * sum_i w_i * (s_i - s_bar) * x_hat_{ji}
 * is the weighted linear exposure of predictions s to feature j, and gamma >= lambda_max(G)
 * is the spectral upper bound of the feature correlation matrix G = (1/W) X_hat D_w X_hat^T.
 *
 * Because the exposure operator satisfies 0 <= T <= I for every feature count and collinearity
 * structure, adding:
 *   g_i += (lambda / gamma) * w_i * sum_j c_j(s) * x_hat_{ji}
 *   h_i += lambda * w_i
 * is an unconditionally stable quadratic majorizer that shrinks linear feature exposure by
 * 1 / (1 + lambda) while leaving nonlinear and interaction signal orthogonal to linear
 * features untouched. In per-era mode (feature_neutral_per_era=true), standardization,
 * spectral normalization, and exposure projection are performed independently within each era.
 */
class FeatureNeutralizer {
 public:
  static constexpr int kBlockSize = 256;
  static constexpr int kChunkElems = 1024;

  FeatureNeutralizer() = default;
  ~FeatureNeutralizer() = default;

  void Init(const Dataset* train_data, const Config& config, bool use_cuda);

  void ApplyCPU(const double* scores, score_t* gradients, score_t* hessians) const;

#ifdef USE_CUDA
  void ApplyCUDA(const double* scores, score_t* gradients, score_t* hessians) const;
#endif  // USE_CUDA

  bool active() const { return active_; }
  bool per_era() const { return per_era_; }
  double lambda() const { return lambda_; }
  double hess_lambda() const { return hess_lambda_; }
  int max_features() const { return max_features_; }
  int32_t num_selected_features() const { return num_features_; }
  bool cuda_ready() const { return cuda_ready_; }

  void SetLambda(double lambda, double learning_rate) {
    lambda_ = lambda;
    const double c = std::min<double>(1.0, 1.5 * std::max<double>(0.01, learning_rate));
    hess_lambda_ = c * lambda_;
  }

 private:
#ifdef USE_CUDA
  void UploadToCUDA(const Dataset* train_data);
#endif  // USE_CUDA

  bool active_ = false;
  bool per_era_ = false;
  bool cuda_ready_ = false;
  double lambda_ = 0.0;
  double hess_lambda_ = 0.0;
  int max_features_ = 0;

  data_size_t num_data_ = 0;
  int32_t num_features_ = 0;
  const label_t* weights_ = nullptr;
  double total_weight_ = 0.0;
  double global_gamma_ = 1.0;

  // Feature-major standardized matrix [num_features_, num_data_]:
  // - global mode: indexed as x_hat_[j * num_data_ + row]
  // - per-era mode: indexed as x_hat_[j * num_data_ + pos] where row = era_rows_[pos]
  std::vector<float> x_hat_;

  // Per-era structures (populated only when per_era_ == true)
  int32_t num_eras_ = 0;
  std::vector<data_size_t> era_offsets_;
  std::vector<data_size_t> era_rows_;
  std::vector<int32_t> pos_era_;
  std::vector<double> era_wsum_;
  std::vector<double> era_gamma_;
  std::vector<uint8_t> era_valid_;

  // Host block schedule for deterministic GPU reductions
  int32_t num_global_chunks_ = 0;
  std::vector<data_size_t> block_starts_;
  std::vector<data_size_t> block_ends_;
  std::vector<int32_t> block_era_;
  std::vector<int32_t> era_block_offsets_;
  int32_t total_era_blocks_ = 0;

#ifdef USE_CUDA
  const label_t* cuda_weights_ = nullptr;
  CUDAVector<float> cuda_x_hat_;
  CUDAVector<data_size_t> cuda_era_rows_;
  CUDAVector<int32_t> cuda_pos_era_;
  CUDAVector<double> cuda_era_wsum_;
  CUDAVector<double> cuda_era_gamma_;
  CUDAVector<uint8_t> cuda_era_valid_;
  CUDAVector<data_size_t> cuda_block_starts_;
  CUDAVector<data_size_t> cuda_block_ends_;
  CUDAVector<int32_t> cuda_block_era_;
  CUDAVector<int32_t> cuda_era_block_offsets_;

  mutable CUDAVector<double> cuda_mean_partials_;  // [num_global_chunks_ or total_era_blocks_]
  mutable CUDAVector<double> cuda_smean_;          // [1 or num_eras_]
  mutable CUDAVector<double> cuda_dot_partials_;   // [num_features_ * (num_global_chunks_ or total_era_blocks_)]
  mutable CUDAVector<double> cuda_alpha_;          // [num_features_ or num_eras_ * num_features_]
#endif  // USE_CUDA
};

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_FEATURE_NEUTRAL_HPP_
