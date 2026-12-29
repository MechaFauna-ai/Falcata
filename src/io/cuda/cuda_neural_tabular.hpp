/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_CUDA_CUDA_NEURAL_TABULAR_HPP_
#define FALCATA_SRC_IO_CUDA_CUDA_NEURAL_TABULAR_HPP_

#include <cstdint>
#include <vector>

#include "../neural_tabular.hpp"

namespace Falcata {

#ifdef USE_CUDA

/*!
 * \brief Return true if a CUDA driver and at least one CUDA-capable device are visible.
 */
bool HasCUDANeuralTabularDevice();

/*!
 * \brief Return nullptr if a CUDA device is usable, or a human-readable diagnostic reason otherwise.
 */
const char* CUDANeuralTabularUnavailableReason();

/*!
 * \brief Train one CV fold of NeuralTabularFoldModel on GPU using custom shared-memory tiled
 *        SGEMM + fused BatchEnsemble/PLR/RMSNorm/SiLU/AdamW CUDA kernels (zero cuBLAS dependency).
 *        Returns true on success, or false if no usable CUDA device is available (triggers CPU fallback).
 */
bool FitNeuralTabularFoldCUDA(const float* x_rg_tr,
                              const float* x_na_tr,
                              const int32_t* x_cat_tr,
                              const float* y_tr_scaled,
                              int64_t n_tr,
                              const float* x_rg_va,
                              const float* x_na_va,
                              const int32_t* x_cat_va,
                              const double* y_va_raw,
                              int64_t n_va,
                              int32_t task,
                              int32_t c_out,
                              const NeuralTabularTrainConfig& cfg,
                              uint64_t fold_seed,
                              NeuralTabularFoldModel* fold,
                              std::vector<double>* out_va_raw,
                              bool* out_time_limit_reached = nullptr);

/*!
 * \brief Run GPU batched forward pass for one fitted NeuralTabularFoldModel on preprocessed inputs.
 *        Writes [n_rows * c_out] raw predictions (regression values, binary probabilities, or multiclass probabilities).
 */
bool PredictNeuralTabularFoldCUDA(const NeuralTabularFoldModel& fold,
                                  const float* x_rg,
                                  const float* x_na,
                                  const int32_t* x_cat,
                                  int64_t n_rows,
                                  int32_t task,
                                  std::vector<double>* out_fold_pred);

#endif  // USE_CUDA

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_CUDA_CUDA_NEURAL_TABULAR_HPP_
