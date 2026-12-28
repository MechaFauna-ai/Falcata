/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_METAL_METAL_NEURAL_TABULAR_HPP_
#define FALCATA_SRC_IO_METAL_METAL_NEURAL_TABULAR_HPP_

#ifdef USE_METAL

#include <cstdint>
#include <vector>

#include "../neural_tabular.hpp"

namespace Falcata {

bool HasMetalNeuralTabularDevice();

bool FitNeuralTabularFoldMetal(const float* x_rg_tr,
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

bool PredictNeuralTabularFoldMetal(const NeuralTabularFoldModel& fold,
                                   const float* x_rg,
                                   const float* x_na,
                                   const int32_t* x_cat,
                                   int64_t n_rows,
                                   int32_t task,
                                   std::vector<double>* out_fold_pred);

}  // namespace Falcata

#endif  // USE_METAL

#endif  // FALCATA_SRC_IO_METAL_METAL_NEURAL_TABULAR_HPP_
