/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_CUDA_CUDA_OOB_LOSS_HPP_
#define FALCATA_SRC_BOOSTING_CUDA_CUDA_OOB_LOSS_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_utils.hu>

#include <vector>

#include "../oob_early_stopping.hpp"

namespace Falcata {

/*! \brief oob_early_stopping_window on CUDA: the loss of the left-out rows before and after an iteration. Both sums
 *  stay on the device until Read, which copies one number per target and measurement, and the total weights. The sums
 *  have a fixed order, so they are the same in every run. */
class CUDAOOBLoss {
 public:
  /*! \brief Launches the measurement on the default stream (after = false: before the trees) */
  void Launch(const OOBLossInputs& in, bool after);

  /*! \brief Waits for both measurements; per target, in the order of in.targets */
  void Read(std::vector<double>* before, std::vector<double>* after, std::vector<double>* weight_sums);

 private:
  size_t num_targets_ = 0;
  data_size_t num_rows_ = 0;
  /*! \brief total weights summed: 0 if every row counts 1, one for all targets, or one per target (missing labels) */
  int num_weights_ = 0;
  std::vector<int> host_targets_;
  CUDAVector<int> cuda_targets_;
  /*! \brief [target * num_blocks + block], then num_weights_ planes with the weights */
  CUDAVector<double> cuda_block_sums_;
  /*! \brief losses before | losses after | weights */
  CUDAVector<double> cuda_sums_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_BOOSTING_CUDA_CUDA_OOB_LOSS_HPP_
