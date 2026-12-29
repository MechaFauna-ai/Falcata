/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_NCCL_QUANTILE_RENEW_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_NCCL_QUANTILE_RENEW_HPP_

#if defined(USE_CUDA) && defined(USE_NCCL)

#include <Falcata/meta.h>
#include <Falcata/cuda/cuda_utils.hu>

namespace Falcata {

/*! \brief Exact GPU-resident cross-rank leaf output renewal for quantile / L1 / MAPE /
 *  multi_quantile objectives under data-parallel NCCL.
 *
 *  Runs 8-pass 256-bin IEEE-754 order-preserving radix selection across all \p num_leaves
 *  simultaneously using NCCLAllReduce of O(num_leaves) histogram buffers (independent of N).
 *  Matches single-GPU PercentileDevice for both unweighted and weighted residuals.
 */
void NCCLRenewTreeOutputQuantileCUDA(
    ncclComm_t nccl_comm,
    const double* score,
    const label_t* label,
    const label_t* weight,
    bool skip_nonpositive_weights,
    bool zero_if_empty,
    const data_size_t* data_indices_in_leaf,
    const data_size_t* num_data_in_leaf,
    const data_size_t* data_start_in_leaf,
    int num_leaves,
    double alpha,
    double* leaf_out,
    int leaf_stride = 1,
    int leaf_offset = 0,
    double* leaf_scalar_out = nullptr,
    bool deterministic = false,
    bool preserve_zero_row_leaves = false,
    int nccl_rank = 0);

}  // namespace Falcata

#endif  // USE_CUDA && USE_NCCL
#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_NCCL_QUANTILE_RENEW_HPP_
