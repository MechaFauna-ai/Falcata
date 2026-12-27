/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_SUBBYTE_HIST_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_SUBBYTE_HIST_HPP_

#ifdef USE_CUDA

#include <Falcata/meta.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "cuda_leaf_splits.hpp"

namespace Falcata {

struct CUDAHybridPairDescriptor;

struct SubByteHistLaunchArgs {
  const uint8_t* const* col_ptrs;
  const uint8_t* col_bit_types;
  const uint32_t* col_hist_offsets;
  const uint32_t* col_num_bins;
  const int8_t* col_used_bytree;  // optional (nullptr => all used)
  int num_columns;
  data_size_t num_data;
  data_size_t min_data_in_leaf;
  double min_sum_hessian_in_leaf;
  bool use_quantized_grad;
  bool hist_fp32;
  bool nq_fixed;
  const score_t* cuda_gradients;
  const score_t* cuda_hessians;
  const int32_t* cuda_quant_gh;
  const longlong2* cuda_nq_fixed_gh;
  const int* cuda_nq_scale;
  cudaStream_t stream;
};

void LaunchSubByteConstructLeaf(
    const SubByteHistLaunchArgs& args,
    const CUDALeafSplitsStruct* leaf_splits,
    data_size_t num_data_in_leaf,
    uint8_t num_bits_in_hist);

void LaunchSubByteConstructBatched(
    const SubByteHistLaunchArgs& args,
    const CUDAHybridPairDescriptor* pair_descs,
    int num_pairs,
    data_size_t max_num_data_in_smaller_leaf);

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_SUBBYTE_HIST_HPP_
