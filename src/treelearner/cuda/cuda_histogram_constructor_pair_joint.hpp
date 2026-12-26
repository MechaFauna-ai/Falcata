/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_TREELEARNER_CUDA_CUDA_HISTOGRAM_CONSTRUCTOR_PAIR_JOINT_HPP_
#define FALCATA_TREELEARNER_CUDA_CUDA_HISTOGRAM_CONSTRUCTOR_PAIR_JOINT_HPP_

#ifdef USE_CUDA

#include "cuda_histogram_constructor.hpp"
#include "cuda_device_levels.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace Falcata {

template <int MAX_PAIRS>
struct BlockPrefix {
  static constexpr int kMaxPairs = MAX_PAIRS;
  int num_pairs;
  int grid_y;
  uint16_t start[kMaxPairs + 1];
};

using PairJointBlockPrefix = BlockPrefix<1024>;

using DenseBlockPrefix = BlockPrefix<256>;

template <int MAX_PAIRS>
__device__ __forceinline__ void BlockPrefixLookup(const BlockPrefix<MAX_PAIRS>& block_prefix,
                                                  unsigned int* pair_index, int* block_y) {
  int lo = 0;
  int hi = block_prefix.num_pairs - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (static_cast<unsigned int>(block_prefix.start[mid]) <= blockIdx.y) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  *pair_index = static_cast<unsigned int>(lo);
  *block_y = static_cast<int>(blockIdx.y - block_prefix.start[lo]);
}

__host__ __device__ constexpr uint32_t Code5DummyCells(const int code_bits) {
  return code_bits == kCodeRadix ? 64u : 1u << code_bits;
}

struct PairJointLimits {
  bool ready = false;
  int max_threads = 0;
  int warps_by_regs = 0;
  int warps_per_sm = 0;
};

using PairJointKernelFn = void (*)(const CUDAHybridPairDescriptor*, const int32_t*, const uint8_t*, const uint32_t*,
                                   int, const uint32_t*, const int*, const int*, data_size_t, data_size_t, double, int,
                                   int, int, int, int, uint32_t, data_size_t, PairJointBlockPrefix,
                                   const PairJointMarginalDesc*, int, const CUDADeviceLevelState*,
                                   const CUDADeviceTreeGraphParams*);

struct PairJointCappedBuild {
  PairJointKernelFn gather;
  PairJointKernelFn direct;
  PairJointKernelFn gather_code5;
};

struct PairJointCappedDLBuild {
  PairJointKernelFn gather;
  PairJointKernelFn gather_code5;
};

struct PairJointCode5WordShape {
  int rows;
  int device_slots;
};

struct PairJointLaunchArgs {
  const CUDAHybridPairDescriptor* pair_descs;
  const int32_t* cuda_gradients_and_hessians;
  const uint8_t* data;
  const uint32_t* column_meta;
  int num_compact_columns;
  const uint32_t* column_hist_offsets_full;
  const int* feature_partition_column_index_offsets;
  const int* packed_partition_byte_offsets;
  data_size_t num_data;
  data_size_t min_data_in_leaf;
  double min_sum_hessian_in_leaf;
  int per_pair_min_grid_dim_y;
  int min_rows_per_thread;
  int saturation_floor_total;
  int num_grad_quant_bins;
  int whole_row_partitions;
  uint32_t whole_row_joint;
  data_size_t level_min_rows_per_thread;
  PairJointBlockPrefix block_prefix;
  const PairJointMarginalDesc* marginal_descs;
  int num_marginals;
  const CUDADeviceLevelState* dls;
  const CUDADeviceTreeGraphParams* graph_params = nullptr;
};

const PairJointLimits& PairJointDeviceLimits();
int PairJointMaxThreadsPerBlock();
int PairJointResidentWarps(int threads);
// Valid combinations: dl requires !all_rows, and all_rows requires !code5.
PairJointKernelFn PairJointBatchedKernel(bool all_rows, bool code5 = false, bool dl = false);
PairJointCappedBuild PairJointCapped();
PairJointCappedDLBuild PairJointCappedDL();
int PairJointCode5MaxThreads(PairJointKernelFn kernel);
PairJointKernelFn PairJointCode5WordKernel(bool flat, int epilogue_mode, int code_bits);
PairJointKernelFn PairJointCode5WordKernelDL(bool flat, int epilogue_mode, int code_bits);
// the ALL_ROWS (no row-index gather) word kernel, for a level whose one leaf holds every row
PairJointKernelFn PairJointCode5WordKernelDirect(bool flat, int epilogue_mode, int code_bits);
PairJointCode5WordShape PairJointCode5WordShapeFor(int row_words, size_t smem_bytes, int num_grad_quant_bins,
                                                   bool flat, bool tallest, int epilogue_mode, int code_bits,
                                                   bool all_rows = false, bool device_level = false);
data_size_t PairJointSlotRowsPerThread(const std::vector<data_size_t>& counts, int block_rows, int slots,
                                       data_size_t min_rows, data_size_t max_rows);
int PairJointCappedRows(int row_bytes, size_t smem_bytes, int default_y, int num_grad_quant_bins);
void LaunchPairJointKernel(PairJointKernelFn kernel, dim3 grid, dim3 block, size_t smem_bytes, cudaStream_t stream,
                           const PairJointLaunchArgs& args);

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_TREELEARNER_CUDA_CUDA_HISTOGRAM_CONSTRUCTOR_PAIR_JOINT_HPP_
