/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_RANGER_CUDA_CUDA_RANGER_DEVICE_OPS_HPP_
#define FALCATA_SRC_RANGER_CUDA_CUDA_RANGER_DEVICE_OPS_HPP_

#ifdef USE_CUDA

#include <Falcata/ranger_forest.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "cuda_ranger_buffer.hpp"

namespace Falcata {
namespace ranger_detail {

// Device-side per-tree row sampler producing bit-identical inbag counts and ascending active row lists
// to CPU SampleTreeRows, plus a compact tree-major 1-bit in-bag bitmask for GPU OOB and permutation importance.
class RangerRowSamplerCUDA {
 public:
  RangerRowSamplerCUDA() = default;

  void Init(const RangerFitInput& input, const RangerParams& params, int32_t num_trees);

  // Sample B trees [t0, t0 + B) directly on device:
  //   - d_inbag: [B, n_rows] uint16_t multiplicities
  //   - d_row_idx: [B, n_rows] int32_t compacted ascending active row indices in [0, root_len[b])
  //   - d_root_len: [B] int32_t active row counts on device
  //   - h_root_len: [B] int32_t active row counts on host
  //   - h_inbag_all_if_keep: optional [n_rows, total_trees] row-major host buffer (populated only when non-null)
  void SampleBatch(int32_t t0,
                   int32_t B,
                   uint16_t* d_inbag,
                   int32_t* d_row_idx,
                   int32_t* d_root_len,
                   std::vector<int32_t>* h_root_len,
                   uint16_t* h_inbag_all_if_keep,
                   int32_t total_trees_for_keep,
                   int32_t n_threads);

  // Compute Geurts fixed-point min_weight for a batch of B sampled trees directly on device.
  void ComputeGeurtsMinWeightBatch(int32_t B,
                                   const uint16_t* d_inbag,
                                   const int64_t* d_q_weight,
                                   int64_t unit,
                                   double min_weight_fraction,
                                   std::vector<int64_t>* h_min_weight);

  // Release per-batch sampling scratch buffers (retains d_inbag_bits_tm_ for OOB/perm).
  void ReleaseScratch();

  const uint32_t* inbag_bits_tm() const { return d_inbag_bits_tm_.ptr; }
  int32_t row_words() const { return row_words_; }

 private:
  struct PoolDev {
    int32_t m = 0;
    int32_t k_draw = 0;
    uint32_t stream_tag = 0u;
    bool uniform_w = true;
    bool skip = false;
    double total_w = 0.0;
    CudaBuf<int32_t> d_pool;
    CudaBuf<double> d_cdf;
    CudaBuf<double> d_pool_w;
  };

  int32_t n_rows_ = 0;
  int32_t num_trees_ = 0;
  int32_t row_words_ = 0;
  int32_t replace_ = 1;
  uint32_t seed_ = 42u;
  std::vector<PoolDev> pools_;

  // Persistent tree-major 1-bit in-bag bitmask: [num_trees, row_words] uint32_t.
  CudaBuf<uint32_t> d_inbag_bits_tm_;

  // Reusable per-batch scratch buffers.
  CudaBuf<uint32_t> d_inbag_u32_;
  CudaBuf<int32_t> d_tile_counts_;
  CudaBuf<int32_t> d_fy_tmp_;
  CudaBuf<double> d_es_keys_;
  CudaBuf<double> d_es_keys_sorted_;
  CudaBuf<int32_t> d_es_vals_;
  CudaBuf<int32_t> d_es_vals_sorted_;
  CudaBuf<int32_t> d_es_offsets_;
  CudaBuf<uint8_t> d_cub_temp_;
  CudaBuf<int64_t> d_min_weight_;
  std::vector<uint16_t> h_inbag_stage_;
};

// Gather quantile regression leaf observations (y, inbag weight) directly on device for a batch of B trees
// without downloading full in-bag or row-index matrices.
void RangerGatherQuantLeafObsCUDA(
    const int32_t* d_row_idx,
    const uint16_t* d_inbag,
    const float* d_y,
    int32_t n_rows,
    int32_t B,
    const std::vector<std::vector<std::pair<int32_t, std::pair<int32_t, int32_t>>>>& quant_leaf_ranges,
    RangerTree* trees_batch);

// Build a tree-major in-bag bitmask on GPU where rows in d_pool[0..pool_size) are in-bag for all num_trees.
// Used by non-sampled Geurts forests in holdout mode.
void BuildPoolInbagBitsCUDA(const int32_t* d_pool,
                            int32_t pool_size,
                            int32_t n_rows,
                            int32_t num_trees,
                            CudaBuf<uint32_t>* out_inbag_bits_tm);

// Device-side OOB predictions, OOB error, permutation importance, and local importance.
// d_bins: column-major [n_features, n_rows] uint8_t (used when !use_raw; may be null when use_raw).
// d_y: [n_rows] float32 targets already on device.
// d_inbag_bits_tm: tree-major [num_trees, (n_rows + 31) / 32] uint32_t in-bag bitmask on device.
void ComputeOOBAndPermImportanceCUDA(const RangerFitInput& input,
                                     const RangerParams& params,
                                     const uint8_t* d_bins,
                                     const float* d_y,
                                     const uint32_t* d_inbag_bits_tm,
                                     RangerForestModel* model);

// Device-side prediction entrypoints (called by RangerForestModel::Predict* when CUDA is selected or pointers are on GPU).
// Return true if executed on CUDA, false if no CUDA device is available and all pointers are host pointers (CPU fallback).
bool RangerPredictCUDA(const RangerForestModel& model,
                       const float* x,
                       int32_t n_test,
                       int32_t se_mode,
                       double* out_preds,
                       double* out_se);

bool RangerPredictTerminalNodesCUDA(const RangerForestModel& model,
                                    const float* x,
                                    int32_t n_test,
                                    int32_t* out_nodes);

bool RangerPredictQuantilesCUDA(const RangerForestModel& model,
                                const float* x,
                                int32_t n_test,
                                const double* quantiles,
                                int32_t n_quantiles,
                                double* out_quantiles);

// Returns true if ptr is a CUDA device or managed memory pointer.
bool RangerIsDevicePointer(const void* ptr, int* out_device = nullptr);

}  // namespace ranger_detail
}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_RANGER_CUDA_CUDA_RANGER_DEVICE_OPS_HPP_
