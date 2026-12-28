/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_RANGER_RANGER_INTERNAL_HPP_
#define FALCATA_SRC_RANGER_RANGER_INTERNAL_HPP_

#include <Falcata/ranger_forest.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace Falcata {
namespace ranger_detail {

constexpr int32_t kMaxDepthCap = 32;

struct BinnedRangerData {
  int32_t n_rows = 0;
  int32_t n_features = 0;
  std::vector<uint8_t> bins;  // column-major [n_features, n_rows]
  std::vector<int32_t> num_bins;
  std::vector<int32_t> bin_offsets;
  std::vector<double> bin_bounds;
  std::vector<uint8_t> is_categorical;
};

// ``fit_rows`` (optional, [n_rows]) limits the rows that decide the bin boundaries of numeric features; every row is
// binned.
BinnedRangerData BinRangerFeatures(const RangerFitInput& input, int32_t max_bin, int32_t n_threads,
                                   const uint8_t* fit_rows = nullptr);

void SampleTreeRows(const RangerFitInput& input,
                    const RangerParams& params,
                    int32_t tree_id,
                    std::vector<uint16_t>* out_inbag,
                    std::vector<int32_t>* out_active_rows);

void SampleCandidateFeatures(const RangerFitInput& input,
                             const RangerParams& params,
                             int32_t tree_id,
                             int32_t node_id,
                             int32_t mtry,
                             bool air_mode,
                             const std::vector<uint8_t>& always_mask,
                             const std::vector<int32_t>& always_list,
                             const std::vector<int32_t>& non_always_pool,
                             std::vector<int32_t>* out_cands);

void ComputeOOBAndPermImportance(const RangerFitInput& input,
                                 const RangerParams& params,
                                 const BinnedRangerData& binned,
                                 const std::vector<uint16_t>& inbag_all,
                                 RangerForestModel* model);

// kRangerSplitGeurts (geurts_forest.cpp, cuda/cuda_geurts_forest.cu, metal/metal_geurts_forest.mm)
std::unique_ptr<RangerForestModel> FitGeurtsForestCPU(const RangerFitInput& input, const RangerParams& params);
#ifdef USE_CUDA
std::unique_ptr<RangerForestModel> FitGeurtsForestCUDA(const RangerFitInput& input, const RangerParams& params);
#endif
#ifdef USE_METAL
bool ShouldUseMetalGeurts(const RangerFitInput& input, const RangerParams& params);
std::unique_ptr<RangerForestModel> FitGeurtsForestMetal(const RangerFitInput& input, const RangerParams& params);
bool MetalGeurtsVerifySoftFP64(const std::vector<double>& a,
                               const std::vector<double>& b,
                               const std::vector<float>& f,
                               const std::vector<int64_t>& iv,
                               size_t* out_first_bad_idx,
                               int* out_first_bad_op);
#endif

}  // namespace ranger_detail
}  // namespace Falcata

#endif  // FALCATA_SRC_RANGER_RANGER_INTERNAL_HPP_
