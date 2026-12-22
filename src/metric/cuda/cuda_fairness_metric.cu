/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_fairness_metric.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/objective_function.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace Falcata {

namespace {

template <bool USE_WEIGHT>
__global__ void FairnessMetricStage1Kernel(const double* __restrict__ probs,
                                           const label_t* __restrict__ labels,
                                           const label_t* __restrict__ weights,
                                           const data_size_t* __restrict__ group_rows,
                                           const data_size_t* __restrict__ block_starts,
                                           const data_size_t* __restrict__ block_ends,
                                           const double threshold,
                                           double* __restrict__ block_partials) {
  __shared__ double s_neg[WARPSIZE];
  __shared__ double s_pos[WARPSIZE];
  __shared__ double s_all[WARPSIZE];
  const uint32_t mask = 0xffffffffu;
  const uint32_t lane = threadIdx.x & (WARPSIZE - 1);
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  const uint32_t num_warps = blockDim.x / WARPSIZE;

  const int64_t beg = static_cast<int64_t>(block_starts[blockIdx.x]);
  const int64_t end = static_cast<int64_t>(block_ends[blockIdx.x]);
  double neg_hit = 0.0;
  double pos_miss = 0.0;
  double all_hit = 0.0;
  for (int64_t p = beg + static_cast<int64_t>(threadIdx.x); p < end;
       p += static_cast<int64_t>(blockDim.x)) {
    const data_size_t row = group_rows[p];
    const double pred = (probs[row] >= threshold) ? 1.0 : 0.0;
    const double w = USE_WEIGHT ? static_cast<double>(weights[row]) : 1.0;
    if (labels[row] > 0) {
      pos_miss += w * (1.0 - pred);
    } else {
      neg_hit += w * pred;
    }
    all_hit += w * pred;
  }

  for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
    neg_hit += __shfl_down_sync(mask, neg_hit, off);
    pos_miss += __shfl_down_sync(mask, pos_miss, off);
    all_hit += __shfl_down_sync(mask, all_hit, off);
  }
  if (lane == 0) {
    s_neg[warp_id] = neg_hit;
    s_pos[warp_id] = pos_miss;
    s_all[warp_id] = all_hit;
  }
  __syncthreads();
  if (warp_id == 0) {
    neg_hit = (lane < num_warps) ? s_neg[lane] : 0.0;
    pos_miss = (lane < num_warps) ? s_pos[lane] : 0.0;
    all_hit = (lane < num_warps) ? s_all[lane] : 0.0;
    for (uint32_t off = WARPSIZE / 2; off >= 1; off >>= 1) {
      neg_hit += __shfl_down_sync(mask, neg_hit, off);
      pos_miss += __shfl_down_sync(mask, pos_miss, off);
      all_hit += __shfl_down_sync(mask, all_hit, off);
    }
    if (lane == 0) {
      const size_t base = static_cast<size_t>(blockIdx.x) * 3;
      block_partials[base + 0] = neg_hit;
      block_partials[base + 1] = pos_miss;
      block_partials[base + 2] = all_hit;
    }
  }
}

__global__ void FairnessMetricStage2Kernel(const double* __restrict__ block_partials,
                                           const int32_t* __restrict__ group_block_offsets,
                                           const int32_t num_groups,
                                           double* __restrict__ out_group_stats) {
  const int32_t g = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (g >= num_groups) {
    return;
  }
  const int32_t b_beg = group_block_offsets[g];
  const int32_t b_end = group_block_offsets[g + 1];
  double neg_hit = 0.0;
  double pos_miss = 0.0;
  double all_hit = 0.0;
  for (int32_t b = b_beg; b < b_end; ++b) {
    const size_t base = static_cast<size_t>(b) * 3;
    neg_hit += block_partials[base + 0];
    pos_miss += block_partials[base + 1];
    all_hit += block_partials[base + 2];
  }
  const size_t out_base = static_cast<size_t>(g) * 3;
  out_group_stats[out_base + 0] = neg_hit;
  out_group_stats[out_base + 1] = pos_miss;
  out_group_stats[out_base + 2] = all_hit;
}

}  // namespace

CUDAFairnessDisparityMetricBase::CUDAFairnessDisparityMetricBase(
    const Config& config, MetricKind kind, const char* name)
    : CUDAMetricInterface<FairnessDisparityMetric>(config) {
  kind_ = kind;
  name_.assign(1, name);
}

CUDAFairnessDisparityMetricBase::~CUDAFairnessDisparityMetricBase() {}

void CUDAFairnessDisparityMetricBase::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAMetricInterface<FairnessDisparityMetric>::Init(metadata, num_data);
  std::vector<data_size_t> block_starts;
  std::vector<data_size_t> block_ends;
  std::vector<int32_t> group_block_offsets(static_cast<size_t>(num_groups_) + 1, 0);
  const int64_t chunk_elems = static_cast<int64_t>(kStatsBlockSize) * 4;
  for (int32_t g = 0; g < num_groups_; ++g) {
    const int64_t beg = static_cast<int64_t>(group_offsets_[static_cast<size_t>(g)]);
    const int64_t end = static_cast<int64_t>(group_offsets_[static_cast<size_t>(g) + 1]);
    group_block_offsets[static_cast<size_t>(g)] = static_cast<int32_t>(block_starts.size());
    for (int64_t pos = beg; pos < end; pos += chunk_elems) {
      block_starts.push_back(static_cast<data_size_t>(pos));
      block_ends.push_back(static_cast<data_size_t>(std::min<int64_t>(pos + chunk_elems, end)));
    }
  }
  group_block_offsets[static_cast<size_t>(num_groups_)] = static_cast<int32_t>(block_starts.size());
  total_stats_blocks_ = static_cast<int32_t>(block_starts.size());

  cuda_group_rows_.InitFromHostVector(group_rows_);
  cuda_block_starts_.InitFromHostVector(block_starts);
  cuda_block_ends_.InitFromHostVector(block_ends);
  cuda_group_block_offsets_.InitFromHostVector(group_block_offsets);
  cuda_block_partials_.Resize(static_cast<size_t>(std::max<int32_t>(1, total_stats_blocks_)) * 3);
  cuda_group_stats_.Resize(static_cast<size_t>(num_groups_) * 3);
  cuda_converted_scores_.Resize(static_cast<size_t>(std::max<data_size_t>(1, num_data_)));
}

std::vector<double> CUDAFairnessDisparityMetricBase::Eval(
    const double* score, const ObjectiveFunction* objective) const {
  if (num_data_ <= 0 || total_stats_blocks_ <= 0) {
    return {0.0};
  }
  const double* probs = score;
  if (objective != nullptr && objective->IsCUDAObjective() && objective->NeedConvertOutputCUDA()) {
    probs = objective->ConvertOutputCUDA(num_data_, score, cuda_converted_scores_.RawData());
  }
  if (cuda_weights_ == nullptr) {
    FairnessMetricStage1Kernel<false><<<total_stats_blocks_, kStatsBlockSize>>>(
        probs, cuda_labels_, nullptr, cuda_group_rows_.RawData(),
        cuda_block_starts_.RawData(), cuda_block_ends_.RawData(),
        threshold_, cuda_block_partials_.RawData());
  } else {
    FairnessMetricStage1Kernel<true><<<total_stats_blocks_, kStatsBlockSize>>>(
        probs, cuda_labels_, cuda_weights_, cuda_group_rows_.RawData(),
        cuda_block_starts_.RawData(), cuda_block_ends_.RawData(),
        threshold_, cuda_block_partials_.RawData());
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  const int stage2_threads = 128;
  const int stage2_blocks = CUDABlockCount(num_groups_, stage2_threads);
  FairnessMetricStage2Kernel<<<stage2_blocks, stage2_threads>>>(
      cuda_block_partials_.RawData(), cuda_group_block_offsets_.RawData(),
      num_groups_, cuda_group_stats_.RawData());
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
  std::vector<double> host_group_stats(static_cast<size_t>(num_groups_) * 3, 0.0);
  CopyFromCUDADeviceToHost<double>(host_group_stats.data(), cuda_group_stats_.RawData(),
                                   host_group_stats.size(), __FILE__, __LINE__);
  return {ComputeDisparityFromStats(host_group_stats)};
}

}  // namespace Falcata

#endif  // USE_CUDA
