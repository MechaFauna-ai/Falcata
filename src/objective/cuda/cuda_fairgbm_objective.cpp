/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_fairgbm_objective.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace Falcata {

CUDAFairGBMLoss::CUDAFairGBMLoss(const Config& config)
    : CUDAObjectiveInterface<FairGBMLoss>(config) {}

CUDAFairGBMLoss::CUDAFairGBMLoss(const std::vector<std::string>& strs)
    : CUDAObjectiveInterface<FairGBMLoss>(strs) {}

CUDAFairGBMLoss::~CUDAFairGBMLoss() {}

void CUDAFairGBMLoss::SyncPrimalCoeffsToDevice() const {
  if (!primal_coeffs_.empty() && cuda_primal_coeffs_.Size() == primal_coeffs_.size()) {
    CopyFromHostToCUDADevice<double>(cuda_primal_coeffs_.RawData(), primal_coeffs_.data(),
                                     primal_coeffs_.size(), __FILE__, __LINE__);
  }
}

void CUDAFairGBMLoss::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<FairGBMLoss>::Init(metadata, num_data);
  cuda_constraint_groups_ = metadata.cuda_metadata()->cuda_constraint_groups();
  if (cuda_constraint_groups_ == nullptr) {
    Log::Fatal("CUDAFairGBMLoss requires CUDA constraint_group metadata.");
  }

  // Build deterministic per-group block schedule from the host CSR group_offsets_/group_rows_.
  // Use int64_t intermediates to avoid signed int32 overflow near INT32_MAX.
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
  cuda_primal_coeffs_.Resize(static_cast<size_t>(num_groups_) * 4);
  SyncPrimalCoeffsToDevice();
}

void CUDAFairGBMLoss::InitGlobalGroups(const Metadata& global_metadata,
                                       const data_size_t global_num_data,
                                       const Metadata& local_metadata,
                                       const data_size_t local_start,
                                       const data_size_t local_num_data) {
  InitFromGlobalMetadata(global_metadata, global_num_data, local_metadata, local_start, local_num_data);
  if (local_metadata.cuda_metadata() == nullptr) {
    Log::Fatal("CUDAFairGBMLoss requires a Dataset constructed with device_type=\"cuda\".");
  }
  cuda_labels_ = local_metadata.cuda_metadata()->cuda_label();
  cuda_weights_ = local_metadata.cuda_metadata()->cuda_weights();
  cuda_constraint_groups_ = local_metadata.cuda_metadata()->cuda_constraint_groups();
  if (local_num_data > 0 && cuda_constraint_groups_ == nullptr) {
    Log::Fatal("CUDAFairGBMLoss requires CUDA constraint_group metadata.");
  }
  ClearPrecomputedGradMinMax();
  const_hess_filled_ptr_ = nullptr;
  const_hess_filled_count_ = 0;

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
  cuda_primal_coeffs_.Resize(static_cast<size_t>(num_groups_) * 4);
  SyncPrimalCoeffsToDevice();
}

}  // namespace Falcata

#endif  // USE_CUDA
