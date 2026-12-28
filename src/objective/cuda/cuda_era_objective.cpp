/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include "cuda_era_objective.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cuda_label_mask.hpp"

namespace Falcata {

CUDAEraObjective::CUDAEraObjective(const Config& config, Mode mode)
    : CUDAObjectiveInterface<EraObjective>(config) {
  mode_ = mode;
}

CUDAEraObjective::CUDAEraObjective(const std::vector<std::string>& strs, Mode mode)
    : CUDAObjectiveInterface<EraObjective>(strs) {
  mode_ = mode;
}

CUDAEraObjective::~CUDAEraObjective() {}

std::unique_ptr<EraObjective> CUDAEraObjective::NewTarget() const {
  return std::unique_ptr<EraObjective>(new CUDAEraObjective(std::vector<std::string>(), mode_));
}

void CUDAEraObjective::InitTarget(const Metadata& metadata, data_size_t num_data, int target, bool require_valid) {
  EraObjective::InitTarget(metadata, num_data, target, require_valid);
  if (metadata.cuda_metadata() == nullptr) {
    Log::Fatal("CUDAEraObjective requires a Dataset constructed with device_type=\"cuda\".");
  }
  cuda_weights_ = metadata.cuda_metadata()->cuda_weights();
  if (!masked_weights_.empty()) {
    cuda_masked_weights_.InitFromHostVector(masked_weights_);
    cuda_weights_ = cuda_masked_weights_.RawData();
  }
  cuda_eras_ = metadata.cuda_metadata()->cuda_eras();
  if (cuda_eras_ == nullptr) {
    Log::Fatal("CUDAEraObjective requires CUDA era metadata.");
  }
  UploadTarget();
  use_global_eras_ = false;
}

void CUDAEraObjective::UploadTarget() {
  // Build deterministic per-era block schedule from host CSR era_offsets_/era_rows_.
  std::vector<data_size_t> block_starts;
  std::vector<data_size_t> block_ends;
  std::vector<int32_t> block_era;
  era_block_offsets_.assign(static_cast<size_t>(num_eras_) + 1, 0);
  const int64_t chunk_elems = static_cast<int64_t>(kStatsBlockSize) * 4;
  for (int32_t e = 0; e < num_eras_; ++e) {
    const int64_t beg = static_cast<int64_t>(era_offsets_[static_cast<size_t>(e)]);
    const int64_t end = static_cast<int64_t>(era_offsets_[static_cast<size_t>(e) + 1]);
    era_block_offsets_[static_cast<size_t>(e)] = static_cast<int32_t>(block_starts.size());
    for (int64_t pos = beg; pos < end; pos += chunk_elems) {
      block_starts.push_back(static_cast<data_size_t>(pos));
      block_ends.push_back(static_cast<data_size_t>(std::min<int64_t>(pos + chunk_elems, end)));
      block_era.push_back(e);
    }
  }
  era_block_offsets_[static_cast<size_t>(num_eras_)] = static_cast<int32_t>(block_starts.size());
  total_stats_blocks_ = static_cast<int32_t>(block_starts.size());

  cuda_era_rows_.InitFromHostVector(era_rows_);
  cuda_block_starts_.InitFromHostVector(block_starts);
  cuda_block_ends_.InitFromHostVector(block_ends);
  cuda_block_era_.InitFromHostVector(block_era);
  cuda_y_hat_.InitFromHostVector(y_hat_);
  cuda_era_valid_.InitFromHostVector(era_valid_);
  cuda_era_ref_row_.InitFromHostVector(era_ref_row_);

  cuda_block_partials_.Resize(static_cast<size_t>(std::max<int32_t>(1, total_stats_blocks_)) * 2);
  cuda_era_smean_.Resize(static_cast<size_t>(num_eras_));
  cuda_era_vc_.Resize(static_cast<size_t>(num_eras_) * 2);
  cuda_era_params_.Resize(static_cast<size_t>(num_eras_) * 4);
}

void CUDAEraObjective::ZeroMissingLabelNoise(score_t* gradients) const {
  const size_t n = static_cast<size_t>(num_data_);
  for (size_t k = 0; k < targets_.size(); ++k) {
    score_t* plane = gradients + k * n;
    if (targets_[k]->CanTrain()) {
      LaunchZeroMissingLabelGradients(cuda_label_missing_, k * n, n, plane, plane, nullptr);
    } else {
      SetCUDAMemory<score_t>(plane, 0, n, __FILE__, __LINE__);
    }
  }
}

void CUDAEraObjective::InitGlobalEras(const Metadata& global_metadata,
                                      const data_size_t global_num_data,
                                      const Metadata& local_metadata,
                                      const data_size_t local_start,
                                      const data_size_t local_num_data) {
  InitFromGlobalMetadata(global_metadata, global_num_data, local_metadata, local_start, local_num_data);
  if (local_metadata.cuda_metadata() == nullptr) {
    Log::Fatal("CUDAEraObjective requires a Dataset constructed with device_type=\"cuda\".");
  }
  cuda_labels_ = local_metadata.cuda_metadata()->cuda_label();
  cuda_weights_ = local_metadata.cuda_metadata()->cuda_weights();
  cuda_eras_ = local_metadata.cuda_metadata()->cuda_eras();
  if (local_num_data > 0 && cuda_eras_ == nullptr) {
    Log::Fatal("CUDAEraObjective requires CUDA era metadata.");
  }
  ClearPrecomputedGradMinMax();
  const_hess_filled_ptr_ = nullptr;
  const_hess_filled_count_ = 0;

  UploadTarget();
  use_global_eras_ = true;
}

}  // namespace Falcata

#endif  // USE_CUDA
