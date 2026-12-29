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

void CUDAEraObjective::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<EraObjective>::Init(metadata, num_data);
  cuda_eras_ = metadata.cuda_metadata()->cuda_eras();
  if (cuda_eras_ == nullptr) {
    Log::Fatal("CUDAEraObjective requires CUDA era metadata.");
  }
  UploadPackedTargets(metadata);
  use_global_eras_ = false;
}

void CUDAEraObjective::UploadPackedTargets(const Metadata& metadata) {
  const int K = num_target_;
  std::vector<const EraObjective*> src;
  src.reserve(static_cast<size_t>(K));
  if (K == 1) {
    src.push_back(this);
  } else {
    for (int k = 0; k < K; ++k) {
      src.push_back(targets_[static_cast<size_t>(k)].get());
    }
  }

  num_eras_ = src[0]->num_eras();
  const auto& era_offsets = src[0]->era_offsets();
  const auto& era_rows = src[0]->era_rows();

  // Build deterministic per-era block schedule from shared CSR era_offsets/era_rows.
  std::vector<data_size_t> block_starts;
  std::vector<data_size_t> block_ends;
  std::vector<int32_t> block_era;
  std::vector<int32_t> era_block_offsets(static_cast<size_t>(num_eras_) + 1, 0);
  const int64_t chunk_elems = static_cast<int64_t>(kStatsBlockSize) * 4;
  for (int32_t e = 0; e < num_eras_; ++e) {
    const int64_t beg = static_cast<int64_t>(era_offsets[static_cast<size_t>(e)]);
    const int64_t end = static_cast<int64_t>(era_offsets[static_cast<size_t>(e) + 1]);
    era_block_offsets[static_cast<size_t>(e)] = static_cast<int32_t>(block_starts.size());
    for (int64_t pos = beg; pos < end; pos += chunk_elems) {
      block_starts.push_back(static_cast<data_size_t>(pos));
      block_ends.push_back(static_cast<data_size_t>(std::min<int64_t>(pos + chunk_elems, end)));
      block_era.push_back(e);
    }
  }
  era_block_offsets[static_cast<size_t>(num_eras_)] = static_cast<int32_t>(block_starts.size());
  total_stats_blocks_ = static_cast<int32_t>(block_starts.size());

  const size_t n = static_cast<size_t>(num_data_);
  const size_t e_sz = static_cast<size_t>(num_eras_);
  const size_t k_sz = static_cast<size_t>(K);

  // Small per-era/per-target metadata vectors are packed on host; row-sized arrays (y_hat, masked_weights)
  // are uploaded target-by-target directly into the packed device buffers to avoid host memory duplication.
  std::vector<uint8_t> packed_era_valid(k_sz * e_sz, 0u);
  std::vector<data_size_t> packed_era_ref_row(k_sz * e_sz, 0);
  std::vector<double> packed_era_wsum(k_sz * e_sz, 0.0);
  std::vector<int32_t> packed_num_valid_eras(k_sz, 0);
  std::vector<double> packed_total_valid_weight(k_sz, 0.0);
  std::vector<uint8_t> packed_can_train(k_sz, 0u);

  if (n > 0) {
    cuda_y_hat_.ResizeDiscard(k_sz * n);
  } else {
    cuda_y_hat_.Clear();
  }

  bool any_masked_weights = false;
  for (int k = 0; k < K; ++k) {
    const size_t kk = static_cast<size_t>(k);
    const EraObjective* t = src[kk];
    if (n > 0) {
      CopyFromHostToCUDADevice<double>(cuda_y_hat_.RawData() + kk * n, t->y_hat().data(), n, __FILE__, __LINE__);
    }
    if (e_sz > 0) {
      std::copy_n(t->era_valid().data(), e_sz, packed_era_valid.data() + kk * e_sz);
      std::copy_n(t->era_ref_row().data(), e_sz, packed_era_ref_row.data() + kk * e_sz);
      std::copy_n(t->era_wsum().data(), e_sz, packed_era_wsum.data() + kk * e_sz);
    }
    packed_num_valid_eras[kk] = t->num_valid_eras();
    packed_total_valid_weight[kk] = t->total_valid_weight();
    packed_can_train[kk] = t->CanTrain() ? 1u : 0u;
    if (!t->masked_weights().empty()) {
      any_masked_weights = true;
    }
  }

  use_per_target_weights_ = any_masked_weights;
  if (any_masked_weights && n > 0) {
    cuda_packed_weights_.ResizeDiscard(k_sz * n);
    const label_t* base_weights = metadata.weights();
    std::vector<label_t> unit_weights;
    for (int k = 0; k < K; ++k) {
      const size_t kk = static_cast<size_t>(k);
      const auto& mw = src[kk]->masked_weights();
      const label_t* w_src = nullptr;
      if (!mw.empty()) {
        w_src = mw.data();
      } else if (base_weights != nullptr) {
        w_src = base_weights;
      } else {
        if (unit_weights.empty()) {
          unit_weights.assign(n, 1.0f);
        }
        w_src = unit_weights.data();
      }
      CopyFromHostToCUDADevice<label_t>(cuda_packed_weights_.RawData() + kk * n, w_src, n, __FILE__, __LINE__);
    }
  } else {
    cuda_packed_weights_.Clear();
  }

  cuda_era_rows_.InitFromHostVector(era_rows);
  cuda_block_starts_.InitFromHostVector(block_starts);
  cuda_block_ends_.InitFromHostVector(block_ends);
  cuda_block_era_.InitFromHostVector(block_era);
  cuda_era_block_offsets_.InitFromHostVector(era_block_offsets);
  cuda_era_valid_.InitFromHostVector(packed_era_valid);
  cuda_era_ref_row_.InitFromHostVector(packed_era_ref_row);
  cuda_era_wsum_.InitFromHostVector(packed_era_wsum);
  cuda_num_valid_eras_.InitFromHostVector(packed_num_valid_eras);
  cuda_total_valid_weight_.InitFromHostVector(packed_total_valid_weight);
  cuda_can_train_.InitFromHostVector(packed_can_train);

  const size_t stats_blocks_sz = static_cast<size_t>(std::max<int32_t>(1, total_stats_blocks_));
  const size_t eras_alloc = static_cast<size_t>(std::max<int32_t>(1, num_eras_));
  cuda_block_partials_.ResizeDiscard(k_sz * stats_blocks_sz * 2);
  cuda_era_smean_.ResizeDiscard(k_sz * eras_alloc);
  cuda_era_vc_.ResizeDiscard(k_sz * eras_alloc * 2);
  cuda_era_params_.ResizeDiscard(k_sz * eras_alloc * 4);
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

  UploadPackedTargets(local_metadata);
  use_global_eras_ = true;
}

}  // namespace Falcata

#endif  // USE_CUDA
