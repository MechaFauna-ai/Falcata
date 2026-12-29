/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include "cuda_survival_objective.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace Falcata {

CUDASurvivalAFTLoss::CUDASurvivalAFTLoss(const Config& config)
    : CUDAObjectiveInterface<SurvivalAFTLoss>(config) {}

CUDASurvivalAFTLoss::CUDASurvivalAFTLoss(const std::vector<std::string>& strs)
    : CUDAObjectiveInterface<SurvivalAFTLoss>(strs) {}

CUDASurvivalAFTLoss::~CUDASurvivalAFTLoss() {}

void CUDASurvivalAFTLoss::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<SurvivalAFTLoss>::Init(metadata, num_data);
  cuda_label_upper_bound_ = (metadata.cuda_metadata() != nullptr)
      ? metadata.cuda_metadata()->cuda_label_upper_bound()
      : nullptr;
  CHECK((metadata.label_upper_bound() == nullptr) == (cuda_label_upper_bound_ == nullptr));
}

CUDASurvivalCoxLoss::CUDASurvivalCoxLoss(const Config& config)
    : CUDAObjectiveInterface<SurvivalCoxLoss>(config) {}

CUDASurvivalCoxLoss::CUDASurvivalCoxLoss(const std::vector<std::string>& strs)
    : CUDAObjectiveInterface<SurvivalCoxLoss>(strs) {}

CUDASurvivalCoxLoss::~CUDASurvivalCoxLoss() {
  if (nccl_done_event_ != nullptr) {
    (void)cudaEventDestroy(nccl_done_event_);
    nccl_done_event_ = nullptr;
  }
  if (nccl_ready_event_ != nullptr) {
    (void)cudaEventDestroy(nccl_ready_event_);
    nccl_ready_event_ = nullptr;
  }
  if (nccl_cox_stream_ != nullptr) {
    CUDA_CLEANUP_NOTHROW(cudaStreamDestroy(nccl_cox_stream_));
    nccl_cox_stream_ = nullptr;
  }
}

void CUDASurvivalCoxLoss::Init(const Metadata& metadata, data_size_t num_data) {
  // Initialize Cox sort/tie tables without allocating unused host scratch vectors.
  InitCoxTables(metadata, num_data);
  if (metadata.cuda_metadata() == nullptr) {
    Log::Fatal(
        "CUDA objective requires a Dataset constructed with device_type=\"cuda\". "
        "Pass device=\"cuda\" in the Dataset's params (e.g. flc.Dataset(X, y, params={\"device\": \"cuda\"})).");
  }
  cuda_labels_ = metadata.cuda_metadata()->cuda_label();
  cuda_weights_ = metadata.cuda_metadata()->cuda_weights();
  ClearPrecomputedGradMinMax();
  const_hess_filled_ptr_ = nullptr;
  const_hess_filled_count_ = 0;
  use_global_time_grid_ = false;
  num_global_times_ = 0;
  PrepareCUDACoxBuffers();
}

void CUDASurvivalCoxLoss::InitGlobalTimeGrid(const Metadata& global_metadata,
                                             const data_size_t global_num_data,
                                             const data_size_t local_start,
                                             const data_size_t local_num_data) {
  CHECK_GE(local_start, 0);
  CHECK_GE(local_num_data, 0);
  CHECK_LE(local_start + local_num_data, global_num_data);
  CHECK_EQ(local_num_data, num_data_);
  global_metadata.CheckNoNaNLabels("objective", GetName());
  const label_t* g_labels = global_metadata.label();
  const label_t* g_weights = global_metadata.weights();
  ValidateCoxLabels(g_labels, global_metadata.label_upper_bound(), global_num_data, "survival_cox");
  ValidateSurvivalWeights(g_weights, global_num_data, "survival_cox");

  std::vector<double> uniq_times(static_cast<size_t>(global_num_data));
  for (data_size_t i = 0; i < global_num_data; ++i) {
    uniq_times[static_cast<size_t>(i)] = std::fabs(static_cast<double>(g_labels[i]));
  }
  std::sort(uniq_times.begin(), uniq_times.end());
  uniq_times.erase(std::unique(uniq_times.begin(), uniq_times.end()), uniq_times.end());
  num_global_times_ = static_cast<data_size_t>(uniq_times.size());

  global_event_w_.assign(static_cast<size_t>(num_global_times_), 0.0);
  for (data_size_t i = 0; i < global_num_data; ++i) {
    if (g_labels[i] > 0.0f) {
      const double t = std::fabs(static_cast<double>(g_labels[i]));
      const size_t u = static_cast<size_t>(
          std::lower_bound(uniq_times.begin(), uniq_times.end(), t) - uniq_times.begin());
      const double w = (g_weights != nullptr) ? static_cast<double>(g_weights[i]) : 1.0;
      global_event_w_[u] += w;
    }
  }

  local_time_bucket_.resize(static_cast<size_t>(local_num_data));
  local_w_.resize(static_cast<size_t>(local_num_data));
  local_event_w_.resize(static_cast<size_t>(local_num_data));
  std::vector<data_size_t> bucket_counts(static_cast<size_t>(num_global_times_), 0);
  for (data_size_t i = 0; i < local_num_data; ++i) {
    const data_size_t gi = local_start + i;
    const double t = std::fabs(static_cast<double>(g_labels[gi]));
    const data_size_t u = static_cast<data_size_t>(
        std::lower_bound(uniq_times.begin(), uniq_times.end(), t) - uniq_times.begin());
    const double w = (g_weights != nullptr) ? static_cast<double>(g_weights[gi]) : 1.0;
    local_time_bucket_[static_cast<size_t>(i)] = u;
    local_w_[static_cast<size_t>(i)] = w;
    local_event_w_[static_cast<size_t>(i)] = (g_labels[gi] > 0.0f) ? w : 0.0;
    ++bucket_counts[static_cast<size_t>(u)];
  }
  // Build deterministic CSR bucket -> sorted local rows index (avoids FP64 atomicAdd jitter).
  local_bucket_starts_.assign(static_cast<size_t>(num_global_times_) + 1, 0);
  for (data_size_t u = 0; u < num_global_times_; ++u) {
    local_bucket_starts_[static_cast<size_t>(u + 1)] =
        local_bucket_starts_[static_cast<size_t>(u)] + bucket_counts[static_cast<size_t>(u)];
  }
  std::vector<data_size_t> cursor = local_bucket_starts_;
  local_bucket_rows_.resize(static_cast<size_t>(local_num_data));
  for (data_size_t i = 0; i < local_num_data; ++i) {
    const size_t u = static_cast<size_t>(local_time_bucket_[static_cast<size_t>(i)]);
    local_bucket_rows_[static_cast<size_t>(cursor[u]++)] = i;
  }

  use_global_time_grid_ = (num_global_times_ > 0);
  PrepareGlobalTimeGridBuffers();
}

}  // namespace Falcata

#endif  // USE_CUDA
