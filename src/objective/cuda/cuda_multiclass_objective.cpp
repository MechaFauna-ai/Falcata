/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifdef USE_CUDA

#include "cuda_multiclass_objective.hpp"

#include <string>
#include <vector>

namespace Falcata {

CUDAMulticlassSoftmax::CUDAMulticlassSoftmax(const Config& config): CUDAObjectiveInterface<MulticlassSoftmax>(config) {}

CUDAMulticlassSoftmax::CUDAMulticlassSoftmax(const std::vector<std::string>& strs): CUDAObjectiveInterface<MulticlassSoftmax>(strs) {}

CUDAMulticlassSoftmax::~CUDAMulticlassSoftmax() {}

void CUDAMulticlassSoftmax::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<MulticlassSoftmax>::Init(metadata, num_data);
  cuda_softmax_buffer_.Clear();
}

double* CUDAMulticlassSoftmax::EnsureSoftmaxBuffer(const data_size_t num_rows) const {
  const size_t needed = static_cast<size_t>(num_rows) * static_cast<size_t>(num_class_);
  if (cuda_softmax_buffer_.Size() < needed) {
    cuda_softmax_buffer_.ResizeDiscard(needed);
  }
  return cuda_softmax_buffer_.RawData();
}


CUDAMulticlassOVA::CUDAMulticlassOVA(const Config& config): CUDAObjectiveInterface<MulticlassOVA>(config) {
  for (int i = 0; i < num_class_; ++i) {
    cuda_binary_loss_.emplace_back(new CUDABinaryLogloss(config, i));
  }
}

CUDAMulticlassOVA::CUDAMulticlassOVA(const std::vector<std::string>& strs): CUDAObjectiveInterface<MulticlassOVA>(strs) {}

CUDAMulticlassOVA::~CUDAMulticlassOVA() {}

void CUDAMulticlassOVA::Init(const Metadata& metadata, data_size_t num_data) {
  MulticlassOVA::Init(metadata, num_data);
  cuda_raw_label_ = (metadata.cuda_metadata() != nullptr) ? metadata.cuda_metadata()->cuda_label() : nullptr;
  nccl_init_weights_synced_ = false;
  for (int i = 0; i < num_class_; ++i) {
    cuda_binary_loss_[i]->Init(metadata, num_data);
  }
}

void CUDAMulticlassOVA::UpdateRowMult(const uint8_t* host_row_mult,
                                      const uint8_t* cuda_row_mult,
                                      const void* owner,
                                      uint64_t version) const {
  if (num_class_ <= 0 || binary_loss_.empty() || !binary_loss_[0]->is_unbalance()) {
    return;
  }
  const bool is_unmasked = (host_row_mult == nullptr && cuda_row_mult == nullptr);
  if (is_unmasked && (nccl_communicator_ == nullptr || nccl_init_weights_synced_)) {
    if (!rm_is_full_dataset_) {
      for (int i = 0; i < num_class_; ++i) {
        binary_loss_[i]->RestoreInitLabelWeights();
        cuda_binary_loss_[i]->RestoreInitLabelWeightsCUDA();
      }
      rm_is_full_dataset_ = true;
      last_rm_owner_ = nullptr;
      last_rm_version_ = 0;
    }
    return;
  }
  if (!is_unmasked && owner != nullptr && !rm_is_full_dataset_ &&
      last_rm_owner_ == owner && last_rm_version_ == version) {
    return;
  }
  std::vector<int64_t> counts(static_cast<size_t>(num_class_) + 1u, 0);
  if (cuda_raw_label_ != nullptr && (cuda_row_mult != nullptr || host_row_mult == nullptr)) {
    LaunchCountActiveClassHistKernel(cuda_row_mult, &counts);
  } else {
    CountActiveClassHistHost(host_row_mult, &counts);
    if (nccl_communicator_ != nullptr) {
      for (size_t idx = 0; idx < counts.size(); ++idx) {
        counts[idx] = NCCLAllReduce<int64_t>(counts[idx], ncclInt64, ncclSum, nccl_communicator_);
      }
    }
  }
  if (Network::num_machines() > 1) {
    counts = Network::GlobalSum(&counts);
  }
  const int64_t total_active = counts[static_cast<size_t>(num_class_)];
  for (int c = 0; c < num_class_; ++c) {
    const int64_t pos = counts[static_cast<size_t>(c)];
    const int64_t neg = total_active - pos;
    binary_loss_[c]->ApplyCountedLabelWeights(pos, neg, /*is_full_init=*/is_unmasked, owner, version);
    cuda_binary_loss_[c]->ApplyCountedLabelWeightsCUDA(pos, neg, /*is_full_init=*/is_unmasked, owner, version);
  }
  if (is_unmasked) {
    if (nccl_communicator_ != nullptr) {
      nccl_init_weights_synced_ = true;
    }
    rm_is_full_dataset_ = true;
    last_rm_owner_ = nullptr;
    last_rm_version_ = 0;
  } else {
    rm_is_full_dataset_ = false;
    last_rm_owner_ = owner;
    last_rm_version_ = version;
  }
}

void CUDAMulticlassOVA::SetNCCLInfo(
    ncclComm_t nccl_communicator,
    int nccl_gpu_rank,
    int local_gpu_rank,
    int gpu_device_id,
    data_size_t global_num_data) {
  CUDAObjectiveInterface<MulticlassOVA>::SetNCCLInfo(
      nccl_communicator, nccl_gpu_rank, local_gpu_rank, gpu_device_id, global_num_data);
  for (int i = 0; i < num_class_; ++i) {
    cuda_binary_loss_[i]->SetNCCLInfo(
        nccl_communicator, nccl_gpu_rank, local_gpu_rank, gpu_device_id, global_num_data);
  }
}

void CUDAMulticlassOVA::GetGradients(const double* score, score_t* gradients, score_t* hessians) const {
  for (int i = 0; i < num_class_; ++i) {
    int64_t offset = static_cast<int64_t>(num_data_) * i;
    cuda_binary_loss_[i]->GetGradients(score + offset, gradients + offset, hessians + offset);
  }
}

const double* CUDAMulticlassOVA::ConvertOutputCUDA(const data_size_t num_data, const double* input, double* output) const {
  for (int i = 0; i < num_class_; ++i) {
    const int64_t offset = static_cast<int64_t>(num_data) * i;
    cuda_binary_loss_[i]->ConvertOutputCUDA(num_data, input + offset, output + offset);
  }
  return output;
}


CUDAMultiLabelBinaryLogloss::CUDAMultiLabelBinaryLogloss(const Config& config)
    : CUDAObjectiveInterface<MultiLabelBinaryLogloss>(config), num_gpu_(config.num_gpu) {}

CUDAMultiLabelBinaryLogloss::CUDAMultiLabelBinaryLogloss(const std::vector<std::string>& strs)
    : CUDAObjectiveInterface<MultiLabelBinaryLogloss>(strs) {}

CUDAMultiLabelBinaryLogloss::~CUDAMultiLabelBinaryLogloss() {}

void CUDAMultiLabelBinaryLogloss::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<MultiLabelBinaryLogloss>::Init(metadata, num_data);
  CheckMissingLabelsUseOneGPU(missing_, num_target_, num_data, num_gpu_, "multi_label", "Use num_gpu=1.");
}


}  // namespace Falcata

#endif  // USE_CUDA
