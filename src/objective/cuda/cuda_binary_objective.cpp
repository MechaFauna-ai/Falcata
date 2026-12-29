/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifdef USE_CUDA

#include "cuda_binary_objective.hpp"

#include <string>
#include <vector>

namespace Falcata {

CUDABinaryLogloss::CUDABinaryLogloss(const Config& config):
CUDAObjectiveInterface<BinaryLogloss>(config), ova_class_id_(-1) {
  cuda_label_ = nullptr;
  cuda_weights_ = nullptr;
}

CUDABinaryLogloss::CUDABinaryLogloss(const Config& config, const int ova_class_id):
CUDAObjectiveInterface<BinaryLogloss>(config), ova_class_id_(ova_class_id) {
  is_pos_ = [ova_class_id](label_t label) { return static_cast<int>(label) == ova_class_id; };
  warn_soft_labels_ = false;  // the labels are class numbers here, not probabilities
}

CUDABinaryLogloss::CUDABinaryLogloss(const std::vector<std::string>& strs): CUDAObjectiveInterface<BinaryLogloss>(strs) {}

CUDABinaryLogloss::~CUDABinaryLogloss() {}

void CUDABinaryLogloss::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<BinaryLogloss>::Init(metadata, num_data);
  if (ova_class_id_ == -1) {
    cuda_label_ = metadata.cuda_metadata()->cuda_label();
    cuda_ova_label_.Clear();
  } else {
    cuda_ova_label_.Resize(static_cast<size_t>(num_data));
    CopyFromCUDADeviceToCUDADevice<label_t>(cuda_ova_label_.RawData(), metadata.cuda_metadata()->cuda_label(), static_cast<size_t>(num_data), __FILE__, __LINE__);
    LaunchResetOVACUDALabelKernel();
    cuda_label_ = cuda_ova_label_.RawData();
  }
  cuda_weights_ = metadata.cuda_metadata()->cuda_weights();
  cuda_boost_from_score_.Resize(1);
  SetCUDAMemory<double>(cuda_boost_from_score_.RawData(), 0, 1, __FILE__, __LINE__);
  cuda_sum_weights_.Resize(1);
  SetCUDAMemory<double>(cuda_sum_weights_.RawData(), 0, 1, __FILE__, __LINE__);
  // order-free exact accumulators for the init score's label and weight sums
  cuda_init_exact_sums_.Resize(2);
  cuda_init_pos_count_.Resize(1);
  nccl_init_weights_synced_ = false;
  SyncCUDALabelWeights();
}

void CUDABinaryLogloss::SyncCUDALabelWeights() const {
  if (label_weights_[0] != 1.0 || label_weights_[1] != 1.0) {
    cuda_label_weights_.Resize(2);
    CopyFromHostToCUDADevice<double>(cuda_label_weights_.RawData(), label_weights_, 2, __FILE__, __LINE__);
  } else {
    cuda_label_weights_.Clear();
  }
}

void CUDABinaryLogloss::RestoreInitLabelWeightsCUDA() const {
  RestoreInitLabelWeights();
  SyncCUDALabelWeights();
}

void CUDABinaryLogloss::ApplyCountedLabelWeightsCUDA(int64_t cnt_positive, int64_t cnt_negative,
                                                     bool is_full_init, const void* owner, uint64_t version) const {
  ApplyCountedLabelWeights(cnt_positive, cnt_negative, is_full_init, owner, version);
  if (is_full_init && nccl_communicator_ != nullptr) {
    nccl_init_weights_synced_ = true;
  }
  SyncCUDALabelWeights();
}

void CUDABinaryLogloss::UpdateRowMult(const uint8_t* host_row_mult,
                                      const uint8_t* cuda_row_mult,
                                      const void* owner,
                                      uint64_t version) const {
  if (!is_unbalance_) {
    return;
  }
  const bool is_unmasked = (host_row_mult == nullptr && cuda_row_mult == nullptr);
  if (is_unmasked && (nccl_communicator_ == nullptr || nccl_init_weights_synced_)) {
    if (!rm_is_full_dataset_) {
      RestoreInitLabelWeightsCUDA();
    }
    return;
  }
  if (!is_unmasked && owner != nullptr && !rm_is_full_dataset_ &&
      last_rm_owner_ == owner && last_rm_version_ == version) {
    return;
  }
  int64_t cnt_positive = 0;
  int64_t cnt_negative = 0;
  if (cuda_label_ != nullptr && (cuda_row_mult != nullptr || host_row_mult == nullptr)) {
    LaunchCountActivePosNegKernel(cuda_row_mult, &cnt_positive, &cnt_negative);
  } else {
    CountPosNegWithRowMult(host_row_mult, &cnt_positive, &cnt_negative);
    if (nccl_communicator_ != nullptr) {
      cnt_positive = NCCLAllReduce<int64_t>(cnt_positive, ncclInt64, ncclSum, nccl_communicator_);
      cnt_negative = NCCLAllReduce<int64_t>(cnt_negative, ncclInt64, ncclSum, nccl_communicator_);
    }
  }
  if (Network::num_machines() > 1) {
    std::vector<int64_t> counts = {cnt_positive, cnt_negative};
    counts = Network::GlobalSum(&counts);
    cnt_positive = counts[0];
    cnt_negative = counts[1];
  }
  ApplyCountedLabelWeightsCUDA(cnt_positive, cnt_negative, /*is_full_init=*/is_unmasked, owner, version);
}

CUDACrossEntropy::CUDACrossEntropy(const Config& config) : CUDAObjectiveInterface<CrossEntropy>(config) {}

CUDACrossEntropy::CUDACrossEntropy(const std::vector<std::string>& strs) : CUDAObjectiveInterface<CrossEntropy>(strs) {}

CUDACrossEntropy::~CUDACrossEntropy() {}

void CUDACrossEntropy::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<CrossEntropy>::Init(metadata, num_data);
  cuda_init_exact_sums_.Resize(2);
  cuda_init_exact_out_.Resize(2);
}

CUDACrossEntropyLambda::CUDACrossEntropyLambda(const Config& config)
    : CUDAObjectiveInterface<CrossEntropyLambda>(config) {}

CUDACrossEntropyLambda::CUDACrossEntropyLambda(const std::vector<std::string>& strs)
    : CUDAObjectiveInterface<CrossEntropyLambda>(strs) {}

CUDACrossEntropyLambda::~CUDACrossEntropyLambda() {}

void CUDACrossEntropyLambda::Init(const Metadata& metadata, data_size_t num_data) {
  CUDAObjectiveInterface<CrossEntropyLambda>::Init(metadata, num_data);
  cuda_init_exact_sums_.Resize(2);
  cuda_init_exact_out_.Resize(2);
}

}  // namespace Falcata

#endif  // USE_CUDA
