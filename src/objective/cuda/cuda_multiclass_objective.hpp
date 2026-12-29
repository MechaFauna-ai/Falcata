/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_MULTICLASS_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_MULTICLASS_OBJECTIVE_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_objective_function.hpp>

#include <memory>
#include <string>
#include <vector>

#include "cuda_binary_objective.hpp"

#include "../multi_label_objective.hpp"
#include "../multiclass_objective.hpp"

#define GET_GRADIENTS_BLOCK_SIZE_MULTICLASS (1024)

namespace Falcata {

class CUDAMulticlassSoftmax: public CUDAObjectiveInterface<MulticlassSoftmax> {
 public:
  explicit CUDAMulticlassSoftmax(const Config& config);

  explicit CUDAMulticlassSoftmax(const std::vector<std::string>& strs);

  ~CUDAMulticlassSoftmax();

  void Init(const Metadata& metadata, data_size_t num_data) override;

  CUDAOutputTransform GetCUDAOutputTransform(double* /*param*/) const override {
    return class_share_ ? CUDAOutputTransform::kOther : CUDAOutputTransform::kSoftmax;
  }

 private:
  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const;

  const double* LaunchConvertOutputCUDAKernel(const data_size_t num_data, const double* input, double* output) const;

  double* EnsureSoftmaxBuffer(const data_size_t num_rows) const;

  // CUDA memory, lazily allocated only when the scratch kernel or ConvertOutputCUDA runs
  mutable CUDAVector<double> cuda_softmax_buffer_;
};


class CUDAMulticlassOVA: public CUDAObjectiveInterface<MulticlassOVA> {
 public:
  explicit CUDAMulticlassOVA(const Config& config);

  explicit CUDAMulticlassOVA(const std::vector<std::string>& strs);

  void Init(const Metadata& metadata, data_size_t num_data) override;

  void UpdateRowMult(const uint8_t* host_row_mult,
                     const uint8_t* cuda_row_mult = nullptr,
                     const void* owner = nullptr,
                     uint64_t version = 0) const override;

  void SetNCCLInfo(
      ncclComm_t nccl_communicator,
      int nccl_gpu_rank,
      int local_gpu_rank,
      int gpu_device_id,
      data_size_t global_num_data) override;

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override;

  const double* ConvertOutputCUDA(const data_size_t num_data, const double* input, double* output) const override;

  double BoostFromScore(int class_id) const override {
    return cuda_binary_loss_[class_id]->BoostFromScore(0);
  }

  double BoostFromScoreWithRowMult(int class_id, const uint8_t* row_mult) const override {
    return cuda_binary_loss_[class_id]->BoostFromScoreWithRowMult(0, row_mult);
  }

  bool ClassNeedTrain(int class_id) const override {
    return cuda_binary_loss_[class_id]->ClassNeedTrain(0);
  }

  bool ClassNeedTrainWithRowMult(int class_id, const uint8_t* row_mult) const override {
    return cuda_binary_loss_[class_id]->ClassNeedTrainWithRowMult(0, row_mult);
  }

  ~CUDAMulticlassOVA();

  bool IsCUDAObjective() const override { return true; }

  bool GetPrecomputedGradMinMax(int class_id, ObjectiveFunction::CUDAPrecomputedGradMinMax* out) const override {
    if (class_id < 0 || class_id >= static_cast<int>(cuda_binary_loss_.size())) {
      return false;
    }
    return cuda_binary_loss_[class_id]->GetPrecomputedGradMinMax(0, out);
  }

  CUDAOutputTransform GetCUDAOutputTransform(double* param) const override {
    if (param != nullptr) {
      *param = sigmoid_;
    }
    return CUDAOutputTransform::kSigmoid;
  }

 private:
  void LaunchGetGradientsKernel(const double* /*scores*/, score_t* /*gradients*/, score_t* /*hessians*/) const {}

  void LaunchCountActiveClassHistKernel(const uint8_t* cuda_row_mult,
                                        std::vector<int64_t>* out_counts) const;

  const label_t* cuda_raw_label_ = nullptr;
  mutable CUDAVector<unsigned long long> cuda_active_class_counts_;  // NOLINT(runtime/int)
  mutable bool nccl_init_weights_synced_ = false;
  std::vector<std::unique_ptr<CUDABinaryLogloss>> cuda_binary_loss_;
};


class CUDAMultiLabelBinaryLogloss : public CUDAObjectiveInterface<MultiLabelBinaryLogloss> {
 public:
  explicit CUDAMultiLabelBinaryLogloss(const Config& config);

  explicit CUDAMultiLabelBinaryLogloss(const std::vector<std::string>& strs);

  ~CUDAMultiLabelBinaryLogloss() override;

  void Init(const Metadata& metadata, data_size_t num_data) override;

  bool SupportsSingleTargetCUDAGradient() const override { return true; }

  void LaunchSingleTargetCUDAGradient(
      int target_id, const double* target_score,
      score_t* target_grad, score_t* target_hess,
      bool write_hess, void* cuda_stream) const override;

  CUDAOutputTransform GetCUDAOutputTransform(double* param) const override {
    if (param != nullptr) {
      *param = sigmoid_;
    }
    return CUDAOutputTransform::kSigmoid;
  }

  void ZeroMissingLabelNoise(score_t* gradients) const override;

 private:
  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const override;

  const double* LaunchConvertOutputCUDAKernel(const data_size_t num_data, const double* input, double* output) const override;

  const int num_gpu_ = 1;
};


}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_MULTICLASS_OBJECTIVE_HPP_
