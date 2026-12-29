/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_BINARY_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_BINARY_OBJECTIVE_HPP_

#ifdef USE_CUDA

#define GET_GRADIENTS_BLOCK_SIZE_BINARY (1024)

#include <Falcata/cuda/cuda_objective_function.hpp>
#include <Falcata/utils/exact_sum.h>

#include <string>
#include <vector>

#include "../binary_objective.hpp"
#include "../xentropy_objective.hpp"

namespace Falcata {

class CUDABinaryLogloss : public CUDAObjectiveInterface<BinaryLogloss> {
 public:
  explicit CUDABinaryLogloss(const Config& config);

  explicit CUDABinaryLogloss(const Config& config, const int ova_class_id);

  explicit CUDABinaryLogloss(const std::vector<std::string>& strs);

  ~CUDABinaryLogloss();

  void Init(const Metadata& metadata, data_size_t num_data) override;

  void UpdateRowMult(const uint8_t* host_row_mult,
                     const uint8_t* cuda_row_mult = nullptr,
                     const void* owner = nullptr,
                     uint64_t version = 0) const override;

  void RestoreInitLabelWeightsCUDA() const;

  void ApplyCountedLabelWeightsCUDA(int64_t cnt_positive, int64_t cnt_negative,
                                    bool is_full_init, const void* owner, uint64_t version) const;

  bool NeedConvertOutputCUDA() const override { return true; }

  CUDAOutputTransform GetCUDAOutputTransform(double* param) const override {
    if (param != nullptr) {
      *param = sigmoid_;
    }
    return CUDAOutputTransform::kSigmoid;
  }

 private:
  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const override;

  double LaunchCalcInitScoreKernel(const int class_id) const override;

  const double* LaunchConvertOutputCUDAKernel(const data_size_t num_data, const double* input, double* output) const override;

  void LaunchResetOVACUDALabelKernel() const;

  void LaunchCountActivePosNegKernel(const uint8_t* cuda_row_mult,
                                     int64_t* out_pos, int64_t* out_neg) const;

  void SyncCUDALabelWeights() const;

  // CUDA memory, held by other objects
  const label_t* cuda_label_;
  CUDAVector<label_t> cuda_ova_label_;
  const label_t* cuda_weights_;

  // CUDA memory, held by this object
  CUDAVector<double> cuda_boost_from_score_;
  CUDAVector<double> cuda_sum_weights_;
  // order-free exact accumulators for the init score's label and weight sums
  CUDAVector<ExactDoubleAccum> cuda_init_exact_sums_;
  CUDAVector<unsigned long long> cuda_init_pos_count_;  // NOLINT(runtime/int)
  mutable CUDAVector<unsigned long long> cuda_active_counts_;  // NOLINT(runtime/int)
  mutable CUDAVector<double> cuda_label_weights_;
  mutable bool nccl_init_weights_synced_ = false;
  const int ova_class_id_ = -1;
};

class CUDACrossEntropy : public CUDAObjectiveInterface<CrossEntropy> {
 public:
  explicit CUDACrossEntropy(const Config& config);

  explicit CUDACrossEntropy(const std::vector<std::string>& strs);

  ~CUDACrossEntropy();

  void Init(const Metadata& metadata, data_size_t num_data) override;

  bool NeedConvertOutputCUDA() const override { return true; }

  CUDAOutputTransform GetCUDAOutputTransform(double* param) const override {
    if (param != nullptr) {
      *param = 1.0;
    }
    return CUDAOutputTransform::kSigmoid;
  }

 private:
  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const override;

  double LaunchCalcInitScoreKernel(const int class_id) const override;

  const double* LaunchConvertOutputCUDAKernel(const data_size_t num_data, const double* input, double* output) const override;

  CUDAVector<ExactDoubleAccum> cuda_init_exact_sums_;
  CUDAVector<double> cuda_init_exact_out_;
};

class CUDACrossEntropyLambda : public CUDAObjectiveInterface<CrossEntropyLambda> {
 public:
  explicit CUDACrossEntropyLambda(const Config& config);

  explicit CUDACrossEntropyLambda(const std::vector<std::string>& strs);

  ~CUDACrossEntropyLambda();

  void Init(const Metadata& metadata, data_size_t num_data) override;

  bool NeedConvertOutputCUDA() const override { return true; }

 private:
  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const override;

  double LaunchCalcInitScoreKernel(const int class_id) const override;

  const double* LaunchConvertOutputCUDAKernel(const data_size_t num_data, const double* input, double* output) const override;

  CUDAVector<ExactDoubleAccum> cuda_init_exact_sums_;
  CUDAVector<double> cuda_init_exact_out_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_BINARY_OBJECTIVE_HPP_
