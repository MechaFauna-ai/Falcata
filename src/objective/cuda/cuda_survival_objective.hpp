/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_SURVIVAL_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_SURVIVAL_OBJECTIVE_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_objective_function.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <cstdint>
#include <string>
#include <vector>

#include "../survival_objective.hpp"

namespace Falcata {

class CUDASurvivalAFTLoss : public CUDAObjectiveInterface<SurvivalAFTLoss> {
 public:
  explicit CUDASurvivalAFTLoss(const Config& config);

  explicit CUDASurvivalAFTLoss(const std::vector<std::string>& strs);

  ~CUDASurvivalAFTLoss() override;

  void Init(const Metadata& metadata, data_size_t num_data) override;

  bool NeedConvertOutputCUDA() const override { return true; }

  CUDAOutputTransform GetCUDAOutputTransform(double* /*param*/) const override {
    return CUDAOutputTransform::kExp;
  }

  const double* ConvertOutputCUDA(const data_size_t num_data, const double* input, double* output) const override;

 protected:
  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const override;

  const label_t* cuda_label_upper_bound_ = nullptr;
};

class CUDASurvivalCoxLoss : public CUDAObjectiveInterface<SurvivalCoxLoss> {
 public:
  explicit CUDASurvivalCoxLoss(const Config& config);

  explicit CUDASurvivalCoxLoss(const std::vector<std::string>& strs);

  ~CUDASurvivalCoxLoss() override;

  void Init(const Metadata& metadata, data_size_t num_data) override;

  /*! \brief Configure global survival time-bucket risk-set synchronization for row-partitioned multi-GPU (NCCL). */
  void InitGlobalTimeGrid(const Metadata& global_metadata,
                          data_size_t global_num_data,
                          data_size_t local_start,
                          data_size_t local_num_data);

  bool use_global_time_grid() const { return use_global_time_grid_; }
  data_size_t num_global_times() const { return num_global_times_; }

  /*! \brief Host-accessible multi-rank building blocks (used by NCCL and multi-rank parity tests). */
  void ComputeLocalMaxAndNonFinite(const double* scores, double* out_local_max, double* out_local_nf) const;
  void ComputeLocalBucketW(const double* scores, double global_s_max, double global_nf,
                           std::vector<double>* out_local_W) const;
  void FinalizeGradientsFromGlobalW(const double* scores, double global_s_max, double global_nf,
                                    const std::vector<double>& global_W,
                                    score_t* gradients, score_t* hessians) const;

  bool NeedConvertOutputCUDA() const override { return true; }

  CUDAOutputTransform GetCUDAOutputTransform(double* /*param*/) const override {
    return CUDAOutputTransform::kExp;
  }

  const double* ConvertOutputCUDA(const data_size_t num_data, const double* input, double* output) const override;

 protected:
  void LaunchGetGradientsKernel(const double* scores, score_t* gradients, score_t* hessians) const override;

  void PrepareCUDACoxBuffers();
  void PrepareGlobalTimeGridBuffers();
  void EnsureNCCLCoxStream() const;
  void LaunchGlobalBucketFinalize(const double* scores, const double* d_s_max_nf, const double* d_global_W,
                                  score_t* gradients, score_t* hessians) const;

  CUDAVector<data_size_t> cuda_sort_order_;
  CUDAVector<data_size_t> cuda_tie_first_;
  CUDAVector<data_size_t> cuda_tie_last_;
  CUDAVector<double> cuda_sorted_w_;
  CUDAVector<double> cuda_sorted_event_w_;

  mutable CUDAVector<double> cuda_s_max_;
  mutable CUDAVector<double> cuda_exp_s_;
  mutable CUDAVector<double> cuda_rev_exp_s_;
  mutable CUDAVector<double> cuda_rev_risk_sum_;
  mutable CUDAVector<double> cuda_c12_in_;   // interleaved [c1, c2] as 2*N doubles (double2)
  mutable CUDAVector<double> cuda_c12_out_;  // interleaved [C1, C2] as 2*N doubles (double2)
  mutable CUDAVector<uint8_t> cuda_scan_tmp_;
  size_t scan_tmp_bytes_ = 0;

  // Global time-bucket risk-set buffers (active in row-partitioned multi-GPU NCCL mode).
  bool use_global_time_grid_ = false;
  data_size_t num_global_times_ = 0;
  std::vector<data_size_t> local_time_bucket_;
  std::vector<data_size_t> local_bucket_starts_;
  std::vector<data_size_t> local_bucket_rows_;
  std::vector<double> local_w_;
  std::vector<double> local_event_w_;
  std::vector<double> global_event_w_;

  CUDAVector<data_size_t> cuda_local_time_bucket_;
  CUDAVector<data_size_t> cuda_local_bucket_starts_;
  CUDAVector<data_size_t> cuda_local_bucket_rows_;
  CUDAVector<double> cuda_local_w_;
  CUDAVector<double> cuda_local_event_w_;
  CUDAVector<double> cuda_global_event_w_;
  mutable CUDAVector<double> cuda_global_block_max_;
  mutable CUDAVector<double> cuda_global_s_max_nf_;  // [0]=s_max, [1]=has_nonfinite (0.0 or 1.0)
  mutable CUDAVector<double> cuda_local_W_;
  mutable CUDAVector<double> cuda_global_W_;
  mutable CUDAVector<double> cuda_rev_W_;
  mutable CUDAVector<double> cuda_rev_R_;
  mutable CUDAVector<double> cuda_bucket_c12_in_;
  mutable CUDAVector<double> cuda_bucket_c12_out_;
  mutable CUDAVector<uint8_t> cuda_global_scan_tmp_;
  size_t global_scan_tmp_bytes_ = 0;

  mutable cudaStream_t nccl_cox_stream_ = nullptr;
  mutable cudaEvent_t nccl_ready_event_ = nullptr;
  mutable cudaEvent_t nccl_done_event_ = nullptr;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_SURVIVAL_OBJECTIVE_HPP_
