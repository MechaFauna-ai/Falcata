/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifndef FALCATA_SRC_OBJECTIVE_CUDA_CUDA_RANK_OBJECTIVE_HPP_
#define FALCATA_SRC_OBJECTIVE_CUDA_CUDA_RANK_OBJECTIVE_HPP_

#ifdef USE_CUDA

#define NUM_QUERY_PER_BLOCK (10)

#include <Falcata/cuda/cuda_objective_function.hpp>
#include <Falcata/utils/threading.h>

#include <fstream>
#include <string>
#include <vector>

#include "../rank_objective.hpp"

namespace Falcata {

#if defined(__CUDACC__)
// Exact integer fast path for 2^l - g: CUDA libdevice pow(2.0, double(k)) is bit-exact for
// integer k in [0, 10] (covering standard LTR relevance grades 0..5) while k in {11, 21, 29}
// can differ by 1 ULP from exact 2^k on CUDA libdevice; capping the fast path at 10 preserves
// 100% bit-identity with pow() for every possible label value.
__device__ __forceinline__ double CUDAPhi(const label_t l, double g) {
  if (l >= static_cast<label_t>(0) && l <= static_cast<label_t>(10)) {
    const unsigned int k = static_cast<unsigned int>(l);
    if (static_cast<label_t>(k) == l) {
      return static_cast<double>(1u << k) - g;
    }
  }
  return pow(2.0, static_cast<double>(l)) - g;
}
#endif

/*! \brief Device copies of the CPU lambdarank objective's lookup tables, passed to every gradient kernel by value:
 *  the sigmoid table LambdarankNDCG::GetSigmoid reads (with its bounds and index factor) and the pair discounts
 *  1 / log2(2 + rank) of DCGCalculator::GetDiscount, so a pair's lambda is the CPU's to the bit */
struct LambdarankLambdaTables {
  const double* sigmoid_table;
  double min_sigmoid_input;
  double max_sigmoid_input;
  double sigmoid_table_idx_factor;
  size_t sigmoid_bins;
  const double* discount;
};

template <typename HOST_OBJECTIVE>
class CUDALambdaRankObjectiveInterface : public CUDAObjectiveInterface<HOST_OBJECTIVE> {
 public:
  explicit CUDALambdaRankObjectiveInterface(const Config& config): CUDAObjectiveInterface<HOST_OBJECTIVE>(config) {}

  explicit CUDALambdaRankObjectiveInterface(const std::vector<std::string>& strs): CUDAObjectiveInterface<HOST_OBJECTIVE>(strs) {}

  ~CUDALambdaRankObjectiveInterface() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    CUDAObjectiveInterface<HOST_OBJECTIVE>::Init(metadata, num_data);

    const int num_threads = OMP_NUM_THREADS();
    std::vector<data_size_t> thread_max_num_items_in_query(num_threads, 0);
    Threading::For<data_size_t>(0, this->num_queries_, 1,
      [this, &thread_max_num_items_in_query] (int thread_index, data_size_t start, data_size_t end) {
        for (data_size_t query_index = start; query_index < end; ++query_index) {
          const data_size_t query_item_count = this->query_boundaries_[query_index + 1] - this->query_boundaries_[query_index];
          if (query_item_count > thread_max_num_items_in_query[thread_index]) {
            thread_max_num_items_in_query[thread_index] = query_item_count;
          }
        }
      });
    data_size_t max_items_in_query = 0;
    for (int thread_index = 0; thread_index < num_threads; ++thread_index) {
      if (thread_max_num_items_in_query[thread_index] > max_items_in_query) {
        max_items_in_query = thread_max_num_items_in_query[thread_index];
      }
    }
    max_items_in_query_aligned_ = 1;
    --max_items_in_query;
    while (max_items_in_query > 0) {
      max_items_in_query >>= 1;
      max_items_in_query_aligned_ <<= 1;
    }
    if (this->NeedsGlobalSortIndices() && max_items_in_query_aligned_ > 2048) {
      cuda_item_indices_buffer_.Resize(static_cast<size_t>(metadata.query_boundaries()[metadata.num_queries()]));
    } else {
      cuda_item_indices_buffer_.Clear();
    }
    this->cuda_labels_ = metadata.cuda_metadata()->cuda_label();
    cuda_query_boundaries_ = metadata.cuda_metadata()->cuda_query_boundaries();
    cuda_positions_ = metadata.cuda_metadata()->cuda_positions();
    if (this->SupportsPositionDebiasing() && this->num_position_ids_ > 0 && cuda_positions_ == nullptr) {
      Log::Fatal("Dataset has position metadata (%d unique positions) but CUDA positions buffer is null.",
                 this->num_position_ids_);
    }
    if (this->SupportsPositionDebiasing() && this->num_position_ids_ > 0 && cuda_positions_ != nullptr) {
      cuda_pos_biases_.Resize(static_cast<size_t>(this->num_position_ids_));
      SetCUDAMemory<label_t>(cuda_pos_biases_.RawData(), 0, static_cast<size_t>(this->num_position_ids_),
                             __FILE__, __LINE__);
      cuda_adjusted_scores_.Resize(static_cast<size_t>(num_data));
      cuda_pos_first_deriv_.Resize(static_cast<size_t>(this->num_position_ids_));
      cuda_pos_second_deriv_.Resize(static_cast<size_t>(this->num_position_ids_));
      cuda_pos_counts_.Resize(static_cast<size_t>(this->num_position_ids_));
    } else {
      cuda_pos_biases_.Clear();
      cuda_adjusted_scores_.Clear();
      cuda_pos_first_deriv_.Clear();
      cuda_pos_second_deriv_.Clear();
      cuda_pos_counts_.Clear();
    }
  }

 protected:
  // CUDA memory, held by this object
  CUDAVector<int> cuda_item_indices_buffer_;
  mutable CUDAVector<label_t> cuda_pos_biases_;
  mutable CUDAVector<double> cuda_adjusted_scores_;
  mutable CUDAVector<double> cuda_pos_first_deriv_;
  mutable CUDAVector<double> cuda_pos_second_deriv_;
  mutable CUDAVector<int> cuda_pos_counts_;

  // CUDA memory, held by other objects
  const data_size_t* cuda_query_boundaries_;
  const data_size_t* cuda_positions_ = nullptr;

  // Host memory
  int max_items_in_query_aligned_;
};


class CUDALambdarankNDCG: public CUDALambdaRankObjectiveInterface<LambdarankNDCG> {
 public:
  explicit CUDALambdarankNDCG(const Config& config);

  explicit CUDALambdarankNDCG(const std::vector<std::string>& strs);

  void Init(const Metadata& mdtadata, data_size_t num_data) override;

  ~CUDALambdarankNDCG();

  void LaunchGetGradientsOnStream(const double* score, score_t* gradients, score_t* hessians,
                                  cudaStream_t stream) const;

 private:
  void LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const override;

  // CUDA memory, held by this object
  CUDAVector<double> cuda_inverse_max_dcgs_;
  CUDAVector<double> cuda_label_gain_;
  CUDAVector<double> cuda_sigmoid_table_;
  CUDAVector<double> cuda_discount_;
  LambdarankLambdaTables lambda_tables_;

  // When true, the gradient kernel runs on a deterministic code path that
  // avoids order-dependent atomicAdd_block accumulation.
  bool deterministic_ = false;
};


class CUDARankXENDCG : public CUDALambdaRankObjectiveInterface<RankXENDCG> {
 public:
  explicit CUDARankXENDCG(const Config& config);

  explicit CUDARankXENDCG(const std::vector<std::string>& strs);

  ~CUDARankXENDCG();

  void Init(const Metadata& metadata, data_size_t num_data) override;

  void LaunchGetGradientsOnStream(const double* score, score_t* gradients, score_t* hessians,
                                  cudaStream_t stream) const;

 protected:
  void LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const;

  /*! \brief the per-query generator states (the x of CPU Random), seeded seed_ + q like RankXENDCG's rands_ and
   *  advanced by the query size every iteration inside the fused gradient kernel */
  CUDAVector<uint32_t> cuda_query_rand_states_;
  CUDAVector<double> cuda_params_buffer_;
};


class CUDAQuerySoftMax : public CUDALambdaRankObjectiveInterface<QuerySoftMax> {
 public:
  explicit CUDAQuerySoftMax(const Config& config);

  explicit CUDAQuerySoftMax(const std::vector<std::string>& strs);

  ~CUDAQuerySoftMax();

  void Init(const Metadata& metadata, data_size_t num_data) override;

  void LaunchGetGradientsOnStream(const double* score, score_t* gradients, score_t* hessians,
                                  cudaStream_t stream) const;

 protected:
  void LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const override;

  // FP64 scratch buffer for exp(beta * s - max) when max query length > 2048.
  mutable CUDAVector<double> cuda_exp_buffer_;
};


class CUDAYetiRank : public CUDALambdaRankObjectiveInterface<YetiRank> {
 public:
  explicit CUDAYetiRank(const Config& config);

  explicit CUDAYetiRank(const std::vector<std::string>& strs);

  ~CUDAYetiRank();

  void Init(const Metadata& metadata, data_size_t num_data) override;

  void LaunchGetGradientsOnStream(const double* score, score_t* gradients, score_t* hessians,
                                  cudaStream_t stream) const;

 protected:
  void LaunchGetGradientsKernel(const double* score, score_t* gradients, score_t* hessians) const override;

  CUDAVector<uint32_t> cuda_query_rand_states_;
  CUDAVector<double> cuda_decay_powers_;
  // FP64 accumulators allocated when max query length > 1024; perturbed scores when > 2048.
  mutable CUDAVector<double> cuda_acc_g_;
  mutable CUDAVector<double> cuda_acc_h_;
  mutable CUDAVector<double> cuda_perturbed_scores_;
  mutable CUDAVector<uint8_t> cuda_query_nonfinite_;
};


}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_OBJECTIVE_CUDA_CUDA_RANK_OBJECTIVE_HPP_
