/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_METRIC_CUDA_CUDA_RANKING_BINARY_METRIC_HPP_
#define FALCATA_SRC_METRIC_CUDA_CUDA_RANKING_BINARY_METRIC_HPP_

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_metric.hpp>
#include <Falcata/cuda/cuda_utils.hu>

#include <cstddef>
#include <vector>

#include "../binary_metric.hpp"
#include "../multiclass_metric.hpp"

namespace Falcata {

/*!
 * \brief Reusable GPU workspace for exact tie-aware binary ROC-AUC, Average Precision (PR-AUC),
 *        and pairwise AUC-mu evaluation using CUB RadixSort + ReduceByKey + ExclusiveScan.
 *
 * Zero D2H score transfers in the normal finite-score path. Supports unweighted/weighted data,
 * contiguous or indexed validation subsets (e.g. CUDAEnsembleTrainer fold validation),
 * exact -0.0/+0.0 tie merging, independent positive/negative weight reductions (immune to
 * catastrophic cancellation), and optional nonfinite rejection.
 */
class CUDABinaryRankingWorkspace {
 public:
  CUDABinaryRankingWorkspace() = default;
  ~CUDABinaryRankingWorkspace() = default;

  CUDABinaryRankingWorkspace(const CUDABinaryRankingWorkspace&) = delete;
  CUDABinaryRankingWorkspace& operator=(const CUDABinaryRankingWorkspace&) = delete;

  /*! \brief Conservative device-memory estimate (bytes) for Reserve(n), including CUB scratch. */
  static size_t EstimateWorkspaceBytes(data_size_t n);

  /*! \brief Pre-allocate all device buffers (including CUB temp storage) for up to n rows. */
  void Reserve(data_size_t n, cudaStream_t stream = nullptr);

  /*! \brief Evaluate binary ROC-AUC (compute_ap=false) or Average Precision (compute_ap=true) on GPU.
   *
   * \param scores Device pointer to scores (length num_data if !scores_indexed, else indexed by indices[]).
   * \param labels Device pointer to labels (indexed by indices[] if indices != nullptr).
   * \param weights Optional device pointer to sample weights (indexed by indices[] if indices != nullptr).
   * \param indices Optional device pointer to n row indices (for CV fold subsets).
   * \param scores_indexed If true and indices != nullptr, index scores[indices[k]] as well;
   *                       if false, read scores[k] directly.
   * \param n Number of samples to evaluate.
   * \param sum_weights Unused when weights are reduced directly; retained for degenerate-sum checks.
   * \param compute_ap False -> ROC-AUC, True -> Average Precision.
   * \param stream CUDA stream (nullptr uses default stream 0).
   * \param out_had_nonfinite Set to true if any score was NaN (or nonfinite when reject_nonfinite=true).
   * \param zero_pos_is_zero If true, return 0.0 when total positive weight is 0 (for ensemble AP parity);
   *                         if false, return 1.0 (for standalone AUCMetric / AveragePrecisionMetric parity).
   * \param reject_nonfinite If true, treat +/-Inf as nonfinite alongside NaN (for ensemble AP/AUC parity).
   * \param clamp_perfect_ap If true, apply the exact perfect-ranking 1.0 shortcut and [0, 1] clamp
   *                         matching ComputeBinaryAveragePrecision().
   */
  double EvalBinary(const double* scores,
                    const label_t* labels,
                    const label_t* weights,
                    const data_size_t* indices,
                    bool scores_indexed,
                    data_size_t n,
                    double sum_weights,
                    bool compute_ap,
                    cudaStream_t stream = nullptr,
                    bool* out_had_nonfinite = nullptr,
                    bool zero_pos_is_zero = false,
                    bool reject_nonfinite = false,
                    bool clamp_perfect_ap = false);

  /*! \brief Evaluate one pairwise AUC-mu subproblem S[i][j] / (W_i * W_j) on GPU with exact
   *         CPU AucMuMetric kEpsilon (1e-15) near-tie clustering semantics.
   *
   * Sets *out_had_nonfinite = true if any projected distance is NaN or +/-Inf (caller falls back to CPU).
   */
  double EvalAucMuPair(const double* pair_dists,
                       const label_t* pair_is_i,
                       const label_t* pair_weights,
                       data_size_t n,
                       cudaStream_t stream = nullptr,
                       bool* out_had_nonfinite = nullptr);

 private:
  void EnsureCapacity(data_size_t n, cudaStream_t stream, bool need_auc_mu_extras);

  CUDAVector<uint64_t> keys_in_;
  CUDAVector<uint64_t> keys_sorted_;
  CUDAVector<uint64_t> unique_keys_;
  CUDAVector<uint32_t> idx_in_;
  CUDAVector<uint32_t> idx_sorted_;
  CUDAVector<double2> pairs_sorted_;
  CUDAVector<double2> group_sums_;
  CUDAVector<double2> group_prefix_;
  // Extra buffers used only by EvalAucMuPair for kEpsilon-adjacent cluster grouping.
  CUDAVector<double> dists_sorted_;
  CUDAVector<uint32_t> cluster_flags_;
  CUDAVector<uint32_t> cluster_ids_;
  CUDAVector<uint32_t> unique_cluster_ids_;
  CUDAVector<int> num_groups_dev_;
  CUDAVector<int> nonfinite_flag_dev_;
  CUDAVector<double> reduce_buf_;
  CUDAVector<double> final_out_dev_;
  CUDAVector<uint8_t> cub_temp_;
  size_t capacity_ = 0;
  size_t auc_mu_capacity_ = 0;
};

/*! \brief GPU-native Binary ROC-AUC metric (100% parity with AUCMetric). */
class CUDAAUCMetric : public CUDAMetricInterface<AUCMetric> {
 public:
  explicit CUDAAUCMetric(const Config& config);
  ~CUDAAUCMetric() override = default;
  void Init(const Metadata& metadata, data_size_t num_data) override;
  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  mutable CUDABinaryRankingWorkspace workspace_;
};

/*! \brief GPU-native Binary Average Precision (PR-AUC) metric (100% parity with AveragePrecisionMetric). */
class CUDAAveragePrecisionMetric : public CUDAMetricInterface<AveragePrecisionMetric> {
 public:
  explicit CUDAAveragePrecisionMetric(const Config& config);
  ~CUDAAveragePrecisionMetric() override = default;
  void Init(const Metadata& metadata, data_size_t num_data) override;
  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  mutable CUDABinaryRankingWorkspace workspace_;
};

/*! \brief GPU-native Multi-class AUC-mu metric (100% parity with AucMuMetric). */
class CUDAAucMuMetric : public CUDAMetricInterface<AucMuMetric> {
 public:
  explicit CUDAAucMuMetric(const Config& config);
  ~CUDAAucMuMetric() override = default;
  void Init(const Metadata& metadata, data_size_t num_data) override;
  std::vector<double> Eval(const double* score, const ObjectiveFunction* objective) const override;

 private:
  CUDAVector<data_size_t> cuda_sorted_data_idx_;
  mutable CUDAVector<double> cuda_curr_v_;
  mutable CUDAVector<double> cuda_pair_scores_;
  mutable CUDAVector<label_t> cuda_pair_labels_;
  mutable CUDAVector<label_t> cuda_pair_weights_;
  mutable CUDABinaryRankingWorkspace workspace_;
};

}  // namespace Falcata

#endif  // USE_CUDA

#endif  // FALCATA_SRC_METRIC_CUDA_CUDA_RANKING_BINARY_METRIC_HPP_
