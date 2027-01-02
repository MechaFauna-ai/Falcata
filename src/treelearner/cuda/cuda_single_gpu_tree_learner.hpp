/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_SINGLE_GPU_TREE_LEARNER_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_SINGLE_GPU_TREE_LEARNER_HPP_

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifdef USE_CUDA

#include <Falcata/cuda/cuda_device_tree_reason.hpp>
#include <Falcata/cuda/cuda_exact_sum.hu>
#include <Falcata/cuda/cuda_tree.hpp>

#include "cuda_leaf_splits.hpp"
#include "cuda_feature_parallel.hpp"
#include "cuda_histogram_constructor.hpp"
#include "cuda_data_partition.hpp"
#include "cuda_best_split_finder.hpp"
#include "cuda_device_levels.hpp"
#include "cuda_honest_tree.hpp"
#include "cuda_linear_gram_ozaki2.hpp"

#include "cuda_gradient_discretizer.hpp"
#include "cuda_era_tree.hpp"
#include "cuda_piecewise_linear_tree.hpp"
#include "cuda_oblivious_tree.hpp"
#include "cuda_oblivious_vector_tree.hpp"
#include "cuda_sparse_oblique.hpp"
#include "cuda_wide_tree_learner.hpp"
#include "../serial_tree_learner.h"
#include "../vector_leaf_reg.hpp"

namespace Falcata {

struct CUDASelectiveR3Config;

#define CUDA_SINGLE_GPU_TREE_LEARNER_BLOCK_SIZE (1024)

class CUDASingleGPUTreeLearner: public SerialTreeLearner, public NCCLInfo {
#ifdef FALCATA_WHOLE_MAP_ONLY_FAULT_TEST
  friend struct WholeMapOnlyFaultPeer;
#endif

 public:
  explicit CUDASingleGPUTreeLearner(const Config* config, const bool boosting_on_cuda);

  ~CUDASingleGPUTreeLearner();

  void Init(const Dataset* train_data, bool is_constant_hessian) override;

  void ResetTrainingData(const Dataset* train_data,
                         bool is_constant_hessian) override;

  void ResetIsConstantHessian(bool is_constant_hessian) override;

  void ResetTrainFieldDependentState() override;

  void InvalidateGradientCaches() override;

  void SetQuantRareClassRowMult(const uint8_t* row_mult, data_size_t num_data) override;

  /*! \brief Override rare-class binary detection for a batched CUDA ensemble member (-1 clears override). */
  void SetQuantRareClassOverride(int8_t rare_override);

  Tree* Train(const score_t* gradients, const score_t *hessians, bool is_first_tree) override;

  void SetBaggingData(const Dataset* subset, const data_size_t* used_indices, data_size_t num_data) override;

  /*! \brief Under NCCL data-parallel row bagging, record the global in-bag row count across all ranks. */
  void SetNCCLGlobalBagCount(data_size_t global_bag_cnt) { nccl_global_bag_cnt_ = global_bag_cnt; }

  /*! \brief Under NCCL row_mult, record the global active (row_mult > 0) row count and binary extreme-imbalance flag (-1 = unset). */
  void SetQuantGlobalActiveRows(data_size_t global_active_rows, int8_t global_binary_imbalanced = -1) {
    quant_global_active_rows_ = global_active_rows;
    quant_global_binary_imbalanced_ = global_binary_imbalanced;
  }

  void AddPredictionToScore(const Tree* tree, double* out_score) const override;

  void RestoreBagOrder() override;

  const int* CUDATrainingLeafMap() const override;

  bool IsWideColParallelMode() const override {
    return wide_mode_requested_ || cuda_wide_tree_learner_ != nullptr;
  }

  void RenewTreeOutput(Tree* tree, const ObjectiveFunction* obj, std::function<double(const label_t*, int)> residual_getter,
                       data_size_t total_num_data, const data_size_t* bag_indices, data_size_t bag_cnt, const double* train_score) const override;

  void RenewTreeOutputForClass(int class_id, Tree* tree, const ObjectiveFunction* obj,
                               std::function<double(const label_t*, int)> residual_getter,
                               data_size_t total_num_data, const data_size_t* bag_indices,
                               data_size_t bag_cnt, const double* train_score) const override;

  void SetRenewalRowMask(const uint8_t* host_row_mult, const uint8_t* cuda_row_mult) const override {
    renewal_host_row_mult_ = host_row_mult;
    renewal_cuda_row_mult_ = cuda_row_mult;
  }

  void SetSkipRenewalHostSync(bool skip) const override {
    skip_renewal_host_sync_ = skip;
  }

  void RenewTreeOutputVector(Tree* tree, const ObjectiveFunction* obj,
                             const double* train_score) const override;

  void RenewTreeOutputBreimanBinary(Tree* tree,
                                    const label_t* labels,
                                    const label_t* weights,
                                    const uint8_t* row_mult,
                                    double prior,
                                    double alpha,
                                    double sigmoid,
                                    double label_w_neg,
                                    double label_w_pos,
                                    data_size_t total_num_data,
                                    const data_size_t* bag_indices,
                                    data_size_t bag_cnt,
                                    const uint8_t* cuda_row_mult = nullptr,
                                    const Metadata* label_meta_override = nullptr) const override;

  void ComputePGBMLeafVariance(Tree* tree) const override;

  void ResetConfig(const Config* config) override;

  void SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask) override;

  Tree* FitByExistingTree(const Tree* old_tree, const score_t* gradients, const score_t* hessians) const override;

  Tree* FitByExistingTree(const Tree* old_tree, const std::vector<int>& leaf_pred,
                          const score_t* gradients, const score_t* hessians) const override;

  Tree* FitBySharedLeaves(const Tree* old_tree, RefitLeaves* leaves, int tree_index,
                          const score_t* gradients, const score_t* hessians) const override;

  void ResetBoostingOnGPU(const bool boosting_on_gpu) override;

  void SetNCCLInfo(
    ncclComm_t nccl_communicator,
    int nccl_gpu_rank,
    int local_gpu_rank,
    int gpu_device_id,
    data_size_t global_num_data) override;

  bool LabelsChangeHistogramLayout() override;

  void SetPrecomputedGradMinMax(
    const score_t* grad_min_blocks, const score_t* grad_max_blocks,
    const score_t* hess_min_blocks, const score_t* hess_max_blocks,
    const score_t* for_gradients, const score_t* for_hessians,
    data_size_t num_data, int num_blocks, int plane) override {
    if (cuda_gradient_discretizer_ != nullptr && plane >= 0 && plane < std::max(1, vec_num_targets_)) {
      cuda_gradient_discretizer_->SetPrecomputedBlockMinMax(
        grad_min_blocks, grad_max_blocks, hess_min_blocks, hess_max_blocks,
        for_gradients, for_hessians, num_data, num_blocks, plane);
    }
  }

  /*! \brief enable feature-parallel multi-GPU: this learner constructs and
   *  searches only inner features with index %% num_ranks == rank; per-level
   *  winners are merged host-side through the shared state. Mutually
   *  exclusive with SetNCCLInfo (no communicator, full data per rank). */
  void SetFeatureParallel(int rank, int num_ranks, FeatureParallelMergeState* state, int gpu_device_id = -1) {
    fp_rank_ = rank;
    fp_num_ranks_ = num_ranks;
    fp_merge_state_ = state;
    if (gpu_device_id >= 0) {
      gpu_device_id_ = gpu_device_id;
    }
  }

  bool NonquantClassicFallback() const {
    return cuda_histogram_constructor_ != nullptr && cuda_histogram_constructor_->NonquantClassicFallback();
  }

  void ForceNonquantClassicFallback() {
    if (cuda_histogram_constructor_ != nullptr) {
      cuda_histogram_constructor_->ForceNonquantClassicFallback();
    }
  }

  // ---- cuda_plan key forest_batched: this learner grows trees of a random forest alongside other learners, one tree
  // per host thread (CUDAForestTrainer) ----
  /*! \brief Before Init: mark the learner a forest slot. With private_column_view the per-tree column views go to a
   *  view of the dataset's columns of its own (CUDAColumnData::InitViewOf) instead of the dataset's, which the
   *  booster's own learner (slot 0) keeps; with row_data_source the bin matrix (CUDARowData) is that learner's,
   *  not a copy; no compact prefill, no graph loop (its stream capture would forbid the other threads' API calls). */
  void EnableForestSlot(bool private_column_view, const CUDASingleGPUTreeLearner* row_data_source = nullptr) {
    forest_slot_ = true;
    forest_private_column_view_ = private_column_view;
    forest_row_data_source_ = row_data_source;
  }
  /*! \brief A forest slot beside the booster's learner grows every tree on the device (Train never takes the host
   *  loop): its Init skips the host rows, ordered gradients and histogram cache (SerialTreeLearner::Init) */
  bool HostGrowthStateUnused() const override { return forest_slot_ && forest_row_data_source_ != nullptr; }
  // ---- cuda_plan key multiclass_concurrent: single-host-thread multi-stream concurrent multiclass rounds ----
  /*! \brief Before Init: mark a secondary multiclass slot. Shares immutable CUDARowData and slot 0's quant_ef
   *  residual buffer, and uses a private CUDAColumnData::InitViewOf, without disabling device_tree or
   *  device_level_graph (unlike multi-thread forest slots). */
  void EnableMulticlassSlot(bool private_column_view, CUDASingleGPUTreeLearner* source = nullptr) {
    forest_private_column_view_ = private_column_view;
    forest_row_data_source_ = source;
    multiclass_ef_source_ = source;
  }
  /*! \brief Before Init: mark an ensemble slot. Shares immutable CUDARowData from source (when non-null) and uses
   *  a private CUDAColumnData::InitViewOf, while keeping per-slot quant_ef residuals independent across members. */
  void EnableEnsembleSlot(bool private_column_view, CUDASingleGPUTreeLearner* source = nullptr) {
    forest_private_column_view_ = private_column_view;
    forest_row_data_source_ = source;
    multiclass_ef_source_ = nullptr;
  }
  /*! \brief Before Init: mark learner as belonging to a multi-GPU ensemble worker thread so
   *  Init/Train skip mutating process-global FalcataPlan / FP32 flags (resolved once on caller thread).
   *  When shared_gpu is true (multiple worker shards sharing one physical GPU), disable CUDA graph
   *  capture so concurrent host threads cannot collide between blocking-stream capture and stream 0. */
  void SetMultiGPUEnsembleShard(bool enabled, bool shared_gpu = false) {
    multigpu_ensemble_shard_ = enabled;
    disable_device_level_graph_ = shared_gpu;
    if (shared_gpu) {
      device_level_graph_disabled_ = true;
    }
  }
  /*! \brief Size (in bytes/int8 elements) of this slot's discretizer error-feedback buffer (0 if disabled). */
  size_t DiscretizerErrorFeedbackSize() const {
    return (cuda_gradient_discretizer_ != nullptr) ? cuda_gradient_discretizer_->ef_residuals_size() : 0;
  }
  /*! \brief Bind this slot's discretizer to a member-owned error-feedback buffer (zero-copy view, preserves
   *  per-class slices across class-parallel slots and slot migrations). */
  void BindDiscretizerErrorFeedbackView(int8_t* ptr, const size_t size) {
    if (cuda_gradient_discretizer_ != nullptr && ptr != nullptr && size > 0) {
      cuda_gradient_discretizer_->BindErrorFeedbackView(ptr, size);
    }
  }
  /*! \brief Zero private error-feedback residuals when reusing an ensemble slot for a new wave member. */
  void ResetDiscretizerErrorFeedback(cudaStream_t stream = nullptr) {
    if (cuda_gradient_discretizer_ != nullptr &&
        cuda_gradient_discretizer_->ef_residuals_data() != nullptr &&
        cuda_gradient_discretizer_->ef_residuals_size() > 0) {
      CUDASUCCESS_OR_FATAL(cudaMemsetAsync(
          cuda_gradient_discretizer_->ef_residuals_data(), 0,
          cuda_gradient_discretizer_->ef_residuals_size() * sizeof(int8_t), stream));
    }
  }
  /*! \brief Copy private error-feedback residuals device-to-device for retry snapshots (zero host transfer). */
  void SaveDiscretizerErrorFeedbackDevice(CUDAVector<int8_t>* out, cudaStream_t stream = nullptr) const {
    if (cuda_gradient_discretizer_ != nullptr &&
        cuda_gradient_discretizer_->ef_residuals_data() != nullptr &&
        cuda_gradient_discretizer_->ef_residuals_size() > 0 &&
        (tree_count_ > 0 || cuda_gradient_discretizer_->iteration() > 0)) {
      const size_t n = cuda_gradient_discretizer_->ef_residuals_size();
      out->Resize(n);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          out->RawData(), cuda_gradient_discretizer_->ef_residuals_data(),
          n * sizeof(int8_t), cudaMemcpyDeviceToDevice, stream));
    } else {
      out->Clear();
    }
  }
  /*! \brief Restore private error-feedback residuals device-to-device (or zero if snapshot is empty). */
  void RestoreDiscretizerErrorFeedbackDevice(const CUDAVector<int8_t>& in, cudaStream_t stream = nullptr) {
    if (cuda_gradient_discretizer_ != nullptr &&
        cuda_gradient_discretizer_->ef_residuals_data() != nullptr &&
        cuda_gradient_discretizer_->ef_residuals_size() > 0) {
      const size_t n = cuda_gradient_discretizer_->ef_residuals_size();
      if (in.Size() == n) {
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
            cuda_gradient_discretizer_->ef_residuals_data(), in.RawDataReadOnly(),
            n * sizeof(int8_t), cudaMemcpyDeviceToDevice, stream));
      } else {
        ResetDiscretizerErrorFeedback(stream);
      }
    }
  }
  /*! \brief Copy private error-feedback residuals from device to host before switching an ensemble slot's owner. */
  void SaveDiscretizerErrorFeedback(std::vector<int8_t>* out, cudaStream_t stream = nullptr) const {
    if (cuda_gradient_discretizer_ != nullptr &&
        cuda_gradient_discretizer_->ef_residuals_data() != nullptr &&
        cuda_gradient_discretizer_->ef_residuals_size() > 0) {
      const size_t n = cuda_gradient_discretizer_->ef_residuals_size();
      out->resize(n);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          out->data(), cuda_gradient_discretizer_->ef_residuals_data(),
          n * sizeof(int8_t), cudaMemcpyDeviceToHost, stream));
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);
    } else {
      out->clear();
    }
  }
  /*! \brief Restore private error-feedback residuals from host (or zero if empty) when resuming an ensemble member. */
  void RestoreDiscretizerErrorFeedback(const std::vector<int8_t>& in, cudaStream_t stream = nullptr) {
    if (cuda_gradient_discretizer_ != nullptr &&
        cuda_gradient_discretizer_->ef_residuals_data() != nullptr &&
        cuda_gradient_discretizer_->ef_residuals_size() > 0) {
      const size_t n = cuda_gradient_discretizer_->ef_residuals_size();
      if (in.size() == n) {
        CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
            cuda_gradient_discretizer_->ef_residuals_data(), in.data(),
            n * sizeof(int8_t), cudaMemcpyHostToDevice, stream));
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
      } else {
        ResetDiscretizerErrorFeedback(stream);
      }
    }
  }
  /*! \brief Snapshot of per-model CEGB coupled/lazy usage state for ensemble slot isolation/migration. */
  struct CEGBHistorySnapshot {
    bool valid = false;
    std::vector<int8_t> leafwise_used_features;
    std::vector<uint32_t> leafwise_lazy_bitset;
    ObliviousCEGBState::Snapshot oblivious;
  };

  bool HasCEGBState() const {
    return (cuda_best_split_finder_ != nullptr && cuda_best_split_finder_->HasCEGBState()) ||
           (cuda_oblivious_trainer_ != nullptr && cuda_oblivious_trainer_->HasCEGBState());
  }

  void SaveCEGBHistory(CEGBHistorySnapshot* out, cudaStream_t stream = nullptr) const {
    *out = CEGBHistorySnapshot{};
    if (!HasCEGBState()) {
      return;
    }
    out->valid = true;
    if (cuda_best_split_finder_ != nullptr && cuda_best_split_finder_->HasCEGBState()) {
      cuda_best_split_finder_->SaveCEGBHistory(&out->leafwise_used_features, &out->leafwise_lazy_bitset, stream);
    }
    if (cuda_oblivious_trainer_ != nullptr && cuda_oblivious_trainer_->HasCEGBState()) {
      out->oblivious = cuda_oblivious_trainer_->SaveCEGBSnapshot();
    }
  }

  void RestoreCEGBHistory(const CEGBHistorySnapshot& in, cudaStream_t stream = nullptr) {
    if (!in.valid) {
      ClearCEGBHistory(stream);
      return;
    }
    if (cuda_best_split_finder_ != nullptr && cuda_best_split_finder_->HasCEGBState()) {
      cuda_best_split_finder_->RestoreCEGBHistory(in.leafwise_used_features, in.leafwise_lazy_bitset, stream);
    }
    if (cuda_oblivious_trainer_ != nullptr && cuda_oblivious_trainer_->HasCEGBState()) {
      cuda_oblivious_trainer_->RestoreCEGBSnapshot(in.oblivious);
    }
  }

  void ClearCEGBHistory(cudaStream_t stream = nullptr) {
    if (cuda_best_split_finder_ != nullptr && cuda_best_split_finder_->HasCEGBState()) {
      cuda_best_split_finder_->ClearCEGBHistory(stream);
    }
    if (cuda_oblivious_trainer_ != nullptr && cuda_oblivious_trainer_->HasCEGBState()) {
      cuda_oblivious_trainer_->ClearCEGBHistory();
    }
  }

  void SyncCEGBUsedFeatures(const std::vector<int>& used_real_features,
                            bool reset_existing) override {
    SerialTreeLearner::SyncCEGBUsedFeatures(used_real_features, reset_existing);
    if (cuda_best_split_finder_ != nullptr) {
      cuda_best_split_finder_->SyncCEGBUsedFeatures(used_real_features, reset_existing);
    }
    if (cuda_oblivious_trainer_ != nullptr) {
      cuda_oblivious_trainer_->SyncCEGBUsedFeatures(used_real_features, reset_existing);
    }
  }

  /*! \brief Update the discretizer's stochastic-rounding seed when switching an ensemble slot's owner. */
  void SetDiscretizerRandomSeed(const int seed) {
    if (cuda_gradient_discretizer_ != nullptr) {
      cuda_gradient_discretizer_->SetRandomSeed(seed);
    }
  }
  void ResetAfterFailedFirstIter() override;
  /*! \brief Lightweight member-switch rebind when two members share an identical tree-learner config key:
   *  clears per-chain prefill/leaf hints, rebinds config_ and col_sampler_ (refreshing feature_fraction_seed),
   *  and keeps histogram/partition allocations and captured CUDA graphs hot across same-family folds. */
  void RebindSameShapeConfig(const Config* config) {
    InvalidatePrefillMeta();
    last_tree_num_leaves_ = 0;
    seq_eval_deferred_leaf_map_ = false;
    seq_eval_deferred_num_leaves_ = 0;
    if (cuda_data_partition_ != nullptr) {
      cuda_data_partition_->EnsureLevelPartitioned();
      cuda_data_partition_->SetLeafMapZeroDead(false);
    }
    const Config* prev_config = config_;
    std::unique_ptr<Config> old_rare_holder = std::move(rare_step_config_);
    base_config_ = config;
    config_ = config;
    SyncRareBinaryStepLimitConfig(rare_binary_override_active_, /*refresh_subcomponents=*/true,
                                  prev_config);
    col_sampler_.SetConfig(config_);
  }
  /*! \brief Redirect this learner's subcomponents onto a private non-blocking execution stream and tree stream. */
  void EnableMulticlassStream();
  /*! \brief Restore this learner's subcomponents to their default streams. */
  void DisableMulticlassStream();
  /*! \brief No-throw stream restoration for trainer destructors. */
  void DisableMulticlassStreamNoThrow() noexcept;
  /*! \brief Permanently disable pointer-keyed RF count-hist caching on slots whose gradient buffers
   *  are overwritten across members or dynamic bags (e.g. CUDAEnsembleTrainer). */
  void DisableCountHistCache() { count_hist_cache_.reset(); }
  /*! \brief Whether this learner's data layout and config support async multi-stream multiclass execution
   *  (batched level kernels + whole-device-tree or selective-device-tree route). */
  bool MulticlassConcurrentSupported() const;
  /*! \brief Conservative pre-allocation VRAM estimate (bytes) for creating a secondary multiclass slot. */
  size_t EstimateMulticlassSlotBytes() const;
  /*! \brief Legacy helper retained for interface stability; compact_prefill now uses non-mutating RNG peeks. */
  bool ConsumePredrawnTreeSample(std::vector<int>* /*out*/) {
    return false;
  }
  cudaStream_t multiclass_exec_stream() const {
    return multiclass_stream_active_ ? multiclass_exec_stream_ : nullptr;
  }
  cudaEvent_t multiclass_done_event() const { return multiclass_done_event_; }

  /*! \brief Compact pointer-free split summary transferred across NCCL ranks
   *  when ReduceScatter shards split finding across GPUs (120 bytes, trivially copyable).
   *  Carries real_feature_index so equal-gain tie-breaking matches CUDABestSplitFinder's
   *  canonical real-feature priority order identically to single-GPU training. */
  struct alignas(8) NCCLCompactSplitInfo {
    double gain;
    double left_sum_gradients;
    double left_sum_hessians;
    int64_t left_sum_of_gradients_hessians;
    double left_gain;
    double left_value;
    double right_sum_gradients;
    double right_sum_hessians;
    int64_t right_sum_of_gradients_hessians;
    double right_gain;
    double right_value;
    int leaf_index;
    int inner_feature_index;
    int real_feature_index;
    uint32_t threshold;
    data_size_t left_count;
    data_size_t right_count;
    uint8_t is_valid;
    uint8_t default_left;
    uint8_t pad_[6];
  };
  static_assert(sizeof(NCCLCompactSplitInfo) == 120, "NCCLCompactSplitInfo must be 120 bytes");

  /*! \brief Level-batched NCCL histogram gather/scatter launchers (exposed as
   *  public static for direct GPU unit testing). valid_pairs (optional) maps
   *  compact slot [0..num_valid_pairs) to pair index in descs; idx (optional)
   *  maps compact bin [0..num_bins) to full histogram bin index; dls (optional)
   *  guards pairs >= dls->live_pairs in device-driven multi-GPU levels. */
  static void LaunchNCCLGatherLevel(const CUDAHybridPairDescriptor* descs,
                                    const int* valid_pairs, const int* idx,
                                    double* out, int num_bins, int num_valid_pairs,
                                    cudaStream_t stream,
                                    const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLScatterLevel(const double* in, const int* valid_pairs,
                                     const int* idx, const CUDAHybridPairDescriptor* descs,
                                     int num_bins, int num_valid_pairs,
                                     cudaStream_t stream,
                                     const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLGatherLevelFP32(const CUDAHybridPairDescriptor* descs,
                                        const int* valid_pairs, const int* idx,
                                        float* out, int num_bins, int num_valid_pairs,
                                        cudaStream_t stream,
                                        const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLScatterLevelFP32(const float* in, const int* valid_pairs,
                                         const int* idx, const CUDAHybridPairDescriptor* descs,
                                         int num_bins, int num_valid_pairs,
                                         cudaStream_t stream,
                                         const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLGatherLevelQuant(const CUDAHybridPairDescriptor* descs,
                                         const int* valid_pairs, const int* idx,
                                         int64_t* out, int num_bins, int num_valid_pairs,
                                         cudaStream_t stream,
                                         const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLScatterLevelQuant(const int64_t* in, const int* valid_pairs,
                                          const int* idx, const CUDAHybridPairDescriptor* descs,
                                          int num_bins, int num_valid_pairs,
                                          cudaStream_t stream,
                                          const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLGatherLevelQuant16(const CUDAHybridPairDescriptor* descs,
                                           const int* valid_pairs, const int* idx,
                                           int32_t* out, int num_bins, int num_valid_pairs,
                                           cudaStream_t stream,
                                           const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLScatterLevelQuant16(const int32_t* in, const int* valid_pairs,
                                            const int* idx, const CUDAHybridPairDescriptor* descs,
                                            int num_bins, int num_valid_pairs,
                                            cudaStream_t stream,
                                            const CUDADeviceLevelState* dls = nullptr);

  /*! \brief ReduceScatter gather/scatter launchers (layout: [dest_rank][slot][bin],
   *  each rank slice has slice_bins entries with -1 padding). */
  static void LaunchNCCLGatherLevelRS(const CUDAHybridPairDescriptor* descs,
                                      const int* valid_pairs, const int* gather_idx,
                                      double* out, int slice_bins, int num_slots, int num_ranks,
                                      cudaStream_t stream,
                                      const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLScatterLevelRS(const double* in, const int* valid_pairs,
                                       const int* my_idx, const CUDAHybridPairDescriptor* descs,
                                       int slice_bins, int my_bins, int num_slots,
                                       cudaStream_t stream,
                                       const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLGatherLevelRSFP32(const CUDAHybridPairDescriptor* descs,
                                          const int* valid_pairs, const int* gather_idx,
                                          float* out, int slice_bins, int num_slots, int num_ranks,
                                          cudaStream_t stream,
                                          const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLScatterLevelRSFP32(const float* in, const int* valid_pairs,
                                           const int* my_idx, const CUDAHybridPairDescriptor* descs,
                                           int slice_bins, int my_bins, int num_slots,
                                           cudaStream_t stream,
                                           const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLGatherLevelRSQuant(const CUDAHybridPairDescriptor* descs,
                                           const int* valid_pairs, const int* gather_idx,
                                           int64_t* out, int slice_bins, int num_slots, int num_ranks,
                                           cudaStream_t stream,
                                           const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLScatterLevelRSQuant(const int64_t* in, const int* valid_pairs,
                                            const int* my_idx, const CUDAHybridPairDescriptor* descs,
                                            int slice_bins, int my_bins, int num_slots,
                                            cudaStream_t stream,
                                            const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLGatherLevelRSQuant16(const CUDAHybridPairDescriptor* descs,
                                             const int* valid_pairs, const int* gather_idx,
                                             int32_t* out, int slice_bins, int num_slots, int num_ranks,
                                             cudaStream_t stream,
                                             const CUDADeviceLevelState* dls = nullptr);
  static void LaunchNCCLScatterLevelRSQuant16(const int32_t* in, const int* valid_pairs,
                                              const int* my_idx, const CUDAHybridPairDescriptor* descs,
                                              int slice_bins, int my_bins, int num_slots,
                                              cudaStream_t stream,
                                              const CUDADeviceLevelState* dls = nullptr);

  /*! \brief Device-tree exact child-counts gather for non-constant-Hessian NCCL levels. */
  static void LaunchNCCLGatherLevelChildCounts(const CUDAHybridApplyDescriptor* apply_descs,
                                               const data_size_t* leaf_num_data,
                                               const CUDADeviceLevelState* dls,
                                               data_size_t* out_counts,
                                               int max_splits,
                                               cudaStream_t stream);

  /*! \brief ReduceScatter SplitInfo AllGather pack & deterministic merge launchers.
   *  inner_to_real_feature (optional, length num_features) maps inner_feature_index -> real_feature_index
   *  for canonical single-GPU-matching tie breaking; nullptr uses inner_feature_index directly. */
  static void LaunchNCCLPackLevelBestSplits(const CUDAHybridPairDescriptor* descs,
                                            const CUDADeviceLevelState* dls,
                                            const CUDASplitInfo* leaf_best_split_info,
                                            const int* inner_to_real_feature,
                                            NCCLCompactSplitInfo* out_compact,
                                            int num_pairs,
                                            cudaStream_t stream);
  static void LaunchNCCLReduceLevelBestSplits(const CUDAHybridPairDescriptor* descs,
                                              const CUDADeviceLevelState* dls,
                                              const NCCLCompactSplitInfo* gathered_compact,
                                              int num_ranks,
                                              int num_pairs,
                                              CUDASplitInfo* leaf_best_split_info,
                                              cudaStream_t stream);
  static void LaunchNCCLPackPairBestSplits(int smaller_leaf, int larger_leaf,
                                           const CUDASplitInfo* leaf_best_split_info,
                                           const int* inner_to_real_feature,
                                           NCCLCompactSplitInfo* out_compact,
                                           cudaStream_t stream);
  static void LaunchNCCLReducePairBestSplits(int smaller_leaf, int larger_leaf,
                                             const NCCLCompactSplitInfo* gathered_compact,
                                             int num_ranks,
                                             CUDASplitInfo* leaf_best_split_info,
                                             cudaStream_t stream);

  struct HybridPendingPair {
    int smaller;
    int larger;
    int parent;
    const CUDALeafSplitsStruct* smaller_struct;
    const CUDALeafSplitsStruct* larger_struct;
  };
  struct HybridAppliedSplit {
    int left;
    int right;
    CUDALeafSplitsStruct* smaller_slot;
    CUDALeafSplitsStruct* larger_slot;
  };

  struct TreeCounters {
    uint64_t trees = 0;
    uint64_t bynode = 0;
    int discretizer = 0;
    uint32_t extra_trees = 0;
    uint64_t oblivious = 0;
    uint64_t honest = 0;
    uint64_t sparse_oblique = 0;
  };
  struct AsyncTrainState {
    enum class Phase {
      kNone,
      kWholeDeviceTree,
      kWholeDeviceOblivious,
      kSelectiveWaitRoot,
      kSelectivePrefix,
      kSelectiveBody,
      kSelectiveFinalRead,
      kSelectiveHostSearch,
      kSelectiveHostApply,
      kSelectiveReadyFinalize,
      kDoneSync,
    };
    Phase phase = Phase::kNone;
    std::unique_ptr<CUDATree> tree;
    bool is_first_tree = false;
    bool leaf_map_zero_dead = false;
    // Whole device tree state
    int num_levels = 0;
    bool skip_host_cache = false;
    bool inline_all_map = false;
    bool final_map_only = false;
    bool skip_final_leaf_map = false;
    bool seq_eval_score_active = false;
    bool prefetch_tree_end = false;
    bool active_prefix_readback = false;
    bool cat_tree = false;
    size_t end_counts_offset = 0;
    int max_total_splits = 0;
    bool graph_launched = false;
    // Selective device-tree + lockstep host-tail state
    int sel_unrolled_levels = 0;
    int sel_levels_enqueued = 0;
    int sel_max_total_splits = 0;
    bool sel_device_boundary = false;
    bool sel_continues = false;
    bool sel_leaf_entries_read = false;
    std::vector<data_size_t> sel_window_start;
    std::vector<data_size_t> sel_window_num;
    std::vector<HybridPendingPair> sel_pairs;
    std::vector<HybridAppliedSplit> sel_applied;
    HybridPendingPair sel_root_pair{};
    ObliviousWholeState oblivious_state{};
    bool honest_for_this_tree = false;
    // Saved per-tree entry state for classic retry if an async batched/selective/device-level
    // tree commits an empty-side split (row weights + permissive leaf limits).
    TreeCounters saved_counters{};
    const score_t* saved_gradients = nullptr;
    const score_t* saved_hessians = nullptr;
    int saved_quant_ef_slot = -1;
    bool saved_has_tree_sample = false;
    std::vector<int> saved_tree_sample;
  };

  /*! \brief Pre-ensure chunked leaf-value arena slab capacity before launching a concurrent wave
   *  so StartTrainAsync(..., nullptr, 0, ...) + FinalizeTrainAsync perform zero cudaMalloc calls during the wave. */
  void EnsureLeafArenaCapacity(size_t num_leaves) {
    cuda_tree_leaf_arena_.EnsureCapacity(num_leaves);
  }
  /*! \brief Returns true if StartTrainAsync on this slot will fall back to legacy stream 0
   *  (requiring mutual exclusion with other concurrent slots), false if it runs strictly on
   *  multiclass_exec_stream_ (non-blocking stream). */
  bool SlotWillUseLegacyStream0() const;
  /*! \brief Launch one tree asynchronously on this learner's multiclass_exec_stream_.
   *  retained_leaf_buf (optional) is a pre-allocated device buffer of retained_leaf_size doubles adopted by the tree;
   *  when nullptr, the tree sub-allocates from this learner's chunked cuda_tree_leaf_arena_. */
  void StartTrainAsync(const score_t* gradients, const score_t* hessians, bool is_first_tree,
                       double* retained_leaf_buf, size_t retained_leaf_size, AsyncTrainState* state);
  /*! \brief Advance an in-flight async tree by one wave step (used by selective trees).
   *  Returns true if more async GPU work was enqueued on multiclass_exec_stream_, false if ready for FinalizeTrainAsync. */
  bool StepTrainAsync(AsyncTrainState* state);
  /*! \brief Wait on this slot's multiclass_exec_stream_ (if needed) and finalize the host Tree object. */
  Tree* FinalizeTrainAsync(AsyncTrainState* state);
  /*! \brief The level buffers that grow with the widest level seen, sized now for any level the tree shape allows
   *  (num_leaves / 2 + 2 pairs, fewer under max_depth), each up to an eighth of the device: a growth during training
   *  is a device synchronize, which stalls every forest slot, and holds the old block beside the new one (a forest's
   *  slots growing together took the device to its limit: numerai's level output is ~2 GiB per slot). Presized, the
   *  buffers count in the slot's Init footprint (CUDAForestTrainer::EnsureSlots) */
  void PresizeLevelBuffers();
  /*! \brief The booster learner leaves forest mode (its trainer is gone): graph loop and compact prefill as before */
  void LeaveForest() {
    forest_slot_ = false;
    forest_next_sample_ready_ = false;
  }
  /*! \brief cuda_plan key forest_single_job_device: the next Train is the only tree of its group (no other slot thread
   *  runs until it returns), so it trains as the sequential learner does: the flows forest slots exclude (graph
   *  capture, the device_levels prefix and the complete device tree) are open to it. The forest trainer sets it around
   *  one Train; the learner stays a forest slot otherwise (the test hooks keep counting its trees). */
  void SetForestSoloTree(bool solo) { forest_solo_ = solo; }
  /*! \brief The per-tree counters the next Train runs under: the tree's index in training (trees, which names it to
   *  the feature_fraction_bylevel draws), the tree part of the bynode node keys (bynode) and the
   *  quantized discretizer's tree counter (stochastic rounding noise, error-feedback slot). Sequential training
   *  advances each by one per tree; the forest trainer gives every tree the values sequential training would. */
  TreeCounters tree_counters() const;
  std::unique_ptr<DrawState> SaveDrawState() override;
  void RestoreDrawState(const DrawState* state) override;
  void SetTreeCounters(const TreeCounters& counters);
  bool bynode_keyed() const { return bynode_keyed_; }
  /*! \brief whether a node may search fewer features than its tree has, by sampling */
  static bool SamplesNodeFeatures(const Config& config) {
    return config.feature_fraction_bynode < 1.0 || config.feature_fraction_bylevel < 1.0;
  }
  /*! \brief The next Train's feature_fraction sample (ColSampler::SetByTreeSample), drawn in tree order by the
   *  forest trainer from the booster learner's sampler, instead of this learner's own draw */
  void SetNextTreeSample(const std::vector<int>& used_feature_indices) {
    forest_next_sample_ = used_feature_indices;
    forest_next_sample_ready_ = true;
  }
  /*! \brief The sampler whose stream gives every tree its feature_fraction sample (the forest trainer draws from the
   *  booster learner's, in tree order) */
  ColSampler* mutable_col_sampler() { return &col_sampler_; }
  /*! \brief gpu device this learner trains on */
  int gpu_device_id() const { return gpu_device_id_; }
  // cuda_plan key split_packed_read8_cost: whether the strided 8-bit split read moves fewer bytes than the gather
  static bool SplitPackedRead8Pays(data_size_t num_rows, int row_bytes, int k, int max_depth, int num_leaves,
                                   size_t l2_bytes);

  /*! \brief Log::Fatal unless the multi-GPU flows can train this config: feature-parallel and quantized data-parallel
   *  ride the hybrid level flow only. Train checks it per tree (num_splits_done: the forced splits it applied);
   *  NCCLGBDT::Init checks it once after Init on the caller's thread, since a Fatal inside Train runs on a per-rank
   *  std::thread and terminates the process instead of raising. A no-op for single-GPU training. */
  void CheckMultiGPUFlowUsable(int num_splits_done) const;

  void SetGlobalNumEras(int global_num_eras) { global_num_eras_ = global_num_eras; }

 protected:
  bool IsCUDATreeLearner() const override { return true; }

  void BeforeTrain() override;

  // ---- linear tree & sparse oblique raw-feature support ----
  // Upload raw (un-binned) numerical feature columns to the GPU (feature-major).
  // Used when config_->linear_tree or config_->split_axis=="sparse_oblique"; mirrors host Dataset::raw_data_.
  void InitRawDataCUDA(const Dataset* train_data);
  void InitLinearTreeCUDA(const Dataset* train_data);
  // Fit a linear model (const + sum coeff*rawfeat) at each leaf of the just-built
  // tree, matching the CPU LinearTreeLearner. Heavy XtHX/Xtg accumulation runs on
  // the GPU; the small per-leaf solve runs on the host via LinearLeafSolver for CPU parity.
  void CalculateLinearCUDA(CUDATree* tree, const score_t* gradients, const score_t* hessians, bool is_first_tree);
  // Build the device per-leaf linear model arrays from the tree's CURRENT (post-shrinkage)
  // coefficients and upload them, so the score kernel matches the tree exactly (as the CPU
  // LinearTreeLearner does by reading tree->LeafConst/LeafCoeffs at score time).
  void BuildAndUploadLinearScoreModel(const Tree* tree) const;
  // Refit counterpart of CalculateLinearCUDA (the CPU LinearTreeLearner's is_refit branch): refit the
  // tree's linear leaf models on the refit rows, which leaf_pred assigns to leaves.
  // whether a split feature of the tree holds a NaN: its leaves are then fitted on complete rows only
  bool LinearSplitsContainNan(const Tree* tree) const;
  // FitByExistingTree after the data partition took over the tree's leaf predictions; leaf_pred: the same ones on the
  // host, needed for linear trees only (else may be null)
  Tree* FitByPartition(const Tree* old_tree, const std::vector<int>* leaf_pred,
                       const score_t* gradients, const score_t* hessians) const;

  void PrepareResetByLeafPred() const;

  void RefitLinearCUDA(CUDATree* tree, const Tree& old_tree, const std::vector<int>& leaf_pred,
                       const score_t* gradients, const score_t* hessians) const;
  // Leaf windows for the gram reduction in place of the data partition's: device row indices grouped by leaf,
  // and per leaf its first position and row count in them.
  struct LinearGramWindows {
    const data_size_t* cuda_indices = nullptr;
    std::vector<data_size_t> start;
    std::vector<data_size_t> num;
  };
  // Per-leaf XtHX (upper-triangle) + Xtg of the leaf windows, a fixed-order reduction (repeats bit for bit).
  // gram holds, per leaf from gram_offset[leaf], its Xtg (nf + 1) then its XtHX upper triangle. The windows
  // are the data partition's unless given.
  void LaunchCalcLinearGramKernel(
    const std::vector<int>& leaf_num_feat, const std::vector<int>& leaf_feat_offset,
    const std::vector<int>& leaf_feat_col, const score_t* gradients, const score_t* hessians,
    std::vector<double>* gram, std::vector<int>* gram_offset, std::vector<int>* leaf_nonzero,
    const LinearGramWindows* windows = nullptr) const;
  // Launch the linear score-update kernel (score += const + sum coeff*rawfeat, NaN -> leaf_output).
  void LaunchLinearAddScoreKernel(
    const int* cuda_data_index_to_leaf_index, const double* cuda_leaf_const,
    const double* cuda_leaf_coeff, const int* cuda_leaf_coeff_offset, const int* cuda_leaf_coeff_col,
    const int* leaf_num_coeff, const double* cuda_leaf_output, double* score) const;

  /*! \brief refit: sums the refit rows' gradients, hessians, and row counts per leaf (by the partition's row -> leaf
   *  map) into the first num_leaves entries of cuda_leaf_gradient_stat_buffer_ / cuda_leaf_hessian_stat_buffer_ /
   *  cuda_leaf_count_stat_buffer_ */
  void LaunchReduceLeafStatKernel(const score_t* gradients, const score_t* hessians, const int num_leaves,
                                  const data_size_t num_data) const;

  void ConstructBitsetForCategoricalSplit(const CUDASplitInfo* best_split_info);

  void LaunchConstructBitsetForCategoricalSplitKernel(const CUDASplitInfo* best_split_info);

  /*! \brief build ALL of a level's categorical split bitsets (real + inner)
   *  into per-split slab regions + write their word lengths; one launch */
  void LaunchBatchConstructCatBitsetsKernel(const int num_cat_splits);

  void AllocateBitset();

  // per-split loop: draw and upload the per-node masks of the pair's two leaves (shared stream, or the keyed draw
  // under level_bynode_masks)
  void SelectFeatureByNode(const Tree* tree, const int smaller_leaf_index, const int larger_leaf_index);

  // ---- cuda_plan key level_bynode_masks ----
  // the keyed mask of a leaf (ColSampler::GetByNodeKeyed with the leaf's node key) into out (num_features bytes);
  // FALCATA_DEBUG=bynode keeps a host copy per leaf
  void DrawKeyedNodeMask(const int leaf, int8_t* out, std::vector<int>* inner_features = nullptr);
  // level flows: draw one row per leaf (leaves < 0 skipped) and upload them with the per-leaf row table on the
  // level's histogram stream; a no-op unless bynode_level_masks_
  void UploadLevelNodeMasks(const std::vector<int>& leaves);
  /*! \brief lambda_l1 and max_delta_step of the root's own output (of one plane of a vector leaf), the output
   *  path_smooth pulls its children toward */
  VectorLeafReg RootReg(int plane) const;
  // node keys also name the nodes of vector-leaf trees: extra_trees draws from them, and the tree count they start
  // from must not depend on which options are on (the CPU learner counts every tree)
  bool TracksNodeKeys() const { return bynode_keyed_ || vec_num_targets_ > 1; }
  // node keys: the left child keeps the parent's leaf index, the right child takes right_leaf; a child's key is the
  // parent's mixed with its side, so a node's key is a function of its path from the root (no-op unless keyed)
  void BynodeKeySplit(const int leaf, const int right_leaf) {
    col_sampler_.SplitNode(leaf, right_leaf);  // feature_fraction_bylevel: the same keys, for every flow
    if (!TracksNodeKeys()) {
      return;
    }
    const uint64_t parent = bynode_node_key_[leaf];
    bynode_node_key_[leaf] = ColSampler::MixKey(parent ^ 0x6A09E667F3BCC908ULL);
    bynode_node_key_[right_leaf] = ColSampler::MixKey(parent ^ 0xBB67AE8584CAA73BULL);
  }
  // FALCATA_DEBUG=bynode: the BYNODE line of a split applied at leaf (feature, the mask the leaf was searched with)
  void DebugPrintBynodeSplit(const int leaf, const int inner_feature) const;

  // Apply a split (device CUDASplitInfo + host-known feature/threshold) to the tree
  // and the data partition. Shared by the main loop and the forced-split pre-pass.
  // Partitions first and undoes any split that leaves an empty child, returning -1
  // without mutating the tree, constraints, or CEGB state. Returns the new (right)
  // leaf index on commit.
  int ApplySplit(CUDATree* tree, const CUDASplitInfo* best_split_info, const int leaf_index,
                 const CUDASplitInfo* host_monotone_split = nullptr);
  // Check whether any leaf in a grown tree has 0 real rows (when the root is non-empty).
  bool HasEmptyLeafInTree(const CUDATree* tree, data_size_t root_count) const;
  // Reset per-tree partition, histogram, leaf-split, and tree state so a tree whose
  // batched/selective/device-level path hit an empty split can be re-grown via the
  // classic per-split loop with UndoEmptySplit, preserving the same by-tree feature
  // sample and quantized gradients.
  void ResetTreeStateForClassicRetry(CUDATree* tree);
  // Rebuild an async (multiclass concurrent) tree on the classic per-split loop when a
  // batched/selective/device-level growth produced an empty child leaf.
  Tree* RetryAsyncTreeClassic(AsyncTrainState* state, bool needs_to_host);
  // cuda_plan key split_counts_early: when the previous level's readback returned before its partition kernels and
  // tree record finished (ApplyInFlight), order the histogram stream after the partition and the finder's stream
  // after the record, and clear the flag; nothing otherwise
  void WaitForInFlightApply();
  // Record tree_record_done_event_ (created on first use) on the tree stream, after every record kernel of the level
  // is enqueued there; the next sync kernel on the finder's stream waits on it.
  void RecordTreeRecordDone(const CUDATree* tree);

  // ---- hybrid growth: depth-wise (level-batched) prefix + leaf-wise tail ----
  // While the leaf budget cannot bind, every positive-gain frontier leaf will be
  // split by leaf-wise growth eventually, so whole levels are grown with one
  // device synchronization instead of one full pipeline sync per split. Split
  // decisions are node-local, hence the resulting tree equals the leaf-wise tree
  // whenever the budget does not bind; the tail preserves exact leaf-wise
  // semantics once it might.
  bool HybridGrowthUsable() const;
  // cuda_plan key level_bynode_masks: per-node feature masks do not keep the level flows off (single GPU, both
  // batched phases available); with select_features_by_node_ and this false, the per-split loop runs
  bool LevelFlowsTakeNodeMasks() const;
  // cuda_plan key leaf_map_no_zero: whether this tree's flow makes the tree start's map zero store dead
  bool LeafMapZeroDead() const;
  /*! \brief cuda_plan key seq_eval_score: cache whether train_data_->cuda_row_data() is a single-partition dense
   *  8-bit narrow matrix (<= 32 B row stride, no multi-val/sparse columns) whose bytes match CUDAColumnData 1-to-1. */
  void RefreshSeqEvalRowDataCompatible();
  /*! \brief cuda_plan key seq_eval_score: whether this tree can skip writing cuda_data_index_to_leaf_index_ and
   *  instead evaluate the finished tree sequentially in row order in AddPredictionToScore. */
  bool SeqEvalScoreUsable() const;
  /*! \brief Materialize cuda_data_index_to_leaf_index_ lazily if seq_eval_score deferred it for the last tree. */
  void EnsureLeafMapMaterialized() const;
  void LogSeqEvalScoreDiagOnce();
  // Whether the hybrid prefix will run the single-sync (speculative) level
  // pipeline (see TrainLevelWisePrefixOneSync); requires both batched phases
  // and non-quantized training.
  bool UseOneSyncPrefix() const;
  // cuda_plan key device_tree, non-quantized training: whether the complete device tree takes this configuration
  // (config and plan only; the bound the removed non-quantized graph loop served). It also fixes the run's
  // histogram ownership: no host batched deterministic construct beside the device tree's fixed-point levels.
  bool NonquantDeviceTreeShape() const;
  /*! \brief the depth bound growth runs with: max_depth, or 1 for a quantized tree of at most two leaves, which is one
   *  split of the root under any max_depth (so a stump is the complete device tree at depth 1, FULL_DEVICE_PLAN row
   *  21). Non-quantized stumps keep the per-split loop: the level flows construct in 64-bit fixed point where its
   *  per-leaf construct sums in double, so their models would change. */
  bool QuantizedStump() const { return config_->num_leaves <= 2 && config_->use_quantized_grad; }
  int GrowthMaxDepth() const { return QuantizedStump() ? 1 : config_->max_depth; }
  // ... and whether it grows this tree: the one-sync flow would run, the complete tree's scratch gate and setup
  // passed and the tree has a searchable feature (otherwise the one-sync flow grows it)
  bool NonquantDeviceTreeUsable() const;
  // Lazily perform the root-sum readback (and the root leaf-output init) that
  // BeforeTrain deferred for the single-sync flow. No-op when not deferred.
  void EnsureRootSumsReadBack(CUDATree* tree);
  // Enqueue histogram construction + best-split search for one sibling pair
  // (device work only; no host synchronization).
  void EnqueuePairBestSplitSearch(const CUDATree* tree,
    const CUDALeafSplitsStruct* smaller_struct, const CUDALeafSplitsStruct* larger_struct,
    int smaller_leaf_index, int larger_leaf_index, bool synchronize = true,
    int pipeline = 0, int parent_leaf_index = -1);
  // Batched replacement for the per-pair EnqueuePairBestSplitSearch loop of one
  // level: builds per-pair descriptors (validity flags, leaf sizes, quantized
  // histogram bit widths), uploads them in a single H2D copy, then runs ONE
  // batched construct/fix/subtract launch (histogram constructor) and ONE batched
  // find + sync launch (best split finder) covering every pair. Device work only;
  // the caller synchronizes via SyncAllLeafBestSplitsToHost.
  // vec_plane_slab is the level's per-plane leaf-splits slab in vector mode
  // (nullptr in scalar mode).
  void EnqueueLevelBestSplitSearch(const CUDATree* tree,
    const std::vector<HybridPendingPair>& pairs,
    CUDALeafSplitsStruct* vec_plane_slab = nullptr);
  // Speculative variant of EnqueueLevelBestSplitSearch used by the single-sync
  // flow: enqueued right after the level's batched apply, BEFORE the child
  // statistics are read back. Descriptors carry only host-known data (struct slot
  // pointers, the max_depth gate); the batched kernels derive leaf indices,
  // sizes, hessian sums and the min_data/min_hessian gates from the child structs
  // the apply kernels write (ordered via the partition's apply-done event). The
  // construct grid is sized by the parents' sizes (smaller child <= parent / 2)
  // and the kernel restores the exact row grouping from the device-side actual
  // sizes, so results are bit-identical to the classic two-sync flow.
  // tree_record_done: an event recorded on the tree stream after the level's
  // tree record (nullptr: the flow records nothing on the tree stream before
  // its readback); the find/sync stream waits on it, since the record reads the
  // split leaves' cached best splits that the children's sync overwrites.
  void EnqueueLevelBestSplitSearchSpeculative(const CUDATree* tree,
    const std::vector<HybridAppliedSplit>& applied,
    cudaEvent_t tree_record_done);
  // Collect all leaves with a valid cached best-split candidate, mirroring the
  // device cache into the host split arrays (the leaf-wise tail may apply any of
  // them later).
  void CollectSplittableLeaves(const CUDATree* tree, std::vector<int>* splittable);
  /*! \brief feature-parallel: deterministic per-leaf winner merge across the
   *  rank threads (host buffers), then re-upload to the device leaf cache so
   *  the batched apply reads the winning split infos */
  void FeatureParallelMergeLevel(int num_leaves);
  /*! \brief Feature-parallel 2-leaf winner merge for classic leaf-wise loop & tail
   *  (including categorical threshold payloads and canonical real-feature tie-breaking). */
  void FeatureParallelMergePair(int smaller_leaf, int larger_leaf);
  // Leaf-budget arbitration of one level: returns false when the budget binds
  // and the level must defer to the leaf-wise tail; truncates splittable to a
  // final partial level (*final_partial_level = true) when every child would sit
  // at max_depth. Also applies the FALCATA_HYBRID_MAXSPLITS debug cap.
  bool ArbitrateLevelBudget(const CUDATree* tree, std::vector<int>* splittable,
    bool* final_partial_level);
  // Batched apply of one level's splits: tree-structure update (SplitBatch) +
  // partition (SplitLevelBatched), zero host synchronization; fills *applied.
  void ApplyLevelBatched(CUDATree* tree, const std::vector<int>& splittable,
    std::vector<HybridAppliedSplit>* applied, const bool final_level = false);
  // Shared per-level readback bookkeeping: consume the deferred split info of one
  // level's applied splits (child counts/starts/sums), update the host leaf
  // arrays, quantized histogram bit widths and smaller/larger designation, count
  // the splits, and (when next_pairs is non-null) emit the next level's pairs.
  void FinishLevelBookkeeping(const std::vector<HybridAppliedSplit>& applied,
    const std::vector<int>& batch_info,
    std::vector<HybridPendingPair>* next_pairs,
    int* num_splits);
  // the same over 18 ints per applied split at batch_info (the selective prefix's hand-off: the prefix's
  // split-batch readback in place, without a per-level slice copy)
  void FinishLevelBookkeeping(const std::vector<HybridAppliedSplit>& applied,
    const int* batch_info,
    std::vector<HybridPendingPair>* next_pairs,
    int* num_splits,
    const data_size_t* precomputed_global_counts = nullptr);
  // Grow full levels until the next level could exceed num_leaves. Returns the
  // number of splits applied; afterwards every current leaf has a valid cached
  // best-split candidate and smaller_/larger_leaf_index_ name the last applied pair.
  int TrainLevelWisePrefix(CUDATree* tree);
  // Single-sync variant of TrainLevelWisePrefix: enqueues each level's APPLY and
  // the children's SEARCH back to back, then reads best splits + deferred split
  // info back with ONE device synchronization per level (the classic flow pays
  // two). Non-quantized batched-kernels + batched-apply configurations only.
  int TrainLevelWisePrefixOneSync(CUDATree* tree);

#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  // cuda_plan key forest_count_hist: this tree's gradient codes for the count construct (nullptr: not this tree)
  const CUDACountHistCodes* CountHistCodesForTree();
  // a tree that threw mid-way (tree_in_progress_ still set at the next Train): reset what the next tree trusts
  void AbortedTreeReset();
  // test hook FALCATA_TEST_FOREST_ABORT_TREE (see the definition)
  void MaybeInjectTreeFailure(int num_leaves);
  // ResetConfig / ResetTrainingData: drop the cached device level graphs and the per-learner device level decisions
  void ReleaseDeviceLevelGraphs();
  // Lazily create dedicated cudaStreamNonBlocking streams used exclusively for CUDA graph capture
  // so concurrent threads submitting work on legacy stream 0 never hit cudaErrorStreamCaptureImplicit (#1534).
  void EnsureDeviceLevelCaptureStreams();
  // ---- cuda_plan key device_levels (cuda_device_levels.hpp) ----
  /*! \brief cuda_plan key device_tree (with device_levels): the complete device tree runs for this config, i.e. its
   *  depth bound holds (positive max_depth and 2^max_depth <= num_leaves + 1) */
  bool DeviceTreeRequested() const;
  // How many of the classic quantized prefix's first levels run device-driven for this tree: the levels L with
  // 2^(L + 1) <= num_leaves (the budget cannot bind) and L + 1 < max_depth (the children are searched), when every
  // kernel of the flow has a device-count variant; 0 = the host loop as before. Selective trees on the device
  // (SelectiveDeviceTree): their unrolled levels (SelectiveUnrolledLevels)
  int DeviceLevelsToRun(bool batched_level_kernels, bool batched_level_apply);
  /*! \brief cuda_plan keys device_tree + device_levels: selective (budget-bound or unbounded-depth) quantized trees run
   *  on the device levels until their first binding level (dynamic R1, CUDADeviceLevelConfig::r1_binding), then the
   *  host's selective loop continues; DeviceLevelsToRun adds the flow's gates */
  bool SelectiveDeviceTree() const;
  /*! \brief selective device levels captured unrolled: the levels k < floor(log2 num_leaves) (at most max_depth), on
   *  which R1 cannot fail, each with its own worst case; every later level has the shape num_leaves / 2
   *  (SelectiveLevelMaxSplits) and runs in the relaunched two-level body */
  int SelectiveUnrolledLevels() const;
  /*! \brief ceil(log2 num_leaves): the device level buffers of a selective tree hold 2^that leaves */
  int SelectiveCapacityLevels() const;
  /*! \brief a selective level k's most splits, min(2^k, num_leaves / 2): S <= its leaves <= 2^k, and R1 (leaves + S <=
   *  num_leaves) gives S <= num_leaves / 2; and its most leaves, min(2^k, num_leaves) */
  int SelectiveLevelMaxSplits(const int level) const {
    return level >= 30 ? config_->num_leaves / 2 : std::min(1 << level, config_->num_leaves / 2);
  }
  int SelectiveLevelMaxLeaves(const int level) const {
    return level >= 30 ? config_->num_leaves : std::min(1 << level, config_->num_leaves);
  }
  /*! \brief the relaunched body's flag in mapped pinned memory (pinned_device_level_flag_); false where the device
   *  cannot map host memory (the selective device levels decline) */
  bool SetupSelectiveFlag();
  /*! \brief DeviceLevelsToRun refused: record why (device_levels_refusal_) and, under FALCATA_DEBUG=diag for a flow
   *  outside the complete device tree, report the prefix's own fallback once */
  void LogDeviceLevelsFallback(DeviceTreeReason reason);
  /*! \brief FALCATA_DEBUG=diag: why the complete device tree did not grow this tree (the first refusal in the order
   *  of FALCATA_DEVICE_TREE_REASONS that holds), from the learner's state after the tree's growth */
  DeviceTreeReason DeviceTreeRefusal() const;
  /*! \brief FALCATA_DEBUG=diag, at the end of a tree the complete device tree did not grow: the reason line
   *  `device_tree: fallback (<reason>) route=<route>[ prefix=<reason>]`, printed when it differs from this learner's
   *  last one */
  void LogDeviceTreeFallback();
  // ---- cuda_plan key device_bynode_masks ----
  /*! \brief the complete device tree takes this learner's per-node masks: keyed masks in the level flows (no
   *  interaction constraints, single GPU, the batched phases), no forest slot and no FALCATA_DEBUG=bynode (its BYNODE
   *  lines come from the host draws) */
  bool DeviceBynodeMasksUsable() const;
  /*! \brief before a complete device tree's root search: (re)build the device sample inputs and buffers, upload the
   *  tree's candidates where they changed, draw the root's mask on the side stream and point the finder at the device
   *  rows; device_bynode_active_ until EndDeviceBynode */
  void BeginDeviceBynode();
  void EndDeviceBynode();
  /*! \brief the root's mask on the side stream, forked off \p stream; JoinDeviceBynode orders the root find after it */
  void EnqueueDeviceBynodeRootMask(cudaStream_t stream);
  /*! \brief the masks of level \p level's children (level < 0: read from state->levels_applied - 1 in relaunched
   *  selective bodies) on the side stream, forked off \p stream (after the apply); JoinDeviceBynode orders the next
   *  level find after them */
  void EnqueueDeviceBynodeMasks(cudaStream_t stream, const int level, const int max_splits);
  /*! \brief pair chunking: the masks of the children of level \p level's splits [chunk_base, chunk_base + count) on
   *  \p stream itself, ahead of that chunk's find (the chunk's row slots are reused by the next chunk) */
  void EnqueueDeviceBynodeChunkMasks(cudaStream_t stream, const int level, const int chunk_base, const int count);
  void JoinDeviceBynode();
  // one-time buffers and static tables of the device levels; false disables them
  bool SetupDeviceLevels(const int num_levels, const bool record_tree);
  /*! \brief pairs of the widest child search of num_levels device levels (whole tree: 2^(num_levels - 2)) */
  int DeviceLevelSearchPairs(int num_levels) const;
  /*! \brief cuda_plan key device_tree: before the first tree's level flow (again after ReleaseDeviceLevelGraphs, e.g. a
   *  ResetConfig), the pair chunk of a whole tree's level search: the most pairs (at most the widest search's) whose
   *  per-pair search scratch (finder output, bit-change scratch, bynode rows), with the tree's fixed scratch, fits half
   *  of free device memory (FALCATA_DEBUG=vramfree=N caps it). Fewer pairs than the widest search: each level's
   *  fix/subtract and find run over ceil(pairs / chunk) chunks (device_tree_chunk_pairs_) */
  void PlanDeviceTreeChunks(const CUDATree* tree);
  /*! \brief chunks of a level of \p pairs worst-case pairs (1 without pair chunking) */
  int DeviceTreeChunks(const int pairs) const {
    return device_tree_chunk_pairs_ > 0 && pairs > device_tree_chunk_pairs_ ?
      (pairs + device_tree_chunk_pairs_ - 1) / device_tree_chunk_pairs_ : 1;
  }
  /*! \brief categorical datasets on the complete device tree: the presized worst case of one tree (max_depth
   *  levels, num_leaves): the tree's categorical record (every split categorical at the bitset strides, in words per
   *  bitset) and the per-level slab (the widest level's splits) */
  void DeviceTreeCatWorstCase(size_t* record_splits, size_t* level_splits) const;
  // after the root level's search is enqueued: num_levels device-driven levels (apply + children's search), one
  // readback, the host bookkeeping replayed; host_leaf_best_splits_ then hold the last search's result and *pairs
  // the last level's pairs, as after the host loop's own readback. Returns the splits applied.
  // record_split_infos (selective trees, SelectiveDeviceTree): num_levels unrolled levels (on which R1 cannot fail),
  // then, while R1 holds for the next level (tested on the host from the readback, then per level on the device),
  // relaunched two-level bodies; the select also journals every applied split's best-split record
  int TrainDeviceLevels(CUDATree* tree, const int num_levels, std::vector<HybridPendingPair>* pairs,
                        bool record_split_infos = false);
  // selective trees: the levels up to the first binding level on the device (the root search, then
  // TrainDeviceLevels), and the selective records rebuilt from its journal. True when it ran: the host loop then
  // continues with the readback of the last applied level's search (host_leaf_best_splits_, *pairs), unless
  // selective_r3_completed_ is set (the device R3 loop finished the entire tree on the GPU).
  bool TrainSelectiveDevicePrefix(CUDATree* tree, std::vector<HybridPendingPair>* pairs);
  // cuda_plan key selective_r3_device: live device-driven parallel R3 loop for binding selective levels
  bool SelectiveR3DeviceUsable() const;
  bool EnsureSelectiveR3LiveBuffers(int num_leaves, int min_record_capacity);
  void ReleaseSelectiveR3LiveBuffers();
  void GrowSelectiveR3LiveRecords(int new_record_capacity, int current_num_records, cudaStream_t stream);
  CUDASelectiveR3Config BuildSelectiveR3LiveConfig(const CUDADeviceLevelConfig* dl_cfg_device) const;
  void EnqueueSelectiveR3Body(const CUDADeviceLevelConfig& dl_cfg, const CUDASelectiveR3Config& r3_cfg,
                              int body_levels);
  bool LaunchSelectiveR3BodyGraph(const CUDADeviceLevelConfig& dl_cfg, const CUDASelectiveR3Config& r3_cfg,
                                  int body_levels);
  bool TrainSelectiveDeviceR3(CUDADeviceLevelConfig dl_cfg, int r1_levels_enqueued, int r1_levels_applied,
                              int r1_total_splits);
  // the device levels' launches and stream edges (capturable: nothing on the legacy stream, nothing read back);
  // body: a selective tree's relaunched two-level body (num_levels == 2), which starts with the apply of the level
  // selected before it and ends with the next level's select and its flag
  void EnqueueDeviceLevels(CUDATree* tree, const CUDADeviceLevelConfig& cfg, const int num_levels,
                           const bool inline_all_map, const bool final_map_only, const bool body = false,
                           const bool skip_final_leaf_map = false);
  // selective trees (cfg.r1_binding): count levels from first_level (first_level < 0: a relaunched body, the levels
  // the device state reached), each its apply, its children's search and the next level's select (the unrolled
  // levels: not after the last one), a body then its flag (LaunchDeviceLevelSegmentEnd)
  void EnqueueSelectiveDeviceLevels(const CUDADeviceLevelConfig& cfg, const int first_level, const int count);
  // cuda_plan key device_level_graph: launch the levels as a cached graph. Selective prefixes capture a graph once
  // its key recurs. Return false when the caller needs to enqueue the levels directly.
  bool LaunchDeviceLevelGraph(CUDATree* tree, const CUDADeviceLevelConfig& cfg, const int num_levels,
                              const bool inline_all_map, const bool final_map_only, const bool body = false,
                              const bool skip_final_leaf_map = false);
  struct DeviceLevelGraph {
    std::vector<const void*> key;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~DeviceLevelGraph();
  };
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED

  // ---- selective (grow-then-prune) hybrid growth: exact leaf-wise equivalence
  // in budget-limited configs (num_leaves << 2^max_depth) ----
  //
  // Leaf-wise growth is greedy selection: repeatedly apply the max-gain
  // candidate among AVAILABLE candidates (available = parent split already
  // applied) until num_leaves - 1 splits or no positive gain. Key monotonicity
  // property: newly discovered (deeper) candidates can only DISPLACE currently
  // selected candidates from the greedy selection, never promote unselected
  // ones (a new candidate inserts into the greedy sequence right after its
  // parent's selection and consumes budget earlier, shifting the tail out).
  // Hence, per level: run the greedy selection over all live applied splits +
  // the newly discovered frontier candidates, apply ONLY the selected frontier
  // candidates (unselected ones are permanently dormant), and eagerly collapse
  // applied splits displaced from the selection (their whole subtree is
  // displaced by availability closure). At termination the live applied splits
  // equal the classic leaf-wise selection, in the classic greedy order given by
  // the final simulation; the tree is then rebuilt host-side in that order
  // (classic node/leaf numbering => bit-identical model files in deterministic
  // configs). Eager collapse recycles hybrid leaf indices (and their histogram
  // slots), so live leaves never exceed num_leaves and no device buffer grows.

  // One applied split record of the selective growth phase.
  struct SelectiveApplied {
    int parent;             // id of the parent applied record (-1 for the root split)
    int left_leaf;          // hybrid leaf that was split (left child keeps it)
    int right_leaf;         // hybrid right child leaf (recycled index possible)
    int kid_left;           // applied child record at left_leaf (-1 none)
    int kid_right;          // applied child record at right_leaf (-1 none)
    bool dead;              // collapsed (pruned) -- never selectable again
    bool selected;          // in the current greedy selection (scratch)
    double gain;
    data_size_t data_start;  // the split node's window in the main index array
    data_size_t num_data;    // this rank's rows
    data_size_t global_num_data;  // the rows of all ranks (num_data on a single GPU)
    // captured host copy of the device CUDASplitInfo at apply time (categorical
    // pointers scrubbed by SyncAllLeafBestSplitsToHost)
    CUDASplitInfo info;
    // categorical splits: inner threshold bins snapshotted from the device slab
    // at record creation (the slab slot is reused once the leaf is re-searched,
    // so SelectiveFinalize cannot read it later)
    std::vector<uint32_t> cat_inner;
    // vector-leaf mode: kNumVecPayloadFields * T doubles snapshotted from the
    // per-leaf payload slab, under the same reuse discipline as cat_inner.
    // SelectiveFinalize replays both children's per-target outputs from it.
    std::vector<double> vec_payload;
  };
  // One frontier candidate (discovered this level, not yet applied).
  struct SelectiveFrontier {
    int parent;             // applied record that created this leaf (-1 root)
    int leaf;               // hybrid leaf index
    double gain;
  };

  // Resolve the fp32 histogram mode (FALCATA_FP32_HIST) against the consumers
  // its layout does not cover and hand the result to the best split finder.
  void SyncHistFP32();
  /*! \brief why these multi-target vector leaves need fp64 histograms (cuda_precision=fp32); nullptr: they do not */
  const char* VectorHistFP64Reason() const;
  /*! \brief why the training data or the plan leaves vector leaves with fp64 histograms although fp32 is requested */
  const char* VectorHistFP64Cause() const;
  // Whether the budget-limited selective mode governs this tree's growth.
  bool UseSelectiveGrowth() const;
  // The equal-gain tie-break of FindBestFromAllSplitsKernel and of the CPU's scan: the lowest classic leaf index.
  int SelectiveTieBreak(const std::vector<int>& tied_classic_leaves) const;
  // Enqueue the root level's batched search of the single-sync flow (descriptor
  // with device-derived gating, exact host-known construct grid). Shared by the
  // exact-fit one-sync prefix and the selective one-sync loop.
  void EnqueueRootLevelSearchOneSync(bool reuse_fused_root = false);
  // Reset the per-tree selective growth state.
  void SelectiveReset();
  // Collect the new frontier candidates from the given child leaves (children of
  // last level's applied splits; the root leaf on the first level).
  void SelectiveDiscoverFrontier(const std::vector<int>& child_leaves);
  // One level's host-side selection step: greedy simulation over live applied
  // splits + the current frontier (budget num_leaves - 1, gains descending,
  // ties to the smaller classic leaf index, matching FindBestFromAllSplits),
  // then eager collapse of displaced applied splits (device window rewrite +
  // histogram slot recycling) and creation of the applied records for the
  // selected frontier candidates (right-child indices from the free list).
  // Returns the number of frontier candidates to apply this level.
  int RunSelectiveLevel();
  // R3 shadow (FALCATA_DEBUG=r3shadow; P8a): RunSelectiveLevel with the device greedy simulation (cuda_selective_r3)
  // launched beside it on the level's pre-simulation state, its selection, numbering, collapse and free list
  // compared with the host's (a mismatch prints one line and counts; the host's result is the one used). handoff:
  // the level's search came from the selective device levels' readback.
  int RunSelectiveLevelShadowed(const std::vector<int>& child_leaves, const bool handoff);
  void SelectiveR3ShadowLaunch(const std::vector<int>& child_leaves);
  void SelectiveR3ShadowCheck();
  // path 0: the sequential kernel (P8a), 1: the parallel one (P8c, FALCATA_DEBUG=r3shadow=par|both); returns whether
  // the path's result differed from the host's
  bool SelectiveR3ShadowCompare(const int path);
  // records a timing event on the legacy stream (r3shadow only): 0 before the level's readback, 1 before its apply,
  // 2 after the apply, 3 before the children's search
  void SelectiveR3ShadowMark(const int which);
  // one diag line per shadowed level of the tree, then the tree's and the cumulative mismatch counts
  void SelectiveR3ShadowTreeEnd();
  // Batched partition-only apply of the selected frontier splits (the CUDA tree
  // object is not touched during selective growth; the final tree is rebuilt
  // host-side after pruning). Fills *applied for the readback bookkeeping.
  void ApplyLevelBatchedSelective(std::vector<HybridAppliedSplit>* applied);
  // The two growth loops (same level pipelines as the exact-fit prefix).
  void TrainSelectiveOneSync(CUDATree* tree);
  void TrainSelectiveTwoSync(CUDATree* tree);
  // Rebuild the final (pruned) tree host-side in classic greedy order, remap the
  // partition's data-index-to-leaf-index to final numbering and upload the final
  // per-leaf data layout.
  void SelectiveFinalize(CUDATree* tree);
  // Full selective training of one tree (grow + prune + finalize).
  void TrainSelective(CUDATree* tree);
  // Leaf depth during hybrid growth: the CUDA tree's host mirror on the exact-fit
  // paths, the selective host array when selective growth is active.
  int GrowthLeafDepth(const CUDATree* tree, const int leaf) const {
    return selective_active_ ? sel_leaf_depth_[leaf] : tree->leaf_depth(leaf);
  }

  // Apply forcedsplits_filename before the main split loop, mirroring
  // SerialTreeLearner::ForceSplits (numerical features, single-GPU, non-quantized).
  // Returns the number of forced splits applied.
  int ForceSplitsCUDA(CUDATree* tree, int* num_splits_done, bool* pair_search_cached);

  #ifdef DEBUG
  void CheckSplitValid(
    const int left_leaf, const int right_leaf);
  #endif  // DEBUG

  void RenewDiscretizedTreeLeaves(CUDATree* cuda_tree);

  /*! \brief leaf_cat_l2: per leaf, the L2 term to add to lambda_l2 (nullptr: none) */
  void LaunchCalcLeafValuesGivenGradStat(CUDATree* cuda_tree, const double* leaf_cat_l2);

  /*! \brief Bottom-up post-pruning hook after ToHost/RebuildFromHostSplits and AddSplitGainOffset.
   *  Zero-cost no-op when config_->post_prune_gamma <= 0.0. */
  void ApplyPostPruneCUDA(CUDATree* tree, cudaStream_t stream, bool force_merge_windows);

  void NCCLReduceHistogram(const int pipeline, const int smaller_leaf_index);

  /*! \brief (re)build the compacted list of histogram bins this tree can read,
   *  from the histogram constructor's per-tree feature sample. Returns true
   *  when compaction is worthwhile (sampling active and a real reduction). */
  bool BuildNCCLReduceBinIndex();

  /*! \brief gather the used bins of `hist` into `cuda_nccl_reduce_buf_`
   *  (2 doubles per bin, or 2 floats in hist_fp32 mode), and the inverse. */
  void LaunchNCCLGatherBins(const hist_t* hist, double* out, int num_bins, cudaStream_t stream);
  void LaunchNCCLScatterBins(const double* in, hist_t* hist, int num_bins, cudaStream_t stream);
  void LaunchNCCLGatherBinsFP32(const float* hist, float* out, int num_bins, cudaStream_t stream);
  void LaunchNCCLScatterBinsFP32(const float* in, float* hist, int num_bins, cudaStream_t stream);

  /*! \brief one grouped all-reduce for a whole level's valid smaller-leaf
   *  histograms (replaces one collective per split; the level path is
   *  latency-bound, so this is the dominant multi-GPU optimization).
   *  Histogram locations are read on-device from the pair descriptors'
   *  smaller_struct->hist_in_leaf -- the pointer the construct kernel itself
   *  wrote through -- because the level flow does not maintain the host-side
   *  leaf_to_hist_index_map_. */
  void NCCLReduceLevelHistograms(const int num_pairs,
                                 const CUDAHybridPairDescriptor* custom_descs = nullptr,
                                 const bool wait_construct_event = true);

  void NCCLReduceVectorPairHistograms(const int smaller_leaf_index,
                                      const int num_targets,
                                      const uint8_t smaller_num_bits);

  /*! \brief Device-driven multi-GPU level histogram reduction (ReduceScatter or AllReduce)
   *  on nccl_stream_, handed off from/to caller_stream via events with zero host sync. */
  void NCCLReduceLevelHistogramsDevice(const CUDAHybridPairDescriptor* descs,
                                       const CUDADeviceLevelState* dls,
                                       int max_splits,
                                       bool all_16bit,
                                       cudaStream_t caller_stream);

  /*! \brief ReduceScatter SplitInfo AllGather + exact deterministic merge on nccl_stream_,
   *  handed off from/to caller_stream via events with zero host sync. */
  void NCCLAllGatherLevelBestSplitsDevice(const CUDAHybridPairDescriptor* descs,
                                          const CUDADeviceLevelState* dls,
                                          int num_pairs,
                                          cudaStream_t caller_stream);

  /*! \brief 2-leaf ReduceScatter SplitInfo AllGather for the leaf-wise tail. */
  void NCCLAllGatherPairBestSplitsDevice(int smaller_leaf, int larger_leaf,
                                         cudaStream_t caller_stream);

  /*! \brief Device-driven multi-GPU exact child-counts AllReduce (2 * max_splits ints)
   *  for non-constant-Hessian or weighted objectives, zero host sync. */
  void NCCLSyncDeviceLevelChildCounts(const CUDAHybridApplyDescriptor* apply_descs,
                                      const CUDADeviceLevelState* dls,
                                      int max_splits,
                                      cudaStream_t caller_stream);

  /*! \brief Prepare per-tree ReduceScatter feature-slice plan from bytree_mask.
   *  Populates nccl_rs_active_this_tree_, nccl_rs_finder_mask_, and device gather table. */
  void PrepareNCCLReduceScatterPlan(const std::vector<int8_t>& bytree_mask);

  /*! \brief compacted bin indices this tree reads (empty = reduce everything) */
  CUDAVector<int> cuda_nccl_reduce_bin_idx_;
  /*! \brief compacted valid pair indices for level all-reduce (construct_valid == 1) */
  std::vector<int> host_nccl_valid_pairs_;
  CUDAVector<int> cuda_nccl_valid_pairs_;
  /*! \brief persistent 1-int device staging buffer for scalar cross-rank NCCL consensus (e.g. hist_fp32) */
  CUDAVector<int32_t> cuda_nccl_scalar_i32_buf_;
  /*! \brief staging buffer for the compacted all-reduce / reduce-scatter (up to 2 doubles per bin) */
  CUDAVector<double> cuda_nccl_reduce_buf_;
  int nccl_reduce_num_bins_ = 0;

  // ---- NCCL ReduceScatter + SplitInfo AllGather state ----
  int nccl_num_ranks_ = 1;
  bool nccl_rs_active_this_tree_ = false;
  int nccl_rs_slice_bins_ = 0;
  int nccl_rs_my_bins_ = 0;
  std::vector<int8_t> nccl_rs_finder_mask_;
  std::vector<int> host_nccl_rs_gather_idx_;
  std::vector<int8_t> nccl_rs_cached_bytree_mask_;
  bool nccl_rs_plan_valid_ = false;
  CUDAVector<int> cuda_nccl_rs_gather_idx_;
  CUDAVector<NCCLCompactSplitInfo> cuda_nccl_split_send_buf_;
  CUDAVector<NCCLCompactSplitInfo> cuda_nccl_split_recv_buf_;
  CUDAVector<int> cuda_nccl_inner_to_real_feature_;
  CUDAVector<data_size_t> cuda_nccl_global_leaf_counts_;
  CUDAVector<data_size_t> cuda_nccl_child_counts_buf_;
  uint64_t nccl_hist_bytes_sent_ = 0;
  uint64_t nccl_split_bytes_sent_ = 0;
  uint64_t nccl_meta_bytes_sent_ = 0;
  uint64_t nccl_allreduce_bytes_ = 0;
  uint64_t nccl_rs_ag_bytes_ = 0;
  uint64_t nccl_collectives_count_ = 0;
  uint64_t nccl_trees_trained_ = 0;

  // Per-rank ring wire-traffic accounting (tree-learner collectives; exact double division at print time):
  //   AllReduce(msg_bytes)             -> 2 * (P-1)/P * msg_bytes
  //   ReduceScatter/AllGather(tot_b)   -> 1 * (P-1)/P * tot_b
  inline void RecordNCCLTraffic(uint64_t* category_bytes, uint64_t msg_bytes, bool is_allreduce) {
    *category_bytes += msg_bytes;
    ++nccl_collectives_count_;
    if (is_allreduce) {
      nccl_allreduce_bytes_ += msg_bytes;
    } else {
      nccl_rs_ag_bytes_ += msg_bytes;
    }
  }

  // Per-tree compact column data: transposes the on-GPU row-major bin matrix into
  // a column-major buffer for partition kernels, avoiding the 17 GB per-column
  // allocation in CUDAColumnData.
  void BuildCompactColumnView();
  // Lazy fallback of the packed split read (FALCATA_SPLIT_PACKED_READ): the
  // batched apply path reads the packed compact matrix directly, so the
  // column-major gather is skipped in BuildCompactColumnView; any classic
  // per-split Split() (leaf-wise tail, forced splits, batched-apply fallback
  // env) still needs the plain per-column buffer, so ApplySplit calls this
  // first to run the deferred gather once for the tree.
  /*! \brief Grow the per-tree compact column buffer, refusing with a sized
   *  message rather than a bare cudaMalloc OOM when it cannot fit. */
  void EnsureCompactColumnBuffer(const size_t needed_bytes, const int num_compact_cols,
                                 const data_size_t num_data);

  void EnsureClassicColumnView();

  // ---- colmajor_fill: when to make the column-major copy and how much to leave free after it ----
  /*! \brief device bytes training can still allocate once the first tree is done (see the definition) */
  size_t ColMajorFillReserveBytes() const;
  /*! \brief called at the start of every tree: lets the first tree run, then decides once */
  void MaybeInitColMajorFill();
  bool colmajor_fill_pending_ = false;
  int colmajor_fill_trees_seen_ = 0;

  // ---- colmajor_direct: which view holds the bin matrix (CUDAHistogramConstructor::ChooseViewRegime) ----
  /*! \brief device bytes training can still allocate once the regime's view exists (see the definition) */
  size_t DirectViewReserveBytes() const;
  /*! \brief whether the split kernels read the packed compact matrix in place (BuildCompactColumnView); otherwise
   *  they get the one-byte-per-value view of the sampled columns */
  bool PackedSplitReadUsable() const;
  /*! \brief whether training builds that one-byte split view at some tree (see the definition) */
  bool BuildsOneByteSplitView() const;
  /*! \brief whether every tree runs the quantized per-leaf construct, which reads the whole matrix (see the
   *  definition) */
  bool TreesReadFullMatrix() const;
  /*! \brief choose the regime for the current data and feature_fraction (CUDAHistogramConstructor::ChooseViewRegime:
   *  the static rule, mask whenever the compact regime does not fit); why goes to the log */
  void InitViewRegime(const char* why);
  /*! \brief the feature_fraction the regime was chosen for (ResetConfig re-chooses only when it changes) */
  double view_decided_ff_ = -1.0;

  CUDAVector<uint8_t> compact_column_buffer_;
  std::vector<int> compact_column_to_orig_;        // [slot] -> original column index
  std::vector<int> orig_column_to_compact_slot_;   // [col] -> slot, or -1
  // Per-slot precomputed metadata for the new (slot, row)-launched transpose:
  std::vector<size_t> slot_p_byte_host_;
  std::vector<int> slot_p_stride_host_;
  std::vector<int> slot_col_in_p_host_;
  bool slot_p_device_uploaded_ = false;
  CUDAVector<size_t> cuda_slot_p_byte_;
  CUDAVector<int> cuda_slot_p_stride_;
  CUDAVector<int> cuda_slot_col_in_p_;
  void UploadCompactSlotMetadataIfNeeded();
  void InvalidatePrefillMeta();
  void MaybePrefillNextCompactView();
  bool prefill_launched_this_tree_ = false;
  std::vector<int8_t> prefill_next_mask_;
  // Cross-tree overlapped metadata pre-staging (cuda_plan key compact_prefill_dt)
  PrefillMetaBatch prefill_meta_batch_;
  bool prefill_meta_ready_ = false;
  std::vector<int8_t> prefill_meta_bitmap_;
  CUDABestSplitFinder::PrecomputedBeforeTrain prefill_finder_state_;
  CUDAHistogramConstructor::PrecomputedFeatureState prefill_hist_feature_state_;
  // Static all-columns packed view + cached DeviceLevelFeatureSource generation
  bool static_packed_view_active_ = false;
  uint64_t static_packed_view_sig_ = 0;
  int static_packed_view_k_ = -1;
  uint64_t compact_col_signature_ = 0;
  // Published-view generation when compact_col_signature_'s view was installed;
  // a mismatch means someone replaced the table and we must reinstall.
  uint64_t col_view_generation_seen_ = 0;
  // packed split read: this tree's column view is the packed compact matrix
  // (no column-major gather ran yet; see EnsureClassicColumnView)
  bool compact_packed_view_active_ = false;
  // the device's L2 size, read once at Init: the strided 8-bit split read is cheap while the row matrix it reads fits
  size_t l2_cache_bytes_ = 0;
  // gather inputs stashed for the lazy fallback (device pointer + 4-bit flag)
  const uint8_t* compact_gather_src_ = nullptr;
  bool compact_gather_src_is_4bit_ = false;
  // whether the installed column view reads colmajor_direct's full view (a cache hit must keep it alive)
  bool column_view_reads_full_view_ = false;

  // Mirror of BasicLeafConstraints::Update for the CUDA path. Given a just-applied
  // numerical split on `inner_feature_index`, the parent leaf (`left_leaf`) and the
  // newly created leaf (`right_leaf`), and the (clamped) child outputs, update the
  // host-side per-leaf [min,max] constraint arrays.
  void UpdateLeafConstraints(
    const int left_leaf, const int right_leaf, const int inner_feature_index,
    const double left_value, const double right_value, const bool is_numerical_split);

  double ComputeMonotonePenaltyFactor(const CUDATree* tree, const int leaf_index) const;

  void PrepareAdvancedMonotoneBounds(const int slot, const int leaf_index);

  void RecomputeBestSplitForMonotoneLeaf(CUDATree* tree, const int leaf_index);

  bool UseShadowMonotoneTree() const {
    return use_monotone_intermediate_ || use_monotone_advanced_;
  }

  // ---- vector-leaf (multi-target) training ----
  // Full model target count T (= num_class when tree_mode=vector_leaf and num_class > 1),
  // and split-finding targets K = vec_sketch_targets_ in [2, min(T, 16)]. vec_num_targets_ is the number of histogram
  // planes: K, plus vec_hessian_planes_ <= K planes that hold single targets' Hessians when labels are missing.
  // When K < T or the objective has per-target varying Hessians (multiclass, multiclassova,
  // multi_label), SketchBoost projects/selects K gradient planes + a shared mean Hessian
  // for split scoring, then refits exact full-T Newton leaf values on GPU.
  enum class VecSketchMethod { kNone = 0, kTopK = 1, kRandomProj = 2, kRandomSample = 3 };
  int vec_full_targets_ = 0;
  int vec_num_targets_ = 0;
  int vec_sketch_targets_ = 0;
  int vec_hessian_planes_ = 0;
  std::vector<int> vec_hessian_group_;  // VectorLeafPlan::hessian_group
  std::vector<int> vec_plane_hessian_;  // per scored target: the plane with its own Hessian, or -1
  std::vector<int> vec_host_hessian_sources_;
  CUDAVector<int> cuda_vec_hessian_sources_;
  bool vec_labels_differ_ = false;
  VecSketchMethod vec_sketch_method_ = VecSketchMethod::kNone;
  bool vec_varying_hessian_ = false;
  bool vec_needs_full_refit_ = false;
  bool vec_single_plane_hess_ = false;
  // target_weights if any differs from 1, else empty: they weight the split search only (see VectorLeafPlan)
  std::vector<double> vec_target_weights_;
  uint64_t vec_sketch_iter_ = 0;
  // Unsketched full-[T * num_data] device pointers for the active tree (valid when vec_needs_full_refit_).
  const score_t* vec_full_gradients_ = nullptr;
  const score_t* vec_full_hessians_ = nullptr;
  CUDAVector<score_t> cuda_vec_sketch_gradients_;
  CUDAVector<score_t> cuda_vec_sketch_hessians_;
  CUDAVector<double> cuda_vec_target_energy_;
  CUDAVector<double> cuda_vec_refit_gh_;
  /*! \brief path_smooth refit: SmoothRefitStructure's array, and the nodes' sums and outputs */
  CUDAVector<int> cuda_vec_smooth_structure_;
  CUDAVector<double> cuda_vec_smooth_scratch_;
  /*! \brief labelled rows [leaf][target], with missing labels */
  CUDAVector<data_size_t> cuda_vec_label_count_;
  CUDAVector<data_size_t> cuda_vec_refit_global_cnt_;
  CUDAVector<int> cuda_vec_selected_targets_;
  CUDAVector<float> cuda_vec_proj_matrix_;
  // sqrt(target_weights) of the K gathered planes, and target_weights normalized to sum 1
  CUDAVector<float> cuda_vec_plane_scales_;
  CUDAVector<double> cuda_vec_hessian_weights_;
  bool vec_hessian_weights_uploaded_ = false;
  std::vector<float> vec_host_plane_scales_;
  /*! \brief the factor of target_weights on each plane's gradients this tree (VectorLeafReg::ForPlane) */
  std::vector<double> vec_plane_scales_;
  std::vector<int> vec_sketch_host_selected_;
  std::vector<float> vec_sketch_host_proj_;
  // Per-plane leaf-splits structs: slots [0, T) mirror the smaller leaf with
  // plane t's gradient sums / histogram pointer, slots [T, 2T) the larger leaf.
  // This is also the ROOT level's plane slab of the hybrid prefix (pair 0's
  // smaller role at [0, T), larger role at [T, 2T)).
  CUDAVector<CUDALeafSplitsStruct> vec_plane_structs_;
  /*! \brief vector leaves with monotone constraints: each leaf's output bounds, [leaf][searched target] */
  CUDAVector<VectorLeafBounds> cuda_vec_leaf_bounds_;
  // Hybrid level prefix: per-plane leaf-splits structs of a whole level, at
  // [(2 * pair + role) * T + t] over the same pair/role order as
  // hybrid_pair_slots_ (role 0 = smaller, 1 = larger). Plane 0 of each role is
  // a copy of the primary slot the partition wrote.
  CUDAVector<CUDALeafSplitsStruct> vec_level_plane_slots_;
  // Fan-out inputs of one level: the parent split info and left-child leaf
  // index of every applied split (device copies).
  std::vector<const CUDASplitInfo*> host_vec_fanout_infos_;
  std::vector<int> host_vec_fanout_left_leaves_;
  CUDAVector<const CUDASplitInfo*> cuda_vec_fanout_infos_;
  CUDAVector<int> cuda_vec_fanout_left_leaves_;
  CUDAVector<double> cuda_vec_root_partials_;
  CUDAVector<double> cuda_vec_root_sums_;
  // Quantized vector-leaf batched level descriptors: T contiguous blocks of num_pairs descriptors,
  // where plane t points smaller_struct/larger_struct at plane t of each pair's slab.
  std::vector<CUDAHybridPairDescriptor> host_vec_plane_pair_descs_;
  CUDAVector<CUDAHybridPairDescriptor> cuda_vec_plane_pair_descs_;
  // Per-target root sums (host copies of the per-plane InitValues readbacks).
  std::vector<double> vec_root_sum_gradients_;
  std::vector<double> vec_root_sum_hessians_;
  // Refuse dataset/config shapes the vector flow does not cover.
  void CheckVectorLeafSupported() const;
  void ResolveVectorSketchConfig();
  // whether the split search uses a shared mean Hessian and the leaves are refitted: depends on the labels too
  void ResolveVectorHessianMode();
  void PrepareVectorSketchBeforeTrain(const data_size_t* bag_indices, data_size_t root_num_data);
  void RefitFullVectorLeavesCUDA(CUDATree* tree);
  /*! \brief multi-target tree_growth=oblivious, whose grower keeps its own histograms */
  bool GrowsObliviousVectorTrees() const;
  /*! \brief the refit under path_smooth; the host tree must be complete */
  void RefitFullVectorLeavesSmoothCUDA(CUDATree* tree, double min_sum_hessian);
  void LaunchVectorRootOutputKernel(CUDALeafSplitsStruct* planes);
  void LaunchVectorInitRootPlanesKernel(const data_size_t* leaf_splits_init_indices,
                                        data_size_t root_num_data,
                                        bool copy_sums_to_host);
  /*! \brief Size the per-plane buffers for vec_sketch_targets_ + vec_hessian_planes_ planes */
  void ResizeVectorPlanes();
  void LaunchVectorLeafLabelCountKernel(const uint32_t* label_missing, int num_leaves, data_size_t* out_label_count);
  /*! \brief tree_growth=oblivious for multi-target vector leaves: grow the tree, and refit its leaves if need be */
  void TrainObliviousVectorTree(CUDATree* tree);
  void LaunchVectorSmoothRefitKernel(const VectorLeafSmoothRefit& refit, double* leaf_value_scalar);
  const score_t* VectorPlaneHessianPtr(int plane) const {
    return vec_single_plane_hess_ ? hessians_ : (hessians_ + static_cast<size_t>(plane) * num_data_);
  }
  // target_weights: normalized weights of the mean, or nullptr for the plain mean
  void LaunchVectorMeanHessianKernel(const score_t* full_hessians, const double* target_weights,
                                     score_t* out_mean_hessian, data_size_t num_data, int num_targets);
  void LaunchSketchTargetEnergyKernel(const score_t* full_gradients, const data_size_t* bag_indices,
                                      data_size_t num_used, data_size_t num_data, int num_targets,
                                      double* out_energy);
  // plane_scales: a factor per gathered plane, or nullptr for plain copies
  void LaunchSketchGatherTargetsKernel(const score_t* full_gradients, const int* selected_targets,
                                       const float* plane_scales, data_size_t num_data, int num_sketch, score_t* out_sketch_grad);
  void LaunchSketchRandomProjKernel(const score_t* full_gradients, const float* proj_matrix,
                                    data_size_t num_data, int num_targets, int num_sketch,
                                    score_t* out_sketch_grad);
  void LaunchVectorRefitFullLeafValuesKernel(const score_t* full_gradients, const score_t* full_hessians,
                                             const data_size_t* data_indices,
                                             const data_size_t* leaf_data_start,
                                             const data_size_t* leaf_num_data,
                                             data_size_t num_data, int num_leaves, int num_targets,
                                             double lambda_l1, double lambda_l2, double max_delta_step,
                                             double min_sum_hessian_in_leaf,
                                             double* out_leaf_values_vec, double* out_leaf_value_scalar);
  void LaunchVectorRefitFullLeafSumsKernel(const score_t* full_gradients, const score_t* full_hessians,
                                           const data_size_t* data_indices,
                                           const data_size_t* leaf_data_start,
                                           const data_size_t* leaf_num_data,
                                           data_size_t num_data, int num_leaves, int num_targets,
                                           double* out_gh_sums);
  void LaunchVectorRefitApplyLeafValuesKernel(const double* gh_sums,
                                              const data_size_t* global_leaf_num_data,
                                              int num_leaves, int num_targets,
                                              double lambda_l1, double lambda_l2, double max_delta_step,
                                              double min_sum_hessian_in_leaf,
                                              double* out_leaf_values_vec, double* out_leaf_value_scalar);

  /*! \brief invalidate cached label/weight rarity (Init, ResetTrainingData, field/objective change). */
  void RefreshRareBinaryClassCache();
  /*! \brief resolve effective_quant_bins_, fixedpoint_robust_scale_, and effective_quant_train_renew_leaf_
   *  for quantized training using the lazy rare_binary_labels_ cache. */
  void ResolveQuantBins(bool is_constant_hessian);
  void OnRareBinaryStepLimitConfigChanged(const Config* old_config) override;
  // Root init of the plane structs (BeforeTrain tail).
  void VectorInitRootPlanes(const data_size_t* leaf_splits_init_indices,
                            const data_size_t root_num_data);
  // Per-pair search: per-plane construct + subtract, then the vector finder.
  void EnqueuePairBestSplitSearchVector(const CUDATree* tree,
    const int smaller_leaf_index, const int larger_leaf_index);
  // Refresh the plane structs from the just-applied split (partition wrote the
  // primary smaller/larger structs; planes add per-target sums/values and the
  // plane histogram pointers).
  /*! \brief monotone constraints: bound the outputs of a split's children, per searched target */
  void LaunchVectorSplitLeafBoundsKernel(const CUDASplitInfo* split_info, const int left_leaf, const int right_leaf,
                                         const int monotone_type);
  void LaunchVectorPlaneFanOutKernel(const CUDASplitInfo* best_split_info,
    const int left_leaf_index);
  // Level-batched counterpart: refresh every plane struct of a level's applied
  // splits from the primary slots the batched apply wrote.
  void VectorLevelPlaneFanOut(const std::vector<HybridAppliedSplit>& applied);
  void LaunchVectorLevelPlaneFanOutKernel(const int num_pairs);
  // Per-plane histogram phase + vector find of one level (the vector branch of
  // EnqueueLevelBestSplitSearch); plane_slab holds this level's plane structs.
  void EnqueueLevelHistogramsAndFindVector(const int num_pairs,
    const data_size_t max_num_data_in_smaller_leaf,
    const bool any_bit_change_copy,
    CUDALeafSplitsStruct* plane_slab);

  // cuda_plan key forest_batched (EnableForestSlot, SetTreeCount, SetNextTreeSample)
  bool forest_slot_ = false;
  // cuda_plan key forest_single_job_device (SetForestSoloTree): this tree is its group's only one
  bool forest_solo_ = false;
  /*! \brief whether other slot threads may launch while this tree trains: a forest slot not training a group's only
   *  tree. Their legacy-stream launches would join this thread's stream capture, so no capture and no device-driven
   *  level flow then. */
  bool ForestSlotShared() const { return forest_slot_ && !forest_solo_; }
  bool forest_private_column_view_ = false;
  bool multigpu_ensemble_shard_ = false;
  /*! \brief the reason of the last warning that cuda_precision=fp32 has no effect on these vector leaves */
  std::string warned_fp32_reason_;
  // the learner whose bin matrix (CUDARowData, read-only after its Init) this slot's histogram constructor shares
  const CUDASingleGPUTreeLearner* forest_row_data_source_ = nullptr;
  std::unique_ptr<CUDAColumnData> private_column_view_;
  std::vector<int> forest_next_sample_;
  bool forest_next_sample_ready_ = false;
  struct CUDADrawState : SerialDrawState {
    using SerialDrawState::SerialDrawState;
    TreeCounters counters;
    CUDAVector<int8_t> error_feedback;
    CUDAVector<CUDARandom> randoms;
    CEGBHistorySnapshot cegb_history;
    bool has_cegb_history = false;
    std::vector<int> forest_sample;
    bool forest_sample_ready = false;
  };
  // cuda_plan key multiclass_concurrent: per-slot non-blocking streams & async state
  CUDASingleGPUTreeLearner* multiclass_ef_source_ = nullptr;
  cudaStream_t multiclass_exec_stream_ = nullptr;
  cudaStream_t multiclass_tree_stream_ = nullptr;
  cudaEvent_t multiclass_done_event_ = nullptr;
  bool multiclass_stream_active_ = false;
  double* pinned_multiclass_root_sums_ = nullptr;
  double* pinned_post_prune_leaf_val_ = nullptr;
  size_t pinned_post_prune_leaf_val_cap_ = 0;
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  void EnqueueSelectiveDeviceReadback(const CUDADeviceLevelConfig& cfg, int splits, cudaStream_t stream);
  void FinishSelectivePrefixAndStartHostLoop(AsyncTrainState* state);
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  /*! \brief the column view this learner installs its per-tree views into: its private one (forest slots) or the
   *  dataset's */
  CUDAColumnData* ColumnView() const {
    return private_column_view_ ? private_column_view_.get() :
      const_cast<CUDAColumnData*>(train_data_->cuda_column_data());
  }

  // number of threads on CPU
  int num_threads_;

  // FALCATA_FIXEDPOINT_QUANT: non-stochastic near-lossless quant mode.
  // Resolved once in Init so the histogram constructor and the gradient
  // discretizer share the same effective quant bin count.
  bool fixedpoint_quant_ = false;
  // Outlier-robust gradient scale within fixed-point mode (default ON when
  // fixedpoint_quant_ is on; disabled by cuda_plan=auto,robust_scale:off or
  // automatically on rare binary data unless robust_scale is set explicitly).
  bool fixedpoint_robust_scale_ = false;
  // Resolved exact leaf renewal flag (config_->quant_train_renew_leaf, or
  // auto-enabled on rare binary fixedpoint data when not set explicitly).
  bool effective_quant_train_renew_leaf_ = false;
  // True when at least one #1245 rare-class override (bins, robust_scale, or leaf renewal) is active.
  bool rare_binary_override_active_ = false;
  // Lazy cache of label/weight rarity only (-1 = unknown/invalidated, 0 = not rare, 1 = rare).
  // Invalidated on Init / ResetTrainingData / in-place field or objective changes.
  int8_t rare_binary_labels_ = -1;
  // Explicit per-member rarity override from CUDAEnsembleTrainer (-1 = compute from LabelMetadata).
  int8_t rare_binary_override_ = -1;
  // Lazy cache of stochastic 50:1 extreme binary imbalance (-1 = unknown, 0 = balanced, 1 = extreme).
  int8_t stochastic_binary_imbalanced_ = -1;
  data_size_t quant_global_active_rows_ = -1;
  int8_t quant_global_binary_imbalanced_ = -1;
  bool logged_rare_distributed_ = false;

  /*! \brief the batched construct's saturation floor for this device (160 x SM count / 170,
   *  clamped to [10, 5120]; 0 = the plan's value), see Init */
  int construct_saturation_floor_ = 0;
  int effective_quant_bins_ = 0;

  // CUDA components for tree training

  // leaf splits information for smaller and larger leaves
  std::unique_ptr<CUDALeafSplits> cuda_smaller_leaf_splits_;
  std::unique_ptr<CUDALeafSplits> cuda_larger_leaf_splits_;
  // hybrid growth phase-1 state: per-split (smaller, larger) struct slots for the
  // pairs of one level (2 slots per applied split, reused across levels), and the
  // host copy of the device per-leaf best-split cache. The slots are one device
  // slab of bare CUDALeafSplitsStructs (they are only ever written/read by the
  // split kernels through their struct pointers); allocating num_leaves + 2
  // CUDALeafSplits objects instead costs ~3 cudaMallocs each (~3000 calls,
  // ~3.7 ms) inside the first Train() call.
  bool use_hybrid_growth_ = false;
  CUDAVector<CUDALeafSplitsStruct> hybrid_pair_slots_;
  std::vector<CUDASplitInfo> host_leaf_best_splits_;
  std::vector<CUDAHybridPairDescriptor> host_hybrid_pair_descs_;
  CUDAVector<CUDAHybridPairDescriptor> cuda_hybrid_pair_descs_;
  std::vector<CUDATreeBatchSplit> host_tree_batch_splits_;
  std::vector<CUDAHybridApplySplitInput> host_apply_split_inputs_;
  /*! \brief the final level's split-inner wrote the leaf map inline; the
   *  tree-end materialize covers only hybrid_map_residual_leaves_ */
  bool hybrid_map_final_written_ = false;
  std::vector<int> hybrid_map_residual_leaves_;
  /*! \brief cuda_plan key skip_empty_tail: ArbitrateLevelBudget's last level splits every candidate leaf, the leaf
   *  budget does not bind and every child sits at max_depth; set by the level prefix when it ended on such a level */
  bool level_completes_tree_ = false;
  bool prefix_completes_tree_ = false;
  /*! \brief cuda_plan key dirty_final_slots: the tree's leaf count before the final level that completed the level
   *  prefix (prefix_completes_tree_), -1 otherwise */
  int prefix_final_leaves_before_ = -1;
  /*! \brief cuda_plan key readback_kernel: mapped pinned staging of the tree end's readbacks (the tree's pooled slab
   *  in CUDATree::ToHost, the exact leaf counts), its device alias (nullptr where the device cannot map it) and size */
  void* readback_staging_ = nullptr;
  void* readback_staging_device_ = nullptr;
  size_t readback_staging_bytes_ = 0;
  /*! \brief readback_staging_ of at least `bytes` bytes, or false (key off or no mapping: use cudaMemcpy) */
  bool EnsureReadbackStaging(size_t bytes);
  /*! \brief cuda_plan key early_leaf_map: the residual leaves' map pass was launched with the final level, when
   *  the tree had hybrid_map_early_num_leaves_ leaves (a leaf-wise tail split after it re-runs the pass) */
  bool hybrid_map_early_written_ = false;
  int hybrid_map_early_num_leaves_ = 0;
  /*! \brief cuda_plan key final_readback_first: the early map pass is due, launched by FlushEarlyLeafMap from the
   *  tree end's ToHost right after the tree's device copy (if no flush runs, the tree end writes the residual leaves
   *  as without early_leaf_map) */
  bool hybrid_map_early_pending_ = false;
  void FlushEarlyLeafMap(const CUDATree* tree);
  /*! \brief cuda_plan key final_readback_first: the tree end's slab and leaf-count readbacks launched ahead of the
   *  final level's split batch readback (PrefetchTreeReadback): the tree's leaf count then (0: none), and whether
   *  the counts were copied too (behind the slab in readback_staging_, as in Train's early_to_host) */
  int prefetched_tree_num_leaves_ = 0;
  bool prefetched_tree_counts_ = false;
  void PrefetchTreeReadback(const CUDATree* tree);
  // hybrid growth: single-sync (speculative) level pipeline
  // (FALCATA_HYBRID_ONE_SYNC, default on; "0" keeps the classic two-sync flow)
  bool use_hybrid_one_sync_ = false;
  bool selective_active_ = false;
  /*! \brief the controller that grew the current tree (FALCATA_DEBUG=diag reason line), set where each one runs */
  GrowthRoute growth_route_ = GrowthRoute::kClassic;
  /*! \brief why DeviceLevelsToRun refused a device_levels prefix this tree (kNone: it did not, or was not asked) */
  DeviceTreeReason device_levels_refusal_ = DeviceTreeReason::kNone;
  /*! \brief the last reason line this learner printed (LogDeviceTreeFallback prints only changes) */
  std::string last_device_tree_fallback_line_;
#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  // ---- cuda_plan key device_levels state ----
  bool device_tree_completed_ = false;
  bool device_levels_logged_ = false;
  bool device_levels_fallback_logged_ = false;
  bool device_levels_ready_ = false;
  bool device_levels_disabled_ = false;
  /*! \brief PlanDeviceTreeChunks' pair chunk: -1 not yet planned (or no complete tree), else the most pairs one chunk
   *  of a level's search takes (the widest search's pairs: no chunking) */
  int device_tree_chunk_pairs_ = -1;
  /*! \brief PlanDeviceTreeChunks: one pair per chunk exceeds the free memory; the host level loop grows the trees */
  bool device_tree_scratch_refused_ = false;
  /*! \brief categorical datasets: whether every categorical feature's bin-range cap fits the inner bitset stride
   *  (PlanDeviceTreeChunks; -1 not yet made, 0 no: the host level loop with reason categorical). The presized record's
   *  memory is part of the plan's fixed scratch (over the budget: scratch_too_large) */
  int device_tree_cat_gate_ = -1;
  /*! \brief pairs SetupDeviceLevels sized the block map and descriptors for (the widest search), and the per-pair
   *  search scratch for (one chunk) */
  int device_level_max_pairs_ = 0;
  int device_level_scratch_pairs_ = 0;
  /*! \brief the block map (CUDADeviceLevelConfig::construct_block_start), the select's global scratch (a level wider
   *  than kDeviceTreeSharedSplits) and the pair chunks' states */
  CUDAVector<int> cuda_device_level_block_start_;
  CUDAVector<int> cuda_device_level_select_leaves_;
  CUDAVector<double> cuda_device_level_select_gains_;
  CUDAVector<unsigned int> cuda_device_level_select_bits_;
  CUDAVector<int2> cuda_device_level_select_gaps_;
  CUDAVector<CUDADeviceLevelState> cuda_device_level_chunk_states_;
  CUDAVector<CUDADeviceLevelState> cuda_device_level_state_;
  // the select / pairs kernels' inputs in device memory (the apply's pairs block reads them there), uploaded per tree
  CUDAVector<CUDADeviceLevelConfig> cuda_device_level_config_;
  CUDADeviceLevelConfig host_device_level_config_;
  CUDAVector<int> cuda_device_level_journal_;
  // selective trees: the applied splits' best-split records (device journal, mapped pinned readback)
  CUDAVector<CUDASplitInfo> cuda_selective_prefix_split_infos_;
  void* pinned_selective_prefix_split_infos_ = nullptr;
  size_t pinned_selective_prefix_split_infos_count_ = 0;
  // selective trees with categorical features: per-record inner threshold bin snapshots
  CUDAVector<uint32_t> cuda_selective_prefix_cat_inner_;
  void* pinned_selective_prefix_cat_inner_ = nullptr;
  size_t pinned_selective_prefix_cat_inner_count_ = 0;
  bool selective_prefix_logged_ = false;
  /*! \brief selective trees: the relaunched body's flag (mapped pinned, 4 ints) and its device alias; the bodies
   *  relaunched for the current tree and whether its hand-off level was binding */
  int* pinned_device_level_flag_ = nullptr;
  int* device_level_flag_device_ = nullptr;
  int selective_bodies_ = 0;
  bool selective_binding_ = false;
  /*! \brief selective trees: the unrolled levels end with level U's select on the device and the flag (the previous
   *  tree went past them), instead of the host's boundary test on the speculative readback */
  bool selective_device_boundary_ = false;
  // ---- cuda_plan key selective_r3_device: live device-driven parallel R3 buffers ----
  bool selective_r3_completed_ = false;
  bool r3_live_oom_ = false;
  char* r3_live_device_blob_ = nullptr;
  char* r3_live_par_state_ = nullptr;
  CUDAVector<CUDASplitInfo> r3_live_rec_info_;
  CUDAVector<uint32_t> r3_live_rec_cat_inner_;
  CUDAVector<data_size_t> r3_live_rec_data_start_;
  CUDAVector<data_size_t> r3_live_rec_num_data_;
  CUDAVector<int> r3_live_leaf_live_;
  char* r3_live_final_device_ = nullptr;
  char* r3_live_final_pinned_ = nullptr;
  size_t r3_live_final_bytes_ = 0;
  int* r3_live_flag_pinned_ = nullptr;
  int* r3_live_flag_device_ = nullptr;
  int r3_live_num_leaves_ = 0;
  int r3_live_record_capacity_ = 0;
  int r3_live_cat_inner_stride_ = 0;
  int* pinned_device_level_journal_ = nullptr;
  size_t device_level_journal_size_ = 0;
  CUDAVector<CUDAHybridGraphFeatureMeta> cuda_device_level_feature_meta_;
  CUDAVector<CUDAHybridGraphFeatureSource> cuda_device_level_feature_source_;
  CUDAVector<double> cuda_device_level_real_thresholds_;
  std::vector<CUDAHybridGraphFeatureSource> host_device_level_feature_source_;
  const CUDAColumnData* device_level_feature_source_col_data_ = nullptr;
  uint64_t device_level_feature_source_gen_ = 0;
  bool device_level_feature_source_valid_ = false;
  cudaEvent_t device_level_select_event_ = nullptr;
  std::vector<int> device_level_batch_info_;
  // the last device levels' applied splits per level (from the journal's level tags)
  std::vector<int> device_level_journal_counts_;
  std::vector<int> device_level_batch_slice_;
  std::vector<HybridAppliedSplit> device_level_applied_;
  std::vector<std::unique_ptr<DeviceLevelGraph>> device_level_graphs_;
  std::vector<std::vector<const void*>> selective_graph_candidates_;
  bool device_level_graph_disabled_ = false;
  bool disable_device_level_graph_ = false;
  int device_level_graph_hits_ = 0;
  int device_level_graph_misses_ = 0;
  // cuda_plan key device_level_graph_update: a cached exec refused an in-place update (a topology change)
  bool device_level_graph_update_failed_ = false;
  int device_level_graph_update_hits_ = 0;
  int device_level_graph_update_misses_ = 0;
  // the cudaGraphExecUpdateResult of the last refused update (-1: none), for FALCATA_DEBUG=diag
  int device_level_graph_update_last_refusal_ = -1;
  // ---- cuda_plan key device_bynode_masks state ----
  CUDADeviceBynodeConfig device_bynode_cfg_ = {};
  // the row table (a pointer per leaf slot, padded to 256 bytes), then the rows
  CUDAVector<int8_t> cuda_bynode_rows_;
  size_t bynode_table_bytes_ = 0;
  // the row slots the rows and lists were built for (pair chunking: 1 + 2 * chunk pairs; else one per leaf slot)
  int bynode_row_slots_ = 0;
  CUDAVector<int> cuda_bynode_tasks_;
  CUDAVector<uint64_t> cuda_bynode_keys_;
  CUDAVector<int> cuda_bynode_sample_;
  CUDAVector<int> cuda_bynode_task_inner_;
  // the sample inputs last uploaded (CUDADeviceBynodeConfig::sample's layout), and this tree's
  std::vector<int> host_bynode_sample_;
  std::vector<int> bynode_sample_scratch_;
  std::vector<int> bynode_candidates_scratch_;
  // the side stream the mask kernels run on beside the construct, its fork and join events
  cudaStream_t bynode_stream_ = nullptr;
  cudaEvent_t bynode_fork_event_ = nullptr;
  cudaEvent_t bynode_join_event_ = nullptr;
  bool bynode_join_pending_ = false;
  // dedicated non-blocking streams for device_level_graph capture (#1534): graphs are captured on
  // these streams (so sibling threads on legacy stream 0 never depend on a capturing blocking stream)
  // and launched on find_stream.
  cudaStream_t device_level_capture_stream_ = nullptr;
  cudaStream_t device_level_capture_tree_stream_ = nullptr;
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED
  std::vector<SelectiveApplied> sel_applied_;
  std::vector<SelectiveFrontier> sel_frontier_;
  std::vector<int> sel_leaf_parent_;    // hybrid leaf -> applied record id (-1 root)
  std::vector<int> sel_leaf_depth_;
  std::vector<int> sel_leaf_classic_;   // classic leaf index (last simulation)
  std::vector<int> sel_leaf_frontier_;  // hybrid leaf -> frontier idx (per level)
  std::vector<char> sel_leaf_live_;
  std::vector<int> sel_free_leaves_;    // recycled hybrid leaf indices (LIFO)
  std::vector<int> sel_order_;          // last simulation: greedy order (applied ids, ~frontier idx)
  std::vector<int> sel_order_classic_leaf_;
  std::vector<int> sel_level_apply_;    // applied record ids to apply this level
  std::vector<CUDACollapseWindow> sel_collapse_windows_;
  std::vector<int> sel_freed_hist_slots_;
  // vector-leaf mode: this level's host snapshot of the per-leaf payload slab
  // (kNumVecPayloadFields * T doubles per hybrid leaf), read once per level
  // right after the best-split readback
  std::vector<double> sel_leaf_vec_payloads_;
  int sel_num_allocated_ = 0;           // peak hybrid leaf count (dirty hist slots)
  int sel_num_splits_ = 0;              // applied splits surviving readback bookkeeping
  int sel_last_peak_ = 0;               // sel_num_allocated_ of the finished tree
  // churn statistics (FALCATA_HYBRID_DEBUG): applied / displaced split totals
  int64_t sel_stat_applied_ = 0;
  int64_t sel_stat_displaced_ = 0;
  int64_t sel_stat_levels_ = 0;
  int64_t sel_stat_trees_ = 0;
  int64_t sel_stat_sim_ns_ = 0;
  int64_t sel_stat_ties_ = 0;  // equal-gain resolutions in RunSelectiveLevel (SelectiveTieBreak calls)
  int sel_first_tie_ = -1;     // the level's first tie-break pop index (-1: none)
  // R3 shadow state (FALCATA_DEBUG=r3shadow): device and pinned blobs of the same layout (SelectiveR3ShadowLaunch), the
  // side stream, the per-level timing events and records of the current tree, the mismatch counters
  struct SelectiveR3ShadowLevel {
    int level;
    int handoff;
    int binding;
    int applied;    // live applied records before the level (A)
    int frontier;   // valid frontier candidates (S)
    int pops;
    int reuse;      // leading pops equal to the last level's (frontier picks renamed to their records)
    int collapsed;
    int created;
    int mismatch;
    double sim_us;
    int ties;       // SelectiveTieBreak calls of the host simulation
    int tie_at;     // the pop index of the first one (-1 none)
    int eqgain;     // equal-gain pairs among the live candidates (applied records and frontier), sorted neighbours
    int par_resumes;    // the parallel kernel's exact best-first resumes from a tie (-1 not run)
    int par_resume_at;  // the level's resume pop (-1 none)
    int par_rounds;  // its merges that rebuilt the order from the records
    double shadow_host_us;
    int ev;         // first of this level's 8 events: sequential kernel start/stop, marks 0-3, parallel start/stop
    int marks;      // bit i: mark i recorded
  };
  char* r3_device_blob_[2] = {nullptr, nullptr};  // per path (sequential, parallel)
  char* r3_pinned_blob_[2] = {nullptr, nullptr};
  char* r3_par_state_ = nullptr;  // the parallel kernel's kept order (CUDASelectiveR3Persist, order_buf)
  int r3_record_capacity_ = 0;
  int r3_blob_num_leaves_ = 0;  // the num_leaves the blobs and the kept order were sized for
  cudaStream_t r3_stream_ = nullptr;
  std::vector<cudaEvent_t> r3_events_;
  std::vector<SelectiveR3ShadowLevel> r3_levels_;
  int r3_pre_records_ = 0;
  std::vector<int> r3_prev_order_;
  std::vector<int> r3_prev_classic_;
  bool r3_pending_mark0_ = false;
  int64_t r3_tree_levels_start_ = 0;
  int64_t r3_stat_levels_ = 0;
  int64_t r3_stat_mismatches_ = 0;
  // reusable device slab for CUDATree's per-tree arrays (see CUDATree ctor)
  CUDAVector<uint8_t> cuda_tree_pool_buffer_;
  // reusable growth buffers for the categorical split record of the tree being grown (see CUDATreeCatArena)
  CUDATreeCatArena cuda_tree_cat_arena_;
  // persistent blocking stream borrowed by CUDATree instances during tree growth (zero per-tree stream create/destroy)
  cudaStream_t cuda_tree_stream_ = nullptr;
  // chunked refcounted device arena for retained per-tree cuda_leaf_value_ slices
  CUDATreeLeafArena cuda_tree_leaf_arena_;
  // previous tree's final leaf count, used to pre-reserve CUDATree host vectors during BeforeTrain() overlap
  int last_tree_num_leaves_ = 0;
  // whether BeforeTrain deferred the root-sum readback (single-sync flow); the
  // readback (plus the root leaf-output init) then happens lazily in
  // EnsureRootSumsReadBack on the paths that need host root sums
  bool root_sums_deferred_ = false;
  /*! \brief cuda_plan key async_tree_start: kept host copies of BuildCompactColumnView's local slot tables */
  TreeStartUploads tree_start_uploads_;
  // data partition that partitions data indices into different leaves
  std::unique_ptr<CUDADataPartition> cuda_data_partition_;
  // for histogram construction
  std::unique_ptr<CUDAHistogramConstructor> cuda_histogram_constructor_;
  std::unique_ptr<CUDAWideTreeLearner> cuda_wide_tree_learner_;
  bool wide_mode_requested_ = false;
  // cuda_plan key forest_count_hist: codes per gradient array (shared with the forest slots) and the diag line's state
  std::shared_ptr<CUDACountHistCache> count_hist_cache_;
  bool count_hist_logged_ = false;
  // a tree started and not completed (Train threw): the next Train resets what it would take from it
  bool tree_in_progress_ = false;
  // One-shot override forcing Train() to bypass hybrid/selective/device-level paths and run the
  // classic per-split loop (used when an async tree retries after detecting an empty leaf).
  bool force_classic_growth_once_ = false;
  // One-shot flag instructing BeforeTrain() to reuse the already-discretized gradient/hessian
  // buffer on classic retry so quant_ef residuals are not applied twice.
  bool reuse_discretized_gradients_once_ = false;
  // FALCATA_TEST_FOREST_ABORT_TREE: trees the booster learner started in forest mode, and whether the hook fired
  int forest_main_trees_started_ = 0;
  bool injected_tree_failure_ = false;
  // cuda_plan key tree_meta_batch: staging of the tree start's metadata uploads (see cuda_meta_batch.hpp)
  TreeStartMetaBatch tree_meta_batch_;
  // for best split information finding, given the histograms
  std::unique_ptr<CUDABestSplitFinder> cuda_best_split_finder_;
  // gradient discretizer for quantized training
  std::unique_ptr<CUDAGradientDiscretizer> cuda_gradient_discretizer_;
  // native GPU oblivious (symmetric) tree trainer (lazily constructed when tree_growth=oblivious)
  std::unique_ptr<CUDAObliviousTreeTrainer> cuda_oblivious_trainer_;
  std::unique_ptr<CUDAObliviousVectorTrainer> cuda_oblivious_vector_trainer_;
  uint64_t cuda_oblivious_tree_counter_ = 0;
  double oblivious_hessian_ridge_quanta_ = 0.0;
  mutable bool oblivious_partition_deferred_ = false;
  mutable int oblivious_partition_num_leaves_ = 0;
  void EnsureObliviousPartitionMaterialized(bool force_row_order = false) const;
  // native GPU per-node sparse oblique tree trainer (lazily constructed when split_axis=sparse_oblique)
  std::unique_ptr<CUDASparseObliqueTrainer> cuda_sparse_oblique_trainer_;
  uint64_t cuda_sparse_oblique_tree_counter_ = 0;
  // native GPU era-aware / directional era tree trainer (lazily constructed when era_split_mode != none)
  std::unique_ptr<CUDAEraTreeTrainer> cuda_era_trainer_;
  std::unique_ptr<CUDAPiecewiseLinearTreeTrainer> cuda_pl_trainer_;

  std::vector<int> leaf_best_split_feature_;
  // FALCATA_DEBUG=bynode only: the per-node feature mask each leaf was last searched with
  std::vector<std::vector<int8_t>> debug_bynode_masks_;
  std::vector<uint32_t> leaf_best_split_threshold_;
  std::vector<uint8_t> leaf_best_split_default_left_;
  mutable std::vector<data_size_t> leaf_num_data_;
  mutable std::vector<data_size_t> leaf_data_start_;
  std::vector<double> leaf_sum_gradients_;
  std::vector<double> leaf_sum_hessians_;
  // A completed, narrowly gated whole tree may omit host child statistics and discretizer bit updates.
  // These caches then cannot feed host growth/CPU renewal. BeforeTrain rebuilds the active root before
  // clearing this flag; subsequent ordinary splits populate every newly active child before it is read.
  mutable bool whole_host_leaf_cache_stale_ = false;
  // host-side per-leaf monotone constraints (basic method). [-DBL_MAX, +DBL_MAX]
  // means unconstrained. Empty/unused when monotone_constraints is not set.
  std::vector<double> leaf_constraint_min_;
  std::vector<double> leaf_constraint_max_;
  // per-inner-feature monotone constraint, mapped from the real-indexed
  // config_->monotone_constraints; empty when monotone_constraints is not set.
  std::vector<int8_t> monotone_constraints_;
  bool use_monotone_constraints_;
  bool use_monotone_intermediate_ = false;
  bool use_monotone_advanced_ = false;
  std::unique_ptr<LeafConstraintsBase> cuda_leaf_constraints_;
  std::unique_ptr<Tree> monotone_shadow_tree_;
  std::vector<SplitInfo> monotone_best_splits_;
  CUDAVector<CUDALeafSplitsStruct> monotone_leaf_splits_cache_;
  int smaller_leaf_index_;
  int larger_leaf_index_;
  int best_leaf_index_;
  int num_cat_threshold_;
  bool has_categorical_feature_;
  // whether need to select features by node
  bool select_features_by_node_;
  // cuda_plan key level_bynode_masks: per-node masks keyed by (feature_fraction_seed, tree count, node path) in
  // every flow (feature_fraction_bynode or feature_fraction_bylevel < 1, no interaction constraints)
  bool bynode_keyed_ = false;
  // ... and the level flows run with them (the batched level kernels and apply are available)
  bool bynode_level_masks_ = false;
  // cuda_plan key device_bynode_masks: this tree's masks are drawn on the device (BeginDeviceBynode .. EndDeviceBynode)
  bool device_bynode_active_ = false;
  // trees this learner has trained (the tree part of the node keys)
  uint64_t bynode_tree_count_ = 0;
  // trees trained since Init, whatever the parameters were (the CPU learner's ColSampler counts the same)
  uint64_t tree_count_ = 0;
  // per leaf index: the key of the node the leaf currently is
  std::vector<uint64_t> bynode_node_key_;
  // vector leaves with extra_trees: the keys of the level's searched leaves, two per pair
  std::vector<uint64_t> level_node_keys_;
  // per-split loop: host rows of the keyed masks of the pair's two leaves
  std::vector<int8_t> bynode_pair_masks_[2];
  // level flows: the leaves of the level's mask rows
  std::vector<int> bynode_level_leaves_;
  // level flows: each row's sampled inner features, rows in bynode_level_leaves_ order (CSR)
  std::vector<int> bynode_row_feature_begin_;
  std::vector<int> bynode_row_features_;
  std::vector<int> bynode_one_row_features_;
  // level flows: the leaves the level searches, before UploadLevelNodeMasks filters them
  std::vector<int> level_search_leaves_;

  std::vector<int> categorical_bin_to_value_;
  std::vector<int> categorical_bin_offsets_;

  mutable CUDAVector<double> cuda_leaf_gradient_stat_buffer_;
  mutable CUDAVector<double> cuda_leaf_hessian_stat_buffer_;
  /*! \brief per leaf, the cat_l2 of the split that made it, for quant_train_renew_leaf */
  CUDAVector<double> cuda_renew_leaf_cat_l2_;
  mutable CUDAVector<data_size_t> cuda_leaf_count_stat_buffer_;
  mutable CUDAVector<ExactSumDigit> cuda_refit_exact_buffer_;
  mutable CUDAVector<unsigned int> cuda_refit_nonfin_buffer_;
  mutable data_size_t refit_num_data_ = 0;
  CUDAVector<uint32_t> cuda_bitset_;
  size_t cuda_bitset_len_ = 0;
  /*! \brief level-batched categorical bitset construction: per-split slab
   *  strides (words) + device staging; ONE kernel + ONE length readback per
   *  level replaces the per-split 4-kernel/2-sync construction swarm */
  size_t batch_cat_bitset_stride_ = 0;
  size_t batch_cat_bitset_inner_stride_ = 0;
  CUDAVector<const CUDASplitInfo*> cuda_batch_cat_infos_;
  CUDAVector<int> cuda_batch_cat_feats_;
  CUDAVector<uint32_t> cuda_batch_cat_bitset_;
  CUDAVector<uint32_t> cuda_batch_cat_bitset_inner_;
  CUDAVector<uint64_t> cuda_batch_cat_lens_;
  std::vector<const CUDASplitInfo*> host_batch_cat_infos_;
  std::vector<int> host_batch_cat_feats_;
  /*! \brief per entry of the level's tree batch, whether it is categorical (CUDATree::SplitLevel) */
  std::vector<uint8_t> host_level_is_cat_;
  /*! \brief complete / selective device tree, categorical datasets: the apply descriptor (and, for selective trees,
   *  the journal record slot) of the level's c-th categorical split (CUDADeviceLevelCatConfig::{split_index,record_index}) */
  CUDAVector<int> cuda_device_tree_cat_split_index_;
  CUDAVector<int> cuda_device_tree_cat_record_index_;
  CUDAVector<uint32_t> cuda_bitset_inner_;
  size_t cuda_bitset_inner_len_ = 0;
  CUDAVector<size_t> cuda_block_bitset_len_buffer_;
  CUDAVector<int> cuda_categorical_bin_to_value_;
  CUDAVector<int> cuda_categorical_bin_offsets_;

  /*! \brief gradients on CUDA */
  CUDAVector<score_t> cuda_gradients_;
  /*! \brief hessians on CUDA */
  CUDAVector<score_t> cuda_hessians_;
  /*! \brief whether boosting is done on CUDA */
  bool boosting_on_cuda_;

  // members used in multi-GPU training
  /*! \brief cuda stream for nccl operations */
  cudaStream_t nccl_stream_ = nullptr;
  // ---- feature-parallel multi-GPU (tree_learner=feature) ----
  /*! \brief rank of this learner's feature stripe; -1 = feature parallel off */
  int fp_rank_ = -1;
  int fp_num_ranks_ = 0;
  int global_num_eras_ = 0;
  FeatureParallelMergeState* fp_merge_state_ = nullptr;
  /*! \brief per-tree feature mask: col_sampler sample intersected with the
   *  rank stripe (inner feature %% fp_num_ranks_ == fp_rank_) */
  std::vector<int8_t> fp_feature_mask_;
  /*! \brief scratch for the deterministic per-leaf winner merge */
  std::vector<CUDASplitInfo> fp_merge_tmp_;
  std::vector<int> fp_inner_to_real_feature_;
  std::vector<std::vector<uint32_t>> fp_cat_inner_local_;
  std::vector<std::vector<int>> fp_cat_real_local_;
  std::vector<std::vector<uint32_t>> fp_cat_inner_tmp_;
  std::vector<std::vector<int>> fp_cat_real_tmp_;
  std::vector<double> fp_vec_payload_local_;
  std::vector<double> fp_vec_payload_tmp_;
  /*! \brief scatter-complete marker of the level all-reduce: the deferred
   *  fix/subtract on the histogram stream waits on this instead of a
   *  host-blocking stream sync (one host round trip per level saved) */
  cudaEvent_t nccl_reduce_done_event_ = nullptr;
  cudaEvent_t nccl_caller_ready_event_ = nullptr;
  cudaEvent_t nccl_splits_done_event_ = nullptr;
  /*! \brief categorical-slab consumption markers: recorded after the batched
   *  bitset build (legacy stream) and the tree's categorical recording (tree
   *  stream); the next level's best-split sync waits on both so its per-leaf
   *  threshold deep-copies cannot overwrite entries still being consumed */
  cudaEvent_t cat_consumed_default_event_ = nullptr;
  cudaEvent_t cat_consumed_tree_event_ = nullptr;
  /*! \brief recorded on the tree stream after a level's tree record (SplitBatch / SplitCategorical) where no device
   *  synchronize separates it from the next level's sync kernel: the one-sync prefix's speculative search, and the
   *  classic prefix under cuda_plan key split_counts_early (a non-final level); the next level's find/sync stream
   *  waits on it: the record reads the cuda_leaf_best_split_info_ entries that sync kernel overwrites. Created on
   *  first use and recorded by RecordTreeRecordDone. */
  cudaEvent_t tree_record_done_event_ = nullptr;
  /*! \brief index map from leaf index to histogram index */
  std::vector<int> leaf_to_hist_index_map_;
  /*! \brief number of total histogram bins */
  int num_total_bin_;
  /*! \brief Exact NCCL AllReduce (sum) of rank-local leaf row counts so global_num_data_in_leaf_
   *  matches true partitioned counts even under non-constant Hessians (e.g. survival_cox) and row bagging. */
  void SyncNCCLGlobalLeafCounts(const std::vector<data_size_t>& local_counts,
                                std::vector<data_size_t>* global_counts);

  /*! \brief global number of data in the leaves across */
  std::vector<data_size_t> global_num_data_in_leaf_;
  data_size_t nccl_global_bag_cnt_ = -1;
  data_size_t nccl_last_est_left_count_ = 0;
  data_size_t nccl_last_est_right_count_ = 0;
  CUDAVector<data_size_t> cuda_nccl_leaf_counts_buf_;

  #ifdef DEBUG
  /*! \brief gradients on CPU */
  std::vector<score_t> host_gradients_;
  /*! \brief hessians on CPU */
  std::vector<score_t> host_hessians_;
  #endif  // DEBUG

  // ---- linear tree support ----
  // Raw un-binned numerical feature values on device, feature-major:
  // cuda_raw_data_[col * num_data_ + row]. col indexes numerical features in
  // dataset feature order (== host Dataset::numeric_feature_map_ order).
  CUDAVector<float> cuda_raw_data_;
  CUDAVector<double> cuda_raw_data_double_;
  int num_numeric_features_ = 0;
  // inner feature index -> numeric column in cuda_raw_data_ (-1 if categorical)
  std::vector<int> inner_feature_to_numeric_col_;
  // device scratch for the per-leaf gram reduction (grow-only, kept across trees; refit, a const path, uses it too)
  mutable CUDAVector<int> cuda_linear_meta_;
  mutable CUDAVector<int> cuda_linear_feat_col_;
  mutable CUDAVector<int> cuda_linear_chunks_;
  mutable CUDAVector<double> cuda_linear_partial_;
  mutable CUDAVector<int> cuda_linear_chunk_count_;
  mutable CUDAVector<double> cuda_linear_gram_;
  mutable CUDAVector<int> cuda_linear_nonzero_;
  // linear refit: the refit rows grouped by leaf (grow-only)
  mutable CUDAVector<data_size_t> cuda_refit_linear_indices_;
  // per inner feature whether its raw values hold a NaN, as the CPU LinearTreeLearner's contains_nan_
  std::vector<int8_t> linear_contains_nan_;
  // per numeric column (cuda_raw_data_ slot) whether its raw values hold a NaN
  std::vector<int8_t> linear_col_contains_nan_;
  // cached per-inner-feature robust scales for stabilized leaf fits
  std::vector<double> linear_feature_scales_;
  // grow-only scratch for Ozaki II INT8 Tensor Core wide-leaf Gram computation (allocated lazily)
  mutable std::unique_ptr<CUDALinearGramOzaki2Workspace> cuda_linear_ozaki2_ws_;
  // device copies of the fitted per-leaf linear model, used by the score kernel.
  // Rebuilt from the (post-shrinkage) tree at score time, so mutable/const-built.
  mutable CUDAVector<double> cuda_linear_leaf_const_;
  mutable CUDAVector<double> cuda_linear_leaf_coeff_;
  mutable CUDAVector<int> cuda_linear_leaf_coeff_offset_;
  mutable CUDAVector<int> cuda_linear_leaf_coeff_col_;
  mutable CUDAVector<int> cuda_linear_leaf_num_coeff_;
  mutable CUDAVector<double> cuda_linear_leaf_output_;
  mutable bool last_tree_is_linear_ = false;
  bool partition_pack_gh_diag_logged_ = false;
  // cuda_plan key seq_eval_score: dense-row compatibility, active verdict for current tree, and lazy map fallback
  bool seq_eval_row_data_compatible_ = false;
  bool seq_eval_score_active_ = false;
  bool seq_eval_score_diag_logged_ = false;
  mutable bool seq_eval_deferred_leaf_map_ = false;
  mutable int seq_eval_deferred_num_leaves_ = 0;

  // Honest trees state on GPU
  bool PrepareHonestSplitCUDA(cudaStream_t stream);
  void ApplyHonestReestimateCUDA(CUDATree* tree, cudaStream_t stream);
  std::unique_ptr<CUDAHonestTreeHelper> cuda_honest_helper_;
  const data_size_t* cuda_honest_orig_used_indices_ = nullptr;
  data_size_t cuda_honest_orig_num_used_ = 0;
  uint64_t cuda_honest_tree_counter_ = 0;
  mutable bool cuda_honest_est_active_ = false;
  bool cuda_honest_struct_active_ = false;
  mutable const uint8_t* renewal_cuda_row_mult_ = nullptr;
  mutable bool skip_renewal_host_sync_ = false;
};

}  // namespace Falcata

#else  // USE_CUDA

// When GPU support is not compiled in, quit with an error message

namespace Falcata {

class CUDASingleGPUTreeLearner: public SerialTreeLearner {
 public:
    #pragma warning(disable : 4702)
    explicit CUDASingleGPUTreeLearner(const Config* tree_config, const bool /*boosting_on_cuda*/) : SerialTreeLearner(tree_config) {
      Log::Fatal("CUDA Tree Learner was not enabled in this build.\n"
                 "Please recompile with CMake option -DUSE_CUDA=1 (NVIDIA GPUs)");
    }
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_SINGLE_GPU_TREE_LEARNER_HPP_
