/*!
 * Copyright (c) 2021-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2021-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */

#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_HPP_

#ifdef USE_CUDA

#include <Falcata/bin.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>
#include <Falcata/falcata_plan.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <Falcata/cuda/cuda_device_tree_reason.hpp>
#include <Falcata/cuda/cuda_random.hpp>
#include <Falcata/cuda/cuda_split_info.hpp>

#include "../vector_leaf_reg.hpp"
#include "cuda_leaf_splits.hpp"
#include "cuda_device_levels.hpp"

#define NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER (256)
#define NUM_THREADS_FIND_BEST_LEAF (256)
#define NUM_TASKS_PER_SYNC_BLOCK (1024)

namespace Falcata {

struct SplitFindTask {
  int inner_feature_index;
  int real_feature_index;
  // monotone constraint for the (real) feature underlying this task:
  // -1 decreasing, +1 increasing, 0 none. Always 0 for categorical tasks.
  int8_t monotone_type;
  bool reverse;
  bool skip_default_bin;
  bool na_as_missing;
  bool assume_out_default_left;
  bool is_categorical;
  bool is_one_hot;
  // True when feature_missing_type_ != MissingType::None (preserved even for <= 2-bin numerical
  // features where skip_default_bin and na_as_missing are cleared).
  bool has_missing;
  uint32_t hist_offset;
  uint8_t mfb_offset;
  uint32_t num_bin;
  uint32_t default_bin;
  int rand_threshold;
  // per-feature split-gain scaling (config->feature_contri); 1.0 when unset
  double penalty;
  // quantized training: estimate row counts from integer hessian quanta, not from scaled hessians
  bool count_in_quanta;
};


struct CUDAAdvancedMonotoneBounds {
  double left_min;
  double left_max;
  double right_min;
  double right_max;
  double missing_min;
  double missing_max;
};

struct CUDAAdvancedMonotoneBoundsView {
  const CUDAAdvancedMonotoneBounds* task_const_bounds = nullptr;
  const int* task_bin_offset = nullptr;
  const CUDAAdvancedMonotoneBounds* bin_bounds = nullptr;
};

struct CUDADeviceLevelState;
struct CUDADeviceLevelConfig;

class CUDABestSplitFinder {
 public:
  CUDABestSplitFinder(
    const hist_t* cuda_hist,
    const Dataset* train_data,
    const std::vector<uint32_t>& feature_hist_offsets,
    const bool select_features_by_node,
    const Config* config);

  ~CUDABestSplitFinder();

  void InitFeatureMetaInfo(const Dataset* train_data);

  /*! \brief Whether the rows of the next tree are weighted; call between trees */
  void SetWeightedRows(const bool weighted_rows);

  void Init();

  void InitCUDAFeatureMetaInfo();

  /*! \brief Provide the histogram subtraction completion events so the per-leaf
   *  FindBestSplits kernels can be ordered after histogram subtraction
   *  via cudaStreamWaitEvent instead of a per-split device sync. Called once after
   *  both objects are initialized. */
  void SetHistogramEvents(const cudaEvent_t* subtract_done_events) {
    hist_subtract_done_events_ = subtract_done_events;
  }

  /*! \brief cuda_plan key multiclass_concurrent: route all finder launches and readbacks through a caller-owned
   *  non-blocking stream (nullptr restores the owned streams created in Init). */
  void SetExecStream(cudaStream_t stream) {
    if (stream != nullptr) {
      if (owned_cuda_streams_.empty()) {
        owned_cuda_streams_ = cuda_streams_;
      }
      for (size_t i = 0; i < cuda_streams_.size(); ++i) {
        cuda_streams_[i] = stream;
      }
    } else if (!owned_cuda_streams_.empty()) {
      cuda_streams_ = owned_cuda_streams_;
      owned_cuda_streams_.clear();
    }
    exec_stream_ = stream;
  }

  /*! \brief select which histogram pipeline's completion events the next
   *  FindBestSplitsForLeaf call waits on (hybrid level-batched growth) */
  void SetActiveHistPipeline(const int pipeline) { active_hist_pipeline_ = pipeline; }

  /*! \brief non-quantized histogram storage is float pairs (cuda_precision=fp32);
   *  decided by the histogram constructor, wired in by the tree learner */
  void SetHistFP32(const bool hist_fp32) { hist_fp32_ = hist_fp32; }

  /*! \brief per-learner fp32 per-bin gain arithmetic (config cuda_precision=fp32) */
  bool fp32_gain_enabled() const { return fp32_gain_enabled_; }

  /*! \brief multi-GPU data-parallel communicator for cross-rank CEGB lazy cost all-reduce */
  void SetNCCLInfo(ncclComm_t comm, cudaStream_t nccl_stream) {
    nccl_communicator_ = comm;
    nccl_stream_ = nccl_stream;
  }

  /*! \brief l2 ridge of this many hessian quanta in the discretized find
   *  kernels (0 = none): bounds gains/outputs by the quantized hessian's
   *  resolution (see FindBestSplitsDiscretizedForLeafKernel); the tree learner
   *  decides the size */
  void SetHessianRidgeQuanta(const double quanta) { hessian_ridge_quanta_ = quanta; }

  /*! \brief Per-tree counter for stateless Philox extra_trees draws on the level-batched / device_tree paths. */
  uint32_t extra_tree_counter() const { return extra_tree_counter_; }
  void SetExtraTreeCounter(const uint32_t counter) { extra_tree_counter_ = counter; }
  /*! \brief the per-task generators of extra_trees and cat_random_search, kept on device (see TreeLearner::SaveDrawState) */
  void SaveRandoms(CUDAVector<CUDARandom>* out, cudaStream_t stream = nullptr) const {
    const size_t n = cuda_randoms_.Size();
    if (n > 0) {
      out->Resize(n);
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          out->RawData(), cuda_randoms_.RawDataReadOnly(), n * sizeof(CUDARandom), cudaMemcpyDeviceToDevice, stream));
    } else {
      out->Clear();
    }
  }
  void RestoreRandoms(const CUDAVector<CUDARandom>& in, cudaStream_t stream = nullptr) {
    const size_t n = cuda_randoms_.Size();
    if (n > 0 && in.Size() == n) {
      CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
          cuda_randoms_.RawData(), in.RawDataReadOnly(), n * sizeof(CUDARandom), cudaMemcpyDeviceToDevice, stream));
    }
  }

  void UpdateWarpFindEligibility();

  /*! \brief whether LaunchFindBestSplitsDiscretizedForLevelKernel runs the warp-per-task kernel (required for
   *  cuda_plan key final_level_sub_in_find, which computes parent - smaller on the fly inside WarpFindBest) */
  bool WarpFindDiscretizedActive() const {
    return warp_find_eligible_ && (!fp32_gain_enabled_ || FalcataPlan::Get().warp_find_fp32);
  }

  /*! \brief cuda_plan key final_level_sub_in_find: whether the learner may skip the final searched level's histogram
   *  subtract. Every task this tree searches must then run in the warp kernel, the only finder that computes
   *  parent - smaller on the fly: a warp launch (WarpFindDiscretizedActive with at least one warp task) and no
   *  block-only task (cuda_plan key warp_find_mixed: categorical and other warp-ineligible tasks go to the block
   *  kernel, which reads the larger child's histogram as stored). Per tree: valid after BeforeTrain built this
   *  tree's warp order and block-only list. */
  bool FinalLevelSubInFindActive() const {
    return FalcataPlan::Get().final_level_sub_in_find && WarpFindDiscretizedActive() &&
           num_block_only_used_ == 0 && (warp_find_num_narrow_used_ > 0 || warp_find_num_wide_used_ > 0);
  }

  /*! \brief global-memory categorical fallback stays fp64: the tree learner disables
   *  the fp32 histogram mode when a categorical feature exceeds 256 stored bins */
  bool use_global_memory() const { return use_global_memory_; }
  int max_num_bin_in_feature() const { return max_num_bin_in_feature_; }
  int max_raw_num_bin() const { return max_raw_num_bin_; }
  int max_num_categorical_bin() const { return max_num_categorical_bin_; }
  int max_num_categorical_bin_hist() const { return max_num_categorical_bin_hist_; }

  /*! \brief mark the given leaves' cached best splits invalid (device leaf
   *  cache). Used when a level is applied WITHOUT searching its children (the
   *  known-final level of the hybrid prefix): the children's slots hold stale
   *  entries from earlier occupants of the same leaf indices, and the
   *  leaf-wise tail's FindBestFromAllSplits must not resurrect them. */
  void InvalidateLeafCandidates(const std::vector<int>& leaves);

  /*! \brief maximum number of categorical bin thresholds a single split can record in the per-leaf slab */
  int max_num_categories_in_split() const { return max_num_categories_in_split_; }

  /*! \brief synchronous D2H snapshot of a leaf's categorical split thresholds
   *  (inner bin values) from the per-leaf slab; valid between the leaf's search
   *  readback and the next search that reuses the leaf index */
  void CopyLeafCatThresholdToHost(const int leaf_index, const int count,
                                  std::vector<uint32_t>* inner_bins) const {
    CHECK_GT(count, 0);
    CHECK_LE(count, max_num_categories_in_split_);
    inner_bins->resize(static_cast<size_t>(count));
    const uint32_t* src = cuda_cat_threshold_leaf_.RawDataReadOnly() +
      static_cast<size_t>(leaf_index) * static_cast<size_t>(max_num_categories_in_split_);
    if (exec_stream_ != nullptr) {
      CopyFromCUDADeviceToHostAsync<uint32_t>(inner_bins->data(), src,
        static_cast<size_t>(count), exec_stream_, __FILE__, __LINE__);
      SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
    } else {
      CopyFromCUDADeviceToHost<uint32_t>(inner_bins->data(), src,
        static_cast<size_t>(count), __FILE__, __LINE__);
    }
  }

  /*! \brief synchronous D2H snapshot of a leaf's categorical split thresholds (real bin values). */
  void CopyLeafCatThresholdRealToHost(const int leaf_index, const int count,
                                      std::vector<int>* real_bins) const {
    CHECK_GT(count, 0);
    CHECK_LE(count, max_num_categories_in_split_);
    real_bins->resize(static_cast<size_t>(count));
    const int* src = cuda_cat_threshold_real_leaf_.RawDataReadOnly() +
      static_cast<size_t>(leaf_index) * static_cast<size_t>(max_num_categories_in_split_);
    if (exec_stream_ != nullptr) {
      CopyFromCUDADeviceToHostAsync<int>(real_bins->data(), src,
        static_cast<size_t>(count), exec_stream_, __FILE__, __LINE__);
      SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
    } else {
      CopyFromCUDADeviceToHost<int>(real_bins->data(), src,
        static_cast<size_t>(count), __FILE__, __LINE__);
    }
  }

  /*! \brief synchronous D2H snapshot of a single leaf's best-split entry (device pointers scrubbed). */
  void DownloadLeafBestSplit(const int leaf_index, CUDASplitInfo* out) const {
    CHECK_GE(leaf_index, 0);
    CopyFromCUDADeviceToHost<CUDASplitInfo>(
        out, cuda_leaf_best_split_info_.RawDataReadOnly() + leaf_index, 1, __FILE__, __LINE__);
    out->ScrubDevicePointers();
  }

  /*! \brief vector-leaf mode: synchronous D2H snapshot of the per-leaf best-split
   *  vector payloads (kNumVecPayloadFields * T doubles per leaf, see
   *  VecPayloadField). Same validity window as the categorical thresholds: a
   *  leaf's slot holds its cached candidate until the next search that reuses
   *  the leaf index. */
  void CopyLeafVecPayloadsToHost(const int num_leaves, std::vector<double>* out) const {
    CHECK_GT(vec_num_targets_, 1);
    const size_t count = static_cast<size_t>(num_leaves) *
      static_cast<size_t>(kNumVecPayloadFields) * static_cast<size_t>(vec_num_targets_);
    CHECK_LE(count, cuda_vec_payload_leaf_.Size());
    out->resize(count);
    cudaStream_t copy_stream = (exec_stream_ != nullptr) ? exec_stream_ : cuda_streams_[0];
    CopyFromCUDADeviceToHostAsync<double>(out->data(),
      cuda_vec_payload_leaf_.RawDataReadOnly(), count, copy_stream, __FILE__, __LINE__);
    SynchronizeCUDAStream(copy_stream, __FILE__, __LINE__);
  }

  void CopyLeafVecPayloadToHost(const int leaf_index, std::vector<double>* out) const {
    CHECK_GT(vec_num_targets_, 1);
    CHECK_GE(leaf_index, 0);
    const size_t stride = static_cast<size_t>(kNumVecPayloadFields) * static_cast<size_t>(vec_num_targets_);
    const size_t offset = static_cast<size_t>(leaf_index) * stride;
    CHECK_LE(offset + stride, cuda_vec_payload_leaf_.Size());
    out->resize(stride);
    if (exec_stream_ != nullptr) {
      CopyFromCUDADeviceToHostAsync<double>(out->data(),
        cuda_vec_payload_leaf_.RawDataReadOnly() + offset, stride, exec_stream_, __FILE__, __LINE__);
      SynchronizeCUDAStream(exec_stream_, __FILE__, __LINE__);
    } else {
      CopyFromCUDADeviceToHost<double>(out->data(),
        cuda_vec_payload_leaf_.RawDataReadOnly() + offset, stride, __FILE__, __LINE__);
    }
  }

  // host-side penalty (feature_contri) for the given inner feature index
  double GetFeaturePenalty(int inner_feature_index) const;

  // recompute every task's penalty from feature_contri_ (host side)
  void SetTaskFeaturePenalties();

  /*! \brief Set which tasks search one-hot categorical splits, from max_cat_to_onehot */
  void SetTaskOneHot();

  /*! \brief Set every task's count_in_quanta from the config and weighted_rows_ */
  void SetTaskCountUnits();


  void BeforeTrain(const std::vector<int8_t>& is_feature_used_bytree);

  struct PrecomputedBeforeTrain {
    std::vector<int> used_task_indices;
    std::vector<int> warp_find_order;
    std::vector<int> block_only_task_indices;
    std::vector<int> nonquant_task_order;
    std::vector<int> nonquant_cat_task_indices;
    int num_used_tasks = 0;
    int warp_find_num_narrow_used = 0;
    int warp_find_num_wide_used = 0;
    int warp_find_order_pad = 0;
    int num_block_only_used = 0;
    int nonquant_num_numerical_used = 0;
    int nonquant_num_cat_used = 0;
    int nonquant_task_order_len = 0;
    bool warp_find_order_used = false;
    bool update_all_tasks_cache = false;
    bool warp_find_order_all_tasks = false;
    bool nonquant_task_order_used = false;
    bool update_nonquant_all_tasks_cache = false;
    bool nonquant_task_order_all_tasks = false;
  };
  bool PrecomputeBeforeTrain(const std::vector<int8_t>& is_feature_used_bytree,
                             PrefillMetaBatch* batch,
                             PrecomputedBeforeTrain* out) const;
  void ApplyPrecomputedBeforeTrain(PrecomputedBeforeTrain* pre);

  /*! \brief vector-leaf (multi-target) mode: attach a per-slot payload slab
   *  (kNumVecPayloadFields * num_targets doubles) to every task and leaf
   *  best-split slot, so the vector find kernel can record per-target child
   *  sums/values and the sync kernels' wholesale struct copies carry them.
   *  Called once after Init(); numerical-feature, fp64, shared-memory
   *  configurations only (the tree learner gates the rest). */
  void InitVectorMode(const int num_targets);

  /*! \brief quantized-training inputs of a vector-leaf find: the per-target
   *  dequantization scales (T contiguous score_t) and the shared hessian
   *  scale, plus the leaf histogram bit widths. grad_scales == nullptr selects
   *  the fp64 (non-quantized) vector kernels. */
  struct VectorQuantArgs {
    const score_t* grad_scales = nullptr;
    const score_t* hess_scale = nullptr;
    uint8_t smaller_num_bits = 32;
    uint8_t larger_num_bits = 32;
    bool active() const { return grad_scales != nullptr && hess_scale != nullptr; }
  };

  /*! \brief per-pair best-split search over T histogram planes: the
   *  vector-leaf counterpart of FindBestSplitsForLeaf. smaller/larger point at
   *  T contiguous CUDALeafSplitsStructs (plane t carries the target-t gradient
   *  sums and histogram plane pointer; plane 0's hessian is the shared one).
   *  Split gain is the sum of per-target gains; the winner's per-target child
   *  sums/values land in the slot's vector payload. */
  void FindBestSplitsForLeafVector(
    const CUDALeafSplitsStruct* smaller_leaf_splits_planes,
    const CUDALeafSplitsStruct* larger_leaf_splits_planes,
    const int smaller_leaf_index,
    const int larger_leaf_index,
    const data_size_t num_data_in_smaller_leaf,
    const data_size_t num_data_in_larger_leaf,
    const double sum_hessians_in_smaller_leaf,
    const double sum_hessians_in_larger_leaf,
    const bool smaller_leaf_below_max_depth,
    const bool larger_leaf_below_max_depth,
    const VectorQuantArgs& quant,
    const bool synchronize = true);

  void FindBestSplitsForLeaf(
    const CUDALeafSplitsStruct* smaller_leaf_splits,
    const CUDALeafSplitsStruct* larger_leaf_splits,
    const int smaller_leaf_index,
    const int larger_leaf_index,
    const data_size_t num_data_in_smaller_leaf,
    const data_size_t num_data_in_larger_leaf,
    const double sum_hessians_in_smaller_leaf,
    const double sum_hessians_in_larger_leaf,
    const score_t* grad_scale,
    const score_t* hess_scale,
    const uint8_t smaller_num_bits_in_histogram_bins,
    const uint8_t larger_num_bits_in_histogram_bins,
    const bool smaller_leaf_below_max_depth,
    const bool larger_leaf_below_max_depth,
    const double smaller_leaf_constraint_min,
    const double smaller_leaf_constraint_max,
    const double larger_leaf_constraint_min,
    const double larger_leaf_constraint_max,
    const bool synchronize = true,
    const double smaller_monotone_penalty_factor = 1.0,
    const double larger_monotone_penalty_factor = 1.0);

  /*! \brief whether the batched per-level find+sync path supports the current
   *  configuration (shared-memory histograms, per-node masks only as level
   *  masks; extra_trees uses stateless Philox seeding keyed on
   *  (extra_seed, tree_id, node_leaf, pair_split_id, task_index); L1 and path
   *  smoothing take their own regularized instantiations in both quantized and
   *  non-quantized level finders; categorical tasks run the shared categorical
   *  body per block). Wide shapes (num_tasks > one sync block) use the
   *  multi-block batched sync mirroring the per-pair two-stage reduction.
   *
   *  cat_random_search uses stateless Philox seeding keyed on
   *  (extra_seed, tree_id, node_leaf, pair_split_id, task_index), matching
   *  extra_trees so every sibling pair runs race-free on batched levels and
   *  device_tree. */
  bool SupportsBatchedLevel() const { return BatchedLevelRefusal() == DeviceTreeReason::kNone; }
  /*! \brief why SupportsBatchedLevel() is false (kNone when it is true) */
  DeviceTreeReason BatchedLevelRefusal() const {
    if (use_global_memory_) {
      return DeviceTreeReason::kNonquantGt256Bins;
    }
    if (select_features_by_node_ && !level_node_masks_) {
      return DeviceTreeReason::kBynodeHostMasks;  // shared-stream per-node draws (the per-split loop's)
    }
    return DeviceTreeReason::kNone;
  }

  /*! \brief one-line gate dump for FALCATA_DEBUG=diag */
  std::string BatchedLevelGateDiag() const {
    char buf[256];
    snprintf(buf, sizeof(buf),
             "finder: extra_trees=%d cat_random_search=%d l1=%f smoothing=%d global_mem=%d "
             "by_node=%d categorical=%d num_tasks=%d (cap %d)",
             static_cast<int>(extra_trees_), cat_random_search_, lambda_l1_,
             static_cast<int>(use_smoothing_), static_cast<int>(use_global_memory_),
             static_cast<int>(select_features_by_node_),
             static_cast<int>(has_categorical_feature_), num_tasks_,
             NUM_TASKS_PER_SYNC_BLOCK);
    return std::string(buf);
  }

  /*! \brief Batched per-level best-split search for hybrid growth: one find launch
   *  and one sync launch cover every sibling pair of a level. Each pair writes its
   *  own region of the task output buffer and its own (disjoint) per-leaf slots of
   *  the best-split cache. Waits on the histogram constructor's batched
   *  subtract-done event before reading any histogram; grad_scale/hess_scale are
   *  null for non-quantized training. The caller is expected to synchronize via
   *  SyncAllLeafBestSplitsToHost afterwards. */
  void FindBestSplitsForLevel(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const score_t* grad_scale,
    const score_t* hess_scale,
    const bool gate_on_desc_counts = false,
    const bool subtract_on_fly = false);

  /*! \brief vector-leaf counterpart of FindBestSplitsForLevel: one find launch
   *  and one sync launch cover every sibling pair of a level over T histogram
   *  planes. \p plane_slab holds the level's per-role leaf-splits planes at
   *  [(2 * pair + role) * T + t]; plane 0 of each role mirrors the primary
   *  struct the descriptor points at. Split decisions are identical to the
   *  per-pair FindBestSplitsForLeafVector (same kernel body). With SetVectorRowHessians, the counts of pair_descs,
   *  which must be those of the leaf structs, are replaced by the labelled ones. */
  void FindBestSplitsForLevelVector(
    CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const CUDALeafSplitsStruct* plane_slab,
    const VectorQuantArgs& quant,
    const bool gate_on_desc_counts = false);

  const CUDASplitInfo* FindBestFromAllSplits(
    const int cur_num_leaves,
    const int smaller_leaf_index,
    const int larger_leaf_index,
    int* smaller_leaf_best_split_feature,
    uint32_t* smaller_leaf_best_split_threshold,
    uint8_t* smaller_leaf_best_split_default_left,
    int* larger_leaf_best_split_feature,
    uint32_t* larger_leaf_best_split_threshold,
    uint8_t* larger_leaf_best_split_default_left,
    int* best_leaf_index,
    int* num_cat_threshold);

  void ResetTrainingData(
    const hist_t* cuda_hist,
    const Dataset* train_data,
    const std::vector<uint32_t>& feature_hist_offsets);

  void ResetConfig(const Config* config, const hist_t* cuda_hist);

  void SetExtraSeed(const int seed) {
    if (extra_seed_ != seed) {
      extra_seed_ = seed;
      extra_tree_counter_ = 0;
    }
  }

  void SetUsedFeatureByNode(const std::vector<int8_t>& is_feature_used_by_smaller_node,
                            const std::vector<int8_t>& is_feature_used_by_larger_node);

  // ---- cuda_plan key level_bynode_masks: per-node feature masks in the level finders ----
  /*! \brief the tree learner draws per-node masks for the level flows (feature_fraction_bynode < 1 without
   *  interaction constraints): SupportsBatchedLevel no longer refuses select_features_by_node, and every level find
   *  reads the per-leaf row table of the last CommitLevelNodeMasks */
  /*! \brief vector leaves: the number of trees grown before this one (random_local_imputation) */
  void SetVectorTreeId(const uint64_t tree_id) { vec_tree_id_ = tree_id; }
  /*! \brief vector leaves with extra_trees or cat_random_search: the node keys (vector_leaf_key) of the leaves the
   *  next search covers, the only state its candidates are drawn from. Per pair: the smaller and the larger leaf's. */
  void SetVectorPairNodeKeys(const uint64_t smaller_key, const uint64_t larger_key) {
    vec_pair_node_keys_[0] = smaller_key;
    vec_pair_node_keys_[1] = larger_key;
  }
  /*! \brief vector leaves, per scored target: the factor of target_weights on its plane's gradients
   *  (VectorLeafReg::ForPlane), and the plane that holds its own Hessian, or -1 for the shared one. The planes after
   *  the scored targets are such Hessian planes. */
  void SetVectorTargets(const std::vector<double>& scales, const std::vector<int>& plane_hessian) {
    vec_search_targets_ = static_cast<int>(scales.size());
    vec_plane_scales_ = scales;
    vec_plane_hessian_ = plane_hessian;
  }
  /*! \brief vector leaves with missing labels: the shared Hessians of this tree's rows. The split search then counts a
   *  leaf's rows with a non-zero one, as the CPU learner (vector_leaf_cpu::LabelledRows). nullptr: it counts them all. */
  void SetVectorRowHessians(const score_t* row_hessians) { vec_row_hessians_ = row_hessians; }
  /*! \brief vector leaves with monotone constraints: every leaf's output bounds ([leaf][target], on the device; nullptr
   *  without constraints) and the monotone_penalty factors of the smaller and the larger leaf the next search covers */
  void SetVectorPairMonotone(const VectorLeafBounds* leaf_bounds, const double smaller_factor,
                             const double larger_factor) {
    vec_leaf_bounds_ = leaf_bounds;
    vec_pair_monotone_factor_[0] = smaller_factor;
    vec_pair_monotone_factor_[1] = larger_factor;
  }
  /*! \brief per level: two keys (smaller, larger role) for each pair, uploaded on stream */
  void SetVectorLevelNodeKeys(const std::vector<uint64_t>& keys, cudaStream_t stream);
  void EnableLevelNodeMasks(const bool enable) { level_node_masks_ = enable && select_features_by_node_; }

  /*! \brief Turn per-node feature selection on or off after a parameter reset (interaction constraints,
   *  feature_fraction_bynode); the caller re-applies EnableLevelNodeMasks */
  void SetSelectFeaturesByNode(const bool select_features_by_node) {
    select_features_by_node_ = select_features_by_node;
    if (select_features_by_node_) {
      is_feature_used_by_smaller_node_.Resize(num_features_);
      is_feature_used_by_larger_node_.Resize(num_features_);
    } else {
      level_node_masks_ = false;
    }
  }
  /*! \brief host rows (num_features bytes each) for num_rows searched leaves of the next level, in the pinned
   *  staging buffer; waits for the previous level's upload of it first */
  int8_t* LevelNodeMaskRows(const int num_rows);
  /*! \brief upload the rows written to LevelNodeMaskRows (row i is leaf leaves[i]'s mask; its sampled inner features
   *  are row_features[row_feature_begin[i], row_feature_begin[i + 1])) with the per-leaf row pointer table, and each
   *  leaf's task list (the tasks of its sampled features), two copies on \p stream (the level's histogram stream,
   *  ahead of its construct: the find kernels wait for that stream's subtract event) */
  void CommitLevelNodeMasks(const std::vector<int>& leaves, const std::vector<int>& row_feature_begin,
                            const std::vector<int>& row_features, cudaStream_t stream);
  /*! \brief cuda_plan key device_bynode_masks: until ClearDeviceNodeMasks the level finders read a device-drawn row
   *  table (a row pointer per leaf slot) and task lists (CommitLevelNodeMasks's layout) instead of the last commit's,
   *  and launch max_tasks blocks per leaf (blocks past a leaf's list exit) */
  void SetDeviceNodeMasks(const int8_t* const* table, const int* tasks, const int max_tasks) {
    CHECK(level_node_masks_);
    device_node_table_ = table;
    device_node_tasks_ = tasks;
    device_node_max_tasks_ = max_tasks;
  }
  void ClearDeviceNodeMasks() {
    device_node_table_ = nullptr;
    device_node_tasks_ = nullptr;
    device_node_max_tasks_ = 0;
  }
  /*! \brief cuda_plan key device_bynode_masks: every task's inner feature, and the most tasks a sample of k features
   *  can list (the sum of the k largest per-feature task counts) */
  void NodeTaskTables(const int k, std::vector<int>* task_inner_feature, int* max_tasks) const;

  // ---- forced-split support (forcedsplits_filename) ----
  // Compute split information for a FORCED split of the given leaf at the given
  // (numerical or categorical) feature and bin threshold, mirroring the CPU
  // FeatureHistogram::GatherInfoForThreshold. The result is written to the
  // given leaf's slot of an internal device buffer (so it survives later searches);
  // *out_host receives a host copy for gain/validity checks.
  const CUDASplitInfo* ComputeForcedSplit(
    const CUDALeafSplitsStruct* leaf_splits,
    const int inner_feature_index,
    const uint32_t threshold,
    const data_size_t num_data_in_leaf,
    const int leaf_slot,
    CUDASplitInfo* out_host,
    const score_t* grad_scale = nullptr,
    const score_t* hess_scale = nullptr,
    const uint8_t num_bits_in_histogram_bins = 0,
    const double left_constraint_min = -std::numeric_limits<double>::max(),
    const double left_constraint_max = std::numeric_limits<double>::max(),
    const double right_constraint_min = -std::numeric_limits<double>::max(),
    const double right_constraint_max = std::numeric_limits<double>::max(),
    const int8_t monotone_type = 0);

  /*! \brief feature-parallel: upload a host-broadcasted forced split to this rank's device slot */
  const CUDASplitInfo* UploadForcedSplit(const int leaf_slot, const CUDASplitInfo& host_info);

  // ---- advanced monotone constraints support ----
  const std::vector<SplitFindTask>& split_find_tasks() const { return split_find_tasks_; }
  int missing_value_policy() const { return missing_value_policy_; }
  void SetAdvancedMonotoneBounds(
      const int slot,
      const std::vector<CUDAAdvancedMonotoneBounds>& task_const_bounds,
      const std::vector<int>& task_bin_offset,
      const std::vector<CUDAAdvancedMonotoneBounds>& bin_bounds);
  void ClearAdvancedMonotoneBounds();
  void ClearAdvancedMonotoneBounds(const int slot) {
    if (slot >= 0 && slot < 2) {
      has_adv_monotone_bounds_[slot] = false;
    }
  }
  CUDAAdvancedMonotoneBoundsView GetAdvancedMonotoneBoundsView(const int slot) const {
    if (slot < 0 || slot >= 2 || !has_adv_monotone_bounds_[slot]) {
      return CUDAAdvancedMonotoneBoundsView{};
    }
    return CUDAAdvancedMonotoneBoundsView{
      cuda_adv_task_const_bounds_[slot].RawDataReadOnly(),
      cuda_adv_task_bin_offset_[slot].RawDataReadOnly(),
      cuda_adv_bin_bounds_[slot].Size() > 0 ? cuda_adv_bin_bounds_[slot].RawDataReadOnly() : nullptr
    };
  }

  // Invalidate the cached per-leaf best-split entries of the given leaves (after a
  // forced split is applied, the parent's cached entry describes the pre-split leaf).
  void InvalidateLeafBestSplit(const int left_leaf_index, const int right_leaf_index);

  // Copy the cached best-split (feature, threshold, default_left) of the given leaves
  // from the device cache to the host arrays. The main loop's FindBestFromAllSplits
  // does this implicitly; the forced-split pre-pass must do it explicitly after each
  // search so the host arrays stay consistent with the device cache for every leaf.
  void SyncLeafBestSplitToHost(
    const int smaller_leaf_index,
    const int larger_leaf_index,
    int* smaller_leaf_best_split_feature,
    uint32_t* smaller_leaf_best_split_threshold,
    uint8_t* smaller_leaf_best_split_default_left,
    int* larger_leaf_best_split_feature,
    uint32_t* larger_leaf_best_split_threshold,
    uint8_t* larger_leaf_best_split_default_left);

  // Copy the whole device per-leaf best-split cache for leaves [0, num_leaves) to the
  // host in a single transfer (synchronizes the device). Used by the hybrid
  // level-batched growth phase, which needs every frontier leaf's candidate at once.
  // The categorical-threshold pointers inside the copied structs are device pointers
  // and must not be dereferenced on the host.
  void SyncAllLeafBestSplitsToHost(const int num_leaves, std::vector<CUDASplitInfo>* out) const;

  /*! \brief cuda_plan key readback_fused: the next level sync kernel (SyncBestSplitForLevelUsedTasksKernel) also
   *  copies every leaf entry it writes into the mapped best-split staging */
  void RequestLeafBestSplitMirror() { leaf_mirror_requested_ = true; }
  /*! \brief whether the last level sync kernel mirrored its entries (see RequestLeafBestSplitMirror) */
  bool LeafBestSplitMirrorWritten() const { return leaf_mirror_written_; }
  /*! \brief SyncAllLeafBestSplitsToHost for a level whose sync kernel mirrored its entries: when the caller knows
   *  the staging holds the device's bytes for every other leaf in [0, num_leaves) (staging_coherent), one device
   *  synchronize and the staging is read; otherwise the full copy of SyncAllLeafBestSplitsToHost */
  void SyncLevelLeafBestSplitsToHost(const int num_leaves, const bool staging_coherent,
                                     std::vector<CUDASplitInfo>* out);

  /*! \brief cuda_plan key device_levels: stream-ordered async prefetch of leaves
   *  [0, num_leaves) of the device per-leaf best-split cache into the pinned
   *  staging buffer, so the learner's single post-tree stream sync covers
   *  it; consume with ReadPrefetchedLeafBestSplits after synchronizing */
  void PrefetchLeafBestSplitsAsync(const int num_leaves, cudaStream_t stream) const;

  /*! \brief consume a prefetched per-leaf best-split cache (host memcpy +
   *  device-pointer scrub only; the caller already synchronized the prefetch
   *  stream). Values match SyncAllLeafBestSplitsToHost bit-for-bit */
  void ReadPrefetchedLeafBestSplits(const int num_leaves, std::vector<CUDASplitInfo>* out) const;

#ifdef FALCATA_HYBRID_GRAPH_SUPPORTED
  /*! \brief cuda_plan key device_levels: preallocates the per-pair best-split scratch for a device level's worst
   *  case, so a captured or in-flight buffer pointer never reallocates */
  void EnsureDeviceLevelCapacity(const int max_pairs) { EnsureHybridLevelCapacity(max_pairs); }
  /*! \brief cuda_plan key forest_batched: the level output sized for levels of up to max_pairs pairs now, unless
   *  that takes more than max_bytes (a growth during training is a device synchronize, which stalls every slot) */
  void PresizeLevelOutput(const int max_pairs, const size_t max_bytes) {
    // the most pairs within max_bytes (all of them when they fit): a partial presize still spares the levels up to it
    int pairs = max_pairs;
    const size_t full = HybridLevelGrowthBytes(max_pairs);
    if (full > max_bytes) {
      pairs = static_cast<int>(static_cast<double>(max_pairs) * static_cast<double>(max_bytes) /
                               static_cast<double>(full));
      while (pairs > 0 && HybridLevelGrowthBytes(pairs) > max_bytes) {
        --pairs;
      }
    }
    if (pairs > 0 && HybridLevelGrowthBytes(pairs) > 0) {
      EnsureHybridLevelCapacity(pairs);
    }
  }

  /*! \brief device bytes EnsureHybridLevelCapacity can still allocate for levels of up to max_pairs pairs: 0 once
   *  the output buffer holds them, otherwise the full new block (output slots plus their categorical-threshold
   *  and vector-payload slabs), since a growing Resize keeps the old block until the new one is allocated */
  size_t HybridLevelGrowthBytes(const int max_pairs) const {
    const size_t slots = 2 * static_cast<size_t>(num_tasks_) * static_cast<size_t>(std::max(max_pairs, 0));
    if (cuda_best_split_info_.Size() >= slots) {
      return 0;
    }
    size_t slot_bytes = sizeof(CUDASplitInfo);
    if (has_categorical_feature_) {
      slot_bytes += static_cast<size_t>(max_num_categories_in_split_) * (sizeof(uint32_t) + sizeof(int));
    }
    if (vec_num_targets_ > 1) {
      slot_bytes += static_cast<size_t>(kNumVecPayloadFields) * static_cast<size_t>(vec_num_targets_) * sizeof(double);
    }
    return slots * slot_bytes;
  }

  int num_used_tasks() const { return num_used_tasks_; }
  int num_tasks() const { return num_tasks_; }

  cudaStream_t find_stream() const { return cuda_streams_[0]; }

  /*! \brief Holds the searches enqueued from now on until the work already on reader_stream has finished. A split's
   *  tree kernel reads the chosen leaf's best-split record on the tree's stream without a host wait, and the search of
   *  that leaf's left child overwrites the same record. */
  void OrderSearchesAfter(cudaStream_t reader_stream);
  /*! \brief cuda_plan key device_level_graph: temporarily redirect find_stream (cuda_streams_[0]) to a
   *  non-blocking capture stream during CUDA graph recording; returns the replaced stream */
  cudaStream_t ExchangeFindStream(cudaStream_t stream) {
    cudaStream_t old = cuda_streams_[0];
    cuda_streams_[0] = stream;
    return old;
  }
  void QuarantinePinnedLeafBestSplitsNoThrow() noexcept {
    pinned_leaf_best_split_info_ = nullptr;
    pinned_leaf_best_split_info_device_ = nullptr;
    pinned_leaf_best_split_info_size_ = 0;
  }

  /*! \brief cuda_plan key device_levels: the device level state the level find and sync launches read while the
   *  learner enqueues a device-driven level's search (nullptr otherwise) */
  void SetDeviceLevelState(const CUDADeviceLevelState* dls) { device_level_state_ = dls; }
  /*! \brief cuda_plan key device_graph_indirect: per-tree runtime params in device memory (nullptr: direct args) */
  void SetDeviceTreeGraphParams(const CUDADeviceTreeGraphParams* params) { device_tree_graph_params_ = params; }
  /*! \brief cuda_plan key device_graph_indirect: true when split-finder task counts or ridge can churn per tree */
  bool UseDeviceGraphIndirect(const bool compact_indirect = false) const {
    if (!FalcataPlan::Get().device_graph_indirect) {
      return false;
    }
    if (hessian_ridge_quanta_ > 0.0 || extra_trees_ || cat_random_search_ > 0 || missing_value_policy_ == 2) {
      return true;
    }
    const bool compact_tasks = num_used_tasks_ > 0 && num_used_tasks_ < num_tasks_;
    const bool nonquant_mixed_churn = !use_quantized_grad_ &&
      FalcataPlan::Get().find_nonquant_thread && !fp32_gain_enabled_ &&
      (has_categorical_feature_ || nonquant_has_mixed_direction_) && nonquant_task_order_used_;
    if (!compact_tasks || !(warp_find_order_used_ || nonquant_mixed_churn || num_tasks_ != num_features_)) {
      return false;
    }
    // Narrow non-compact datasets (e.g. 54-feature covtype) saturate a small number of cached graphs after
    // warmup; only indirect when the compact view is indirected or the feature/task space is wide enough to churn.
    return compact_indirect || num_features_ >= 128 || num_tasks_ >= 128;
  }
  /*! \brief cuda_plan key device_graph_indirect: populate finder-side per-tree runtime params before upload */
  void FillDeviceTreeGraphParams(CUDADeviceTreeGraphParams* params);
  /*! \brief whether LaunchFindBestSplitsDiscretizedForLevelKernel launches the warp kernel family this tree */
  bool WarpLevelFindLaunches() const {
    return use_quantized_grad_ && WarpFindDiscretizedActive() && num_used_tasks_ > 0;
  }
  /*! \brief narrow / wide task counts of this tree's warp level finder launch (BeforeTrain's warp order): 0 / 0
   *  where no warp kernel launches. The wide count is the order's own (cuda_plan key warp_find_mixed: block-only
   *  tasks are not warp tasks and must not be derived as "used minus narrow") */
  void ComputeWarpFindCounts(int* num_narrow, int* num_wide) const {
    const bool use_warp = WarpLevelFindLaunches();
    *num_narrow = use_warp ? warp_find_num_narrow_used_ : 0;
    *num_wide = use_warp ? warp_find_num_wide_used_ : 0;
  }
  /*! \brief cuda_plan key warp_find_mixed: this tree's block-only tasks where
   *  LaunchFindBestSplitsDiscretizedForLevelKernel launches the block kernel over them beside the warp launch
   *  (run_block_mixed), else 0: without a warp launch the block kernel takes every used task in one launch */
  int MixedBlockOnlyTasks() const {
    return WarpLevelFindLaunches() ? num_block_only_used_ : 0;
  }
  /*! \brief cuda_plan key device_graph_indirect: coarse bucket for warp-finder per-side units */
  static void BucketWarpUnits(const int units, const int max_units, int* bucket, int* min_in_bucket) {
    if (units <= 0) {
      *bucket = 0;
      *min_in_bucket = 0;
      return;
    }
    int lo = 1;
    int step = 16;
    if (units <= 64) {
      step = 16;
      lo = ((units - 1) / step) * step + 1;
    } else if (units <= 256) {
      step = 32;
      lo = 64 + ((units - 65) / step) * step + 1;
    } else if (units <= 1024) {
      step = 64;
      lo = 256 + ((units - 257) / step) * step + 1;
    } else {
      step = 128;
      lo = 1024 + ((units - 1025) / step) * step + 1;
    }
    int hi = lo + step - 1;
    if (max_units > 0 && hi > max_units) {
      hi = max_units;
    }
    *bucket = hi;
    *min_in_bucket = lo;
  }
  /*! \brief cuda_plan key device_graph_indirect: coarse bucket for block-finder grid_x */
  static int BucketBlockTasks(const int used_tasks, const int max_tasks) {
    if (used_tasks <= 0) return 0;
    const int step = used_tasks <= 128 ? 32 : (used_tasks <= 512 ? 64 : (used_tasks <= 2048 ? 128 : 256));
    const int rounded = ((used_tasks + step - 1) / step) * step;
    return std::min(max_tasks, rounded);
  }
  /*! \brief cuda_plan key device_levels: the next level's select runs in the last block of the level sync launched
   *  while this is set (the used-task sync only; LastSyncRanSelect tells whether it did) */
  void SetDeviceLevelSelect(const CUDADeviceLevelConfig* cfg) { device_level_select_cfg_ = cfg; }
  bool LastSyncRanSelect() const { return last_sync_ran_select_; }
  /*! \brief cuda_plan key device_level_graph: the pointers and per-tree task layout a captured level search bakes in */
  void DeviceLevelGraphKey(std::vector<const void*>* key, const bool compact_indirect = false) const {
    const bool compact_tasks = num_used_tasks_ > 0 && num_used_tasks_ < num_tasks_;
    key->push_back(compact_tasks ?
      static_cast<const void*>(cuda_used_task_indices_.RawDataReadOnly()) : nullptr);
    key->push_back(static_cast<const void*>(cuda_is_feature_used_bytree_.RawDataReadOnly()));
    // A host continuation can grow these slabs after the prefix was captured.
    key->push_back(static_cast<const void*>(cuda_best_split_info_.RawDataReadOnly()));
    key->push_back(static_cast<const void*>(cuda_cat_threshold_feature_.RawDataReadOnly()));
    key->push_back(static_cast<const void*>(cuda_cat_threshold_real_feature_.RawDataReadOnly()));
    if (UseDeviceGraphIndirect(compact_indirect)) {
      // cuda_plan key device_graph_indirect: exact num_used_tasks_, warp_find_num_narrow_used_,
      // warp_find_num_wide_used_ and hessian_ridge_quanta_ are read from CUDADeviceTreeGraphParams;
      // only the mode flags, buffer pointers, and coarse grid buckets remain in the graph key.
      key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(1)));  // the indirect layout of this key
      const int task_mode = num_used_tasks_ == 0 ? 0 : (compact_tasks ? 1 : 2);
      key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(task_mode)));
      key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(warp_find_order_used_ ? 1 : 0)));
      key->push_back(static_cast<const void*>(warp_find_order_used_ ?
        cuda_warp_find_order_.RawDataReadOnly() : nullptr));
      key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(
        fp32_gain_enabled_ ? warp_find_split_block_cap_fp32_ : warp_find_split_block_cap_)));
      key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(warp_find_narrow_mixed_direction_ ? 1 : 0)));
      const bool use_warp = use_quantized_grad_ && WarpFindDiscretizedActive();
      int wide_flag = 0;
      int bucket_narrow_units = 0;
      int bucket_wide = 0;
      int bucket_block_tasks = 0;
      if (num_used_tasks_ > 0) {
        if (use_warp) {
          int num_narrow = 0;
          int num_wide = 0;
          ComputeWarpFindCounts(&num_narrow, &num_wide);
          wide_flag = num_wide > 0 ? 1 : 0;
          int min_nu = 0;
          int min_w = 0;
          BucketWarpUnits((num_narrow + 7) / 8, (num_tasks_ + 15) / 8, &bucket_narrow_units, &min_nu);
          BucketWarpUnits(num_wide, num_tasks_, &bucket_wide, &min_w);
        } else if (compact_tasks && LevelNodeTaskLists() == nullptr) {
          bucket_block_tasks = BucketBlockTasks(num_used_tasks_, num_tasks_);
        }
      }
      key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(wide_flag)));
      key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(bucket_narrow_units)));
      key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(bucket_wide)));
      key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(bucket_block_tasks)));
      // cuda_plan key warp_find_mixed: the block kernel's launch over this tree's block-only tasks beside the warp
      // launch. Their count follows the feature sample, so (like the task counts above) the key holds its bucket, the
      // launch's grid, and the kernel reads the exact count from the graph params; 0 (no such launch) is its own
      // bucket, so a tree with the launch never shares a graph with a tree without it. The list is taken by pointer
      // (its contents are rewritten per tree).
      key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
        (warp_find_eligible_ ? 1u : 0u) | (warp_find_has_block_tasks_ ? 2u : 0u) | (use_warp ? 4u : 0u) |
        (fp32_gain_enabled_ ? 8u : 0u) | (extra_trees_ ? 16u : 0u))));
      key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
        (extra_trees_ || cat_random_search_ > 0 || missing_value_policy_ == 2) ? static_cast<uint32_t>(extra_seed_) : 0u)));
      key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(cat_random_search_)));
      key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
        (static_cast<uint64_t>(static_cast<uint32_t>(missing_value_policy_)) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(missing_imputation_seed_)))));
      key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
        BucketBlockTasks(MixedBlockOnlyTasks(), warp_find_num_block_tasks_))));
      key->push_back(static_cast<const void*>(cuda_block_only_task_indices_.RawDataReadOnly()));
      key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(
        device_node_table_ != nullptr ? 0 : level_node_max_tasks_)));
      // cuda_plan key device_bynode_masks: the device-drawn table, lists and grid the level finders capture
      key->push_back(static_cast<const void*>(device_node_table_));
      key->push_back(static_cast<const void*>(device_node_tasks_));
      key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(device_node_max_tasks_)));
      // cuda_plan key final_level_sub_in_find: whether the final searched level runs SUBTRACT_ON_FLY in WarpFindBest
      key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(FinalLevelSubInFindActive() ? 1 : 0)));
      // cuda_plan key find_nonquant_thread: non-quantized 1-thread-per-task route, direction-grouped order,
      // and mixed numerical + categorical buckets so captured graphs never mismatch across trees.
      const bool nq_thread = !use_quantized_grad_ && FalcataPlan::Get().find_nonquant_thread &&
        !fp32_gain_enabled_;
      key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
        (nq_thread ? 1u : 0u) | (nonquant_task_order_used_ ? 2u : 0u))));
      key->push_back(static_cast<const void*>(nonquant_task_order_used_ ?
        cuda_nonquant_task_order_.RawDataReadOnly() : nullptr));
      const int nq_num_max = nonquant_num_numerical_tasks_ +
        (nonquant_has_mixed_direction_ ? 2 * WARPSIZE : 0);
      const int nq_num_slots = nonquant_task_order_used_ ? nonquant_task_order_len_ : nonquant_num_numerical_used_;
      const int nq_num_bucket = (nq_thread && (has_categorical_feature_ || nonquant_task_order_used_)) ?
        BucketBlockTasks(nq_num_slots, nq_num_max) : 0;
      const int nq_cat_bucket = (nq_thread && has_categorical_feature_) ?
        BucketBlockTasks(nonquant_num_cat_used_, nonquant_num_cat_tasks_) : 0;
      key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(nq_num_bucket)));
      key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(nq_cat_bucket)));
      key->push_back(static_cast<const void*>((nq_thread && has_categorical_feature_) ?
        cuda_nonquant_cat_task_indices_.RawDataReadOnly() : nullptr));
      return;
    }
    key->push_back(nullptr);  // the exact layout of this key
    // GOSS changes the ridge after its unbagged warmup; extra_trees advances active_extra_tree_counter_ per tree.
    // When device_graph_indirect is explicitly forced off, these kernel arguments are captured by value, so
    // extra_trees recaptures per tree (normal runs take the indirect path and reuse one captured graph).
    uint64_t ridge_bits = 0;
    std::memcpy(&ridge_bits, &hessian_ridge_quanta_, sizeof(ridge_bits));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(ridge_bits)));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
      (extra_trees_ || cat_random_search_ > 0 || missing_value_policy_ == 2)
        ? (1ULL << 63) | (static_cast<uint64_t>(static_cast<uint32_t>(extra_seed_)) << 32) |
          static_cast<uint64_t>(active_extra_tree_counter_)
        : 0ULL)));
    key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(cat_random_search_)));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
      (static_cast<uint64_t>(static_cast<uint32_t>(missing_value_policy_)) << 32) |
      static_cast<uint64_t>(static_cast<uint32_t>(missing_imputation_seed_)))));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(num_used_tasks_)));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(warp_find_order_used_ ? 1 : 0)));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(warp_find_num_narrow_used_)));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(warp_find_num_wide_used_)));
    key->push_back(static_cast<const void*>(cuda_warp_find_order_.RawDataReadOnly()));
    key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(
      fp32_gain_enabled_ ? warp_find_split_block_cap_fp32_ : warp_find_split_block_cap_)));
    key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(warp_find_order_pad_)));
    key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(warp_find_narrow_mixed_direction_ ? 1 : 0)));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
      (warp_find_eligible_ ? 1u : 0u) | (warp_find_has_block_tasks_ ? 2u : 0u) | (fp32_gain_enabled_ ? 4u : 0u))));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(num_block_only_used_)));
    key->push_back(static_cast<const void*>(cuda_block_only_task_indices_.RawDataReadOnly()));
    key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(
      device_node_table_ != nullptr ? 0 : level_node_max_tasks_)));
    // cuda_plan key device_bynode_masks: the device-drawn table, lists and grid the level finders capture
    key->push_back(static_cast<const void*>(device_node_table_));
    key->push_back(static_cast<const void*>(device_node_tasks_));
    key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(device_node_max_tasks_)));
    // cuda_plan key final_level_sub_in_find: whether the final searched level runs SUBTRACT_ON_FLY in WarpFindBest
    key->push_back(reinterpret_cast<const void*>(static_cast<intptr_t>(FinalLevelSubInFindActive() ? 1 : 0)));
    const bool nq_thread = !use_quantized_grad_ && FalcataPlan::Get().find_nonquant_thread &&
      !fp32_gain_enabled_;
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
      (nq_thread ? 1u : 0u) | (nonquant_task_order_used_ ? 2u : 0u))));
    key->push_back(static_cast<const void*>(nonquant_task_order_used_ ?
      cuda_nonquant_task_order_.RawDataReadOnly() : nullptr));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
      nq_thread ? (nonquant_task_order_used_ ? nonquant_task_order_len_ : nonquant_num_numerical_used_) : 0)));
    key->push_back(reinterpret_cast<const void*>(static_cast<uintptr_t>(
      nq_thread ? nonquant_num_cat_used_ : 0)));
    key->push_back(static_cast<const void*>((nq_thread && has_categorical_feature_) ?
      cuda_nonquant_cat_task_indices_.RawDataReadOnly() : nullptr));
  }
#endif  // FALCATA_HYBRID_GRAPH_SUPPORTED

  // Device pointer to a leaf's cached best split, for passing to CUDATree::Split.
  const CUDASplitInfo* leaf_best_split_info_ptr(const int leaf_index) const {
    return cuda_leaf_best_split_info_.RawDataReadOnly() + leaf_index;
  }

  CUDASplitInfo* mutable_leaf_best_split_info_ptr(const int leaf_index = 0) {
    return cuda_leaf_best_split_info_.RawData() + leaf_index;
  }

  /*! \brief order the NEXT best-split sync after the given events: the sync
   *  kernel deep-copies winning categorical thresholds into the PER-LEAF
   *  slabs, and the previous level's apply (bitset arena + tree recording,
   *  on other streams) reads those same slabs. Without this edge the
   *  speculative (one-sync) flow overwrites thresholds mid-consumption
   *  (root cause of the max_cat_threshold corruption). */
  void WaitOnCatSlabConsumers(cudaEvent_t a, cudaEvent_t b) {
    if (a != nullptr) {
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], a, 0));
    }
    if (b != nullptr) {
      CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(cuda_streams_[0], b, 0));
    }
  }

  /*! \brief debug: expected per-leaf cat-threshold slab address of a leaf's
   *  cache entry (catcheck pointer-integrity probe) */
  const uint32_t* ExpectedLeafCatThresholdPtr(const int leaf_index) const {
    return cuda_cat_threshold_leaf_.RawDataReadOnly() +
           static_cast<size_t>(leaf_index) * static_cast<size_t>(max_num_categories_in_split_);
  }
  const int* ExpectedLeafCatThresholdRealPtr(const int leaf_index) const {
    return cuda_cat_threshold_real_leaf_.RawDataReadOnly() +
           static_cast<size_t>(leaf_index) * static_cast<size_t>(max_num_categories_in_split_);
  }

  /*! \brief feature-parallel: overwrite one leaf's device cache entry with the host-merged winner,
   *  uploading categorical threshold arrays into THIS rank's local device slab and patching pointers
   *  so foreign-GPU device pointers never leak across ranks while preserving slab pointers across
   *  numerical/invalid -> categorical leaf reuse. Exception-safe: never frees finder-owned slabs. */
  void UploadLeafBestSplit(const int leaf_index,
                           const CUDASplitInfo& host_info,
                           const std::vector<uint32_t>* cat_inner = nullptr,
                           const std::vector<int>* cat_real = nullptr,
                           const std::vector<double>* vec_payload = nullptr) {
    CHECK_GE(leaf_index, 0);
    CUDASplitInfo staged = host_info;
    staged.ScrubDevicePointers();
    struct ScrubGuard {
      CUDASplitInfo* s;
      ~ScrubGuard() { s->ScrubDevicePointers(); }
    } scrub_guard{&staged};
    const bool has_cat_slabs =
        max_num_categories_in_split_ > 0 && cuda_cat_threshold_leaf_.Size() > 0 &&
        cuda_cat_threshold_real_leaf_.Size() > 0;
    if (has_cat_slabs) {
      uint32_t* dst_inner = cuda_cat_threshold_leaf_.RawData() +
          static_cast<size_t>(leaf_index) * static_cast<size_t>(max_num_categories_in_split_);
      int* dst_real = cuda_cat_threshold_real_leaf_.RawData() +
          static_cast<size_t>(leaf_index) * static_cast<size_t>(max_num_categories_in_split_);
      staged.cat_threshold = dst_inner;
      staged.cat_threshold_real = dst_real;
      if (staged.is_valid && staged.num_cat_threshold > 0 &&
          cat_inner != nullptr && cat_real != nullptr &&
          static_cast<int>(cat_inner->size()) >= staged.num_cat_threshold &&
          static_cast<int>(cat_real->size()) >= staged.num_cat_threshold) {
        CHECK_LE(staged.num_cat_threshold, max_num_categories_in_split_);
        CopyFromHostToCUDADevice<uint32_t>(dst_inner, cat_inner->data(),
                                           static_cast<size_t>(staged.num_cat_threshold), __FILE__, __LINE__);
        CopyFromHostToCUDADevice<int>(dst_real, cat_real->data(),
                                      static_cast<size_t>(staged.num_cat_threshold), __FILE__, __LINE__);
      } else {
        staged.num_cat_threshold = 0;
      }
    } else {
      staged.num_cat_threshold = 0;
    }
    if (vec_num_targets_ > 1 && cuda_vec_payload_leaf_.Size() > 0) {
      const size_t stride = static_cast<size_t>(kNumVecPayloadFields) * static_cast<size_t>(vec_num_targets_);
      double* dst_vec = cuda_vec_payload_leaf_.RawData() + static_cast<size_t>(leaf_index) * stride;
      staged.vec_payload = dst_vec;
      if (staged.is_valid && vec_payload != nullptr && vec_payload->size() >= stride) {
        staged.num_vec_targets = vec_num_targets_;
        CopyFromHostToCUDADevice<double>(dst_vec, vec_payload->data(), stride, __FILE__, __LINE__);
      } else {
        staged.num_vec_targets = 0;
      }
    } else {
      staged.vec_payload = nullptr;
      staged.num_vec_targets = 0;
    }
    CopyFromHostToCUDADevice<CUDASplitInfo>(
        cuda_leaf_best_split_info_.RawData() + leaf_index, &staged, 1, __FILE__, __LINE__);
  }

  /*! \brief feature-parallel: overwrite the device leaf cache's first num_leaves entries with the
   *  host-merged winners, patching each leaf's threshold and vector payload slab pointers on THIS rank's GPU.
   *  Exception-safe: never frees finder-owned slabs. */
  void UploadLeafBestSplits(const CUDASplitInfo* host_infos,
                            const int num_leaves,
                            const std::vector<std::vector<uint32_t>>* cat_inner_per_leaf = nullptr,
                            const std::vector<std::vector<int>>* cat_real_per_leaf = nullptr,
                            const std::vector<double>* vec_payload_flat = nullptr) {
    std::vector<CUDASplitInfo> staged(static_cast<size_t>(num_leaves));
    struct ScrubVecGuard {
      std::vector<CUDASplitInfo>* v;
      ~ScrubVecGuard() {
        for (auto& s : *v) {
          s.ScrubDevicePointers();
        }
      }
    } scrub_guard{&staged};
    const bool has_cat_slabs =
        max_num_categories_in_split_ > 0 && cuda_cat_threshold_leaf_.Size() > 0 &&
        cuda_cat_threshold_real_leaf_.Size() > 0;
    const bool has_vec_slabs = (vec_num_targets_ > 1 && cuda_vec_payload_leaf_.Size() > 0);
    const size_t vec_stride = has_vec_slabs
        ? static_cast<size_t>(kNumVecPayloadFields) * static_cast<size_t>(vec_num_targets_)
        : 0;
    for (int leaf = 0; leaf < num_leaves; ++leaf) {
      staged[static_cast<size_t>(leaf)] = host_infos[leaf];
      staged[static_cast<size_t>(leaf)].ScrubDevicePointers();
      const int ncat = staged[static_cast<size_t>(leaf)].num_cat_threshold;
      if (has_cat_slabs) {
        uint32_t* dst_inner = cuda_cat_threshold_leaf_.RawData() +
            static_cast<size_t>(leaf) * static_cast<size_t>(max_num_categories_in_split_);
        int* dst_real = cuda_cat_threshold_real_leaf_.RawData() +
            static_cast<size_t>(leaf) * static_cast<size_t>(max_num_categories_in_split_);
        staged[static_cast<size_t>(leaf)].cat_threshold = dst_inner;
        staged[static_cast<size_t>(leaf)].cat_threshold_real = dst_real;
        if (staged[static_cast<size_t>(leaf)].is_valid && ncat > 0 &&
            cat_inner_per_leaf != nullptr && cat_real_per_leaf != nullptr &&
            static_cast<size_t>(leaf) < cat_inner_per_leaf->size() &&
            static_cast<size_t>(leaf) < cat_real_per_leaf->size() &&
            static_cast<int>((*cat_inner_per_leaf)[static_cast<size_t>(leaf)].size()) >= ncat &&
            static_cast<int>((*cat_real_per_leaf)[static_cast<size_t>(leaf)].size()) >= ncat) {
          CHECK_LE(ncat, max_num_categories_in_split_);
          CopyFromHostToCUDADevice<uint32_t>(
              dst_inner, (*cat_inner_per_leaf)[static_cast<size_t>(leaf)].data(),
              static_cast<size_t>(ncat), __FILE__, __LINE__);
          CopyFromHostToCUDADevice<int>(
              dst_real, (*cat_real_per_leaf)[static_cast<size_t>(leaf)].data(),
              static_cast<size_t>(ncat), __FILE__, __LINE__);
        } else {
          staged[static_cast<size_t>(leaf)].num_cat_threshold = 0;
        }
      } else {
        staged[static_cast<size_t>(leaf)].num_cat_threshold = 0;
      }
      if (has_vec_slabs) {
        staged[static_cast<size_t>(leaf)].vec_payload =
            cuda_vec_payload_leaf_.RawData() + static_cast<size_t>(leaf) * vec_stride;
        staged[static_cast<size_t>(leaf)].num_vec_targets =
            (staged[static_cast<size_t>(leaf)].is_valid && vec_payload_flat != nullptr) ? vec_num_targets_ : 0;
      } else {
        staged[static_cast<size_t>(leaf)].vec_payload = nullptr;
        staged[static_cast<size_t>(leaf)].num_vec_targets = 0;
      }
    }
    if (has_vec_slabs && vec_payload_flat != nullptr && num_leaves > 0) {
      const size_t total_vec = static_cast<size_t>(num_leaves) * vec_stride;
      CHECK_GE(vec_payload_flat->size(), total_vec);
      CopyFromHostToCUDADevice<double>(
          cuda_vec_payload_leaf_.RawData(), vec_payload_flat->data(), total_vec, __FILE__, __LINE__);
    }
    CopyFromHostToCUDADevice<CUDASplitInfo>(
      cuda_leaf_best_split_info_.RawData(), staged.data(),
      static_cast<size_t>(num_leaves), __FILE__, __LINE__);
  }

  // Cost-effective gradient boosting (CEGB) support. Mirrors
  // CostEfficientGradientBoosting on the CPU path. Called once per training
  // session (after Init / ResetConfig) with the *real-feature-indexed*
  // cegb_penalty_feature_coupled vector. tradeoff/penalty_split are the scalar
  // config values. When all CEGB knobs are at their defaults this is a no-op.
  void SetCEGB(const std::vector<double>& cegb_penalty_feature_coupled,
               const std::vector<double>& cegb_penalty_feature_lazy,
               const double cegb_tradeoff,
               const double cegb_penalty_split,
               const Dataset* train_data,
               const bool preserve_history = false);

  bool HasCEGBState() const {
    return cegb_use_ && (!cegb_penalty_feature_coupled_.empty() || cegb_has_lazy_);
  }

  void SyncCEGBUsedFeatures(const std::vector<int>& used_real_features, bool reset_existing);

  void SaveCEGBHistory(std::vector<int8_t>* out_used_features,
                       std::vector<uint32_t>* out_lazy_bitset,
                       cudaStream_t stream) const;

  void RestoreCEGBHistory(const std::vector<int8_t>& used_features,
                          const std::vector<uint32_t>& lazy_bitset,
                          cudaStream_t stream);

  void ClearCEGBHistory(cudaStream_t stream);

  void UpdateMonotoneConstraints(const Config* config);

  void RefreshLeafSplitsDataIndices(CUDALeafSplitsStruct* leaf_splits,
                                    const data_size_t* data_indices,
                                    const data_size_t num_data_in_leaf);

  void MarkFeatureUsedInSplit(const int inner_feature_index);

  void MarkCEGBLazyFeatureUsed(const int inner_feature_index,
                               const data_size_t* leaf_data_indices,
                               const data_size_t num_data_in_leaf);

  void GetLeafBestSplitInfo(const int leaf_index, CUDASplitInfo* out) const;

 private:
  void LaunchComputeForcedSplitKernel(
    const CUDALeafSplitsStruct* leaf_splits,
    const SplitFindTask* device_task,
    const uint32_t threshold,
    const data_size_t num_data_in_leaf,
    const score_t* grad_scale,
    const score_t* hess_scale,
    const uint8_t num_bits_in_histogram_bins,
    const double left_constraint_min,
    const double left_constraint_max,
    const double right_constraint_min,
    const double right_constraint_max,
    const int8_t monotone_type,
    CUDASplitInfo* out);

  void LaunchInvalidateLeafBestSplitKernel(const int left_leaf_index, const int right_leaf_index);

  void LaunchComputeCEGBLazyCostKernel(
    const CUDALeafSplitsStruct* leaf_splits,
    const data_size_t num_data_in_leaf,
    double* out_cost,
    cudaStream_t stream);

  #define LaunchFindBestSplitsForLeafKernel_PARAMS \
    const CUDALeafSplitsStruct* smaller_leaf_splits, \
    const CUDALeafSplitsStruct* larger_leaf_splits, \
    const int smaller_leaf_index, \
    const int larger_leaf_index, \
    const bool is_smaller_leaf_valid, \
    const bool is_larger_leaf_valid, \
    const data_size_t global_num_data_in_smaller_leaf, \
    const data_size_t global_num_data_in_larger_leaf, \
    const double smaller_leaf_constraint_min, \
    const double smaller_leaf_constraint_max, \
    const double larger_leaf_constraint_min, \
    const double larger_leaf_constraint_max, \
    const double smaller_monotone_penalty_factor, \
    const double larger_monotone_penalty_factor

  void LaunchFindBestSplitsForLeafKernel(LaunchFindBestSplitsForLeafKernel_PARAMS);

  void LaunchFindBestSplitsForLeafKernelVector(
    const CUDALeafSplitsStruct* smaller_leaf_splits_planes,
    const CUDALeafSplitsStruct* larger_leaf_splits_planes,
    const bool is_smaller_leaf_valid,
    const bool is_larger_leaf_valid,
    const data_size_t global_num_data_in_smaller_leaf,
    const data_size_t global_num_data_in_larger_leaf,
    const VectorQuantArgs& quant);

  /*! \brief whether the vector-leaf search takes the kernels of cuda_best_split_finder_vector_reg.cu, which cover every
   *  option, instead of the tuned closed-form ones */
  bool VectorUsesRegSearch() const;
  void LaunchFindBestSplitsForLeafKernelVectorReg(
    const CUDALeafSplitsStruct* leaf_planes,
    const bool is_larger,
    const data_size_t num_data,
    const VectorQuantArgs& quant,
    cudaStream_t stream);
  void LaunchCountLabelledRowsKernel(CUDAHybridPairDescriptor* pair_descs, int num_pairs, cudaStream_t stream);
  void LaunchFindBestSplitsForLevelKernelVectorReg(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const CUDALeafSplitsStruct* plane_slab,
    const VectorQuantArgs& quant);
  /*! \brief per-pair vector search: the leaf's feature mask (its own with per-node sampling, else the tree's) */
  const int8_t* VectorLeafFeatureMask(const bool is_larger) const {
    if (!select_features_by_node_) {
      return cuda_is_feature_used_bytree_.RawDataReadOnly();
    }
    return is_larger ? is_feature_used_by_larger_node_.RawDataReadOnly() :
      is_feature_used_by_smaller_node_.RawDataReadOnly();
  }

  void LaunchAssignVecPayloadKernel(CUDASplitInfo* cuda_split_infos, double* payload_slab, size_t len);

  template <bool USE_SPECIAL, typename GAIN_T>
  void LaunchFindBestSplitsForLeafKernelInner(LaunchFindBestSplitsForLeafKernel_PARAMS);

  #undef LaunchFindBestSplitsForLeafKernel_PARAMS

  #define LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS \
  const CUDALeafSplitsStruct* smaller_leaf_splits, \
  const CUDALeafSplitsStruct* larger_leaf_splits, \
  const int smaller_leaf_index, \
  const int larger_leaf_index, \
  const bool is_smaller_leaf_valid, \
  const bool is_larger_leaf_valid, \
  const score_t* grad_scale, \
  const score_t* hess_scale, \
  const uint8_t smaller_num_bits_in_histogram_bins, \
  const uint8_t larger_num_bits_in_histogram_bins, \
  const data_size_t global_num_data_in_smaller_leaf, \
  const data_size_t global_num_data_in_larger_leaf, \
  const double smaller_leaf_constraint_min, \
  const double smaller_leaf_constraint_max, \
  const double larger_leaf_constraint_min, \
  const double larger_leaf_constraint_max, \
  const double smaller_monotone_penalty_factor, \
  const double larger_monotone_penalty_factor

  void LaunchFindBestSplitsDiscretizedForLeafKernel(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);

  template <bool USE_SPECIAL>
  void LaunchFindBestSplitsDiscretizedForLeafKernelInner(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);

  template <bool USE_SPECIAL, typename GAIN_T>
  void LaunchFindBestSplitsDiscretizedForLeafKernelInner2(LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS);

  // the level finder's launch: default fast path (USE_REG=false) in cuda_best_split_finder_level_fast.cu,
  // L1 / path-smoothing regularized path (USE_REG=true) in cuda_best_split_finder_level_reg.cu
  template <bool USE_REG>
  void LaunchFindBestSplitsDiscretizedForLevelKernelInner(dim3 grid_dim, const int* task_indices,
                                                          const int* node_tasks,
                                                          const CUDAHybridPairDescriptor* pair_descs,
                                                          const score_t* grad_scale, const score_t* hess_scale,
                                                          bool block_only_list);

  // Warp-level quantized split finder helpers (cuda_best_split_finder_warp.cuh; double instantiated in
  // cuda_best_split_finder_warp_fp64.cu, float instantiated in cuda_best_split_finder_warp_fp32.cu).
  template <typename GAIN_T>
  int WarpFindWideBlocksPerSM() const;

  template <typename GAIN_T>
  void LaunchFindBestSplitsDiscretizedForLevelWarpKernelInner(
    unsigned int blocks,
    bool wide,
    int num_narrow,
    int num_wide,
    int split,
    const int* task_order,
    const CUDAHybridPairDescriptor* pair_descs,
    int num_pairs,
    const score_t* grad_scale,
    const score_t* hess_scale,
    bool subtract_on_fly,
    bool indirect);

  #undef LaunchFindBestSplitsDiscretizedForLeafKernel_PARAMS

  void LaunchSyncBestSplitForLeafKernel(
    const int host_smaller_leaf_index,
    const int host_larger_leaf_index,
    const bool is_smaller_leaf_valid,
    const bool is_larger_leaf_valid);

  // ---- batched per-level launchers (hybrid growth) ----
  // Grow the task output buffer so every pair of a level has its own region of
  // 2 * num_tasks_ CUDASplitInfo slots. No-op once capacity is reached.
  void EnsureHybridLevelCapacity(const int num_pairs);

  void LaunchFindBestSplitsForLevelKernel(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const bool use_desc_counts = false);

  // Lazy SM-count floor for FindBestSplitsForLevelThreadKernel / FindBestSplitsForLeafThreadKernel.
  int NonquantThreadMinBlocks();

  // Build warp-padded direction-grouped numerical task order and compact categorical task list
  // from source_tasks (shared by UpdateWarpFindEligibility, BeforeTrain, PrecomputeBeforeTrain).
  void BuildNonquantTaskLists(
    const std::vector<int>& source_tasks,
    std::vector<int>* num_order,
    std::vector<int>* cat_indices,
    int* num_numerical) const;

  void LaunchFindBestSplitsDiscretizedForLevelKernel(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const score_t* grad_scale,
    const score_t* hess_scale,
    const bool subtract_on_fly = false);

  void LaunchFindBestSplitsForLevelKernelVector(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const CUDALeafSplitsStruct* plane_slab,
    const VectorQuantArgs& quant);

  void LaunchSyncBestSplitForLevelKernel(
    const CUDAHybridPairDescriptor* pair_descs,
    const int num_pairs,
    const bool gate_on_desc_counts = false);

  void LaunchFindBestFromAllSplitsKernel(
    const int cur_num_leaves,
    const int smaller_leaf_index,
    const int larger_leaf_index,
    int* smaller_leaf_best_split_feature,
    uint32_t* smaller_leaf_best_split_threshold,
    uint8_t* smaller_leaf_best_split_default_left,
    int* larger_leaf_best_split_feature,
    uint32_t* larger_leaf_best_split_threshold,
    uint8_t* larger_leaf_best_split_default_left,
    int* best_leaf_index,
    data_size_t* num_cat_threshold);

  void AllocateCatVectors(CUDASplitInfo* cuda_split_infos, uint32_t* cat_threshold_vec, int* cat_threshold_real_vec, size_t len);

  void LaunchAllocateCatVectorsKernel(CUDASplitInfo* cuda_split_infos, uint32_t* cat_threshold_vec, int* cat_threshold_real_vec, size_t len);

  void LaunchAllocateForcedCatVectorsKernel(CUDASplitInfo* cuda_split_infos, uint32_t* cat_threshold_vec, int* cat_threshold_real_vec, size_t len);

  void LaunchInitCUDARandomKernel();

  // Host memory
  int num_features_;
  int num_leaves_;
  /*! \brief pinned staging buffer of SyncAllLeafBestSplitsToHost (raw bytes;
   *  CUDASplitInfo is never constructed/destructed in it) */
  mutable CUDASplitInfo* pinned_leaf_best_split_info_ = nullptr;
  mutable size_t pinned_leaf_best_split_info_size_ = 0;
  /*! \brief device alias of pinned_leaf_best_split_info_ (mapped allocation; nullptr where the device cannot map
   *  it), written by SyncAllLeafBestSplitsToHost's copy kernel (cuda_plan key readback_kernel) */
  mutable CUDASplitInfo* pinned_leaf_best_split_info_device_ = nullptr;
  /*! \brief grow the pinned best-split staging buffer to >= num_leaves slots */
  void EnsurePinnedLeafBestSplitCapacity(const int num_leaves) const;
  /*! \brief cuda_plan key readback_fused: mirror requested for the next level sync kernel / written by the last */
  bool leaf_mirror_requested_ = false;
  /*! \brief cuda_plan key device_levels: see SetDeviceLevelState */
  const CUDADeviceLevelState* device_level_state_ = nullptr;
  /*! \brief cuda_plan key device_graph_indirect: see SetDeviceTreeGraphParams */
  const CUDADeviceTreeGraphParams* device_tree_graph_params_ = nullptr;
  /*! \brief cuda_plan key device_levels: see SetDeviceLevelSelect */
  const CUDADeviceLevelConfig* device_level_select_cfg_ = nullptr;
  bool last_sync_ran_select_ = false;
  bool leaf_mirror_written_ = false;
  int max_num_bin_in_feature_;
  int max_raw_num_bin_ = 0;
  int max_num_categorical_bin_hist_ = 0;
  std::vector<uint32_t> feature_hist_offsets_;
  std::vector<uint8_t> feature_mfb_offsets_;
  std::vector<uint32_t> feature_default_bins_;
  std::vector<uint32_t> feature_num_bins_;
  std::vector<MissingType> feature_missing_type_;
  double lambda_l1_;
  double lambda_l2_;
  data_size_t min_data_in_leaf_;
  double min_sum_hessian_in_leaf_;
  double min_gain_to_split_;
  double cat_smooth_;
  double cat_l2_;
  int max_cat_threshold_;
  int min_data_per_group_;
  int max_cat_to_onehot_;
  int cat_random_search_;
  int missing_value_policy_ = 0;
  int missing_imputation_seed_ = 29;
  bool extra_trees_;
  int extra_seed_;
  uint32_t extra_tree_counter_ = 0;
  uint32_t active_extra_tree_counter_ = 0;
  bool use_smoothing_;
  // training on quantized gradients (BatchedLevelRefusal: L1 / path smoothing take the level kernels only there)
  bool use_quantized_grad_ = false;
  double path_smooth_;
  double max_delta_step_;
  /*! \brief vector leaves: VectorSearchMaxDeltaStep */
  double vec_search_max_delta_step_;
  std::vector<cudaStream_t> cuda_streams_;
  std::vector<cudaStream_t> owned_cuda_streams_;
  cudaStream_t exec_stream_ = nullptr;
  /*! \brief histogram subtraction completion events (not owned); used to order
   *  the per-leaf FindBestSplits kernels after histogram subtraction. */
  const cudaEvent_t* hist_subtract_done_events_ = nullptr;
  int active_hist_pipeline_ = 0;
  // for best split find tasks
  std::vector<SplitFindTask> split_find_tasks_;
  int num_tasks_;
  /*! \brief hybrid batched find: per-tree list of the task indices whose feature
   *  is in this tree's feature_fraction sample. The batched find launches one
   *  block per USED task only (a 10x saving for wide sampled datasets); output
   *  slots keep the ORIGINAL task index so the batched sync reduces the exact
   *  same lanes as the per-pair kernels (unused lanes masked not-found, exactly
   *  as if the find had written is_valid=false there). Empty/full -> nullptr
   *  passed to the kernels (zero overhead without sampling). */
  std::vector<int> host_used_task_indices_;
  CUDAVector<int> cuda_used_task_indices_;
  int num_used_tasks_ = 0;
  // use global memory
  bool use_global_memory_;
  // non-quantized histograms stored as float pairs (cuda_precision=fp32)
  bool hist_fp32_ = false;
  // per-learner fp32 per-bin gain arithmetic (config cuda_precision=fp32; default fp64)
  bool fp32_gain_enabled_ = false;
  // l2 ridge in hessian quanta in the discretized find kernels, scalar
  // (FindBestSplitsDiscretizedForLeafKernel) and vector
  // (FindBestSplitsDiscretizedVectorInner) alike; 0 = none
  double hessian_ridge_quanta_ = 0.0;
  bool weighted_rows_ = false;
  // at least one task fits the warp-per-task quantized level finder (see UpdateWarpFindEligibility); under
  // warp_find_mixed_cat, ineligible tasks (categoricals, >256 bins) run in a separate compact block launch
  bool warp_find_eligible_ = false;
  bool warp_find_has_block_tasks_ = false;
  int warp_find_num_block_tasks_ = 0;
  std::vector<uint8_t> warp_find_task_eligible_;
  // longest warp-finder scan over eligible tasks, in positions (UpdateWarpFindEligibility)
  int warp_find_max_positions_ = 256;
  // per task, whether its scan has at most 8 positions (a 4-lane group's worth), and their count; on a dataset
  // mixing narrow and wide tasks (or warp and block tasks), the tree's launch order (used narrow tasks first, then
  // the wide ones) and the number of narrow/wide tasks in it, rebuilt from the tree's used tasks at BeforeTrain
  std::vector<uint8_t> warp_find_task_narrow_;
  int warp_find_num_narrow_ = 0;
  std::vector<int> host_warp_find_order_;
  CUDAVector<int> cuda_warp_find_order_;
  bool warp_find_order_used_ = false;
  int warp_find_num_narrow_used_ = 0;
  int warp_find_num_wide_used_ = 0;
  // compact list of block-only tasks used this tree when mixed warp+block dispatch is active
  std::vector<int> host_block_only_task_indices_;
  CUDAVector<int> cuda_block_only_task_indices_;
  int num_block_only_used_ = 0;
  // cuda_plan key find_split_small: the device's resident block capacity for the wide warp kernel (SM count times
  // the occupancy API's blocks per SM), computed at the first wide launch; a launch whose blocks times four fit
  // runs each wide task on the four warps of one block
  int warp_find_split_block_cap_ = -1;
  int warp_find_split_block_cap_fp32_ = -1;
  // Cached device SM count used to choose the 1-thread-per-(task, leaf) non-quantized kernel over the
  // 256-thread block kernel, plus direction-grouped numerical task order and compact categorical task lists
  // for mixed numerical + categorical dispatch (both per-level and per-leaf).
  int nonquant_thread_min_blocks_ = -1;
  bool nonquant_has_mixed_direction_ = false;
  bool nonquant_task_order_all_tasks_ = false;
  bool nonquant_task_order_used_ = false;
  int nonquant_num_numerical_tasks_ = 0;
  int nonquant_num_cat_tasks_ = 0;
  int nonquant_num_numerical_used_ = 0;
  int nonquant_num_cat_used_ = 0;
  int nonquant_task_order_len_ = 0;
  int nonquant_all_num_numerical_ = 0;
  int nonquant_all_num_cat_ = 0;
  int nonquant_all_order_len_ = 0;
  int nonquant_all_num_order_len_ = 0;
  std::vector<int> host_nonquant_task_order_;
  CUDAVector<int> cuda_nonquant_task_order_;
  std::vector<int> host_nonquant_cat_task_indices_;
  CUDAVector<int> cuda_nonquant_cat_task_indices_;
  // Static all-tasks split for per-leaf FindBestSplitsForLeafThreadKernel (SyncBestSplitForLeafKernel reads
  // every slot 0..num_tasks-1, so per-leaf launches cover all numerical and categorical tasks).
  CUDAVector<int> cuda_nonquant_all_num_task_indices_;
  CUDAVector<int> cuda_nonquant_all_cat_task_indices_;
  // the all-tasks launch order (and block-only list in mixed mode) is on the device (a sampled tree overwrites it)
  bool warp_find_order_all_tasks_ = false;
  // cuda_plan key find_group_direction: the narrow tasks have both scan directions (a column with missing values)
  bool warp_find_narrow_mixed_direction_ = false;
  // the padding slots (-1) of the tree's order (the reverse group filled to whole warps), and the all-tasks order's
  // narrow count (with its padding), padding, wide count and block-only count, kept with the order on the device
  int warp_find_order_pad_ = 0;
  int warp_find_all_num_narrow_ = 0;
  int warp_find_all_pad_ = 0;
  int warp_find_all_num_wide_ = 0;
  int warp_find_all_num_block_ = 0;
  // number of total bins in the dataset
  const int num_total_bin_;
  // has categorical feature
  bool has_categorical_feature_;
  // maximum number of bins of categorical features
  int max_num_categorical_bin_;
  // marks whether a feature is categorical
  std::vector<int8_t> is_categorical_;
  // whether need to select features by node
  bool select_features_by_node_;
  // whether monotone constraints are active (basic method, host-tracked)
  bool use_monotone_constraints_;
  // per-inner-feature monotone constraint (indexed by inner feature index),
  // value taken from config->monotone_constraints[RealFeatureIndex(inner)]
  std::vector<int8_t> monotone_constraints_;
  // inner feature index -> real feature index (feature_contri is indexed by real index)
  std::vector<int> real_feature_index_;
  // copy of config->feature_contri (indexed by real feature index); empty means all 1.0
  std::vector<double> feature_contri_;

  // CUDA memory, held by this object
  // for per leaf best split information
  CUDAVector<CUDASplitInfo> cuda_leaf_best_split_info_;
  // for best split information when finding best split
  CUDAVector<CUDASplitInfo> cuda_best_split_info_;
  // best split information buffer, to be copied to host
  CUDAVector<int> cuda_best_split_info_buffer_;
  // find best split task information
  CUDAVector<SplitFindTask> cuda_split_find_tasks_;
  // per-leaf device buffer for forced-split info
  CUDAVector<CUDASplitInfo> cuda_forced_split_info_;
  CUDAVector<uint32_t> cuda_cat_threshold_forced_;
  CUDAVector<int> cuda_cat_threshold_real_forced_;
  // per-slot (0 = smaller, 1 = larger) advanced monotone bounds on device + async H2D staging
  CUDAVector<CUDAAdvancedMonotoneBounds> cuda_adv_task_const_bounds_[2];
  CUDAVector<int> cuda_adv_task_bin_offset_[2];
  CUDAVector<CUDAAdvancedMonotoneBounds> cuda_adv_bin_bounds_[2];
  std::vector<CUDAAdvancedMonotoneBounds> host_adv_task_const_bounds_[2];
  std::vector<int> host_adv_task_bin_offset_[2];
  std::vector<CUDAAdvancedMonotoneBounds> host_adv_bin_bounds_[2];
  bool has_adv_monotone_bounds_[2] = {false, false};
  // maps inner feature index -> index of its first task in split_find_tasks_
  std::vector<int> feature_to_task_index_;
  CUDAVector<int8_t> cuda_is_feature_used_bytree_;
  // used when finding best split with global memory
  CUDAVector<hist_t> cuda_feature_hist_grad_buffer_;
  CUDAVector<hist_t> cuda_feature_hist_hess_buffer_;
  CUDAVector<hist_t> cuda_feature_hist_stat_buffer_;
  CUDAVector<data_size_t> cuda_feature_hist_index_buffer_;
  /*! \brief Per-category count prefix scratch for the categorical finder
   *  (GlobalMemory variant); mirrors the grad buffer's two-direction sizing. */
  CUDAVector<data_size_t> cuda_feature_hist_cnt_buffer_;
  CUDAVector<uint32_t> cuda_cat_threshold_leaf_;
  /*! \brief vector-leaf mode: number of targets (0 = scalar mode), longest
   *  numerical scan length across split-find tasks (for selecting the
   *  1-warp-per-task PPL tier), and the payload slabs backing the task-slot /
   *  leaf-slot CUDASplitInfo payloads */
  int vec_num_targets_ = 0;
  int vec_max_scan_len_ = 0;
  CUDAVector<double> cuda_vec_payload_task_;
  CUDAVector<double> cuda_vec_payload_leaf_;
  /*! \brief vector leaves with extra_trees: the searched nodes' keys */
  CUDAVector<uint64_t> cuda_vec_level_node_keys_;
  uint64_t vec_pair_node_keys_[2] = {0, 0};
  int vec_search_targets_ = 0;
  std::vector<double> vec_plane_scales_;
  std::vector<int> vec_plane_hessian_;
  const score_t* vec_row_hessians_ = nullptr;
  CUDAVector<CUDAHybridPairDescriptor> cuda_vec_count_desc_;
  uint64_t vec_tree_id_ = 0;
  const VectorLeafBounds* vec_leaf_bounds_ = nullptr;
  double vec_pair_monotone_factor_[2] = {1.0, 1.0};
  CUDAVector<int> cuda_invalidate_leaves_;
  /*! \brief cuda_plan key invalidate_async: the host source of the last asynchronous upload of the leaf list */
  std::vector<int> invalidate_leaves_host_;
  CUDAVector<int> cuda_cat_threshold_real_leaf_;
  CUDAVector<uint32_t> cuda_cat_threshold_feature_;
  CUDAVector<int> cuda_cat_threshold_real_feature_;
  int max_num_categories_in_split_;
  // used for extremely randomized trees
  CUDAVector<CUDARandom> cuda_randoms_;
  // features used by node
  CUDAVector<int8_t> is_feature_used_by_smaller_node_;
  CUDAVector<int8_t> is_feature_used_by_larger_node_;
  // cuda_plan key level_bynode_masks: one buffer, host (pinned) and device alike: a table of num_leaves_ + 2 row
  // pointers (indexed by leaf, device addresses), padded to 256 bytes, then up to num_leaves_ + 2 rows of
  // num_features_ bytes. The table entries of leaves not searched by the current level are stale and never read.
  bool level_node_masks_ = false;
  int8_t* host_level_node_masks_ = nullptr;
  CUDAVector<int8_t> cuda_level_node_masks_;
  size_t level_node_masks_capacity_ = 0;
  size_t level_node_masks_table_bytes_ = 0;
  cudaEvent_t level_node_masks_copied_ = nullptr;
  /*! \brief recorded on the reader stream of OrderSearchesAfter */
  cudaEvent_t split_record_read_ = nullptr;
  bool level_node_masks_copy_pending_ = false;
  // per-leaf task lists, host (pinned) and device alike: (offset, count) per leaf slot (num_leaves_ + 2 of them; the
  // offset counts ints from the buffer start), then the lists; the level finders launch max-count blocks per leaf
  int* host_level_node_tasks_ = nullptr;
  CUDAVector<int> cuda_level_node_tasks_;
  size_t level_node_tasks_capacity_ = 0;
  int level_node_max_tasks_ = 0;
  std::vector<int> level_node_row_tasks_;
  // every inner feature's tasks: feature_task_ids_[feature_task_begin_[f], feature_task_begin_[f + 1])
  std::vector<int> feature_task_begin_;
  std::vector<int> feature_task_ids_;
  void EnsureLevelNodeMaskCapacity();
  /*! \brief the level finders' node mask table: null unless level_node_masks_; the device tree's captured levels
   *  read the device-drawn table of SetDeviceNodeMasks */
  const int8_t* const* LevelNodeMaskTable() const {
    if (!level_node_masks_) {
      return nullptr;
    }
    return device_node_table_ != nullptr ? device_node_table_ :
      reinterpret_cast<const int8_t* const*>(cuda_level_node_masks_.RawDataReadOnly());
  }
  /*! \brief the level finders' and syncs' per-leaf task lists: null unless level_node_masks_ (as the table) */
  const int* LevelNodeTaskLists() const {
    if (!level_node_masks_) {
      return nullptr;
    }
    return device_node_tasks_ != nullptr ? device_node_tasks_ : cuda_level_node_tasks_.RawDataReadOnly();
  }
  /*! \brief the block find's grid x under per-leaf task lists: the level's longest list (host commit) or the bound */
  int LevelNodeGridX() const {
    return device_node_tasks_ != nullptr ? device_node_max_tasks_ : level_node_max_tasks_;
  }
  // cuda_plan key device_bynode_masks: see SetDeviceNodeMasks
  const int8_t* const* device_node_table_ = nullptr;
  const int* device_node_tasks_ = nullptr;
  int device_node_max_tasks_ = 0;

  // CUDA memory, held by other object
  const hist_t* cuda_hist_;
  // Kept so ResetConfig can re-run SetCEGB (CPU re-inits CEGB on a config reset).
  const Dataset* train_data_ = nullptr;

  // ---- CEGB (cost-effective gradient boosting) state ----
  // Whether any CEGB penalty (split or coupled) is active. cegb_tradeoff alone
  // (with no split/coupled penalty) has no effect on split selection, so it does
  // not by itself enable the penalty path.
  bool cegb_use_ = false;
  double cegb_tradeoff_ = 1.0;
  // tradeoff * penalty_split, multiplied by num_data_in_leaf inside the kernel.
  double cegb_tradeoff_times_penalty_split_ = 0.0;
  // real_fidx for each split-find task (parallel to split_find_tasks_).
  std::vector<int> cegb_task_real_fidx_;
  // coupled penalty per *real* feature index (config value, size num_total_features).
  std::vector<double> cegb_penalty_feature_coupled_;
  // is_feature_used_in_split_[inner_feature_index] (parallel to CPU bitset).
  std::vector<int8_t> cegb_is_feature_used_in_split_;
  // host mirror of the per-task coupled penalty currently uploaded to device.
  std::vector<double> cegb_host_task_penalty_;
  // device per-task coupled penalty (length num_tasks_); nullptr-equivalent when
  // cegb_use_ is false.
  CUDAVector<double> cuda_task_cegb_penalty_;
  // CEGB lazy per-(feature, row) tracking state.
  bool cegb_has_lazy_ = false;
  size_t cegb_lazy_words_per_feature_ = 0;
  std::vector<double> cegb_penalty_feature_lazy_;
  CUDAVector<uint32_t> cuda_cegb_lazy_bitset_;
  CUDAVector<double> cuda_cegb_lazy_penalty_per_feature_;
  CUDAVector<double> cuda_cegb_lazy_cost_smaller_;
  CUDAVector<double> cuda_cegb_lazy_cost_larger_;
  ncclComm_t nccl_communicator_ = nullptr;
  cudaStream_t nccl_stream_ = nullptr;
  cudaEvent_t cegb_nccl_ready_events_[2] = {nullptr, nullptr};
  cudaEvent_t cegb_nccl_done_event_ = nullptr;
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_BEST_SPLIT_FINDER_HPP_
