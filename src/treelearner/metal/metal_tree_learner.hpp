/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_METAL_METAL_TREE_LEARNER_HPP_
#define FALCATA_SRC_TREELEARNER_METAL_METAL_TREE_LEARNER_HPP_

#include <Falcata/dataset.h>
#include <Falcata/objective_function.h>
#include <Falcata/sample_strategy.h>
#include <Falcata/tree.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../serial_tree_learner.h"

#if defined(USE_METAL) && defined(__OBJC__)
#import <Metal/Metal.h>
#endif

namespace Falcata {

class ScoreUpdater;
class PiecewiseLinearTreeCPU;
class MetalObliviousTreeTrainer;
class MetalWideTreeLearner;

#ifdef USE_METAL

namespace metal {
class MetalAdvancedModes;
class MetalLeafOps;
}  // namespace metal

/*!
 * \brief A numerical feature with more than 256 bins as several columns of at most 256, one per range of thresholds
 * (MetalTreeLearner::SplitsWideFeatures). A column holds clamp(bin - first, 0, cnt): "bin <= first + t" is the same
 * as "value <= t" for every t < cnt, so each column is an ordinary feature that offers its share of the thresholds.
 * Missing values keep a last bin of their own.
 */
struct WideColumn {
  uint32_t first = 0u;  // the column's first threshold
  uint32_t cnt = 0u;    // its thresholds
  uint32_t nan_bin = 0u;  // the feature's bin for missing values; 0: none

  uint32_t num_bin() const { return cnt + (nan_bin > 0u ? 2u : 1u); }
  uint32_t threshold(uint32_t t) const {
    // All values to the left and only missing ones to the right
    return (nan_bin > 0u && t >= cnt) ? nan_bin - 1u : first + t;
  }
};

/*!
 * \brief Apple Silicon Metal GPU-accelerated tree learner.
 * Inherits SerialTreeLearner to share col_sampler_, constraints_, cegb_,
 * SetRefitLeafOutputs, and GetParentOutput while executing histogram
 * construction, sibling subtraction, and numerical split finding on Metal
 * unified memory and branchless LUT row partitioning on CPU zero-copy.
 */
class MetalTreeLearner : public SerialTreeLearner {
 public:
  explicit MetalTreeLearner(const Config* config);
  ~MetalTreeLearner() override;

  void Init(const Dataset* train_data, bool is_constant_hessian) override;

  void ResetIsConstantHessian(bool is_constant_hessian) override;

  void ResetTrainingData(const Dataset* train_data,
                         bool is_constant_hessian) override;

  void ResetTrainingDataInner(const Dataset* train_data,
                              bool is_constant_hessian,
                              bool reset_multi_val_bin) override;

  void ResetConfig(const Config* config) override;

  void InitLinear(const Dataset* train_data, const int max_leaves) override;

  Tree* Train(const score_t* gradients, const score_t* hessians, bool is_first_tree) override;

  Tree* FitByExistingTree(const Tree* old_tree, const score_t* gradients,
                          const score_t* hessians) const override;

  Tree* FitByExistingTree(const Tree* old_tree, const std::vector<int>& leaf_pred,
                          const score_t* gradients, const score_t* hessians) const override;

  void SetBaggingData(const Dataset* subset, const data_size_t* used_indices,
                      data_size_t num_data) override;

  void AddPredictionToScore(const Tree* tree, double* out_score) const override;

  void RenewTreeOutput(Tree* tree, const ObjectiveFunction* obj,
                       std::function<double(const label_t*, int)> residual_getter,
                       data_size_t total_num_data, const data_size_t* bag_indices,
                       data_size_t bag_cnt, const double* train_score) const override;

  void RenewTreeOutputForClass(int class_id, Tree* tree, const ObjectiveFunction* obj,
                               std::function<double(const label_t*, int)> residual_getter,
                               data_size_t total_num_data, const data_size_t* bag_indices,
                               data_size_t bag_cnt, const double* train_score) const override;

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

  void SetNextQuantEfSlot(int slot_id) override { ef_class_override_ = slot_id; }

  const data_size_t* GetLeafDataIndices(int leaf, data_size_t* out_cnt) const override;

  /*! \brief Async CompleteDeviceTree job handle (pure C++ header; holds retained MTLCommandBuffer). */
  struct AsyncTreeJob {
    std::unique_ptr<Tree> tree;
    std::vector<uint32_t> active_gpu_feats;
    std::vector<uint32_t> cat_act_indices;
    void* retained_cb = nullptr;

    AsyncTreeJob() = default;
    ~AsyncTreeJob();
    AsyncTreeJob(AsyncTreeJob&& other) noexcept;
    AsyncTreeJob& operator=(AsyncTreeJob&& other) noexcept;
    AsyncTreeJob(const AsyncTreeJob&) = delete;
    AsyncTreeJob& operator=(const AsyncTreeJob&) = delete;
  };

  /*! \brief Share immutable Metal dataset buffers from slot 0 (zero extra bin RAM). */
  void EnableSharedDatasetFrom(const MetalTreeLearner* src);

  /*! \brief Pre-allocate device-tree buffers before concurrent multiclass rounds. */
  void PresizeDeviceTreeBuffers();

  /*! \brief True if CompleteDeviceTree path is usable for concurrent multiclass execution. */
  bool MulticlassConcurrentSupported() const;

  /*! \brief True if Complete or Selective DeviceTree path is usable for concurrent RF execution. */
  bool ForestConcurrentSupported() const;

  /*! \brief Whether one kernel may do histogram, subtraction and split search of a level (hist_and_split_pair_i32) */
  bool FusesSplit(uint32_t num_active) const;

  /*! \brief Whether leaf-wise trees grow on the GPU one level at a time (dev_select_best_first) */
  bool GrowsBestFirstByLevels() const;
  /*! \brief Whether trees grow on the GPU one level at a time, complete or best first */
  bool GrowsByLevels() const;
  /*! \brief Leaves that one level may search, which is what histogram buffers hold */
  int MaxLevelLeaves(bool best_first) const;
  /*! \brief Depth that no tree exceeds */
  uint32_t MaxLevels() const;
  /*! \brief Set how many levels the next best-first tree gets; false if the last one needs more */
  bool UpdateBestFirstLevels();

  /*! \brief Whether features with more than 256 bins can become several GPU columns (WideColumn) */
  bool SplitsWideFeatures() const;
  void StopSplittingWideFeatures();
  bool IsWideColumn(uint32_t gpu_feat) const;
  void ExtractGpuColumn(uint32_t gpu_feat, uint8_t* out) const;
  /*! \brief Whether trees of several classes can grow at once, for trainers that do not need Train() as fallback */
  bool GrowsConcurrently() const;

  /*! \brief Whether the root histogram comes from the tiled kernel of the other levels, not from the one by column */
  bool TilesRoot(uint32_t num_active) const;

  /*! \brief Whether nodes search random features that the GPU can draw (feature_fraction_bynode and nothing else) */
  bool SamplesFeaturesByNode() const;

  /*! \brief True if MetalRoundTrainer can grow this learner's trees. */
  bool RoundsSupported() const;

  uint64_t tree_counter() const { return tree_counter_; }
  void SetTreeCounter(uint64_t tc) { tree_counter_ = tc; }
  void AdvanceMissingPolicyTreeCounter(uint64_t delta) { missing_policy_tree_counter_ += delta; }
  void SetErrorFeedbackClass(int class_id) { ef_class_override_ = class_id; }
  void SyncSharedErrorFeedbackFrom(const MetalTreeLearner* src);
  ColSampler* mutable_col_sampler() { return &col_sampler_; }

  /*! \brief Estimate private per-slot Metal buffer memory in bytes (excluding shared dataset bins). */
  size_t EstimateMulticlassSlotBytes() const;

  /*! \brief Prepare gradients/root and commit CompleteDeviceTree command buffer asynchronously. */
  AsyncTreeJob StartCompleteDeviceTreeAsync(const score_t* gradients,
                                            const score_t* hessians,
                                            const std::vector<int8_t>& is_feat_used);

  /*! \brief Prepare gradients/bag/root and commit Complete or Selective DeviceTree CB asynchronously. */
  AsyncTreeJob StartDeviceTreeAsync(const score_t* gradients,
                                    const score_t* hessians,
                                    const std::vector<int8_t>& is_feat_used,
                                    const data_size_t* bag_indices,
                                    data_size_t bag_cnt);

  /*! \brief Wait for committed command buffer and materialize Tree splits on host. */
  std::unique_ptr<Tree> FinalizeCompleteDeviceTreeAsync(AsyncTreeJob* job);

  static bool ValidateAllPipelines();

 protected:
  bool IsCUDATreeLearner() const override { return true; }

 private:
  friend class MetalRoundTrainer;
  struct MetalBuffers;
  struct DeviceTreeLane;
  std::unique_ptr<MetalBuffers> metal_;
  std::unique_ptr<metal::MetalAdvancedModes> adv_;
  std::unique_ptr<metal::MetalLeafOps> leaf_ops_;
  std::unique_ptr<PiecewiseLinearTreeCPU> pl_trainer_;
  bool honest_fixed_cache_valid_ = false;
  int honest_fixed_cache_seed_ = 0;
  double honest_fixed_cache_ratio_ = -1.0;
  std::vector<data_size_t> honest_fixed_struct_;
  std::vector<data_size_t> honest_fixed_est_;
  std::unique_ptr<MetalObliviousTreeTrainer> oblivious_trainer_;
  std::unique_ptr<MetalWideTreeLearner> wide_learner_;
  bool wide_mode_requested_ = false;
  const MetalTreeLearner* shared_dataset_src_ = nullptr;
  mutable bool last_tree_oblivious_ = false;
  mutable bool oblivious_indices_materialized_ = false;

  bool is_constant_hessian_ = false;
  bool use_i32_hist_ = true;
  int allocated_num_leaves_ = 0;
  bool last_config_oblivious_ = false;
  int allocated_hist_leaves_ = 0;
  uint32_t best_first_levels_ = 0u;  // 0: no tree grown yet
  int best_first_calm_trees_ = 0;
  std::shared_ptr<DeviceTreeLane> unfinished_lane_;  // best-first tree in the queue, in case it needs more levels
  bool allocated_hist_i32_ = true;
  uint32_t gpu_num_features_ = 0;
  uint32_t num_dense_gpu_features_ = 0;
  uint32_t num_sparse_gpu_features_ = 0;
  uint32_t num_subbyte_gpu_features_ = 0;
  bool has_sparse_cols_ = false;
  bool has_subbyte_cols_ = false;
  uint32_t f_pad_ = 0;
  uint32_t fg_count_ = 0;
  uint32_t n_pad_ = 0;
  bool has_col_bins_ = false;
  /*! \brief GPU rounds that draw rows: about how many. The GPU fills in the rows and their number. 0: no such round */
  data_size_t expected_device_bag_ = 0;
  /*! \brief Most features have a bin with at least half of the rows, so the kernel that skips it is the fastest */
  bool skips_common_bins_ = false;
  std::vector<uint8_t> sparse_flip_mask_;
  std::vector<uint32_t> sparse_col_nnz_;

  // Per-tree compact column view state (active when feature_fraction < 0.65)
  bool compact_active_ = false;
  uint32_t compact_f_pad_ = 0;
  uint32_t compact_fg_count_ = 0;
  uint32_t hist_feat_stride_ = 0;

  // Mapping between Dataset inner features [0..num_features_-1] and GPU features [0..gpu_num_features_-1]
  std::vector<int32_t> feat_to_gpu_;
  std::vector<int32_t> gpu_to_feat_;
  bool splits_wide_features_ = false;
  bool wide_columns_allowed_ = true;
  std::vector<WideColumn> wide_columns_;  // per GPU feature, if splits_wide_features_
  std::vector<int32_t> wide_feats_;
  std::vector<std::vector<uint32_t>> wide_cols_;

  // Host FeatureMetainfo (offset = 0 since Metal histograms populate bin 0 too)
  std::vector<FeatureMetainfo> host_feat_metas_;

  // Partition state (leaf_begin_, leaf_count_ index into metal_->indices_ptr)
  mutable std::vector<data_size_t> leaf_begin_;
  mutable std::vector<data_size_t> leaf_count_;
  mutable std::vector<data_size_t> scratch_indices_;
  mutable bool root_implicit_iota_ = false;
  mutable bool indices_sorted_per_leaf_ = false;
  const data_size_t* used_data_indices_ = nullptr;
  data_size_t used_data_count_ = 0;

  // Per-leaf exact statistics and histogram slot mapping
  struct LeafState {
    double sum_grad = 0.0;
    double sum_hess = 0.0;
    int64_t sum_grad_q = 0;
    int64_t sum_hess_q = 0;
    double output = 0.0;
    double parent_output = 0.0;
    int hist_slot = 0;
    int depth = 0;
  };
  std::vector<LeafState> leaf_states_;

  // Per-tree gradient/hessian fixed-point scaling
  double scale_g_ = 1.0;
  double inv_scale_g_ = 1.0;
  double scale_h_ = 1.0;
  double inv_scale_h_ = 1.0;
  bool use_packed16_ = false;
  int qbins_ = 64;
  uint64_t tree_counter_ = 0;

  // Fixed-point sigma-delta error-feedback state (matching CUDA fixedpoint):
  // Per-class int8 residuals [2*row] = hess, [2*row+1] = grad in units of 1/128 quantum.
  // Slot 0 owns ef_residuals_ and precomputed per-row dither phases; concurrent worker slots share views.
  std::vector<int8_t> ef_residuals_;
  int8_t* ef_residuals_ptr_ = nullptr;
  size_t ef_residuals_size_ = 0;
  std::vector<float> ef_gphase_;
  std::vector<float> ef_hphase_;
  const float* ef_gphase_ptr_ = nullptr;
  const float* ef_hphase_ptr_ = nullptr;
  int ef_num_slots_ = 1;
  int ef_class_override_ = -1;
  std::string ef_quant_mode_;
  int ef_qbins_ = 0;
  int ef_seed_ = 0;

  // Env-gated phase profiler (FALCATA_METAL_PROFILE=1)
  struct ProfileStats {
    bool enabled = false;
    double init_extract_us = 0.0;
    double prep_grad_us = 0.0;
    double gpu_cb_us = 0.0;
    double cpu_split_reduce_us = 0.0;
    double partition_us = 0.0;
    double tree_commit_us = 0.0;
    double cpu_small_hist_us = 0.0;
    mutable double add_pred_us = 0.0;
    uint64_t cb_count = 0;
  };
  ProfileStats prof_;

  void ExtractDatasetToMetal();
  void AttachSharedDatasetFrom(const MetalTreeLearner* src);
  void ResetErrorFeedbackBuffer();
  void AllocateHistBuffers(int num_leaves);
  void AllocateDeviceTreeBuffers(int max_leaves, data_size_t num_data);
  void PrepareTreeGradients(const score_t* gradients, const score_t* hessians,
                            bool allow_device_tree, bool* out_use_device_tree);
  void RenewQuantizedLeafOutputsMetal(Tree* tree) const;
  void ApplyPostPruneIfNeeded(Tree* tree, int* out_cur_depth);
  void ApplyForcedSplits(Tree* tree,
                         const std::vector<uint32_t>& active_gpu_feats,
                         const std::vector<uint32_t>& cat_act_indices,
                         const std::vector<int>& active_wide_feats,
                         bool skip_gpu_split,
                         bool gpu_cat_split_valid,
                         bool use_gpu_argmax,
                         int* out_cur_depth);
  void EnsureRootIndicesMaterialized() const;
  void EnsureObliviousIndicesMaterialized(int num_leaves) const;
  Tree* TrainObliviousMetal(const score_t* gradients,
                            const score_t* hessians,
                            const std::vector<int8_t>& is_feat_used,
                            const std::vector<uint32_t>& active_gpu_feats,
                            const std::vector<uint32_t>& cat_act_indices,
                            const std::vector<int>& active_wide_feats);
  void PrepareTreeFeatureAndRootState(const std::vector<int8_t>& is_feat_used,
                                      std::vector<uint32_t>* active_gpu_feats,
                                      std::vector<uint32_t>* cat_act_indices,
                                      std::vector<int>* active_wide_feats);
  std::unique_ptr<Tree> CreateInitializedRootTree();
  void* CommitDeviceTree(DeviceTreeLane* lane, bool complete);
  void* EncodeDeviceTreeCB(const std::vector<uint32_t>& active_gpu_feats,
                           const std::vector<uint32_t>& cat_act_indices, bool complete);
#ifdef __OBJC__
  // Encoders of a whole tree, one pipeline stage at a time, so that the trees of several classes can
  // share a concurrent encoder. A stage that has nothing to do returns false.
  void SetupDeviceTreeLane(const std::vector<uint32_t>& active_gpu_feats,
                           const std::vector<uint32_t>& cat_act_indices, DeviceTreeLane* lane);
  void EncodeCompactGather(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane);
  void EncodeReducePartials(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane,
                            NSUInteger level_offset, NSInteger indirect_offset);
  bool EncodeCompleteLevelStage(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane,
                                uint32_t d, int stage);
  /*! \brief Draw the features of the nodes about to be searched; indirect_offset < 0: of the root */
  bool EncodeSampleNodeFeatures(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane,
                                NSInteger indirect_offset);
  bool SelectiveNeedsCompactGather(const DeviceTreeLane& lane) const;
  bool EncodeSelectiveRootStage(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane, int stage);
  bool EncodeSelectiveStepStage(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane,
                                uint32_t s, int stage);
  bool EncodeClearLevels(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane);
  bool EncodeFinishBestFirst(id<MTLComputeCommandEncoder> enc, const DeviceTreeLane& lane);
  void EncodeSyncTerminal(id<MTLComputeCommandEncoder> enc);
  static void EncodeDeviceTrees(id<MTLComputeCommandEncoder> enc, const std::vector<DeviceTreeLane*>& lanes,
                                bool complete, bool concurrent);
#endif  // __OBJC__
  void WaitAndReleaseDeviceTreeCB(void* retained_cb);
  void CommitCompleteDeviceTreeSplits(Tree* tree_ptr, int* out_cur_depth);
  void RunCompleteDeviceTree(Tree* tree_ptr,
                             const std::vector<uint32_t>& active_gpu_feats,
                             const std::vector<uint32_t>& cat_act_indices,
                             int* out_cur_depth);
  void RunSelectiveDeviceTree(Tree* tree_ptr,
                              const std::vector<uint32_t>& active_gpu_feats,
                              const std::vector<uint32_t>& cat_act_indices,
                              int* out_cur_depth);
  void RunGpuHistAndSplit(
      const std::vector<int>& compute_leaves,
      const std::vector<std::pair<int, int>>& sub_pairs,
      const std::vector<int>& eval_leaves,
      const std::vector<uint32_t>& active_gpu_feats,
      const std::vector<uint32_t>& cat_act_indices,
      bool gather_compact_first,
      bool skip_gpu_split,
      bool use_gpu_argmax);
  void RunCpuHistAndSub(
      int smaller_leaf,
      int parent_slot,
      bool do_subtract,
      const std::vector<uint32_t>& active_gpu_feats);
  void EvaluateCpuAndReduceSplits(
      const std::vector<int>& eval_leaves,
      const std::vector<uint32_t>& active_gpu_feats,
      const std::vector<int>& active_wide_feats,
      const Tree* tree,
      bool gpu_split_valid,
      bool gpu_cat_split_valid,
      bool gpu_argmax_valid);
  bool PartitionLeaf(int leaf, int inner_feat, uint32_t threshold,
                     const std::vector<uint32_t>& cat_bitset_inner,
                     bool is_numerical, bool default_left,
                     int right_leaf, data_size_t* out_left_cnt,
                     data_size_t* out_right_cnt);
  void PartitionLevelBatch(const std::vector<int>& leaves_to_split,
                           const std::vector<int>& right_leaves,
                           std::vector<uint8_t>* split_ok);
  void ApplySingleLeafSplit(Tree* tree, int best_leaf, int* out_left, int* out_right,
                            bool* out_did_split,
                            std::vector<int>* out_leaves_need_update = nullptr);
};

/*!
 * \brief Concurrent multiclass GBDT trainer for Apple Silicon Metal.
 * Pipelines up to kMaxConcurrentQueues independent MetalTreeLearner slots
 * sharing immutable dataset Metal buffers from slot 0, overlapping CPU gradient
 * prep, tree split commit, and AddPredictionToScore with GPU command buffers.
 */
class MetalMulticlassTrainer {
 public:
  static constexpr int kMaxConcurrentQueues = 4;

  MetalMulticlassTrainer(const Config* config, const Dataset* train_data,
                         bool is_constant_hessian, TreeLearner* main_learner);
  ~MetalMulticlassTrainer();

  static bool Supports(TreeLearner* learner);

  int EnsureSlots(int wanted);
  int num_slots() const { return static_cast<int>(slots_.size()); }

  void ResetConfig(const Config* config);

  void TrainRound(const score_t* gradients, const score_t* hessians,
                  const std::vector<bool>& class_need_train,
                  double shrinkage_rate, const std::vector<double>& init_scores,
                  bool apply_bias_in_round, ScoreUpdater* train_score_updater,
                  std::vector<std::unique_ptr<Tree>>* out_trees);

 private:
  const Config* config_;
  const Dataset* train_data_;
  bool is_constant_hessian_;
  std::vector<MetalTreeLearner*> slots_;
  std::vector<std::unique_ptr<TreeLearner>> owned_;
};

/*!
 * \brief Gradient boosting rounds that stay on the GPU.
 *
 * Scores, gradients, quantization, tree growth and score updates of a round are one command buffer (or a
 * few), and up to kRoundsInFlight rounds are queued ahead. The host only turns finished split records into
 * Tree objects. Row-sized data returns to the host when somebody reads the scores.
 */
class MetalRoundTrainer {
 public:
  static constexpr int kRoundsInFlight = 2;
  /*! \brief The mean |gradient| for the divergence check is that of at least this many gradients, or of all */
  static constexpr size_t kGradientSampleCap = 1 << 16;

  MetalRoundTrainer(const Config* config, const Dataset* train_data, bool is_constant_hessian,
                    int num_class, TreeLearner* main_learner);
  ~MetalRoundTrainer();

  /*! \brief Whether the learner's configuration can grow its trees inside GPU rounds. */
  static bool Supports(TreeLearner* learner, int num_class, const SampleStrategy::DeviceSampleSpec& sample);

  /*!
   * \brief Train one tree per class and add them, times shrinkage, to the scores.
   * \param spec The objective's gradient formula
   * \param sampler Holds the random streams that the rows are drawn from
   * \param sample How rows are drawn
   * \param iter Number of this round
   * \param rounds_left Rounds that the training may still need, this one included: limits queueing ahead
   * \param scores The training scores. On success they stay on the GPU until they are read
   * \param checks_at Whether the gradients of an iteration are checked
   * \param check_gradients Called in these iterations with the mean magnitude, before anything changes; may throw
   * \param trees Output: one tree per class, before shrinkage
   * \param num_sampled Output: rows that the trees were fitted to
   * \return false if this round needs the host path; scores and learner are as before the call
   */
  bool TrainRound(const ObjectiveFunction::DeviceGradientSpec& spec, const SampleStrategy& sampler,
                  const SampleStrategy::DeviceSampleSpec& sample, int iter, double shrinkage, int rounds_left,
                  ScoreUpdater* scores, const std::function<bool(int)>& checks_at,
                  const std::function<void(double)>& check_gradients,
                  std::vector<std::unique_ptr<Tree>>* trees, data_size_t* num_sampled);

  /*! \brief Take over a new configuration that the main learner already has. false: make a new trainer. */
  bool ResetConfig(const Config* config);

  /*! \brief Drop the rounds that are queued ahead. Call before changing the learner that they use. */
  void DropQueued();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/*!
 * \brief Concurrent Random Forest trainer for Apple Silicon Metal.
 * Pipelines up to kMaxConcurrentSlots independent MetalTreeLearner slots
 * sharing immutable dataset Metal buffers from slot 0 across independent RF
 * trees/bags in parallel command buffers while preserving exact tree order,
 * feature-sampling order, and RNG counter determinism.
 */
class MetalForestTrainer {
 public:
  static constexpr int kMaxConcurrentSlots = 6;

  struct Job {
    int slot = 0;
    const data_size_t* bag = nullptr;
    data_size_t bag_cnt = 0;
    const score_t* gradients = nullptr;
    const score_t* hessians = nullptr;
    int quant_ef_slot = -1;
  };

  MetalForestTrainer(const Config* config, const Dataset* train_data,
                     bool is_constant_hessian, TreeLearner* main_learner);
  ~MetalForestTrainer();

  static bool Supports(TreeLearner* learner);

  int EnsureSlots(int wanted);
  int num_slots() const { return static_cast<int>(slots_.size()); }
  TreeLearner* learner(int slot) const;

  void ResetConfig(const Config* config);
  void SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask);
  void RewindTo(int job_index);

  void Train(const std::vector<Job>& jobs, std::vector<std::unique_ptr<Tree>>* trees);

 private:
  const Config* config_;
  const Dataset* train_data_;
  bool is_constant_hessian_;
  std::vector<MetalTreeLearner*> slots_;
  std::vector<std::unique_ptr<TreeLearner>> owned_;
  std::vector<uint64_t> job_tree_counters_;
  std::vector<std::unique_ptr<ColSampler>> job_samplers_;
};

#endif  // USE_METAL

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_METAL_METAL_TREE_LEARNER_HPP_
