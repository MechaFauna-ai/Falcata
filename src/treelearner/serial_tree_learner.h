/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_SERIAL_TREE_LEARNER_H_
#define FALCATA_SRC_TREELEARNER_SERIAL_TREE_LEARNER_H_

#include <Falcata/dataset.h>
#include <Falcata/tree.h>
#include <Falcata/tree_learner.h>
#include <Falcata/cuda/vector_cudahost.h>
#include <Falcata/utils/array_args.h>
#include <Falcata/utils/json11.h>
#include <Falcata/utils/random.h>

#include <algorithm>
#include <string>
#include <utility>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>
#include <set>

#include "col_sampler.hpp"
#include "cpu_gradient_discretizer.hpp"
#include "data_partition.hpp"
#include "era_vector_split.hpp"
#include "feature_histogram.hpp"
#include "gradient_discretizer.hpp"
#include "leaf_splits.hpp"
#include "monotone_constraints.hpp"
#include "oblivious_cegb.hpp"
#include "small_node_search.hpp"
#include "split_info.hpp"

namespace Falcata {

namespace vector_leaf_cpu {
class VectorHistogramBuilder;
struct VectorLeafPlan;
}  // namespace vector_leaf_cpu

using json11_internal_lightgbm::Json;

/*! \brief forward declaration */
class CostEfficientGradientBoosting;

/*!
* \brief Used for learning a tree by single machine
*/
class SerialTreeLearner: public TreeLearner {
 public:
  friend CostEfficientGradientBoosting;
  explicit SerialTreeLearner(const Config* config);

  ~SerialTreeLearner();

  void Init(const Dataset* train_data, bool is_constant_hessian) override;

  void ShareHistogramStore(std::shared_ptr<HistogramStore> store) override {
    CHECK(!IsCUDATreeLearner());
    histogram_pool_.ShareStore(std::move(store));
  }

  void ResetTrainingData(const Dataset* train_data,
                         bool is_constant_hessian) override {
    full_train_data_ = train_data;
    quant_row_mult_.clear();
    ResetTrainingDataInner(train_data, is_constant_hessian, true);
  }

  void ResetIsConstantHessian(bool is_constant_hessian) override {
    share_state_->is_constant_hessian = is_constant_hessian;
    if (!IsCUDATreeLearner() && config_->use_quantized_grad) {
      ConfigureCpuQuantizer(is_constant_hessian, /*preserve_state=*/true, /*rescan_labels=*/false);
    }
  }

  void ResetTrainFieldDependentState() override {
    if (!IsCUDATreeLearner() && cpu_quantizer_ != nullptr) {
      cpu_quantizer_->InvalidateRareBinaryCache();
    }
  }

  void SetQuantRareClassRowMult(const uint8_t* row_mult, data_size_t num_data) override {
    if (row_mult != nullptr && num_data > 0) {
      quant_row_mult_.assign(row_mult, row_mult + num_data);
    } else {
      quant_row_mult_.clear();
    }
    ResetTrainFieldDependentState();
  }

  virtual void ResetTrainingDataInner(const Dataset* train_data,
                                      bool is_constant_hessian,
                                      bool reset_multi_val_bin);

  void ResetConfig(const Config* config) override;

  void ResetAfterFailedFirstIter() override;

  void SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask) override {
    col_sampler_.SetAllowedFeatures(allowed_raw_mask);
  }

  void SetNextTreeFeatureSample(const std::vector<int>& used_feature_indices) override {
    next_tree_feature_sample_ = used_feature_indices;
    has_next_tree_feature_sample_ = true;
  }

  void SetNextQuantEfSlot(int slot_id) override {
    next_quant_ef_slot_ = slot_id;
  }

  bool QuantHessianRidgeActive() const override { return quant_hessian_ridge_active_; }

  void SetQuantHessianRidgeOff(bool off) override { quant_hessian_ridge_off_ = off; }

  std::unique_ptr<DrawState> SaveDrawState() override;

  void RestoreDrawState(const DrawState* state) override;

  inline void SetForcedSplit(const Json* forced_split_json) override {
    if (forced_split_json != nullptr && !forced_split_json->is_null()) {
      forced_split_json_ = forced_split_json;
    } else {
      forced_split_json_ = nullptr;
    }
  }

  virtual const data_size_t* GetLeafDataIndices(int leaf, data_size_t* out_cnt) const {
    return data_partition_->GetIndexOnLeaf(leaf, out_cnt);
  }

  Tree* Train(const score_t* gradients, const score_t *hessians, bool is_first_tree) override;

  Tree* FitByExistingTree(const Tree* old_tree, const score_t* gradients, const score_t* hessians) const override;

  Tree* FitByExistingTree(const Tree* old_tree, const std::vector<int>& leaf_pred,
                          const score_t* gradients, const score_t* hessians) const override;

  void SetBaggingData(const Dataset* subset, const data_size_t* used_indices, data_size_t num_data) override {
    honest_est_active_ = false;
    if (subset == nullptr) {
      honest_orig_used_indices_ = used_indices;
      honest_orig_num_used_ = num_data;
      if (train_data_ != full_train_data_) {
        // the previous bag was a subset dataset (bagging changed by a reset): train on the full data again
        ResetTrainingDataInner(full_train_data_, share_state_->is_constant_hessian, false);
      }
      data_partition_->SetUsedDataIndices(used_indices, num_data);
      share_state_->SetUseSubrow(false);
    } else {
      honest_orig_used_indices_ = nullptr;
      honest_orig_num_used_ = 0;
      // the subset holds exactly the bag; drop row indices an earlier index-based bag left behind
      data_partition_->SetUsedDataIndices(nullptr, 0);
      ResetTrainingDataInner(subset, share_state_->is_constant_hessian, false);
      share_state_->SetUseSubrow(true);
      share_state_->SetSubrowCopied(false);
      share_state_->bagging_use_indices = used_indices;
      share_state_->bagging_indices_cnt = num_data;
    }
  }

  void AddPredictionToScore(const Tree* tree,
                            double* out_score) const override {
    const int num_leaves = tree->num_leaves();
    CHECK_LE(num_leaves, data_partition_->num_leaves());
    if (num_leaves <= 1) {
      return;
    }
    const int leaf_dim = tree->leaf_value_dim();
    if (leaf_dim > 1) {
      const size_t plane_stride = static_cast<size_t>(num_data_);
      const int num_threads = OMP_NUM_THREADS();
#pragma omp parallel for num_threads(num_threads) schedule(static) if (num_leaves >= 4 && num_data_ >= 1024)
      for (int i = 0; i < num_leaves; ++i) {
        data_size_t cnt = 0;
        const data_size_t* idx = data_partition_->GetIndexOnLeaf(i, &cnt);
        if (cnt <= 0) {
          continue;
        }
        const double* leaf_vec = tree->LeafOutputVector(i);
        for (int t = 0; t < leaf_dim; ++t) {
          const double val = leaf_vec[t];
          if (val != 0.0) {
            double* plane = out_score + static_cast<size_t>(t) * plane_stride;
            for (data_size_t j = 0; j < cnt; ++j) {
              plane[idx[j]] += val;
            }
          }
        }
      }
      return;
    }
    int64_t total_rows = 0;
    for (int i = 0; i < num_leaves; ++i) {
      total_rows += data_partition_->leaf_count(i);
    }
    if (total_rows <= 0) {
      return;
    }
    auto add_leaf_chunk = [out_score](const data_size_t* idx, data_size_t cnt, double output) {
      constexpr data_size_t kPrefetchDist = 16;
      const data_size_t pf_end = (cnt > kPrefetchDist) ? (cnt - kPrefetchDist) : 0;
      data_size_t j = 0;
      for (; j < pf_end; ++j) {
        PREFETCH_T0(out_score + idx[j + kPrefetchDist]);
        out_score[idx[j]] += output;
      }
      for (; j < cnt; ++j) {
        out_score[idx[j]] += output;
      }
    };
    auto add_honest_est = [&]() {
      if (!honest_est_active_ || honest_est_indices_.empty()) {
        return;
      }
      const data_size_t n_est = static_cast<data_size_t>(honest_est_indices_.size());
      const data_size_t* est_idx = honest_est_indices_.data();
      const int* est_leaf = honest_est_leaf_ids_.data();
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (n_est >= 4096)
      for (data_size_t i = 0; i < n_est; ++i) {
        out_score[est_idx[i]] += static_cast<double>(tree->LeafOutput(est_leaf[i]));
      }
    };
    const int num_threads = OMP_NUM_THREADS();
    constexpr int64_t kMinParallelRows = 4096;
    if (num_threads <= 1 || total_rows < kMinParallelRows) {
      for (int i = 0; i < num_leaves; ++i) {
        data_size_t cnt_leaf_data = 0;
        const data_size_t* tmp_idx = data_partition_->GetIndexOnLeaf(i, &cnt_leaf_data);
        if (cnt_leaf_data > 0) {
          add_leaf_chunk(tmp_idx, cnt_leaf_data, static_cast<double>(tree->LeafOutput(i)));
        }
      }
      add_honest_est();
      return;
    }
    const int64_t target_chunks = static_cast<int64_t>(num_threads) * 4;
    const data_size_t chunk_size = static_cast<data_size_t>(
        std::max<int64_t>(512, std::min<int64_t>(4096, (total_rows + target_chunks - 1) / target_chunks)));
    size_t max_chunks = 0;
    for (int i = 0; i < num_leaves; ++i) {
      const data_size_t cnt = data_partition_->leaf_count(i);
      if (cnt > 0) {
        max_chunks += static_cast<size_t>((static_cast<int64_t>(cnt) + chunk_size - 1) / chunk_size);
      }
    }
    struct LeafChunk {
      const data_size_t* idx;
      data_size_t cnt;
      double output;
    };
    constexpr size_t kStackChunkCap = 512;
    LeafChunk stack_chunks[kStackChunkCap];
    std::vector<LeafChunk> heap_chunks;
    LeafChunk* chunks = stack_chunks;
    if (max_chunks > kStackChunkCap) {
      heap_chunks.resize(max_chunks);
      chunks = heap_chunks.data();
    }
    size_t pos = 0;
    for (int i = 0; i < num_leaves; ++i) {
      data_size_t cnt = 0;
      const data_size_t* base = data_partition_->GetIndexOnLeaf(i, &cnt);
      if (cnt <= 0) {
        continue;
      }
      const double output = static_cast<double>(tree->LeafOutput(i));
      if (cnt <= chunk_size) {
        chunks[pos++] = {base, cnt, output};
      } else {
        const data_size_t n_sub = static_cast<data_size_t>(
            (static_cast<int64_t>(cnt) + chunk_size - 1) / chunk_size);
        const data_size_t sub_size = static_cast<data_size_t>(
            (static_cast<int64_t>(cnt) + n_sub - 1) / n_sub);
        data_size_t rem = cnt;
        const data_size_t* ptr = base;
        while (rem > 0) {
          const data_size_t step = std::min(sub_size, rem);
          chunks[pos++] = {ptr, step, output};
          ptr += step;
          rem -= step;
        }
      }
    }
    const int64_t num_chunks = static_cast<int64_t>(pos);
    if (num_chunks <= 1 || num_threads <= 1) {
      for (int64_t c = 0; c < num_chunks; ++c) {
        add_leaf_chunk(chunks[c].idx, chunks[c].cnt, chunks[c].output);
      }
      add_honest_est();
      return;
    }
#pragma omp parallel for num_threads(num_threads) schedule(static, 1)
    for (int64_t c = 0; c < num_chunks; ++c) {
      add_leaf_chunk(chunks[c].idx, chunks[c].cnt, chunks[c].output);
    }
    add_honest_est();
  }

  void RenewTreeOutput(Tree* tree, const ObjectiveFunction* obj, std::function<double(const label_t*, int)> residual_getter,
                       data_size_t total_num_data, const data_size_t* bag_indices, data_size_t bag_cnt, const double* train_score) const override;

  void RenewTreeOutputForClass(int class_id, Tree* tree, const ObjectiveFunction* obj,
                               std::function<double(const label_t*, int)> residual_getter,
                               data_size_t total_num_data, const data_size_t* bag_indices,
                               data_size_t bag_cnt, const double* train_score) const override;

  void SetAllowEmptyLeafRenewal(bool allow) override { allow_empty_leaf_renewal_ = allow; }

  void SetRenewalRowMask(const uint8_t* host_row_mult, const uint8_t* /*cuda_row_mult*/) const override {
    renewal_host_row_mult_ = host_row_mult;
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

  void SyncCEGBUsedFeatures(const std::vector<int>& used_real_features,
                            bool reset_existing) override;

  /*! \brief Get output of parent node, used for path smoothing */
  double GetParentOutput(const Tree* tree, const LeafSplits* leaf_splits) const;

 protected:
  /*! \brief Vector leaves whose targets miss labels in different rows: say once what sketching does about it */
  void ReportSketchWithMissingLabels(bool random_projection);
  bool reported_masked_sketch_ = false;

  /*! \brief The labels behind the gradients */
  const Metadata& LabelMetadata() const {
    return label_metadata_ != nullptr ? *label_metadata_ : train_data_->metadata();
  }

  /*! \brief Refit: sets each leaf's output from the refit rows' per-leaf gradient and hessian sums (hessian sums
   *  include the kEpsilon start) and row counts, decayed toward the old output. With path_smooth, node outputs
   *  are rebuilt top-down from the same sums, as training smooths them. Shared by the CPU and CUDA learners. */
  void SetRefitLeafOutputs(Tree* tree, const std::vector<double>& leaf_sum_grad, const std::vector<double>& leaf_sum_hess,
                           const std::vector<data_size_t>& leaf_cnt) const;

  void ComputeBestSplitForFeature(FeatureHistogram* histogram_array_,
                                  int feature_index, int real_fidx,
                                  int8_t is_feature_used, int num_data,
                                  const LeafSplits* leaf_splits,
                                  SplitInfo* best_split, double parent_output);

  void ComputeBestSplitForFeatureWithScratch(
      FeatureHistogram* histogram_array_, int feature_index, int real_fidx,
      int8_t is_feature_used, int num_data, const LeafSplits* leaf_splits,
      SplitInfo* best_split, double parent_output, SplitInfo* scratch_split);

  void GetShareStates(const Dataset* dataset, bool is_constant_hessian, bool is_first_time);

  /*! \brief Whether this learner constructs histograms on the CUDA device
   *  (lets Dataset::GetShareStates skip the host multi-val bin build). */
  virtual bool IsCUDATreeLearner() const { return false; }

  /*! \brief Whether the host-side growth state (row partition, ordered gradients, histogram cache) goes unused: a
   *  learner that grows every tree on the device and never falls back to the host loop. Init then leaves it empty
   *  (no rows, no ordered gradients, no histogram cache); ResetTrainingData sizes the rows and ordered gradients in
   *  full as before. */
  virtual bool HostGrowthStateUnused() const { return false; }

  void RecomputeBestSplitForLeaf(Tree* tree, int leaf, SplitInfo* split);

  /*!
  * \brief Some initial works before training
  */
  virtual void BeforeTrain();

  /*!
  * \brief Some initial works before FindBestSplit
  */
  virtual bool BeforeFindBestSplit(const Tree* tree, int left_leaf, int right_leaf);

  virtual void FindBestSplits(const Tree* tree);

  virtual void FindBestSplits(const Tree* tree, const std::set<int>* force_features);

  virtual void ConstructHistograms(const std::vector<int8_t>& is_feature_used, bool use_subtract);

  virtual void FindBestSplitsFromHistograms(const std::vector<int8_t>& is_feature_used, bool use_subtract, const Tree*);

  /*!
  * \brief Partition tree and data according best split.
  * \param tree Current tree, will be splitted on this function.
  * \param best_leaf The index of leaf that will be splitted.
  * \param left_leaf The index of left leaf after splitted.
  * \param right_leaf The index of right leaf after splitted.
  * \return False if the actual partition would create an empty child.
  */
  inline virtual bool Split(Tree* tree, int best_leaf, int* left_leaf,
    int* right_leaf) {
    return SplitInner(tree, best_leaf, left_leaf, right_leaf, true);
  }

  bool SplitInner(Tree* tree, int best_leaf, int* left_leaf, int* right_leaf,
                  bool update_cnt);

  /*! \brief Whether FindBestSplits builds histograms of each node's sampled features only (wide data) */
  bool UseByNodeOnlyHistograms() const;

  /*! \brief Whether this configuration and dataset can use SmallNodeSearch */
  bool SmallNodeSearchEligible();
  /*! \brief Entries of the host histogram cache */
  int HostHistogramCacheSize() const;
  /*! \brief Whether the host histogram cache allocates an entry only when first asked for it. The CUDA learner keeps
   *  its histograms on the device, where a host copy per leaf would only waste memory (gigabytes on wide data). */
  bool HostHistogramsOnDemand();

  /*! \brief Whether SmallNodeSearch can handle the dataset's bins; sets small_node_max_bin_ */
  bool SmallNodeSearchHandlesBins();

  /*! \brief Per tree: enable SmallNodeSearch if it is eligible */
  void PrepareSmallNodeSearch();

  /*! \brief At the tree's first small node: start SmallNodeSearch if it is exact for the tree's gradients */
  bool StartSmallNodes();

  /*! \brief Decide whether the current leaves are searched by SmallNodeSearch, and register them if so */
  bool EnterSmallNodes(int left_leaf, int right_leaf);

  /*! \brief FindBestSplits for leaves registered by EnterSmallNodes */
  void FindBestSplitsInSmallNodes(const Tree* tree);

  /*!
  * \brief Number of rows in the two children of a split, after partitioning. Overridden by the distributed
  *        learners to sum their machines' counts: the counts inferred from the histograms (sum of hessians
  *        times the leaf's rows per hessian) are only exact for a constant hessian.
  */
  virtual void PartitionedChildCounts(int left_leaf, int right_leaf, data_size_t* left_count,
                                      data_size_t* right_count) const {
    *left_count = data_partition_->leaf_count(left_leaf);
    *right_count = data_partition_->leaf_count(right_leaf);
  }

  /*!
  * \brief Gradient and hessian sums of the root, for its output. The voting-parallel learner keeps its local sums
  *        in smaller_leaf_splits_ and the global ones apart, so it returns the global ones: a tree without a split
  *        took the machine's local root output, and the machines' models differed.
  */
  virtual const LeafSplits* RootLeafSplits() const { return smaller_leaf_splits_.get(); }
  /*! \brief Rows of the root for its (path-smoothed) output: the parallel learners use the global count */
  virtual data_size_t RootLeafCount() const { return num_data_; }

  /*! \brief True when rows are partitioned across workers (data/voting parallel), false for serial/feature-parallel. */
  virtual bool IsDataParallel() const { return false; }

  /* Force splits with forced_split_json dict and then return num splits forced.*/
  int32_t ForceSplits(Tree* tree, int* left_leaf, int* right_leaf,
                      int* cur_depth);

  std::set<int> FindAllForceFeatures(Json force_split_leaf_setting);

  /*! \brief Warn, once per feature, that a forced split names a feature the dataset does not use */
  void WarnUnusedForcedSplitFeature(int feature);

  /*!
  * \brief Get the number of data in a leaf
  * \param leaf_idx The index of leaf
  * \return The number of data in the leaf_idx leaf
  */
  inline virtual data_size_t GetGlobalDataCountInLeaf(int leaf_idx) const;

  /*! \brief Train an oblivious (symmetric) tree where every node at depth d shares one split condition. */
  void TrainOblivious(Tree* tree);
  /*! \brief Train a leaf-wise tree with native per-node sparse oblique splits (split_axis=sparse_oblique). */
  void TrainSparseOblique(Tree* tree);

  /*! \brief Era-aware tree; with ``planes`` a vector-leaf tree, whose leaf values the caller fits afterwards */
  void TrainEraSplit(Tree* tree, const EraGradientPlanes* planes = nullptr);

  /*! \brief number of data */
  data_size_t num_data_;
  /*! \brief monotonic oblivious tree counter for stateless deterministic RNG (extra_trees / cat_random_search) */
  uint64_t oblivious_tree_counter_ = 0;
  /*! \brief Rows of train_data_ in each bin of a categorical feature (by inner feature, empty: not counted yet),
   *  for the oblivious search. Cleared whenever the rows of train_data_ can have changed. */
  std::vector<std::vector<data_size_t>> oblivious_cat_bin_counts_;
  uint64_t sparse_oblique_tree_counter_ = 0;
  /*! \brief number of features */
  int num_features_;
  /*! \brief training data */
  const Dataset* train_data_;
  /*! \brief the full training data; train_data_ is a bagging subset of it while subset bagging is on */
  const Dataset* full_train_data_ = nullptr;
  /*! \brief gradients of current iteration */
  const score_t* gradients_;
  /*! \brief hessians of current iteration */
  const score_t* hessians_;
  /*! \brief training data partition on leaves */
  std::unique_ptr<DataPartition> data_partition_;
  /*! \brief pointer to histograms array of parent of current leaves */
  FeatureHistogram* parent_leaf_histogram_array_;
  /*! \brief pointer to histograms array of smaller leaf */
  FeatureHistogram* smaller_leaf_histogram_array_;
  /*! \brief pointer to histograms array of larger leaf */
  FeatureHistogram* larger_leaf_histogram_array_;
  /*! \brief store best split points for all leaves */
  std::vector<SplitInfo> best_split_per_leaf_;
  /*! \brief store best split per feature for all leaves */
  std::vector<SplitInfo> splits_per_leaf_;
  /*! \brief stores minimum and maximum constraints for each leaf */
  std::unique_ptr<LeafConstraintsBase> constraints_;

  /*! \brief stores best thresholds for all feature for smaller leaf */
  std::unique_ptr<LeafSplits> smaller_leaf_splits_;
  /*! \brief stores best thresholds for all feature for larger leaf; allocated in Init and never null,
   *  leaf_index() < 0 means there is no larger leaf (e.g. at the root) */
  std::unique_ptr<LeafSplits> larger_leaf_splits_;
#if defined(USE_CUDA)
  /*! \brief gradients of current iteration, ordered for cache optimized */
  std::vector<score_t, CHAllocator<score_t>> ordered_gradients_;
  /*! \brief hessians of current iteration, ordered for cache optimized */
  std::vector<score_t, CHAllocator<score_t>> ordered_hessians_;
#else
  /*! \brief gradients of current iteration, ordered for cache optimized */
  std::vector<score_t, Common::AlignmentAllocator<score_t, kAlignedSize>> ordered_gradients_;
  /*! \brief hessians of current iteration, ordered for cache optimized */
  std::vector<score_t, Common::AlignmentAllocator<score_t, kAlignedSize>> ordered_hessians_;
#endif
  /*! \brief used to cache historical histogram to speed up*/
  HistogramPool histogram_pool_;
  /*! \brief config of tree learner (may point to rare_step_config_ when rare-class auto step limit applies)*/
  const Config* config_;
  /*! \brief caller-supplied config before any rare-class auto max_delta_step override */
  const Config* base_config_ = nullptr;
  /*! \brief effective config copy holding AutoStepLimit() while the rare-class override is active */
  std::unique_ptr<Config> rare_step_config_;
  ColSampler col_sampler_;
  // nullptr until SetForcedSplit provides one. Must be initialized here: the
  // NCCL per-device components create learners that never receive the
  // GBDT::Init SetForcedSplit call (it goes to the master learner, which
  // NCCLGBDT resets), so any pre-SetForcedSplit read would otherwise be
  // uninitialized garbage (segfault in HybridGrowthUsable's
  // forced_split_json_->is_null() on NCCL worker threads).
  const Json* forced_split_json_ = nullptr;
  /*! \brief forced-split features already reported as unused by the dataset */
  std::set<int> warned_unused_forced_split_features_;
  struct alignas(64) AlignedSplitInfo {
    SplitInfo info;
    bool operator>(const AlignedSplitInfo& other) const {
      return info > other.info;
    }
  };

  /*! \brief reusable per-split scratch buffers to avoid heap allocations in hot loops */
  std::vector<int8_t> is_feature_used_scratch_;
  std::vector<int8_t> smaller_node_used_features_scratch_;
  std::vector<int8_t> larger_node_used_features_scratch_;
  std::vector<int> smaller_node_feature_list_scratch_;
  std::vector<int> larger_node_feature_list_scratch_;
  std::vector<AlignedSplitInfo> smaller_best_splits_;
  std::vector<AlignedSplitInfo> larger_best_splits_;
  std::vector<AlignedSplitInfo> thread_split_scratch_;
  SmallNodeSearch small_node_search_;
  /*! \brief SmallNodeSearch may be used in this tree */
  bool small_nodes_enabled_ = false;
  /*! \brief True if row Hessians vary across this tree (uses sound child-splittable bound for parent-feature pruning) */
  bool has_varying_hessian_ = false;
  /*! \brief Lower bound on row Hessians per leaf (or -1 if negative/non-finite/multi-machine), for sound pruning */
  std::vector<double> leaf_min_hessian_;
  /*! \brief Compute exact minimum non-negative effective row Hessian over a leaf's rows (or -1 if unsafe) */
  double ComputeLeafMinHessian(const data_size_t* indices, data_size_t cnt) const;
  /*! \brief Allow empty/unlabelled leaves during refit leaf renewal */
  mutable bool allow_empty_leaf_renewal_ = false;
  /*! \brief Optional host row mask (0 = excluded) during refit leaf renewal */
  mutable const uint8_t* renewal_host_row_mult_ = nullptr;
  /*! \brief SmallNodeSearchHandlesBins, once known for the training data; -1 before */
  int small_node_bins_ok_ = -1;
  /*! \brief Largest number of bins of a feature */
  int small_node_max_bin_ = 0;
  /*! \brief Whether some feature's bins are stored sparse */
  bool small_node_has_sparse_ = false;
  /*! \brief Bins of all categorical features */
  int64_t small_node_cat_bins_ = 0;
  /*! \brief Without sampling by node: this tree's feature list was made */
  bool small_node_features_ready_ = false;
  /*! \brief StartSmallNodes succeeded for this tree */
  bool small_nodes_started_ = false;
  /*! \brief Bins read so far for nodes SmallNodeSearch could have searched, had it been started */
  double small_node_missed_work_ = 0.0;
  /*! \brief Rows of the tree */
  data_size_t small_node_tree_rows_ = 0;
  /*! \brief The current leaves are searched by SmallNodeSearch */
  bool in_small_nodes_ = false;
  /*! \brief Leaves of this tree searched by SmallNodeSearch, for the debug log */
  int small_node_num_searched_ = 0;
  /*! \brief Rows of two sibling leaves together, or of the root, up to which SmallNodeSearch is used */
  data_size_t small_node_max_rows_ = 0;
  /*! \brief Node of the leaves' parent in small_node_search_, -1 at the root or if the parent does not matter */
  int small_node_parent_ = -1;
  std::unique_ptr<TrainingShareStates> share_state_;
  std::unique_ptr<CostEfficientGradientBoosting> cegb_;
  ObliviousCEGBState oblivious_cegb_;
  std::unique_ptr<GradientDiscretizer> gradient_discretizer_;
  uint64_t missing_policy_tree_counter_ = 0;

  // Honest trees state (Athey & Imbens 2016; TF-DF)
  const data_size_t* honest_orig_used_indices_ = nullptr;
  data_size_t honest_orig_num_used_ = 0;
  std::vector<data_size_t> honest_struct_indices_;
  std::vector<data_size_t> honest_est_indices_;
  std::vector<int> honest_est_leaf_ids_;
  uint64_t honest_tree_counter_ = 0;
  mutable bool honest_est_active_ = false;
  std::vector<int> next_tree_feature_sample_;
  bool has_next_tree_feature_sample_ = false;
  uint64_t vec_sketch_iter_ = 0;
  /*! \brief Histogram builder of tree_mode=vector_leaf; keeps its buffers from tree to tree */
  std::unique_ptr<vector_leaf_cpu::VectorHistogramBuilder> vec_hist_builder_;
  /*! \brief vector leaves: trees grown so far, the root of the per-node keys (feature_fraction_bynode, extra_trees) */
  uint64_t vec_tree_count_ = 0;

  std::unique_ptr<CpuGradientDiscretizer> cpu_quantizer_;
  std::vector<uint8_t> quant_row_mult_;
  std::vector<score_t> cpu_quant_gradients_;
  std::vector<score_t> cpu_quant_hessians_;
  int next_quant_ef_slot_ = -1;
  double quant_hessian_ridge_ = 0.0;
  double cpu_scalar_quant_hess_scale_ = 0.0;
  /*! \brief see TreeLearner::QuantHessianRidgeActive; set by the CPU and CUDA learners for each tree */
  bool quant_hessian_ridge_active_ = false;
  /*! \brief see TreeLearner::SetQuantHessianRidgeOff */
  bool quant_hessian_ridge_off_ = false;

  struct SerialDrawState : DrawState {
    explicit SerialDrawState(const ColSampler& sampler) : col_sampler(sampler) {}
    ColSampler col_sampler;
    std::unique_ptr<CpuGradientDiscretizer> quantizer;
    std::vector<Random> extra_tree_rands;
    std::vector<int> next_feature_sample;
    bool has_next_feature_sample = false;
    bool has_cegb = false;
    std::vector<bool> cegb_used_in_split;
    std::vector<uint32_t> cegb_used_in_data;
    ObliviousCEGBState oblivious_cegb;
    uint64_t missing_policy_tree_counter = 0;
    uint64_t honest_tree_counter = 0;
    uint64_t oblivious_tree_counter = 0;
    uint64_t sparse_oblique_tree_counter = 0;
    uint64_t vec_sketch_iter = 0;
  };
  void FillDrawState(SerialDrawState* state) const;

  /*! \brief Error-feedback slots the vector leaves need: one per histogram plane */
  int NumQuantizerSlots(const vector_leaf_cpu::VectorLeafPlan& plan) const;
  void ConfigureCpuQuantizer(bool is_constant_hessian, bool preserve_state = false,
                             bool rescan_labels = true, bool refresh_subcomponents = true);
  bool SyncRareBinaryStepLimitConfig(bool rare_override_active, bool refresh_subcomponents,
                                     const Config* prev_config_override = nullptr);
  virtual void OnRareBinaryStepLimitConfigChanged(const Config* old_config);
  double ComputeCpuQuantHessianRidge(bool is_bagged, bool hessians_exact);
  /*! \brief per level of the last symmetric tree: the L2 term its split added to lambda_l2 (cat_l2 or 0) */
  std::vector<double> oblivious_level_cat_l2_;
  void RenewQuantizedLeafOutputsCPU(Tree* tree, const score_t* orig_gradients,
                                    const score_t* orig_hessians) const;
  Tree* TrainVectorLeaf(const score_t* gradients, const score_t* hessians);
};

inline data_size_t SerialTreeLearner::GetGlobalDataCountInLeaf(int leaf_idx) const {
  if (leaf_idx >= 0) {
    return data_partition_->leaf_count(leaf_idx);
  } else {
    return 0;
  }
}

}  // namespace Falcata
#endif   // FALCATA_SRC_TREELEARNER_SERIAL_TREE_LEARNER_H_
