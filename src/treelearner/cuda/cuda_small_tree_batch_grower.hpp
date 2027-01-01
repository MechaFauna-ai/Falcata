/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_SMALL_TREE_BATCH_GROWER_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_SMALL_TREE_BATCH_GROWER_HPP_

#ifdef USE_CUDA

#include <Falcata/config.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>
#include <Falcata/meta.h>
#include <Falcata/tree.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include <Falcata/cuda/cuda_tree.hpp>

#include "../col_sampler.hpp"

namespace Falcata {

/*!
 * \brief One-launch batched GPU grower for small-to-medium leaf-wise RF trees (issue #1313).
 *
 * Each CUDA CTA (256 threads / 8 warps) grows one entire tree from root to convergence with zero
 * per-level host synchronization:
 *  - Evaluates ONLY the node's mtry sampled features (exact ColSampler::GetByNodeKeyed on-device).
 *  - Uses warp-register bitonic sort + prefix scan for numerical nodes with <= 64 rows (8 features
 *    in parallel per CTA, zero 255-bin histograms and zero shared-memory atomics).
 *  - Uses a 5 KiB per-CTA shared-memory histogram + 256-thread parallel bin scan for nodes with
 *    > 64 rows, categorical features, or MissingType::Zero (with deterministic int64 fixed-point
 *    accumulation when enabled).
 *  - Decodes device-resident CUDAColumnData into O(num_features * num_data) uint8_t columns on GPU
 *    (~160 KiB for 800x200) and returns GPU-scorable CUDATree objects backed by a shared leaf arena.
 */
class CUDASmallTreeBatchGrower {
 public:
  static constexpr data_size_t kMaxSmallRows = 8192;
  static constexpr int kMaxSmallFeatures = 4096;
  static constexpr int kMaxSmallLeaves = 2048;
  static constexpr int kMaxBatchTrees = 256;

  struct Job {
    const data_size_t* bag = nullptr;      // device indices (nullptr => 0..num_data-1)
    data_size_t bag_cnt = 0;
    const score_t* gradients = nullptr;    // device gradients (length num_data)
    const score_t* hessians = nullptr;     // device hessians (length num_data)
    uint64_t bynode_tree_id = 0;
    int32_t cand_offset = 0;               // offset into flat candidate list
  };

  struct alignas(8) FeatMeta {
    int32_t real_feature;
    uint16_t num_bin;
    uint16_t default_bin;
    uint8_t missing_type;    // 0 = None, 1 = Zero, 2 = NaN
    uint8_t is_categorical;  // 0 = Numerical, 1 = Categorical
    uint8_t mfb_is_zero;     // 1 when BinMapper::GetMostFreqBin() == 0
    uint8_t pad[5];
    double gain_weight;
  };

  struct alignas(8) SplitCand {
    double gain;
    double left_sum_g;
    double left_sum_h;
    double right_sum_g;
    double right_sum_h;
    double left_out;
    double right_out;
    int32_t inner_feat;
    int32_t real_feat;
    int32_t left_eff_cnt;
    int32_t right_eff_cnt;
    int32_t left_phys_cnt;
    int32_t right_phys_cnt;
    uint32_t threshold;
    uint8_t default_left;
    uint8_t is_categorical;
    uint8_t valid;
    uint8_t pad;
    uint32_t cat_bits[8];
  };

  struct alignas(8) RecordedSplit {
    double left_out;
    double right_out;
    double left_sum_h;
    double right_sum_h;
    float true_gain;
    int32_t leaf_id;
    int32_t inner_feat;
    int32_t left_phys_cnt;
    int32_t right_phys_cnt;
    uint32_t threshold;
    uint8_t default_left;
    uint8_t is_categorical;
    uint8_t pad[2];
    uint32_t cat_bits[8];
  };

  CUDASmallTreeBatchGrower(const Config* config, const Dataset* train_data,
                           const ColSampler& col_sampler, int gpu_device_id);
  ~CUDASmallTreeBatchGrower();

  /*! \brief Whether this grower supports the given dataset, config, and sampler. */
  static bool CanUse(const Dataset* train_data, const Config* config,
                     const ColSampler& col_sampler);

  /*! \brief Conservative device-memory bytes required per tree in a batch. */
  static size_t EstimateBytesPerTree(data_size_t num_data, int max_leaves) {
    const size_t N = static_cast<size_t>(std::max<data_size_t>(num_data, 1));
    const size_t L = static_cast<size_t>(std::max<int>(max_leaves, 2));
    const size_t S = L - 1;
    return sizeof(Job) + 2 * N * sizeof(data_size_t) +
           L * (2 * sizeof(data_size_t) + sizeof(int32_t) + 4 * sizeof(double) +
                sizeof(uint64_t) + sizeof(SplitCand)) +
           S * sizeof(RecordedSplit) + sizeof(int32_t) + sizeof(double);
  }

  /*! \brief Update config-dependent metadata (gain weights, leaf limits). */
  void ResetConfig(const Config* config, const ColSampler& col_sampler);

  /*! \brief Release per-batch device scratch buffers (used on OOM recovery). */
  void ReleaseBatchScratch();

  /*!
   * \brief Grow a batch of trees in a single GPU launch and materialize GPU-scorable CUDATree objects.
   * \param jobs Per-tree inputs (length B >= 1).
   * \param flat_candidates Concatenated per-tree candidate inner feature indices; each job reads
   *        sample_shape.num_candidates ints starting at job.cand_offset.
   * \param sample_shape ColSampler::GetByNodeKeyedShape metadata shared across the batch.
   * \param trees Output vector resized to B.
   */
  struct BreimanSpec {
    bool enabled = false;
    const label_t* d_labels = nullptr;
    const label_t* d_weights = nullptr;
    double safe_prior = 0.5;
    double safe_alpha = 1.0;
    double inv_sig = 1.0;
    double label_w_neg = 1.0;
    double label_w_pos = 1.0;
  };

  void TrainBatch(const std::vector<Job>& jobs,
                  const std::vector<int32_t>& flat_candidates,
                  const ColSampler::KeyedNodeSample& sample_shape,
                  std::vector<std::unique_ptr<Tree>>* trees,
                  const BreimanSpec& breiman);

  void TrainBatch(const std::vector<Job>& jobs,
                  const std::vector<int32_t>& flat_candidates,
                  const ColSampler::KeyedNodeSample& sample_shape,
                  std::vector<std::unique_ptr<Tree>>* trees) {
    TrainBatch(jobs, flat_candidates, sample_shape, trees, BreimanSpec{});
  }

 private:
  void InitColumns(const Dataset* train_data, const ColSampler& col_sampler);
  void UpdateFeatureMeta(const ColSampler& col_sampler);
  void EnsureBatchCapacity(int batch_size, int max_leaves);

  const Config* config_;
  const Dataset* train_data_;
  int gpu_device_id_ = 0;
  data_size_t num_data_ = 0;
  int num_features_ = 0;

  // Immutable column store [num_features_ * num_data_] (feature-major decoded uint8 bins).
  CUDAVector<uint8_t> d_cols_;
  std::vector<FeatMeta> h_feat_meta_;
  CUDAVector<FeatMeta> d_feat_meta_;

  // Reusable per-batch device buffers.
  int cap_batch_ = 0;
  int cap_leaves_ = 0;
  CUDAVector<Job> d_jobs_;
  CUDAVector<int32_t> d_cands_;
  CUDAVector<data_size_t> d_rows_;
  CUDAVector<data_size_t> d_rows_tmp_;
  CUDAVector<data_size_t> d_leaf_start_;
  CUDAVector<data_size_t> d_leaf_cnt_;
  CUDAVector<int32_t> d_leaf_depth_;
  CUDAVector<double> d_leaf_sum_g_;
  CUDAVector<double> d_leaf_sum_h_;
  CUDAVector<double> d_leaf_out_;
  CUDAVector<uint64_t> d_leaf_key_;
  CUDAVector<double> d_leaf_best_gain_;
  CUDAVector<SplitCand> d_leaf_best_;
  CUDAVector<RecordedSplit> d_out_splits_;
  CUDAVector<int32_t> d_out_num_splits_;
  CUDAVector<double> d_out_root_val_;
  bool has_categorical_ = false;

  // Shared refcounted device leaf arena for finalized CUDATree objects (1 upload per batch).
  CUDATreeLeafArena leaf_arena_;

  // Reusable host readback & leaf-upload staging buffers.
  std::vector<int32_t> h_out_num_splits_;
  std::vector<double> h_out_root_val_;
  std::vector<RecordedSplit> h_out_splits_;
  std::vector<double> h_out_breiman_leaves_;
  std::vector<double> h_leaf_pack_;
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_SMALL_TREE_BATCH_GROWER_HPP_
