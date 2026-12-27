/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_MULTICLASS_TRAINER_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_MULTICLASS_TRAINER_HPP_

#ifdef USE_CUDA

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/objective_function.h>
#include <Falcata/tree.h>
#include <Falcata/tree_learner.h>

#include <deque>
#include <memory>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>

#include "cuda_single_gpu_tree_learner.hpp"

namespace Falcata {

class ScoreUpdater;

/*!
 * \brief cuda_plan key multiclass_concurrent: single-host-thread multi-stream concurrent multiclass &
 *        multi-target GBDT execution (Tier 1 per-round concurrent waves + Tier 2 decoupled multi-round
 *        target streaming for independent multi-target objectives such as multi_regression & multi_label).
 *
 * Slot 0 is the booster's own CUDASingleGPUTreeLearner; slots 1..S-1 are additional learners sharing immutable
 * CUDARowData and using private CUDAColumnData::InitViewOf views, each bound to its own non-blocking execution
 * and tree CUDA streams while keeping device_tree / device_level_graph / async selective enabled.
 *
 * All per-tree retained leaf values sub-allocate from each slot's chunked CUDATreeLeafArena (zero hot-loop
 * cudaMalloc calls). OOB bagging rows and validation sets score concurrently on each slot's stream using
 * private ScoreNodeStaging buffers.
 */
class CUDAMulticlassTrainer {
 public:
  static constexpr int kMaxConcurrentStreams = 16;

  CUDAMulticlassTrainer(const Config* config, const Dataset* train_data, bool is_constant_hessian,
                        bool boosting_on_gpu, TreeLearner* main_learner);
  ~CUDAMulticlassTrainer();

  static bool Supports(TreeLearner* learner);

  /*! \brief Create up to min(wanted, kMaxConcurrentStreams) slots within VRAM reserve. Returns num_slots(). */
  int EnsureSlots(int wanted, size_t extra_per_slot_bytes = 0);

  /*! \brief Pre-size slots and per-slot decoupled gradient/hessian buffers before any score mutation,
   *  accounting for grad/hess VRAM in the slot budget. Returns usable decoupled slot count (0 on OOM). */
  int PrepareDecoupledSlots(int num_classes);

  int num_slots() const { return static_cast<int>(slots_.size()); }

  /*! \brief Propagate config changes from GBDT::ResetConfig to secondary slots 1..S-1. */
  void ResetConfig(const Config* config);

  /*! \brief Propagate feature mask changes from GBDT::SetAllowedFeatures to secondary slots 1..S-1. */
  void SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask);

  /*! \brief Tier 1: Train all active classes for one multiclass/multi-target GBDT iteration concurrently across
   *  slots' non-blocking streams, score in-bag + OOB rows + validation sets on each slot's stream, apply bias
   *  on stream (after validation scoring), and order stream 0 behind all score updates via cudaStreamWaitEvent. */
  void TrainRound(const score_t* gradients, const score_t* hessians,
                  const std::vector<bool>& class_need_train, bool is_first_iter,
                  double shrinkage_rate, const std::vector<double>& init_scores,
                  bool apply_bias_on_stream, ScoreUpdater* train_score_updater,
                  std::vector<std::unique_ptr<Tree>>* out_trees,
                  const data_size_t* bag_indices_dev = nullptr,
                  data_size_t bag_data_cnt = 0,
                  const std::vector<std::unique_ptr<ScoreUpdater>>* valid_score_updaters = nullptr);

  /*! \brief Tier 2: Autonomous decoupled multi-round execution for independent multi-target objectives
   *  (multi_regression, multi_label) with zero global GetGradients, zero cross-target round barriers,
   *  zero hot-loop cudaMalloc, and L2-hot per-target scores/gradients across consecutive rounds.
   *  Produces bit-identical trees [r * num_classes + c] to calling TrainOneIter() num_iters times. */
  void TrainDecoupledRounds(int num_iters,
                            int num_classes,
                            const ObjectiveFunction* objective,
                            bool is_first_iter_overall,
                            double shrinkage_rate,
                            const std::vector<double>& init_scores,
                            ScoreUpdater* train_score_updater,
                            const std::vector<std::unique_ptr<ScoreUpdater>>* valid_score_updaters,
                            std::vector<std::vector<std::unique_ptr<Tree>>>* out_trees_by_iter);

 private:
  const Config* config_;
  const Dataset* train_data_;
  bool is_constant_hessian_;
  bool boosting_on_gpu_;
  std::vector<CUDASingleGPUTreeLearner*> slots_;
  std::vector<std::unique_ptr<TreeLearner>> owned_;
  std::vector<bool> slot_trained_;
  size_t slot_init_bytes_ = 0;
  size_t slot_tree_bytes_ = 0;
  bool memory_bound_ = false;
  bool diag_logged_ = false;
  cudaEvent_t grad_ready_event_ = nullptr;
  std::vector<cudaEvent_t> score_done_events_;
  std::deque<CUDAColumnData::ScoreNodeStaging> slot_score_staging_;
  // Tier 2 per-slot single-target gradient/hessian scratch (N floats each, L2-hot across rounds).
  std::deque<CUDAVector<score_t>> slot_grads_;
  std::deque<CUDAVector<score_t>> slot_hess_;
  std::vector<bool> slot_const_hess_inited_;
  int decoupled_grad_slots_ = 0;

  size_t Reserve(size_t total) const;
  int EnsureDecoupledGradBuffers(int num_slots);
};

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_MULTICLASS_TRAINER_HPP_
