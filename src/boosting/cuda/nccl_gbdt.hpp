/*!
 * Copyright (c) 2023-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2023-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#ifndef FALCATA_SRC_BOOSTING_CUDA_NCCL_GBDT_HPP_
#define FALCATA_SRC_BOOSTING_CUDA_NCCL_GBDT_HPP_

#ifdef USE_CUDA

#include <pthread.h>

#include <Falcata/objective_function.h>
#include <Falcata/network.h>

#include <memory>
#include <vector>

#include <Falcata/cuda/cuda_nccl_topology.hpp>

#include "cuda_score_updater.hpp"
#include "nccl_gbdt_component.hpp"
#include "../../treelearner/cuda/cuda_feature_parallel.hpp"

#include "../gbdt.h"

namespace Falcata {

template <typename GBDT_T>
class NCCLGBDT: public GBDT_T {
 public:
  NCCLGBDT();

  ~NCCLGBDT();

  void Init(const Config* gbdt_config, const Dataset* train_data,
            const ObjectiveFunction* objective_function,
            const std::vector<const Metric*>& training_metrics) override;

 protected:
  bool DeferTreeLearnerInit() const override { return true; }

 public:
  void Boosting() override;

  void RefitTree(const int* tree_leaf_prediction, const size_t nrow, const size_t ncol) override;

  void RefitTreeShared(RefitLeaves* leaves) override {
    Boosting::RefitTreeShared(leaves);  // through RefitTree, which shards the rows over the GPUs
  }

  bool TrainOneIter(const score_t* gradients, const score_t* hessians) override;

  const double* GetTrainingScore(int64_t* out_len) override;

  void GetPredictAt(int data_idx, double* out_result, int64_t* out_len) override;

  void ResetTrainingData(const Dataset* train_data, const ObjectiveFunction* objective_function,
                         const std::vector<const Metric*>& training_metrics) override;

  void ResetConfig(const Config* gbdt_config) override;

  void SetRowMult(const uint8_t* row_mult, data_size_t num_data) override;

  void SetFeatureViews(const std::vector<const Dataset*>& views) override;

  void SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask) override;

  void RollbackOneIter() override;

  void RollbackToIteration(int target_iteration) override;

  void ShuffleModels(int start_iter, int end_iter) override;

  void MergeFrom(const Falcata::Boosting* other) override {
    GBDT_T::MergeFrom(other);
  }

 private:
  struct BoostingThreadData {
    int gpu_index;
    ObjectiveFunction* gpu_objective_function;
    score_t* gradients;
    score_t* hessians;
    const double* score;

    BoostingThreadData() {
      gpu_index = 0;
      gpu_objective_function = nullptr;
    }
  };

  struct TrainTreeLearnerThreadData {
    int gpu_index;
    TreeLearner* gpu_tree_learner;
    const score_t* gradients;
    const score_t* hessians;
    bool is_first_time;
    int class_id;
    data_size_t num_data_in_gpu;
    std::unique_ptr<Tree> tree;

    TrainTreeLearnerThreadData() {
      gpu_index = 0;
      gpu_tree_learner = nullptr;
      gradients = nullptr;
      hessians = nullptr;
      is_first_time = false;
      class_id = 0;
      num_data_in_gpu = 0;
      tree.reset(nullptr);
    }
  };

  struct UpdateScoreThreadData {
    int gpu_index;
    ScoreUpdater* gpu_score_updater;
    TreeLearner* gpu_tree_learner;
    Tree* tree;
    int cur_tree_id;

    UpdateScoreThreadData() {
      gpu_index = 0;
      gpu_score_updater = nullptr;
      gpu_tree_learner = nullptr;
      tree = nullptr;
      cur_tree_id = 0;
    }
  };

  struct ScopedNCCLFeatureViewGuard {
    NCCLGBDT<GBDT_T>* owner = nullptr;
    const Dataset* orig_train_data = nullptr;
    size_t view_idx = 0;
    bool active = false;
    ScopedNCCLFeatureViewGuard(NCCLGBDT<GBDT_T>* gbdt, int iter);
    ~ScopedNCCLFeatureViewGuard();
    ScopedNCCLFeatureViewGuard(const ScopedNCCLFeatureViewGuard&) = delete;
    ScopedNCCLFeatureViewGuard& operator=(const ScopedNCCLFeatureViewGuard&) = delete;
  };

  void InitNCCLComponents(const Config* gbdt_config, const Dataset* train_data);

  void GatherTrainingScoreToHost() const;

  void RescoreModelsToRanksAndValid(const std::vector<double>* tree_weights = nullptr,
                                    bool update_valid = true,
                                    bool divide_by_iter = false);

  /*! \brief Rescore surviving models directly on each rank's GPU and master validation GPUs (no global host score buffer). */
  void RescoreModelsOnDevices(bool update_valid = true, bool divide_by_iter = false);

  /*! \brief Rebuild Nesterov lookahead G and f_prev directly on each rank's GPU and master validation GPUs. */
  void RescoreNesterovLookaheadOnDevices();

  void InitNCCLFeatureNeutralizers();

  void InitNCCLNesterovBuffers();

  void SyncNCCLCEGBUsedFeaturesFromModels(bool reset_existing);
  /*! \brief negative_binomial: the Booster's objective, which has all rows, holds the dispersion and its history. The
   *  GPUs' objectives take them before every gradient pass, and it takes back the dispersion they refined over all
   *  GPUs' rows; the metrics and the saved model read it there */
  void PushDispersionToRanks();
  void PullStagedDispersion();
  /*! \brief commit, discard, roll back or reset the round on the Booster's objective */
  void UpdateBoosterDispersion(void (ObjectiveFunction::*hook)() const, int times = 1);
  /*! \brief the end of a round on every GPU's objective and the Booster's: its trees stay in the model, or not */
  void FinishObjectiveRound(bool kept);

  int FindFeatureViewIndex(const Dataset* ds) const;

  void ScaleExistingModel(double factor) override;

  void ShrinkAndAddDroppedDART(double scale, bool add_to_train);
  void ApplyInitBiasToDroppedDART(double sign);
  static void RenewNCCLRefitTreeOutputs(NCCLGBDTComponent* thread_data, const Tree* old_tree, Tree* new_tree,
                                        int tree_id, double d_decay, const double* score_ptr,
                                        bool use_rf_scalar_residual, double rf_residual_base,
                                        bool allow_single_leaf, const uint8_t* host_row_mult = nullptr,
                                        const uint8_t* cuda_row_mult = nullptr);

  void OnPostResetConfig(int old_drop_seed);

  void CheckCustomQuantizedHessians(const score_t* hessians) const;

  data_size_t ApplyNCCLBagging(int iter);

  static void BoostingThread(NCCLGBDTComponent* thread_data);

  static void BoostingLookaheadThread(NCCLGBDTComponent* thread_data);

  static void TrainTreeLearnerThread(NCCLGBDTComponent* thread_data, const int class_id, const bool is_first_tree);

  void SetRidgeFreeNCCL(bool ridge_free);

  void TrainTreeRidgeFallbackNCCL(int cur_tree_id, bool is_first_tree);

  static void UpdateScoreThread(NCCLGBDTComponent* thread_data, const int cur_tree_id,
                                const double shrinkage_rate, const bool pgbm_leaf_variance);

  double BoostFromAverage(int class_id, bool update_scorer) override;

  void UpdateScore(const std::vector<std::unique_ptr<Tree>>& tree, const int cur_tree_id);

  void UpdateScore(const Tree* /*tree*/, const int /*cur_tree_id*/) {
    Log::Fatal("UpdateScore is not supported for NCCLGBDT.");
  }

  std::vector<double> EvalOneMetric(const Metric* metric, const double* score, const data_size_t num_data) const override;


  int num_threads_;
  std::unique_ptr<NCCLTopology> nccl_topology_;

  /*! \brief feature-parallel mode (tree_learner=feature): full rows per
   *  rank, feature stripes, host-side per-level winner merge */
  bool feature_parallel_ = false;
  bool nccl_bagging_active_ = false;
  bool nccl_need_rebag_ = false;
  bool nccl_has_row_mult_ = false;
  data_size_t nccl_global_bag_cnt_ = 0;
  int nccl_grad_batch_remaining_ = 0;
  std::unique_ptr<FeatureParallelMergeState> fp_merge_state_;

  std::vector<int> nccl_gpu_rank_;
  std::vector<ncclComm_t> nccl_communicators_;

  std::vector<std::unique_ptr<NCCLGBDTComponent>> nccl_gbdt_components_;
  std::unique_ptr<FeatureNeutralizer> global_feature_neutralizer_;

  /*! \brief the per-GPU training scores gathered by EvalOneMetric. Within one metric pass
   *  (GBDT::MetricScoreTransferScope) every training metric reads the same scores, so they are gathered once per
   *  pass, and copied back to the device at most once for the CUDA metrics. */
  mutable std::vector<double> gathered_train_score_;
  mutable bool gathered_train_score_on_device_ = false;
};

template <>
const double* NCCLGBDT<DART>::GetTrainingScore(int64_t* out_len);

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_BOOSTING_CUDA_NCCL_GBDT_HPP_
