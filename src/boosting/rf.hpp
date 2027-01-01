/*!
 * Copyright (c) 2017-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2017-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_RF_HPP_
#define FALCATA_SRC_BOOSTING_RF_HPP_

#include <Falcata/boosting.h>
#include <Falcata/falcata_plan.h>
#include <Falcata/metric.h>
#include <Falcata/network.h>

#include <algorithm>
#include <string>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <memory>
#include <utility>
#include <vector>

#include "gbdt.h"
#include "score_updater.hpp"
#ifdef USE_CUDA
#include "../treelearner/cuda/cuda_forest_trainer.hpp"
#endif  // USE_CUDA
#ifdef USE_METAL
#include "../treelearner/metal/metal_tree_learner.hpp"
#endif  // USE_METAL

namespace Falcata {
/*!
* \brief Random Forest implementation
*/
class RF : public GBDT {
 public:
  RF() : GBDT() {
    average_output_ = true;
  }

  ~RF() {}

  static void CheckBreimanConfig(const Config& config) {
    if (!config.rf_breiman_leaves) {
      return;
    }
    if (config.honest) {
      Log::Fatal("rf_breiman_leaves=true is not supported with honest=true.");
    }
    if (config.linear_tree) {
      Log::Fatal("rf_breiman_leaves=true is not supported with linear_tree=true.");
    }
    for (const int8_t mc : config.monotone_constraints) {
      if (mc != 0) {
        Log::Fatal("rf_breiman_leaves=true is not supported with monotone_constraints.");
      }
    }
  }

  void Init(const Config* config, const Dataset* train_data, const ObjectiveFunction* objective_function,
    const std::vector<const Metric*>& training_metrics) override {
    CheckSamplingConfig(*config, train_data->num_features());
    CheckBreimanConfig(*config);
    GBDT::Init(config, train_data, objective_function, training_metrics);

    if (num_init_iteration_ > 0) {
      for (int cur_tree_id = 0; average_output_ && cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        MultiplyScore(cur_tree_id, 1.0f / num_init_iteration_);
      }
    } else if (train_data->metadata().init_score() != nullptr) {
      Log::Fatal("boosting=rf does not support init_score: a random forest averages its trees, so a "
                 "per-row starting score cannot be carried into the average. Train without init_score, "
                 "or use boosting=gbdt. (The Python and R packages pass an init_model to a new Dataset as its "
                 "init_score, so continuing an RF model that way is refused too; the CLI's input_model works.)");
    }
    CHECK_EQ(NumOutputPerIteration(), num_class_);
    // not shrinkage rate for the RF
    shrinkage_rate_ = 1.0f;
    // only boosting one time
    Boosting();
    if (data_sample_strategy_->is_use_subset() && data_sample_strategy_->bag_data_cnt() < num_data_) {
      tmp_grad_.resize(num_data_);
      tmp_hess_.resize(num_data_);
    }
  }

  /*! \brief A random forest needs a source of randomness: rows, features or thresholds must differ between trees */
  // num_features: of the training data, 0 when there is none yet
  static void CheckSamplingConfig(const Config& config, int num_features) {
    if (config.data_sample_strategy == std::string("bagging")) {
      const bool has_balanced_bagging =
          (config.pos_bagging_fraction < 1.0 && config.pos_bagging_fraction > 0.0) ||
          (config.neg_bagging_fraction < 1.0 && config.neg_bagging_fraction > 0.0);
      const bool row_bagging = config.bagging_freq > 0 &&
          ((config.bagging_fraction < 1.0f && config.bagging_fraction > 0.0f) || has_balanced_bagging);
      const bool feature_bagging = config.feature_fraction < 1.0f && config.feature_fraction > 0.0f;
      // rounded as ColSampler rounds it: 0.9 of 3 features is all of them
      const bool node_sampling = config.feature_fraction_bynode < 1.0 &&
          (num_features <= 0 ||
           std::max(1, Common::RoundInt(num_features * config.feature_fraction_bynode)) < num_features);
      if (!row_bagging && !feature_bagging && !node_sampling && !config.extra_trees) {
        Log::Fatal("boosting=rf needs each tree to see a sample: set bagging_freq > 0 with 0 < bagging_fraction < 1, "
                   "or 0 < feature_fraction < 1, or feature_fraction_bynode < 1, or extra_trees=true "
                   "(got bagging_freq=%d, bagging_fraction=%g, feature_fraction=%g)",
                   config.bagging_freq, config.bagging_fraction, config.feature_fraction);
      }
    } else if (config.data_sample_strategy != std::string("goss")) {
      Log::Fatal("boosting=rf does not support data_sample_strategy=%s", config.data_sample_strategy.c_str());
    }
  }

  void ResetConfig(const Config* config) override {
    CheckNoFailedReset();
    config->CheckMultiGPUBoostingSupport();
    if (train_data_ != nullptr && config_ != nullptr &&
        config->device_type == std::string("cuda") &&
        config->num_gpu > 1 &&
        (config_->device_type != std::string("cuda") || config_->num_gpu <= 1)) {
      Log::Fatal("Cannot change num_gpu from %d to %d via ResetConfig; create a new Booster with num_gpu=%d.",
                 config_->num_gpu, config->num_gpu, config->num_gpu);
    }
    CheckSamplingConfig(*config, this->train_data_ != nullptr ? this->train_data_->num_features() : 0);
    CheckBreimanConfig(*config);
    // the rounds grown ahead were grown under the old config: dropped (and the slots take the new one below)
    ResetForest(true);
    #ifdef USE_METAL
    // Release Metal worker slots before GBDT::ResetConfig frees the old config_ so no slot
    // retains a dangling Config* (slot 0 is tree_learner_, which keeps error-feedback residuals).
    metal_forest_trainer_.reset();
    #endif  // USE_METAL
    GBDT::ResetConfig(config);
    // not shrinkage rate for the RF
    shrinkage_rate_ = 1.0f;
    breiman_stats_cached_ = false;
    if (has_boosting_state_ && config_->boost_from_average != last_boosting_boost_from_average_ &&
        objective_function_ != nullptr) {
      Boosting();
    }
  }

  void SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask) override {
    CheckNoFailedReset();
    // Rewind/drop any speculatively grown forest rounds before installing the new mask.
    ResetForest(true);
    GBDT::SetAllowedFeatures(allowed_raw_mask);
    #ifdef USE_CUDA
    if (forest_trainer_ != nullptr) {
      forest_trainer_->SetAllowedFeatures(allowed_raw_mask);
    }
    #endif  // USE_CUDA
    #ifdef USE_METAL
    if (metal_forest_trainer_ != nullptr) {
      metal_forest_trainer_->SetAllowedFeatures(allowed_raw_mask);
    }
    #endif  // USE_METAL
  }

  void SetRowMult(const uint8_t* row_mult, data_size_t num_data) override {
    CheckNoFailedReset();
    if (!models_.empty()) {
      Log::Fatal("Cannot change row_mult on boosting=rf after trees have already been trained");
    }
    GBDT::SetRowMult(row_mult, num_data);
    InvalidateConstClassCache();
    ResetForest(true);
    Boosting();
  }

  void SetFeatureViews(const std::vector<const Dataset*>& views) override {
    CheckNoFailedReset();
    FlushDeferredTrainTrees();
    ResetForest(true);
    GBDT::SetFeatureViews(views);
  }

  void ResetTrainingData(const Dataset* train_data, const ObjectiveFunction* objective_function,
    const std::vector<const Metric*>& training_metrics) override {
    const bool train_data_changed = (train_data != train_data_);
    // the same data stays allowed: Booster::ResetConfig puts the previous objective and metrics back this way
    if (train_data_changed) {
      CheckNoFailedReset();
    }
    CheckResetObjectiveFitsTrees(objective_function);
    if (objective_function == nullptr) {
      Log::Fatal("RF mode do not support custom objective function, please use built-in objectives.");
    }
    const bool objective_changed = (objective_function != objective_function_);
    const bool fields_changed =
        (train_data != nullptr && train_data->field_version() != last_boosting_field_version_);
    const Config* active_config = ActiveResetConfig();
    const bool boost_from_avg_changed =
        (!has_boosting_state_ || (active_config != nullptr &&
                                  active_config->boost_from_average != last_boosting_boost_from_average_));
    const bool need_reboost =
        train_data_changed || objective_changed || fields_changed || boost_from_avg_changed;
    SyncTrainScore();
    if (need_reboost) {
      ResetForest();
      InvalidateConstClassCache();
    }
    GBDT::ResetTrainingData(train_data, objective_function, training_metrics);
    if (train_data_changed && average_output_ && iter_ + num_init_iteration_ > 0) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        ScaleTreeScore(train_score_updater_.get(), cur_tree_id, 1.0f / (iter_ + num_init_iteration_));
      }
    }
    CHECK_EQ(NumOutputPerIteration(), num_class_);
    if (need_reboost) {
      // only boosting one time
      Boosting();
    }
    if (data_sample_strategy_->is_use_subset() && data_sample_strategy_->bag_data_cnt() < num_data_) {
      tmp_grad_.resize(num_data_);
      tmp_hess_.resize(num_data_);
    }
  }

  void Boosting() override {
    if (objective_function_ == nullptr) {
      Log::Fatal("RF mode do not support custom objective function, please use built-in objectives.");
    }
    InvalidateRFConstClassCache();
    SyncObjectiveRowMult();
    const Config* active_config = ActiveResetConfig();
    const int num_outputs = NumOutputPerIteration();
    init_scores_.resize(num_outputs, 0.0);
    for (int cur_tree_id = 0; cur_tree_id < num_outputs; ++cur_tree_id) {
      init_scores_[cur_tree_id] = RFInitScore(cur_tree_id);
    }
    has_boosting_state_ = true;
    last_boosting_boost_from_average_ = (active_config != nullptr) ? active_config->boost_from_average : false;
    last_boosting_field_version_ = (train_data_ != nullptr) ? train_data_->field_version() : 0;
    size_t total_size = static_cast<size_t>(num_data_) * num_outputs;
    objective_function_->SetActiveTargets({});  // a gbdt that used the objective before may have stopped targets
    // Gradients are rewritten in place into the same buffers: invalidate per-pointer gradient caches (e.g., CUDA
    // forest_count_hist) on the main learner and every feature-view learner without discarding unrelated label caches.
    if (tree_learner_ != nullptr) {
      tree_learner_->InvalidateGradientCaches();
    }
    for (auto& view_learner : feature_view_learners_) {
      if (view_learner != nullptr) {
        view_learner->InvalidateGradientCaches();
      }
    }
    #ifdef USE_CUDA
    // cuda_plan key rf_device_objective: the objective's kernel computes the gradients into device memory, where
    // they stay for every tree; the init score column is kept on the device only for the objectives that renew leaf
    // outputs (their residual base, see TrainOneIter). The columns are filled on the device, one constant per class
    // (no host column, no upload; the same doubles)
    cuda_init_score_.Clear();
    if (boosting_on_gpu_) {
      CUDAVector<double> gradient_scores;
      CUDAVector<double>& cuda_scores = objective_function_->IsRenewTreeOutput() ? cuda_init_score_ : gradient_scores;
      cuda_scores.Resize(total_size);
      for (int j = 0; j < num_outputs; ++j) {
        LaunchFillDoubleKernel(cuda_scores.RawData() + static_cast<size_t>(j) * num_data_, init_scores_[j],
                               static_cast<size_t>(num_data_));
      }
      SynchronizeCUDADevice(__FILE__, __LINE__);  // as the synchronous upload did: the columns before any stream reads
      if (data_sample_strategy_ != nullptr && data_sample_strategy_->RowMultHasGt1()) {
        objective_function_->InvalidateConstHessCache();
      }
      objective_function_->GetGradients(cuda_scores.RawData(), gradients_pointer_, hessians_pointer_);
      ApplyRowMultToGradients(gradients_pointer_, hessians_pointer_, /*current_bag=*/false);
      SynchronizeCUDADevice(__FILE__, __LINE__);
      return;
    }
    #endif  // USE_CUDA
    // kept for the vector-leaf trees of the objectives that renew leaf outputs, as their residual base
    std::vector<double> gradient_scores;
    std::vector<double>& tmp_scores =
        vector_leaf_mode_ && objective_function_->IsRenewTreeOutput() ? host_init_score_ : gradient_scores;
    tmp_scores.assign(total_size, 0.0f);
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int j = 0; j < num_outputs; ++j) {
      size_t offset = static_cast<size_t>(j)* num_data_;
      for (data_size_t i = 0; i < num_data_; ++i) {
        tmp_scores[offset + i] = init_scores_[j];
      }
    }
    score_t* grad_ptr = (gradients_pointer_ != nullptr) ? gradients_pointer_ : gradients_.data();
    score_t* hess_ptr = (hessians_pointer_ != nullptr) ? hessians_pointer_ : hessians_.data();
    objective_function_->
      GetGradients(tmp_scores.data(), grad_ptr, hess_ptr);
    ApplyRowMultToGradients(grad_ptr, hess_ptr, /*current_bag=*/false);
  }

  bool TrainOneIter(const score_t* gradients, const score_t* hessians) override {
    CHECK_EQ(gradients, nullptr);
    CHECK_EQ(hessians, nullptr);
    CheckCanAddTrees();
    CheckNoFailedReset();
    last_tree_ridge_active_ = false;
    #ifdef USE_CUDA
    // the forest slots' learners keep the ridge and their own rounding residuals: once a model had to leave them
    // (TrainOneIterForest) or is growing without the ridge, it stays sequential
    if (!QuantRidgeOff() && !(forest_left_ && !models_.empty()) && (!forest_rounds_.empty() || ForestGrowthUsable())) {
      if (tree_learner_ != nullptr) {
        SetRidgeFree(false);
      }
      if (TrainOneIterForest()) {
        if (NumOutputPerIteration() > 1 && config_->ResolvedQuantMode() == QuantMode::kFixedPoint &&
            !no_split_ridge_warned_ && last_tree_ridge_active_ && !ModelHasSplit()) {
          no_split_ridge_warned_ = true;
          WarnNoSplitRidge();
        }
        return false;
      }
    }
    #endif  // USE_CUDA
    #ifdef USE_METAL
    if (!metal_forest_rounds_.empty() || MetalForestGrowthUsable()) {
      if (TrainOneIterMetalForest()) {
        return false;
      }
    }
    #endif  // USE_METAL
    if (num_tree_per_iteration_ != NumOutputPerIteration()) {
      return TrainOneIterVector();
    }
    ScopedFeatureViewGuard feature_view_guard(this, iter_);
    // bagging logic
    data_sample_strategy_->Bagging(
        iter_, tree_learner_.get(),
        gradients_pointer_ != nullptr ? gradients_pointer_ : gradients_.data(),
        hessians_pointer_ != nullptr ? hessians_pointer_ : hessians_.data());
    SyncBaggingToActiveFeatureView();
    const bool is_use_subset = data_sample_strategy_->is_use_subset();
    const data_size_t bag_data_cnt = data_sample_strategy_->bag_data_cnt();
    const std::vector<data_size_t, Common::AlignmentAllocator<data_size_t, kAlignedSize>>& bag_data_indices = data_sample_strategy_->bag_data_indices();

    // GOSSStrategy->Bagging may modify value of bag_data_cnt_
    if (is_use_subset && bag_data_cnt < num_data_) {
      tmp_grad_.resize(num_data_);
      tmp_hess_.resize(num_data_);
    }

    CHECK_EQ(gradients, nullptr);
    CHECK_EQ(hessians, nullptr);

    // the device buffers under the device objective (rf_device_objective), else gradients_ and hessians_
    gradients = gradients_pointer_;
    hessians = hessians_pointer_;
    // Distributed learners exchange histograms inside Train: every machine must make the same
    // grow-or-skip decision, so an empty bag counts only when it is empty on all of them.
    const data_size_t global_bag_data_cnt =
        Network::num_machines() > 1 ? Network::GlobalSyncUpBySum(bag_data_cnt) : bag_data_cnt;
    for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
      std::unique_ptr<Tree> new_tree;
      size_t offset = static_cast<size_t>(cur_tree_id)* num_data_;
      // whether the tree learner grows this tree (and so partitioned the bag for renewing it)
      bool grown = false;
      if (class_need_train_[cur_tree_id]) {
        auto grad = gradients + offset;
        auto hess = hessians + offset;

        if (is_use_subset && bag_data_cnt < num_data_ && !boosting_on_gpu_) {
          for (int i = 0; i < bag_data_cnt; ++i) {
            tmp_grad_[i] = grad[bag_data_indices[i]];
            tmp_hess_[i] = hess[bag_data_indices[i]];
          }
          grad = tmp_grad_.data();
          hess = tmp_hess_.data();
        }

        // Nothing to grow when the bag drew no rows (bagging draws each row independently, so a
        // small dataset can get an empty bag: a grown root would be 0/0 = NaN) or when the
        // dataset has no usable feature (the learner has no histograms; GBDT has the same
        // guard). The tree then keeps output 0 and carries the class bias alone.
        grown = global_bag_data_cnt > 0 && train_data_->num_features() > 0;
        if (grown) {
          if (static_cast<size_t>(cur_tree_id) < next_iter_shared_feature_samples_.size() &&
              !next_iter_shared_feature_samples_[static_cast<size_t>(cur_tree_id)].empty()) {
            tree_learner_->SetNextTreeFeatureSample(
                next_iter_shared_feature_samples_[static_cast<size_t>(cur_tree_id)]);
          }
          tree_learner_->SetNextQuantEfSlot(cur_tree_id);
          new_tree.reset(TrainTreeRidgeFallback(grad, hess, false));
          if (new_tree->num_leaves() == 1 && !std::isfinite(new_tree->LeafOutput(0))) {
            // a root that could not split and has no hessian mass (e.g. every in-bag weight
            // 0): its Newton step is 0/0, so it takes no step and carries the class bias alone
            new_tree->SetLeafOutput(0, 0.0);
          }
        }
      }
      if (!new_tree) {
        new_tree.reset(new Tree(2, false, false));
      }

      if (class_need_train_[cur_tree_id]) {
        // A grown tree, including one that found no split: a 1-leaf tree is still a member of
        // the forest (its root output, renewed, plus the class bias, like any other tree).
        double pred = init_scores_[cur_tree_id];
        auto residual_getter = [pred](const label_t* label, int i) {return static_cast<double>(label[i]) - pred; };
        // the residual base is the init score (residual_getter on the host; on the device, the objective's kernel
        // reads it from the score column it is handed: the init score column, not the train score)
        const double* renew_score = train_score_updater_->score();
        #ifdef USE_CUDA
        if (boosting_on_gpu_ && objective_function_->IsRenewTreeOutput()) {
          CHECK_GE(cuda_init_score_.Size(), offset + static_cast<size_t>(num_data_));
          renew_score = cuda_init_score_.RawData() + offset;
        }
        #endif  // USE_CUDA
        const bool use_breiman = IsBreimanBinaryRF();
        if (use_breiman) {
          ApplyBreimanBinaryRFLeaves(tree_learner_.get(), new_tree.get(), cur_tree_id,
                                     bag_data_indices.data(), bag_data_cnt, grown);
        } else {
          if (grown) {
            tree_learner_->RenewTreeOutputForClass(cur_tree_id, new_tree.get(), objective_function_, residual_getter,
              num_data_, bag_data_indices.data(), bag_data_cnt, renew_score);
          }
          if (std::fabs(init_scores_[cur_tree_id]) > kEpsilon) {
            new_tree->AddBias(init_scores_[cur_tree_id]);
          }
        }
        // update score
        // as GBDT: a non-finite leaf (e.g. every in-bag weight 0, so 0/0) stops training with
        // an error instead of writing a model that predicts NaN
        CheckTreeOutputsAreFinite(new_tree.get(), iter_, cur_tree_id);
        const int num_averaged = iter_ + num_init_iteration_;
        if (new_tree->num_leaves() <= 1) {
          FlushDeferredTrainTrees();
          AddTreeToAveragedScores(new_tree.get(), cur_tree_id, num_averaged);
        } else if (DeferTrainScore()) {
          // cuda_plan key rf_lazy_train_score: the validation scores now, the train score when it is read; the bag
          // order the in-bag score update restores is restored all the same (the next tree of the bag starts from it)
          deferred_train_trees_.push_back({new_tree.get(), cur_tree_id, num_averaged});
          tree_learner_->RestoreBagOrder();
          for (auto& score_updater : valid_score_updater_) {
            score_updater->MultiplyScore(num_averaged, cur_tree_id);
            score_updater->AddScore(new_tree.get(), cur_tree_id);
            score_updater->MultiplyScore(1.0 / (num_averaged + 1), cur_tree_id);
          }
        } else {
          FlushDeferredTrainTrees();
          MultiplyScore(cur_tree_id, num_averaged);
          UpdateScore(new_tree.get(), cur_tree_id);
          MultiplyScore(cur_tree_id, 1.0 / (num_averaged + 1));
        }
      } else {
        // A class with nothing to learn (e.g. absent from the labels). RF predicts the AVERAGE
        // of its trees, so every round's tree carries the class's constant: a 0-output tree
        // after the first round pulled the average toward 0 (an absent class's probability
        // grew with num_iterations).
        new_tree->AsConstantTree(RFConstClassScore(cur_tree_id), num_data_);
        CheckTreeOutputsAreFinite(new_tree.get(), iter_, cur_tree_id);
        FlushDeferredTrainTrees();
        AddTreeToAveragedScores(new_tree.get(), cur_tree_id, iter_ + num_init_iteration_);
      }
      // add model
      PushModelTree(std::move(new_tree));
    }
    next_iter_shared_feature_samples_.clear();
    InvalidateFlatForest();
    iter_birth_views_.push_back(train_data_);
    ++iter_;
    if (NumOutputPerIteration() > 1 && config_->ResolvedQuantMode() == QuantMode::kFixedPoint &&
        !no_split_ridge_warned_ && last_tree_ridge_active_ && !ModelHasSplit()) {
      no_split_ridge_warned_ = true;
      WarnNoSplitRidge();
    }
    return false;
  }

  void RollbackOneIter() override {
    CheckNoFailedReset();
    if (iter_ <= 0) {
      return;
    }
    // Validate birth view BEFORE mutating any tree or score state (strong exception safety).
    const Dataset* birth_view = FeatureViewForIteration(iter_ - 1);
    SyncTrainScore();
    ResetForest(true);  // the trees grown ahead belong to rounds after the one rolled back
    int cur_iter = iter_ + num_init_iteration_ - 1;
    // reset score
    for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
      auto curr_tree = cur_iter * num_tree_per_iteration_ + cur_tree_id;
      models_[curr_tree]->Shrinkage(-1.0);
      MultiplyScore(cur_tree_id, (iter_ + num_init_iteration_));
      const Dataset* prev_updater_data = train_score_updater_->data();
      if (birth_view != prev_updater_data) {
        train_score_updater_->SetData(birth_view);
      }
      train_score_updater_->AddScore(models_[curr_tree].get(), cur_tree_id);
      if (birth_view != prev_updater_data) {
        train_score_updater_->SetData(prev_updater_data);
      }
      for (auto& score_updater : valid_score_updater_) {
        score_updater->AddScore(models_[curr_tree].get(), cur_tree_id);
      }
      const int remaining_iterations = iter_ + num_init_iteration_ - 1;
      MultiplyScore(cur_tree_id, remaining_iterations > 0 ? 1.0f / remaining_iterations : 0.0f);
    }
    // remove model
    for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
      PopModelTree();
    }
    InvalidateFlatForest();
    --iter_;
    if (iter_birth_views_.size() > static_cast<size_t>(iter_)) {
      iter_birth_views_.resize(static_cast<size_t>(iter_));
    }
    SyncQuantRidgeAfterShrink();
    ClampPredictRangeToTotalIters(GetCurrentIteration());
  }

  void RollbackToIteration(int target_iteration) override {
    CheckNoFailedReset();
    ValidateRollbackPrerequisites(target_iteration);
    const int cur_total_iter = GetCurrentIteration();
    if (target_iteration >= cur_total_iter) {
      return;
    }
    const int pop_iters = cur_total_iter - target_iteration;
    if (train_data_ == nullptr) {
      for (int i = 0; i < pop_iters * num_tree_per_iteration_; ++i) {
        PopModelTree();
      }
      iter_ = std::max(0, iter_ - pop_iters);
      ClampPredictRangeToTotalIters(target_iteration);
      oob_early_stopping_.Truncate(target_iteration);
      InvalidateFlatForest();
      return;
    }
    SyncTrainScore();
    ResetForest(true);
    for (int i = 0; i < pop_iters * num_tree_per_iteration_; ++i) {
      PopModelTree();
    }
    iter_ = target_iteration - num_init_iteration_;
    if (iter_birth_views_.size() > static_cast<size_t>(iter_)) {
      iter_birth_views_.resize(static_cast<size_t>(iter_));
    }
    ClampPredictRangeToTotalIters(target_iteration);
    // Rebuild averaged train and validation scores ONCE in double precision instead of
    // accumulating single-precision reciprocal errors across repeated RollbackOneIter() calls.
    RebuildScoresFromScratch();
    if (average_output_ && target_iteration > 0) {
      const double inv_total = 1.0 / static_cast<double>(target_iteration);
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        MultiplyScore(cur_tree_id, inv_total);
      }
    }
    SyncQuantRidgeAfterShrink();
    RollbackOOBEarlyStopping();
    SyncCEGBUsedFeaturesFromModels(true);
    InvalidateFlatForest();
  }

  /*!
   * \brief Average one more tree into the training and validation scores of a class, evaluating the tree on the
   *        data. Used for 1-leaf trees: GBDT::UpdateScore goes through the tree learner, whose data partition belongs
   *        to the last tree it grew; the serial learner adds nothing for a 1-leaf tree, and the linear learner reads
   *        linear metadata a constant tree does not have.
   */
  void AddTreeToAveragedScores(const Tree* tree, const int cur_tree_id, const int num_averaged) {
    MultiplyScore(cur_tree_id, num_averaged);
    // A constant tree adds one value to every row: the scalar overload is exact and
    // device-safe (a host Tree's own AddPredictionToScore must not be handed a CUDA score
    // column). A 1-leaf linear tree goes through the updater, which scores linear trees on
    // either device.
    const bool constant = tree->num_leaves() == 1 && !tree->HasLinearMetadata();
    const auto add_tree = [tree, cur_tree_id, constant](ScoreUpdater* score_updater) {
      if (!constant) {
        score_updater->AddScore(tree, cur_tree_id);
        return;
      }
      for (int k = 0; k < tree->leaf_value_dim(); ++k) {  // a vector-leaf tree (cur_tree_id 0) adds to every output
        score_updater->AddScore(tree->LeafOutput(0, k), cur_tree_id + k);
      }
    };
    add_tree(train_score_updater_.get());
    for (auto& score_updater : valid_score_updater_) {
      add_tree(score_updater.get());
    }
    MultiplyScore(cur_tree_id, 1.0 / (num_averaged + 1));
  }

  void MultiplyScore(const int cur_tree_id, double val) {
    ScaleTreeScore(train_score_updater_.get(), cur_tree_id, val);
    for (auto& score_updater : valid_score_updater_) {
      ScaleTreeScore(score_updater.get(), cur_tree_id, val);
    }
  }

  /*! \brief Scale the scores a tree adds to: one output, or every output for a vector-leaf tree */
  void ScaleTreeScore(ScoreUpdater* score_updater, const int cur_tree_id, const double val) const {
    if (num_tree_per_iteration_ == NumOutputPerIteration()) {
      score_updater->MultiplyScore(val, cur_tree_id);
      return;
    }
    for (int output = 0; output < NumOutputPerIteration(); ++output) {
      score_updater->MultiplyScore(val, output);
    }
  }

  void AddValidDataset(const Dataset* valid_data,
    const std::vector<const Metric*>& valid_metrics) override {
    GBDT::AddValidDataset(valid_data, valid_metrics);
    if (average_output_ && iter_ + num_init_iteration_ > 0) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        ScaleTreeScore(valid_score_updater_.back().get(), cur_tree_id, 1.0f / (iter_ + num_init_iteration_));
      }
    }
  }

  bool NeedAccuratePrediction() const override {
    // No early stopping for prediction
    return true;
  };

  // the readers of the train score (cuda_plan key rf_lazy_train_score): each brings it up to date first

  std::vector<double> GetEvalAt(int data_idx) const override {
    if (data_idx == 0 && !training_metrics_.empty()) {
      SyncTrainScore();
    }
    return GBDT::GetEvalAt(data_idx);
  }

  const double* GetTrainingScore(int64_t* out_len) override {  // GetPredictAt(0) reads through it
    SyncTrainScore();
    return GBDT::GetTrainingScore(out_len);
  }

  void RefitTree(const int* tree_leaf_prediction, const size_t nrow, const size_t ncol) override {
    CheckNoFailedReset();
    CheckRefitObjectiveFitsTrees();
    SyncTrainScore();
    ResetForest(true);
    breiman_stats_cached_ = false;
    GBDT::RefitTree(tree_leaf_prediction, nrow, ncol);
  }

  void RefitTreeShared(RefitLeaves* leaves) override {
    CheckNoFailedReset();
    CheckRefitObjectiveFitsTrees();
    SyncTrainScore();
    ResetForest(true);
    breiman_stats_cached_ = false;
    GBDT::RefitTreeShared(leaves);
  }

  // these replace the trees a deferred addition points to

  void MergeFrom(const Falcata::Boosting* other) override {
    CheckNoFailedReset();
    FlushDeferredTrainTrees();
    ResetForest(true);
    const bool was_empty = models_.empty();
    GBDT::MergeFrom(other);
    if (was_empty && !models_.empty()) {
      // merged forests are a sum, and stay one
      CopyForestStateFrom(*static_cast<const GBDT*>(other));
    }
  }

  void ShuffleModels(int start_iter, int end_iter) override {
    CheckNoFailedReset();
    FlushDeferredTrainTrees();
    ResetForest(true);
    GBDT::ShuffleModels(start_iter, end_iter);
  }

  void SetLeafValue(int tree_idx, int leaf_idx, double val) override {
    CheckNoFailedReset();
    GBDT::SetLeafValue(tree_idx, leaf_idx, val);
  }

  bool LoadModelFromString(const char* buffer, size_t len) override {
    FlushDeferredTrainTrees();
    ResetForest(true);
    return GBDT::LoadModelFromString(buffer, len);
  }

  bool LoadModelFromBinary(const char* buffer, size_t len) override {
    FlushDeferredTrainTrees();
    ResetForest(true);
    return GBDT::LoadModelFromBinary(buffer, len);
  }

 protected:
  bool EvalAndCheckEarlyStopping() override {
    if (!training_metrics_.empty()) {
      SyncTrainScore();
    } else if (early_stopping_round_ > 0) {
      FlushDeferredTrainTrees();  // early stopping pops trees the queue may point to
    }
    const bool met = GBDT::EvalAndCheckEarlyStopping();
    if (met) {
      ResetForest(true);  // training ends: the rounds grown ahead are dropped
      ReleaseForestSlots();
    }
    return met;
  }

 private:
  /*! \brief One round of a vector-leaf forest: a single tree with every target's outputs, averaged into every score */
  bool TrainOneIterVector() {
    ScopedFeatureViewGuard feature_view_guard(this, iter_);
    data_sample_strategy_->Bagging(iter_, tree_learner_.get(), gradients_pointer_, hessians_pointer_);
    SyncBaggingToActiveFeatureView();
    // rows are sampled by index: the gradient planes are never packed
    CHECK(!data_sample_strategy_->is_use_subset());

    std::unique_ptr<Tree> new_tree;
    if (data_sample_strategy_->bag_data_cnt() > 0 && train_data_->num_features() > 0) {
      tree_learner_->SetTrainableTargets(TrainableTargets(objective_function_, leaf_value_dim_));
      new_tree.reset(tree_learner_->Train(gradients_pointer_, hessians_pointer_, false));
      last_tree_ridge_active_ = tree_learner_->QuantHessianRidgeActive();
      if (objective_function_->IsRenewTreeOutput()) {
        const double* residual_base = host_init_score_.data();
        #ifdef USE_CUDA
        if (boosting_on_gpu_) {
          residual_base = cuda_init_score_.RawData();
        }
        #endif  // USE_CUDA
        tree_learner_->RenewTreeOutputVector(new_tree.get(), objective_function_, residual_base);
      }
    } else {
      new_tree.reset(new Tree(2, false, false, leaf_value_dim_));
    }
    if (new_tree->num_leaves() <= 1) {
      // Still a member of the forest: its root outputs plus the starting scores. No Hessian mass in the bag (every
      // weight 0) gives 0/0, which takes no step.
      std::vector<double> outputs(init_scores_);
      for (int k = 0; k < leaf_value_dim_; ++k) {
        const double output = new_tree->LeafOutput(0, k);
        outputs[k] += std::isfinite(output) ? output : 0.0;
      }
      new_tree->AsConstantTreeVec(outputs, num_data_);
    } else if (std::any_of(init_scores_.begin(), init_scores_.end(),
                           [](const double score) { return std::fabs(score) > kEpsilon; })) {
      new_tree->AddBiasVec(init_scores_);
    }
    CheckTreeOutputsAreFinite(new_tree.get(), iter_, 0);

    const int num_averaged = iter_ + num_init_iteration_;
    if (new_tree->num_leaves() <= 1) {
      AddTreeToAveragedScores(new_tree.get(), 0, num_averaged);
    } else {
      MultiplyScore(0, num_averaged);
      UpdateScore(new_tree.get(), 0);
      MultiplyScore(0, 1.0 / (num_averaged + 1));
    }
    PushModelTree(std::move(new_tree));
    next_iter_shared_feature_samples_.clear();
    InvalidateFlatForest();
    iter_birth_views_.push_back(train_data_);
    ++iter_;
    if (NumOutputPerIteration() > 1 && config_->ResolvedQuantMode() == QuantMode::kFixedPoint &&
        !no_split_ridge_warned_ && last_tree_ridge_active_ && !ModelHasSplit()) {
      no_split_ridge_warned_ = true;
      WarnNoSplitRidge();
    }
    return false;
  }

  /*! \brief A tree whose addition to the train score is deferred (rf_lazy_train_score) */
  struct DeferredTrainTree {
    const Tree* tree;
    int cur_tree_id;
    /*! \brief Trees averaged in the score before this one (iter_ + num_init_iteration_ when it was trained) */
    int num_averaged;
  };

  /*!
   * \brief Whether the tree just trained is added to the train score only when the score is read (cuda_plan key
   * rf_lazy_train_score): device objective, no read of the score so far, one GPU, constant leaves, and the training
   * data's per-column view kept (the replay walks the tree on the training data after later trees replaced the
   * learner's view)
   */
  bool DeferTrainScore() const {
    #ifdef USE_CUDA
    if (boosting_on_gpu_ && !train_score_read_ && feature_view_datasets_.empty() &&
        FalcataPlan::Get().rf_lazy_train_score &&
        config_->num_gpu <= 1 && !linear_tree_ &&
        train_data_->has_cuda_column_data() && train_data_->cuda_column_data()->has_original_column_view()) {
      return true;
    }
    #endif  // USE_CUDA
    #ifdef USE_METAL
    if (config_ != nullptr && config_->device_type == std::string("metal") &&
        !train_score_read_ && feature_view_datasets_.empty() &&
        !linear_tree_ && !config_->honest) {
      return true;
    }
    #endif  // USE_METAL
    return false;
  }

  /*! \brief Bring the train score up to date for a reader; from then on it is updated per tree */
  void SyncTrainScore() const {
    train_score_read_ = true;
    FlushDeferredTrainTrees();
  }

  /*!
   * \brief Add the deferred trees to the train score, in training order, by the operations TrainOneIter applies
   * per tree (rescale to the sum, add, rescale to the average). The rows of a tree's bag take, by the walk over
   * every row, the leaf the learner's partition put them in, so the score is the one the per-tree updates give.
   */
  void FlushDeferredTrainTrees() const {
    for (const DeferredTrainTree& deferred : deferred_train_trees_) {
      train_score_updater_->MultiplyScore(deferred.num_averaged, deferred.cur_tree_id);
      train_score_updater_->AddScore(deferred.tree, deferred.cur_tree_id);
      train_score_updater_->MultiplyScore(1.0 / (deferred.num_averaged + 1), deferred.cur_tree_id);
    }
    deferred_train_trees_.clear();
  }

  /*!
   * \brief Drop the trees grown ahead (cuda_plan key forest_batched) and, unless keep_trainer, the forest trainer: the
   *        booster learner's tree counters and feature sampler go back to the first dropped tree's (the next tree,
   *        in a group or sequential, gets what sequential training gives it); a no-op without them. The trainer
   *        (its slots' learners) is kept wherever sequential training keeps its learner's state: under fixedpoint
   *        error feedback a class's residual lives in the slot that grows the class's trees.
   */
  void ResetForest(const bool keep_trainer = false) {
    (void)keep_trainer;
    #ifdef USE_CUDA
    if (!forest_rounds_.empty() && forest_rounds_.front().first_job >= 0) {
      forest_trainer_->RewindTo(forest_rounds_.front().first_job);
    }
    forest_rounds_.clear();
    if (!keep_trainer) {
      forest_trainer_.reset();
    }
    forest_auto_rounds_ = 0;
    forest_auto_groups_ = 0;
    forest_auto_last_rounds_ = 0;
    forest_auto_last_ms_ = 0.0;
    forest_auto_settled_ = false;
    forest_auto_size_groups_ = 0;
    forest_auto_size_ms_ = 0.0;
    #endif  // USE_CUDA
    #ifdef USE_METAL
    if (!metal_forest_rounds_.empty()) {
      const MetalForestRound& first = metal_forest_rounds_.front();
      if (first.first_job >= 0 && metal_forest_trainer_ != nullptr) {
        metal_forest_trainer_->RewindTo(first.first_job);
      }
      if (first.has_bag_snapshot && data_sample_strategy_ != nullptr) {
        SampleStrategy::BaggingStateSnapshot snap;
        snap.bagging_rands = first.pre_bag_rands;
        snap.bagging_rands_seed = first.pre_bag_rands_seed;
        snap.bag_data_cnt = first.pre_bag_cnt;
        snap.need_re_bagging = first.pre_need_re_bagging;
        snap.need_release_bag = first.pre_need_release_bag;
        if (first.prev_bag_idx < 0) {
          snap.bag_data_indices = metal_forest_initial_snap_.bag_data_indices;
        } else {
          const auto& prev_bag = metal_forest_bags_[static_cast<size_t>(first.prev_bag_idx)];
          snap.bag_data_indices.assign(prev_bag.begin(), prev_bag.end());
        }
        data_sample_strategy_->RestoreBaggingState(snap, tree_learner_.get());
      } else if (data_sample_strategy_ != nullptr) {
        data_sample_strategy_->SyncLearnerBag(tree_learner_.get());
      }
    } else if (data_sample_strategy_ != nullptr && !metal_forest_bags_.empty()) {
      data_sample_strategy_->SyncLearnerBag(tree_learner_.get());
    }
    metal_forest_rounds_.clear();
    metal_forest_bags_.clear();
    if (!keep_trainer) {
      metal_forest_trainer_.reset();
    }
    #endif  // USE_METAL
  }

  /*! \brief The device memory of the forest slots back once the training's rounds are trained (the booster lives on
   *  for predictions): the trainer goes, unless a slot carries a class's fixedpoint error-feedback residual (a
   *  continued training needs it); another update() makes the slots again, and keeps them for the rounds after
   *  (see TrainOneIterForest) */
  void ReleaseForestSlots() {
    #ifdef USE_CUDA
    if (forest_trainer_ != nullptr && forest_rounds_.empty() &&
        !(config_->ResolvedQuantMode() == QuantMode::kFixedPoint && FalcataPlan::Get().quant_ef)) {
      forest_trainer_.reset();
    }
    if (forest_rounds_.empty()) {
      forest_bags_.clear();  // the per-round bag copies (num_data indices each)
    }
    #endif  // USE_CUDA
    #ifdef USE_METAL
    if (metal_forest_trainer_ != nullptr && metal_forest_rounds_.empty() &&
        config_->quant_mode != std::string("fixedpoint")) {
      metal_forest_trainer_.reset();
    }
    if (metal_forest_rounds_.empty()) {
      if (data_sample_strategy_ != nullptr && !metal_forest_bags_.empty()) {
        data_sample_strategy_->SyncLearnerBag(tree_learner_.get());
      }
      metal_forest_bags_.clear();
    }
    #endif  // USE_METAL
  }

  #ifdef USE_CUDA
  /*!
   * \brief Train round iter_ from the trees grown ahead, growing the next group first when none are left (cuda_plan
   *        key forest_batched). Returns false when the group could not be grown in parallel (too little memory for a
   *        round's class trees): the caller trains the round sequentially.
   */
  bool TrainOneIterForest() {
    if (forest_rounds_.empty()) {
      forest_left_ = false;
      const bool check_ridge_retry =
          num_tree_per_iteration_ == 1 && config_->ResolvedQuantMode() == QuantMode::kFixedPoint &&
          !ModelHasSplit() && !QuantRidgeOff() && RidgeRetriesUsed() < RidgeRetryBudget();
      std::unique_ptr<TreeLearner::DrawState> before;
      if (check_ridge_retry) {
        before = tree_learner_->SaveDrawState();
      }
      if (!GrowForestGroup()) {
        return false;
      }
      // no split in the model yet and none in its next tree: restore pre-group state so the sequential path
      // replays the exact same draw (including error-feedback residuals and split-finder randoms)
      const Tree* first = forest_rounds_.front().trees[0].get();
      if (check_ridge_retry && first != nullptr && first->num_leaves() <= 1) {
        ResetForest();
        tree_learner_->RestoreDrawState(before.get());
        forest_left_ = true;
        return false;
      }
      if (NumOutputPerIteration() > 1 && config_->ResolvedQuantMode() == QuantMode::kFixedPoint &&
          tree_learner_ != nullptr) {
        last_tree_ridge_active_ = tree_learner_->QuantHessianRidgeActive();
      }
    }
    ForestRound round = std::move(forest_rounds_.front());
    forest_rounds_.pop_front();
    for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
      std::unique_ptr<Tree> new_tree(round.trees[cur_tree_id] ? round.trees[cur_tree_id].release() :
                                     new Tree(2, false, false));
      TreeLearner* const learner = round.slots[cur_tree_id] >= 0 ?
        forest_trainer_->learner(round.slots[cur_tree_id]) : tree_learner_.get();
      if (class_need_train_[cur_tree_id]) {
        if (new_tree->num_leaves() == 1 && !std::isfinite(new_tree->LeafOutput(0))) {
          new_tree->SetLeafOutput(0, 0.0);
        }
        double pred = init_scores_[cur_tree_id];
        auto residual_getter = [pred](const label_t* label, int i) {return static_cast<double>(label[i]) - pred; };
        const size_t offset = static_cast<size_t>(cur_tree_id) * num_data_;
        const double* renew_score = train_score_updater_->score();
        if (objective_function_->IsRenewTreeOutput()) {
          CHECK_GE(cuda_init_score_.Size(), offset + static_cast<size_t>(num_data_));
          renew_score = cuda_init_score_.RawData() + offset;
        }
        // the slot's partition still holds this tree's leaves: no slot grows a second tree before its group is used up
        const bool use_breiman = IsBreimanBinaryRF();
        const bool grown_slot = round.bag_cnt > 0 && train_data_->num_features() > 0;
        if (use_breiman) {
          // Small-batch CUDA forest trees already applied Breiman leaves and recomputed internal values on device.
          if (round.slots[cur_tree_id] >= 0 || !grown_slot) {
            ApplyBreimanBinaryRFLeaves(learner, new_tree.get(), cur_tree_id, nullptr, round.bag_cnt, grown_slot);
          }
        } else {
          if (round.slots[cur_tree_id] >= 0 && round.bag_cnt > 0 && train_data_->num_features() > 0) {
            learner->RenewTreeOutputForClass(cur_tree_id, new_tree.get(), objective_function_, residual_getter,
              num_data_, nullptr, round.bag_cnt, renew_score);
          }
          if (std::fabs(init_scores_[cur_tree_id]) > kEpsilon) {
            new_tree->AddBias(init_scores_[cur_tree_id]);
          }
        }
        CheckTreeOutputsAreFinite(new_tree.get(), iter_, cur_tree_id);
        const int num_averaged = iter_ + num_init_iteration_;
        if (new_tree->num_leaves() <= 1) {
          FlushDeferredTrainTrees();
          AddTreeToAveragedScores(new_tree.get(), cur_tree_id, num_averaged);
        } else if (DeferTrainScore()) {
          // as TrainOneIter, without the bag order restore: a slot's next tree starts from a fresh copy of its bag
          deferred_train_trees_.push_back({new_tree.get(), cur_tree_id, num_averaged});
          for (auto& score_updater : valid_score_updater_) {
            score_updater->MultiplyScore(num_averaged, cur_tree_id);
            score_updater->AddScore(new_tree.get(), cur_tree_id);
            score_updater->MultiplyScore(1.0 / (num_averaged + 1), cur_tree_id);
          }
        } else {
          FlushDeferredTrainTrees();
          MultiplyScore(cur_tree_id, num_averaged);
          if (round.slots[cur_tree_id] >= 0) {
            // GBDT::UpdateScore with the tree's own learner and bag
            train_score_updater_->AddScore(learner, new_tree.get(), cur_tree_id);
            if (round.bag != nullptr && num_data_ - round.bag_cnt > 0) {
              // The out-of-bag traversal reads the packed per-tree column view when one is in force, taking it for this
              // tree's own view. Here it is the view of the last tree the group grew, which under feature_fraction
              // leaves this tree's columns null (illegal memory access): score against the original columns instead.
              RestoreTrainOriginalColumnView();
              train_score_updater_->AddScore(new_tree.get(), round.bag + round.bag_cnt, num_data_ - round.bag_cnt,
                                             cur_tree_id);
            }
          } else {
            RestoreTrainOriginalColumnView();
            train_score_updater_->AddScore(new_tree.get(), cur_tree_id);
          }
          for (auto& score_updater : valid_score_updater_) {
            score_updater->AddScore(new_tree.get(), cur_tree_id);
          }
          MultiplyScore(cur_tree_id, 1.0 / (num_averaged + 1));
        }
      } else {
        // As TrainOneIter: every round carries the absent/constant class's constant so the forest average does not drift.
        new_tree->AsConstantTree(RFConstClassScore(cur_tree_id), num_data_);
        CheckTreeOutputsAreFinite(new_tree.get(), iter_, cur_tree_id);
        FlushDeferredTrainTrees();
        AddTreeToAveragedScores(new_tree.get(), cur_tree_id, iter_ + num_init_iteration_);
      }
      PushModelTree(std::move(new_tree));
    }
    InvalidateFlatForest();
    ++iter_;
    if (iter_ == config_->num_iterations && forest_rounds_.empty()) {
      // the planned rounds are trained. Only here, once: an update() loop that runs past num_iterations (the
      // Booster default is 100) grows one-round groups on the slots it makes for the first of them and keeps them,
      // instead of making and freeing every class's slot each round (#768)
      ReleaseForestSlots();
    }
    return true;
  }

  /*!
   * \brief Grow the trees of rounds iter_ .. iter_ + R - 1 together (cuda_plan key forest_batched): the rounds' bags
   *        drawn in round order, one job per trained class tree in the order sequential training grows them. R whole
   *        rounds: forest_group trees, or under forest_group auto the size ForestAutoSize settles on; at most the
   *        rounds left of num_iterations (at least one), one round under fixedpoint error feedback (cross-tree state
   *        per class), and fewer when device memory holds fewer slots. Returns false when not even one round's class
   *        trees fit.
   */
  bool GrowForestGroup() {
    if (tree_learner_->IsWideColParallelMode()) {
      return false;
    }
    std::vector<int> trained;
    for (int c = 0; c < num_tree_per_iteration_; ++c) {
      if (class_need_train_[c]) {
        trained.push_back(c);
      }
    }
    const int per_round = static_cast<int>(trained.size());
    const FalcataPlan& plan = FalcataPlan::Get();
    const bool error_feedback = config_->ResolvedQuantMode() == QuantMode::kFixedPoint && plan.quant_ef;
    const bool auto_size = plan.forest_group == 0 && !error_feedback && per_round > 0;
    int rounds = 1;
    if (error_feedback) {
      rounds = 1;
    } else if (plan.forest_group > 0) {
      rounds = std::max(1, plan.forest_group / std::max(1, per_round));
    } else {
      rounds = std::max(1, forest_auto_rounds_);
    }
    rounds = std::max(1, std::min(rounds, config_->num_iterations - iter_));
    if (forest_trainer_ == nullptr) {
      forest_trainer_.reset(new CUDAForestTrainer(config_.get(), train_data_, is_constant_hessian_, boosting_on_gpu_,
                                                  tree_learner_.get(), ForestAllowsSmallBatch(*config_)));
    }
    const bool using_small = forest_trainer_->using_small_batch();
    if (using_small && plan.forest_group == 0 && !error_feedback && per_round > 0) {
      int max_batch_rounds = std::max(1, forest_trainer_->small_batch_cap() / per_round);
      if (early_stopping_round_ > 0) {
        max_batch_rounds = std::min(max_batch_rounds, std::max(1, early_stopping_round_));
      }
      rounds = std::max(1, std::min(max_batch_rounds, config_->num_iterations - iter_));
    }
    if (!using_small && forest_trainer_->memory_low() && per_round > 0) {
      // the last group left the device below the trainer's reserve: half the rounds per group, and the slots beyond
      // them freed (the model does not depend on the group size)
      const int fewer = std::max(1, std::min(rounds, forest_trainer_->num_slots() / per_round) / 2);
      forest_trainer_->DropSlots(fewer * per_round);
      forest_auto_rounds_ = fewer;
      forest_auto_settled_ = true;
      rounds = std::min(rounds, fewer);
    }
    const int slots = per_round == 0 ? 1 : forest_trainer_->EnsureSlots(rounds * per_round);
    if (slots < per_round) {
      return false;
    }
    if (per_round > 0) {
      if (!using_small && auto_size && slots / per_round < rounds) {
        forest_auto_rounds_ = slots / per_round;  // the memory bound: settle on what fits
        forest_auto_settled_ = true;
      }
      rounds = std::min(rounds, slots / per_round);
    }
    while (forest_bags_.size() < static_cast<size_t>(rounds)) {
      forest_bags_.emplace_back(new CUDAVector<data_size_t>());
    }
    std::vector<CUDAForestTrainer::Job> jobs;
    for (int r = 0; r < rounds; ++r) {
      ForestRound round;
      // the bag of round iter_ + r, drawn exactly as sequential training draws it (the strategy's buffer keeps the
      // last draw; bagging_freq > 1 rounds reuse it), copied: every row, in-bag first
      data_sample_strategy_->Bagging(
          iter_ + r, tree_learner_.get(),
          gradients_pointer_ != nullptr ? gradients_pointer_ : gradients_.data(),
          hessians_pointer_ != nullptr ? hessians_pointer_ : hessians_.data());
      round.bag_cnt = data_sample_strategy_->bag_data_cnt();
      if (round.bag_cnt < num_data_) {
        CUDAVector<data_size_t>& copy = *forest_bags_[r];
        if (copy.Size() < static_cast<size_t>(num_data_)) {
          copy.Resize(static_cast<size_t>(num_data_));
        }
        CopyFromCUDADeviceToCUDADevice<data_size_t>(copy.RawData(),
          data_sample_strategy_->cuda_bag_data_indices().RawData(), static_cast<size_t>(num_data_),
          __FILE__, __LINE__);
        round.bag = copy.RawData();
      }
      round.trees.resize(num_tree_per_iteration_);
      round.slots.assign(num_tree_per_iteration_, -1);
      round.first_job = per_round > 0 ? static_cast<int>(jobs.size()) : -1;
      for (int k = 0; k < per_round; ++k) {
        const int c = trained[k];
        const size_t offset = static_cast<size_t>(c) * num_data_;
        const int slot_id = using_small ? -1 : (r * per_round + k);
        round.slots[c] = slot_id;
        jobs.push_back({slot_id, round.bag, round.bag_cnt, gradients_pointer_ + offset,
                        hessians_pointer_ + offset, c});
      }
      forest_rounds_.push_back(std::move(round));
    }
    CUDASmallTreeBatchGrower::BreimanSpec breiman_spec;
    if (using_small && IsBreimanBinaryRF()) {
      EnsureBreimanStats();
      const CUDAMetadata* cuda_meta =
          (train_data_ != nullptr) ? train_data_->metadata().cuda_metadata() : nullptr;
      const double sig = static_cast<double>(config_->sigmoid);
      breiman_spec.enabled = true;
      breiman_spec.d_labels = (cuda_meta != nullptr) ? cuda_meta->cuda_label() : nullptr;
      breiman_spec.d_weights =
          (train_data_->metadata().weights() != nullptr && cuda_meta != nullptr) ? cuda_meta->cuda_weights() : nullptr;
      breiman_spec.safe_prior = std::min(1.0 - 1e-6, std::max(1e-6, breiman_prior_));
      breiman_spec.safe_alpha = std::max(0.0, config_->rf_leaf_smoothing);
      breiman_spec.inv_sig = (std::fabs(sig) > kEpsilon) ? (1.0 / sig) : 1.0;
      breiman_spec.label_w_neg = breiman_w_neg_;
      breiman_spec.label_w_pos = breiman_w_pos_;
    }
    std::vector<std::unique_ptr<Tree>> trees;
    const auto group_start = std::chrono::steady_clock::now();
    try {
      forest_trainer_->Train(jobs, &trees, breiman_spec);
    } catch (const std::exception& error) {
      // no round of a failed group may be popped (its trees are missing): drop them and rewind the counters and the
      // sampler, so a caller that catches the error and trains on gets the sequential trees
      ResetForest(true);
      // a group that ran out of device memory with more slots than one round needs is grown again once, on a
      // smaller batch: the trees do not depend on the group size
      const bool can_shrink = using_small ? (forest_trainer_->small_batch_cap() > 1)
                                          : (forest_trainer_->num_slots() > per_round);
      if (!forest_oom_retried_ && per_round > 0 && can_shrink &&
          std::string(error.what()).find("out of memory") != std::string::npos) {
        forest_oom_retried_ = true;
        const int shrunk = using_small ? std::max(1, forest_trainer_->small_batch_cap() / 2) : per_round;
        Log::Warning("rf: a group of %d trees ran out of device memory; growing at most %d tree(s) per batch from here on",
                     static_cast<int>(jobs.size()), shrunk);
        SynchronizeCUDADevice(__FILE__, __LINE__);
        forest_trainer_->DropSlots(shrunk);
        forest_auto_rounds_ = 1;
        forest_auto_settled_ = true;
        return GrowForestGroup();
      }
      throw;
    } catch (...) {
      ResetForest(true);  // as above: no round of the failed group is popped
      throw;
    }
    const double group_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - group_start).count();
    if (!using_small && auto_size) {
      ForestAutoSize(rounds, per_round, static_cast<int>(jobs.size()), group_ms);
    }
    if (FalcataDebug().diag) {
      size_t free_bytes = 0, total_bytes = 0;
      cudaMemGetInfo(&free_bytes, &total_bytes);
      fprintf(stderr, "[forest-diag] rounds %d..%d: %d trees on %d slots in %.1f ms (%d first trees), %.0f MiB free%s, "
              "mode %s\n", iter_, iter_ + rounds - 1, static_cast<int>(jobs.size()), forest_trainer_->num_slots(),
              group_ms, forest_trainer_->last_first_trees(), free_bytes / 1048576.0,
              (!using_small && auto_size) ? (forest_auto_settled_ ? ", auto size settled" : ", auto size growing") : "",
              using_small ? "small_batch" : (forest_trainer_->last_solo() ? "single job (non-slot)" : "slots"));
    }
    size_t next = 0;
    for (ForestRound& round : forest_rounds_) {
      for (const int c : trained) {
        round.trees[c] = std::move(trees[next++]);
      }
    }
    return true;
  }

  /*!
   * \brief forest_group auto: the group size from measured time per tree. The first group holds one round (its class
   *        trees in parallel); a size's time per tree is the mean of its first two groups whose time is the steady
   *        state (no tree was its slot's first, not the training's first group). The size doubles while that time
   *        drops below 0.85 of the last size's and enough rounds are left (four groups of the doubled size), up to
   *        kForestGroupMaxTrees trees; a doubling that gains less is kept if it gained at all, else the size goes
   *        back. The model does not depend on the size.
   */
  void ForestAutoSize(const int rounds, const int per_round, const int num_trees, const double group_ms) {
    const bool first_group = forest_auto_groups_++ == 0;
    if (forest_auto_settled_ || first_group || forest_trainer_->last_first_trees() > 0 || num_trees == 0 ||
        rounds != std::max(1, forest_auto_rounds_)) {
      return;
    }
    // two steady-state groups per size: one group's time moves by several percent from group to group
    forest_auto_size_ms_ += group_ms / num_trees;
    if (++forest_auto_size_groups_ < 2) {
      return;
    }
    const double ms_per_tree = forest_auto_size_ms_ / forest_auto_size_groups_;
    forest_auto_size_ms_ = 0.0;
    forest_auto_size_groups_ = 0;
    if (forest_auto_last_rounds_ > 0 && ms_per_tree > 0.85 * forest_auto_last_ms_) {
      // the doubling gained less than 15 %: the growth ends, at the doubled size if it gained at all
      forest_auto_rounds_ = ms_per_tree < forest_auto_last_ms_ ? rounds : forest_auto_last_rounds_;
      forest_auto_settled_ = true;
      return;
    }
    forest_auto_last_rounds_ = rounds;
    forest_auto_last_ms_ = ms_per_tree;
    const int next = 2 * rounds;
    const int rounds_left = config_->num_iterations - (iter_ + rounds);
    if (next * per_round > kForestGroupMaxTrees || rounds_left < 4 * next) {
      forest_auto_rounds_ = rounds;
      forest_auto_settled_ = true;
      return;
    }
    forest_auto_rounds_ = next;
  }

  /*! \brief One round of a forest group (cuda_plan key forest_batched): its trees by class (null: class not trained),
   *  the slot that grew each (-1: none) and its bag (nullptr: every row) */
  struct ForestRound {
    std::vector<std::unique_ptr<Tree>> trees;
    std::vector<int> slots;
    const data_size_t* bag = nullptr;
    data_size_t bag_cnt = 0;
    /*! \brief the group's job of its first tree (-1: none), for CUDAForestTrainer::RewindTo */
    int first_job = -1;
  };
  /*! \brief forest_group auto: the largest group ForestAutoSize grows to */
  static constexpr int kForestGroupMaxTrees = 32;
  /*! \brief forest_group auto (ForestAutoSize): rounds per group now (0: one), groups grown, the last steady-state
   *  size and its time per tree, and whether the size settled */
  int forest_auto_rounds_ = 0;
  int forest_auto_groups_ = 0;
  int forest_auto_last_rounds_ = 0;
  double forest_auto_last_ms_ = 0.0;
  bool forest_auto_settled_ = false;
  /*! \brief whether a group was already grown again after running out of device memory (once per training) */
  bool forest_oom_retried_ = false;
  /*! \brief the current size's steady-state groups so far and their summed time per tree */
  int forest_auto_size_groups_ = 0;
  double forest_auto_size_ms_ = 0.0;
  std::unique_ptr<CUDAForestTrainer> forest_trainer_;
  /*! \brief see OnFailedReset */
  bool forest_reset_failed_ = false;
  /*! \brief see TrainOneIter */
  bool forest_left_ = false;
  /*! \brief rounds grown ahead, oldest first */
  std::deque<ForestRound> forest_rounds_;
  /*! \brief per round of a group: the copy of its bag */
  std::vector<std::unique_ptr<CUDAVector<data_size_t>>> forest_bags_;
  #endif  // USE_CUDA

  #ifdef USE_METAL
  bool MetalForestGrowthUsable() const {
    if (config_ == nullptr || config_->device_type != std::string("metal") ||
        !feature_view_datasets_.empty() || !next_iter_shared_feature_samples_.empty() ||
        config_->data_sample_strategy != std::string("bagging") ||
        config_->linear_tree || config_->honest || config_->pgbm_leaf_variance ||
        config_->era_split_mode != std::string("none") ||
        config_->split_axis != std::string("axis_aligned") ||
        config_->missing_value_policy != std::string("default_direction") ||
        config_->tree_growth != std::string("leaf_wise") ||
        config_->tree_mode == std::string("vector_leaf") ||
        !config_->forcedsplits_filename.empty() || !forced_splits_json_.is_null() ||
        config_->bagging_by_query || Network::num_machines() > 1) {
      return false;
    }
    if (data_sample_strategy_ == nullptr || data_sample_strategy_->is_use_subset() ||
        data_sample_strategy_->HasRowMult()) {
      return false;
    }
    if (!MetalForestTrainer::Supports(tree_learner_.get())) {
      return false;
    }
    return true;
  }

  bool TrainOneIterMetalForest() {
    if (metal_forest_rounds_.empty() && !GrowMetalForestGroup()) {
      return false;
    }
    MetalForestRound round = std::move(metal_forest_rounds_.front());
    metal_forest_rounds_.pop_front();
    for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
      std::unique_ptr<Tree> new_tree(
          round.trees[static_cast<size_t>(cur_tree_id)]
              ? round.trees[static_cast<size_t>(cur_tree_id)].release()
              : new Tree(2, false, false));
      const int slot_id = round.slots[static_cast<size_t>(cur_tree_id)];
      TreeLearner* const learner = (slot_id >= 0) ? metal_forest_trainer_->learner(slot_id)
                                                  : tree_learner_.get();
      if (class_need_train_[cur_tree_id]) {
        if (new_tree->num_leaves() == 1 && !std::isfinite(new_tree->LeafOutput(0))) {
          new_tree->SetLeafOutput(0, 0.0);
        }
        double pred = init_scores_[cur_tree_id];
        auto residual_getter = [pred](const label_t* label, int i) {
          return static_cast<double>(label[i]) - pred;
        };
        const double* renew_score = train_score_updater_->score();
        const bool use_breiman = IsBreimanBinaryRF();
        const bool grown_slot = round.bag_cnt > 0 && train_data_->num_features() > 0;
        if (use_breiman) {
          ApplyBreimanBinaryRFLeaves(learner, new_tree.get(), cur_tree_id,
                                     round.bag, round.bag_cnt, grown_slot);
        } else {
          if (grown_slot) {
            learner->RenewTreeOutputForClass(cur_tree_id, new_tree.get(), objective_function_,
                                             residual_getter, num_data_, round.bag, round.bag_cnt,
                                             renew_score);
          }
          if (std::fabs(init_scores_[cur_tree_id]) > kEpsilon) {
            new_tree->AddBias(init_scores_[cur_tree_id]);
          }
        }
        CheckTreeOutputsAreFinite(new_tree.get(), iter_, cur_tree_id);
        const int num_averaged = iter_ + num_init_iteration_;
        if (new_tree->num_leaves() <= 1) {
          FlushDeferredTrainTrees();
          AddTreeToAveragedScores(new_tree.get(), cur_tree_id, num_averaged);
        } else if (DeferTrainScore()) {
          deferred_train_trees_.push_back({new_tree.get(), cur_tree_id, num_averaged});
          for (auto& score_updater : valid_score_updater_) {
            score_updater->MultiplyScore(num_averaged, cur_tree_id);
            score_updater->AddScore(new_tree.get(), cur_tree_id);
            score_updater->MultiplyScore(1.0 / (num_averaged + 1), cur_tree_id);
          }
        } else {
          FlushDeferredTrainTrees();
          MultiplyScore(cur_tree_id, num_averaged);
          if (slot_id >= 0) {
            train_score_updater_->AddScore(learner, new_tree.get(), cur_tree_id);
            if (round.bag != nullptr && num_data_ - round.bag_cnt > 0) {
              train_score_updater_->AddScore(new_tree.get(), round.bag + round.bag_cnt,
                                             num_data_ - round.bag_cnt, cur_tree_id);
            }
          } else {
            train_score_updater_->AddScore(new_tree.get(), cur_tree_id);
          }
          for (auto& score_updater : valid_score_updater_) {
            score_updater->AddScore(new_tree.get(), cur_tree_id);
          }
          MultiplyScore(cur_tree_id, 1.0 / (num_averaged + 1));
        }
      } else {
        new_tree->AsConstantTree(RFConstClassScore(cur_tree_id), num_data_);
        CheckTreeOutputsAreFinite(new_tree.get(), iter_, cur_tree_id);
        FlushDeferredTrainTrees();
        AddTreeToAveragedScores(new_tree.get(), cur_tree_id, iter_ + num_init_iteration_);
      }
      PushModelTree(std::move(new_tree));
    }
    InvalidateFlatForest();
    iter_birth_views_.push_back(train_data_);
    ++iter_;
    if (metal_forest_rounds_.empty() && data_sample_strategy_ != nullptr) {
      data_sample_strategy_->SyncLearnerBag(tree_learner_.get());
    }
    if (iter_ == config_->num_iterations && metal_forest_rounds_.empty()) {
      ReleaseForestSlots();
    }
    return true;
  }

  bool GrowMetalForestGroup() {
    std::vector<int> trained;
    for (int c = 0; c < num_tree_per_iteration_; ++c) {
      if (class_need_train_[c]) {
        trained.push_back(c);
      }
    }
    const int per_round = static_cast<int>(trained.size());
    if (per_round == 0 || per_round > MetalForestTrainer::kMaxConcurrentSlots) {
      return false;
    }
    if (metal_forest_trainer_ == nullptr) {
      metal_forest_trainer_.reset(new MetalForestTrainer(
          config_.get(), train_data_, is_constant_hessian_, tree_learner_.get()));
    }
    const bool error_feedback = (config_->quant_mode == std::string("fixedpoint"));
    const bool need_slot_partition =
        !DeferTrainScore() || IsBreimanBinaryRF() ||
        (objective_function_ != nullptr && objective_function_->IsRenewTreeOutput());
    const int remaining = std::max(1, config_->num_iterations - iter_);
    // Never speculatively pre-advance stateful bagging when early stopping is active,
    // or when fixedpoint error feedback carries per-class sequential residuals across rounds.
    int wanted_slots = per_round;
    int rounds = 1;
    if (!error_feedback && early_stopping_round_ <= 0) {
      if (need_slot_partition) {
        wanted_slots = std::min(remaining * per_round, MetalForestTrainer::kMaxConcurrentSlots);
      } else {
        wanted_slots = std::min(remaining * per_round, MetalForestTrainer::kMaxConcurrentSlots);
      }
    }
    const int slots = metal_forest_trainer_->EnsureSlots(wanted_slots);
    if (slots < per_round) {
      return false;
    }
    if (!error_feedback && early_stopping_round_ <= 0) {
      if (need_slot_partition) {
        rounds = std::max(1, std::min(remaining, slots / per_round));
      } else {
        // Ring-pipeline up to 32 rounds continuously over S concurrent Metal queues!
        const int max_ring_rounds = std::max(1, 32 / per_round);
        rounds = std::max(1, std::min(remaining, max_ring_rounds));
      }
    }
    // If only 1 tree would run in this group, fall back cleanly to sequential path (zero overhead).
    if (rounds * per_round <= 1) {
      return false;
    }

    if (metal_forest_bags_.size() < static_cast<size_t>(rounds)) {
      metal_forest_bags_.resize(static_cast<size_t>(rounds));
    }
    const bool has_initial_snap =
        data_sample_strategy_->SnapshotBaggingState(&metal_forest_initial_snap_);
    std::vector<MetalForestTrainer::Job> jobs;
    jobs.reserve(static_cast<size_t>(rounds * per_round));
    for (int r = 0; r < rounds; ++r) {
      MetalForestRound round;
      round.has_bag_snapshot =
          has_initial_snap &&
          data_sample_strategy_->SnapshotBaggingMeta(
              &round.pre_bag_rands, &round.pre_bag_rands_seed, &round.pre_bag_cnt,
              &round.pre_need_re_bagging, &round.pre_need_release_bag);
      round.prev_bag_idx = r - 1;
      data_sample_strategy_->Bagging(
          iter_ + r, tree_learner_.get(),
          gradients_pointer_ != nullptr ? gradients_pointer_ : gradients_.data(),
          hessians_pointer_ != nullptr ? hessians_pointer_ : hessians_.data());
      round.bag_cnt = data_sample_strategy_->bag_data_cnt();
      const auto& src_bag = data_sample_strategy_->bag_data_indices();
      if (!src_bag.empty()) {
        metal_forest_bags_[static_cast<size_t>(r)].assign(src_bag.begin(), src_bag.begin() + num_data_);
        round.bag = (round.bag_cnt < num_data_) ? metal_forest_bags_[static_cast<size_t>(r)].data() : nullptr;
      } else {
        metal_forest_bags_[static_cast<size_t>(r)].clear();
        round.bag = nullptr;
      }
      round.trees.resize(static_cast<size_t>(num_tree_per_iteration_));
      round.slots.assign(static_cast<size_t>(num_tree_per_iteration_), -1);
      round.first_job = static_cast<int>(jobs.size());
      for (int k = 0; k < per_round; ++k) {
        const int c = trained[static_cast<size_t>(k)];
        const size_t offset = static_cast<size_t>(c) * static_cast<size_t>(num_data_);
        const int slot_id = need_slot_partition ? (r * per_round + k) : -1;
        round.slots[static_cast<size_t>(c)] = slot_id;
        MetalForestTrainer::Job jb;
        jb.slot = slot_id;
        jb.bag = round.bag;
        jb.bag_cnt = round.bag_cnt;
        jb.gradients = gradients_pointer_ + offset;
        jb.hessians = hessians_pointer_ + offset;
        jb.quant_ef_slot = c;
        jobs.push_back(jb);
      }
      metal_forest_rounds_.push_back(std::move(round));
    }

    std::vector<std::unique_ptr<Tree>> trees;
    try {
      metal_forest_trainer_->Train(jobs, &trees);
    } catch (...) {
      ResetForest(true);
      throw;
    }
    size_t next = 0;
    for (MetalForestRound& round : metal_forest_rounds_) {
      for (const int c : trained) {
        round.trees[static_cast<size_t>(c)] = std::move(trees[next++]);
      }
    }
    return true;
  }

  struct MetalForestRound {
    std::vector<std::unique_ptr<Tree>> trees;
    std::vector<int> slots;
    const data_size_t* bag = nullptr;
    data_size_t bag_cnt = 0;
    int first_job = -1;
    bool has_bag_snapshot = false;
    int prev_bag_idx = -1;
    std::vector<Random> pre_bag_rands;
    int pre_bag_rands_seed = 0;
    data_size_t pre_bag_cnt = 0;
    bool pre_need_re_bagging = false;
    bool pre_need_release_bag = false;
  };
  std::unique_ptr<MetalForestTrainer> metal_forest_trainer_;
  std::deque<MetalForestRound> metal_forest_rounds_;
  std::vector<std::vector<data_size_t>> metal_forest_bags_;
  SampleStrategy::BaggingStateSnapshot metal_forest_initial_snap_;
  #endif  // USE_METAL

  std::vector<score_t> tmp_grad_;
  std::vector<score_t> tmp_hess_;

 protected:
  bool IsBreimanBinaryRF() const { return IsBreimanBinaryRF(*config_); }

  bool IsBreimanBinaryRF(const Config& config) const {
    return config.rf_breiman_leaves && num_tree_per_iteration_ == 1 &&
           (config.objective == std::string("binary") || config.objective == std::string("binary_logloss")) &&
           config.focal_gamma <= 0.0 && config.focal_alpha < 0.0 &&
           config.asl_gamma_neg <= 0.0 && config.binary_pos_margin <= 0.0;
  }

  /*! \brief whether CUDAForestTrainer may grow this forest's trees as one small batch */
  bool ForestAllowsSmallBatch(const Config& config) const {
    if (objective_function_ != nullptr && objective_function_->IsRenewTreeOutput()) {
      return false;
    }
    #ifdef USE_CUDA
    if (IsBreimanBinaryRF(config)) {
      const CUDAMetadata* cuda_meta =
          (train_data_ != nullptr) ? train_data_->metadata().cuda_metadata() : nullptr;
      const bool has_d_labels = (cuda_meta != nullptr && cuda_meta->cuda_label() != nullptr);
      const bool has_weights = (train_data_ != nullptr && train_data_->metadata().weights() != nullptr);
      const bool weights_ready = !has_weights || (cuda_meta != nullptr && cuda_meta->cuda_weights() != nullptr);
      return has_d_labels && weights_ready && Network::num_machines() <= 1;
    }
    #endif  // USE_CUDA
    return !IsBreimanBinaryRF(config);
  }

  const Dataset* BreimanLabelDataset() const {
    return (unviewed_train_data_ != nullptr) ? unviewed_train_data_ : train_data_;
  }

  void EnsureBreimanStats() const {
    const Dataset* label_ds = BreimanLabelDataset();
    const label_t* labels = label_ds->metadata().label();
    const label_t* weights = label_ds->metadata().weights();
    const uint8_t* base_rm = (data_sample_strategy_ != nullptr) ? data_sample_strategy_->host_row_mult() : nullptr;
    const uint64_t field_version = label_ds->field_version();
    // Cache class weights and weighted training positive rate once per
    // (label_ds, field_version, base_rm, is_unbalance, scale_pos_weight)
    // so we neither recount all n rows per tree nor depend on boost_from_average / init_scores_.
    if (!breiman_stats_cached_ || breiman_stats_rm_ptr_ != base_rm || breiman_stats_data_ != label_ds ||
        breiman_stats_field_version_ != field_version ||
        breiman_stats_unbal_ != config_->is_unbalance || breiman_stats_spw_ != config_->scale_pos_weight) {
      double w_neg = 1.0;
      double w_pos = 1.0;
      double sum_pos = 0.0;
      double sum_neg = 0.0;
      double cnt_pos = 0.0;
      double cnt_neg = 0.0;
      if (labels != nullptr) {
        for (data_size_t i = 0; i < num_data_; ++i) {
          const uint8_t rm = (base_rm != nullptr) ? base_rm[i] : 1u;
          if (rm == 0u) continue;
          double w = (weights != nullptr) ? static_cast<double>(weights[i]) : 1.0;
          if (rm > 1u) w *= static_cast<double>(rm);
          if (labels[i] > 0) {
            cnt_pos += 1.0;
            sum_pos += w;
          } else {
            cnt_neg += 1.0;
            sum_neg += w;
          }
        }
      }
      if (Network::num_machines() > 1) {
        std::vector<double> global_stats = {sum_pos, sum_neg, cnt_pos, cnt_neg};
        global_stats = Network::GlobalSum(&global_stats);
        sum_pos = global_stats[0];
        sum_neg = global_stats[1];
        cnt_pos = global_stats[2];
        cnt_neg = global_stats[3];
      }
      if (config_->is_unbalance && cnt_pos > 0.0 && cnt_neg > 0.0) {
        if (cnt_pos > cnt_neg) {
          w_neg = cnt_pos / cnt_neg;
        } else {
          w_pos = cnt_neg / cnt_pos;
        }
      }
      w_pos *= static_cast<double>(config_->scale_pos_weight);
      const double wp_num = w_pos * sum_pos;
      const double wp_den = wp_num + w_neg * sum_neg;
      breiman_w_neg_ = w_neg;
      breiman_w_pos_ = w_pos;
      breiman_prior_ = (wp_den > 0.0) ? (wp_num / wp_den) : 0.5;
      breiman_const_class_ = (cnt_pos <= 0.0 || cnt_neg <= 0.0);
      breiman_stats_rm_ptr_ = base_rm;
      breiman_stats_data_ = label_ds;
      breiman_stats_field_version_ = field_version;
      breiman_stats_unbal_ = config_->is_unbalance;
      breiman_stats_spw_ = config_->scale_pos_weight;
      breiman_stats_cached_ = true;
    }
  }

  void ApplyBreimanBinaryRFLeaves(TreeLearner* learner, Tree* tree, int /*cur_tree_id*/,
                                  const data_size_t* bag_indices, data_size_t bag_cnt, bool grown) const {
    if (tree == nullptr || tree->num_leaves() <= 0) {
      return;
    }
    const Dataset* label_ds = BreimanLabelDataset();
    const label_t* labels = label_ds->metadata().label();
    const label_t* weights = label_ds->metadata().weights();
    const uint8_t* eff_rm = nullptr;
    const uint8_t* cuda_eff_rm = nullptr;
    if (data_sample_strategy_ != nullptr) {
      #ifdef USE_CUDA
      if (tree->is_cuda_tree() || learner->IsWideColParallelMode()) {
        cuda_eff_rm = data_sample_strategy_->effective_cuda_row_mult();
      }
      #endif  // USE_CUDA
      if (cuda_eff_rm == nullptr) {
        eff_rm = data_sample_strategy_->effective_host_row_mult();
      }
    }
    EnsureBreimanStats();
    const double sig = static_cast<double>(config_->sigmoid);
    if (!grown) {
      const double bp = std::min(1.0 - 1e-6, std::max(1e-6, breiman_prior_));
      const double inv_sig = (std::fabs(sig) > kEpsilon) ? (1.0 / sig) : 1.0;
      tree->SetLeafOutput(0, std::log(bp / (1.0 - bp)) * inv_sig);
      #ifdef USE_CUDA
      if (tree->is_cuda_tree()) {
        static_cast<CUDATree*>(tree)->SyncLeafOutputFromHostToCUDA();
      }
      #endif  // USE_CUDA
      return;
    }
    learner->RenewTreeOutputBreimanBinary(
        tree, labels, weights, eff_rm, breiman_prior_, config_->rf_leaf_smoothing,
        sig, breiman_w_neg_, breiman_w_pos_, num_data_, bag_indices, bag_cnt, cuda_eff_rm,
        &label_ds->metadata());
    tree->RecomputeInternalValuesFromLeaves();
  }

  mutable bool breiman_stats_cached_ = false;
  mutable const uint8_t* breiman_stats_rm_ptr_ = nullptr;
  mutable const Dataset* breiman_stats_data_ = nullptr;
  mutable uint64_t breiman_stats_field_version_ = 0;
  mutable bool breiman_stats_unbal_ = false;
  mutable double breiman_stats_spw_ = 1.0;
  mutable double breiman_w_neg_ = 1.0;
  mutable double breiman_w_pos_ = 1.0;
  mutable double breiman_prior_ = 0.5;
  mutable bool breiman_const_class_ = false;
  mutable std::vector<double> rf_const_class_scores_;
  mutable std::vector<uint8_t> rf_const_class_valid_;

  void InvalidateRFConstClassCache() const {
    rf_const_class_scores_.clear();
    rf_const_class_valid_.clear();
  }

  #ifdef USE_CUDA
  void ResetOwnGrowthSlots(const Config* config) override {
    if (forest_trainer_ == nullptr) {
      return;
    }
    // slots that the new config has no use for are not resized first: that could fail a valid reset
    if (!ForestGrowthUsable(config) || forest_trainer_->allow_small_batch() != ForestAllowsSmallBatch(*config)) {
      forest_trainer_.reset();
      return;
    }
    forest_trainer_->ResetConfig(config);
  }

  void OnFailedReset(const bool restored) override {
    // Taking the kept config back does not restore what a learner redid for the new one (rounding residuals, sampler
    // positions), and with forest slots later trees depend on those of several learners: no further tree is trained
    if (!restored || forest_trainer_ != nullptr) {
      forest_trainer_.reset();
      forest_reset_failed_ = true;
    }
  }
  #endif  // USE_CUDA

  void InvalidateConstClassCache() override {
    InvalidateRFConstClassCache();
    breiman_stats_cached_ = false;
  }

  double RFConstClassScore(int class_id) const {
    if (objective_function_ == nullptr) {
      return 0.0;
    }
    if (class_id >= 0) {
      const size_t idx = static_cast<size_t>(class_id);
      if (idx >= rf_const_class_valid_.size()) {
        rf_const_class_scores_.resize(idx + 1, 0.0);
        rf_const_class_valid_.resize(idx + 1, 0u);
      }
      if (!rf_const_class_valid_[idx]) {
        rf_const_class_scores_[idx] = ComputeAutomaticInitialScore(class_id);
        rf_const_class_valid_[idx] = 1u;
      }
      return rf_const_class_scores_[idx];
    }
    return ComputeAutomaticInitialScore(class_id);
  }

  double ConstantClassScore(int class_id) const override {
    return RFConstClassScore(class_id);
  }

 protected:
  double RefitTreeBias(int tree_id) const override {
    if (IsBreimanBinaryRF()) {
      return 0.0;
    }
    return (tree_id >= 0 && static_cast<size_t>(tree_id) < init_scores_.size()) ? init_scores_[tree_id] : 0.0;
  }

  bool ApplyRefitTreePostProcess(const Tree* old_tree, Tree* new_tree, int tree_id) override {
    if (new_tree == nullptr || new_tree->num_leaves() <= 0) {
      return false;
    }
    const bool skipped_class =
        (tree_id >= 0 && static_cast<size_t>(tree_id) < class_need_train_.size() && !class_need_train_[tree_id]);
    const bool breiman = IsBreimanBinaryRF();
    if (!breiman && !skipped_class) {
      if (objective_function_ != nullptr && objective_function_->IsRenewTreeOutput() &&
          !new_tree->is_linear() && new_tree->num_leaves() >= 1 && config_->refit_decay_rate < 1.0) {
        const double pred = RefitTreeBias(tree_id);
        auto residual_getter = [pred](const label_t* lbl, int i) { return static_cast<double>(lbl[i]) - pred; };
        const double* renew_score = train_score_updater_->score();
        const uint8_t* base_rm = (data_sample_strategy_ != nullptr) ? data_sample_strategy_->host_row_mult() : nullptr;
        const uint8_t* cuda_base_rm = nullptr;
        #ifdef USE_CUDA
        if (boosting_on_gpu_) {
          const size_t offset = static_cast<size_t>(tree_id) * static_cast<size_t>(num_data_);
          CHECK_GE(cuda_init_score_.Size(), offset + static_cast<size_t>(num_data_));
          renew_score = cuda_init_score_.RawData() + offset;
          if (data_sample_strategy_ != nullptr) {
            cuda_base_rm = data_sample_strategy_->cuda_row_mult();
          }
        }
        #endif  // USE_CUDA
        RenewRefitTreeOutputs(old_tree, new_tree, tree_id, config_->refit_decay_rate, renew_score, residual_getter,
                              /*allow_single_leaf=*/true, base_rm, cuda_base_rm);
      }
      return false;
    }
    if (breiman) {
      EnsureBreimanStats();
    }
    const double d = config_->refit_decay_rate;
    const bool const_class = skipped_class || (breiman && breiman_const_class_);
    if (const_class) {
      // Mirror RF::TrainOneIter constant-class handling: an absent or single-class output carries
      // its active-row constant score across refit rather than fitting a step on stale gradients.
      const double const_val = RFConstClassScore(tree_id);
      for (int leaf = 0; leaf < new_tree->num_leaves(); ++leaf) {
        new_tree->SetLeafOutput(leaf, d * old_tree->LeafOutput(leaf) + (1.0 - d) * const_val);
      }
      #ifdef USE_CUDA
      if (new_tree->is_cuda_tree()) {
        static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
      }
      #endif  // USE_CUDA
      return true;
    }
    const label_t* labels = train_data_->metadata().label();
    const label_t* weights = train_data_->metadata().weights();
    const uint8_t* base_rm = (data_sample_strategy_ != nullptr) ? data_sample_strategy_->host_row_mult() : nullptr;
    const uint8_t* cuda_base_rm = nullptr;
    #ifdef USE_CUDA
    if (new_tree->is_cuda_tree() && data_sample_strategy_ != nullptr) {
      cuda_base_rm = data_sample_strategy_->cuda_row_mult();
    }
    #endif  // USE_CUDA
    const double sig = static_cast<double>(config_->sigmoid);
    tree_learner_->RenewTreeOutputBreimanBinary(
        new_tree, labels, weights, (cuda_base_rm != nullptr) ? nullptr : base_rm,
        breiman_prior_, config_->rf_leaf_smoothing, sig, breiman_w_neg_, breiman_w_pos_,
        num_data_, nullptr, num_data_, cuda_base_rm);
    if (d != 0.0) {
      for (int leaf = 0; leaf < new_tree->num_leaves(); ++leaf) {
        const double old_out = old_tree->LeafOutput(leaf);
        const double breiman_out = new_tree->LeafOutput(leaf);
        new_tree->SetLeafOutput(leaf, d * old_out + (1.0 - d) * breiman_out);
      }
      #ifdef USE_CUDA
      if (new_tree->is_cuda_tree()) {
        static_cast<CUDATree*>(new_tree)->SyncLeafOutputFromHostToCUDA();
      }
      #endif  // USE_CUDA
    }
    return true;
  }

  /*! \brief Refuse to train or change the model after a failed reset (see OnFailedReset) */
  void CheckNoFailedReset() const {
    #ifdef USE_CUDA
    if (forest_reset_failed_) {
      Log::Fatal("A failed parameter reset left the random forest unable to train or change its model; "
                 "create a new Booster to continue");
    }
    #endif  // USE_CUDA
  }

  /*! \brief A forest of merged forests is a sum with weights of its own, to which no averaged tree can be added. */
  void CheckCanAddTrees() const {
    if (!average_output_) {
      Log::Fatal("Cannot train more trees with boosting=rf on a model that adds its trees, such as merged forests. "
                 "Continue training of the forests before you merge them.");
    }
  }

  void BeginRefitTrees() override {
    refits_merged_forest_ = !average_output_ && config_->refit_decay_rate < 1.0;  // a rate of 1 keeps every tree
    if (refits_merged_forest_ && !HasForestTreeScales()) {
      Log::Fatal("Cannot refit this model with boosting=rf and refit_decay_rate < 1: it adds its trees instead of "
                 "averaging them, and does not say how its forests were merged. Models merged by Falcata before 1.5.0 "
                 "and compressed models do not say it. Merge the forests again, or refit them before you merge them.");
    }
  }

  /*! \brief Turn a tree of merged forests back into that of its forest. FinishRefitTree merges it again. */
  std::unique_ptr<Tree> TreeToRefit(int model_index) const override {
    if (!refits_merged_forest_) {
      return nullptr;
    }
    const ForestTreeScale& merged = forest_tree_scales_[static_cast<size_t>(model_index)];
    std::unique_ptr<Tree> tree(new Tree(*models_[model_index]));
    if (merged.bias != 0.0) {
      tree->AddBias(-merged.bias);
    }
    tree->Shrinkage(1.0 / merged.scale);
    tree->AddBias(0.0);  // the shrinkage of a forest's tree is 1
    return tree;
  }

  void FinishRefitTree(Tree* new_tree, int model_index) const override {
    if (!refits_merged_forest_) {
      return;
    }
    const ForestTreeScale& merged = forest_tree_scales_[static_cast<size_t>(model_index)];
    new_tree->Shrinkage(merged.scale);
    if (merged.bias != 0.0) {
      new_tree->AddBias(merged.bias);
    }
  }

  bool refits_merged_forest_ = false;

  void FinalizeRefitTrees(int num_iterations) override {
    if (average_output_ && num_iterations > 1) {
      const double scale = 1.0 / static_cast<double>(num_iterations);
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        ScaleTreeScore(train_score_updater_.get(), cur_tree_id, scale);
        for (auto& score_updater : valid_score_updater_) {
          ScaleTreeScore(score_updater.get(), cur_tree_id, scale);
        }
      }
    }
  }

  double RFInitScore(int class_id) const {
    if (objective_function_ == nullptr) {
      return 0.0;
    }
    const Config* active_config = ActiveResetConfig();
    const bool has_init = (train_score_updater_ != nullptr && train_score_updater_->has_init_score());
    if (!has_init && active_config != nullptr &&
        (active_config->boost_from_average || (train_data_ != nullptr && train_data_->num_features() == 0))) {
      double init_score = ComputeAutomaticInitialScore(class_id);
      if (std::fabs(init_score) > kEpsilon) {
        Log::Info("Start boosting from score %f", init_score);
        return init_score;
      }
    }
    return 0.0;
  }

  std::vector<double> init_scores_;
  /*! \brief CPU vector-leaf trees only: init_scores_ per row, the residual base of leaf renewal */
  std::vector<double> host_init_score_;
  bool has_boosting_state_ = false;
  bool last_boosting_boost_from_average_ = false;
  uint64_t last_boosting_field_version_ = 0;

 private:
  /*! \brief Trees not yet added to the train score, oldest first (rf_lazy_train_score) */
  mutable std::vector<DeferredTrainTree> deferred_train_trees_;
  /*! \brief Whether the train score was read during training (rf_lazy_train_score: then no more deferral) */
  mutable bool train_score_read_ = false;
  #ifdef USE_CUDA
  /*! \brief The init score of every row and class on the device: the residual base of leaf renewal with the
   * device objective (rf_device_objective), only for the objectives that renew */
  CUDAVector<double> cuda_init_score_;
  #endif  // USE_CUDA
};

}  // namespace Falcata
#endif  // FALCATA_SRC_BOOSTING_RF_HPP_
