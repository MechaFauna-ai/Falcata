/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_DART_HPP_
#define FALCATA_SRC_BOOSTING_DART_HPP_

#include <Falcata/boosting.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gbdt.h"
#include "score_updater.hpp"
#ifdef USE_CUDA
#include "cuda/cuda_dart.hpp"
#endif  // USE_CUDA

namespace Falcata {
/*!
* \brief DART algorithm implementation. including Training, prediction, bagging.
*/
class DART: public GBDT {
 public:
  /*!
  * \brief Constructor
  */
  DART() : GBDT() { }
  /*!
  * \brief Destructor
  */
  ~DART() { }
  /*!
  * \brief Initialization logic
  * \param config Config for boosting
  * \param train_data Training data
  * \param objective_function Training objective function
  * \param training_metrics Training metrics
  * \param output_model_filename Filename of output model
  */
  void Init(const Config* config, const Dataset* train_data,
            const ObjectiveFunction* objective_function,
            const std::vector<const Metric*>& training_metrics) override {
    GBDT::Init(config, train_data, objective_function, training_metrics);
    random_for_drop_ = Random(config_->drop_seed);
    drop_rng_before_ = random_for_drop_;
    sum_weight_ = 0.0f;
    dart_norm_history_.clear();
    dart_norm_history_base_iter_ = 0;
    has_pending_drop_ = false;
#ifdef USE_CUDA
    InitCUDADartCaches();
#endif  // USE_CUDA
  }

  void ResetTrainingData(const Dataset* train_data, const ObjectiveFunction* objective_function,
                         const std::vector<const Metric*>& training_metrics) override {
    GBDT::ResetTrainingData(train_data, objective_function, training_metrics);
#ifdef USE_CUDA
    InitCUDADartCaches();
#endif  // USE_CUDA
  }

  void AddValidDataset(const Dataset* valid_data,
                       const std::vector<const Metric*>& valid_metrics) override {
    GBDT::AddValidDataset(valid_data, valid_metrics);
#ifdef USE_CUDA
    if (UseCUDADartCache()) {
      auto cache = std::unique_ptr<CUDADartLeafCache>(new CUDADartLeafCache());
      cache->Init(valid_data->num_data(), 256ULL << 20);
      cuda_valid_caches_.push_back(std::move(cache));
    }
#endif  // USE_CUDA
  }

  void ResetConfig(const Config* config) override {
    const int old_drop_seed = config_->drop_seed;
    GBDT::ResetConfig(config);
    // sum_weight_ is the total weight of the trees already in the model (tree_weight_ keeps them): zeroing it made
    // the next DroppingTrees divide by zero, so every tree got an infinite drop probability and up to max_drop trees
    // were dropped whatever drop_rate. The drop stream restarts only for a new drop_seed, so a reset that changes
    // nothing leaves the trees grown after it unchanged.
    if (config_->drop_seed != old_drop_seed) {
      random_for_drop_ = Random(config_->drop_seed);
    }
  }

  /*!
  * \brief one training iteration
  */
  bool TrainOneIter(const score_t* gradient, const score_t* hessian) override {
#ifdef USE_CUDA
    InvalidateCUDADartCachesFrom(models_.size());
#endif  // USE_CUDA
    is_update_score_cur_iter_ = false;
    bool ret = GBDT::TrainOneIter(gradient, hessian);
    if (ret) {
      // No tree was added (no leaf met the split requirements), so Normalize does not run. Undo this iteration's
      // drop: the dropped trees were negated (Shrinkage(-1)) and taken out of the training score, and left like that
      // they would stay negated in the model.
      RestoreDroppedTrees();
      // a stump-only FIRST iteration is kept and counted in iter_ (GBDT::TrainOneIter), so it
      // needs its weight too: DroppingTrees indexes tree_weight_ by iteration
      if (!config_->uniform_drop && static_cast<int>(tree_weight_.size()) < iter_) {
        tree_weight_.push_back(shrinkage_rate_);
        sum_weight_ += shrinkage_rate_;
      }
      if (dart_norm_history_base_iter_ + static_cast<int>(dart_norm_history_.size()) < iter_) {
        DartNormStep step;
        step.rng_before = drop_rng_before_;
        step.sum_weight_before = sum_weight_before_;
        dart_norm_history_.push_back(std::move(step));
      }
      return ret;
    }
    // normalize
    const double sum_w_before = sum_weight_;
    const double applied_dart_scale = Normalize();
    DartNormStep step;
    step.dropped_iters = drop_index_;
    step.scale_factor = applied_dart_scale;
    step.rng_before = drop_rng_before_;
    step.sum_weight_before = sum_w_before;
    dart_norm_history_.push_back(std::move(step));
    if (!config_->uniform_drop) {
      tree_weight_.push_back(shrinkage_rate_);
      sum_weight_ += shrinkage_rate_;
    }
    return false;
  }

  /*!
  * \brief Get current training score
  * \param out_len length of returned score
  * \return training score
  */
  const double* GetTrainingScore(int64_t* out_len) override {
    if (!is_update_score_cur_iter_) {
      // only drop one time in one iteration
      DroppingTrees();
      is_update_score_cur_iter_ = true;
    }
    *out_len = static_cast<int64_t>(train_score_updater_->num_data()) * num_class_;
    return train_score_updater_->score();
  }

  bool EvalAndCheckEarlyStopping() override {
    GBDT::OutputMetric(iter_);
    return false;
  }

  bool HasPrefixTreeRescaling(int target_iteration) const override {
    if (GBDT::HasPrefixTreeRescaling(target_iteration)) {
      return true;
    }
    if (target_iteration < 0 || num_tree_per_iteration_ <= 0) {
      return false;
    }
    const int cur_total_iter = GetCurrentIteration();
    if (target_iteration >= cur_total_iter || target_iteration < num_init_iteration_) {
      return false;
    }
    const int new_iter = target_iteration - num_init_iteration_;
    const size_t hist_start =
        (new_iter > dart_norm_history_base_iter_) ? static_cast<size_t>(new_iter - dart_norm_history_base_iter_) : 0;
    for (size_t it = hist_start; it < dart_norm_history_.size(); ++it) {
      const auto& step = dart_norm_history_[it];
      if (step.scale_factor != 1.0 && !step.dropped_iters.empty()) {
        for (int d : step.dropped_iters) {
          if (d < target_iteration) {
            return true;
          }
        }
      }
    }
    return false;
  }

  bool ComputeExtraPrefixScale(size_t start_model, size_t end_model,
                               std::vector<double>* out_scales) const override {
    if (start_model != 0 || num_tree_per_iteration_ <= 0 || dart_norm_history_.empty()) {
      return false;
    }
    const size_t per_iter = static_cast<size_t>(num_tree_per_iteration_);
    const int end_iter = static_cast<int>(end_model / per_iter);
    const int cur_total_iter = GetCurrentIteration();
    if (end_iter >= cur_total_iter || end_iter < num_init_iteration_) {
      return false;
    }
    const int new_iter = end_iter - num_init_iteration_;
    const size_t hist_start =
        (new_iter > dart_norm_history_base_iter_) ? static_cast<size_t>(new_iter - dart_norm_history_base_iter_) : 0;
    std::vector<double> log_undo(static_cast<size_t>(end_iter), 0.0);
    bool any = false;
    for (size_t it = hist_start; it < dart_norm_history_.size(); ++it) {
      const auto& step = dart_norm_history_[it];
      if (step.scale_factor > 0.0 && step.scale_factor != 1.0 && !step.dropped_iters.empty()) {
        const double neg_log = -std::log(step.scale_factor);
        for (int d : step.dropped_iters) {
          if (d >= 0 && d < end_iter) {
            log_undo[static_cast<size_t>(d)] += neg_log;
            any = true;
          }
        }
      }
    }
    if (!any) {
      return false;
    }
    out_scales->assign(end_model, 1.0);
    for (int d = 0; d < end_iter; ++d) {
      if (log_undo[static_cast<size_t>(d)] != 0.0) {
        const double factor = std::exp(log_undo[static_cast<size_t>(d)]);
        for (size_t c = 0; c < per_iter; ++c) {
          (*out_scales)[static_cast<size_t>(d) * per_iter + c] = factor;
        }
      }
    }
    return true;
  }

  bool HasPendingDartDrop() const override {
    return has_pending_drop_;
  }

  void RestorePendingDartDropModels() override {
    if (!has_pending_drop_) {
      return;
    }
#ifdef USE_CUDA
    struct ScopedDartPendingDropCUDAGuard {
      int prev_dev = -1;
      bool switched = false;
      explicit ScopedDartPendingDropCUDAGuard(int target_dev) {
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess) {
          prev_dev = cur;
        }
        if (cur != target_dev) {
          CUDASUCCESS_OR_FATAL(cudaSetDevice(target_dev));
          switched = true;
        }
      }
      ~ScopedDartPendingDropCUDAGuard() noexcept {
        if (switched && prev_dev >= 0) {
          (void)cudaSetDevice(prev_dev);
        }
      }
    };
    std::unique_ptr<ScopedDartPendingDropCUDAGuard> cuda_guard;
    for (auto i : drop_index_) {
      const size_t base = static_cast<size_t>(i) * static_cast<size_t>(num_tree_per_iteration_);
      if (base < models_.size() && models_[base]->is_cuda_tree()) {
        cuda_guard.reset(new ScopedDartPendingDropCUDAGuard(cuda_device_id_));
        break;
      }
    }
#endif  // USE_CUDA
    for (auto i : drop_index_) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        const size_t curr_tree = static_cast<size_t>(i) * static_cast<size_t>(num_tree_per_iteration_) +
                                 static_cast<size_t>(cur_tree_id);
        if (curr_tree < models_.size()) {
          models_[curr_tree]->Shrinkage(-1.0);
          ApplyInitBiasToTree(curr_tree, 1.0);
        }
      }
    }
    if (!drop_index_.empty()) {
      InvalidateFlatForest();
    }
    drop_index_.clear();
    has_pending_drop_ = false;
    is_update_score_cur_iter_ = false;
  }

  bool HasLastIterDartNormalization() const override {
    return !dart_norm_history_.empty() &&
           dart_norm_history_base_iter_ + static_cast<int>(dart_norm_history_.size()) == iter_ &&
           dart_norm_history_.back().scale_factor != 1.0 && !dart_norm_history_.back().dropped_iters.empty();
  }

  void ReverseDartNormalizationForPrefix(int target_iteration) override {
    const int new_iter_int = target_iteration - num_init_iteration_;
    const size_t new_iter = static_cast<size_t>(new_iter_int);
    const size_t per_iter = static_cast<size_t>(num_tree_per_iteration_);
    const size_t hist_start =
        (new_iter_int > dart_norm_history_base_iter_)
            ? static_cast<size_t>(new_iter_int - dart_norm_history_base_iter_)
            : 0;
    std::vector<double> log_undo(static_cast<size_t>(target_iteration), 0.0);
    bool any_undo = false;
    for (size_t it = hist_start; it < dart_norm_history_.size(); ++it) {
      const auto& step = dart_norm_history_[it];
      if (step.scale_factor > 0.0 && step.scale_factor != 1.0 && !step.dropped_iters.empty()) {
        const double neg_log = -std::log(step.scale_factor);
        for (int d : step.dropped_iters) {
          if (d >= 0 && d < target_iteration) {
            log_undo[static_cast<size_t>(d)] += neg_log;
            any_undo = true;
          }
        }
      }
    }
    if (any_undo) {
#ifdef USE_CUDA
      struct ScopedDartCUDADeviceGuard {
        int prev_dev = -1;
        bool switched = false;
        explicit ScopedDartCUDADeviceGuard(int target_dev) {
          int cur = -1;
          if (cudaGetDevice(&cur) == cudaSuccess) {
            prev_dev = cur;
          }
          if (cur != target_dev) {
            CUDASUCCESS_OR_FATAL(cudaSetDevice(target_dev));
            switched = true;
          }
        }
        ~ScopedDartCUDADeviceGuard() noexcept {
          if (switched && prev_dev >= 0) {
            (void)cudaSetDevice(prev_dev);
          }
        }
      };
      std::unique_ptr<ScopedDartCUDADeviceGuard> cuda_guard;
      for (int d = 0; d < target_iteration; ++d) {
        if (log_undo[static_cast<size_t>(d)] != 0.0 &&
            models_[static_cast<size_t>(d) * per_iter]->is_cuda_tree()) {
          cuda_guard.reset(new ScopedDartCUDADeviceGuard(cuda_device_id_));
          break;
        }
      }
#endif  // USE_CUDA
      for (int d = 0; d < target_iteration; ++d) {
        if (log_undo[static_cast<size_t>(d)] != 0.0) {
          const double factor = std::exp(log_undo[static_cast<size_t>(d)]);
          for (size_t c = 0; c < per_iter; ++c) {
            const size_t curr_tree = static_cast<size_t>(d) * per_iter + c;
            models_[curr_tree]->Shrinkage(factor);
            RestoreInitBiasAfterScale(curr_tree, factor);
          }
          if (config_ != nullptr && !config_->uniform_drop && d >= num_init_iteration_) {
            const size_t tw_idx = static_cast<size_t>(d - num_init_iteration_);
            if (tw_idx < tree_weight_.size()) {
              tree_weight_[tw_idx] *= factor;
            }
          }
        }
      }
    }
    bool restored_sum_weight = false;
    if (new_iter_int >= dart_norm_history_base_iter_ && hist_start < dart_norm_history_.size()) {
      random_for_drop_ = dart_norm_history_[hist_start].rng_before;
      sum_weight_ = dart_norm_history_[hist_start].sum_weight_before;
      restored_sum_weight = true;
      dart_norm_history_.resize(hist_start);
    } else if (new_iter_int < dart_norm_history_base_iter_) {
      dart_norm_history_.clear();
      dart_norm_history_base_iter_ = new_iter_int;
    }
    if (config_ != nullptr && !config_->uniform_drop) {
      if (tree_weight_.size() > new_iter) {
        tree_weight_.resize(new_iter);
      }
      if (!restored_sum_weight) {
        double recomputed_sum = 0.0;
        for (double w : tree_weight_) {
          recomputed_sum += w;
        }
        sum_weight_ = recomputed_sum;
      }
    }
  }

  void RollbackOneIter() override {
    if (iter_ <= 0) {
      return;
    }
    if (has_pending_drop_) {
      RestoreDroppedTrees();
      is_update_score_cur_iter_ = false;
    }
    if (HasLastIterDartNormalization()) {
      RollbackToIteration(GetCurrentIteration() - 1);
      return;
    }
    GBDT::RollbackOneIter();
    if (iter_ >= dart_norm_history_base_iter_) {
      const size_t hist_idx = static_cast<size_t>(iter_ - dart_norm_history_base_iter_);
      if (dart_norm_history_.size() > hist_idx) {
        random_for_drop_ = dart_norm_history_[hist_idx].rng_before;
        dart_norm_history_.resize(hist_idx);
      }
    } else {
      dart_norm_history_.clear();
      dart_norm_history_base_iter_ = iter_;
    }
    if (!config_->uniform_drop && tree_weight_.size() > static_cast<size_t>(iter_)) {
      while (tree_weight_.size() > static_cast<size_t>(iter_)) {
        sum_weight_ -= tree_weight_.back();
        tree_weight_.pop_back();
      }
      if (sum_weight_ < 0.0) {
        sum_weight_ = 0.0;
      }
    }
#ifdef USE_CUDA
    InvalidateCUDADartCachesFrom(models_.size());
#endif  // USE_CUDA
  }

  void RollbackToIteration(int target_iteration) override {
    ValidateRollbackPrerequisites(target_iteration);
    const int cur_total_iter = GetCurrentIteration();
    if (target_iteration >= cur_total_iter) {
      return;
    }
    if (has_pending_drop_) {
      RestoreDroppedTrees();
      is_update_score_cur_iter_ = false;
    }
    ReverseDartNormalizationForPrefix(target_iteration);
    GBDT::RollbackToIteration(target_iteration);
    if (target_iteration <= boost_from_average_iter_) {
      boost_from_average_bias_.clear();
      boost_from_average_iter_ = 0;
    }
#ifdef USE_CUDA
    InvalidateCUDADartCachesFrom(models_.size());
#endif  // USE_CUDA
  }

  void ShuffleModels(int start_iter, int end_iter) override {
    GBDT::ShuffleModels(start_iter, end_iter);
    dart_norm_history_.clear();
    dart_norm_history_base_iter_ = iter_;
#ifdef USE_CUDA
    ResetCUDADartCaches();
#endif  // USE_CUDA
  }

  void MergeFrom(const Falcata::Boosting* other) override {
    GBDT::MergeFrom(other);
    dart_norm_history_.clear();
    dart_norm_history_base_iter_ = iter_;
#ifdef USE_CUDA
    ResetCUDADartCaches();
#endif  // USE_CUDA
  }

 protected:
  void OnRefitClearHistory() override {
    dart_norm_history_.clear();
    dart_norm_history_base_iter_ = iter_;
  }

  void OnFirstIterRollback() override {
    if (config_ != nullptr) {
      random_for_drop_ = Random(config_->drop_seed);
      drop_rng_before_ = random_for_drop_;
    }
    sum_weight_ = 0.0f;
    tree_weight_.clear();
    drop_index_.clear();
    dart_norm_history_.clear();
    dart_norm_history_base_iter_ = 0;
    has_pending_drop_ = false;
    is_update_score_cur_iter_ = false;
  }

  /*!
  * \brief select dropped tree indices and compute shrinkage_rate_ for this iteration
  */
  void SelectDroppedTrees() {
    drop_rng_before_ = random_for_drop_;
    sum_weight_before_ = sum_weight_;
    drop_index_.clear();
    bool is_skip = random_for_drop_.NextFloat() < config_->skip_drop;
    // select dropping tree indices based on drop_rate and tree weights
    if (!is_skip) {
      double drop_rate = config_->drop_rate;
      if (!config_->uniform_drop) {
        double inv_average_weight = static_cast<double>(tree_weight_.size()) / sum_weight_;
        if (config_->max_drop > 0) {
          drop_rate = std::min(drop_rate, config_->max_drop * inv_average_weight / sum_weight_);
        }
        for (int i = 0; i < iter_; ++i) {
          if (random_for_drop_.NextFloat() < drop_rate * tree_weight_[i] * inv_average_weight) {
            drop_index_.push_back(num_init_iteration_ + i);
            if (drop_index_.size() >= static_cast<size_t>(config_->max_drop)) {
              break;
            }
          }
        }
      } else {
        if (config_->max_drop > 0) {
          drop_rate = std::min(drop_rate, config_->max_drop / static_cast<double>(iter_));
        }
        for (int i = 0; i < iter_; ++i) {
          if (random_for_drop_.NextFloat() < drop_rate) {
            drop_index_.push_back(num_init_iteration_ + i);
            if (drop_index_.size() >= static_cast<size_t>(config_->max_drop)) {
              break;
            }
          }
        }
      }
    }
    if (!config_->xgboost_dart_mode) {
      shrinkage_rate_ = config_->learning_rate / (1.0f + static_cast<double>(drop_index_.size()));
    } else {
      if (drop_index_.empty()) {
        shrinkage_rate_ = config_->learning_rate;
      } else {
        shrinkage_rate_ = config_->learning_rate / (config_->learning_rate + static_cast<double>(drop_index_.size()));
      }
    }
  }

  bool TreeHasInitBias(size_t curr_tree) const {
    if (boost_from_average_bias_.empty() || boost_from_average_iter_ < 0) {
      return false;
    }
    const size_t bias_iter = static_cast<size_t>(boost_from_average_iter_);
    if (vector_leaf_mode_) {
      if (curr_tree != bias_iter) {
        return false;
      }
      for (double b : boost_from_average_bias_) {
        if (std::fabs(b) > kEpsilon) {
          return true;
        }
      }
      return false;
    }
    const size_t per_iter = static_cast<size_t>(num_tree_per_iteration_);
    const size_t base = bias_iter * per_iter;
    if (curr_tree < base || curr_tree >= base + per_iter) {
      return false;
    }
    const size_t out_idx = curr_tree - base;
    return out_idx < boost_from_average_bias_.size() &&
           std::fabs(boost_from_average_bias_[out_idx]) > kEpsilon;
  }

  void ApplyInitBiasToTree(size_t curr_tree, double sign) {
    if (!TreeHasInitBias(curr_tree)) {
      return;
    }
    const double prev_shrink = models_[curr_tree]->shrinkage();
    if (vector_leaf_mode_) {
      std::vector<double> delta(boost_from_average_bias_.size());
      for (size_t k = 0; k < delta.size(); ++k) {
        delta[k] = sign * boost_from_average_bias_[k];
      }
      models_[curr_tree]->AddBiasVec(delta);
    } else {
      const size_t out_idx = curr_tree % static_cast<size_t>(num_tree_per_iteration_);
      models_[curr_tree]->AddBias(sign * boost_from_average_bias_[out_idx]);
    }
    models_[curr_tree]->SetShrinkage(prev_shrink);
  }

  void RestoreInitBiasAfterScale(size_t curr_tree, double factor) {
    if (!TreeHasInitBias(curr_tree)) {
      return;
    }
    const double prev_shrink = models_[curr_tree]->shrinkage();
    if (vector_leaf_mode_) {
      RestoreVectorLeafLazyBias(models_[curr_tree].get(), factor);
    } else {
      const size_t out_idx = curr_tree % static_cast<size_t>(num_tree_per_iteration_);
      models_[curr_tree]->AddBias(boost_from_average_bias_[out_idx] * (1.0 - factor));
    }
    models_[curr_tree]->SetShrinkage(prev_shrink);
  }

  /*!
  * \brief drop trees based on drop_rate
  */
  void DroppingTrees() {
    SelectDroppedTrees();
    // drop trees (keep the starting score added to iteration 0 out of dropout)
    for (auto i : drop_index_) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        const size_t curr_tree = static_cast<size_t>(i) * static_cast<size_t>(num_tree_per_iteration_) +
                                 static_cast<size_t>(cur_tree_id);
        ApplyInitBiasToTree(curr_tree, -1.0);
        models_[curr_tree]->Shrinkage(-1.0);
      }
    }
    ApplyDroppedTreesToTrainScore();
    if (!drop_index_.empty()) {
      InvalidateFlatForest();
      has_pending_drop_ = true;
    }
  }
  /*! \brief undo DroppingTrees: give each dropped tree its weight back and add it to the training score again */
  void RestoreDroppedTrees() {
    for (auto i : drop_index_) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        const size_t curr_tree = static_cast<size_t>(i) * static_cast<size_t>(num_tree_per_iteration_) +
                                 static_cast<size_t>(cur_tree_id);
        models_[curr_tree]->Shrinkage(-1.0);
      }
    }
    ApplyDroppedTreesToTrainScore();
    for (auto i : drop_index_) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        const size_t curr_tree = static_cast<size_t>(i) * static_cast<size_t>(num_tree_per_iteration_) +
                                 static_cast<size_t>(cur_tree_id);
        ApplyInitBiasToTree(curr_tree, 1.0);
      }
    }
    if (!drop_index_.empty()) {
      InvalidateFlatForest();
    }
    drop_index_.clear();
    has_pending_drop_ = false;
  }
  /*!
  * \brief normalize dropped trees
  * NOTE: num_drop_tree(k), learning_rate(lr), shrinkage_rate_ = lr / (k + 1)
  *       step 1: shrink tree to -1 -> drop tree
  *       step 2: shrink tree to k / (k + 1) - 1 from -1, by 1/(k+1)
  *               -> normalize for valid data
  *       step 3: shrink tree to k / (k + 1) from k / (k + 1) - 1, by -k
  *               -> normalize for train data
  *       end with tree weight = (k / (k + 1)) * old_weight
  */
  double Normalize() {
    double k = static_cast<double>(drop_index_.size());
    if (drop_index_.empty()) {
      return 1.0;
    }
    double applied_scale = 1.0;
    if (!config_->xgboost_dart_mode) {
      for (auto i : drop_index_) {
        for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
          auto curr_tree = i * num_tree_per_iteration_ + cur_tree_id;
          models_[curr_tree]->Shrinkage(1.0f / (k + 1.0f));
        }
      }
      ApplyDroppedTreesToValidScores();
      for (auto i : drop_index_) {
        for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
          auto curr_tree = i * num_tree_per_iteration_ + cur_tree_id;
          models_[curr_tree]->Shrinkage(-k);
        }
        if (!config_->uniform_drop) {
          sum_weight_ -= tree_weight_[i - num_init_iteration_] * (1.0f / (k + 1.0f));
          tree_weight_[i - num_init_iteration_] *= (k / (k + 1.0f));
        }
      }
      ApplyDroppedTreesToTrainScore();
      applied_scale = k / (k + 1.0);
    } else {
      for (auto i : drop_index_) {
        for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
          auto curr_tree = i * num_tree_per_iteration_ + cur_tree_id;
          models_[curr_tree]->Shrinkage(shrinkage_rate_);
        }
      }
      ApplyDroppedTreesToValidScores();
      for (auto i : drop_index_) {
        for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
          auto curr_tree = i * num_tree_per_iteration_ + cur_tree_id;
          models_[curr_tree]->Shrinkage(-k / config_->learning_rate);
        }
        if (!config_->uniform_drop) {
          sum_weight_ -= tree_weight_[i - num_init_iteration_] * (1.0f / (k + config_->learning_rate));
          tree_weight_[i - num_init_iteration_] *= (k / (k + config_->learning_rate));
        }
      }
      ApplyDroppedTreesToTrainScore();
      applied_scale = k / (k + config_->learning_rate);
    }
    for (auto i : drop_index_) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        const size_t curr_tree = static_cast<size_t>(i) * static_cast<size_t>(num_tree_per_iteration_) +
                                 static_cast<size_t>(cur_tree_id);
        ApplyInitBiasToTree(curr_tree, 1.0);
      }
    }
    if (!drop_index_.empty()) {
      InvalidateFlatForest();
    }
    has_pending_drop_ = false;
    return applied_scale;
  }

  void UpdateScore(const Tree* tree, const int cur_tree_id) override {
    GBDT::UpdateScore(tree, cur_tree_id);
#ifdef USE_CUDA
    if (UseCUDADartCache() && tree != nullptr && tree->is_cuda_tree()) {
      const CUDATree* cuda_tree = reinterpret_cast<const CUDATree*>(tree);
      const int tree_idx = static_cast<int>(models_.size());
      const int* in_bag_leaf_map =
          (!data_sample_strategy_->is_use_subset() && tree_learner_ != nullptr)
              ? tree_learner_->CUDATrainingLeafMap()
              : nullptr;
      const data_size_t bag_cnt = data_sample_strategy_->bag_data_cnt();
      const data_size_t* bag_idx =
          (bag_cnt < num_data_) ? data_sample_strategy_->cuda_bag_data_indices().RawDataReadOnly() : nullptr;
      cuda_train_cache_->CaptureFromTrainingTree(
          tree_idx, cuda_tree, train_data_, in_bag_leaf_map, bag_idx, bag_cnt);
      for (size_t v = 0; v < valid_score_updater_.size() && v < cuda_valid_caches_.size(); ++v) {
        if (cuda_valid_caches_[v] != nullptr) {
          cuda_valid_caches_[v]->CaptureFromTree(tree_idx, cuda_tree, valid_score_updater_[v]->data());
        }
      }
    }
#endif  // USE_CUDA
  }

  void ApplyDroppedTreesToTrainScore() {
    if (drop_index_.empty()) {
      return;
    }
    const Dataset* prev_updater_data = train_score_updater_->data();
    auto add_tree_on_birth_view = [&](int iter_id, int curr_tree, int cur_tree_id) {
      const Dataset* birth_view = FeatureViewForIteration(iter_id - num_init_iteration_);
      if (birth_view != prev_updater_data) {
        train_score_updater_->SetData(birth_view);
      }
      train_score_updater_->AddScore(models_[curr_tree].get(), cur_tree_id);
      if (birth_view != prev_updater_data) {
        train_score_updater_->SetData(prev_updater_data);
      }
    };
#ifdef USE_CUDA
    double* d_score = UseCUDADartCache() ? train_score_updater_->mutable_cuda_score() : nullptr;
    if (d_score != nullptr) {
      std::vector<int> cached_idx;
      std::vector<const Tree*> cached_trees;
      cached_idx.reserve(drop_index_.size());
      cached_trees.reserve(drop_index_.size());
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        cached_idx.clear();
        cached_trees.clear();
        for (auto i : drop_index_) {
          const int curr_tree = i * num_tree_per_iteration_ + cur_tree_id;
          if (cuda_train_cache_->IsCached(curr_tree, models_[curr_tree]->num_leaves())) {
            cached_idx.push_back(curr_tree);
            cached_trees.push_back(models_[curr_tree].get());
          } else {
            add_tree_on_birth_view(i, curr_tree, cur_tree_id);
          }
        }
        if (!cached_idx.empty()) {
          cuda_train_cache_->ApplyFusedScoreDelta(
              cached_idx, cached_trees, d_score + static_cast<size_t>(cur_tree_id) * num_data_);
        }
      }
      return;
    }
#endif  // USE_CUDA
    for (auto i : drop_index_) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        auto curr_tree = i * num_tree_per_iteration_ + cur_tree_id;
        add_tree_on_birth_view(i, curr_tree, cur_tree_id);
      }
    }
  }

  void ApplyDroppedTreesToValidScores() {
    if (drop_index_.empty() || valid_score_updater_.empty()) {
      return;
    }
#ifdef USE_CUDA
    if (UseCUDADartCache()) {
      std::vector<int> cached_idx;
      std::vector<const Tree*> cached_trees;
      cached_idx.reserve(drop_index_.size());
      cached_trees.reserve(drop_index_.size());
      for (size_t v = 0; v < valid_score_updater_.size(); ++v) {
        double* d_score = valid_score_updater_[v]->mutable_cuda_score();
        CUDADartLeafCache* vcache = (v < cuda_valid_caches_.size()) ? cuda_valid_caches_[v].get() : nullptr;
        if (d_score != nullptr && vcache != nullptr) {
          const data_size_t v_n = valid_score_updater_[v]->num_data();
          for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
            cached_idx.clear();
            cached_trees.clear();
            for (auto i : drop_index_) {
              const int curr_tree = i * num_tree_per_iteration_ + cur_tree_id;
              if (vcache->IsCached(curr_tree, models_[curr_tree]->num_leaves())) {
                cached_idx.push_back(curr_tree);
                cached_trees.push_back(models_[curr_tree].get());
              } else {
                valid_score_updater_[v]->AddScore(models_[curr_tree].get(), cur_tree_id);
              }
            }
            if (!cached_idx.empty()) {
              vcache->ApplyFusedScoreDelta(
                  cached_idx, cached_trees, d_score + static_cast<size_t>(cur_tree_id) * v_n);
            }
          }
        } else {
          for (auto i : drop_index_) {
            for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
              auto curr_tree = i * num_tree_per_iteration_ + cur_tree_id;
              valid_score_updater_[v]->AddScore(models_[curr_tree].get(), cur_tree_id);
            }
          }
        }
      }
      return;
    }
#endif  // USE_CUDA
    for (auto i : drop_index_) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        auto curr_tree = i * num_tree_per_iteration_ + cur_tree_id;
        for (auto& score_updater : valid_score_updater_) {
          score_updater->AddScore(models_[curr_tree].get(), cur_tree_id);
        }
      }
    }
  }

#ifdef USE_CUDA
  bool UseCUDADartCache() const {
    return boosting_on_gpu_ && config_ != nullptr &&
           config_->device_type == std::string("cuda") &&
           !config_->linear_tree && leaf_value_dim_ == 1 &&
           cuda_train_cache_ != nullptr;
  }

  void InvalidateCUDADartCachesFrom(const size_t from_tree_idx) {
    if (cuda_train_cache_ != nullptr) {
      cuda_train_cache_->InvalidateFrom(from_tree_idx);
    }
    for (auto& vcache : cuda_valid_caches_) {
      if (vcache != nullptr) {
        vcache->InvalidateFrom(from_tree_idx);
      }
    }
  }

  void ResetCUDADartCaches() {
    InvalidateCUDADartCachesFrom(0);
  }

  void InitCUDADartCaches() {
    cuda_valid_caches_.clear();
    if (boosting_on_gpu_ && config_ != nullptr &&
        config_->device_type == std::string("cuda") &&
        !config_->linear_tree && leaf_value_dim_ == 1) {
      cuda_train_cache_.reset(new CUDADartLeafCache());
      cuda_train_cache_->Init(num_data_, 1ULL << 30);
      cuda_valid_caches_.reserve(valid_score_updater_.size());
      for (const auto& valid_updater : valid_score_updater_) {
        std::unique_ptr<CUDADartLeafCache> cache(new CUDADartLeafCache());
        cache->Init(valid_updater->num_data(), 256ULL << 20);
        cuda_valid_caches_.push_back(std::move(cache));
      }
    } else {
      cuda_train_cache_.reset();
    }
  }
#endif  // USE_CUDA

  /*! \brief Per-iteration DART normalization history for exact RollbackToIteration / Clone prefix restoration. */
  struct DartNormStep {
    std::vector<int> dropped_iters;
    double scale_factor = 1.0;
    Random rng_before;
    double sum_weight_before = 0.0;
  };
  std::vector<DartNormStep> dart_norm_history_;
  /*! \brief iter_ index corresponding to dart_norm_history_[0] (updated after ShuffleModels/MergeFrom/Refit). */
  int dart_norm_history_base_iter_ = 0;
  /*! \brief RNG state captured at the start of SelectDroppedTrees() for the current iteration. */
  Random drop_rng_before_;
  /*! \brief sum_weight_ captured at the start of SelectDroppedTrees() for exact rollback under xgboost_dart_mode. */
  double sum_weight_before_ = 0.0;
  /*! \brief The weights of all trees, used to choose drop trees */
  std::vector<double> tree_weight_;
  /*! \brief sum weights of all trees */
  double sum_weight_;
  /*! \brief The indices of dropping trees */
  std::vector<int> drop_index_;
  /*! \brief Random generator, used to select dropping trees */
  Random random_for_drop_;
  /*! \brief Flag that the score is update on current iter or not*/
  bool is_update_score_cur_iter_ = false;
  /*! \brief True between DroppingTrees() and RestoreDroppedTrees()/Normalize() while drop_index_ trees are negated. */
  bool has_pending_drop_ = false;

 private:
#ifdef USE_CUDA
  std::unique_ptr<CUDADartLeafCache> cuda_train_cache_;
  std::vector<std::unique_ptr<CUDADartLeafCache>> cuda_valid_caches_;
#endif  // USE_CUDA
};

}  // namespace Falcata
#endif  // FALCATA_SRC_BOOSTING_DART_HPP_
