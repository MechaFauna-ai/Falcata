/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_DART_HPP_
#define FALCATA_SRC_BOOSTING_DART_HPP_

#include <Falcata/boosting.h>

#include <algorithm>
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
    sum_weight_ = 0.0f;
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
      return ret;
    }
    // normalize
    Normalize();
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

  void RollbackOneIter() override {
    GBDT::RollbackOneIter();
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

  void ShuffleModels(int start_iter, int end_iter) override {
    GBDT::ShuffleModels(start_iter, end_iter);
#ifdef USE_CUDA
    ResetCUDADartCaches();
#endif  // USE_CUDA
  }

  void MergeFrom(const Falcata::Boosting* other) override {
    GBDT::MergeFrom(other);
#ifdef USE_CUDA
    ResetCUDADartCaches();
#endif  // USE_CUDA
  }

 protected:
  void OnFirstIterRollback() override {
    if (config_ != nullptr) {
      random_for_drop_ = Random(config_->drop_seed);
    }
    sum_weight_ = 0.0f;
    tree_weight_.clear();
    drop_index_.clear();
    is_update_score_cur_iter_ = false;
  }

  /*!
  * \brief select dropped tree indices and compute shrinkage_rate_ for this iteration
  */
  void SelectDroppedTrees() {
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

  /*!
  * \brief drop trees based on drop_rate
  */
  void DroppingTrees() {
    SelectDroppedTrees();
    // drop trees
    for (auto i : drop_index_) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        auto curr_tree = i * num_tree_per_iteration_ + cur_tree_id;
        models_[curr_tree]->Shrinkage(-1.0);
      }
    }
    ApplyDroppedTreesToTrainScore();
    if (!drop_index_.empty()) {
      InvalidateFlatForest();
    }
  }
  /*! \brief undo DroppingTrees: give each dropped tree its weight back and add it to the training score again */
  void RestoreDroppedTrees() {
    for (auto i : drop_index_) {
      for (int cur_tree_id = 0; cur_tree_id < num_tree_per_iteration_; ++cur_tree_id) {
        auto curr_tree = i * num_tree_per_iteration_ + cur_tree_id;
        models_[curr_tree]->Shrinkage(-1.0);
      }
    }
    ApplyDroppedTreesToTrainScore();
    if (!drop_index_.empty()) {
      InvalidateFlatForest();
    }
    drop_index_.clear();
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
  void Normalize() {
    double k = static_cast<double>(drop_index_.size());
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
    }
    if (!drop_index_.empty()) {
      InvalidateFlatForest();
    }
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

 private:
#ifdef USE_CUDA
  std::unique_ptr<CUDADartLeafCache> cuda_train_cache_;
  std::vector<std::unique_ptr<CUDADartLeafCache>> cuda_valid_caches_;
#endif  // USE_CUDA
};

}  // namespace Falcata
#endif  // FALCATA_SRC_BOOSTING_DART_HPP_
