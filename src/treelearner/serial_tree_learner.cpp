/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "serial_tree_learner.h"

#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/array_args.h>
#include <Falcata/utils/common.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <queue>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cost_effective_gradient_boosting.hpp"

namespace Falcata {

SerialTreeLearner::SerialTreeLearner(const Config* config)
    : config_(config), col_sampler_(config) {
  gradient_discretizer_ = nullptr;
}

SerialTreeLearner::~SerialTreeLearner() {
}

void SerialTreeLearner::Init(const Dataset* train_data, bool is_constant_hessian) {
  if (config_->use_quantized_grad && !IsCUDATreeLearner()) {
    Log::Fatal("Quantized training requires the CUDA tree learner in Falcata.");
  }
  train_data_ = train_data;
  full_train_data_ = train_data;
  num_data_ = train_data_->num_data();
  num_features_ = train_data_->num_features();
  int max_cache_size = 0;
  // Get the max size of pool
  if (config_->histogram_pool_size <= 0) {
    max_cache_size = config_->num_leaves;
  } else {
    size_t total_histogram_size = 0;
    for (int i = 0; i < train_data_->num_features(); ++i) {
      total_histogram_size += kHistEntrySize * train_data_->FeatureNumBin(i);
    }
    max_cache_size = static_cast<int>(config_->histogram_pool_size * 1024 * 1024 / total_histogram_size);
  }
  // at least need 2 leaves
  max_cache_size = std::max(2, max_cache_size);
  max_cache_size = std::min(max_cache_size, config_->num_leaves);

  // push split information for all leaves
  best_split_per_leaf_.resize(config_->num_leaves);
  constraints_.reset(LeafConstraintsBase::Create(config_, config_->num_leaves, train_data_->num_features()));

  // initialize splits for leaf
  smaller_leaf_splits_.reset(new LeafSplits(train_data_->num_data(), config_));
  larger_leaf_splits_.reset(new LeafSplits(train_data_->num_data(), config_));

  // initialize data partition
  data_partition_.reset(new DataPartition(num_data_, config_->num_leaves));
  col_sampler_.SetTrainingData(train_data_);
  // initialize ordered gradients and hessians
  ordered_gradients_.resize(num_data_);
  ordered_hessians_.resize(num_data_);

  if (config_->use_quantized_grad && !IsCUDATreeLearner()) {
    gradient_discretizer_.reset(new GradientDiscretizer(config_->num_grad_quant_bins, config_->num_iterations, config_->seed, is_constant_hessian, config_->stochastic_rounding));
    gradient_discretizer_->Init(num_data_, config_->num_leaves, num_features_, train_data_);
  }

  GetShareStates(train_data_, is_constant_hessian, true);
  histogram_pool_.DynamicChangeSize(train_data_,
  share_state_->num_hist_total_bin(),
  share_state_->feature_hist_offsets(),
  config_, max_cache_size, config_->num_leaves);
  Log::Info("Number of data points in the train set: %d, number of used features: %d", num_data_, num_features_);
  if (CostEfficientGradientBoosting::IsEnable(config_)) {
    cegb_.reset(new CostEfficientGradientBoosting(this));
    cegb_->Init();
  }
}

void SerialTreeLearner::GetShareStates(const Dataset* dataset,
                                       bool is_constant_hessian,
                                       bool is_first_time) {
  if (config_->use_quantized_grad && !IsCUDATreeLearner()) {
    Log::Fatal("Quantized training requires the CUDA tree learner in Falcata.");
  }
  score_t* ordered_int_gh = gradient_discretizer_ != nullptr
      ? reinterpret_cast<score_t*>(gradient_discretizer_->ordered_int_gradients_and_hessians())
      : nullptr;
  if (is_first_time) {
    if (config_->use_quantized_grad) {
      CHECK(ordered_int_gh != nullptr || config_->force_col_wise || config_->force_row_wise);
      share_state_.reset(dataset->GetShareStates<true, 32>(
        ordered_int_gh, nullptr,
        col_sampler_.is_feature_used_bytree(), is_constant_hessian,
        config_->force_col_wise, config_->force_row_wise, config_->num_grad_quant_bins,
        IsCUDATreeLearner()));
    } else {
      share_state_.reset(dataset->GetShareStates<false, 0>(
          ordered_gradients_.data(), ordered_hessians_.data(),
          col_sampler_.is_feature_used_bytree(), is_constant_hessian,
          config_->force_col_wise, config_->force_row_wise, config_->num_grad_quant_bins,
          IsCUDATreeLearner()));
    }
  } else {
    CHECK_NOTNULL(share_state_);
    // cannot change is_hist_col_wise during training
    if (config_->use_quantized_grad) {
      share_state_.reset(dataset->GetShareStates<true, 32>(
          ordered_int_gh, nullptr,
          col_sampler_.is_feature_used_bytree(), is_constant_hessian,
          share_state_->is_col_wise, !share_state_->is_col_wise, config_->num_grad_quant_bins,
          IsCUDATreeLearner()));
    } else {
      share_state_.reset(dataset->GetShareStates<false, 0>(
          ordered_gradients_.data(), ordered_hessians_.data(), col_sampler_.is_feature_used_bytree(),
          is_constant_hessian, share_state_->is_col_wise,
          !share_state_->is_col_wise, config_->num_grad_quant_bins,
          IsCUDATreeLearner()));
    }
  }
  CHECK_NOTNULL(share_state_);
}

void SerialTreeLearner::ResetTrainingDataInner(const Dataset* train_data,
                                               bool is_constant_hessian,
                                               bool reset_multi_val_bin) {
  train_data_ = train_data;
  num_data_ = train_data_->num_data();
  CHECK_EQ(num_features_, train_data_->num_features());

  // initialize splits for leaf
  smaller_leaf_splits_->ResetNumData(num_data_);
  larger_leaf_splits_->ResetNumData(num_data_);

  // initialize data partition
  data_partition_->ResetNumData(num_data_);
  if (reset_multi_val_bin) {
    col_sampler_.SetTrainingData(train_data_);
    const int old_num_hist_total_bin = share_state_->num_hist_total_bin();
    const std::vector<uint32_t> old_feature_hist_offsets = share_state_->feature_hist_offsets();
    GetShareStates(train_data_, is_constant_hessian, false);
    // The new data can need another histogram layout even with the same bin mappers: the offsets follow how its
    // feature groups are stored (multi-val, dense or sparse), which the new Dataset decides for its own rows. The
    // cached histograms were laid out for the old data, so construction overflowed them and the feature histograms
    // read misplaced bins (Booster.update(train_set=...) on sparse data).
    if (share_state_->num_hist_total_bin() != old_num_hist_total_bin ||
        share_state_->feature_hist_offsets() != old_feature_hist_offsets) {
      histogram_pool_.ReLayout(train_data_, share_state_->num_hist_total_bin(), share_state_->feature_hist_offsets(),
                               config_);
    }
  }

  // initialize ordered gradients and hessians
  ordered_gradients_.resize(num_data_);
  ordered_hessians_.resize(num_data_);
  if (cegb_ != nullptr) {
    cegb_->Init();
  }
}

void SerialTreeLearner::ResetConfig(const Config* config) {
  if (config->use_quantized_grad && !IsCUDATreeLearner()) {
    Log::Fatal("Quantized training requires the CUDA tree learner in Falcata.");
  }
  if (config_->num_leaves != config->num_leaves) {
    config_ = config;
    int max_cache_size = 0;
    // Get the max size of pool
    if (config->histogram_pool_size <= 0) {
      max_cache_size = config_->num_leaves;
    } else {
      size_t total_histogram_size = 0;
      for (int i = 0; i < train_data_->num_features(); ++i) {
        total_histogram_size += kHistEntrySize * train_data_->FeatureNumBin(i);
      }
      max_cache_size = static_cast<int>(config_->histogram_pool_size * 1024 * 1024 / total_histogram_size);
    }
    // at least need 2 leaves
    max_cache_size = std::max(2, max_cache_size);
    max_cache_size = std::min(max_cache_size, config_->num_leaves);
    histogram_pool_.DynamicChangeSize(train_data_,
    share_state_->num_hist_total_bin(),
    share_state_->feature_hist_offsets(),
    config_, max_cache_size, config_->num_leaves);

    // push split information for all leaves
    best_split_per_leaf_.resize(config_->num_leaves);
    data_partition_->ResetLeaves(config_->num_leaves);
  } else {
    config_ = config;
  }
  col_sampler_.SetConfig(config_);
  histogram_pool_.ResetConfig(train_data_, config_);
  if (CostEfficientGradientBoosting::IsEnable(config_)) {
    if (cegb_ == nullptr) {
      cegb_.reset(new CostEfficientGradientBoosting(this));
    }
    cegb_->Init();
  } else {
    // a config without CEGB, e.g. the old one restored after a rejected reset_parameter: drop the CEGB state.
    // It was sized for the config that enabled it (num_leaves x features), and DeltaGain kept writing into it
    // for every leaf of the restored config (heap-buffer-overflow after a rejected reset with max_depth)
    cegb_.reset();
  }
  constraints_.reset(LeafConstraintsBase::Create(config_, config_->num_leaves, train_data_->num_features()));
}

Tree* SerialTreeLearner::Train(const score_t* gradients, const score_t *hessians, bool /*is_first_tree*/) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::Train", global_timer);
  gradients_ = gradients;
  hessians_ = hessians;
  int num_threads = OMP_NUM_THREADS();
  if (share_state_->num_threads != num_threads && share_state_->num_threads > 0) {
    Log::Warning(
        "Detected that num_threads changed during training (from %d to %d), "
        "it may cause unexpected errors.",
        share_state_->num_threads, num_threads);
  }
  share_state_->num_threads = num_threads;

  // some initial works before training
  BeforeTrain();

  bool track_branch_features = !(config_->interaction_constraints_vector.empty());
  auto tree = std::unique_ptr<Tree>(new Tree(config_->num_leaves, track_branch_features, false));
  auto tree_ptr = tree.get();
  constraints_->ShareTreePointer(tree_ptr);

  // set the root value by hand, as it is not handled by splits
  const LeafSplits* root_splits = RootLeafSplits();
  tree->SetLeafOutput(0, FeatureHistogram::CalculateSplittedLeafOutput<true, true, true, false>(
    root_splits->sum_gradients(), root_splits->sum_hessians(),
    config_->lambda_l1, config_->lambda_l2, config_->max_delta_step,
    BasicConstraint(), config_->path_smooth, RootLeafCount(), 0));

  // root leaf
  int left_leaf = 0;
  int cur_depth = 1;
  // only root leaf can be splitted on first time
  int right_leaf = -1;

  if (config_->split_axis == std::string("sparse_oblique")) {
    TrainSparseOblique(tree_ptr);
    cur_depth = 0;
    for (int i = 0; i < tree->num_leaves(); ++i) {
      cur_depth = std::max(cur_depth, tree->leaf_depth(i));
    }
  } else {
    int init_splits = ForceSplits(tree_ptr, &left_leaf, &right_leaf, &cur_depth);

    for (int split = init_splits; split < config_->num_leaves - 1; ++split) {
      // some initial works before finding best split
      if (BeforeFindBestSplit(tree_ptr, left_leaf, right_leaf)) {
        // find best threshold for every feature
        FindBestSplits(tree_ptr);
      }
      bool did_split = false;
      while (true) {
        // Get a leaf with max split gain
        int best_leaf = static_cast<int>(ArrayArgs<SplitInfo>::ArgMax(best_split_per_leaf_));
        // Get split information for best leaf
        const SplitInfo& best_leaf_SplitInfo = best_split_per_leaf_[best_leaf];
        if (std::getenv("FALCATA_DEBUG_SPLITS") != nullptr) {
          fprintf(stderr, "CPUSPLIT leaf=%d feat=%d thr=%u gain=%.17g slg=%.17g slh=%.17g lc=%d rc=%d\n",
                  best_leaf, best_leaf_SplitInfo.feature, best_leaf_SplitInfo.threshold,
                  best_leaf_SplitInfo.gain, best_leaf_SplitInfo.left_sum_gradient,
                  best_leaf_SplitInfo.left_sum_hessian,
                  best_leaf_SplitInfo.left_count, best_leaf_SplitInfo.right_count);
        }
        // cannot split, quit
        // !(gain > 0): a NaN gain (from non-finite gradients) is not a positive gain either; SplitInfo ranks it as
        // kMinScore, so it can still win ArgMax over a leaf without any split candidate
        if (!(best_leaf_SplitInfo.gain > 0.0)) {
          Log::Warning("No further splits with positive gain, best gain: %f", best_leaf_SplitInfo.gain);
          break;
        }
        if (Split(tree_ptr, best_leaf, &left_leaf, &right_leaf)) {
          did_split = true;
          break;
        }
        // Counts inferred from Hessians can admit an actually empty child.
        // Keep this leaf terminal and try the remaining leaves in this tree.
        best_split_per_leaf_[best_leaf].gain = kMinScore;
      }
      if (!did_split) {
        break;
      }
      cur_depth = std::max(cur_depth, tree->leaf_depth(left_leaf));
    }
  }

  if (config_->post_prune_gamma > 0.0 && tree->num_leaves() > 1) {
    const int orig_num_leaves = tree->num_leaves();
    std::vector<int> old_to_new_leaf;
    const int pruned = tree->PostPrune(config_->post_prune_gamma, &old_to_new_leaf);
    if (pruned > 0) {
      data_partition_->MergeLeaves(orig_num_leaves, tree->num_leaves(), old_to_new_leaf);
      cur_depth = 0;
      for (int i = 0; i < tree->num_leaves(); ++i) {
        cur_depth = std::max(cur_depth, tree->leaf_depth(i));
      }
    }
  }

  Log::Debug("Trained a tree with leaves = %d and depth = %d", tree->num_leaves(), cur_depth);
  return tree.release();
}

Tree* SerialTreeLearner::FitByExistingTree(const Tree* old_tree, const score_t* gradients, const score_t *hessians) const {
  auto tree = std::unique_ptr<Tree>(new Tree(*old_tree));
  CHECK_GE(data_partition_->num_leaves(), tree->num_leaves());
  const int num_leaves = tree->num_leaves();
  std::vector<double> leaf_sum_grad(num_leaves, 0.0);
  std::vector<double> leaf_sum_hess(num_leaves, kEpsilon);
  std::vector<data_size_t> leaf_cnt(num_leaves, 0);
  OMP_INIT_EX();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int i = 0; i < num_leaves; ++i) {
    OMP_LOOP_EX_BEGIN();
    data_size_t cnt_leaf_data = 0;
    auto tmp_idx = data_partition_->GetIndexOnLeaf(i, &cnt_leaf_data);
    double sum_grad = 0.0f;
    double sum_hess = kEpsilon;
    for (data_size_t j = 0; j < cnt_leaf_data; ++j) {
      auto idx = tmp_idx[j];
      sum_grad += gradients[idx];
      sum_hess += hessians[idx];
    }
    leaf_sum_grad[i] = sum_grad;
    leaf_sum_hess[i] = sum_hess;
    leaf_cnt[i] = cnt_leaf_data;
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
  SetRefitLeafOutputs(tree.get(), leaf_sum_grad, leaf_sum_hess, leaf_cnt);
  return tree.release();
}

void SerialTreeLearner::SetRefitLeafOutputs(Tree* tree, const std::vector<double>& leaf_sum_grad,
                                            const std::vector<double>& leaf_sum_hess,
                                            const std::vector<data_size_t>& leaf_cnt) const {
  const int num_leaves = tree->num_leaves();
  // With path smoothing, training shrinks each leaf toward its parent node's output
  // (the root's output is unsmoothed, every deeper node is smoothed toward its own
  // parent). Rebuild those node outputs from the refit data, top-down. The tree's
  // leaf_parent_ is not used: a tree loaded from model text or FALB does not carry it.
  const bool use_smoothing = config_->path_smooth > kEpsilon && num_leaves > 1;
  std::vector<int> leaf_parent;
  std::vector<double> node_output;
  if (use_smoothing) {
    const int num_nodes = num_leaves - 1;
    leaf_parent.assign(num_leaves, -1);
    std::vector<int> node_parent(num_nodes, -1);
    for (int node = 0; node < num_nodes; ++node) {
      for (const int child : {tree->left_child(node), tree->right_child(node)}) {
        if (child >= num_nodes || ~child >= num_leaves) {
          Log::Fatal("Refit: tree node %d has an out-of-range child %d", node, child);
        }
        if (child < 0) {
          leaf_parent[~child] = node;
        } else {
          node_parent[child] = node;
        }
      }
    }
    std::vector<double> node_sum_grad(num_nodes, 0.0);
    std::vector<double> node_sum_hess(num_nodes, 0.0);
    std::vector<data_size_t> node_cnt(num_nodes, 0);
    std::function<void(int)> accumulate = [&](int node) {
      for (const int child : {tree->left_child(node), tree->right_child(node)}) {
        if (child < 0) {
          node_sum_grad[node] += leaf_sum_grad[~child];
          node_sum_hess[node] += leaf_sum_hess[~child];
          node_cnt[node] += leaf_cnt[~child];
        } else {
          accumulate(child);
          node_sum_grad[node] += node_sum_grad[child];
          node_sum_hess[node] += node_sum_hess[child];
          node_cnt[node] += node_cnt[child];
        }
      }
    };
    accumulate(0);
    // node ids are not ordered root-first, so resolve each node's output through its parents
    node_output.assign(num_nodes, 0.0);
    std::vector<bool> resolved(num_nodes, false);
    std::function<double(int)> output_of = [&](int node) -> double {
      if (!resolved[node]) {
        if (node_parent[node] < 0) {
          node_output[node] = FeatureHistogram::CalculateSplittedLeafOutput<true, true, false>(
              node_sum_grad[node], node_sum_hess[node], config_->lambda_l1, config_->lambda_l2,
              config_->max_delta_step, config_->path_smooth, node_cnt[node], 0);
        } else {
          node_output[node] = FeatureHistogram::CalculateSplittedLeafOutput<true, true, true>(
              node_sum_grad[node], node_sum_hess[node], config_->lambda_l1, config_->lambda_l2,
              config_->max_delta_step, config_->path_smooth, node_cnt[node], output_of(node_parent[node]));
        }
        resolved[node] = true;
      }
      return node_output[node];
    };
    for (int node = 0; node < num_nodes; ++node) {
      output_of(node);
    }
  }
  for (int i = 0; i < num_leaves; ++i) {
    double output;
    if (use_smoothing) {
      output = FeatureHistogram::CalculateSplittedLeafOutput<true, true, true>(
          leaf_sum_grad[i], leaf_sum_hess[i], config_->lambda_l1, config_->lambda_l2,
          config_->max_delta_step, config_->path_smooth, leaf_cnt[i], node_output[leaf_parent[i]]);
    } else {
      output = FeatureHistogram::CalculateSplittedLeafOutput<true, true, false>(
          leaf_sum_grad[i], leaf_sum_hess[i], config_->lambda_l1, config_->lambda_l2,
          config_->max_delta_step, config_->path_smooth, leaf_cnt[i], 0);
    }
    auto old_leaf_output = tree->LeafOutput(i);
    auto new_leaf_output = output * tree->shrinkage();
    tree->SetLeafOutput(i, config_->refit_decay_rate * old_leaf_output + (1.0 - config_->refit_decay_rate) * new_leaf_output);
  }
}

Tree* SerialTreeLearner::FitByExistingTree(const Tree* old_tree, const std::vector<int>& leaf_pred,
                                           const score_t* gradients, const score_t *hessians) const {
  data_partition_->ResetByLeafPred(leaf_pred, old_tree->num_leaves());
  return FitByExistingTree(old_tree, gradients, hessians);
}

void SerialTreeLearner::BeforeTrain() {
  if (config_->use_quantized_grad) {
    Log::Fatal("Quantized training requires the CUDA tree learner in Falcata.");
  }
  Common::FunctionTimer fun_timer("SerialTreeLearner::BeforeTrain", global_timer);
  // reset histogram pool
  histogram_pool_.ResetMap();

  col_sampler_.ResetByTree();
  if (forced_split_json_ != nullptr) {
    // Forced splits are evaluated even on features feature_fraction left out of this tree
    // (FindBestSplits adds them back), so the row-wise multi-value bin, which InitTrain
    // narrows to the tree's features, has to keep them: their histograms were zero there,
    // and row-wise training forced different splits than col-wise.
    std::vector<int8_t> is_feature_used = col_sampler_.is_feature_used_bytree();
    for (const int inner_feature : FindAllForceFeatures(*forced_split_json_)) {
      if (inner_feature >= 0) {
        is_feature_used[inner_feature] = 1;
      }
    }
    train_data_->InitTrain(is_feature_used, share_state_.get());
  } else {
    train_data_->InitTrain(col_sampler_.is_feature_used_bytree(), share_state_.get());
  }
  // initialize data partition
  // an in-place refit (FitByExistingTree with leaf predictions) re-sized the partition to the refit tree's leaves;
  // training trees grow up to num_leaves again
  if (data_partition_->num_leaves() != config_->num_leaves) {
    data_partition_->ResetLeaves(config_->num_leaves);
  }
  data_partition_->Init();

  constraints_->Reset();

  // reset the splits for leaves
  for (int i = 0; i < config_->num_leaves; ++i) {
    best_split_per_leaf_[i].Reset();
  }

  // Sumup for root
  if (data_partition_->leaf_count(0) == num_data_) {
    // use all data
    smaller_leaf_splits_->Init(gradients_, hessians_);
  } else {
    // use bagging, only use part of data
    smaller_leaf_splits_->Init(0, data_partition_.get(), gradients_, hessians_);
  }

  larger_leaf_splits_->Init();

  if (cegb_ != nullptr) {
    cegb_->BeforeTrain();
  }
}

bool SerialTreeLearner::BeforeFindBestSplit(const Tree* tree, int left_leaf, int right_leaf) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::BeforeFindBestSplit", global_timer);
  // check depth of current leaf
  if (config_->max_depth > 0) {
    // only need to check left leaf, since right leaf is in same level of left leaf
    if (tree->leaf_depth(left_leaf) >= config_->max_depth) {
      best_split_per_leaf_[left_leaf].gain = kMinScore;
      if (right_leaf >= 0) {
        best_split_per_leaf_[right_leaf].gain = kMinScore;
      }
      return false;
    }
  }
  data_size_t num_data_in_left_child = GetGlobalDataCountInLeaf(left_leaf);
  data_size_t num_data_in_right_child = GetGlobalDataCountInLeaf(right_leaf);
  // no enough data to continue
  // in 64 bits: min_data_in_leaf * 2 overflowed int for min_data_in_leaf > INT_MAX / 2
  const int64_t min_data_to_split = 2 * static_cast<int64_t>(config_->min_data_in_leaf);
  if (num_data_in_right_child < min_data_to_split && num_data_in_left_child < min_data_to_split) {
    best_split_per_leaf_[left_leaf].gain = kMinScore;
    if (right_leaf >= 0) {
      best_split_per_leaf_[right_leaf].gain = kMinScore;
    }
    return false;
  }
  parent_leaf_histogram_array_ = nullptr;
  // only have root
  if (right_leaf < 0) {
    histogram_pool_.Get(left_leaf, &smaller_leaf_histogram_array_);
    larger_leaf_histogram_array_ = nullptr;
  } else if (num_data_in_left_child < num_data_in_right_child) {
    // put parent(left) leaf's histograms into larger leaf's histograms
    if (histogram_pool_.Get(left_leaf, &larger_leaf_histogram_array_)) {
      parent_leaf_histogram_array_ = larger_leaf_histogram_array_;
    }
    histogram_pool_.Move(left_leaf, right_leaf);
    histogram_pool_.Get(left_leaf, &smaller_leaf_histogram_array_);
  } else {
    // put parent(left) leaf's histograms to larger leaf's histograms
    if (histogram_pool_.Get(left_leaf, &larger_leaf_histogram_array_)) {
      parent_leaf_histogram_array_ = larger_leaf_histogram_array_;
    }
    histogram_pool_.Get(right_leaf, &smaller_leaf_histogram_array_);
  }
  return true;
}

void SerialTreeLearner::FindBestSplits(const Tree* tree) {
  FindBestSplits(tree, nullptr);
}

void SerialTreeLearner::FindBestSplits(const Tree* tree, const std::set<int>* force_features) {
  is_feature_used_scratch_.assign(num_features_, 0);
  int8_t* is_feature_used_data = is_feature_used_scratch_.data();
  const int8_t* is_feature_used_bytree = col_sampler_.is_feature_used_bytree().data();
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 256) if (num_features_ >= 512)
  for (int feature_index = 0; feature_index < num_features_; ++feature_index) {
    const bool is_forced = force_features != nullptr && force_features->find(feature_index) != force_features->end();
    if (!is_feature_used_bytree[feature_index] && !is_forced) continue;
    // a feature the parent could not split on is skipped (no histogram is built for it), except
    // a forced-split feature: ForceSplits reads its histogram whatever the parent found
    if (!is_forced && parent_leaf_histogram_array_ != nullptr
        && !parent_leaf_histogram_array_[feature_index].is_splittable()) {
      smaller_leaf_histogram_array_[feature_index].set_is_splittable(false);
      continue;
    }
    is_feature_used_data[feature_index] = 1;
  }
  bool use_subtract = parent_leaf_histogram_array_ != nullptr;

  ConstructHistograms(is_feature_used_scratch_, use_subtract);
  FindBestSplitsFromHistograms(is_feature_used_scratch_, use_subtract, tree);
}

void SerialTreeLearner::ConstructHistograms(
    const std::vector<int8_t>& is_feature_used, bool use_subtract) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::ConstructHistograms",
                                  global_timer);
  // construct smaller leaf
  hist_t* ptr_smaller_leaf_hist_data =
      smaller_leaf_histogram_array_[0].RawData() - kHistOffset;
  train_data_->ConstructHistograms<false, 0>(
      is_feature_used, smaller_leaf_splits_->data_indices(),
      smaller_leaf_splits_->num_data_in_leaf(), gradients_, hessians_,
      ordered_gradients_.data(), ordered_hessians_.data(), share_state_.get(),
      ptr_smaller_leaf_hist_data);
  if (larger_leaf_histogram_array_ != nullptr && !use_subtract) {
    // construct larger leaf
    hist_t* ptr_larger_leaf_hist_data =
        larger_leaf_histogram_array_[0].RawData() - kHistOffset;
    train_data_->ConstructHistograms<false, 0>(
        is_feature_used, larger_leaf_splits_->data_indices(),
        larger_leaf_splits_->num_data_in_leaf(), gradients_, hessians_,
        ordered_gradients_.data(), ordered_hessians_.data(), share_state_.get(),
        ptr_larger_leaf_hist_data);
  }
}

void SerialTreeLearner::FindBestSplitsFromHistograms(
    const std::vector<int8_t>& is_feature_used, bool use_subtract, const Tree* tree) {
  Common::FunctionTimer fun_timer(
      "SerialTreeLearner::FindBestSplitsFromHistograms", global_timer);
  const int num_threads = share_state_->num_threads;
  const bool has_larger_leaf =
      larger_leaf_splits_ != nullptr && larger_leaf_splits_->leaf_index() >= 0;
  smaller_best_splits_.resize(num_threads);
  thread_split_scratch_.resize(num_threads);
  for (int t = 0; t < num_threads; ++t) {
    smaller_best_splits_[t].info.ResetAll();
  }
  if (has_larger_leaf) {
    larger_best_splits_.resize(num_threads);
    for (int t = 0; t < num_threads; ++t) {
      larger_best_splits_[t].info.ResetAll();
    }
  }
  const std::vector<int8_t>& smaller_node_used_features =
      col_sampler_.GetByNode(tree, smaller_leaf_splits_->leaf_index(),
                             &smaller_node_used_features_scratch_);
  const std::vector<int8_t>* larger_node_used_features = nullptr;
  double smaller_leaf_parent_output = GetParentOutput(tree, smaller_leaf_splits_.get());
  double larger_leaf_parent_output = 0;
  if (has_larger_leaf) {
    larger_leaf_parent_output = GetParentOutput(tree, larger_leaf_splits_.get());
    larger_node_used_features = &col_sampler_.GetByNode(
        tree, larger_leaf_splits_->leaf_index(),
        &larger_node_used_features_scratch_);
  }
  const int8_t* smaller_used_ptr = smaller_node_used_features.data();
  const int8_t* larger_used_ptr =
      has_larger_leaf ? larger_node_used_features->data() : nullptr;

  OMP_INIT_EX();
// find splits
#pragma omp parallel for schedule(static) num_threads(num_threads)
  for (int feature_index = 0; feature_index < num_features_; ++feature_index) {
    OMP_LOOP_EX_BEGIN();
    if (!is_feature_used[feature_index]) {
      continue;
    }
    const int tid = omp_get_thread_num();
    train_data_->FixHistogram(
        feature_index, smaller_leaf_splits_->sum_gradients(),
        smaller_leaf_splits_->sum_hessians(),
        smaller_leaf_histogram_array_[feature_index].RawData());
    int real_fidx = train_data_->RealFeatureIndex(feature_index);

    ComputeBestSplitForFeatureWithScratch(
        smaller_leaf_histogram_array_, feature_index, real_fidx,
        smaller_used_ptr[feature_index],
        smaller_leaf_splits_->num_data_in_leaf(), smaller_leaf_splits_.get(),
        &smaller_best_splits_[tid].info, smaller_leaf_parent_output,
        &thread_split_scratch_[tid].info);

    // only has root leaf
    if (!has_larger_leaf) {
      continue;
    }

    if (use_subtract) {
      larger_leaf_histogram_array_[feature_index].Subtract(
          smaller_leaf_histogram_array_[feature_index]);
    } else {
      train_data_->FixHistogram(
          feature_index, larger_leaf_splits_->sum_gradients(),
          larger_leaf_splits_->sum_hessians(),
          larger_leaf_histogram_array_[feature_index].RawData());
    }

    ComputeBestSplitForFeatureWithScratch(
        larger_leaf_histogram_array_, feature_index, real_fidx,
        larger_used_ptr[feature_index],
        larger_leaf_splits_->num_data_in_leaf(), larger_leaf_splits_.get(),
        &larger_best_splits_[tid].info, larger_leaf_parent_output,
        &thread_split_scratch_[tid].info);

    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
  auto smaller_best_idx = ArrayArgs<AlignedSplitInfo>::ArgMax(smaller_best_splits_);
  int leaf = smaller_leaf_splits_->leaf_index();
  best_split_per_leaf_[leaf] = smaller_best_splits_[smaller_best_idx].info;

  if (has_larger_leaf) {
    leaf = larger_leaf_splits_->leaf_index();
    auto larger_best_idx = ArrayArgs<AlignedSplitInfo>::ArgMax(larger_best_splits_);
    best_split_per_leaf_[leaf] = larger_best_splits_[larger_best_idx].info;
  }
}

int32_t SerialTreeLearner::ForceSplits(Tree* tree, int* left_leaf,
                                       int* right_leaf, int *cur_depth) {
  bool abort_last_forced_split = false;
  if (forced_split_json_ == nullptr) {
    return 0;
  }
  int32_t result_count = 0;
  // start at root leaf
  *left_leaf = 0;
  std::queue<std::pair<Json, int>> q;
  Json left = *forced_split_json_;
  Json right;
  bool left_smaller = true;
  std::unordered_map<int, SplitInfo> forceSplitMap;
  q.push(std::make_pair(left, *left_leaf));

  // Histogram construction require parent features.
  std::set<int> force_split_features = FindAllForceFeatures(*forced_split_json_);
  while (!q.empty()) {
    if (tree->num_leaves() >= config_->num_leaves) {
      // num_leaves leaves already: the tree (and the data partition) has no room for another
      // split, so the remaining forced splits are dropped
      break;
    }
    if (!BeforeFindBestSplit(tree, *left_leaf, *right_leaf)) {
      // The leaves cannot be split (max_depth reached, or too few rows, e.g. a small bag):
      // their histograms were not prepared, so no forced split can be evaluated on them.
      abort_last_forced_split = true;
      break;
    }
    FindBestSplits(tree, &force_split_features);

    // then, compute own splits
    SplitInfo left_split;
    SplitInfo right_split;

    if (!left.is_null()) {
      const int left_feature = left["feature"].int_value();
      const double left_threshold_double = left["threshold"].number_value();
      const int left_inner_feature_index = train_data_->InnerFeatureIndex(left_feature);
      if (left_inner_feature_index < 0) {
        // The feature exists but the dataset dropped it (constant, or filtered when the
        // dataset was built): it has no bins to split on, so this forced split cannot be applied.
        WarnUnusedForcedSplitFeature(left_feature);
        abort_last_forced_split = true;
        break;
      }
      const uint32_t left_threshold = train_data_->BinThreshold(
              left_inner_feature_index, left_threshold_double);
      auto leaf_histogram_array = (left_smaller) ? smaller_leaf_histogram_array_ : larger_leaf_histogram_array_;
      auto left_leaf_splits = (left_smaller) ? smaller_leaf_splits_.get() : larger_leaf_splits_.get();
      leaf_histogram_array[left_inner_feature_index].GatherInfoForThreshold(
              left_leaf_splits->sum_gradients(),
              left_leaf_splits->sum_hessians(),
              left_threshold,
              left_leaf_splits->num_data_in_leaf(),
              left_leaf_splits->weight(),
              &left_split);
      left_split.feature = left_feature;
      forceSplitMap[*left_leaf] = left_split;
      if (left_split.gain < 0) {
        forceSplitMap.erase(*left_leaf);
      }
    }

    if (!right.is_null()) {
      const int right_feature = right["feature"].int_value();
      const double right_threshold_double = right["threshold"].number_value();
      const int right_inner_feature_index = train_data_->InnerFeatureIndex(right_feature);
      if (right_inner_feature_index < 0) {
        WarnUnusedForcedSplitFeature(right_feature);
        abort_last_forced_split = true;
        break;
      }
      const uint32_t right_threshold = train_data_->BinThreshold(
              right_inner_feature_index, right_threshold_double);
      auto leaf_histogram_array = (left_smaller) ? larger_leaf_histogram_array_ : smaller_leaf_histogram_array_;
      auto right_leaf_splits = (left_smaller) ? larger_leaf_splits_.get() : smaller_leaf_splits_.get();
      leaf_histogram_array[right_inner_feature_index].GatherInfoForThreshold(
        right_leaf_splits->sum_gradients(),
        right_leaf_splits->sum_hessians(),
        right_threshold,
        right_leaf_splits->num_data_in_leaf(),
        right_leaf_splits->weight(),
        &right_split);
      right_split.feature = right_feature;
      forceSplitMap[*right_leaf] = right_split;
      if (right_split.gain < 0) {
        forceSplitMap.erase(*right_leaf);
      }
    }

    std::pair<Json, int> pair = q.front();
    q.pop();
    int current_leaf = pair.second;
    // split info should exist because searching in bfs fashion - should have added from parent
    if (forceSplitMap.find(current_leaf) == forceSplitMap.end()) {
        abort_last_forced_split = true;
        break;
    }
    const SplitInfo ordinary_split = best_split_per_leaf_[current_leaf];
    best_split_per_leaf_[current_leaf] = forceSplitMap[current_leaf];
    if (!Split(tree, current_leaf, left_leaf, right_leaf)) {
      // Ignore the invalid forced partition and fall back to ordinary search.
      best_split_per_leaf_[current_leaf] = ordinary_split;
      abort_last_forced_split = true;
      break;
    }
    left_smaller = best_split_per_leaf_[current_leaf].left_count <
                   best_split_per_leaf_[current_leaf].right_count;
    left = Json();
    right = Json();
    if ((pair.first).object_items().count("left") > 0) {
      left = (pair.first)["left"];
      if (left.object_items().count("feature") > 0 && left.object_items().count("threshold") > 0) {
        q.push(std::make_pair(left, *left_leaf));
      }
    }
    if ((pair.first).object_items().count("right") > 0) {
      right = (pair.first)["right"];
      if (right.object_items().count("feature") > 0 && right.object_items().count("threshold") > 0) {
        q.push(std::make_pair(right, *right_leaf));
      }
    }
    result_count++;
    *(cur_depth) = std::max(*(cur_depth), tree->leaf_depth(*left_leaf));
  }
  if (abort_last_forced_split) {
    while (true) {
      int best_leaf =
          static_cast<int>(ArrayArgs<SplitInfo>::ArgMax(best_split_per_leaf_));
      const SplitInfo& best_leaf_SplitInfo = best_split_per_leaf_[best_leaf];
      // !(gain > 0): a NaN gain (from non-finite gradients) is not a positive gain either; SplitInfo ranks it as
      // kMinScore, so it can still win ArgMax over a leaf without any split candidate
      if (!(best_leaf_SplitInfo.gain > 0.0)) {
        Log::Warning("No further splits with positive gain, best gain: %f",
                     best_leaf_SplitInfo.gain);
        return config_->num_leaves;
      }
      if (Split(tree, best_leaf, left_leaf, right_leaf)) {
        *(cur_depth) = std::max(*(cur_depth), tree->leaf_depth(*left_leaf));
        ++result_count;
        break;
      }
      best_split_per_leaf_[best_leaf].gain = kMinScore;
    }
  }
  return result_count;
}

void SerialTreeLearner::WarnUnusedForcedSplitFeature(int feature) {
  if (warned_unused_forced_split_features_.insert(feature).second) {
    Log::Warning("Forced split on feature %d is skipped: the training data does not use that feature "
                 "(it is constant or was filtered out), so the remaining splits are found normally",
                 feature);
  }
}

std::set<int> SerialTreeLearner::FindAllForceFeatures(Json force_split_leaf_setting) {
  std::set<int> force_features;
  std::queue<Json> force_split_leaves;

  force_split_leaves.push(force_split_leaf_setting);

  while (!force_split_leaves.empty()) {
    Json split_leaf = force_split_leaves.front();
    force_split_leaves.pop();

    const int feature_index = split_leaf["feature"].int_value();
    const int feature_inner_index = train_data_->InnerFeatureIndex(feature_index);
    if (feature_inner_index >= 0) {
      force_features.insert(feature_inner_index);
    }

    if (split_leaf.object_items().count("left") > 0) {
      force_split_leaves.push(split_leaf["left"]);
    }

    if (split_leaf.object_items().count("right") > 0) {
      force_split_leaves.push(split_leaf["right"]);
    }
  }

  return force_features;
}

bool SerialTreeLearner::SplitInner(Tree* tree, int best_leaf, int* left_leaf,
                                   int* right_leaf, bool update_cnt) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::SplitInner", global_timer);
  SplitInfo& best_split_info = best_split_per_leaf_[best_leaf];
  const int inner_feature_index =
      train_data_->InnerFeatureIndex(best_split_info.feature);
  *left_leaf = best_leaf;
  auto next_leaf_id = tree->NextLeafId();

  // Partition first; inferred counts need not equal actual child counts.
  // Do not commit tree, constraint, or feature-cost state for an empty child.
  auto commit_partition = [&]() {
    if (update_cnt) {
      data_size_t left_count = 0, right_count = 0;
      PartitionedChildCounts(best_leaf, next_leaf_id, &left_count, &right_count);
      best_split_info.left_count = left_count;
      best_split_info.right_count = right_count;
      if (best_split_info.left_count == 0 || best_split_info.right_count == 0) {
        data_partition_->UndoEmptySplit(best_leaf, next_leaf_id);
        *right_leaf = -1;
        return false;
      }
    }
    // Distributed learners retain global counts: a local empty child is valid.
    if (cegb_ != nullptr) {
      cegb_->UpdateLeafBestSplits(tree, best_leaf, &best_split_info,
                                  &best_split_per_leaf_, next_leaf_id);
    }
    constraints_->BeforeSplit(best_leaf, next_leaf_id,
                              best_split_info.monotone_type);
    return true;
  };

  bool is_numerical_split =
      train_data_->FeatureBinMapper(inner_feature_index)->bin_type() ==
      BinType::NumericalBin;
  if (is_numerical_split) {
    auto threshold_double = train_data_->RealThreshold(
        inner_feature_index, best_split_info.threshold);
    data_partition_->Split(best_leaf, train_data_, inner_feature_index,
                           &best_split_info.threshold, 1,
                           best_split_info.default_left, next_leaf_id);
    if (!commit_partition()) {
      return false;
    }
    // split tree, will return right leaf
    *right_leaf = tree->Split(
        best_leaf, inner_feature_index, best_split_info.feature,
        best_split_info.threshold, threshold_double,
        static_cast<double>(best_split_info.left_output),
        static_cast<double>(best_split_info.right_output),
        static_cast<data_size_t>(best_split_info.left_count),
        static_cast<data_size_t>(best_split_info.right_count),
        static_cast<double>(best_split_info.left_sum_hessian),
        static_cast<double>(best_split_info.right_sum_hessian),
        // store the true split gain in tree model
        static_cast<float>(best_split_info.gain + config_->min_gain_to_split),
        train_data_->FeatureBinMapper(inner_feature_index)->missing_type(),
        best_split_info.default_left);
  } else {
    std::vector<uint32_t> cat_bitset_inner =
        Common::ConstructBitset(best_split_info.cat_threshold.data(),
                                best_split_info.num_cat_threshold);
    std::vector<int> threshold_int(best_split_info.num_cat_threshold);
    for (int i = 0; i < best_split_info.num_cat_threshold; ++i) {
      threshold_int[i] = static_cast<int>(train_data_->RealThreshold(
          inner_feature_index, best_split_info.cat_threshold[i]));
    }
    std::vector<uint32_t> cat_bitset = Common::ConstructBitset(
        threshold_int.data(), best_split_info.num_cat_threshold);

    data_partition_->Split(best_leaf, train_data_, inner_feature_index,
                           cat_bitset_inner.data(),
                           static_cast<int>(cat_bitset_inner.size()),
                           best_split_info.default_left, next_leaf_id);

    if (!commit_partition()) {
      return false;
    }

    *right_leaf = tree->SplitCategorical(
        best_leaf, inner_feature_index, best_split_info.feature,
        cat_bitset_inner.data(), static_cast<int>(cat_bitset_inner.size()),
        cat_bitset.data(), static_cast<int>(cat_bitset.size()),
        static_cast<double>(best_split_info.left_output),
        static_cast<double>(best_split_info.right_output),
        static_cast<data_size_t>(best_split_info.left_count),
        static_cast<data_size_t>(best_split_info.right_count),
        static_cast<double>(best_split_info.left_sum_hessian),
        static_cast<double>(best_split_info.right_sum_hessian),
        // store the true split gain in tree model
        static_cast<float>(best_split_info.gain + config_->min_gain_to_split),
        train_data_->FeatureBinMapper(inner_feature_index)->missing_type());
  }

#ifdef DEBUG
  CHECK(*right_leaf == next_leaf_id);
#endif

  // init the leaves that used on next iteration
  if (best_split_info.left_count < best_split_info.right_count) {
    CHECK_GT(best_split_info.left_count, 0);
    smaller_leaf_splits_->Init(*left_leaf, data_partition_.get(),
                               best_split_info.left_sum_gradient,
                               best_split_info.left_sum_hessian,
                               best_split_info.left_output);
    larger_leaf_splits_->Init(*right_leaf, data_partition_.get(),
                              best_split_info.right_sum_gradient,
                              best_split_info.right_sum_hessian,
                              best_split_info.right_output);
  } else {
    CHECK_GT(best_split_info.right_count, 0);
    smaller_leaf_splits_->Init(*right_leaf, data_partition_.get(),
                               best_split_info.right_sum_gradient,
                               best_split_info.right_sum_hessian,
                               best_split_info.right_output);
    larger_leaf_splits_->Init(*left_leaf, data_partition_.get(),
                              best_split_info.left_sum_gradient,
                              best_split_info.left_sum_hessian,
                              best_split_info.left_output);
  }

  auto leaves_need_update = constraints_->Update(
      is_numerical_split, *left_leaf, *right_leaf,
      best_split_info.monotone_type, best_split_info.right_output,
      best_split_info.left_output, inner_feature_index, best_split_info,
      best_split_per_leaf_);
  // update leave outputs if needed
  for (auto leaf : leaves_need_update) {
    RecomputeBestSplitForLeaf(tree, leaf, &best_split_per_leaf_[leaf]);
  }
  return true;
}

void SerialTreeLearner::RenewTreeOutput(Tree* tree, const ObjectiveFunction* obj, std::function<double(const label_t*, int)> residual_getter,
                                        data_size_t total_num_data, const data_size_t* bag_indices, data_size_t bag_cnt, const double* /*train_score*/) const {
  if (obj != nullptr && obj->IsRenewTreeOutput()) {
    CHECK_LE(tree->num_leaves(), data_partition_->num_leaves());
    const data_size_t* bag_mapper = nullptr;
    if (total_num_data != num_data_) {
      CHECK_EQ(bag_cnt, num_data_);
      bag_mapper = bag_indices;
    }
    std::vector<int> n_nozeroworker_perleaf(tree->num_leaves(), 1);
    int num_machines = Network::num_machines();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int i = 0; i < tree->num_leaves(); ++i) {
      const double output = static_cast<double>(tree->LeafOutput(i));
      data_size_t cnt_leaf_data = 0;
      auto index_mapper = data_partition_->GetIndexOnLeaf(i, &cnt_leaf_data);
      if (cnt_leaf_data > 0) {
        // bag_mapper[index_mapper[i]]
        const double new_output = obj->RenewTreeOutput(output, residual_getter, index_mapper, bag_mapper, cnt_leaf_data);
        tree->SetLeafOutput(i, new_output);
      } else {
        CHECK_GT(num_machines, 1);
        tree->SetLeafOutput(i, 0.0);
        n_nozeroworker_perleaf[i] = 0;
      }
    }
    if (num_machines > 1) {
      std::vector<double> outputs(tree->num_leaves());
      for (int i = 0; i < tree->num_leaves(); ++i) {
        outputs[i] = static_cast<double>(tree->LeafOutput(i));
      }
      outputs = Network::GlobalSum(&outputs);
      n_nozeroworker_perleaf = Network::GlobalSum(&n_nozeroworker_perleaf);
      for (int i = 0; i < tree->num_leaves(); ++i) {
        if (n_nozeroworker_perleaf[i] > 0) {
          tree->SetLeafOutput(i, outputs[i] / n_nozeroworker_perleaf[i]);
        }
      }
    }
  }
}

void SerialTreeLearner::ComputeBestSplitForFeatureWithScratch(
    FeatureHistogram* histogram_array_, int feature_index, int real_fidx,
    int8_t is_feature_used, int num_data, const LeafSplits* leaf_splits,
    SplitInfo* best_split, double parent_output, SplitInfo* scratch_split) {
  bool is_feature_numerical = train_data_->FeatureBinMapper(feature_index)
                                  ->bin_type() == BinType::NumericalBin;
  if (is_feature_numerical & !config_->monotone_constraints.empty()) {
    constraints_->RecomputeConstraintsIfNeeded(
        constraints_.get(), feature_index, ~(leaf_splits->leaf_index()),
        train_data_->FeatureNumBin(feature_index));
  }
  scratch_split->ResetAll();
  histogram_array_[feature_index].FindBestThreshold(
      leaf_splits->sum_gradients(), leaf_splits->sum_hessians(), num_data,
      constraints_->GetFeatureConstraint(leaf_splits->leaf_index(), feature_index), parent_output, scratch_split);
  scratch_split->feature = real_fidx;
  if (cegb_ != nullptr) {
    scratch_split->gain -=
        cegb_->DeltaGain(feature_index, real_fidx, leaf_splits->leaf_index(),
                         num_data, *scratch_split);
  }
  if (scratch_split->monotone_type != 0) {
    double penalty = constraints_->ComputeMonotoneSplitGainPenalty(
        leaf_splits->leaf_index(), config_->monotone_penalty);
    scratch_split->gain *= penalty;
  }
  // it is needed to filter the features after the above code.
  // Otherwise, the `is_splittable` in `FeatureHistogram` will be wrong, and cause some features being accidentally filtered in the later nodes.
  if (*scratch_split > *best_split && is_feature_used) {
    *best_split = *scratch_split;
  }
}

void SerialTreeLearner::ComputeBestSplitForFeature(
    FeatureHistogram* histogram_array_, int feature_index, int real_fidx,
    int8_t is_feature_used, int num_data, const LeafSplits* leaf_splits,
    SplitInfo* best_split, double parent_output) {
  SplitInfo new_split;
  ComputeBestSplitForFeatureWithScratch(
      histogram_array_, feature_index, real_fidx, is_feature_used, num_data,
      leaf_splits, best_split, parent_output, &new_split);
}

double SerialTreeLearner::GetParentOutput(const Tree* tree, const LeafSplits* leaf_splits) const {
  double parent_output;
  if (tree->num_leaves() == 1) {
    // for root leaf the "parent" output is its own output because we don't apply any smoothing to the root
    parent_output = FeatureHistogram::CalculateSplittedLeafOutput<true, true, true, false>(
      leaf_splits->sum_gradients(), leaf_splits->sum_hessians(), config_->lambda_l1,
      config_->lambda_l2, config_->max_delta_step, BasicConstraint(),
      config_->path_smooth, static_cast<data_size_t>(leaf_splits->num_data_in_leaf()), 0);
  } else {
    parent_output = leaf_splits->weight();
  }
  return parent_output;
}

void SerialTreeLearner::RecomputeBestSplitForLeaf(Tree* tree, int leaf, SplitInfo* split) {
  FeatureHistogram* histogram_array_;
  if (!histogram_pool_.Get(leaf, &histogram_array_)) {
    Log::Warning(
        "Get historical Histogram for leaf %d failed, will skip the "
        "``RecomputeBestSplitForLeaf``",
        leaf);
    return;
  }
  double sum_gradients = split->left_sum_gradient + split->right_sum_gradient;
  double sum_hessians = split->left_sum_hessian + split->right_sum_hessian;
  int num_data = split->left_count + split->right_count;

  const int num_threads = share_state_->num_threads;
  smaller_best_splits_.resize(num_threads);
  thread_split_scratch_.resize(num_threads);
  for (int t = 0; t < num_threads; ++t) {
    smaller_best_splits_[t].info.ResetAll();
  }
  LeafSplits leaf_splits(num_data, config_);
  leaf_splits.Init(leaf, sum_gradients, sum_hessians);

  // can't use GetParentOutput because leaf_splits doesn't have weight property set
  double parent_output = 0;
  if (config_->path_smooth > kEpsilon) {
    parent_output = FeatureHistogram::CalculateSplittedLeafOutput<true, true, true, false>(
      sum_gradients, sum_hessians, config_->lambda_l1, config_->lambda_l2, config_->max_delta_step,
      BasicConstraint(), config_->path_smooth, static_cast<data_size_t>(num_data), 0);
  }

  OMP_INIT_EX();
// find splits
  const std::vector<int8_t>& node_used_features =
      col_sampler_.GetByNode(tree, leaf, &smaller_node_used_features_scratch_);
  const int8_t* node_used_ptr = node_used_features.data();
#pragma omp parallel for schedule(static) num_threads(num_threads)
  for (int feature_index = 0; feature_index < num_features_; ++feature_index) {
    OMP_LOOP_EX_BEGIN();
    if (!col_sampler_.is_feature_used_bytree()[feature_index] ||
        !histogram_array_[feature_index].is_splittable()) {
      continue;
    }
    const int tid = omp_get_thread_num();
    int real_fidx = train_data_->RealFeatureIndex(feature_index);
    ComputeBestSplitForFeatureWithScratch(
        histogram_array_, feature_index, real_fidx, node_used_ptr[feature_index],
        num_data, &leaf_splits, &smaller_best_splits_[tid].info, parent_output,
        &thread_split_scratch_[tid].info);

    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();
  auto best_idx = ArrayArgs<AlignedSplitInfo>::ArgMax(smaller_best_splits_);
  *split = smaller_best_splits_[best_idx].info;
}

namespace {

inline uint64_t CpuObMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double CpuObRandUniform(uint64_t* state) {
  *state = CpuObMix64(*state);
  return static_cast<double>((*state >> 11) & ((1ULL << 53) - 1)) * (1.0 / static_cast<double>(1ULL << 53));
}

inline double CpuObThresholdL1(double sum_g, double l1) {
  if (l1 <= 0.0) return sum_g;
  const double a = std::fabs(sum_g);
  if (a > l1) return (sum_g > 0.0) ? (sum_g - l1) : (sum_g + l1);
  return 0.0;
}

inline double CpuObLeafOutput(double sum_g, double sum_h, data_size_t cnt, double parent_out, const Config* cfg) {
  if (cnt <= 0) return parent_out;
  const double l1 = cfg->lambda_l1;
  const double l2 = cfg->lambda_l2;
  const double max_delta = cfg->max_delta_step;
  const double ps = cfg->path_smooth;
  double out = 0.0;
  if (ps > kEpsilon) {
    const double reg_g = CpuObThresholdL1(sum_g - ps * parent_out, l1);
    const double denom = sum_h + l2 + ps;
    out = (denom > kEpsilon) ? (-reg_g / denom) : 0.0;
  } else {
    const double reg_g = CpuObThresholdL1(sum_g, l1);
    const double denom = sum_h + l2;
    out = (denom > kEpsilon) ? (-reg_g / denom) : 0.0;
  }
  if (max_delta > 0.0) {
    if (out > max_delta) out = max_delta;
    if (out < -max_delta) out = -max_delta;
  }
  return out;
}

inline double CpuObLeafGain(double sum_g, double sum_h, data_size_t cnt, double parent_out, const Config* cfg) {
  if (cnt <= 0) return 0.0;
  const double l1 = cfg->lambda_l1;
  const double l2 = cfg->lambda_l2;
  const double max_delta = cfg->max_delta_step;
  const double ps = cfg->path_smooth;
  if (max_delta <= 0.0 && ps <= kEpsilon) {
    const double reg_g = CpuObThresholdL1(sum_g, l1);
    const double denom = sum_h + l2;
    return (denom > kEpsilon) ? ((reg_g * reg_g) / denom) : 0.0;
  }
  const double out = CpuObLeafOutput(sum_g, sum_h, cnt, parent_out, cfg);
  double eff_g = sum_g;
  double eff_h = sum_h + l2;
  if (ps > kEpsilon) {
    eff_g -= ps * parent_out;
    eff_h += ps;
  }
  const double reg_g = CpuObThresholdL1(eff_g, l1);
  return -2.0 * reg_g * out - eff_h * out * out;
}

}  // namespace

void SerialTreeLearner::TrainSparseOblique(Tree* tree) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::TrainSparseOblique", global_timer);
  const uint64_t tree_counter = sparse_oblique_tree_counter_++;
  const int max_leaves = std::max(2, config_->num_leaves);
  const int max_depth = config_->max_depth > 0 ? config_->max_depth : 64;
  const int num_threads = std::max(1, share_state_->num_threads);
  constexpr int kHistBins = 128;

  const LeafSplits* root_splits = RootLeafSplits();
  const data_size_t root_cnt = RootLeafCount();
  const double root_g = root_splits->sum_gradients();
  const double root_h = root_splits->sum_hessians();
  const double root_out = CpuObLeafOutput(root_g, root_h, root_cnt, 0.0, config_);
  const double root_gain = CpuObLeafGain(root_g, root_h, root_cnt, 0.0, config_);
  tree->SetLeafOutput(0, root_out);

  if (num_features_ <= 0 || root_cnt < 2 * config_->min_data_in_leaf) {
    return;
  }

  // Materialize normalized float column cache for sampled numerical features once per tree.
  struct NumColInfo {
    int inner_feature = -1;
    int real_feature = -1;
    double center = 0.0;
    double scale = 1.0;
    std::vector<float> norm_col;
  };
  const std::vector<int8_t>& used_bytree = col_sampler_.is_feature_used_bytree();
  std::vector<NumColInfo> num_cols;
  for (int f = 0; f < num_features_; ++f) {
    if (!used_bytree[static_cast<size_t>(f)]) continue;
    const BinMapper* bm = train_data_->FeatureBinMapper(f);
    if (bm->bin_type() != BinType::NumericalBin || bm->num_bin() <= 1) continue;
    const int nb = bm->num_bin();
    const bool has_nan = (bm->missing_type() == MissingType::NaN);
    const int valid_nb = has_nan ? (nb - 1) : nb;
    if (valid_nb <= 1) continue;

    std::vector<double> raw_vals(static_cast<size_t>(valid_nb));
    double vmin = std::numeric_limits<double>::infinity();
    double vmax = -std::numeric_limits<double>::infinity();
    double sum = 0.0, sum2 = 0.0;
    for (int b = 0; b < valid_nb; ++b) {
      const double v = bm->BinRepresentativeValue(static_cast<uint32_t>(b));
      raw_vals[static_cast<size_t>(b)] = v;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
      sum += v;
      sum2 += v * v;
    }
    double center = 0.0;
    double scale = 1.0;
    if (config_->sparse_oblique_normalization == "min_max") {
      center = vmin;
      scale = std::max(vmax - vmin, 1e-12);
    } else if (config_->sparse_oblique_normalization == "standard_deviation") {
      const double mean = sum / static_cast<double>(valid_nb);
      const double var = std::max(0.0, sum2 / static_cast<double>(valid_nb) - mean * mean);
      center = mean;
      scale = std::max(std::sqrt(var), 1e-12);
    }
    std::vector<float> lut(static_cast<size_t>(nb), 0.0f);
    for (int b = 0; b < valid_nb; ++b) {
      lut[static_cast<size_t>(b)] = static_cast<float>((raw_vals[static_cast<size_t>(b)] - center) / scale);
    }

    NumColInfo ci;
    ci.inner_feature = f;
    ci.real_feature = train_data_->RealFeatureIndex(f);
    ci.center = center;
    ci.scale = scale;
    ci.norm_col.resize(static_cast<size_t>(num_data_));
    num_cols.push_back(std::move(ci));
    // Populate normalized column values via FeatureIterator.
    auto& dst = num_cols.back().norm_col;
    std::unique_ptr<BinIterator> it(train_data_->FeatureIterator(f));
    it->Reset(0);
    for (data_size_t r = 0; r < num_data_; ++r) {
      dst[static_cast<size_t>(r)] = lut[it->Get(r)];
    }
  }

  const int num_num_cols = static_cast<int>(num_cols.size());
  if (num_num_cols == 0) {
    return;
  }

  struct CpuLeafState {
    int depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    data_size_t count = 0;
    double output = 0.0;
    double gain = 0.0;
    bool has_split = false;
    double split_gain = kMinScore;
    double threshold_norm = 0.0;
    std::vector<int> split_col_slots;
    std::vector<double> split_weights_norm;
  };

  std::vector<CpuLeafState> leaves(1);
  leaves[0].depth = 0;
  leaves[0].sum_g = root_g;
  leaves[0].sum_h = root_h;
  leaves[0].count = root_cnt;
  leaves[0].output = root_out;
  leaves[0].gain = root_gain;

  const bool binary_weights = (config_->sparse_oblique_weights == "binary");
  const double density = std::max(1.0, config_->sparse_oblique_projection_density_factor);

  auto eval_leaf = [&](int leaf_id) {
    CpuLeafState& ls = leaves[static_cast<size_t>(leaf_id)];
    ls.has_split = false;
    ls.split_gain = kMinScore;
    if (ls.depth >= max_depth || ls.count < 2 * config_->min_data_in_leaf) {
      return;
    }
    std::vector<int> active_slots;
    if (config_->feature_fraction_bynode < 1.0 - kEpsilon) {
      const std::vector<int8_t>& mask = col_sampler_.GetByNode(tree, leaf_id, &smaller_node_used_features_scratch_);
      for (int s = 0; s < num_num_cols; ++s) {
        if (mask[static_cast<size_t>(num_cols[static_cast<size_t>(s)].inner_feature)]) {
          active_slots.push_back(s);
        }
      }
    } else {
      active_slots.resize(static_cast<size_t>(num_num_cols));
      for (int s = 0; s < num_num_cols; ++s) active_slots[static_cast<size_t>(s)] = s;
    }
    const int P = static_cast<int>(active_slots.size());
    if (P == 0) return;

    const int n_ob_proj = std::min<int>(
        config_->sparse_oblique_max_num_projections,
        std::max<int>(1, static_cast<int>(std::ceil(std::pow(static_cast<double>(P),
                                                             config_->sparse_oblique_num_projections_exponent)))));
    const int n_axis_proj = std::min<int>(P, 64);

    struct ProjDef {
      std::vector<int> cols;
      std::vector<double> wts;
    };
    std::vector<ProjDef> projs;
    projs.reserve(static_cast<size_t>(n_axis_proj + n_ob_proj));

    uint64_t rng = CpuObMix64(
        (static_cast<uint64_t>(config_->sparse_oblique_seed) << 32) ^
        (tree_counter * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<uint64_t>(leaf_id) << 16) ^
        static_cast<uint64_t>(ls.depth));

    for (int a = 0; a < n_axis_proj; ++a) {
      const int idx = (n_axis_proj == P) ? a : static_cast<int>(CpuObMix64(++rng) % static_cast<uint64_t>(P));
      projs.push_back(ProjDef{{active_slots[static_cast<size_t>(idx)]}, {1.0}});
    }
    std::vector<int> perm = active_slots;
    const int max_k = std::min<int>(P, std::max<int>(2, static_cast<int>(std::ceil(density * 2.0))));
    const int min_k = std::min<int>(P, 2);
    for (int m = 0; m < n_ob_proj; ++m) {
      int k = min_k;
      if (max_k > min_k) {
        const double u = CpuObRandUniform(&rng);
        k = min_k + static_cast<int>(u * static_cast<double>(max_k - min_k + 1));
        if (k > max_k) k = max_k;
      }
      ProjDef pd;
      pd.cols.reserve(static_cast<size_t>(k));
      pd.wts.reserve(static_cast<size_t>(k));
      for (int j = 0; j < k; ++j) {
        const int swap_i = j + static_cast<int>(CpuObMix64(++rng) % static_cast<uint64_t>(P - j));
        std::swap(perm[static_cast<size_t>(j)], perm[static_cast<size_t>(swap_i)]);
        pd.cols.push_back(perm[static_cast<size_t>(j)]);
        double w = 1.0;
        if (binary_weights) {
          w = ((CpuObMix64(++rng) & 1ULL) != 0ULL) ? 1.0 : -1.0;
        } else {
          const double mag = 0.05 + 0.95 * CpuObRandUniform(&rng);
          w = ((CpuObMix64(++rng) & 1ULL) != 0ULL) ? mag : -mag;
        }
        pd.wts.push_back(w);
      }
      projs.push_back(std::move(pd));
    }

    data_size_t cnt = 0;
    const data_size_t* idx_ptr = data_partition_->GetIndexOnLeaf(leaf_id, &cnt);
    const int n_total = static_cast<int>(projs.size());
    std::vector<double> best_gains(static_cast<size_t>(n_total), kMinScore);
    std::vector<double> best_thrs(static_cast<size_t>(n_total), 0.0);

    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
    for (int p = 0; p < n_total; ++p) {
      const ProjDef& pd = projs[static_cast<size_t>(p)];
      const size_t k = pd.cols.size();
      std::vector<double> zvals(static_cast<size_t>(cnt));
      double z_min = std::numeric_limits<double>::infinity();
      double z_max = -std::numeric_limits<double>::infinity();
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t row = idx_ptr[i];
        double z = 0.0;
        for (size_t j = 0; j < k; ++j) {
          z += pd.wts[j] * static_cast<double>(num_cols[static_cast<size_t>(pd.cols[j])].norm_col[static_cast<size_t>(row)]);
        }
        zvals[static_cast<size_t>(i)] = z;
        if (z < z_min) z_min = z;
        if (z > z_max) z_max = z;
      }
      const double span = z_max - z_min;
      if (!(span > 1e-12)) continue;
      const double inv_span = static_cast<double>(kHistBins - 1) / span;
      double hg[kHistBins] = {};
      double hh[kHistBins] = {};
      data_size_t hc[kHistBins] = {};
      double bin_max[kHistBins];
      double bin_min[kHistBins];
      for (int b = 0; b < kHistBins; ++b) {
        bin_max[b] = -std::numeric_limits<double>::infinity();
        bin_min[b] = std::numeric_limits<double>::infinity();
      }
      for (data_size_t i = 0; i < cnt; ++i) {
        const double z = zvals[static_cast<size_t>(i)];
        int b = static_cast<int>((z - z_min) * inv_span);
        if (b < 0) b = 0;
        if (b >= kHistBins) b = kHistBins - 1;
        const data_size_t row = idx_ptr[i];
        hg[b] += static_cast<double>(gradients_[row]);
        hh[b] += static_cast<double>(hessians_[row]);
        ++hc[b];
        if (z > bin_max[b]) bin_max[b] = z;
        if (z < bin_min[b]) bin_min[b] = z;
      }
      double lg = 0.0, lh = 0.0;
      data_size_t lc = 0;
      double bg = kMinScore;
      int bb = -1;
      for (int b = 0; b < kHistBins - 1; ++b) {
        lg += hg[b];
        lh += hh[b];
        lc += hc[b];
        const data_size_t rc = cnt - lc;
        const double rh = ls.sum_h - lh;
        if (lc < config_->min_data_in_leaf || rc < config_->min_data_in_leaf ||
            lh < config_->min_sum_hessian_in_leaf || rh < config_->min_sum_hessian_in_leaf) {
          continue;
        }
        const double rg = ls.sum_g - lg;
        const double delta =
            CpuObLeafGain(lg, lh, lc, ls.output, config_) +
            CpuObLeafGain(rg, rh, rc, ls.output, config_) -
            ls.gain;
        if (delta > config_->min_gain_to_split && delta > bg) {
          bg = delta;
          bb = b;
        }
      }
      if (bb >= 0) {
        double left_max = -std::numeric_limits<double>::infinity();
        for (int b = 0; b <= bb; ++b) {
          if (hc[b] > 0 && bin_max[b] > left_max) {
            left_max = bin_max[b];
          }
        }
        double right_min = std::numeric_limits<double>::infinity();
        for (int b = bb + 1; b < kHistBins; ++b) {
          if (hc[b] > 0 && bin_min[b] < right_min) {
            right_min = bin_min[b];
          }
        }
        double thr = 0.5 * (left_max + right_min);
        if (!(thr < right_min)) {
          thr = left_max;
        }
        best_gains[static_cast<size_t>(p)] = bg;
        best_thrs[static_cast<size_t>(p)] = thr;
      }
    }

    int win_p = -1;
    double win_g = kMinScore;
    for (int p = 0; p < n_total; ++p) {
      if (best_gains[static_cast<size_t>(p)] > win_g) {
        win_g = best_gains[static_cast<size_t>(p)];
        win_p = p;
      }
    }
    if (win_p >= 0 && win_g > config_->min_gain_to_split) {
      ls.has_split = true;
      ls.split_gain = win_g;
      ls.threshold_norm = best_thrs[static_cast<size_t>(win_p)];
      ls.split_col_slots = projs[static_cast<size_t>(win_p)].cols;
      ls.split_weights_norm = projs[static_cast<size_t>(win_p)].wts;
    }
  };

  eval_leaf(0);

  for (int split_idx = 0; split_idx < max_leaves - 1; ++split_idx) {
    int best_leaf = -1;
    double best_gain = kMinScore;
    for (int l = 0; l < static_cast<int>(leaves.size()); ++l) {
      if (leaves[static_cast<size_t>(l)].has_split && leaves[static_cast<size_t>(l)].split_gain > best_gain) {
        best_gain = leaves[static_cast<size_t>(l)].split_gain;
        best_leaf = l;
      }
    }
    if (best_leaf < 0 || !(best_gain > config_->min_gain_to_split)) {
      break;
    }

    CpuLeafState cur = leaves[static_cast<size_t>(best_leaf)];
    data_size_t cnt = 0;
    const data_size_t* idx_ptr = data_partition_->GetIndexOnLeaf(best_leaf, &cnt);
    std::vector<uint8_t> go_left(static_cast<size_t>(cnt), 0);
    double lg = 0.0, lh = 0.0, rg = 0.0, rh = 0.0;
    data_size_t lc = 0, rc = 0;
    const size_t n_terms = cur.split_col_slots.size();
    for (data_size_t i = 0; i < cnt; ++i) {
      const data_size_t row = idx_ptr[i];
      double z = 0.0;
      for (size_t t = 0; t < n_terms; ++t) {
        z += cur.split_weights_norm[t] *
             static_cast<double>(num_cols[static_cast<size_t>(cur.split_col_slots[t])].norm_col[static_cast<size_t>(row)]);
      }
      if (z <= cur.threshold_norm) {
        go_left[static_cast<size_t>(i)] = 1u;
        lg += static_cast<double>(gradients_[row]);
        lh += static_cast<double>(hessians_[row]);
        ++lc;
      } else {
        rg += static_cast<double>(gradients_[row]);
        rh += static_cast<double>(hessians_[row]);
        ++rc;
      }
    }
    if (lc < config_->min_data_in_leaf || rc < config_->min_data_in_leaf ||
        lh < config_->min_sum_hessian_in_leaf || rh < config_->min_sum_hessian_in_leaf) {
      leaves[static_cast<size_t>(best_leaf)].has_split = false;
      continue;
    }

    const int next_leaf_id = tree->NextLeafId();
    data_partition_->SplitByMask(best_leaf, next_leaf_id, go_left.data());

    std::vector<int> ob_real_feats(n_terms);
    std::vector<double> ob_eff_weights(n_terms);
    std::vector<double> ob_imputes(n_terms);
    double eff_thr = cur.threshold_norm;
    int primary_slot = cur.split_col_slots[0];
    double max_abs_w = -1.0;
    for (size_t t = 0; t < n_terms; ++t) {
      const NumColInfo& ci = num_cols[static_cast<size_t>(cur.split_col_slots[t])];
      const double w_norm = cur.split_weights_norm[t];
      const double w_eff = w_norm / ci.scale;
      ob_real_feats[t] = ci.real_feature;
      ob_eff_weights[t] = w_eff;
      ob_imputes[t] = ci.center;
      eff_thr += w_eff * ci.center;
      if (std::fabs(w_norm) > max_abs_w) {
        max_abs_w = std::fabs(w_norm);
        primary_slot = cur.split_col_slots[t];
      }
    }

    const double lout = CpuObLeafOutput(lg, lh, lc, cur.output, config_);
    const double rout = CpuObLeafOutput(rg, rh, rc, cur.output, config_);
    const double lgain = CpuObLeafGain(lg, lh, lc, cur.output, config_);
    const double rgain = CpuObLeafGain(rg, rh, rc, cur.output, config_);
    const float node_gain = static_cast<float>(std::max(0.0, lgain + rgain - cur.gain));

    const int right_leaf = tree->SplitOblique(
        best_leaf, num_cols[static_cast<size_t>(primary_slot)].inner_feature,
        num_cols[static_cast<size_t>(primary_slot)].real_feature,
        ob_real_feats, ob_eff_weights, ob_imputes, eff_thr,
        lout, rout, lc, rc, lh, rh, node_gain);
    CHECK_EQ(right_leaf, next_leaf_id);

    leaves[static_cast<size_t>(best_leaf)] = CpuLeafState{
        cur.depth + 1, lg, lh, lc, lout, lgain, false, kMinScore, 0.0, {}, {}};
    leaves.push_back(CpuLeafState{
        cur.depth + 1, rg, rh, rc, rout, rgain, false, kMinScore, 0.0, {}, {}});

    if (static_cast<int>(leaves.size()) < max_leaves) {
      eval_leaf(best_leaf);
      eval_leaf(right_leaf);
    }
  }
}

}  // namespace Falcata
