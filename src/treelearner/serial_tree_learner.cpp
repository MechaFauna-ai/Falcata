/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "serial_tree_learner.h"

#include <Falcata/era_split_math.h>
#include <Falcata/network.h>
#include <Falcata/objective_function.h>
#include <Falcata/tree_split_math.h>
#include <Falcata/utils/array_args.h>
#include <Falcata/utils/common.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cost_effective_gradient_boosting.hpp"
#include "oblique_mhld_math.hpp"
#include "serial_vector_leaf.hpp"
#include "serial_vector_leaf_oblivious.hpp"
#include "serial_vector_leaf_reg.hpp"
#include "vector_leaf_histogram.hpp"
#include "vector_leaf_oblivious.hpp"

namespace Falcata {

namespace {

inline uint64_t HonestMix64CPU(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double HonestLeafOutputCPU(
    double sum_g, double sum_h, data_size_t cnt, double parent_out,
    double l1, double l2, double max_delta, double ps) {
  if (cnt <= 0) return parent_out;
  if (!(sum_h + l2 > kEpsilon)) {
    return (ps > kEpsilon) ? SplitGainMath::ApplyPathSmoothing(0.0, ps, cnt, parent_out) : 0.0;
  }
  const bool use_max = (max_delta > 0.0);
  const bool use_smooth = (ps > kEpsilon);
  if (use_max) {
    if (use_smooth) {
      return SplitGainMath::CalculateLeafOutput<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_out);
    }
    return SplitGainMath::CalculateLeafOutput<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_out);
  }
  if (use_smooth) {
    return SplitGainMath::CalculateLeafOutput<true, false, true>(
        sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_out);
  }
  return SplitGainMath::CalculateLeafOutput<true, false, false>(
      sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_out);
}

}  // namespace

SerialTreeLearner::SerialTreeLearner(const Config* config)
    : config_(config), base_config_(config), col_sampler_(config) {
  gradient_discretizer_ = nullptr;
}

SerialTreeLearner::~SerialTreeLearner() {
}

namespace {
/*! \brief Number of leaves whose histograms fit into histogram_pool_size, at least 2 */
int MaxCachedHistograms(const Dataset& train_data, const Config& config) {
  size_t histogram_size = 0;
  for (int i = 0; i < train_data.num_features(); ++i) {
    histogram_size += kHistEntrySize * train_data.FeatureNumBin(i);
  }
  // data without a usable feature has no histograms
  if (config.histogram_pool_size <= 0 || histogram_size == 0) {
    return config.num_leaves;
  }
  const double fitting = config.histogram_pool_size * 1024 * 1024 / static_cast<double>(histogram_size);
  return std::min(config.num_leaves, static_cast<int>(std::max(2.0, std::min<double>(fitting, config.num_leaves))));
}
}  // namespace

void SerialTreeLearner::Init(const Dataset* train_data, bool is_constant_hessian) {
  train_data_ = train_data;
  full_train_data_ = train_data;
  num_data_ = train_data_->num_data();
  num_features_ = train_data_->num_features();
  small_node_search_.InvalidateColumns();
  oblivious_cat_bin_counts_.clear();
  small_node_bins_ok_ = -1;
  int max_cache_size = HostHistogramCacheSize();
  // In wide p >> n col-wise bynode mode, histograms are built directly for only mtry features per node
  // (no parent subtraction), so 2 pool slots suffice and avoid multi-GB host allocations at p >= 100k.
  if (!IsCUDATreeLearner() && !config_->force_row_wise && !config_->use_quantized_grad &&
      col_sampler_.use_node_feature_histograms(num_features_) && num_features_ >= 1024) {
    max_cache_size = 2;
  }
  const bool host_state_unused = HostGrowthStateUnused();

  // push split information for all leaves
  best_split_per_leaf_.resize(config_->num_leaves);
  constraints_.reset(LeafConstraintsBase::Create(base_config_, config_->num_leaves, train_data_->num_features()));
  constraints_->SetFeatureMeta(train_data_);

  // initialize splits for leaf
  smaller_leaf_splits_.reset(new LeafSplits(train_data_->num_data(), config_));
  larger_leaf_splits_.reset(new LeafSplits(train_data_->num_data(), config_));

  // initialize data partition
  data_partition_.reset(new DataPartition(host_state_unused ? 0 : num_data_, config_->num_leaves));
  col_sampler_.SetTrainingData(train_data_);
  // initialize ordered gradients and hessians
  if (!host_state_unused) {
    ordered_gradients_.resize(num_data_);
    ordered_hessians_.resize(num_data_);
  }

  if (config_->use_quantized_grad && !IsCUDATreeLearner()) {
    ConfigureCpuQuantizer(is_constant_hessian, /*preserve_state=*/false,
                          /*rescan_labels=*/true, /*refresh_subcomponents=*/false);
  } else {
    cpu_quantizer_.reset();
    if (!IsCUDATreeLearner()) {
      SyncRareBinaryStepLimitConfig(false, /*refresh_subcomponents=*/false);
    }
  }

  GetShareStates(train_data_, is_constant_hessian, true);
  if (!host_state_unused) {
    histogram_pool_.DynamicChangeSize(train_data_,
    share_state_->num_hist_total_bin(),
    share_state_->feature_hist_offsets(),
    config_, max_cache_size, config_->num_leaves, HostHistogramsOnDemand());
  }
  Log::Info("Number of data points in the train set: %d, number of used features: %d", num_data_, num_features_);
  if (config_->tree_growth != std::string("oblivious") && CostEfficientGradientBoosting::IsEnable(config_)) {
    cegb_.reset(new CostEfficientGradientBoosting(this));
    cegb_->Init();
  } else {
    cegb_.reset();
  }
  if (!IsCUDATreeLearner() && config_->tree_growth == std::string("oblivious") &&
      ObliviousCEGBState::HasPenaltyConfig(config_)) {
    oblivious_cegb_.Configure(base_config_, train_data_, /*preserve_history=*/false);
  } else {
    oblivious_cegb_.Reset();
  }
}

void SerialTreeLearner::GetShareStates(const Dataset* dataset,
                                       bool is_constant_hessian,
                                       bool is_first_time) {
  const bool use_packed_int_share_states = config_->use_quantized_grad && IsCUDATreeLearner() && !IsWideColParallelMode();
  score_t* ordered_int_gh = gradient_discretizer_ != nullptr
      ? reinterpret_cast<score_t*>(gradient_discretizer_->ordered_int_gradients_and_hessians())
      : nullptr;
  if (is_first_time) {
    if (use_packed_int_share_states) {
      CHECK(ordered_int_gh != nullptr || config_->force_col_wise || config_->force_row_wise);
      share_state_.reset(dataset->GetShareStates<true, 32>(
        ordered_int_gh, nullptr,
        col_sampler_.is_feature_used_bytree(), is_constant_hessian,
        config_->force_col_wise, config_->force_row_wise, config_->num_grad_quant_bins,
        IsCUDATreeLearner(), config_->deterministic));
    } else {
      const bool auto_col_wise_wide =
          IsWideColParallelMode() ||
          (!IsCUDATreeLearner() && !config_->force_row_wise &&
           col_sampler_.use_node_feature_histograms(dataset->num_features()) && dataset->num_features() >= 1024);
      share_state_.reset(dataset->GetShareStates<false, 0>(
          ordered_gradients_.data(), ordered_hessians_.data(),
          col_sampler_.is_feature_used_bytree(), is_constant_hessian,
          config_->force_col_wise || auto_col_wise_wide,
          IsWideColParallelMode() ? false : config_->force_row_wise,
          config_->num_grad_quant_bins, IsCUDATreeLearner(), config_->deterministic));
    }
  } else {
    CHECK_NOTNULL(share_state_);
    // cannot change is_hist_col_wise during training
    if (use_packed_int_share_states) {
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
  if (constraints_ != nullptr) {
    constraints_->SetFeatureMeta(train_data_);
  }
  // a bagging subset is refilled in place, so its address does not tell that the rows changed
  small_node_search_.InvalidateColumns();
  oblivious_cat_bin_counts_.clear();
  if (reset_multi_val_bin) {
    // (a bagging subset has the bins of the full data)
    small_node_bins_ok_ = -1;
  }

  // initialize splits for leaf
  smaller_leaf_splits_->ResetNumData(num_data_);
  larger_leaf_splits_->ResetNumData(num_data_);

  // initialize data partition
  data_partition_->ResetNumData(num_data_);
  if (reset_multi_val_bin) {
    honest_orig_used_indices_ = nullptr;
    honest_orig_num_used_ = 0;
    honest_est_active_ = false;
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
                               config_, HostHistogramsOnDemand());
    }
  }

  // initialize ordered gradients and hessians
  ordered_gradients_.resize(num_data_);
  ordered_hessians_.resize(num_data_);
  if (cegb_ != nullptr) {
    cegb_->ResetForNewData();
  }
  if (train_data_ == full_train_data_) {
    if (!IsCUDATreeLearner() && config_->use_quantized_grad) {
      ConfigureCpuQuantizer(is_constant_hessian);
    }
    if (!IsCUDATreeLearner() && config_->tree_growth == std::string("oblivious") &&
        ObliviousCEGBState::HasPenaltyConfig(config_)) {
      oblivious_cegb_.Configure(base_config_, train_data_, /*preserve_history=*/false);
    } else {
      oblivious_cegb_.Reset();
    }
  }
}

void SerialTreeLearner::ResetAfterFailedFirstIter() {
  if (cpu_quantizer_ != nullptr && share_state_ != nullptr) {
    ConfigureCpuQuantizer(share_state_->is_constant_hessian, /*preserve_state=*/false);
  }
  if (config_ != nullptr) {
    col_sampler_.SetConfig(config_);
    col_sampler_.SetRandom(Random(config_->feature_fraction_seed));
    col_sampler_.ResetTreeIndex();
    if (train_data_ != nullptr) {
      col_sampler_.SetTrainingData(train_data_);
    }
  }
  vec_tree_count_ = 0;
  vec_sketch_iter_ = 0;
  honest_tree_counter_ = 0;
  missing_policy_tree_counter_ = 0;
}

void SerialTreeLearner::ResetConfig(const Config* config) {
  std::unique_ptr<Config> old_rare_holder = std::move(rare_step_config_);
  base_config_ = config;
  // intermediate and advanced monotone constraints revise the splits of older leaves: after a change to one of them, a
  // pool that was limited so far must hold the histograms of all leaves
  const bool pool_too_small = config->HasMonotoneConstraint() &&
                              config->monotone_constraints_method != std::string("basic") && !HostGrowthStateUnused() &&
                              histogram_pool_.cache_size() < config->num_leaves;
  if (config_->num_leaves != config->num_leaves || config_->histogram_pool_size != config->histogram_pool_size ||
      pool_too_small) {
    config_ = config;
    const int max_cache_size = HostHistogramCacheSize();
    if (!HostGrowthStateUnused()) {
      histogram_pool_.DynamicChangeSize(train_data_,
      share_state_->num_hist_total_bin(),
      share_state_->feature_hist_offsets(),
      config_, max_cache_size, config_->num_leaves, HostHistogramsOnDemand());
    }

    // push split information for all leaves
    best_split_per_leaf_.resize(config_->num_leaves);
    data_partition_->ResetLeaves(config_->num_leaves);
  } else {
    config_ = config;
  }
  col_sampler_.SetConfig(config_);
  histogram_pool_.ResetConfig(train_data_, config_);
  if (config_->tree_growth != std::string("oblivious") && CostEfficientGradientBoosting::IsEnable(config_)) {
    if (cegb_ == nullptr) {
      cegb_.reset(new CostEfficientGradientBoosting(this));
    }
    cegb_->Init();
  } else {
    // a config without CEGB (or oblivious mode which uses oblivious_cegb_), e.g. the old one restored after
    // a rejected reset_parameter: drop the leaf-wise CEGB state so it does not waste memory or overflow.
    cegb_.reset();
  }
  if (!IsCUDATreeLearner() && config_->tree_growth == std::string("oblivious") &&
      (ObliviousCEGBState::HasPenaltyConfig(config_) || oblivious_cegb_.TrackLazyHistory())) {
    oblivious_cegb_.Configure(base_config_, train_data_, /*preserve_history=*/true);
  } else {
    oblivious_cegb_.Reset();
  }
  constraints_.reset(LeafConstraintsBase::Create(base_config_, config_->num_leaves, train_data_->num_features()));
  constraints_->SetFeatureMeta(train_data_);
  if (!config_->honest && honest_est_active_) {
    honest_est_active_ = false;
    if (data_partition_ != nullptr) {
      data_partition_->SetUsedDataIndices(honest_orig_used_indices_, honest_orig_num_used_);
    }
  }
  if (!IsCUDATreeLearner()) {
    if (config_->use_quantized_grad) {
      ConfigureCpuQuantizer(share_state_ != nullptr ? share_state_->is_constant_hessian : false,
                            /*preserve_state=*/true, /*rescan_labels=*/false);
    } else {
      cpu_quantizer_.reset();
      quant_hessian_ridge_ = 0.0;
      histogram_pool_.SetExtraL2(0.0);
      SyncRareBinaryStepLimitConfig(false, /*refresh_subcomponents=*/true);
    }
  }
}

Tree* SerialTreeLearner::Train(const score_t* gradients, const score_t *hessians, bool /*is_first_tree*/) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::Train", global_timer);
  gradients_ = gradients;
  hessians_ = hessians;
  cpu_scalar_quant_hess_scale_ = 0.0;
  int num_threads = OMP_NUM_THREADS();
  if (share_state_->num_threads != num_threads && share_state_->num_threads > 0) {
    Log::Warning(
        "Detected that num_threads changed during training (from %d to %d), "
        "it may cause unexpected errors.",
        share_state_->num_threads, num_threads);
  }
  share_state_->num_threads = num_threads;

  honest_est_active_ = false;
  if (config_->tree_mode == std::string("vector_leaf") && config_->num_class > 1) {
    return TrainVectorLeaf(gradients, hessians);
  }
  bool honest_for_this_tree = false;
  if (config_->honest) {
    const data_size_t active_cnt = (honest_orig_used_indices_ != nullptr) ? honest_orig_num_used_ : num_data_;
    const uint64_t sep_id = config_->honest_fixed_separation ? 0ULL : honest_tree_counter_;
    ++honest_tree_counter_;
    honest_struct_indices_.clear();
    honest_est_indices_.clear();
    if (active_cnt >= 2) {
      const uint64_t key_base = HonestMix64CPU(
          (static_cast<uint64_t>(static_cast<uint32_t>(config_->honest_seed)) << 32) ^
          (sep_id * 0x517cc1b727220a95ULL) ^ 0x243f6a8885a308d3ULL);
      const long double scaled =
          static_cast<long double>(config_->honest_ratio_leaf_examples) * 18446744073709551616.0L;
      const uint64_t est_thresh = (scaled >= 18446744073709551615.0L)
                                      ? UINT64_MAX
                                      : static_cast<uint64_t>(scaled);
      honest_struct_indices_.reserve(static_cast<size_t>(active_cnt));
      honest_est_indices_.reserve(static_cast<size_t>(active_cnt));
      const data_size_t* subset_global_ids =
          (honest_orig_used_indices_ == nullptr && train_data_ != full_train_data_ &&
           share_state_->bagging_use_indices != nullptr && share_state_->bagging_indices_cnt == active_cnt)
              ? share_state_->bagging_use_indices
              : nullptr;
      for (data_size_t i = 0; i < active_cnt; ++i) {
        const data_size_t row = (honest_orig_used_indices_ != nullptr) ? honest_orig_used_indices_[i] : i;
        const data_size_t hash_row = (subset_global_ids != nullptr) ? subset_global_ids[i] : row;
        const uint64_t h = HonestMix64CPU(key_base ^ (static_cast<uint64_t>(hash_row) * 0x9e3779b97f4a7c15ULL));
        if (h < est_thresh) {
          honest_est_indices_.push_back(row);
        } else {
          honest_struct_indices_.push_back(row);
        }
      }
    }
    int can_use_honest = (!honest_struct_indices_.empty() && !honest_est_indices_.empty()) ? 1 : 0;
    if (IsDataParallel() && Network::num_machines() > 1) {
      // Coordinate fallback collectively across all data-parallel workers so every rank agrees
      // on honest_for_this_tree and enters/skips the post-tree estimation GlobalSum together.
      can_use_honest = Network::GlobalSyncUpByMin(can_use_honest);
    }
    if (can_use_honest > 0) {
      data_partition_->SetUsedDataIndices(
          honest_struct_indices_.data(), static_cast<data_size_t>(honest_struct_indices_.size()));
      honest_for_this_tree = true;
    } else {
      data_partition_->SetUsedDataIndices(honest_orig_used_indices_, honest_orig_num_used_);
    }
  }

  // some initial works before training
  BeforeTrain();
  const uint64_t cur_missing_tree_id = missing_policy_tree_counter_++;
  (void)cur_missing_tree_id;

  bool track_branch_features = !(config_->interaction_constraints_vector.empty());
  auto tree = std::unique_ptr<Tree>(new Tree(config_->num_leaves, track_branch_features, false));
  auto tree_ptr = tree.get();
  constraints_->ShareTreePointer(tree_ptr);

  // set the root value by hand, as it is not handled by splits
  const LeafSplits* root_splits = RootLeafSplits();
  tree->SetLeafOutput(0, FeatureHistogram::CalculateSplittedLeafOutput<true, true, true, false>(
    root_splits->sum_gradients(), root_splits->sum_hessians(),
    config_->lambda_l1, config_->lambda_l2 + quant_hessian_ridge_, config_->max_delta_step,
    BasicConstraint(), config_->path_smooth, RootLeafCount(), 0));

  // root leaf
  int left_leaf = 0;
  int cur_depth = 1;
  // only root leaf can be splitted on first time
  int right_leaf = -1;

  if (config_->tree_growth == std::string("oblivious")) {
    TrainOblivious(tree_ptr);
    cur_depth = 0;
    for (int i = 0; i < tree->num_leaves(); ++i) {
      cur_depth = std::max(cur_depth, tree->leaf_depth(i));
    }
  } else if (config_->split_axis == std::string("sparse_oblique")) {
    TrainSparseOblique(tree_ptr);
    cur_depth = 0;
    for (int i = 0; i < tree->num_leaves(); ++i) {
      cur_depth = std::max(cur_depth, tree->leaf_depth(i));
    }
  } else if (config_->era_split_mode != std::string("none")) {
    TrainEraSplit(tree_ptr);
    cur_depth = 0;
    for (int i = 0; i < tree->num_leaves(); ++i) {
      cur_depth = std::max(cur_depth, tree->leaf_depth(i));
    }
  } else {
    int init_splits = ForceSplits(tree_ptr, &left_leaf, &right_leaf, &cur_depth);
    const bool debug_splits = std::getenv("FALCATA_DEBUG_SPLITS") != nullptr;

    for (int split = init_splits; split < config_->num_leaves - 1; ++split) {
      // some initial works before finding best split
      if (BeforeFindBestSplit(tree_ptr, left_leaf, right_leaf)) {
        // find best threshold for every feature
        FindBestSplits(tree_ptr);
      }
      bool did_split = false;
      while (true) {
        // Get a leaf with max split gain
        // (entries past the tree's leaves are reset, so they never win)
        const size_t num_tree_leaves = static_cast<size_t>(tree->num_leaves());
        int best_leaf = static_cast<int>(
            num_tree_leaves > 1024 ? ArrayArgs<SplitInfo>::ArgMax(best_split_per_leaf_)
                                   : ArrayArgs<SplitInfo>::ArgMax(best_split_per_leaf_.data(), num_tree_leaves));
        // Get split information for best leaf
        const SplitInfo& best_leaf_SplitInfo = best_split_per_leaf_[best_leaf];
        if (debug_splits) {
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

  const bool renew_quant_leaf =
      (cpu_quantizer_ != nullptr) ? cpu_quantizer_->renew_leaf() : config_->quant_train_renew_leaf;
  if (!IsCUDATreeLearner() && config_->use_quantized_grad &&
      renew_quant_leaf && !honest_for_this_tree && tree->num_leaves() > 1) {
    RenewQuantizedLeafOutputsCPU(tree.get(), gradients, hessians);
  }
  gradients_ = gradients;
  hessians_ = hessians;
  cpu_scalar_quant_hess_scale_ = 0.0;

  if (honest_for_this_tree) {
    const data_size_t n_est = static_cast<data_size_t>(honest_est_indices_.size());
    honest_est_leaf_ids_.resize(static_cast<size_t>(n_est));
    tree->GetLeafIndices(train_data_, honest_est_indices_.data(), n_est, honest_est_leaf_ids_.data());
    const int n_leaves = tree->num_leaves();
    std::vector<double> lg(static_cast<size_t>(n_leaves), 0.0);
    std::vector<double> lh(static_cast<size_t>(n_leaves), 0.0);
    std::vector<data_size_t> lc(static_cast<size_t>(n_leaves), 0);
    for (data_size_t i = 0; i < n_est; ++i) {
      const data_size_t row = honest_est_indices_[static_cast<size_t>(i)];
      const int leaf = honest_est_leaf_ids_[static_cast<size_t>(i)];
      lg[static_cast<size_t>(leaf)] += static_cast<double>(gradients[row]);
      lh[static_cast<size_t>(leaf)] += (hessians != nullptr) ? static_cast<double>(hessians[row]) : 1.0;
      ++lc[static_cast<size_t>(leaf)];
    }
    // Only sum estimation statistics across workers when rows are partitioned (data/voting parallel).
    // Feature-parallel workers each hold the full dataset, so summing would multiply counts/sums by num_machines.
    if (IsDataParallel() && Network::num_machines() > 1) {
      lg = Network::GlobalSum(&lg);
      lh = Network::GlobalSum(&lh);
      lc = Network::GlobalSum(&lc);
    }
    const double l1 = config_->lambda_l1;
    const double l2 = config_->lambda_l2;
    const double max_delta = config_->max_delta_step;
    const double ps = config_->path_smooth;
    if (n_leaves == 1) {
      if (lc[0] > 0) {
        tree->SetLeafOutput(0, HonestLeafOutputCPU(lg[0], lh[0], lc[0], 0.0, l1, l2, max_delta, 0.0));
      }
    } else {
      const int n_nodes = n_leaves - 1;
      std::vector<int> topo;
      topo.reserve(static_cast<size_t>(n_nodes));
      topo.push_back(0);
      for (size_t idx = 0; idx < topo.size(); ++idx) {
        const int u = topo[idx];
        const int left_c = tree->left_child(u);
        const int right_c = tree->right_child(u);
        if (left_c >= 0) topo.push_back(left_c);
        if (right_c >= 0) topo.push_back(right_c);
      }
      std::vector<double> node_g(static_cast<size_t>(n_nodes), 0.0);
      std::vector<double> node_h(static_cast<size_t>(n_nodes), 0.0);
      std::vector<data_size_t> node_c(static_cast<size_t>(n_nodes), 0);
      for (int idx = static_cast<int>(topo.size()) - 1; idx >= 0; --idx) {
        const int u = topo[static_cast<size_t>(idx)];
        const int left_c = tree->left_child(u);
        const int right_c = tree->right_child(u);
        const double l_g = (left_c < 0) ? lg[static_cast<size_t>(~left_c)] : node_g[static_cast<size_t>(left_c)];
        const double l_h = (left_c < 0) ? lh[static_cast<size_t>(~left_c)] : node_h[static_cast<size_t>(left_c)];
        const data_size_t l_n = (left_c < 0) ? lc[static_cast<size_t>(~left_c)] : node_c[static_cast<size_t>(left_c)];
        const double r_g = (right_c < 0) ? lg[static_cast<size_t>(~right_c)] : node_g[static_cast<size_t>(right_c)];
        const double r_h = (right_c < 0) ? lh[static_cast<size_t>(~right_c)] : node_h[static_cast<size_t>(right_c)];
        const data_size_t r_n = (right_c < 0) ? lc[static_cast<size_t>(~right_c)] : node_c[static_cast<size_t>(right_c)];
        node_g[static_cast<size_t>(u)] = l_g + r_g;
        node_h[static_cast<size_t>(u)] = l_h + r_h;
        node_c[static_cast<size_t>(u)] = l_n + r_n;
      }
      std::vector<double> node_out(static_cast<size_t>(n_nodes), 0.0);
      for (size_t idx = 0; idx < topo.size(); ++idx) {
        const int u = topo[idx];
        const double parent_out = (u == 0) ? 0.0 : node_out[static_cast<size_t>(u)];
        const double cur_out = (node_c[static_cast<size_t>(u)] > 0)
            ? HonestLeafOutputCPU(node_g[static_cast<size_t>(u)], node_h[static_cast<size_t>(u)],
                                  node_c[static_cast<size_t>(u)], parent_out, l1, l2, max_delta,
                                  (u == 0) ? 0.0 : ps)
            : parent_out;
        node_out[static_cast<size_t>(u)] = cur_out;
        const int left_c = tree->left_child(u);
        const int right_c = tree->right_child(u);
        if (left_c >= 0) {
          node_out[static_cast<size_t>(left_c)] = cur_out;
        } else {
          const int leaf = ~left_c;
          const double out = (lc[static_cast<size_t>(leaf)] > 0)
              ? HonestLeafOutputCPU(lg[static_cast<size_t>(leaf)], lh[static_cast<size_t>(leaf)],
                                    lc[static_cast<size_t>(leaf)], cur_out, l1, l2, max_delta, ps)
              : cur_out;
          tree->SetLeafOutput(leaf, out);
        }
        if (right_c >= 0) {
          node_out[static_cast<size_t>(right_c)] = cur_out;
        } else {
          const int leaf = ~right_c;
          const double out = (lc[static_cast<size_t>(leaf)] > 0)
              ? HonestLeafOutputCPU(lg[static_cast<size_t>(leaf)], lh[static_cast<size_t>(leaf)],
                                    lc[static_cast<size_t>(leaf)], cur_out, l1, l2, max_delta, ps)
              : cur_out;
          tree->SetLeafOutput(leaf, out);
        }
      }
    }
    honest_est_active_ = true;
  }

  Log::Debug("Trained a tree with leaves = %d and depth = %d", tree->num_leaves(), cur_depth);
  if (small_node_num_searched_ > 0) {
    Log::Debug("Searched %d leaves from their rows instead of histograms", small_node_num_searched_);
  }
  return tree.release();
}

Tree* SerialTreeLearner::FitByExistingTree(const Tree* old_tree, const score_t* gradients, const score_t *hessians) const {
  honest_est_active_ = false;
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
  Common::FunctionTimer fun_timer("SerialTreeLearner::BeforeTrain", global_timer);
  // reset histogram pool
  histogram_pool_.ResetMap();
  histogram_pool_.Acquire();

  if (has_next_tree_feature_sample_) {
    col_sampler_.SetByTreeSample(next_tree_feature_sample_);
    has_next_tree_feature_sample_ = false;
  } else {
    col_sampler_.ResetByTree();
  }
  if (forced_split_json_ != nullptr) {
    // Forced splits are evaluated even on features feature_fraction left out of this tree
    // (FindBestSplits adds them back), so the row-wise multi-value bin, which InitTrain
    // narrows to the tree's features, has to keep them: their histograms were zero there,
    // and row-wise training forced different splits than col-wise.
    std::vector<int8_t> is_feature_used = col_sampler_.is_feature_used_bytree();
    for (const int inner_feature : FindAllForceFeatures(*forced_split_json_)) {
      if (inner_feature >= 0) {
        if (col_sampler_.has_allowed_features()) {
          const int raw_feat = train_data_->RealFeatureIndex(inner_feature);
          if (!col_sampler_.IsRawFeatureAllowed(raw_feat)) {
            Log::Fatal("forcedsplits_filename references feature %d which is excluded by member feature mask.",
                       raw_feat);
          }
        }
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

  quant_hessian_ridge_ = 0.0;
  cpu_scalar_quant_hess_scale_ = 0.0;
  const int cur_ef_slot = next_quant_ef_slot_;
  next_quant_ef_slot_ = -1;
  if (!IsCUDATreeLearner() && config_->use_quantized_grad && num_data_ > 0) {
    if (cpu_quantizer_ == nullptr) {
      ConfigureCpuQuantizer(share_state_->is_constant_hessian, /*preserve_state=*/false);
    } else if (cpu_quantizer_->rare_binary_cache_invalid()) {
      ConfigureCpuQuantizer(share_state_->is_constant_hessian, /*preserve_state=*/true,
                            /*rescan_labels=*/false);
    }
    data_size_t bag_cnt = 0;
    const data_size_t* bag_idx = data_partition_->GetIndexOnLeaf(0, &bag_cnt);
    const bool is_bagged = (bag_cnt < num_data_);
    const bool const_hess =
        share_state_->is_constant_hessian && train_data_->metadata().weights() == nullptr;
    // Keep exact integer quantized Hessians in cpu_quant_hessians_ and dequantize the double
    // bin sums after histogram construction when path_smooth > 0, eliminating float32 per-row
    // rounding noise that flips .5 tie-breaking boundaries while preserving SmallNodeSearch
    // on non-path_smooth CPU quantized workloads.
    const bool keep_int_hess =
        config_->path_smooth > 0.0 &&
        !share_state_->is_constant_hessian &&
        Network::num_machines() == 1 &&
        !config_->linear_tree &&
        config_->tree_growth != std::string("oblivious") &&
        config_->split_axis != std::string("sparse_oblique") &&
        config_->era_split_mode == std::string("none");
    cpu_quant_gradients_.resize(static_cast<size_t>(num_data_));
    cpu_quant_hessians_.resize(static_cast<size_t>(num_data_));
    cpu_quantizer_->DiscretizePlane(
        num_data_, gradients_, hessians_,
        is_bagged ? bag_idx : nullptr, is_bagged ? bag_cnt : 0,
        const_hess, /*copy_hess=*/false,
        cpu_quant_gradients_.data(), cpu_quant_hessians_.data(),
        cur_ef_slot, /*dequantize_hess=*/!keep_int_hess);
    gradients_ = cpu_quant_gradients_.data();
    hessians_ = cpu_quant_hessians_.data();
    if (keep_int_hess) {
      cpu_scalar_quant_hess_scale_ = cpu_quantizer_->last_hess_dequant();
    }
    quant_hessian_ridge_ = ComputeCpuQuantHessianRidge(is_bagged, const_hess);
  }
  histogram_pool_.SetExtraL2(quant_hessian_ridge_);

  // Check whether Hessians actually vary across rows in this tree (short-circuits on row 1
  // whenever they do). Objective::IsConstantHessian() returns false whenever a weight array is
  // attached even if all weights are identical, so checking the values keeps parent-feature
  // pruning consistent for equivalent uniform-weight datasets.
  has_varying_hessian_ = false;
  if (!share_state_->is_constant_hessian) {
    if (Network::num_machines() > 1) {
      has_varying_hessian_ = true;
    } else if (hessians_ != nullptr && num_data_ > 1) {
      const score_t h0 = hessians_[0];
      for (data_size_t i = 1; i < num_data_; ++i) {
        if (hessians_[i] != h0) {
          has_varying_hessian_ = true;
          break;
        }
      }
    }
  }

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
  if (cpu_scalar_quant_hess_scale_ > 0.0) {
    smaller_leaf_splits_->ScaleSumHessians(cpu_scalar_quant_hess_scale_);
  }

  const bool allow_varying_hess_prune = !config_->extra_trees && !config_->cat_random_search;
  if (has_varying_hessian_ && allow_varying_hess_prune) {
    leaf_min_hessian_.assign(static_cast<size_t>(config_->num_leaves), -1.0);
    if (!leaf_min_hessian_.empty()) {
      leaf_min_hessian_[0] = ComputeLeafMinHessian(
          smaller_leaf_splits_->data_indices(), smaller_leaf_splits_->num_data_in_leaf());
    }
  } else {
    leaf_min_hessian_.clear();
  }

  larger_leaf_splits_->Init();

  if (cegb_ != nullptr) {
    cegb_->BeforeTrain();
  }

  PrepareSmallNodeSearch();
}

bool SerialTreeLearner::UseByNodeOnlyHistograms() const {
  return share_state_->is_col_wise &&
         !config_->use_quantized_grad &&
         col_sampler_.use_node_feature_histograms(num_features_) &&
         (col_sampler_.fraction_bynode() < 0.5 || num_features_ >= 1024);
}

int SerialTreeLearner::HostHistogramCacheSize() const {
  // entries of the CUDA learner take no memory until something asks for them, so a limit has nothing to save there
  return IsCUDATreeLearner() ? config_->num_leaves : MaxCachedHistograms(*train_data_, *config_);
}

bool SerialTreeLearner::HostHistogramsOnDemand() {
  return IsCUDATreeLearner() || SmallNodeSearchEligible();
}

bool SerialTreeLearner::SmallNodeSearchEligible() {
  const data_size_t num_data = full_train_data_->num_data();
  if (IsCUDATreeLearner() || Network::num_machines() > 1 || num_features_ <= 0 ||
      cpu_scalar_quant_hess_scale_ > 0.0 ||
      num_data > SmallNodeSearch::kMaxData ||
      static_cast<size_t>(num_data) * num_features_ * sizeof(uint16_t) > SmallNodeSearch::kMaxColumnBytes) {
    return false;
  }
  // extra_trees and cat_random_search draw random numbers for every feature evaluated, also unsampled ones
  if (config_->min_data_in_leaf < 1 || config_->extra_trees || config_->cat_random_search > 0 ||
      !config_->monotone_constraints.empty() ||
      config_->missing_value_policy != std::string("default_direction") || forced_split_json_ != nullptr ||
      config_->tree_growth == std::string("oblivious") || config_->split_axis == std::string("sparse_oblique") ||
      config_->era_split_mode != std::string("none") || CostEfficientGradientBoosting::IsEnable(config_) ||
      (config_->tree_mode == std::string("vector_leaf") && config_->num_class > 1)) {
    return false;
  }
  // a limit asks for little memory, which the cached columns are not
  if (config_->histogram_pool_size > 0) {
    return false;
  }
  // a negative factor turns the gain of a feature without a split into +inf in the histogram path
  for (const double factor : config_->feature_contri) {
    if (factor < 0.0) {
      return false;
    }
  }
  // up to about twice as many rows as bins per feature, summing the rows of two leaves is cheaper than building one
  // histogram and completing, subtracting and scanning two
  small_node_max_rows_ = static_cast<data_size_t>(
      2 * static_cast<int64_t>(share_state_->num_hist_total_bin()) / num_features_);
  // no leaf that small could be split
  if (small_node_max_rows_ < 2 * static_cast<int64_t>(config_->min_data_in_leaf)) {
    return false;
  }
  if (small_node_bins_ok_ < 0) {
    small_node_bins_ok_ = SmallNodeSearchHandlesBins() ? 1 : 0;
  }
  return small_node_bins_ok_ == 1;
}

bool SerialTreeLearner::SmallNodeSearchHandlesBins() {
  small_node_max_bin_ = 0;
  small_node_cat_bins_ = 0;
  small_node_has_sparse_ = false;
  const std::vector<FeatureMetainfo>& metas = histogram_pool_.feature_metas();
  for (int i = 0; i < num_features_; ++i) {
    const BinMapper* mapper = train_data_->FeatureBinMapper(i);
    if (mapper->num_bin() > (1 << 16)) {
      return false;
    }
    small_node_max_bin_ = std::max(small_node_max_bin_, mapper->num_bin());
    uint8_t bit_type = 0;
    uint32_t min_bin = 0, max_bin = 0, most_freq_bin = 0;
    if (train_data_->GetDenseFeatureData(i, &bit_type, &min_bin, &max_bin, &most_freq_bin) == nullptr) {
      small_node_has_sparse_ = true;
    }
    if (mapper->bin_type() == BinType::CategoricalBin) {
      small_node_cat_bins_ += mapper->num_bin();
    }
    // new training data with the same bin bounds can have other most frequent bins; the histogram path then keeps
    // reading its histograms with the old data's offsets
    if (!metas.empty() && (metas[i].offset == 1) != (mapper->GetMostFreqBin() == 0)) {
      return false;
    }
    // The left-to-right scan leaves the unstored bin 0 out of its sums when zeros are missing but bin 0 is not the
    // zero bin, so the sums of such a split are not those of the leaf's rows, which SmallNodeSearch relies on.
    if (mapper->bin_type() == BinType::NumericalBin && mapper->missing_type() == MissingType::Zero &&
        mapper->GetMostFreqBin() == 0 && mapper->GetDefaultBin() != 0) {
      return false;
    }
  }
  return true;
}

void SerialTreeLearner::PrepareSmallNodeSearch() {
  small_nodes_enabled_ = false;
  in_small_nodes_ = false;
  small_node_num_searched_ = 0;
  if (!SmallNodeSearchEligible()) {
    return;
  }
  // the parent's histograms say which features a child searches, unless both children are built directly
  if (!UseByNodeOnlyHistograms() && !histogram_pool_.caches_all_leaves()) {
    return;
  }
  small_node_tree_rows_ = data_partition_->leaf_count(0);
  // reading a few rows of a sparse column walks the entries of all rows, also those outside the tree
  if (small_node_has_sparse_ && small_node_tree_rows_ < num_data_ / 16) {
    return;
  }
  small_nodes_enabled_ = true;
  small_nodes_started_ = false;
  small_node_features_ready_ = false;
  small_node_missed_work_ = 0.0;
}

bool SerialTreeLearner::StartSmallNodes() {
  // splits reorder the tree's rows within the front of the partition, so these are all of them
  const data_size_t* rows = data_partition_->indices();
  const bool constant_hessian = share_state_->is_constant_hessian;
  const data_size_t* hessian_rows = constant_hessian ? nullptr : rows;
  const data_size_t hessian_cnt = constant_hessian ? 1 : small_node_tree_rows_;
  // a multiple of a float by the row count is exact; with SCORE_T_USE_DOUBLE the hessian may have more digits
  if (constant_hessian && static_cast<score_t>(static_cast<float>(hessians_[0])) != hessians_[0]) {
    return false;
  }
  if (constant_hessian && config_->use_quantized_grad) {
    // stochastic rounding can make the quantized hessians of a constant-hessian objective differ
    // (all rows, as the histogram path can read those out of the bag too)
    for (data_size_t i = 1; i < num_data_; ++i) {
      if (hessians_[i] != hessians_[0]) {
        return false;
      }
    }
  }
  if (!SmallNodeSearch::SumsAreExact(gradients_, rows, small_node_tree_rows_) ||
      !SmallNodeSearch::SumsAreExact(hessians_, hessian_rows, hessian_cnt) ||
      !SmallNodeSearch::HessiansAreLargeEnough(hessians_, hessian_rows, hessian_cnt)) {
    return false;
  }
  small_node_search_.BeginTree(train_data_, histogram_pool_.feature_metas().data(), gradients_, hessians_, constant_hessian,
                               !UseByNodeOnlyHistograms(), config_->num_leaves,
                               share_state_->num_threads, small_node_max_bin_, has_varying_hessian_);
  return true;
}

bool SerialTreeLearner::EnterSmallNodes(int left_leaf, int right_leaf) {
  in_small_nodes_ = false;
  if (!small_nodes_enabled_) {
    return false;
  }
  int parent = right_leaf < 0 || !small_nodes_started_ ? -1 : small_node_search_.LeafNode(left_leaf);
  if (parent < 0) {
    const data_size_t rows =
        data_partition_->leaf_count(left_leaf) + (right_leaf < 0 ? 0 : data_partition_->leaf_count(right_leaf));
    if (rows > small_node_max_rows_) {
      return false;
    }
    if (!small_nodes_started_) {
      // Starting reads every row of the tree, which a few small nodes do not repay in a shallow tree on many rows: wait
      // until the bins their histograms took match the rows.
      const double searched_bins =
          share_state_->num_hist_total_bin() * (UseByNodeOnlyHistograms() ? col_sampler_.node_fraction() : 1.0);
      small_node_missed_work_ += 2.0 * searched_bins;
      if (small_node_missed_work_ < small_node_tree_rows_) {
        return false;
      }
      small_nodes_started_ = small_nodes_enabled_ = StartSmallNodes();
      if (!small_nodes_enabled_) {
        return false;
      }
    }
    if (right_leaf >= 0 && !UseByNodeOnlyHistograms()) {
      // the parent was searched through its histograms; nothing below writes to them again in this tree
      FeatureHistogram* parent_histograms = nullptr;
      histogram_pool_.Get(left_leaf, &parent_histograms);
      parent = small_node_search_.AddHistogramNode(parent_histograms);
    }
  }
  small_node_parent_ = parent;
  in_small_nodes_ = true;
  return true;
}

void SerialTreeLearner::FindBestSplitsInSmallNodes(const Tree* tree) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::FindBestSplitsInSmallNodes", global_timer);
  const int num_threads = share_state_->num_threads;
  const bool filter_by_tree = !UseByNodeOnlyHistograms();
  const std::vector<int8_t>& used_by_tree = col_sampler_.is_feature_used_bytree();
  smaller_best_splits_.resize(num_threads);
  thread_split_scratch_.resize(num_threads);

  // sample both leaves' features first, in the order of the histogram path
  const bool same_features = !col_sampler_.samples_by_node();
  if (!same_features || !small_node_features_ready_) {
    col_sampler_.GetByNodeFeatureList(tree, smaller_leaf_splits_->leaf_index(), &smaller_node_feature_list_scratch_);
    small_node_features_ready_ = true;
  }
  const bool has_larger_leaf = larger_leaf_splits_->leaf_index() >= 0;
  if (has_larger_leaf && !same_features) {
    col_sampler_.GetByNodeFeatureList(tree, larger_leaf_splits_->leaf_index(), &larger_node_feature_list_scratch_);
  }

  int smaller_node = -1;
  for (int side = 0; side < (has_larger_leaf ? 2 : 1); ++side) {
    const LeafSplits* leaf_splits = side == 0 ? smaller_leaf_splits_.get() : larger_leaf_splits_.get();
    const std::vector<int>& features =
        side == 0 || same_features ? smaller_node_feature_list_scratch_ : larger_node_feature_list_scratch_;
    const int leaf = leaf_splits->leaf_index();
    data_size_t cnt = 0;
    const data_size_t* rows = data_partition_->GetIndexOnLeaf(leaf, &cnt);
    const int node = small_node_search_.AddNode(leaf, small_node_parent_, smaller_node, rows, cnt,
                                                leaf_splits->sum_gradients(), leaf_splits->sum_hessians(),
                                                GetParentOutput(tree, leaf_splits));
    smaller_node = node;
    ++small_node_num_searched_;
    const int num_features = static_cast<int>(features.size());
    // below this many visits of rows, waking the threads costs more than the search; categorical features also scan
    // and sort all their bins
    constexpr int64_t kMinParallelWork = 1 << 14;
    const int64_t work = num_features * (cnt + 8 * small_node_cat_bins_ / num_features_);
    const bool parallel = num_threads > 1 && work >= kMinParallelWork;
    const int num_used_threads = parallel ? num_threads : 1;
    for (int t = 0; t < num_used_threads; ++t) {
      smaller_best_splits_[t].info.ResetAll();
    }
    OMP_INIT_EX();
    #pragma omp parallel for schedule(static) num_threads(num_used_threads) if (parallel)
    for (int i = 0; i < num_features; ++i) {
      OMP_LOOP_EX_BEGIN();
      const int feature = features[i];
      const int tid = parallel ? omp_get_thread_num() : 0;
      SplitInfo* split = &thread_split_scratch_[tid].info;
      if ((!filter_by_tree || used_by_tree[feature]) &&
          small_node_search_.FindBestThreshold(node, feature, tid, split)) {
        split->feature = train_data_->RealFeatureIndex(feature);
        const double group_weight = col_sampler_.feature_group_gain_weight(feature);
        if (group_weight != 1.0 && split->gain > 0.0) {
          split->gain *= group_weight;
        }
        if (*split > smaller_best_splits_[tid].info) {
          smaller_best_splits_[tid].info = *split;
        }
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    best_split_per_leaf_[leaf] =
        smaller_best_splits_[ArrayArgs<AlignedSplitInfo>::ArgMax(smaller_best_splits_.data(), num_used_threads)].info;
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
  if (EnterSmallNodes(left_leaf, right_leaf)) {
    // no histogram of these leaves is ever built
    return true;
  }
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
  if (in_small_nodes_) {
    FindBestSplitsInSmallNodes(tree);
    return;
  }
  // O(mtry) per-node fast path for p >> n (col-wise): build histograms, fix histograms, and find splits
  // ONLY for each node's sampled mtry features (no O(p) scan and no all-p histogram subtraction).
  const bool use_bynode_only = force_features == nullptr && UseByNodeOnlyHistograms();
  if (use_bynode_only) {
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
    col_sampler_.GetByNodeFeatureList(tree, smaller_leaf_splits_->leaf_index(),
                                      &smaller_node_feature_list_scratch_, nullptr);
    double smaller_leaf_parent_output = GetParentOutput(tree, smaller_leaf_splits_.get());
    double larger_leaf_parent_output = 0.0;
    if (has_larger_leaf) {
      larger_leaf_parent_output = GetParentOutput(tree, larger_leaf_splits_.get());
      col_sampler_.GetByNodeFeatureList(tree, larger_leaf_splits_->leaf_index(),
                                        &larger_node_feature_list_scratch_, nullptr);
    }

    hist_t* ptr_smaller_hist = smaller_leaf_histogram_array_[0].RawData() - kHistOffset;
    train_data_->ConstructHistogramsForFeatureList(
        smaller_node_feature_list_scratch_,
        smaller_leaf_splits_->data_indices(),
        smaller_leaf_splits_->num_data_in_leaf(),
        gradients_, hessians_,
        ordered_gradients_.data(), ordered_hessians_.data(),
        share_state_.get(), ptr_smaller_hist);

    const int n_sm = static_cast<int>(smaller_node_feature_list_scratch_.size());
    if (cegb_ != nullptr) {
      cegb_->PrepareLeafFeatureList(smaller_leaf_splits_->leaf_index(),
                                    smaller_node_feature_list_scratch_);
    }
    OMP_INIT_EX();
    #pragma omp parallel for schedule(static) num_threads(num_threads) if (n_sm >= 8)
    for (int idx = 0; idx < n_sm; ++idx) {
      OMP_LOOP_EX_BEGIN();
      const int feature_index = smaller_node_feature_list_scratch_[idx];
      const int tid = omp_get_thread_num();
      train_data_->FixHistogram(
          feature_index, smaller_leaf_splits_->sum_gradients(),
          smaller_leaf_splits_->sum_hessians(),
          smaller_leaf_histogram_array_[feature_index].RawData());
      const int real_fidx = train_data_->RealFeatureIndex(feature_index);
      ComputeBestSplitForFeatureWithScratch(
          smaller_leaf_histogram_array_, feature_index, real_fidx, 1,
          smaller_leaf_splits_->num_data_in_leaf(), smaller_leaf_splits_.get(),
          &smaller_best_splits_[tid].info, smaller_leaf_parent_output,
          &thread_split_scratch_[tid].info);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    auto smaller_best_idx = ArrayArgs<AlignedSplitInfo>::ArgMax(smaller_best_splits_);
    best_split_per_leaf_[smaller_leaf_splits_->leaf_index()] = smaller_best_splits_[smaller_best_idx].info;

    if (has_larger_leaf) {
      hist_t* ptr_larger_hist = larger_leaf_histogram_array_[0].RawData() - kHistOffset;
      train_data_->ConstructHistogramsForFeatureList(
          larger_node_feature_list_scratch_,
          larger_leaf_splits_->data_indices(),
          larger_leaf_splits_->num_data_in_leaf(),
          gradients_, hessians_,
          ordered_gradients_.data(), ordered_hessians_.data(),
          share_state_.get(), ptr_larger_hist);

      const int n_lg = static_cast<int>(larger_node_feature_list_scratch_.size());
      if (cegb_ != nullptr) {
        cegb_->PrepareLeafFeatureList(larger_leaf_splits_->leaf_index(),
                                      larger_node_feature_list_scratch_);
      }
      #pragma omp parallel for schedule(static) num_threads(num_threads) if (n_lg >= 8)
      for (int idx = 0; idx < n_lg; ++idx) {
        OMP_LOOP_EX_BEGIN();
        const int feature_index = larger_node_feature_list_scratch_[idx];
        const int tid = omp_get_thread_num();
        train_data_->FixHistogram(
            feature_index, larger_leaf_splits_->sum_gradients(),
            larger_leaf_splits_->sum_hessians(),
            larger_leaf_histogram_array_[feature_index].RawData());
        const int real_fidx = train_data_->RealFeatureIndex(feature_index);
        ComputeBestSplitForFeatureWithScratch(
            larger_leaf_histogram_array_, feature_index, real_fidx, 1,
            larger_leaf_splits_->num_data_in_leaf(), larger_leaf_splits_.get(),
            &larger_best_splits_[tid].info, larger_leaf_parent_output,
            &thread_split_scratch_[tid].info);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
      auto larger_best_idx = ArrayArgs<AlignedSplitInfo>::ArgMax(larger_best_splits_);
      best_split_per_leaf_[larger_leaf_splits_->leaf_index()] = larger_best_splits_[larger_best_idx].info;
    }
    return;
  }

  is_feature_used_scratch_.assign(num_features_, 0);
  int8_t* is_feature_used_data = is_feature_used_scratch_.data();
  const int8_t* is_feature_used_bytree = col_sampler_.is_feature_used_bytree().data();
  const bool allow_relax_monotone =
      !config_->monotone_constraints.empty() &&
      config_->monotone_constraints_method == std::string("advanced");
  const bool allow_varying_hess_prune =
      !config_->extra_trees && !config_->cat_random_search;
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 256) if (num_features_ >= 512)
  for (int feature_index = 0; feature_index < num_features_; ++feature_index) {
    const bool is_forced = force_features != nullptr && force_features->find(feature_index) != force_features->end();
    if (!is_feature_used_bytree[feature_index] && !is_forced) continue;
    // a feature the parent could not split on is skipped (no histogram is built for it), except
    // a forced-split feature (ForceSplits reads its histogram whatever the parent found) or
    // advanced monotone constraints (where recomputed per-threshold bounds can relax stale parent bounds).
    // With varying Hessians, skip only features proved unsplittable for every descendant leaf (disabled for
    // randomized split searches so per-feature RNG draw sequences stay independent of histogram caching).
    if (!is_forced && !allow_relax_monotone && parent_leaf_histogram_array_ != nullptr) {
      if (has_varying_hessian_) {
        if (allow_varying_hess_prune && !parent_leaf_histogram_array_[feature_index].is_child_splittable()) {
          smaller_leaf_histogram_array_[feature_index].set_is_splittable(false);
          smaller_leaf_histogram_array_[feature_index].set_is_child_splittable(false);
          continue;
        }
      } else if (!parent_leaf_histogram_array_[feature_index].is_splittable()) {
        smaller_leaf_histogram_array_[feature_index].set_is_splittable(false);
        continue;
      }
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
  auto scale_hist_hessians = [&](FeatureHistogram* hist_array) {
    if (!(cpu_scalar_quant_hess_scale_ > 0.0)) {
      return;
    }
    const double hscale = cpu_scalar_quant_hess_scale_;
    for (int f = 0; f < num_features_; ++f) {
      if (is_feature_used[f] == 0) {
        continue;
      }
      const FeatureMetainfo* meta = hist_array[f].meta();
      const int n_bins = meta->num_bin - meta->offset;
      hist_t* data = hist_array[f].RawData();
      for (int i = 0; i < n_bins; ++i) {
        GET_HESS(data, i) *= hscale;
      }
    }
  };
  scale_hist_hessians(smaller_leaf_histogram_array_);
  if (larger_leaf_histogram_array_ != nullptr && !use_subtract) {
    // construct larger leaf
    hist_t* ptr_larger_leaf_hist_data =
        larger_leaf_histogram_array_[0].RawData() - kHistOffset;
    train_data_->ConstructHistograms<false, 0>(
        is_feature_used, larger_leaf_splits_->data_indices(),
        larger_leaf_splits_->num_data_in_leaf(), gradients_, hessians_,
        ordered_gradients_.data(), ordered_hessians_.data(), share_state_.get(),
        ptr_larger_leaf_hist_data);
    scale_hist_hessians(larger_leaf_histogram_array_);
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
  if (cegb_ != nullptr) {
    cegb_->MarkLeafFullCache(smaller_leaf_splits_->leaf_index());
    if (has_larger_leaf) {
      cegb_->MarkLeafFullCache(larger_leaf_splits_->leaf_index());
    }
  }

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
      const FeatureConstraint* left_constraint = nullptr;
      if (!config_->monotone_constraints.empty() && constraints_ != nullptr) {
        if (train_data_->FeatureBinMapper(left_inner_feature_index)->bin_type() == BinType::NumericalBin) {
          constraints_->RecomputeConstraintsIfNeeded(
              constraints_.get(), left_inner_feature_index, ~(*left_leaf),
              static_cast<uint32_t>(train_data_->FeatureNumBin(left_inner_feature_index)),
              train_data_->FeatureBinMapper(left_inner_feature_index)->missing_type());
        }
        left_constraint = constraints_->GetFeatureConstraint(*left_leaf, left_inner_feature_index);
      }
      leaf_histogram_array[left_inner_feature_index].GatherInfoForThreshold(
              left_leaf_splits->sum_gradients(),
              left_leaf_splits->sum_hessians(),
              left_threshold,
              left_leaf_splits->num_data_in_leaf(),
              left_leaf_splits->weight(),
              &left_split,
              left_constraint);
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
      const FeatureConstraint* right_constraint = nullptr;
      if (!config_->monotone_constraints.empty() && constraints_ != nullptr) {
        if (train_data_->FeatureBinMapper(right_inner_feature_index)->bin_type() == BinType::NumericalBin) {
          constraints_->RecomputeConstraintsIfNeeded(
              constraints_.get(), right_inner_feature_index, ~(*right_leaf),
              static_cast<uint32_t>(train_data_->FeatureNumBin(right_inner_feature_index)),
              train_data_->FeatureBinMapper(right_inner_feature_index)->missing_type());
        }
        right_constraint = constraints_->GetFeatureConstraint(*right_leaf, right_inner_feature_index);
      }
      leaf_histogram_array[right_inner_feature_index].GatherInfoForThreshold(
        right_leaf_splits->sum_gradients(),
        right_leaf_splits->sum_hessians(),
        right_threshold,
        right_leaf_splits->num_data_in_leaf(),
        right_leaf_splits->weight(),
        &right_split,
        right_constraint);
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
  col_sampler_.SplitNode(best_leaf, *right_leaf);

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

  if (has_varying_hessian_ && !leaf_min_hessian_.empty()) {
    const double parent_min_h =
        (best_leaf >= 0 && static_cast<size_t>(best_leaf) < leaf_min_hessian_.size())
            ? leaf_min_hessian_[static_cast<size_t>(best_leaf)]
            : -1.0;
    const int smaller_leaf = smaller_leaf_splits_->leaf_index();
    const int larger_leaf = larger_leaf_splits_->leaf_index();
    if (larger_leaf >= 0 && static_cast<size_t>(larger_leaf) < leaf_min_hessian_.size()) {
      leaf_min_hessian_[static_cast<size_t>(larger_leaf)] = parent_min_h;
    }
    if (smaller_leaf >= 0 && static_cast<size_t>(smaller_leaf) < leaf_min_hessian_.size()) {
      leaf_min_hessian_[static_cast<size_t>(smaller_leaf)] =
          (parent_min_h >= 0.0)
              ? ComputeLeafMinHessian(smaller_leaf_splits_->data_indices(), smaller_leaf_splits_->num_data_in_leaf())
              : -1.0;
    }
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
                                        data_size_t total_num_data, const data_size_t* bag_indices, data_size_t bag_cnt, const double* train_score) const {
  RenewTreeOutputForClass(0, tree, obj, residual_getter, total_num_data, bag_indices, bag_cnt, train_score);
}

void SerialTreeLearner::RenewTreeOutputForClass(int class_id, Tree* tree, const ObjectiveFunction* obj,
                                                std::function<double(const label_t*, int)> residual_getter,
                                                data_size_t total_num_data, const data_size_t* bag_indices,
                                                data_size_t bag_cnt, const double* /*train_score*/) const {
  if (tree->is_linear()) {
    CheckObjectiveFitsLinearTrees(obj);
  }
  if (obj != nullptr && obj->IsRenewTreeOutput()) {
    CHECK_LE(tree->num_leaves(), data_partition_->num_leaves());
    const data_size_t* bag_mapper = nullptr;
    if (total_num_data != num_data_) {
      CHECK_EQ(bag_cnt, num_data_);
      bag_mapper = bag_indices;
    }
    if (honest_est_active_ && !honest_est_indices_.empty()) {
      const int n_leaves = tree->num_leaves();
      std::vector<std::vector<data_size_t>> est_by_leaf(static_cast<size_t>(n_leaves));
      for (size_t k = 0; k < honest_est_indices_.size(); ++k) {
        // a leaf without labels backs off to an ancestor, like one without rows
        if (obj->HasLabelledRow(&honest_est_indices_[k], bag_mapper, 1)) {
          est_by_leaf[static_cast<size_t>(honest_est_leaf_ids_[k])].push_back(honest_est_indices_[k]);
        }
      }
      const bool sync_workers = IsDataParallel() && Network::num_machines() > 1;
      std::vector<data_size_t> global_leaf_cnt(static_cast<size_t>(n_leaves), 0);
      for (int i = 0; i < n_leaves; ++i) {
        global_leaf_cnt[static_cast<size_t>(i)] = static_cast<data_size_t>(est_by_leaf[static_cast<size_t>(i)].size());
      }
      if (sync_workers) {
        global_leaf_cnt = Network::GlobalSum(&global_leaf_cnt);
      }

      std::vector<int> n_nozeroworker_perleaf(static_cast<size_t>(n_leaves), 0);
      std::vector<double> renewed_outputs(static_cast<size_t>(n_leaves), 0.0);
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (int i = 0; i < n_leaves; ++i) {
        const auto& rows = est_by_leaf[static_cast<size_t>(i)];
        if (!rows.empty()) {
          const double output = static_cast<double>(tree->LeafOutput(i));
          const double new_output = obj->RenewTreeOutputForClass(
              class_id, output, residual_getter, rows.data(), bag_mapper, static_cast<data_size_t>(rows.size()));
          renewed_outputs[static_cast<size_t>(i)] = new_output;
          n_nozeroworker_perleaf[static_cast<size_t>(i)] = 1;
        }
      }
      if (sync_workers) {
        renewed_outputs = Network::GlobalSum(&renewed_outputs);
        n_nozeroworker_perleaf = Network::GlobalSum(&n_nozeroworker_perleaf);
      }
      bool has_empty_leaf = false;
      for (int i = 0; i < n_leaves; ++i) {
        if (n_nozeroworker_perleaf[static_cast<size_t>(i)] > 0) {
          tree->SetLeafOutput(
              i, renewed_outputs[static_cast<size_t>(i)] / n_nozeroworker_perleaf[static_cast<size_t>(i)]);
        } else {
          has_empty_leaf = true;
        }
      }
      // For any estimation leaf that received zero rows globally, renew its output from the
      // nearest ancestor subtree containing estimation rows so objective-specific scaling
      // (e.g., regression_l1 / quantile) is preserved instead of keeping the Newton fallback.
      if (has_empty_leaf && n_leaves > 1) {
        const int n_nodes = n_leaves - 1;
        std::vector<int> node_parent(static_cast<size_t>(n_nodes), -1);
        std::vector<int> leaf_parent_arr(static_cast<size_t>(n_leaves), -1);
        std::vector<int> bfs;
        bfs.reserve(static_cast<size_t>(n_nodes));
        bfs.push_back(0);
        for (size_t q = 0; q < bfs.size(); ++q) {
          const int u = bfs[q];
          const int lc = tree->left_child(u);
          const int rc = tree->right_child(u);
          if (lc >= 0) {
            node_parent[static_cast<size_t>(lc)] = u;
            bfs.push_back(lc);
          } else {
            leaf_parent_arr[static_cast<size_t>(~lc)] = u;
          }
          if (rc >= 0) {
            node_parent[static_cast<size_t>(rc)] = u;
            bfs.push_back(rc);
          } else {
            leaf_parent_arr[static_cast<size_t>(~rc)] = u;
          }
        }
        std::vector<data_size_t> node_cnt(static_cast<size_t>(n_nodes), 0);
        for (auto it = bfs.rbegin(); it != bfs.rend(); ++it) {
          const int u = *it;
          const int lc = tree->left_child(u);
          const int rc = tree->right_child(u);
          const data_size_t l_cnt = (lc >= 0) ? node_cnt[static_cast<size_t>(lc)]
                                              : global_leaf_cnt[static_cast<size_t>(~lc)];
          const data_size_t r_cnt = (rc >= 0) ? node_cnt[static_cast<size_t>(rc)]
                                              : global_leaf_cnt[static_cast<size_t>(~rc)];
          node_cnt[static_cast<size_t>(u)] = l_cnt + r_cnt;
        }
        std::vector<int> leaf_ancestor_slot(static_cast<size_t>(n_leaves), -1);
        std::vector<int> unique_ancestors;
        std::unordered_map<int, int> ancestor_to_slot;
        for (int i = 0; i < n_leaves; ++i) {
          if (n_nozeroworker_perleaf[static_cast<size_t>(i)] > 0) continue;
          int u = leaf_parent_arr[static_cast<size_t>(i)];
          while (u >= 0 && node_cnt[static_cast<size_t>(u)] == 0) {
            u = node_parent[static_cast<size_t>(u)];
          }
          if (u >= 0) {
            auto it = ancestor_to_slot.find(u);
            int slot = -1;
            if (it == ancestor_to_slot.end()) {
              slot = static_cast<int>(unique_ancestors.size());
              ancestor_to_slot[u] = slot;
              unique_ancestors.push_back(u);
            } else {
              slot = it->second;
            }
            leaf_ancestor_slot[static_cast<size_t>(i)] = slot;
          }
        }
        const int n_ancestors = static_cast<int>(unique_ancestors.size());
        if (n_ancestors > 0) {
          std::vector<double> ancestor_outputs(static_cast<size_t>(n_ancestors), 0.0);
          std::vector<int> ancestor_workers(static_cast<size_t>(n_ancestors), 0);
          std::vector<int> stack;
          std::vector<data_size_t> ancestor_rows;
          for (int a = 0; a < n_ancestors; ++a) {
            ancestor_rows.clear();
            stack.clear();
            stack.push_back(unique_ancestors[static_cast<size_t>(a)]);
            while (!stack.empty()) {
              const int u = stack.back();
              stack.pop_back();
              if (u < 0) {
                const auto& r = est_by_leaf[static_cast<size_t>(~u)];
                ancestor_rows.insert(ancestor_rows.end(), r.begin(), r.end());
              } else {
                stack.push_back(tree->right_child(u));
                stack.push_back(tree->left_child(u));
              }
            }
            if (!ancestor_rows.empty()) {
              ancestor_outputs[static_cast<size_t>(a)] = obj->RenewTreeOutputForClass(
                  class_id, 0.0, residual_getter, ancestor_rows.data(), bag_mapper,
                  static_cast<data_size_t>(ancestor_rows.size()));
              ancestor_workers[static_cast<size_t>(a)] = 1;
            }
          }
          if (sync_workers) {
            ancestor_outputs = Network::GlobalSum(&ancestor_outputs);
            ancestor_workers = Network::GlobalSum(&ancestor_workers);
          }
          for (int i = 0; i < n_leaves; ++i) {
            const int slot = leaf_ancestor_slot[static_cast<size_t>(i)];
            if (slot >= 0 && ancestor_workers[static_cast<size_t>(slot)] > 0) {
              tree->SetLeafOutput(
                  i, ancestor_outputs[static_cast<size_t>(slot)] / ancestor_workers[static_cast<size_t>(slot)]);
            }
          }
        }
      }
      return;
    }
    std::vector<int> n_nozeroworker_perleaf(tree->num_leaves(), 1);
    int num_machines = Network::num_machines();
    const uint8_t* row_mask = renewal_host_row_mult_;
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int i = 0; i < tree->num_leaves(); ++i) {
      const double output = static_cast<double>(tree->LeafOutput(i));
      data_size_t cnt_leaf_data = 0;
      auto index_mapper = data_partition_->GetIndexOnLeaf(i, &cnt_leaf_data);
      std::vector<data_size_t> masked_indices;
      if (row_mask != nullptr && cnt_leaf_data > 0) {
        masked_indices.reserve(static_cast<size_t>(cnt_leaf_data));
        for (data_size_t j = 0; j < cnt_leaf_data; ++j) {
          const data_size_t row = (bag_mapper != nullptr) ? bag_mapper[index_mapper[j]] : index_mapper[j];
          if (row_mask[row] != 0u) {
            masked_indices.push_back(index_mapper[j]);
          }
        }
        index_mapper = masked_indices.data();
        cnt_leaf_data = static_cast<data_size_t>(masked_indices.size());
      }
      const bool has_rows =
          cnt_leaf_data > 0 &&
          ((num_machines <= 1 && !allow_empty_leaf_renewal_) || obj->HasLabelledRow(index_mapper, bag_mapper, cnt_leaf_data));
      if (has_rows) {
        // bag_mapper[index_mapper[i]]
        const double new_output = obj->RenewTreeOutputForClass(
            class_id, output, residual_getter, index_mapper, bag_mapper, cnt_leaf_data);
        tree->SetLeafOutput(i, new_output);
      } else if (allow_empty_leaf_renewal_) {
        tree->SetLeafOutput(i, 0.0);
        n_nozeroworker_perleaf[i] = 0;
      } else if (config_->tree_growth == std::string("oblivious")) {
        // Symmetric oblivious splits can intentionally create empty leaves (e.g., splitting the same
        // feature at successive depths); preserve inherited leaf output rather than failing single-machine check.
        n_nozeroworker_perleaf[i] = 0;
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

void SerialTreeLearner::RenewTreeOutputBreimanBinary(Tree* tree,
                                                     const label_t* labels,
                                                     const label_t* weights,
                                                     const uint8_t* row_mult,
                                                     const double prior,
                                                     const double alpha,
                                                     const double sigmoid,
                                                     const double label_w_neg,
                                                     const double label_w_pos,
                                                     const data_size_t total_num_data,
                                                     const data_size_t* bag_indices,
                                                     const data_size_t bag_cnt,
                                                     const uint8_t* /*cuda_row_mult*/) const {
  if (tree == nullptr || labels == nullptr || tree->num_leaves() <= 0) {
    return;
  }
  const int n_leaves = tree->num_leaves();
  const data_size_t* bag_mapper = nullptr;
  if (total_num_data != num_data_ && bag_indices != nullptr) {
    CHECK_EQ(bag_cnt, num_data_);
    bag_mapper = bag_indices;
  }
  const double safe_prior = std::min(1.0 - 1e-6, std::max(1e-6, prior));
  const double safe_alpha = std::max(0.0, alpha);
  const double inv_sig = (std::fabs(sigmoid) > kEpsilon) ? (1.0 / sigmoid) : 1.0;

  CHECK_LE(n_leaves, data_partition_->num_leaves());
  std::vector<double> sum_wy(static_cast<size_t>(n_leaves), 0.0);
  std::vector<double> sum_w(static_cast<size_t>(n_leaves), 0.0);
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int i = 0; i < n_leaves; ++i) {
    data_size_t cnt_leaf_data = 0;
    const data_size_t* rows = data_partition_->GetIndexOnLeaf(i, &cnt_leaf_data);
    double l_wy = 0.0;
    double l_w = 0.0;
    for (data_size_t j = 0; j < cnt_leaf_data; ++j) {
      const data_size_t r = (bag_mapper != nullptr) ? bag_mapper[rows[j]] : rows[j];
      const uint8_t rm = (row_mult != nullptr) ? row_mult[r] : 1u;
      if (rm == 0u) {
        continue;
      }
      const bool is_pos = (labels[r] > 0);
      double w = (weights != nullptr) ? static_cast<double>(weights[r]) : 1.0;
      if (rm > 1u) {
        w *= static_cast<double>(rm);
      }
      w *= is_pos ? label_w_pos : label_w_neg;
      if (w <= 0.0) {
        continue;
      }
      l_w += w;
      if (is_pos) {
        l_wy += w;
      }
    }
    sum_wy[static_cast<size_t>(i)] = l_wy;
    sum_w[static_cast<size_t>(i)] = l_w;
  }
  if (IsDataParallel() && Network::num_machines() > 1) {
    sum_wy = Network::GlobalSum(&sum_wy);
    sum_w = Network::GlobalSum(&sum_w);
  }
  for (int i = 0; i < n_leaves; ++i) {
    const double denom = sum_w[static_cast<size_t>(i)] + safe_alpha;
    const double p_hat = (denom > 0.0) ? ((sum_wy[static_cast<size_t>(i)] + safe_alpha * safe_prior) / denom) : safe_prior;
    const double p_clamped = std::min(1.0 - 1e-6, std::max(1e-6, p_hat));
    tree->SetLeafOutput(i, std::log(p_clamped / (1.0 - p_clamped)) * inv_sig);
  }
}

void SerialTreeLearner::SyncCEGBUsedFeatures(const std::vector<int>& used_real_features,
                                             bool reset_existing) {
  if (cegb_ != nullptr) {
    cegb_->SyncUsedFeatures(used_real_features, reset_existing);
  }
  oblivious_cegb_.SyncUsedFeatures(used_real_features, reset_existing);
}

void SerialTreeLearner::ComputePGBMLeafVariance(Tree* tree) const {
  if (tree == nullptr || tree->num_leaves() <= 0 || gradients_ == nullptr || hessians_ == nullptr) {
    return;
  }
  const int n_leaves = tree->num_leaves();
  std::vector<double> leaf_var(static_cast<size_t>(n_leaves), 0.0);
  if (n_leaves <= 0 || data_partition_ == nullptr || n_leaves > data_partition_->num_leaves()) {
    tree->SetLeafVar(std::move(leaf_var));
    return;
  }
  const double lambda_l2 = config_->lambda_l2;
  const label_t* weights = (train_data_ != nullptr) ? train_data_->metadata().weights() : nullptr;
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int leaf = 0; leaf < n_leaves; ++leaf) {
    data_size_t cnt = 0;
    const data_size_t* rows = data_partition_->GetIndexOnLeaf(leaf, &cnt);
    if (cnt <= 1 || rows == nullptr) {
      leaf_var[static_cast<size_t>(leaf)] = 0.0;
      continue;
    }
    double sum_g = 0.0;
    double sum_h = 0.0;
    double sum_w = 0.0;
    double sum_w2 = 0.0;
    if (weights == nullptr) {
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t idx = rows[j];
        sum_g += static_cast<double>(gradients_[idx]);
        sum_h += static_cast<double>(hessians_[idx]);
      }
      sum_w = static_cast<double>(cnt);
      sum_w2 = static_cast<double>(cnt);
    } else {
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t idx = rows[j];
        const double w = static_cast<double>(weights[idx]);
        if (w > 0.0 && std::isfinite(w)) {
          sum_g += static_cast<double>(gradients_[idx]);
          sum_h += static_cast<double>(hessians_[idx]);
          sum_w += w;
          sum_w2 += w * w;
        }
      }
    }
    const double denom_w = (sum_w > 0.0) ? (sum_w - sum_w2 / sum_w) : 0.0;
    if (!(sum_w > 0.0) || !(denom_w > kEpsilon)) {
      leaf_var[static_cast<size_t>(leaf)] = 0.0;
      continue;
    }
    const double inv_w = 1.0 / sum_w;
    const double mu_g = sum_g * inv_w;
    const double mu_h = sum_h * inv_w;
    const double h_hat = mu_h + lambda_l2 * inv_w;
    if (!(std::fabs(h_hat) > kEpsilon)) {
      leaf_var[static_cast<size_t>(leaf)] = 0.0;
      continue;
    }
    const double r = mu_g / h_hat;
    double sum_sq = 0.0;
    if (weights == nullptr) {
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t idx = rows[j];
        const double dg = static_cast<double>(gradients_[idx]) - mu_g;
        const double dh = static_cast<double>(hessians_[idx]) - mu_h;
        const double d = dg - r * dh;
        sum_sq += d * d;
      }
    } else {
      for (data_size_t j = 0; j < cnt; ++j) {
        const data_size_t idx = rows[j];
        const double w = static_cast<double>(weights[idx]);
        if (w > 0.0 && std::isfinite(w)) {
          const double inv_wi = 1.0 / w;
          const double dg = static_cast<double>(gradients_[idx]) * inv_wi - mu_g;
          const double dh = static_cast<double>(hessians_[idx]) * inv_wi - mu_h;
          const double d = dg - r * dh;
          sum_sq += w * d * d;
        }
      }
    }
    const double denom = denom_w * h_hat * h_hat;
    const double v = (denom > 0.0 && std::isfinite(sum_sq)) ? (sum_sq / denom) : 0.0;
    leaf_var[static_cast<size_t>(leaf)] = (std::isfinite(v) && v > 0.0) ? v : 0.0;
  }
  tree->SetLeafVar(std::move(leaf_var));
}

double SerialTreeLearner::ComputeLeafMinHessian(const data_size_t* indices, data_size_t cnt) const {
  if (Network::num_machines() > 1 || hessians_ == nullptr || cnt <= 0 ||
      config_->extra_trees || config_->cat_random_search) {
    return -1.0;
  }
  const double h_scale = (cpu_scalar_quant_hess_scale_ > 0.0) ? cpu_scalar_quant_hess_scale_ : 1.0;
  double min_h = std::numeric_limits<double>::infinity();
  const int num_threads = (cnt >= 16384) ? OMP_NUM_THREADS() : 1;
  if (num_threads <= 1) {
    if (indices == nullptr) {
      for (data_size_t i = 0; i < cnt; ++i) {
        const double h = static_cast<double>(hessians_[i]);
        if (!(h >= 0.0) || !std::isfinite(h)) {
          return -1.0;
        }
        if (h < min_h) {
          min_h = h;
        }
      }
    } else {
      for (data_size_t i = 0; i < cnt; ++i) {
        const double h = static_cast<double>(hessians_[indices[i]]);
        if (!(h >= 0.0) || !std::isfinite(h)) {
          return -1.0;
        }
        if (h < min_h) {
          min_h = h;
        }
      }
    }
  } else {
    std::vector<double> thread_min(static_cast<size_t>(num_threads), std::numeric_limits<double>::infinity());
    std::vector<int> thread_invalid(static_cast<size_t>(num_threads), 0);
    #pragma omp parallel num_threads(num_threads)
    {
      const int tid = omp_get_thread_num();
      double local_min = std::numeric_limits<double>::infinity();
      int local_invalid = 0;
      if (indices == nullptr) {
        #pragma omp for schedule(static)
        for (data_size_t i = 0; i < cnt; ++i) {
          const double h = static_cast<double>(hessians_[i]);
          if (!(h >= 0.0) || !std::isfinite(h)) {
            local_invalid = 1;
          } else if (h < local_min) {
            local_min = h;
          }
        }
      } else {
        #pragma omp for schedule(static)
        for (data_size_t i = 0; i < cnt; ++i) {
          const double h = static_cast<double>(hessians_[indices[i]]);
          if (!(h >= 0.0) || !std::isfinite(h)) {
            local_invalid = 1;
          } else if (h < local_min) {
            local_min = h;
          }
        }
      }
      thread_min[static_cast<size_t>(tid)] = local_min;
      thread_invalid[static_cast<size_t>(tid)] = local_invalid;
    }
    for (int t = 0; t < num_threads; ++t) {
      if (thread_invalid[static_cast<size_t>(t)] != 0) {
        return -1.0;
      }
      if (thread_min[static_cast<size_t>(t)] < min_h) {
        min_h = thread_min[static_cast<size_t>(t)];
      }
    }
  }
  const double scaled = min_h * h_scale;
  return std::isfinite(scaled) ? scaled : -1.0;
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
        train_data_->FeatureNumBin(feature_index),
        train_data_->FeatureBinMapper(feature_index)->missing_type());
  }
  scratch_split->ResetAll();
  if (is_feature_numerical && config_->missing_value_policy != std::string("default_direction")) {
    const uint64_t tree_id = missing_policy_tree_counter_ > 0 ? (missing_policy_tree_counter_ - 1) : 0ULL;
    histogram_array_[feature_index].FindBestThresholdLocalImputation(
        leaf_splits->sum_gradients(), leaf_splits->sum_hessians(), num_data,
        constraints_->GetFeatureConstraint(leaf_splits->leaf_index(), feature_index), parent_output,
        tree_id, leaf_splits->leaf_index(), real_fidx, scratch_split);
  } else {
    histogram_array_[feature_index].FindBestThreshold(
        leaf_splits->sum_gradients(), leaf_splits->sum_hessians(), num_data,
        constraints_->GetFeatureConstraint(leaf_splits->leaf_index(), feature_index), parent_output, scratch_split);
  }
  if (has_varying_hessian_) {
    const int leaf_idx = leaf_splits->leaf_index();
    const double leaf_min_h =
        (leaf_idx >= 0 && static_cast<size_t>(leaf_idx) < leaf_min_hessian_.size())
            ? leaf_min_hessian_[static_cast<size_t>(leaf_idx)]
            : -1.0;
    histogram_array_[feature_index].UpdateChildSplittable(leaf_splits->sum_hessians(), leaf_min_h);
  }
  scratch_split->feature = real_fidx;
  const double group_gw = col_sampler_.feature_group_gain_weight(feature_index);
  if (group_gw != 1.0 && scratch_split->gain > 0.0) {
    scratch_split->gain *= group_gw;
  }
  if (cegb_ != nullptr) {
    scratch_split->gain -=
        cegb_->DeltaGain(feature_index, real_fidx, leaf_splits->leaf_index(), num_data);
  }
  if (scratch_split->monotone_type != 0) {
    double penalty = constraints_->ComputeMonotoneSplitGainPenalty(
        leaf_splits->leaf_index(), config_->monotone_penalty);
    scratch_split->gain *= penalty;
  }
  if (cegb_ != nullptr) {
    cegb_->CacheSplitForLeaf(feature_index, leaf_splits->leaf_index(), *scratch_split,
                             is_feature_used != 0);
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
  // the same rule as in FindBestSplits: a feature it skipped has no histogram of this leaf
  const bool allow_relax_monotone =
      config_->monotone_constraints_method == std::string("advanced");
  const bool allow_varying_hess_prune =
      !config_->extra_trees && !config_->cat_random_search;
  if (cegb_ != nullptr) {
    cegb_->MarkLeafFullCache(leaf);
  }
#pragma omp parallel for schedule(static) num_threads(num_threads)
  for (int feature_index = 0; feature_index < num_features_; ++feature_index) {
    OMP_LOOP_EX_BEGIN();
    const bool pruned = !allow_relax_monotone &&
        (has_varying_hessian_ ? (allow_varying_hess_prune && !histogram_array_[feature_index].is_child_splittable())
                              : !histogram_array_[feature_index].is_splittable());
    if (!col_sampler_.is_feature_used_bytree()[feature_index] || pruned) {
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

inline uint64_t ObliviousSplitMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double ObliviousCalcLeafOutput(double sum_g, double sum_h, data_size_t cnt,
                                      double parent_output, const Config* cfg,
                                      double extra_l2 = 0.0, bool use_smoothing = true) {
  if (cnt <= 0) {
    return parent_output;
  }
  const double l1 = cfg->lambda_l1;
  const double l2 = cfg->lambda_l2 + extra_l2;
  const double max_delta = cfg->max_delta_step;
  const double ps = use_smoothing ? cfg->path_smooth : 0.0;
  if (!(sum_h + l2 > kEpsilon)) {
    return (ps > kEpsilon) ? SplitGainMath::ApplyPathSmoothing(0.0, ps, cnt, parent_output) : 0.0;
  }
  const bool use_max = (max_delta > 0.0);
  const bool use_smooth = (ps > kEpsilon);
  if (use_max) {
    if (use_smooth) {
      return SplitGainMath::CalculateLeafOutput<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_output);
    }
    return SplitGainMath::CalculateLeafOutput<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_output);
  }
  if (use_smooth) {
    return SplitGainMath::CalculateLeafOutput<true, false, true>(
        sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_output);
  }
  return SplitGainMath::CalculateLeafOutput<true, false, false>(
      sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_output);
}

// force-inlined: it runs for every threshold of every leaf, and a call costs constant-Hessian training
#if defined(_MSC_VER)
__forceinline
#else
__attribute__((always_inline)) inline
#endif
double ObliviousCalcLeafGain(double sum_g, double sum_h, data_size_t cnt,
                                    double parent_output, const Config* cfg,
                                    double extra_l2 = 0.0, bool use_smoothing = true) {
  if (cnt <= 0) {
    return 0.0;
  }
  const double l1 = cfg->lambda_l1;
  const double l2 = cfg->lambda_l2 + extra_l2;
  const double max_delta = cfg->max_delta_step;
  const double ps = use_smoothing ? cfg->path_smooth : 0.0;
  if (!(sum_h + l2 > kEpsilon)) {
    return 0.0;
  }
  const bool use_max = (max_delta > 0.0);
  const bool use_smooth = (ps > kEpsilon);
  if (use_max) {
    if (use_smooth) {
      return SplitGainMath::LeafGain<true, true, true>(
          sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_output);
    }
    return SplitGainMath::LeafGain<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_output);
  }
  if (use_smooth) {
    return SplitGainMath::LeafGain<true, false, true>(
        sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_output);
  }
  return SplitGainMath::LeafGain<true, false, false>(
      sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_output);
}

struct ObliviousCandidate {
  int inner_feature = -1;
  int real_feature = -1;
  bool is_categorical = false;
  bool use_cat_l2 = false;
  uint32_t threshold = 0;
  bool default_left = true;
  std::vector<uint32_t> cat_bins;
  double total_gain = kMinScore;

  bool BetterThan(const ObliviousCandidate& other) const {
    if (inner_feature < 0) return false;
    if (other.inner_feature < 0) return true;
    if (total_gain != other.total_gain) return total_gain > other.total_gain;
    return real_feature < other.real_feature;
  }
};

}  // namespace

void SerialTreeLearner::TrainOblivious(Tree* tree) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::TrainOblivious", global_timer);
  const int target_depth = std::max(1, std::min(config_->max_depth, 12));
  const int max_leaves = 1 << target_depth;
  const uint64_t tree_idx = oblivious_tree_counter_++;

  const data_size_t root_cnt = data_partition_->leaf_count(0);
  if (num_features_ <= 0 || root_cnt < 2 * config_->min_data_in_leaf) {
    return;
  }

  // Snapshot active tree row indices BEFORE data_partition_->Split mutates them so CEGB lazy
  // (per_object_feature_penalties) tracks exact row usage across levels and trees.
  std::vector<data_size_t> cegb_tree_indices;
  const data_size_t* cegb_used_ptr = nullptr;
  if (oblivious_cegb_.IsActive() || oblivious_cegb_.TrackLazyHistory()) {
    if (oblivious_cegb_.TrackLazyHistory() && root_cnt < train_data_->num_data()) {
      data_size_t tmp_cnt = 0;
      const data_size_t* root_idx = data_partition_->GetIndexOnLeaf(0, &tmp_cnt);
      cegb_tree_indices.assign(root_idx, root_idx + tmp_cnt);
      cegb_used_ptr = cegb_tree_indices.data();
    }
    oblivious_cegb_.BeginTree(cegb_used_ptr, root_cnt);
  }

  std::vector<double> leaf_sum_g(static_cast<size_t>(max_leaves), 0.0);
  std::vector<double> leaf_sum_h(static_cast<size_t>(max_leaves), 0.0);
  std::vector<data_size_t> leaf_cnt(static_cast<size_t>(max_leaves), 0);
  std::vector<double> leaf_out(static_cast<size_t>(max_leaves), 0.0);
  std::vector<double> leaf_gain(static_cast<size_t>(max_leaves), 0.0);

  const LeafSplits* root_splits = RootLeafSplits();
  leaf_sum_g[0] = root_splits->sum_gradients();
  leaf_sum_h[0] = root_splits->sum_hessians();
  leaf_cnt[0] = root_cnt;
  // Root node is never path-smoothed (matches standard leaf-wise learner).
  leaf_out[0] = ObliviousCalcLeafOutput(leaf_sum_g[0], leaf_sum_h[0], leaf_cnt[0], 0.0, config_, 0.0, false);
  leaf_gain[0] = ObliviousCalcLeafGain(leaf_sum_g[0], leaf_sum_h[0], leaf_cnt[0], 0.0, config_, 0.0, false);
  tree->SetLeafOutput(0, leaf_out[0]);

  const std::vector<int8_t>& used_bytree = col_sampler_.is_feature_used_bytree();
  std::vector<int8_t> all_used_bytree(used_bytree.begin(), used_bytree.end());

  const int num_threads = std::max(1, share_state_->num_threads);

  // Fast path when every active row has the exact same positive Hessian (e.g. unweighted L2
  // regression): per-bin row counts are exact from histogram Hessians (`h / h0`), avoiding any
  // separate counting pass. Otherwise the exact per-bin row counts come from the bins, but only for the
  // features that can still win a level: a bound on the gain that needs no counts rules out the others.
  std::vector<double> leaf_min_h(static_cast<size_t>(max_leaves), 0.0);
  bool uniform_positive_hess = false;
  double uniform_hess_val = 0.0;
  // Bound on the rounding error of a sum of histogram Hessians, or infinity if no bound holds. Histograms of a
  // constant Hessian are counts times the first row's value: they say nothing about rows of other values, which
  // stochastic quantization can produce.
  double hess_tol = std::numeric_limits<double>::infinity();
  {
    data_size_t check_cnt = 0;
    const data_size_t* root_idx = data_partition_->GetIndexOnLeaf(0, &check_cnt);
    if (check_cnt > 0) {
      const score_t h0 = hessians_[root_idx[0]];
      score_t min_h = h0;
      bool all_equal = true;
      for (data_size_t j = 1; j < check_cnt; ++j) {
        const score_t h = hessians_[root_idx[j]];
        all_equal &= (h == h0);
        min_h = std::min(min_h, h);
      }
      uniform_positive_hess = all_equal && h0 > static_cast<score_t>(0) && std::isfinite(static_cast<double>(h0));
      uniform_hess_val = uniform_positive_hess ? static_cast<double>(h0) : 0.0;
      leaf_min_h[0] = static_cast<double>(min_h);
      if (min_h >= static_cast<score_t>(0) && std::isfinite(leaf_sum_h[0]) && !share_state_->is_constant_hessian) {
        hess_tol = 16.0 * (static_cast<double>(check_cnt) + 65536.0) * std::numeric_limits<double>::epsilon() *
                   leaf_sum_h[0];
      }
    }
  }

  struct ObliviousCountCol {
    bool ready = false;
    const void* dense = nullptr;
    uint8_t bit_type = 0;
    uint32_t min_bin = 0;
    uint32_t max_bin = 0;
    uint32_t most_freq_bin = 0;
    bool has_sparse_entries = false;
    std::vector<data_size_t> sparse_rows;
    std::vector<uint32_t> sparse_bins;
    std::unique_ptr<BinIterator> iterator;
    // Exact counts [leaf position in level x num_bin] of the last level this feature was counted for.
    int level = -1;
    std::vector<data_size_t> counts;
    // Categorical features: rows of the tree in each bin. The leaves of every level hold the same rows.
    std::vector<data_size_t> tree_counts;
  };
  std::vector<ObliviousCountCol> count_cols(uniform_positive_hess ? 0 : static_cast<size_t>(num_features_));

  // Without bagging the rows of a tree are all rows, so the category counts of an earlier tree still hold.
  const bool tree_has_all_rows = root_cnt == train_data_->num_data();
  if (!uniform_positive_hess && tree_has_all_rows) {
    oblivious_cat_bin_counts_.resize(static_cast<size_t>(num_features_));
    for (int f = 0; f < num_features_; ++f) {
      count_cols[static_cast<size_t>(f)].tree_counts = oblivious_cat_bin_counts_[static_cast<size_t>(f)];
    }
  }

  auto init_count_col = [&](int f) {
    ObliviousCountCol& col = count_cols[static_cast<size_t>(f)];
    col.ready = true;
    col.dense = train_data_->GetDenseFeatureData(f, &col.bit_type, &col.min_bin, &col.max_bin, &col.most_freq_bin);
    if (col.dense != nullptr && col.bit_type != 1 && col.bit_type != 2 && col.bit_type != 4 && col.bit_type != 8 &&
        col.bit_type != 16 && col.bit_type != 32) {
      col.dense = nullptr;
    }
    if (col.dense == nullptr) {
      col.iterator.reset(train_data_->FeatureIterator(f));
      col.has_sparse_entries = train_data_->ForEachFeatureNonDefault(
          f, &col.most_freq_bin,
          [&col](data_size_t row, uint32_t decoded_bin) -> bool {
            col.sparse_rows.push_back(row);
            col.sparse_bins.push_back(decoded_bin);
            return true;
          });
    }
  };

  auto count_dense_col = [](const ObliviousCountCol& col, const data_size_t* idx, data_size_t cnt, data_size_t* dst) {
    const uint32_t min_bin = col.min_bin;
    const uint32_t max_bin = col.max_bin;
    const uint32_t most_freq_bin = col.most_freq_bin;
    const uint32_t bin_off = (most_freq_bin == 0u) ? 1u : 0u;
    const auto accumulate = [&](auto&& read_raw) {
      for (data_size_t j = 0; j < cnt; ++j) {
        const uint32_t raw = read_raw(idx[j]);
        const uint32_t b = (raw >= min_bin && raw <= max_bin) ? (raw - min_bin + bin_off) : most_freq_bin;
        ++dst[b];
      }
    };
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(col.dense);
    switch (col.bit_type) {
      case 1:
        accumulate([bytes](data_size_t r) { return static_cast<uint32_t>((bytes[r >> 3] >> (r & 7)) & 0x1u); });
        break;
      case 2:
        accumulate([bytes](data_size_t r) { return static_cast<uint32_t>((bytes[r >> 2] >> ((r & 3) << 1)) & 0x3u); });
        break;
      case 4:
        accumulate([bytes](data_size_t r) { return static_cast<uint32_t>((bytes[r >> 1] >> ((r & 1) << 2)) & 0xfu); });
        break;
      case 8:
        accumulate([bytes](data_size_t r) { return static_cast<uint32_t>(bytes[r]); });
        break;
      case 16: {
        const uint16_t* vals = reinterpret_cast<const uint16_t*>(col.dense);
        accumulate([vals](data_size_t r) { return static_cast<uint32_t>(vals[r]); });
        break;
      }
      default: {
        const uint32_t* vals = reinterpret_cast<const uint32_t*>(col.dense);
        accumulate([vals](data_size_t r) { return vals[r]; });
        break;
      }
    }
  };

  // Position in the level of the leaf that holds each row (-1: not in this tree), for sparse columns.
  std::vector<int16_t> row_leaf_pos;
  int row_leaf_pos_level = -1;
  std::mutex row_leaf_pos_mutex;

  // Exact rows per [leaf position in level x bin] of feature f at depth d. If the parent level was counted
  // too, only the smaller child of each split is counted and the larger one follows by subtraction.
  auto count_feature = [&](int f, int d, const std::vector<int>& leaves, bool parallel_rows) -> const data_size_t* {
    ObliviousCountCol& col = count_cols[static_cast<size_t>(f)];
    if (!col.ready) {
      init_count_col(f);
    }
    const size_t num_bin = static_cast<size_t>(train_data_->FeatureNumBin(f));
    const size_t num_leaves = leaves.size();
    const bool from_parent = d > 0 && col.level == d - 1;
    std::vector<data_size_t> counts(num_leaves * num_bin, 0);

    auto is_counted = [&](size_t u) {
      if (!from_parent) {
        return true;
      }
      const data_size_t cnt = leaf_cnt[static_cast<size_t>(leaves[u])];
      const data_size_t sibling_cnt = leaf_cnt[static_cast<size_t>(leaves[u ^ 1])];
      return cnt < sibling_cnt || (cnt == sibling_cnt && (u & 1) == 0);
    };
    data_size_t rows_to_count = 0;
    for (size_t u = 0; u < num_leaves; ++u) {
      if (is_counted(u)) {
        rows_to_count += leaf_cnt[static_cast<size_t>(leaves[u])];
      }
    }

    if (col.dense == nullptr && col.has_sparse_entries &&
        col.sparse_rows.size() < static_cast<size_t>(rows_to_count)) {
      {
        std::lock_guard<std::mutex> lock(row_leaf_pos_mutex);
        if (row_leaf_pos_level != d) {
          row_leaf_pos.resize(static_cast<size_t>(train_data_->num_data()), static_cast<int16_t>(-1));
          for (size_t u = 0; u < num_leaves; ++u) {
            data_size_t cnt = 0;
            const data_size_t* indices = data_partition_->GetIndexOnLeaf(leaves[u], &cnt);
            for (data_size_t j = 0; j < cnt; ++j) {
              row_leaf_pos[static_cast<size_t>(indices[j])] = static_cast<int16_t>(u);
            }
          }
          row_leaf_pos_level = d;
        }
      }
      std::vector<data_size_t> non_default(num_leaves, 0);
      const size_t nnz = col.sparse_rows.size();
      for (size_t k = 0; k < nnz; ++k) {
        const int16_t u = row_leaf_pos[static_cast<size_t>(col.sparse_rows[k])];
        if (u >= 0) {
          ++counts[static_cast<size_t>(u) * num_bin + col.sparse_bins[k]];
          ++non_default[static_cast<size_t>(u)];
        }
      }
      for (size_t u = 0; u < num_leaves; ++u) {
        counts[u * num_bin + col.most_freq_bin] += leaf_cnt[static_cast<size_t>(leaves[u])] - non_default[u];
      }
    } else {
      for (size_t u = 0; u < num_leaves; ++u) {
        if (!is_counted(u)) {
          continue;
        }
        data_size_t cnt = 0;
        const data_size_t* indices = data_partition_->GetIndexOnLeaf(leaves[u], &cnt);
        data_size_t* dst = counts.data() + u * num_bin;
        if (col.dense == nullptr) {
          col.iterator->Reset(0);
          for (data_size_t j = 0; j < cnt; ++j) {
            ++dst[col.iterator->Get(indices[j])];
          }
        } else if (parallel_rows && num_threads > 1 && cnt >= 65536) {
          std::vector<std::vector<data_size_t>> thread_counts(static_cast<size_t>(num_threads));
          OMP_INIT_EX();
          #pragma omp parallel for num_threads(num_threads) schedule(static, 1)
          for (int t = 0; t < num_threads; ++t) {
            OMP_LOOP_EX_BEGIN();
            const data_size_t begin = static_cast<data_size_t>(static_cast<int64_t>(cnt) * t / num_threads);
            const data_size_t end = static_cast<data_size_t>(static_cast<int64_t>(cnt) * (t + 1) / num_threads);
            std::vector<data_size_t> local(num_bin, 0);
            count_dense_col(col, indices + begin, end - begin, local.data());
            thread_counts[static_cast<size_t>(t)] = std::move(local);
            OMP_LOOP_EX_END();
          }
          OMP_THROW_EX();
          for (const auto& local : thread_counts) {
            for (size_t b = 0; b < num_bin; ++b) {
              dst[b] += local[b];
            }
          }
        } else {
          count_dense_col(col, indices, cnt, dst);
        }
      }
      if (from_parent) {
        for (size_t u = 0; u < num_leaves; ++u) {
          if (is_counted(u)) {
            continue;
          }
          const data_size_t* parent = col.counts.data() + (u / 2) * num_bin;
          const data_size_t* sibling = counts.data() + (u ^ 1) * num_bin;
          data_size_t* dst = counts.data() + u * num_bin;
          for (size_t b = 0; b < num_bin; ++b) {
            dst[b] = parent[b] - sibling[b];
          }
        }
      }
    }
    col.counts = std::move(counts);
    col.level = d;
    return col.counts.data();
  };

  auto build_leaf_hist = [&](int leaf_id, const std::vector<int8_t>& feat_mask) -> FeatureHistogram* {
    FeatureHistogram* hist_arr = nullptr;
    histogram_pool_.Get(leaf_id, &hist_arr);
    data_size_t cnt = 0;
    const data_size_t* indices = data_partition_->GetIndexOnLeaf(leaf_id, &cnt);
    hist_t* ptr = hist_arr[0].RawData() - kHistOffset;
    if (cnt > 0) {
      train_data_->ConstructHistograms<false, 0>(
          feat_mask, indices, cnt, gradients_, hessians_,
          ordered_gradients_.data(), ordered_hessians_.data(), share_state_.get(), ptr);
      const double sg = leaf_sum_g[static_cast<size_t>(leaf_id)];
      const double sh = leaf_sum_h[static_cast<size_t>(leaf_id)];
      for (int f = 0; f < num_features_; ++f) {
        if (feat_mask[f]) {
          train_data_->FixHistogram(f, sg, sh, hist_arr[f].RawData());
        }
      }
    } else {
      for (int f = 0; f < num_features_; ++f) {
        if (feat_mask[f]) {
          const FeatureMetainfo* m = hist_arr[f].meta();
          const int n = (m->num_bin - m->offset) * 2;
          if (n > 0) {
            std::memset(hist_arr[f].RawData(), 0, static_cast<size_t>(n) * sizeof(hist_t));
          }
        }
      }
    }
    return hist_arr;
  };

  // Build root histogram once.
  std::vector<int> level_leaves = {0};
  std::vector<uint8_t> hist_valid(static_cast<size_t>(max_leaves), 0);
  build_leaf_hist(0, all_used_bytree);
  hist_valid[0] = 1;

  const data_size_t min_data_in_leaf = config_->min_data_in_leaf;
  const double min_sum_hess = config_->min_sum_hessian_in_leaf;

  for (int d = 0; d < target_depth; ++d) {
    const int num_level_leaves = static_cast<int>(level_leaves.size());
    // Ensure every active leaf has its histogram available without pool eviction
    // aliasing pointers when histogram_pool_size bounds cache_size() below
    // num_level_leaves.
    const bool pool_bounded = (histogram_pool_.cache_size() < num_level_leaves);
    std::vector<FeatureHistogram*> level_hists(static_cast<size_t>(num_level_leaves), nullptr);
    std::vector<const FeatureMetainfo*> feat_metas(static_cast<size_t>(num_features_), nullptr);
    std::vector<size_t> feat_hist_offsets(static_cast<size_t>(num_features_ + 1), 0);
    std::vector<hist_t> level_hist_buf;
    size_t per_leaf_hist_len = 0;
    bool any_splittable_leaf = false;
    for (int u = 0; u < num_level_leaves; ++u) {
      const int lid = level_leaves[static_cast<size_t>(u)];
      if (leaf_cnt[static_cast<size_t>(lid)] >= 2 * min_data_in_leaf) {
        any_splittable_leaf = true;
      }
      FeatureHistogram* h_ptr = nullptr;
      const bool hit = histogram_pool_.Get(lid, &h_ptr);
      if (!hit || !hist_valid[static_cast<size_t>(lid)]) {
        h_ptr = build_leaf_hist(lid, all_used_bytree);
        hist_valid[static_cast<size_t>(lid)] = 1;
      }
      if (u == 0) {
        for (int f = 0; f < num_features_; ++f) {
          feat_metas[static_cast<size_t>(f)] = h_ptr[f].meta();
          const FeatureMetainfo* m = feat_metas[static_cast<size_t>(f)];
          const size_t n = static_cast<size_t>(std::max(0, (m->num_bin - m->offset) * 2));
          feat_hist_offsets[static_cast<size_t>(f)] = per_leaf_hist_len;
          per_leaf_hist_len += n;
        }
        feat_hist_offsets[static_cast<size_t>(num_features_)] = per_leaf_hist_len;
        if (pool_bounded) {
          level_hist_buf.resize(static_cast<size_t>(num_level_leaves) * per_leaf_hist_len);
        }
      }
      if (pool_bounded) {
        hist_t* dst_leaf = level_hist_buf.data() + static_cast<size_t>(u) * per_leaf_hist_len;
        for (int f = 0; f < num_features_; ++f) {
          if (all_used_bytree[static_cast<size_t>(f)]) {
            const size_t off = feat_hist_offsets[static_cast<size_t>(f)];
            const size_t len = feat_hist_offsets[static_cast<size_t>(f + 1)] - off;
            if (len > 0) {
              std::memcpy(dst_leaf + off, h_ptr[f].RawData(), len * sizeof(hist_t));
            }
          }
        }
      } else {
        level_hists[static_cast<size_t>(u)] = h_ptr;
      }
    }
    if (!any_splittable_leaf) {
      break;
    }

    // Per-level feature subsampling (feature_fraction_bylevel and feature_fraction_bynode).
    if (col_sampler_.level_sampling()) {
      col_sampler_.GetByObliviousLevel(d, &smaller_node_used_features_scratch_);
    }
    const std::vector<int8_t>& level_feat_mask =
        col_sampler_.level_sampling() ? smaller_node_used_features_scratch_
        : (config_->feature_fraction_bynode < 1.0 - kEpsilon)
            ? col_sampler_.GetByNode(tree, level_leaves[0], &smaller_node_used_features_scratch_)
            : all_used_bytree;

    std::vector<ObliviousCandidate> thread_best(static_cast<size_t>(num_threads));
    // True if the Hessian sums of the two children prove that both hold rows and that the split breaks
    // min_data or min_sum_hessian_in_leaf.
    auto surely_invalid = [&](int lid, double lh, double rh, data_size_t min_data, double tol) {
      if (!(lh > tol && rh > tol)) {
        return false;
      }
      const double min_child_h = leaf_min_h[static_cast<size_t>(lid)] * static_cast<double>(min_data);
      return leaf_cnt[static_cast<size_t>(lid)] < 2 * static_cast<int64_t>(min_data) ||
             lh + tol < min_child_h || rh + tol < min_child_h || lh < min_sum_hess || rh < min_sum_hess;
    };
    // The most that a leaf can add to the gain of a split, whatever the row counts are. NaN stays NaN.
    auto leaf_gain_bound = [&](int lid, double lg, double lh, double rg, double rh, double extra_l2) {
      if (lh < min_sum_hess || rh < min_sum_hess) {
        return 0.0;  // the leaf is either not split or breaks the limit
      }
      const double pout = leaf_out[static_cast<size_t>(lid)];
      const double delta = ObliviousCalcLeafGain(lg, lh, 1, pout, config_, extra_l2) +
                           ObliviousCalcLeafGain(rg, rh, 1, pout, config_, extra_l2) -
                           leaf_gain[static_cast<size_t>(lid)];
      return delta <= 0.0 ? 0.0 : delta;
    };
    auto raise_bound = [](double* bound, double gain) {
      if (std::isnan(gain)) {
        *bound = std::numeric_limits<double>::infinity();
      } else if (gain > *bound) {
        *bound = gain;
      }
    };

    // Searches feature f. With bound_only the row counts are not used: nothing is recorded, and the result is
    // an upper bound of the feature's gain (a leaf adds its gain if that is positive, and a threshold is
    // dropped only if the Hessian sums prove that it breaks a leaf limit). Otherwise the best candidate goes
    // to best_cand, with exact row counts in cnt_table (nullptr: derived from the uniform Hessian).
    auto search_feature = [&](int f, const data_size_t* cnt_table, ObliviousCandidate* best_cand,
                              auto bound_only_tag) -> double {
      using BoundOnly = decltype(bound_only_tag);  // a type: MSVC rejects a constexpr local in nested lambdas
      double gain_bound = kMinScore;
      const FeatureMetainfo* meta = feat_metas[static_cast<size_t>(f)];
      const int num_bin = meta->num_bin;
      if (num_bin <= 1) {
        return gain_bound;
      }
      const int8_t offset = meta->offset;
      const MissingType missing_type = meta->missing_type;
      const uint32_t default_bin = meta->default_bin;
      const int real_f = train_data_->RealFeatureIndex(f);
      // After a reset to a Dataset with another most frequent bin, the histogram's bins are not the counted ones.
      const bool offset_matches =
          (offset == 1) == (train_data_->FeatureBinMapper(f)->GetMostFreqBin() == 0);
      const double feature_tol = offset_matches ? hess_tol : std::numeric_limits<double>::infinity();

      // Reconstruct full [num_level_leaves x num_bin] (g, h, cnt) tables for feature f.
      std::vector<double> bin_g(static_cast<size_t>(num_level_leaves) * static_cast<size_t>(num_bin), 0.0);
      std::vector<double> bin_h(static_cast<size_t>(num_level_leaves) * static_cast<size_t>(num_bin), 0.0);
      std::vector<data_size_t> uniform_counts;
      if (uniform_positive_hess) {
        uniform_counts.resize(static_cast<size_t>(num_level_leaves) * static_cast<size_t>(num_bin), 0);
      }
      const data_size_t* bin_c = uniform_positive_hess ? uniform_counts.data() : cnt_table;

      for (int u = 0; u < num_level_leaves; ++u) {
        const int lid = level_leaves[static_cast<size_t>(u)];
        const data_size_t lcnt = leaf_cnt[static_cast<size_t>(lid)];
        if (lcnt <= 0) {
          continue;
        }
        const double sg = leaf_sum_g[static_cast<size_t>(lid)];
        const double sh = leaf_sum_h[static_cast<size_t>(lid)];
        const hist_t* hdata = pool_bounded
                                  ? (level_hist_buf.data() + static_cast<size_t>(u) * per_leaf_hist_len +
                                     feat_hist_offsets[static_cast<size_t>(f)])
                                  : level_hists[static_cast<size_t>(u)][f].RawData();
        const size_t base = static_cast<size_t>(u) * static_cast<size_t>(num_bin);
        double rest_g = sg;
        double rest_h = sh;
        data_size_t rest_c = lcnt;
        for (int i = 0; i < num_bin - offset; ++i) {
          const int b = i + offset;
          const double g = static_cast<double>(GET_GRAD(hdata, i));
          const double h = static_cast<double>(GET_HESS(hdata, i));
          bin_g[base + static_cast<size_t>(b)] = g;
          bin_h[base + static_cast<size_t>(b)] = h;
          if (uniform_positive_hess) {
            const data_size_t c = static_cast<data_size_t>(std::max<int64_t>(0, Common::RoundInt(h / uniform_hess_val)));
            uniform_counts[base + static_cast<size_t>(b)] = c;
            if (offset == 1) {
              rest_c = std::max<data_size_t>(0, rest_c - c);
            }
          }
          if (offset == 1) {
            rest_g -= g;
            rest_h -= h;
          }
        }
        if (offset == 1) {
          bin_g[base] = rest_g;
          bin_h[base] = std::max(0.0, rest_h);
          if (uniform_positive_hess) {
            uniform_counts[base] = rest_c;
          }
        }
      }

      if (meta->bin_type == BinType::NumericalBin) {
        const bool is_zero_missing = (missing_type == MissingType::Zero);
        const bool is_nan_missing = (missing_type == MissingType::NaN);
        const int max_thr_default_right = num_bin - 2;
        const int max_thr_default_left = is_nan_missing ? (num_bin - 3) : (num_bin - 2);
        const int num_dirs = (is_zero_missing || is_nan_missing) ? 2 : 1;

        int forced_thr = -1;
        if (config_->extra_trees && max_thr_default_right >= 0) {
          const uint64_t h = ObliviousSplitMix64(
              (static_cast<uint64_t>(config_->extra_seed) << 32) ^
              (tree_idx * 0x9e3779b97f4a7c15ULL) ^
              (static_cast<uint64_t>(d) << 20) ^
              static_cast<uint64_t>(real_f));
          forced_thr = static_cast<int>(h % static_cast<uint64_t>(max_thr_default_right + 1));
        }

        std::vector<double> gain_sum(static_cast<size_t>(num_bin), 0.0);
        std::vector<uint8_t> has_valid(static_cast<size_t>(num_bin), 0);

        for (int dir = 0; dir < num_dirs; ++dir) {
          const bool def_left = (num_dirs == 1) ? true : (dir == 0);
          const int max_thr = def_left ? max_thr_default_left : max_thr_default_right;
          if (max_thr < 0) {
            continue;
          }
          std::fill(gain_sum.begin(), gain_sum.begin() + max_thr + 1, 0.0);
          std::fill(has_valid.begin(), has_valid.begin() + max_thr + 1, 0);

          for (int u = 0; u < num_level_leaves; ++u) {
            const int lid = level_leaves[static_cast<size_t>(u)];
            const data_size_t pcnt = leaf_cnt[static_cast<size_t>(lid)];
            if (pcnt <= 0) {
              continue;
            }
            const double pg = leaf_sum_g[static_cast<size_t>(lid)];
            const double ph = leaf_sum_h[static_cast<size_t>(lid)];
            const double pout = leaf_out[static_cast<size_t>(lid)];
            const double pgain = leaf_gain[static_cast<size_t>(lid)];
            const size_t base = static_cast<size_t>(u) * static_cast<size_t>(num_bin);

            double lg = 0.0;
            double lh = 0.0;
            data_size_t lc = 0;
            if (is_nan_missing && def_left) {
              lg += bin_g[base + static_cast<size_t>(num_bin - 1)];
              lh += bin_h[base + static_cast<size_t>(num_bin - 1)];
              if constexpr (!BoundOnly::value) {
                lc += bin_c[base + static_cast<size_t>(num_bin - 1)];
              }
            } else if (is_zero_missing && def_left && static_cast<int>(default_bin) < num_bin) {
              lg += bin_g[base + static_cast<size_t>(default_bin)];
              lh += bin_h[base + static_cast<size_t>(default_bin)];
              if constexpr (!BoundOnly::value) {
                lc += bin_c[base + static_cast<size_t>(default_bin)];
              }
            }

            for (int thr = 0; thr <= max_thr; ++thr) {
              if (!(is_zero_missing && static_cast<uint32_t>(thr) == default_bin)) {
                lg += bin_g[base + static_cast<size_t>(thr)];
                lh += bin_h[base + static_cast<size_t>(thr)];
                if constexpr (!BoundOnly::value) {
                  lc += bin_c[base + static_cast<size_t>(thr)];
                }
              }
              if (has_valid[static_cast<size_t>(thr)] & 2u) {
                continue;  // another leaf already ruled this threshold out
              }
              if (forced_thr >= 0 && thr != forced_thr) {
                continue;
              }
              if (is_zero_missing && static_cast<uint32_t>(thr) == default_bin &&
                  !(def_left && default_bin == 0u)) {
                continue;
              }
              if constexpr (BoundOnly::value) {
                if (surely_invalid(lid, lh, ph - lh, min_data_in_leaf, feature_tol)) {
                  has_valid[static_cast<size_t>(thr)] |= 2u;
                } else {
                  const double add = leaf_gain_bound(lid, lg, lh, pg - lg, ph - lh, 0.0);
                  if (add != 0.0) {
                    gain_sum[static_cast<size_t>(thr)] += add;
                    has_valid[static_cast<size_t>(thr)] |= 1u;
                  }
                }
                continue;
              }
              const data_size_t rc = std::max<data_size_t>(0, pcnt - lc);
              if (lc == 0 || rc == 0) {
                continue;
              }
              const double rh = ph - lh;
              if (lc < min_data_in_leaf || rc < min_data_in_leaf ||
                  lh < min_sum_hess || rh < min_sum_hess) {
                has_valid[static_cast<size_t>(thr)] |= 2u;
                continue;
              }
              const double rg = pg - lg;
              const double child_gain =
                  ObliviousCalcLeafGain(lg, lh, lc, pout, config_) +
                  ObliviousCalcLeafGain(rg, rh, rc, pout, config_);
              const double delta_gain = child_gain - pgain;
              gain_sum[static_cast<size_t>(thr)] += delta_gain;
              has_valid[static_cast<size_t>(thr)] |= 1u;
            }
          }

          const double feat_pen = oblivious_cegb_.PenaltyForFeature(real_f);
          for (int thr = 0; thr <= max_thr; ++thr) {
            if (has_valid[static_cast<size_t>(thr)] != 1u) {
              continue;
            }
            const double total_g = gain_sum[static_cast<size_t>(thr)] - feat_pen;
            if constexpr (BoundOnly::value) {
              raise_bound(&gain_bound, total_g);
              continue;
            }
            if (total_g > config_->min_gain_to_split) {
              ObliviousCandidate cand;
              cand.inner_feature = f;
              cand.real_feature = real_f;
              cand.is_categorical = false;
              cand.threshold = static_cast<uint32_t>(thr);
              cand.default_left = def_left;
              cand.total_gain = total_g;
              if (cand.BetterThan(*best_cand)) {
                *best_cand = std::move(cand);
              }
            }
          }
        }
      } else {
        // Categorical oblivious split: bin 0 is always the unknown/missing bin regardless of missing_type.
        const int cat_start = 1;
        bool has_missing_cat = false;
        {
          data_size_t miss_c = 0;
          if constexpr (BoundOnly::value) {
            miss_c = count_cols[static_cast<size_t>(f)].tree_counts[0];
          } else {
            for (int u = 0; u < num_level_leaves; ++u) {
              miss_c += bin_c[static_cast<size_t>(u) * static_cast<size_t>(num_bin)];
            }
          }
          has_missing_cat = (miss_c > 0);
        }
        std::vector<int> active_cats;
        std::vector<double> glob_g(static_cast<size_t>(num_bin), 0.0);
        std::vector<double> glob_h(static_cast<size_t>(num_bin), 0.0);
        std::vector<data_size_t> glob_c(static_cast<size_t>(num_bin), 0);
        if constexpr (BoundOnly::value) {
          glob_c = count_cols[static_cast<size_t>(f)].tree_counts;
        }
        for (int b = cat_start; b < num_bin; ++b) {
          for (int u = 0; u < num_level_leaves; ++u) {
            const size_t idx = static_cast<size_t>(u) * static_cast<size_t>(num_bin) + static_cast<size_t>(b);
            glob_g[static_cast<size_t>(b)] += bin_g[idx];
            glob_h[static_cast<size_t>(b)] += bin_h[idx];
            if constexpr (!BoundOnly::value) {
              glob_c[static_cast<size_t>(b)] += bin_c[idx];
            }
          }
          if (glob_c[static_cast<size_t>(b)] > 0) {
            active_cats.push_back(b);
          }
        }
        if constexpr (!BoundOnly::value) {
          if (!uniform_positive_hess && count_cols[static_cast<size_t>(f)].tree_counts.empty()) {
            std::vector<data_size_t> tree_counts = glob_c;
            for (int u = 0; u < num_level_leaves; ++u) {
              tree_counts[0] += bin_c[static_cast<size_t>(u) * static_cast<size_t>(num_bin)];
            }
            if (tree_has_all_rows) {
              oblivious_cat_bin_counts_[static_cast<size_t>(f)] = tree_counts;
            }
            count_cols[static_cast<size_t>(f)].tree_counts = std::move(tree_counts);
          }
        }
        if (active_cats.empty() || (!has_missing_cat && active_cats.size() < 2)) {
          return gain_bound;
        }

        const bool use_onehot = (static_cast<int>(active_cats.size()) <= config_->max_cat_to_onehot);
        const double cat_extra_l2 = use_onehot ? 0.0 : config_->cat_l2;
        const data_size_t min_cat_child =
            use_onehot ? min_data_in_leaf : std::max<data_size_t>(min_data_in_leaf, config_->min_data_per_group);

        // Sums per leaf over the categories of the current subset, added in subset order.
        std::vector<uint32_t> subset_bins;
        std::vector<double> subset_g(static_cast<size_t>(num_level_leaves));
        std::vector<double> subset_h(static_cast<size_t>(num_level_leaves));
        std::vector<data_size_t> subset_c(static_cast<size_t>(num_level_leaves));
        auto clear_subset = [&]() {
          subset_bins.clear();
          std::fill(subset_g.begin(), subset_g.end(), 0.0);
          std::fill(subset_h.begin(), subset_h.end(), 0.0);
          std::fill(subset_c.begin(), subset_c.end(), 0);
        };
        auto add_to_subset = [&](int b) {
          subset_bins.push_back(static_cast<uint32_t>(b));
          for (int u = 0; u < num_level_leaves; ++u) {
            const size_t idx = static_cast<size_t>(u) * static_cast<size_t>(num_bin) + static_cast<size_t>(b);
            subset_g[static_cast<size_t>(u)] += bin_g[idx];
            subset_h[static_cast<size_t>(u)] += bin_h[idx];
            if constexpr (!BoundOnly::value) {
              subset_c[static_cast<size_t>(u)] += bin_c[idx];
            }
          }
        };
        auto eval_cat_subset = [&]() {
          if (subset_bins.empty() || (!has_missing_cat && subset_bins.size() >= active_cats.size())) {
            return;
          }
          double total_g = 0.0;
          bool any_v = false;
          for (int u = 0; u < num_level_leaves; ++u) {
            const int lid = level_leaves[static_cast<size_t>(u)];
            const data_size_t pcnt = leaf_cnt[static_cast<size_t>(lid)];
            if (pcnt <= 0) {
              continue;
            }
            const double lg = subset_g[static_cast<size_t>(u)];
            const double lh = subset_h[static_cast<size_t>(u)];
            if constexpr (BoundOnly::value) {
              const double other_h = leaf_sum_h[static_cast<size_t>(lid)] - lh;
              if (surely_invalid(lid, lh, other_h, min_cat_child, feature_tol)) {
                return;
              }
              total_g += leaf_gain_bound(lid, lg, lh, leaf_sum_g[static_cast<size_t>(lid)] - lg, other_h, cat_extra_l2);
              continue;
            }
            const data_size_t lc = subset_c[static_cast<size_t>(u)];
            const data_size_t rc = std::max<data_size_t>(0, pcnt - lc);
            if (lc == 0 || rc == 0) {
              continue;
            }
            const double rh = leaf_sum_h[static_cast<size_t>(lid)] - lh;
            if (lc < min_cat_child || rc < min_cat_child ||
                lh < min_sum_hess || rh < min_sum_hess) {
              return;
            }
            const double rg = leaf_sum_g[static_cast<size_t>(lid)] - lg;
            const double pout = leaf_out[static_cast<size_t>(lid)];
            const double delta_gain =
                ObliviousCalcLeafGain(lg, lh, lc, pout, config_, cat_extra_l2) +
                ObliviousCalcLeafGain(rg, rh, rc, pout, config_, cat_extra_l2) -
                leaf_gain[static_cast<size_t>(lid)];
            total_g += delta_gain;
            any_v = true;
          }
          const double adj_g = total_g - oblivious_cegb_.PenaltyForFeature(real_f);
          if constexpr (BoundOnly::value) {
            raise_bound(&gain_bound, adj_g);
            return;
          }
          if (any_v && adj_g > config_->min_gain_to_split) {
            ObliviousCandidate cand;
            cand.inner_feature = f;
            cand.real_feature = real_f;
            cand.is_categorical = true;
            cand.use_cat_l2 = !use_onehot;
            cand.default_left = false;
            cand.cat_bins = subset_bins;
            cand.total_gain = adj_g;
            if (cand.BetterThan(*best_cand)) {
              *best_cand = std::move(cand);
            }
          }
        };

        if (use_onehot) {
          for (int b : active_cats) {
            clear_subset();
            add_to_subset(b);
            eval_cat_subset();
          }
        } else if (config_->cat_random_search > 0) {
          const int trials = config_->cat_random_search;
          const int n_cand = static_cast<int>(active_cats.size());
          const int max_sub = std::min<int>(config_->max_cat_threshold, (n_cand + 1) / 2);
          std::vector<int> pool(active_cats.begin(), active_cats.end());
          uint64_t rng = ObliviousSplitMix64(
              (static_cast<uint64_t>(config_->extra_seed) << 32) ^
              (tree_idx * 0x9e3779b97f4a7c15ULL) ^
              (static_cast<uint64_t>(d) << 24) ^
              static_cast<uint64_t>(real_f));
          for (int tr = 0; tr < trials && max_sub > 0; ++tr) {
            const int sub_sz = 1 + static_cast<int>(ObliviousSplitMix64(++rng) % static_cast<uint64_t>(max_sub));
            for (int j = 0; j < sub_sz; ++j) {
              const int swap_i = j + static_cast<int>(ObliviousSplitMix64(++rng) % static_cast<uint64_t>(n_cand - j));
              std::swap(pool[static_cast<size_t>(j)], pool[static_cast<size_t>(swap_i)]);
            }
            std::vector<uint32_t> sub(static_cast<size_t>(sub_sz));
            for (int j = 0; j < sub_sz; ++j) {
              sub[static_cast<size_t>(j)] = static_cast<uint32_t>(pool[static_cast<size_t>(j)]);
            }
            std::sort(sub.begin(), sub.end());
            clear_subset();
            for (uint32_t b : sub) {
              add_to_subset(static_cast<int>(b));
            }
            eval_cat_subset();
          }
        } else {
          // Sort active categories by regularized mean gradient (Fisher ordering) and scan both ends.
          std::sort(active_cats.begin(), active_cats.end(), [&](int a, int b) {
            const double va = glob_g[static_cast<size_t>(a)] / (glob_h[static_cast<size_t>(a)] + config_->cat_smooth);
            const double vb = glob_g[static_cast<size_t>(b)] / (glob_h[static_cast<size_t>(b)] + config_->cat_smooth);
            if (va != vb) return va < vb;
            return a < b;
          });
          const int n_active = static_cast<int>(active_cats.size());
          const int max_scan = std::min<int>(has_missing_cat ? n_active : (n_active - 1), config_->max_cat_threshold);
          clear_subset();
          data_size_t cur_group_cnt = 0;
          for (int k = 0; k < max_scan; ++k) {
            const int cat_bin = active_cats[static_cast<size_t>(k)];
            add_to_subset(cat_bin);
            cur_group_cnt += glob_c[static_cast<size_t>(cat_bin)];
            if (cur_group_cnt >= config_->min_data_per_group) {
              cur_group_cnt = 0;
              eval_cat_subset();
            }
          }
          clear_subset();
          cur_group_cnt = 0;
          for (int k = 0; k < max_scan; ++k) {
            const int cat_bin = active_cats[static_cast<size_t>(n_active - 1 - k)];
            add_to_subset(cat_bin);
            cur_group_cnt += glob_c[static_cast<size_t>(cat_bin)];
            if (cur_group_cnt >= config_->min_data_per_group) {
              cur_group_cnt = 0;
              eval_cat_subset();
            }
          }
        }
      }
      return gain_bound;
    };

    std::vector<int> level_features;
    for (int f = 0; f < num_features_; ++f) {
      if (all_used_bytree[static_cast<size_t>(f)] && level_feat_mask[static_cast<size_t>(f)] &&
          feat_metas[static_cast<size_t>(f)]->num_bin > 1) {
        level_features.push_back(f);
      }
    }
    const int num_level_features = static_cast<int>(level_features.size());

    if (uniform_positive_hess) {
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
      for (int i = 0; i < num_level_features; ++i) {
        OMP_LOOP_EX_BEGIN();
        search_feature(level_features[static_cast<size_t>(i)], nullptr,
                       &thread_best[static_cast<size_t>(omp_get_thread_num())], std::false_type{});
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    } else {
      // Bound every feature without counts, then count and search exactly in descending order of the bound
      // until no remaining feature can reach the best gain found. The winner has the highest gain and, among
      // equal gains, the lowest feature index, so it depends neither on that order nor on the thread count.
      std::vector<double> bounds(static_cast<size_t>(num_features_), std::numeric_limits<double>::infinity());
      if (!(config_->path_smooth > kEpsilon)) {  // path smoothing needs the counts for the gain itself
        OMP_INIT_EX();
        #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
        for (int i = 0; i < num_level_features; ++i) {
          OMP_LOOP_EX_BEGIN();
          const int f = level_features[static_cast<size_t>(i)];
          if (feat_metas[static_cast<size_t>(f)]->bin_type == BinType::NumericalBin ||
              !count_cols[static_cast<size_t>(f)].tree_counts.empty()) {
            bounds[static_cast<size_t>(f)] = search_feature(f, nullptr, nullptr, std::true_type{});
          }
          OMP_LOOP_EX_END();
        }
        OMP_THROW_EX();
      }
      std::stable_sort(level_features.begin(), level_features.end(), [&bounds](int a, int b) {
        return bounds[static_cast<size_t>(a)] > bounds[static_cast<size_t>(b)];
      });
      // Allowance for rounding in the gains, relative to the terms they are the difference of.
      double parent_gain = 0.0;
      for (int lid : level_leaves) {
        parent_gain += std::fabs(leaf_gain[static_cast<size_t>(lid)]);
      }
      std::atomic<double> best_gain(config_->min_gain_to_split);
      auto evaluate = [&](int f, ObliviousCandidate* best_cand, bool parallel_rows) {
        const double bound = bounds[static_cast<size_t>(f)];
        const double to_beat = best_gain.load(std::memory_order_relaxed);
        if (bound == kMinScore) {
          return;  // no split of this feature is allowed
        }
        if (bound + 1e-10 * (parent_gain + std::fabs(bound)) < to_beat) {
          return;
        }
        search_feature(f, count_feature(f, d, level_leaves, parallel_rows), best_cand, std::false_type{});
        const double found = best_cand->total_gain;
        double seen = best_gain.load(std::memory_order_relaxed);
        while (found > seen && !best_gain.compare_exchange_weak(seen, found, std::memory_order_relaxed)) {
        }
      };
      // The first feature usually settles the level: count it with all threads.
      if (num_level_features > 0) {
        evaluate(level_features[0], &thread_best[0], true);
      }
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
      for (int i = 1; i < num_level_features; ++i) {
        OMP_LOOP_EX_BEGIN();
        evaluate(level_features[static_cast<size_t>(i)], &thread_best[static_cast<size_t>(omp_get_thread_num())], false);
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }

    ObliviousCandidate best;
    for (int t = 0; t < num_threads; ++t) {
      if (thread_best[static_cast<size_t>(t)].BetterThan(best)) {
        best = thread_best[static_cast<size_t>(t)];
      }
    }
    if (best.inner_feature < 0 || !(best.total_gain > config_->min_gain_to_split)) {
      break;
    }
    const double level_pen = oblivious_cegb_.PenaltyForFeature(best.real_feature);
    oblivious_cegb_.OnSplitSelected(best.real_feature, cegb_used_ptr, root_cnt);

    // Prepare split payload once for the level.
    const int best_f = best.inner_feature;
    const int best_real_f = best.real_feature;
    const MissingType best_mt = train_data_->FeatureBinMapper(best_f)->missing_type();
    double threshold_double = 0.0;
    std::vector<uint32_t> cat_bitset_inner;
    std::vector<uint32_t> cat_bitset_real;
    if (!best.is_categorical) {
      threshold_double = train_data_->RealThreshold(best_f, best.threshold);
    } else {
      cat_bitset_inner = Common::ConstructBitset(best.cat_bins.data(), static_cast<int>(best.cat_bins.size()));
      std::vector<int> real_cats(best.cat_bins.size());
      for (size_t i = 0; i < best.cat_bins.size(); ++i) {
        real_cats[i] = static_cast<int>(train_data_->RealThreshold(best_f, best.cat_bins[i]));
      }
      cat_bitset_real = Common::ConstructBitset(real_cats.data(), static_cast<int>(real_cats.size()));
    }

    // Apply the winning split to EVERY leaf at depth d to maintain exact symmetry.
    struct PendingNodeSplit {
      int left_leaf = 0;
      int next_leaf_id = 0;
      data_size_t lc = 0;
      data_size_t rc = 0;
      double lg = 0.0;
      double lh = 0.0;
      double rg = 0.0;
      double rh = 0.0;
      double lmin_h = std::numeric_limits<double>::infinity();
      double rmin_h = std::numeric_limits<double>::infinity();
      double lout = 0.0;
      double rout = 0.0;
      double lgain_val = 0.0;
      double rgain_val = 0.0;
      double raw_node_gain = 0.0;
    };
    std::vector<PendingNodeSplit> pending_nodes;
    pending_nodes.reserve(static_cast<size_t>(num_level_leaves));
    double sum_raw_level_gain = 0.0;

    for (int u = 0; u < num_level_leaves; ++u) {
      PendingNodeSplit item;
      item.left_leaf = level_leaves[static_cast<size_t>(u)];
      item.next_leaf_id = tree->NextLeafId() + u;
      const data_size_t pcnt = data_partition_->leaf_count(item.left_leaf);

      if (pcnt == 0) {
        data_partition_->SplitEmpty(item.left_leaf, item.next_leaf_id);
      } else if (!best.is_categorical) {
        data_partition_->Split(item.left_leaf, train_data_, best_f, &best.threshold, 1,
                               best.default_left, item.next_leaf_id);
      } else {
        data_partition_->Split(item.left_leaf, train_data_, best_f,
                               cat_bitset_inner.data(), static_cast<int>(cat_bitset_inner.size()),
                               false, item.next_leaf_id);
      }

      // Compute exact post-partition gradient/hessian sums for left and right children.
      const data_size_t* l_idx = data_partition_->GetIndexOnLeaf(item.left_leaf, &item.lc);
      const data_size_t* r_idx = data_partition_->GetIndexOnLeaf(item.next_leaf_id, &item.rc);
      for (data_size_t j = 0; j < item.lc; ++j) {
        const data_size_t row = l_idx[j];
        item.lg += static_cast<double>(gradients_[row]);
        item.lh += static_cast<double>(hessians_[row]);
        if (!uniform_positive_hess) {  // only the gain bound reads the minima
          item.lmin_h = std::min(item.lmin_h, static_cast<double>(hessians_[row]));
        }
      }
      for (data_size_t j = 0; j < item.rc; ++j) {
        const data_size_t row = r_idx[j];
        item.rg += static_cast<double>(gradients_[row]);
        item.rh += static_cast<double>(hessians_[row]);
        if (!uniform_positive_hess) {  // only the gain bound reads the minima
          item.rmin_h = std::min(item.rmin_h, static_cast<double>(hessians_[row]));
        }
      }

      const double pout = leaf_out[static_cast<size_t>(item.left_leaf)];
      const double pgain = leaf_gain[static_cast<size_t>(item.left_leaf)];
      const double split_extra_l2 = (best.is_categorical && best.use_cat_l2) ? config_->cat_l2 : 0.0;
      item.lout = ObliviousCalcLeafOutput(item.lg, item.lh, item.lc, pout, config_, split_extra_l2);
      item.rout = ObliviousCalcLeafOutput(item.rg, item.rh, item.rc, pout, config_, split_extra_l2);
      const double lgain_split = ObliviousCalcLeafGain(item.lg, item.lh, item.lc, pout, config_, split_extra_l2);
      const double rgain_split = ObliviousCalcLeafGain(item.rg, item.rh, item.rc, pout, config_, split_extra_l2);
      item.lgain_val = ObliviousCalcLeafGain(item.lg, item.lh, item.lc, pout, config_);
      item.rgain_val = ObliviousCalcLeafGain(item.rg, item.rh, item.rc, pout, config_);
      item.raw_node_gain = (item.lc > 0 && item.rc > 0) ? std::max(0.0, lgain_split + rgain_split - pgain) : 0.0;
      sum_raw_level_gain += item.raw_node_gain;
      pending_nodes.push_back(item);
    }

    // Distribute level-wide CEGB penalty proportionally to positive node gains so every reported
    // split_gain stays non-negative, root matches leaf-wise (raw - level_pen), and level sum == adjusted gain.
    const double gain_scale =
        (level_pen > 0.0 && sum_raw_level_gain > 0.0)
            ? std::max(0.0, 1.0 - level_pen / sum_raw_level_gain)
            : 1.0;

    std::vector<int> next_level_leaves;
    next_level_leaves.reserve(static_cast<size_t>(num_level_leaves) * 2);
    std::vector<std::pair<int, int>> split_pairs;
    split_pairs.reserve(static_cast<size_t>(num_level_leaves));

    for (const auto& item : pending_nodes) {
      const float node_gain = static_cast<float>(item.raw_node_gain * gain_scale);
      int right_leaf = -1;
      if (!best.is_categorical) {
        right_leaf = tree->Split(
            item.left_leaf, best_f, best_real_f, best.threshold, threshold_double,
            item.lout, item.rout, item.lc, item.rc, item.lh, item.rh, node_gain, best_mt, best.default_left);
      } else {
        right_leaf = tree->SplitCategorical(
            item.left_leaf, best_f, best_real_f,
            cat_bitset_inner.data(), static_cast<int>(cat_bitset_inner.size()),
            cat_bitset_real.data(), static_cast<int>(cat_bitset_real.size()),
            item.lout, item.rout, item.lc, item.rc, item.lh, item.rh, node_gain, best_mt);
      }
      CHECK_EQ(right_leaf, item.next_leaf_id);

      leaf_sum_g[static_cast<size_t>(item.left_leaf)] = item.lg;
      leaf_sum_h[static_cast<size_t>(item.left_leaf)] = item.lh;
      leaf_min_h[static_cast<size_t>(item.left_leaf)] = item.lmin_h;
      leaf_cnt[static_cast<size_t>(item.left_leaf)] = item.lc;
      leaf_out[static_cast<size_t>(item.left_leaf)] = item.lout;
      leaf_gain[static_cast<size_t>(item.left_leaf)] = item.lgain_val;

      leaf_sum_g[static_cast<size_t>(right_leaf)] = item.rg;
      leaf_sum_h[static_cast<size_t>(right_leaf)] = item.rh;
      leaf_min_h[static_cast<size_t>(right_leaf)] = item.rmin_h;
      leaf_cnt[static_cast<size_t>(right_leaf)] = item.rc;
      leaf_out[static_cast<size_t>(right_leaf)] = item.rout;
      leaf_gain[static_cast<size_t>(right_leaf)] = item.rgain_val;

      next_level_leaves.push_back(item.left_leaf);
      next_level_leaves.push_back(right_leaf);
      split_pairs.emplace_back(item.left_leaf, right_leaf);
    }

    // Maintain histograms for next depth via subtraction trick.
    if (d + 1 < target_depth) {
      for (const auto& pr : split_pairs) {
        const int left_leaf = pr.first;
        const int right_leaf = pr.second;
        const data_size_t lc = leaf_cnt[static_cast<size_t>(left_leaf)];
        const data_size_t rc = leaf_cnt[static_cast<size_t>(right_leaf)];

        FeatureHistogram* parent_hist = nullptr;
        const bool parent_hit = hist_valid[static_cast<size_t>(left_leaf)] &&
                                histogram_pool_.Get(left_leaf, &parent_hist);

        if (lc == 0 && rc == 0) {
          hist_valid[static_cast<size_t>(left_leaf)] = 0;
          hist_valid[static_cast<size_t>(right_leaf)] = 0;
        } else if (lc == 0) {
          if (parent_hit) {
            histogram_pool_.Move(left_leaf, right_leaf);
            hist_valid[static_cast<size_t>(right_leaf)] = 1;
          } else {
            build_leaf_hist(right_leaf, all_used_bytree);
            hist_valid[static_cast<size_t>(right_leaf)] = 1;
          }
          hist_valid[static_cast<size_t>(left_leaf)] = 0;
        } else if (rc == 0) {
          if (!parent_hit) {
            build_leaf_hist(left_leaf, all_used_bytree);
          }
          hist_valid[static_cast<size_t>(left_leaf)] = 1;
          hist_valid[static_cast<size_t>(right_leaf)] = 0;
        } else if (parent_hit) {
          int smaller_leaf = (lc < rc) ? left_leaf : right_leaf;
          int larger_leaf = (lc < rc) ? right_leaf : left_leaf;
          if (smaller_leaf == left_leaf) {
            histogram_pool_.Move(left_leaf, right_leaf);
          }
          FeatureHistogram* larger_hist = nullptr;
          histogram_pool_.Get(larger_leaf, &larger_hist);
          FeatureHistogram* smaller_hist = build_leaf_hist(smaller_leaf, all_used_bytree);
          #pragma omp parallel for num_threads(num_threads) schedule(static)
          for (int f = 0; f < num_features_; ++f) {
            if (all_used_bytree[static_cast<size_t>(f)]) {
              larger_hist[f].Subtract(smaller_hist[f]);
            }
          }
          hist_valid[static_cast<size_t>(smaller_leaf)] = 1;
          hist_valid[static_cast<size_t>(larger_leaf)] = 1;
        } else {
          build_leaf_hist(left_leaf, all_used_bytree);
          build_leaf_hist(right_leaf, all_used_bytree);
          hist_valid[static_cast<size_t>(left_leaf)] = 1;
          hist_valid[static_cast<size_t>(right_leaf)] = 1;
        }
      }
    }

    level_leaves.swap(next_level_leaves);
  }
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

inline double CpuObLeafOutput(double sum_g, double sum_h, data_size_t cnt, double parent_out,
                              bool use_smoothing, const Config* cfg, double extra_l2 = 0.0) {
  if (cnt <= 0) return parent_out;
  const double l1 = cfg->lambda_l1;
  const double l2 = cfg->lambda_l2 + extra_l2;
  const double max_delta = cfg->max_delta_step;
  const double ps = use_smoothing ? cfg->path_smooth : 0.0;
  if (!(sum_h + l2 > kEpsilon)) {
    return (ps > kEpsilon) ? SplitGainMath::ApplyPathSmoothing(0.0, ps, cnt, parent_out) : 0.0;
  }
  if (ps > kEpsilon) {
    return SplitGainMath::CalculateLeafOutput<true, true, true>(
        sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_out);
  }
  return SplitGainMath::CalculateLeafOutput<true, true, false>(
      sum_g, sum_h, l1, l2, max_delta, 0.0, cnt, parent_out);
}

inline double CpuObLeafGain(double sum_g, double sum_h, data_size_t cnt, double parent_out,
                            bool use_smoothing, const Config* cfg, double extra_l2 = 0.0) {
  if (cnt <= 0) return 0.0;
  const double l1 = cfg->lambda_l1;
  const double l2 = cfg->lambda_l2 + extra_l2;
  const double max_delta = cfg->max_delta_step;
  const double ps = use_smoothing ? cfg->path_smooth : 0.0;
  if (!(sum_h + l2 > kEpsilon)) return 0.0;
  if (ps > kEpsilon) {
    return SplitGainMath::LeafGain<true, true, true>(
        sum_g, sum_h, l1, l2, max_delta, ps, cnt, parent_out);
  }
  if (max_delta > 0.0) {
    return SplitGainMath::LeafGain<true, true, false>(
        sum_g, sum_h, l1, l2, max_delta, 0.0, cnt, parent_out);
  }
  return SplitGainMath::LeafGain<true, false, false>(
      sum_g, sum_h, l1, l2, 0.0, 0.0, cnt, parent_out);
}

}  // namespace

void SerialTreeLearner::TrainSparseOblique(Tree* tree) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::TrainSparseOblique", global_timer);
  if (!train_data_->has_raw()) {
    Log::Fatal("split_axis=sparse_oblique needs a Dataset constructed with split_axis=sparse_oblique "
               "(it keeps the raw feature values that oblique projections are evaluated on).");
  }
  const uint64_t tree_counter = sparse_oblique_tree_counter_++;
  const int max_leaves = std::max(2, config_->num_leaves);
  const int max_depth = config_->max_depth > 0 ? config_->max_depth : max_leaves;
  const int eval_threads = std::max(1, share_state_->num_threads);

  const LeafSplits* root_splits = RootLeafSplits();
  const data_size_t root_cnt = data_partition_->leaf_count(0);
  const double root_g = root_splits->sum_gradients();
  const double root_h = root_splits->sum_hessians();
  // Root node is never path-smoothed (matches FeatureHistogram / SerialTreeLearner::GetParentOutput).
  const double root_out = CpuObLeafOutput(root_g, root_h, root_cnt, 0.0, /*use_smoothing=*/false, config_, quant_hessian_ridge_);
  const double root_gain = CpuObLeafGain(root_g, root_h, root_cnt, 0.0, /*use_smoothing=*/false, config_, quant_hessian_ridge_);
  tree->SetLeafOutput(0, root_out);

  if (num_features_ <= 0 || root_cnt < 2 * config_->min_data_in_leaf) {
    return;
  }

  // Resolve raw numerical feature columns and normalization statistics directly from Dataset::raw_data_
  // so projection evaluation, training partitions, and Tree::ObliqueDecision() inference agree exactly.
  struct NumColInfo {
    int inner_feature = -1;
    int real_feature = -1;
    double center = 0.0;
    double scale = 1.0;
    const double* raw_col_d = nullptr;
    const float* raw_col_f = nullptr;

    inline double ValueAt(data_size_t row) const {
      return (raw_col_d != nullptr) ? raw_col_d[row] : static_cast<double>(raw_col_f[row]);
    }
  };
  const std::vector<int8_t>& used_bytree = col_sampler_.is_feature_used_bytree();
  std::vector<NumColInfo> num_cols;
  for (int f = 0; f < num_features_; ++f) {
    const BinMapper* bm = train_data_->FeatureBinMapper(f);
    if (bm->bin_type() == BinType::CategoricalBin) {
      Log::Fatal("split_axis=sparse_oblique does not support categorical features.");
    }
    if (!used_bytree[static_cast<size_t>(f)]) continue;
    if (bm->bin_type() != BinType::NumericalBin || bm->num_bin() <= 1) continue;
    const double* raw_col_d = train_data_->raw_index_double(f);
    const float* raw_col_f = train_data_->raw_index(f);
    if (raw_col_d == nullptr && raw_col_f == nullptr) continue;

    double vmin = std::numeric_limits<double>::infinity();
    double vmax = -std::numeric_limits<double>::infinity();
    double mean = 0.0;
    double m2 = 0.0;
    data_size_t finite_cnt = 0;
    for (data_size_t r = 0; r < num_data_; ++r) {
      const double v = (raw_col_d != nullptr) ? raw_col_d[r] : static_cast<double>(raw_col_f[r]);
      if (std::isinf(v)) {
        Log::Fatal("split_axis=sparse_oblique does not support infinite feature values "
                   "(found +/-inf in feature %d). Replace infinities or use split_axis=axis_aligned.",
                   train_data_->RealFeatureIndex(f));
      }
      if (std::isnan(v)) continue;
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
      ++finite_cnt;
      const double delta = v - mean;
      mean += delta / static_cast<double>(finite_cnt);
      m2 += delta * (v - mean);
    }
    if (finite_cnt <= 1 || !(vmax > vmin)) continue;

    double center = 0.0;
    double scale = 1.0;
    if (config_->sparse_oblique_normalization == "min_max") {
      center = vmin;
      scale = std::max(vmax - vmin, 1e-300);
    } else if (config_->sparse_oblique_normalization == "standard_deviation") {
      const double var = std::max(0.0, m2 / static_cast<double>(finite_cnt));
      center = mean;
      scale = std::max(std::sqrt(var), 1e-300);
    }

    NumColInfo ci;
    ci.inner_feature = f;
    ci.real_feature = train_data_->RealFeatureIndex(f);
    ci.center = center;
    ci.scale = scale;
    ci.raw_col_d = raw_col_d;
    ci.raw_col_f = raw_col_f;
    num_cols.push_back(ci);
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
    double threshold = 0.0;
    std::vector<int> split_col_slots;
    std::vector<double> split_weights_eff;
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
  const bool mhld_only = (config_->sparse_oblique_weights == "mhld");
  const bool use_mhld = (config_->sparse_oblique_mhld || mhld_only);
  const int mhld_max_feats = std::max<int>(2, std::min<int>(ObliqueMHLD::kMaxMhldFeatures,
                                                            config_->sparse_oblique_mhld_max_features));
  const double mhld_reg = std::max<double>(1e-12, config_->sparse_oblique_mhld_reg);
  const bool split_exact_all = (config_->sparse_oblique_split_mode == "exact");
  const bool split_adaptive = (config_->sparse_oblique_split_mode == "adaptive");
  const data_size_t exact_threshold = static_cast<data_size_t>(
      std::max<int>(2, config_->sparse_oblique_exact_threshold));
  const double density = std::max(1.0, config_->sparse_oblique_projection_density_factor);

  auto eval_leaf = [&](int leaf_id) {
    CpuLeafState& ls = leaves[static_cast<size_t>(leaf_id)];
    ls.has_split = false;
    ls.split_gain = kMinScore;
    if (ls.depth >= max_depth || ls.count < 2 * config_->min_data_in_leaf) {
      return;
    }
    std::vector<int> active_slots;
    if (col_sampler_.node_sampling()) {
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

    const int max_ob_proj = std::max(1, config_->sparse_oblique_max_num_projections);
    const double raw_ob_proj = std::pow(static_cast<double>(P), config_->sparse_oblique_num_projections_exponent);
    const int n_ob_proj = mhld_only
                              ? 0
                              : ((!std::isfinite(raw_ob_proj) || raw_ob_proj >= static_cast<double>(max_ob_proj))
                                     ? max_ob_proj
                                     : std::max(1, static_cast<int>(std::ceil(raw_ob_proj))));
    const int n_axis_proj = std::min<int>(P, 64);

    struct ProjDef {
      std::vector<int> cols;
      std::vector<double> wts_eff;
      std::vector<double> wts_norm;
    };
    std::vector<ProjDef> projs;
    projs.reserve(static_cast<size_t>(n_axis_proj + n_ob_proj + 10));

    uint64_t rng = CpuObMix64(
        (static_cast<uint64_t>(config_->sparse_oblique_seed) << 32) ^
        (tree_counter * 0x9e3779b97f4a7c15ULL) ^
        (static_cast<uint64_t>(leaf_id) << 16) ^
        static_cast<uint64_t>(ls.depth));

    for (int a = 0; a < n_axis_proj; ++a) {
      const int idx = (n_axis_proj == P) ? a : static_cast<int>(CpuObMix64(++rng) % static_cast<uint64_t>(P));
      const int slot = active_slots[static_cast<size_t>(idx)];
      projs.push_back(ProjDef{{slot}, {1.0}, {1.0}});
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
      pd.wts_eff.reserve(static_cast<size_t>(k));
      pd.wts_norm.reserve(static_cast<size_t>(k));
      for (int j = 0; j < k; ++j) {
        const int swap_i = j + static_cast<int>(CpuObMix64(++rng) % static_cast<uint64_t>(P - j));
        std::swap(perm[static_cast<size_t>(j)], perm[static_cast<size_t>(swap_i)]);
        const int slot = perm[static_cast<size_t>(j)];
        pd.cols.push_back(slot);
        double w = 1.0;
        if (binary_weights) {
          w = ((CpuObMix64(++rng) & 1ULL) != 0ULL) ? 1.0 : -1.0;
        } else {
          const double mag = 0.05 + 0.95 * CpuObRandUniform(&rng);
          w = ((CpuObMix64(++rng) & 1ULL) != 0ULL) ? mag : -mag;
        }
        pd.wts_norm.push_back(w);
        pd.wts_eff.push_back(k == 1 ? 1.0 : (w / num_cols[static_cast<size_t>(slot)].scale));
      }
      projs.push_back(std::move(pd));
    }

    data_size_t cnt = 0;
    const data_size_t* idx_ptr = data_partition_->GetIndexOnLeaf(leaf_id, &cnt);

    // Supervised gradient-stratum Hellinger-weighted LDA (MHLD) + Fisher projections.
    if (use_mhld && P >= 1 && cnt >= 4) {
      const double inv_cnt = 1.0 / static_cast<double>(cnt);
      const double g_mean = ls.sum_g * inv_cnt;
      // 1. Two-pass exact mean & centered variance of clipped Newton pseudo-residuals.
      double sum_r = 0.0;
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t row = idx_ptr[i];
        sum_r += ObliqueMHLD::ClippedPseudoResidual(
            static_cast<double>(gradients_[row]),
            static_cast<double>(hessians_[row]));
      }
      const double r_mean = sum_r * inv_cnt;
      double sum_dr2 = 0.0;
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t row = idx_ptr[i];
        const double r = ObliqueMHLD::ClippedPseudoResidual(
            static_cast<double>(gradients_[row]),
            static_cast<double>(hessians_[row]));
        const double dr = r - r_mean;
        sum_dr2 += dr * dr;
      }
      const double r_std = std::sqrt(std::max<double>(0.0, sum_dr2 * inv_cnt));

      // 2. Two-pass centered per-feature node mean & univariate gradient-correlation screening
      //    (OpenMP-parallel over P active features; skips within-node constant features).
      std::vector<double> active_means(static_cast<size_t>(P), 0.0);
      std::vector<double> active_scores(static_cast<size_t>(P), -1.0);
      const int screen_threads = eval_threads;
      (void)screen_threads;
      #pragma omp parallel for num_threads(screen_threads) schedule(static) if (P >= 4 && cnt >= 64)
      for (int s = 0; s < P; ++s) {
        const int slot = active_slots[static_cast<size_t>(s)];
        const NumColInfo& ci = num_cols[static_cast<size_t>(slot)];
        double sx = 0.0;
        for (data_size_t i = 0; i < cnt; ++i) {
          const double v = ci.ValueAt(idx_ptr[i]);
          sx += std::isnan(v) ? 0.0 : ((v - ci.center) / ci.scale);
        }
        const double mx = sx * inv_cnt;
        active_means[static_cast<size_t>(s)] = mx;
        double sx2 = 0.0;
        double sxg = 0.0;
        for (data_size_t i = 0; i < cnt; ++i) {
          const data_size_t row = idx_ptr[i];
          const double v = ci.ValueAt(row);
          const double dx = (std::isnan(v) ? 0.0 : ((v - ci.center) / ci.scale)) - mx;
          sx2 += dx * dx;
          sxg += dx * (static_cast<double>(gradients_[row]) - g_mean);
        }
        const double vx = sx2 * inv_cnt;
        const double cov = sxg * inv_cnt;
        if (vx > 0.0 && std::isfinite(vx) && std::isfinite(cov)) {
          active_scores[static_cast<size_t>(s)] = std::fabs(cov) / std::sqrt(vx);
        }
      }

      std::vector<std::pair<double, int32_t>> feat_scores;
      feat_scores.reserve(static_cast<size_t>(P));
      for (int s = 0; s < P; ++s) {
        if (active_scores[static_cast<size_t>(s)] >= 0.0) {
          feat_scores.emplace_back(-active_scores[static_cast<size_t>(s)], s);
        }
      }

      if (!feat_scores.empty()) {
        std::vector<int> sel_active_idx;
        if (static_cast<int>(feat_scores.size()) <= mhld_max_feats) {
          sel_active_idx.reserve(feat_scores.size());
          for (const auto& kv : feat_scores) sel_active_idx.push_back(kv.second);
        } else {
          std::stable_sort(feat_scores.begin(), feat_scores.end(),
                           [&](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
                             if (a.first != b.first) return a.first < b.first;
                             return active_slots[static_cast<size_t>(a.second)] <
                                    active_slots[static_cast<size_t>(b.second)];
                           });
          sel_active_idx.reserve(static_cast<size_t>(mhld_max_feats));
          for (int k = 0; k < mhld_max_feats; ++k) sel_active_idx.push_back(feat_scores[static_cast<size_t>(k)].second);
          std::sort(sel_active_idx.begin(), sel_active_idx.end());
        }

        const int K = static_cast<int>(sel_active_idx.size());
        std::vector<int32_t> sel_slots(static_cast<size_t>(K));
        std::vector<double> sel_scales(static_cast<size_t>(K));
        std::vector<double> sel_means(static_cast<size_t>(K));
        for (int j = 0; j < K; ++j) {
          const int s = sel_active_idx[static_cast<size_t>(j)];
          const int32_t slot = active_slots[static_cast<size_t>(s)];
          sel_slots[static_cast<size_t>(j)] = slot;
          sel_scales[static_cast<size_t>(j)] = num_cols[static_cast<size_t>(slot)].scale;
          sel_means[static_cast<size_t>(j)] = active_means[static_cast<size_t>(s)];
        }

        // 3. Accumulate centered MHLD sufficient statistics (OpenMP-parallel for larger nodes,
        //    deterministically reduced in fixed thread order).
        const int n_acc_threads = (cnt >= 1024 && eval_threads > 1)
                                      ? std::min<int>(eval_threads, static_cast<int>(cnt / 512))
                                      : 1;
        struct ThreadMhldAcc {
          double strata_cnt[ObliqueMHLD::kNumMhldStrata] = {};
          double strata_dx[ObliqueMHLD::kNumMhldStrata * ObliqueMHLD::kMaxMhldFeatures] = {};
          double sum_dg_dx[ObliqueMHLD::kMaxMhldFeatures] = {};
          double sum_dx_dx[ObliqueMHLD::kMaxMhldFeatures * ObliqueMHLD::kMaxMhldFeatures] = {};
        };
        std::vector<ThreadMhldAcc> t_acc(static_cast<size_t>(n_acc_threads));

        #pragma omp parallel for num_threads(n_acc_threads) schedule(static, 1) if (n_acc_threads > 1)
        for (int t = 0; t < n_acc_threads; ++t) {
          const data_size_t beg = static_cast<data_size_t>((static_cast<int64_t>(cnt) * t) / n_acc_threads);
          const data_size_t end = static_cast<data_size_t>((static_cast<int64_t>(cnt) * (t + 1)) / n_acc_threads);
          ThreadMhldAcc& acc = t_acc[static_cast<size_t>(t)];
          double dx_buf[ObliqueMHLD::kMaxMhldFeatures];
          for (data_size_t i = beg; i < end; ++i) {
            const data_size_t row = idx_ptr[i];
            const double g = static_cast<double>(gradients_[row]);
            const double h = static_cast<double>(hessians_[row]);
            const double dg = g - g_mean;
            const int c = ObliqueMHLD::AssignMhldStratum(
                ObliqueMHLD::ClippedPseudoResidual(g, h), r_mean, r_std);
            acc.strata_cnt[c] += 1.0;
            double* sdx = acc.strata_dx + c * K;
            for (int j = 0; j < K; ++j) {
              const NumColInfo& ci = num_cols[static_cast<size_t>(sel_slots[static_cast<size_t>(j)])];
              const double v = ci.ValueAt(row);
              const double dx = (std::isnan(v) ? 0.0 : ((v - ci.center) / ci.scale)) - sel_means[static_cast<size_t>(j)];
              dx_buf[j] = dx;
              sdx[j] += dx;
              acc.sum_dg_dx[j] += dg * dx;
            }
            for (int j = 0; j < K; ++j) {
              const double dxj = dx_buf[j];
              for (int l = j; l < K; ++l) {
                acc.sum_dx_dx[j * K + l] += dxj * dx_buf[l];
              }
            }
          }
        }

        ObliqueMHLD::MhldNodeStats st;
        st.K = K;
        st.total_count = static_cast<double>(cnt);
        for (int t = 0; t < n_acc_threads; ++t) {
          const ThreadMhldAcc& acc = t_acc[static_cast<size_t>(t)];
          for (int c = 0; c < ObliqueMHLD::kNumMhldStrata; ++c) {
            st.strata_counts[c] += acc.strata_cnt[c];
            for (int j = 0; j < K; ++j) {
              st.strata_means_centered[c * K + j] += acc.strata_dx[c * K + j];
            }
          }
          for (int j = 0; j < K; ++j) {
            st.grad_cov[j] += acc.sum_dg_dx[j];
            for (int l = j; l < K; ++l) {
              st.cov_total[j * K + l] += acc.sum_dx_dx[j * K + l];
            }
          }
        }
        for (int c = 0; c < ObliqueMHLD::kNumMhldStrata; ++c) {
          if (st.strata_counts[c] > 0.0) {
            const double inv_sc = 1.0 / st.strata_counts[c];
            double* sm = st.strata_means_centered + c * K;
            for (int j = 0; j < K; ++j) sm[j] *= inv_sc;
          }
        }
        for (int j = 0; j < K; ++j) {
          st.grad_cov[j] = -(st.grad_cov[j] * inv_cnt);
          for (int l = j; l < K; ++l) {
            const double cov = st.cov_total[j * K + l] * inv_cnt;
            st.cov_total[j * K + l] = cov;
            st.cov_total[l * K + j] = cov;
          }
        }

        std::vector<ObliqueMHLD::MhldDirection> mhld_dirs;
        ObliqueMHLD::SolveMhldProjections(st, sel_slots, sel_scales, mhld_reg, &mhld_dirs);
        for (auto& md : mhld_dirs) {
          ProjDef pd;
          pd.cols.assign(md.col_slots.begin(), md.col_slots.end());
          pd.wts_norm = std::move(md.weights_norm);
          pd.wts_eff = std::move(md.weights_eff);
          projs.push_back(std::move(pd));
        }
      }
    }

    const int n_total = static_cast<int>(projs.size());
    std::vector<double> best_gains(static_cast<size_t>(n_total), kMinScore);
    std::vector<double> best_thrs(static_cast<size_t>(n_total), 0.0);
    const bool use_exact_node = split_exact_all || (split_adaptive && cnt <= exact_threshold);

    const int omp_threads = eval_threads;
    (void)omp_threads;
    #pragma omp parallel for num_threads(omp_threads) schedule(dynamic, 1)
    for (int p = 0; p < n_total; ++p) {
      const ProjDef& pd = projs[static_cast<size_t>(p)];
      const size_t k = pd.cols.size();
      if (use_exact_node) {
        struct ZEntry {
          double z;
          double g;
          double h;
        };
        std::vector<ZEntry> entries(static_cast<size_t>(cnt));
        bool all_finite = true;
        for (data_size_t i = 0; i < cnt; ++i) {
          const data_size_t row = idx_ptr[i];
          double z = 0.0;
          for (size_t j = 0; j < k; ++j) {
            const NumColInfo& ci = num_cols[static_cast<size_t>(pd.cols[j])];
            double v = ci.ValueAt(row);
            if (std::isnan(v)) v = ci.center;
            z += pd.wts_eff[j] * v;
          }
          if (!std::isfinite(z)) {
            all_finite = false;
            break;
          }
          entries[static_cast<size_t>(i)] = {
              z, static_cast<double>(gradients_[row]), static_cast<double>(hessians_[row])};
        }
        if (!all_finite) continue;
        std::sort(entries.begin(), entries.end(),
                  [](const ZEntry& a, const ZEntry& b) { return a.z < b.z; });
        double lg = 0.0, lh = 0.0;
        double bg = kMinScore;
        double bthr = 0.0;
        for (data_size_t i = 0; i + 1 < cnt; ++i) {
          lg += entries[static_cast<size_t>(i)].g;
          lh += entries[static_cast<size_t>(i)].h;
          const double zi = entries[static_cast<size_t>(i)].z;
          const double znext = entries[static_cast<size_t>(i + 1)].z;
          if (zi == znext) continue;
          const data_size_t lc = i + 1;
          const data_size_t rc = cnt - lc;
          const double rh = ls.sum_h - lh;
          if (lc < config_->min_data_in_leaf || rc < config_->min_data_in_leaf ||
              lh < config_->min_sum_hessian_in_leaf || rh < config_->min_sum_hessian_in_leaf) {
            continue;
          }
          const double rg = ls.sum_g - lg;
          const double delta =
              CpuObLeafGain(lg, lh, lc, ls.output, /*use_smoothing=*/true, config_, quant_hessian_ridge_) +
              CpuObLeafGain(rg, rh, rc, ls.output, /*use_smoothing=*/true, config_, quant_hessian_ridge_) -
              ls.gain;
          if (delta > config_->min_gain_to_split && delta > bg) {
            bg = delta;
            double thr = 0.5 * zi + 0.5 * znext;
            if (!std::isfinite(thr) || !(thr >= zi && thr < znext)) thr = zi;
            bthr = thr;
          }
        }
        if (bg > kMinScore) {
          best_gains[static_cast<size_t>(p)] = bg;
          best_thrs[static_cast<size_t>(p)] = bthr;
        }
        continue;
      }

      constexpr int kHistBinsLocal = 128;
      std::vector<double> zvals(static_cast<size_t>(cnt));
      double z_min = std::numeric_limits<double>::infinity();
      double z_max = -std::numeric_limits<double>::infinity();
      bool all_finite = true;
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t row = idx_ptr[i];
        double z = 0.0;
        for (size_t j = 0; j < k; ++j) {
          const NumColInfo& ci = num_cols[static_cast<size_t>(pd.cols[j])];
          double v = ci.ValueAt(row);
          if (std::isnan(v)) v = ci.center;
          z += pd.wts_eff[j] * v;
        }
        zvals[static_cast<size_t>(i)] = z;
        if (!std::isfinite(z)) {
          all_finite = false;
          break;
        }
        if (z < z_min) z_min = z;
        if (z > z_max) z_max = z;
      }
      if (!all_finite) continue;
      const double span = z_max - z_min;
      if (!std::isfinite(span) || !(span > 0.0)) continue;
      const double inv_span = static_cast<double>(kHistBinsLocal - 1) / span;
      if (!std::isfinite(inv_span)) continue;
      double hg[kHistBinsLocal] = {};
      double hh[kHistBinsLocal] = {};
      data_size_t hc[kHistBinsLocal] = {};
      double bin_max[kHistBinsLocal];
      double bin_min[kHistBinsLocal];
      for (int b = 0; b < kHistBinsLocal; ++b) {
        bin_max[b] = -std::numeric_limits<double>::infinity();
        bin_min[b] = std::numeric_limits<double>::infinity();
      }
      for (data_size_t i = 0; i < cnt; ++i) {
        const double z = zvals[static_cast<size_t>(i)];
        int b = static_cast<int>((z - z_min) * inv_span);
        if (b < 0) b = 0;
        if (b >= kHistBinsLocal) b = kHistBinsLocal - 1;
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
      for (int b = 0; b < kHistBinsLocal - 1; ++b) {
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
            CpuObLeafGain(lg, lh, lc, ls.output, /*use_smoothing=*/true, config_, quant_hessian_ridge_) +
            CpuObLeafGain(rg, rh, rc, ls.output, /*use_smoothing=*/true, config_, quant_hessian_ridge_) -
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
        for (int b = bb + 1; b < kHistBinsLocal; ++b) {
          if (hc[b] > 0 && bin_min[b] < right_min) {
            right_min = bin_min[b];
          }
        }
        double thr = 0.5 * left_max + 0.5 * right_min;
        if (!std::isfinite(thr) || !(thr >= left_max && thr < right_min)) {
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
      ls.threshold = best_thrs[static_cast<size_t>(win_p)];
      ls.split_col_slots = projs[static_cast<size_t>(win_p)].cols;
      ls.split_weights_eff = projs[static_cast<size_t>(win_p)].wts_eff;
      ls.split_weights_norm = projs[static_cast<size_t>(win_p)].wts_norm;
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
        const NumColInfo& ci = num_cols[static_cast<size_t>(cur.split_col_slots[t])];
        double v = ci.ValueAt(row);
        if (std::isnan(v)) v = ci.center;
        z += cur.split_weights_eff[t] * v;
      }
      if (z <= cur.threshold) {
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
    int primary_slot = cur.split_col_slots[0];
    double max_abs_w = -1.0;
    for (size_t t = 0; t < n_terms; ++t) {
      const NumColInfo& ci = num_cols[static_cast<size_t>(cur.split_col_slots[t])];
      const double w_norm = cur.split_weights_norm[t];
      ob_real_feats[t] = ci.real_feature;
      ob_eff_weights[t] = cur.split_weights_eff[t];
      ob_imputes[t] = ci.center;
      if (std::fabs(w_norm) > max_abs_w) {
        max_abs_w = std::fabs(w_norm);
        primary_slot = cur.split_col_slots[t];
      }
    }

    const double lout = CpuObLeafOutput(lg, lh, lc, cur.output, /*use_smoothing=*/true, config_, quant_hessian_ridge_);
    const double rout = CpuObLeafOutput(rg, rh, rc, cur.output, /*use_smoothing=*/true, config_, quant_hessian_ridge_);
    const double lgain = CpuObLeafGain(lg, lh, lc, cur.output, /*use_smoothing=*/true, config_, quant_hessian_ridge_);
    const double rgain = CpuObLeafGain(rg, rh, rc, cur.output, /*use_smoothing=*/true, config_, quant_hessian_ridge_);
    const float node_gain = static_cast<float>(std::max(0.0, lgain + rgain - cur.gain));

    const int right_leaf = tree->SplitOblique(
        best_leaf, num_cols[static_cast<size_t>(primary_slot)].inner_feature,
        num_cols[static_cast<size_t>(primary_slot)].real_feature,
        ob_real_feats, ob_eff_weights, ob_imputes, cur.threshold,
        lout, rout, lc, rc, lh, rh, node_gain);
    CHECK_EQ(right_leaf, next_leaf_id);
    col_sampler_.SplitNode(best_leaf, right_leaf);

    leaves[static_cast<size_t>(best_leaf)] = CpuLeafState{
        cur.depth + 1, lg, lh, lc, lout, lgain, false, kMinScore, 0.0, {}, {}, {}};
    leaves.push_back(CpuLeafState{
        cur.depth + 1, rg, rh, rc, rout, rgain, false, kMinScore, 0.0, {}, {}, {}});

    if (static_cast<int>(leaves.size()) < max_leaves) {
      eval_leaf(best_leaf);
      eval_leaf(right_leaf);
    }
  }
}

void SerialTreeLearner::TrainEraSplit(Tree* tree, const EraGradientPlanes* planes) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::TrainEraSplit", global_timer);
  // a feature view without eras uses those of the training data
  const Metadata& meta = (train_data_->metadata().eras() == nullptr) ? LabelMetadata() : train_data_->metadata();
  if (meta.eras() == nullptr || meta.num_eras() <= 0) {
    Log::Fatal("era_split_mode=%s requires per-row era metadata (pass Dataset(..., era=...)).",
               config_->era_split_mode.c_str());
  }
  const int num_eras = meta.num_eras();
  const int num_buckets = ResolveEraNumBuckets(num_eras, config_->era_split_buckets);
  const int req_min_eras = config_->era_split_min_eras;
  const EraSplitMode mode = ParseEraSplitMode(config_->era_split_mode.c_str());
  CHECK(mode != EraSplitMode::kNone);

  const data_size_t* raw_eras = meta.eras();
  std::vector<uint16_t> era_bucket(static_cast<size_t>(num_data_), 0u);
  for (data_size_t r = 0; r < num_data_; ++r) {
    era_bucket[static_cast<size_t>(r)] =
        static_cast<uint16_t>(EraToBucket(raw_eras[r], num_eras, num_buckets));
  }

  const auto& bytree_mask = col_sampler_.is_feature_used_bytree();
  std::vector<int> active_feats;
  active_feats.reserve(static_cast<size_t>(num_features_));
  for (int f = 0; f < num_features_; ++f) {
    const BinMapper* bm = train_data_->FeatureBinMapper(f);
    if (bm == nullptr) continue;
    if (bm->bin_type() == BinType::CategoricalBin) {
      Log::Fatal("era_split_mode=%s currently supports numerical features only; "
                 "encode categorical features numerically first.",
                 config_->era_split_mode.c_str());
    }
    if (f < static_cast<int>(bytree_mask.size()) && bytree_mask[static_cast<size_t>(f)] == 0) {
      continue;
    }
    if (bm->num_bin() < 2) continue;
    active_feats.push_back(f);
  }

  const int max_leaves = std::max(1, config_->num_leaves);
  const int max_depth = config_->max_depth;
  const double l1 = config_->lambda_l1;
  const double l2 = config_->lambda_l2 + quant_hessian_ridge_;
  const double max_delta = config_->max_delta_step;
  const double ps = config_->path_smooth;
  const double min_sum_hess = config_->min_sum_hessian_in_leaf;
  const data_size_t min_data_in_leaf = config_->min_data_in_leaf;
  const double min_gain = config_->min_gain_to_split;

  const bool has_monotone = !config_->monotone_constraints.empty();
  struct CpuEraLeaf {
    int depth = 0;
    double sum_g = 0.0;
    double sum_h = 0.0;
    data_size_t count = 0;
    double output = 0.0;
    double constraint_min = -std::numeric_limits<double>::infinity();
    double constraint_max = std::numeric_limits<double>::infinity();
    bool evaluated = false;
    EraSplitCandidate best;
  };

  data_size_t root_cnt = 0;
  const data_size_t* root_idx = data_partition_->GetIndexOnLeaf(0, &root_cnt);
  double root_g = 0.0;
  double root_h = 0.0;
  for (data_size_t i = 0; i < root_cnt; ++i) {
    const data_size_t row = root_idx[i];
    root_g += static_cast<double>(planes != nullptr ? planes->gradients[row] : gradients_[row]);
    root_h += static_cast<double>(planes != nullptr ? planes->hessians[row] : hessians_[row]);
  }
  // Root node is exempt from path smoothing (matches standard LightGBM/Falcata).
  const double root_out = EraLeafOutput(root_g, root_h, root_cnt, 0.0, l1, l2, max_delta, 0.0);
  if (planes == nullptr) {  // the leaves of a vector tree are fitted after its splits
    tree->SetLeafOutput(0, root_out);
  }

  std::vector<CpuEraLeaf> leaves;
  leaves.reserve(static_cast<size_t>(max_leaves));
  leaves.push_back(CpuEraLeaf{0, root_g, root_h, root_cnt, root_out,
                              -std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::infinity(),
                              false, EraSplitCandidate{}});

  if (active_feats.empty() || root_cnt < 2 * min_data_in_leaf || max_leaves <= 1 ||
      num_buckets < req_min_eras) {
    return;
  }

  auto eval_leaf = [&](int leaf_idx) {
    CpuEraLeaf& lf = leaves[static_cast<size_t>(leaf_idx)];
    lf.evaluated = true;
    lf.best = EraSplitCandidate{};
    if (lf.count < 2 * min_data_in_leaf) return;
    if (max_depth > 0 && lf.depth >= max_depth) return;

    data_size_t cnt = 0;
    const data_size_t* rows = data_partition_->GetIndexOnLeaf(leaf_idx, &cnt);
    if (cnt < 2 * min_data_in_leaf) return;

    std::vector<int> eval_feats;
    if (col_sampler_.node_sampling()) {
      const auto bynode = col_sampler_.GetByNode(tree, leaf_idx);
      for (int f : active_feats) {
        if (f < static_cast<int>(bynode.size()) && bynode[static_cast<size_t>(f)] != 0) {
          eval_feats.push_back(f);
        }
      }
    } else {
      eval_feats = active_feats;
    }
    const int num_eval = static_cast<int>(eval_feats.size());
    if (num_eval <= 0) return;

    std::vector<EraSplitCandidate> feat_cands(static_cast<size_t>(num_eval));
    const double node_g = lf.sum_g;
    const double node_h = lf.sum_h;
    const data_size_t node_c = cnt;
    const double parent_out = lf.output;
    const double leaf_cmin = lf.constraint_min;
    const double leaf_cmax = lf.constraint_max;
    const double node_gain = (node_c > 0) ? EraLeafGainGivenOutput(node_g, node_h, l1, l2, parent_out) : 0.0;
    const int omp_threads = std::max(1, share_state_->num_threads);

#pragma omp parallel for num_threads(omp_threads) schedule(dynamic, 1)
    for (int fi = 0; fi < num_eval; ++fi) {
      const int f = eval_feats[static_cast<size_t>(fi)];
      const BinMapper* bm = train_data_->FeatureBinMapper(f);
      const int B = bm->num_bin();
      const MissingType mt = bm->missing_type();
      const int skip_bin = (mt == MissingType::None)
                               ? -1
                               : ((mt == MissingType::NaN) ? (B - 1) : static_cast<int>(bm->GetDefaultBin()));
      if (planes != nullptr) {
        std::unique_ptr<BinIterator> bins(train_data_->FeatureIterator(f));
        bins->Reset(0);
        feat_cands[static_cast<size_t>(fi)] = FindEraVectorSplit(
            config_, mode, bm, bins.get(), f, rows, cnt, era_bucket, num_buckets, *planes, l2);
        continue;
      }
      const int num_sweeps = (mt == MissingType::None) ? 1 : 2;
      // Evaluate up to B - 2 for all missing types (including NaN-only splits on default_left == 0).
      const int last_bin = B - 2;
      if (last_bin < 0) continue;

      const int real_f = train_data_->RealFeatureIndex(f);
      int8_t mono = 0;
      if (real_f >= 0 && real_f < static_cast<int>(config_->monotone_constraints.size())) {
        mono = config_->monotone_constraints[static_cast<size_t>(real_f)];
      }

      const size_t cells = static_cast<size_t>(B) * static_cast<size_t>(num_buckets);
      std::vector<double> hg(cells, 0.0);
      std::vector<double> hh(cells, 0.0);
      std::vector<data_size_t> hc(cells, 0);

      std::unique_ptr<BinIterator> iter(train_data_->FeatureIterator(f));
      iter->Reset(0);
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t row = rows[i];
        const uint32_t bin = iter->Get(row);
        const int era = static_cast<int>(era_bucket[static_cast<size_t>(row)]);
        const size_t cell = static_cast<size_t>(bin) * static_cast<size_t>(num_buckets) + static_cast<size_t>(era);
        hg[cell] += static_cast<double>(gradients_[row]);
        hh[cell] += static_cast<double>(hessians_[row]);
        hc[cell] += 1;
      }

      std::vector<double> tot_g(static_cast<size_t>(num_buckets), 0.0);
      std::vector<double> tot_h(static_cast<size_t>(num_buckets), 0.0);
      std::vector<data_size_t> tot_c(static_cast<size_t>(num_buckets), 0);
      for (int b = 0; b < B; ++b) {
        const size_t base = static_cast<size_t>(b) * static_cast<size_t>(num_buckets);
        for (int e = 0; e < num_buckets; ++e) {
          tot_g[static_cast<size_t>(e)] += hg[base + static_cast<size_t>(e)];
          tot_h[static_cast<size_t>(e)] += hh[base + static_cast<size_t>(e)];
          tot_c[static_cast<size_t>(e)] += hc[base + static_cast<size_t>(e)];
        }
      }
      std::vector<double> era_parent_gain(static_cast<size_t>(num_buckets), 0.0);
      for (int e = 0; e < num_buckets; ++e) {
        era_parent_gain[static_cast<size_t>(e)] = EraLeafGain(
            tot_g[static_cast<size_t>(e)], tot_h[static_cast<size_t>(e)], tot_c[static_cast<size_t>(e)],
            parent_out, l1, l2, max_delta, ps);
      }

      std::vector<double> lg(static_cast<size_t>(num_buckets), 0.0);
      std::vector<double> lh(static_cast<size_t>(num_buckets), 0.0);
      std::vector<data_size_t> lc(static_cast<size_t>(num_buckets), 0);
      std::vector<double> egain_norm(static_cast<size_t>(num_buckets), 0.0);
      std::vector<uint8_t> era_act(static_cast<size_t>(num_buckets), 0u);
      EraSplitCandidate best;

      for (int sweep = 0; sweep < num_sweeps; ++sweep) {
        const int8_t default_left = (sweep == 0) ? 1 : 0;
        std::fill(lg.begin(), lg.end(), 0.0);
        std::fill(lh.begin(), lh.end(), 0.0);
        std::fill(lc.begin(), lc.end(), 0);
        if (default_left != 0 && skip_bin >= 0 && skip_bin < B) {
          const size_t base = static_cast<size_t>(skip_bin) * static_cast<size_t>(num_buckets);
          for (int e = 0; e < num_buckets; ++e) {
            lg[static_cast<size_t>(e)] = hg[base + static_cast<size_t>(e)];
            lh[static_cast<size_t>(e)] = hh[base + static_cast<size_t>(e)];
            lc[static_cast<size_t>(e)] = hc[base + static_cast<size_t>(e)];
          }
        }

        for (int b = 0; b <= last_bin; ++b) {
          if (b != skip_bin) {
            const size_t base = static_cast<size_t>(b) * static_cast<size_t>(num_buckets);
            for (int e = 0; e < num_buckets; ++e) {
              lg[static_cast<size_t>(e)] += hg[base + static_cast<size_t>(e)];
              lh[static_cast<size_t>(e)] += hh[base + static_cast<size_t>(e)];
              lc[static_cast<size_t>(e)] += hc[base + static_cast<size_t>(e)];
            }
          }
          double pool_lg = 0.0;
          double pool_lh = 0.0;
          data_size_t pool_lc = 0;
          for (int e = 0; e < num_buckets; ++e) {
            pool_lg += lg[static_cast<size_t>(e)];
            pool_lh += lh[static_cast<size_t>(e)];
            pool_lc += lc[static_cast<size_t>(e)];
          }
          const double pool_rg = node_g - pool_lg;
          const double pool_rh = node_h - pool_lh;
          const data_size_t pool_rc = node_c - pool_lc;
          if (pool_lc < min_data_in_leaf || pool_rc < min_data_in_leaf ||
              pool_lh < min_sum_hess || pool_rh < min_sum_hess) {
            continue;
          }
          double lout = EraLeafOutput(pool_lg, pool_lh, pool_lc, parent_out, l1, l2, max_delta, ps);
          double rout = EraLeafOutput(pool_rg, pool_rh, pool_rc, parent_out, l1, l2, max_delta, ps);
          if (has_monotone) {
            lout = std::min(std::max(lout, leaf_cmin), leaf_cmax);
            rout = std::min(std::max(rout, leaf_cmin), leaf_cmax);
          }
          if ((mono > 0 && lout > rout) || (mono < 0 && lout < rout)) {
            continue;
          }
          const double lgain = has_monotone
                                   ? EraLeafGainGivenOutput(pool_lg, pool_lh, l1, l2, lout)
                                   : EraLeafGain(pool_lg, pool_lh, pool_lc, parent_out, l1, l2, max_delta, ps);
          const double rgain = has_monotone
                                   ? EraLeafGainGivenOutput(pool_rg, pool_rh, l1, l2, rout)
                                   : EraLeafGain(pool_rg, pool_rh, pool_rc, parent_out, l1, l2, max_delta, ps);
          const double pool_gain = lgain + rgain - node_gain;
          if (!(pool_gain > min_gain) || !(pool_gain > 0.0)) {
            continue;
          }

          int act_cnt = 0;
          double sum_gnorm = 0.0;
          int sum_dir = 0;
          for (int e = 0; e < num_buckets; ++e) {
            const size_t eu = static_cast<size_t>(e);
            const double erg = tot_g[eu] - lg[eu];
            const double erh = tot_h[eu] - lh[eu];
            const data_size_t erc = tot_c[eu] - lc[eu];
            if (lc[eu] > 0 && erc > 0 &&
                (lh[eu] > static_cast<double>(kEpsilon)) &&
                (erh > static_cast<double>(kEpsilon))) {
              era_act[eu] = 1u;
              const double elout = EraLeafOutput(lg[eu], lh[eu], lc[eu], parent_out, l1, l2, max_delta, ps);
              const double erout = EraLeafOutput(erg, erh, erc, parent_out, l1, l2, max_delta, ps);
              const double elgain = EraLeafGain(lg[eu], lh[eu], lc[eu], parent_out, l1, l2, max_delta, ps);
              const double ergain = EraLeafGain(erg, erh, erc, parent_out, l1, l2, max_delta, ps);
              const double egain = std::max(0.0, elgain + ergain - era_parent_gain[eu]);
              const double gn = egain / std::max(tot_h[eu], static_cast<double>(kEpsilon));
              egain_norm[eu] = gn;
              sum_gnorm += gn;
              const double e_dir_tol = 1e-12 * std::max(std::fabs(elout), std::fabs(erout));
              if (elout > erout + e_dir_tol) {
                sum_dir += 1;
              } else if (elout < erout - e_dir_tol) {
                sum_dir -= 1;
              }
              ++act_cnt;
            } else {
              era_act[eu] = 0u;
              egain_norm[eu] = 0.0;
            }
          }
          if (act_cnt < req_min_eras) {
            continue;
          }

          const double pool_dir_tol = 1e-12 * std::max(std::fabs(lout), std::fabs(rout));
          const int pool_dir = (lout > rout + pool_dir_tol) ? 1 : ((lout < rout - pool_dir_tol) ? -1 : 0);
          const double agreement = (pool_dir * sum_dir > 0)
                                       ? std::fabs(static_cast<double>(sum_dir)) / static_cast<double>(act_cnt)
                                       : 0.0;
          double primary_score = -std::numeric_limits<double>::infinity();
          double secondary_score = -std::numeric_limits<double>::infinity();
          if (EraSplitScores(mode, config_->era_split_beta, config_->era_split_directional_power, egain_norm, era_act,
                             act_cnt, sum_gnorm, node_h, pool_gain, agreement, &primary_score, &secondary_score)) {
            EraSplitCandidate cand;
            cand.primary_score = primary_score;
            cand.secondary_score = secondary_score;
            cand.pooled_gain = pool_gain - min_gain;
            cand.left_g = pool_lg;
            cand.left_h = pool_lh;
            cand.right_g = pool_rg;
            cand.right_h = pool_rh;
            cand.left_out = lout;
            cand.right_out = rout;
            cand.left_count = pool_lc;
            cand.right_count = pool_rc;
            cand.inner_feature = f;
            cand.threshold_bin = static_cast<uint32_t>(b);
            cand.default_left = default_left;
            cand.valid = 1;
            if (EraSplitIsBetter(cand, best)) {
              best = cand;
            }
          }
        }
      }
      feat_cands[static_cast<size_t>(fi)] = best;
    }

    EraSplitCandidate best;
    for (int fi = 0; fi < num_eval; ++fi) {
      if (EraSplitIsBetter(feat_cands[static_cast<size_t>(fi)], best)) {
        best = feat_cands[static_cast<size_t>(fi)];
      }
    }
    lf.best = best;
  };

  eval_leaf(0);

  for (int split_step = 0; split_step < max_leaves - 1; ++split_step) {
    int best_leaf = -1;
    EraSplitCandidate best_cand;
    for (int l = 0; l < static_cast<int>(leaves.size()); ++l) {
      if (!leaves[static_cast<size_t>(l)].evaluated) continue;
      if (EraSplitIsBetter(leaves[static_cast<size_t>(l)].best, best_cand)) {
        best_cand = leaves[static_cast<size_t>(l)].best;
        best_leaf = l;
      }
    }
    if (best_leaf < 0 || !best_cand.valid) {
      break;
    }

    const CpuEraLeaf cur = leaves[static_cast<size_t>(best_leaf)];
    const int inner_f = best_cand.inner_feature;
    const int real_f = train_data_->RealFeatureIndex(inner_f);
    const double real_thresh = train_data_->RealThreshold(inner_f, best_cand.threshold_bin);
    const MissingType mt = train_data_->FeatureBinMapper(inner_f)->missing_type();
    // the tree keeps the rows of each child; a candidate of a vector leaf counts only its rows with a label
    const int new_leaf = tree->num_leaves();
    const uint32_t thresh_bin = best_cand.threshold_bin;
    data_partition_->Split(best_leaf, train_data_, inner_f, &thresh_bin, 1,
                           best_cand.default_left != 0, new_leaf);
    const data_size_t lc = data_partition_->leaf_count(best_leaf);
    const data_size_t rc = data_partition_->leaf_count(new_leaf);
    const int right_leaf = tree->Split(
        best_leaf, inner_f, real_f, best_cand.threshold_bin, real_thresh,
        best_cand.left_out, best_cand.right_out, lc, rc,
        best_cand.left_h, best_cand.right_h,
        static_cast<float>(best_cand.pooled_gain), mt, best_cand.default_left != 0);
    CHECK_EQ(right_leaf, new_leaf);
    col_sampler_.SplitNode(best_leaf, right_leaf);

    int8_t win_mono = 0;
    if (real_f >= 0 && real_f < static_cast<int>(config_->monotone_constraints.size())) {
      win_mono = config_->monotone_constraints[static_cast<size_t>(real_f)];
    }
    if (has_monotone && constraints_ != nullptr) {
      SplitInfo dummy_si;
      constraints_->Update(true, best_leaf, right_leaf, win_mono,
                           best_cand.right_out, best_cand.left_out, inner_f,
                           dummy_si, best_split_per_leaf_);
    }
    double left_cmin = cur.constraint_min;
    double left_cmax = cur.constraint_max;
    double right_cmin = cur.constraint_min;
    double right_cmax = cur.constraint_max;
    if (win_mono > 0) {
      const double mid = 0.5 * (best_cand.left_out + best_cand.right_out);
      left_cmax = std::min(left_cmax, mid);
      right_cmin = std::max(right_cmin, mid);
    } else if (win_mono < 0) {
      const double mid = 0.5 * (best_cand.left_out + best_cand.right_out);
      left_cmin = std::max(left_cmin, mid);
      right_cmax = std::min(right_cmax, mid);
    }

    leaves[static_cast<size_t>(best_leaf)] = CpuEraLeaf{
        cur.depth + 1, best_cand.left_g, best_cand.left_h, lc, best_cand.left_out,
        left_cmin, left_cmax, false, EraSplitCandidate{}};
    leaves.push_back(CpuEraLeaf{
        cur.depth + 1, best_cand.right_g, best_cand.right_h, rc, best_cand.right_out,
        right_cmin, right_cmax, false, EraSplitCandidate{}});

    if (static_cast<int>(leaves.size()) < max_leaves) {
      eval_leaf(best_leaf);
      eval_leaf(right_leaf);
    }
  }
}

void SerialTreeLearner::RenewTreeOutputVector(Tree* tree, const ObjectiveFunction* obj,
                                              const double* train_score) const {
  if (tree->is_linear()) {
    CheckObjectiveFitsLinearTrees(obj);
  }
  if (obj == nullptr || !obj->IsRenewTreeOutput() || tree->leaf_value_dim() <= 1) {
    return;
  }
  const int dim = tree->leaf_value_dim();
  const int num_leaves = tree->num_leaves();
  CHECK_LE(num_leaves, data_partition_->num_leaves());
  const size_t stride = static_cast<size_t>(num_data_);
  const int total_jobs = num_leaves * dim;
  std::vector<double> renewed(static_cast<size_t>(total_jobs), 0.0);
  const int num_threads = OMP_NUM_THREADS();
  std::vector<data_size_t> leaf_counts(static_cast<size_t>(num_leaves), 0);
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    leaf_counts[static_cast<size_t>(leaf)] = data_partition_->leaf_count(leaf);
  }
#pragma omp parallel for num_threads(num_threads) schedule(static) if (total_jobs >= 4 && num_data_ >= 256)
  for (int job = 0; job < total_jobs; ++job) {
    const int leaf = job / dim;
    const int t = job % dim;
    data_size_t cnt = 0;
    const data_size_t* idx = data_partition_->GetIndexOnLeaf(leaf, &cnt);
    if (cnt <= 0) {
      renewed[static_cast<size_t>(job)] = tree->LeafOutput(leaf, t);
      continue;
    }
    const double* score_ptr = train_score + static_cast<size_t>(t) * stride;
    auto residual_getter = [score_ptr](const label_t* label, int row) {
      return static_cast<double>(label[row]) - score_ptr[row];
    };
    renewed[static_cast<size_t>(job)] = obj->RenewTreeOutputForClass(
        t, tree->LeafOutput(leaf, t), residual_getter, idx, nullptr, cnt);
  }
  // Empty leaves (e.g., symmetric oblivious splits) inherit the renewed output of their nearest populated ancestor
  // instead of keeping their un-renewed Newton search output.
  const vector_leaf_cpu::EmptyLeafAncestors empty_ancestors =
      vector_leaf_cpu::FindEmptyLeafAncestors(tree, leaf_counts.data());
  if (!empty_ancestors.empty()) {
    const size_t num_ancestors = empty_ancestors.ancestor_leaves.size();
    std::vector<double> ancestor_renewed(num_ancestors * static_cast<size_t>(dim), 0.0);
    std::vector<data_size_t> ancestor_rows;
    for (size_t a = 0; a < num_ancestors; ++a) {
      const auto& desc_leaves = empty_ancestors.ancestor_leaves[a];
      if (desc_leaves.size() == 1) {
        const int src = desc_leaves[0];
        for (int t = 0; t < dim; ++t) {
          ancestor_renewed[a * static_cast<size_t>(dim) + static_cast<size_t>(t)] =
              renewed[static_cast<size_t>(src) * static_cast<size_t>(dim) + static_cast<size_t>(t)];
        }
        continue;
      }
      ancestor_rows.clear();
      for (const int dl : desc_leaves) {
        data_size_t cnt = 0;
        const data_size_t* idx = data_partition_->GetIndexOnLeaf(dl, &cnt);
        ancestor_rows.insert(ancestor_rows.end(), idx, idx + cnt);
      }
      std::sort(ancestor_rows.begin(), ancestor_rows.end());
      const data_size_t ancestor_cnt = static_cast<data_size_t>(ancestor_rows.size());
#pragma omp parallel for num_threads(num_threads) schedule(static) if (dim >= 4 && ancestor_cnt >= 256)
      for (int t = 0; t < dim; ++t) {
        const double* score_ptr = train_score + static_cast<size_t>(t) * stride;
        auto residual_getter = [score_ptr](const label_t* label, int row) {
          return static_cast<double>(label[row]) - score_ptr[row];
        };
        ancestor_renewed[a * static_cast<size_t>(dim) + static_cast<size_t>(t)] = obj->RenewTreeOutputForClass(
            t, 0.0, residual_getter, ancestor_rows.data(), nullptr, ancestor_cnt);
      }
    }
    for (int leaf = 0; leaf < num_leaves; ++leaf) {
      const int slot = empty_ancestors.leaf_slot[static_cast<size_t>(leaf)];
      if (slot >= 0) {
        for (int t = 0; t < dim; ++t) {
          renewed[static_cast<size_t>(leaf) * static_cast<size_t>(dim) + static_cast<size_t>(t)] =
              ancestor_renewed[static_cast<size_t>(slot) * static_cast<size_t>(dim) + static_cast<size_t>(t)];
        }
      }
    }
  }
  for (int leaf = 0; leaf < num_leaves; ++leaf) {
    for (int t = 0; t < dim; ++t) {
      tree->SetLeafOutput(leaf, t, renewed[static_cast<size_t>(leaf) * static_cast<size_t>(dim) +
                                           static_cast<size_t>(t)]);
    }
  }
}

Tree* SerialTreeLearner::TrainVectorLeaf(const score_t* gradients, const score_t* hessians) {
  using vector_leaf_cpu::FindBestSplitForFeature;
  using vector_leaf_cpu::LabelledRows;
  using vector_leaf_cpu::PrepareSketch;
  using vector_leaf_cpu::RefitFullVectorLeavesCPU;
  using vector_leaf_cpu::ResolvePlan;
  using vector_leaf_cpu::VectorLeafPlan;
  using vector_leaf_cpu::VectorSplitCandidate;
  vector_leaf_cpu::CheckObliviousHessians(config_, LabelMetadata());
  const uint64_t tree_id = vec_tree_count_++;
  const uint64_t root_node_key = vector_leaf_key::Root(tree_id);
  const VectorLeafPlan plan = ResolvePlan(config_, LabelMetadata(), trainable_targets_);
  const int T = plan.full_targets;
  const int K = plan.sketch_targets;
  const int num_planes = plan.num_planes();
  CHECK_GT(T, 1);
  CHECK_GE(K, 2);
  CHECK_LE(K, 16);
  if (plan.labels_differ) {
    ReportSketchWithMissingLabels(plan.sketch_method == vector_leaf_cpu::SketchMethod::kRandomProj);
  }

  if (has_next_tree_feature_sample_) {
    col_sampler_.SetByTreeSample(next_tree_feature_sample_);
    has_next_tree_feature_sample_ = false;
  } else {
    col_sampler_.ResetByTree();
  }
  if (data_partition_->num_leaves() != config_->num_leaves) {
    data_partition_->ResetLeaves(config_->num_leaves);
  }
  data_partition_->Init();

  std::unique_ptr<Tree> tree(new Tree(config_->num_leaves, !config_->interaction_constraints_vector.empty(), false, T));
  data_size_t root_cnt = 0;
  const data_size_t* root_idx = data_partition_->GetIndexOnLeaf(0, &root_cnt);
  if (root_cnt <= 0 || num_features_ <= 0) {
    return tree.release();
  }

  // Prepare shared Hessian plane and K-plane sketched gradients (exact CUDA parity).
  std::vector<score_t> sketch_hess_buf;
  std::vector<score_t> sketch_grad_buf;
  std::vector<double> plane_scales;
  std::vector<int> plane_hessian;
  const score_t* sketch_grad = nullptr;
  const score_t* shared_hess = nullptr;
  PrepareSketch(plan, config_, gradients, hessians, root_idx, root_cnt, num_data_,
                &vec_sketch_iter_, &sketch_hess_buf, &sketch_grad_buf, &plane_scales, &plane_hessian,
                &sketch_grad, &shared_hess);

  // The Hessians before quantization, which may round one to 0. Every row counts if no label is missing.
  const score_t* row_hess = shared_hess;
  const data_size_t root_labelled =
      LabelMetadata().label_missing() == nullptr ? root_cnt : LabelledRows(row_hess, root_idx, root_cnt);
  const bool all_rows_labelled = root_labelled == root_cnt;

  // The Hessians stay integers for the leaf-wise search, which multiplies its sums by this scale (0: they are real).
  // The oblivious and era searches read real Hessians.
  const bool keep_int_hess =
      config_->era_split_mode == std::string("none") && config_->tree_growth != std::string("oblivious");
  double quant_hess_scale = 0.0;
  quant_hessian_ridge_ = 0.0;
  next_quant_ef_slot_ = -1;
  if (!IsCUDATreeLearner() && config_->use_quantized_grad && num_data_ > 0) {
    // the labels may have been replaced since, and with them the number of planes
    if (cpu_quantizer_ == nullptr || cpu_quantizer_->num_ef_slots() != NumQuantizerSlots(plan)) {
      ConfigureCpuQuantizer(share_state_->is_constant_hessian, /*preserve_state=*/false);
    }
    const bool is_bagged = (root_cnt < num_data_);
    const bool const_hess =
        !plan.varying_hessian && share_state_->is_constant_hessian &&
        train_data_->metadata().weights() == nullptr;
    const size_t stride = static_cast<size_t>(num_data_);
    cpu_quant_gradients_.resize(static_cast<size_t>(num_planes) * stride);
    cpu_quant_hessians_.resize(stride);
    for (int k = 0; k < num_planes; ++k) {
      cpu_quantizer_->DiscretizePlane(
          num_data_,
          sketch_grad + static_cast<size_t>(k) * stride,
          shared_hess,
          is_bagged ? root_idx : nullptr,
          is_bagged ? root_cnt : 0,
          const_hess,
          /*copy_hess=*/(k > 0),
          cpu_quant_gradients_.data() + static_cast<size_t>(k) * stride,
          (k == 0) ? cpu_quant_hessians_.data() : nullptr,
          /*ef_slot_id=*/k,
          /*dequantize_hess=*/!keep_int_hess);
    }
    if (keep_int_hess) {
      quant_hess_scale = cpu_quantizer_->last_hess_dequant();
    }
    sketch_grad = cpu_quant_gradients_.data();
    shared_hess = cpu_quant_hessians_.data();
    quant_hessian_ridge_ = ComputeCpuQuantHessianRidge(is_bagged, const_hess);
  }

  if (config_->era_split_mode != std::string("none")) {
    for (int& plane : plane_hessian) {
      plane = plane < 0 ? -1 : K + plane;
    }
    const EraGradientPlanes planes{sketch_grad, shared_hess, num_planes, static_cast<size_t>(num_data_), K,
                                   &plane_hessian, all_rows_labelled ? nullptr : row_hess};
    TrainEraSplit(tree.get(), &planes);
    RefitFullVectorLeavesCPU(tree.get(), data_partition_.get(), config_, gradients, hessians, num_data_, T,
                             plan.refit_min_sum_hessian);
    tree->RecomputeInternalValuesFromLeaves();
    return tree.release();
  }

  // Collect active features for this tree and compute per-feature histogram offsets.
  const auto& feat_used = col_sampler_.is_feature_used_bytree();
  std::vector<int> active_features;
  std::vector<size_t> feat_bin_offsets;
  active_features.reserve(static_cast<size_t>(num_features_));
  feat_bin_offsets.reserve(static_cast<size_t>(num_features_) + 1);
  size_t total_bins = 0;
  for (int f = 0; f < num_features_; ++f) {
    if (feat_used[static_cast<size_t>(f)] != 0 && train_data_->FeatureBinMapper(f)->num_bin() > 1) {
      active_features.push_back(f);
      feat_bin_offsets.push_back(total_bins);
      total_bins += static_cast<size_t>(train_data_->FeatureBinMapper(f)->num_bin());
    }
  }
  feat_bin_offsets.push_back(total_bins);
  const int num_active_feats = static_cast<int>(active_features.size());
  if (num_active_feats == 0) {
    if (plan.needs_full_refit ||
        (!IsCUDATreeLearner() && config_->use_quantized_grad && config_->quant_train_renew_leaf)) {
      RefitFullVectorLeavesCPU(tree.get(), data_partition_.get(), config_, gradients, hessians, num_data_, T,
                               plan.refit_min_sum_hessian);
      tree->RecomputeInternalValuesFromLeaves();
    }
    return tree.release();
  }

  // The options that change the search or the outputs; without any of them everything below is the plain closed form.
  const bool use_reg = VectorLeafUsesRegSearch(config_) || plan.hessian_planes > 0;
  const VectorLeafReg reg{config_->lambda_l1, VectorSearchMaxDeltaStep(config_), config_->path_smooth};
  const bool custom_bynode = col_sampler_.has_custom_bynode_sampling();
  const bool use_interactions = !config_->interaction_constraints_vector.empty();
  const bool use_bynode = custom_bynode || config_->feature_fraction_bynode < 1.0 || use_interactions;
  const bool use_monotone = config_->HasMonotoneConstraint();
  const bool record_node_values = config_->post_prune_gamma > 0.0;

  const int max_leaves = config_->num_leaves;
  const int max_depth = config_->max_depth;
  const int hist_entry_stride = num_planes + 1;
  const size_t leaf_hist_doubles = total_bins * static_cast<size_t>(hist_entry_stride);
  const size_t data_stride = static_cast<size_t>(num_data_);
  const int num_threads = OMP_NUM_THREADS();
  const double eff_lambda_l2 = config_->lambda_l2 + quant_hessian_ridge_;
  const double eps = static_cast<double>(kEpsilon);

  // Per-leaf state and histogram pool (one slab per splittable leaf, freed once unsplittable).
  std::vector<std::vector<double>> leaf_hists(static_cast<size_t>(max_leaves));
  std::vector<std::vector<double>> leaf_sum_g(static_cast<size_t>(max_leaves));
  std::vector<double> leaf_sum_h(static_cast<size_t>(max_leaves), 0.0);
  std::vector<double> leaf_sum_h_int(static_cast<size_t>(max_leaves), 0.0);
  std::vector<data_size_t> leaf_cnt(static_cast<size_t>(max_leaves), 0);
  std::vector<VectorSplitCandidate> best_split(static_cast<size_t>(max_leaves));
  // per-node keys, and each leaf's K searched outputs (its children's parent outputs)
  std::vector<uint64_t> node_key(static_cast<size_t>(max_leaves), 0);
  node_key[0] = root_node_key;
  std::vector<std::vector<double>> leaf_search_out(use_reg ? static_cast<size_t>(max_leaves) : 0);
  // with monotone constraints, each leaf's bounds on its K searched outputs
  std::vector<std::vector<VectorLeafBounds>> leaf_bounds(use_monotone ? static_cast<size_t>(max_leaves) : 0);
  if (use_monotone) {
    leaf_bounds[0].assign(static_cast<size_t>(K), VectorLeafBounds::Unbounded());
  }
  std::vector<double> node_values(
      record_node_values ? static_cast<size_t>(std::max(max_leaves - 1, 0)) * static_cast<size_t>(T) : 0, 0.0);

  // Root sums.
  leaf_sum_g[0].assign(static_cast<size_t>(num_planes), 0.0);
  double root_h = 0.0;
#pragma omp parallel for num_threads(num_threads) schedule(static) if (root_cnt >= 1024)
  for (int plane = 0; plane <= num_planes; ++plane) {
    // each plane is summed by one thread in row order, so the sums do not depend on the number of threads
    const score_t* values = plane == 0 ? shared_hess : sketch_grad + static_cast<size_t>(plane - 1) * data_stride;
    double sum = 0.0;
    for (data_size_t j = 0; j < root_cnt; ++j) {
      sum += static_cast<double>(values[root_idx[j]]);
    }
    (plane == 0 ? root_h : leaf_sum_g[0][static_cast<size_t>(plane - 1)]) = sum;
  }
  leaf_sum_h_int[0] = root_h;
  if (quant_hess_scale > 0.0) {
    root_h *= quant_hess_scale;
  }
  leaf_sum_h[0] = root_h;
  leaf_cnt[0] = root_cnt;
  std::vector<data_size_t> leaf_labelled(leaf_cnt.size(), 0);  // the counts of the split search
  leaf_labelled[0] = root_labelled;
  vector_leaf_cpu::RegNode reg_node;
  if (use_reg) {
    reg_node.reg = reg;
    reg_node.extra_trees = config_->extra_trees;
    reg_node.extra_seed_key = vector_leaf_key::ExtraSeed(config_->extra_seed);
    reg_node.plane_scale = plane_scales.data();
    if (plan.hessian_planes > 0) {
      reg_node.plane_hessian = plane_hessian.data();
      reg_node.num_hessian_planes = plan.hessian_planes;
    }
    // nothing smooths the root: its "parent" output is its own, without the quantized hessian ridge (as CUDA)
    const VectorLeafReg root_reg{reg.lambda_l1, reg.max_delta_step, 0.0};
    leaf_search_out[0].resize(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
      leaf_search_out[0][static_cast<size_t>(k)] = reg_node.PlaneOutput(
          root_reg.ForPlane(plane_scales[static_cast<size_t>(k)]), leaf_sum_g[0].data(), K, k, root_h + 2.0 * eps,
          VectorLeafReg::UnlabelledHessian(root_h), config_->lambda_l2, root_labelled, 0.0);
    }
  }
  if (!plan.needs_full_refit) {
    for (int t = 0; t < T; ++t) {
      const double out = use_reg ? reg.Output(leaf_sum_g[0][static_cast<size_t>(t)], root_h + 2.0 * eps, eff_lambda_l2,
                                              root_labelled, leaf_search_out[0][static_cast<size_t>(t)])
                                 : -leaf_sum_g[0][static_cast<size_t>(t)] / (root_h + eff_lambda_l2);
      tree->SetLeafOutput(0, t, out);
    }
  }

  if (vec_hist_builder_ == nullptr) {
    vec_hist_builder_.reset(new vector_leaf_cpu::VectorHistogramBuilder());
  }
  vector_leaf_cpu::VectorHistogramBuilder* hist_builder = vec_hist_builder_.get();
  hist_builder->Init(train_data_, active_features, feat_bin_offsets, num_planes, num_threads);
  auto build_hist_for_leaf = [&](int leaf) {
    auto& hbuf = leaf_hists[static_cast<size_t>(leaf)];
    data_size_t cnt = 0;
    const data_size_t* idx = data_partition_->GetIndexOnLeaf(leaf, &cnt);
    hist_builder->Build(idx, cnt, shared_hess, sketch_grad, data_stride, &hbuf);
  };

  auto subtract_hist_inplace = [&](int parent_leaf, int smaller_leaf) {
    double* dst = leaf_hists[static_cast<size_t>(parent_leaf)].data();
    const double* src = leaf_hists[static_cast<size_t>(smaller_leaf)].data();
    const int64_t n_elems = static_cast<int64_t>(leaf_hist_doubles);
    const int omp_threads = num_threads;
#pragma omp parallel for num_threads(omp_threads) schedule(static, 1024) if (n_elems >= 4096)
    for (int64_t i = 0; i < n_elems; ++i) {
      dst[i] -= src[i];
    }
  };

  std::vector<VectorSplitCandidate> feat_cands(static_cast<size_t>(num_active_feats));
  std::vector<int8_t> node_mask;
  auto find_best_split_for_leaf = [&](int leaf) {
    best_split[static_cast<size_t>(leaf)] = VectorSplitCandidate{};
    if (static_cast<int64_t>(leaf_labelled[static_cast<size_t>(leaf)]) <
            2LL * static_cast<int64_t>(config_->min_data_in_leaf) ||
        (max_depth > 0 && tree->leaf_depth(leaf) >= max_depth)) {
      hist_builder->Release(&leaf_hists[static_cast<size_t>(leaf)]);
      return;
    }
    const double parent_h = leaf_sum_h[static_cast<size_t>(leaf)];
    const double parent_h_search =
        quant_hess_scale > 0.0 ? leaf_sum_h_int[static_cast<size_t>(leaf)] : parent_h;
    const double sum_h_eps = parent_h + 2.0 * eps;
    double parent_gain = 0.0;
    const double inv_parent_denom = 1.0 / (sum_h_eps + eff_lambda_l2);
    const double* p_grad = leaf_sum_g[static_cast<size_t>(leaf)].data();
    for (int k = 0; k < K; ++k) {
      parent_gain += (p_grad[k] * p_grad[k]) * inv_parent_denom;
    }
    const double min_gain_shift = parent_gain + config_->min_gain_to_split;
    const double* hbuf = leaf_hists[static_cast<size_t>(leaf)].data();
    const int omp_threads = num_threads;
    const int n_feats = num_active_feats;
    if (use_bynode) {
      if (custom_bynode) {
        // split_select_weights, always_split_variables and feature_groups sample as they do for scalar trees
        if (use_interactions) {
          col_sampler_.GetCustomByNodeAllowed(tree->branch_features(leaf), &node_mask);
        } else {
          col_sampler_.GetByNode(tree.get(), leaf, &node_mask);
        }
      } else {
        // keyed by the node's path, as the CUDA learner: both devices search the same features
        node_mask.resize(static_cast<size_t>(num_features_));
        if (use_interactions) {
          col_sampler_.GetByNodeKeyed(node_key[static_cast<size_t>(leaf)], tree->branch_features(leaf), node_mask.data());
        } else {
          col_sampler_.GetByNodeKeyed(node_key[static_cast<size_t>(leaf)], node_mask.data());
        }
      }
    }
    if (use_reg) {
      reg_node.node_key = node_key[static_cast<size_t>(leaf)];
      reg_node.tree_id = tree_id;
      reg_node.parent_output = leaf_search_out[static_cast<size_t>(leaf)].data();
      if (use_monotone) {
        reg_node.bounds = leaf_bounds[static_cast<size_t>(leaf)].data();
        reg_node.monotone_gain_factor = VectorMonotoneGainFactor(tree->leaf_depth(leaf), config_->monotone_penalty);
      }
    }

#pragma omp parallel for num_threads(omp_threads) schedule(guided) if (n_feats > 1)
    for (int fi = 0; fi < n_feats; ++fi) {
      const int f = active_features[static_cast<size_t>(fi)];
      const double* f_hist = hbuf + feat_bin_offsets[static_cast<size_t>(fi)] * static_cast<size_t>(hist_entry_stride);
      VectorSplitCandidate* cand = &feat_cands[static_cast<size_t>(fi)];
      if (use_bynode && node_mask[static_cast<size_t>(f)] == 0) {
        cand->gain = kMinScore;
        continue;
      }
      if (use_reg) {
        vector_leaf_cpu::FindBestSplitForFeatureReg(
            train_data_, config_, reg_node, f, K, f_hist, p_grad, parent_h_search,
            leaf_labelled[static_cast<size_t>(leaf)], cand, quant_hessian_ridge_, quant_hess_scale);
      } else {
        FindBestSplitForFeature(train_data_, config_, f, K, f_hist, p_grad, parent_h_search,
                                leaf_labelled[static_cast<size_t>(leaf)], min_gain_shift, cand,
                                quant_hessian_ridge_, quant_hess_scale);
      }
      if (custom_bynode && cand->gain > 0.0) {
        cand->gain *= col_sampler_.feature_group_gain_weight(f);  // feature_group_weights
      }
    }

    VectorSplitCandidate winner;
    for (int fi = 0; fi < num_active_feats; ++fi) {
      const auto& cand = feat_cands[static_cast<size_t>(fi)];
      if (cand.gain > 0.0 && cand.IsBetterThan(winner)) {
        winner = cand;
      }
    }
    if (!(winner.gain > 0.0)) {
      hist_builder->Release(&leaf_hists[static_cast<size_t>(leaf)]);
    }
    best_split[static_cast<size_t>(leaf)] = std::move(winner);
  };

  const bool oblivious = config_->tree_growth == std::string("oblivious");
  if (oblivious) {
    vector_leaf_cpu::GrowObliviousVectorTree(
        vector_leaf_cpu::ObliviousVectorInput{&active_features, &feat_bin_offsets, sketch_grad, shared_hess, K,
                                              ObliviousPlaneRegs(reg, plane_scales.data(), K),
                                              eff_lambda_l2, !plan.needs_full_refit, tree_id, root_node_key,
                                              num_threads},
        train_data_, config_, &col_sampler_, data_partition_.get(), hist_builder, leaf_sum_g[0], root_h, root_cnt,
        tree.get());
  } else {
    build_hist_for_leaf(0);
    find_best_split_for_leaf(0);
  }

  for (int split = 0; !oblivious && split < max_leaves - 1; ++split) {
    bool did_split = false;
    int split_left_leaf = -1;
    int split_right_leaf = -1;
    while (true) {
      int best_leaf = -1;
      for (int l = 0; l < tree->num_leaves(); ++l) {
        const auto& c = best_split[static_cast<size_t>(l)];
        if (c.gain > 0.0 && (best_leaf < 0 || c.gain > best_split[static_cast<size_t>(best_leaf)].gain)) {
          best_leaf = l;
        }
      }
      if (best_leaf < 0) {
        break;
      }
      const VectorSplitCandidate chosen = best_split[static_cast<size_t>(best_leaf)];
      const int next_leaf_id = tree->num_leaves();
      const int inner_f = chosen.inner_feature;
      const MissingType mt = train_data_->FeatureBinMapper(inner_f)->missing_type();

      if (!chosen.is_categorical) {
        data_partition_->Split(best_leaf, train_data_, inner_f, &chosen.threshold, 1,
                               chosen.default_left, next_leaf_id);
      } else {
        std::vector<uint32_t> cat_bitset_inner =
            Common::ConstructBitset(chosen.cat_threshold.data(), static_cast<int>(chosen.cat_threshold.size()));
        data_partition_->Split(best_leaf, train_data_, inner_f, cat_bitset_inner.data(),
                               static_cast<int>(cat_bitset_inner.size()), chosen.default_left, next_leaf_id);
      }

      const data_size_t actual_lc = data_partition_->leaf_count(best_leaf);
      const data_size_t actual_rc = data_partition_->leaf_count(next_leaf_id);
      if (actual_lc == 0 || actual_rc == 0) {
        data_partition_->UndoEmptySplit(best_leaf, next_leaf_id);
        best_split[static_cast<size_t>(best_leaf)].gain = kMinScore;
        hist_builder->Release(&leaf_hists[static_cast<size_t>(best_leaf)]);
        continue;
      }

      // Match CUDA vector-leaf categorical regularization: many-vs-many splits apply lambda_l2 + cat_l2
      // to both split gain and child leaf outputs; one-hot and numerical splits apply lambda_l2 only.
      const double leaf_l2 = (chosen.is_categorical && !chosen.is_one_hot)
                                 ? (eff_lambda_l2 + config_->cat_l2)
                                 : eff_lambda_l2;
      // per searched plane (with full refit these only feed path_smooth; the leaves are refitted at the end)
      std::vector<double> left_out(static_cast<size_t>(K));
      std::vector<double> right_out(static_cast<size_t>(K));
      const double unlabelled = VectorLeafReg::UnlabelledHessian(leaf_sum_h[static_cast<size_t>(best_leaf)]);
      for (int k = 0; k < K; ++k) {
        const size_t i = static_cast<size_t>(k);
        if (use_reg) {
          const double parent_out = leaf_search_out[static_cast<size_t>(best_leaf)][i];
          const VectorLeafReg plane_reg = reg.ForPlane(plane_scales[i]);
          left_out[i] = reg_node.PlaneOutput(plane_reg, chosen.left_sum_grad.data(), K, k, chosen.left_sum_hessian + eps,
                                             unlabelled, leaf_l2, chosen.left_count, parent_out);
          right_out[i] = reg_node.PlaneOutput(plane_reg, chosen.right_sum_grad.data(), K, k,
                                              chosen.right_sum_hessian + eps, unlabelled, leaf_l2, chosen.right_count,
                                              parent_out);
        } else {
          left_out[i] = -chosen.left_sum_grad[i] / (chosen.left_sum_hessian + leaf_l2);
          right_out[i] = -chosen.right_sum_grad[i] / (chosen.right_sum_hessian + leaf_l2);
        }
      }
      if (use_monotone) {
        const int split_type = vector_leaf_cpu::SplitMonotoneType(train_data_, config_, inner_f);
        auto& left_bounds = leaf_bounds[static_cast<size_t>(best_leaf)];
        auto& right_bounds = leaf_bounds[static_cast<size_t>(next_leaf_id)];
        right_bounds.resize(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) {
          const size_t i = static_cast<size_t>(k);
          // a target without labels in one child has no order to keep, and does not tighten the other child's bounds
          const int type = reg_node.OneChildUnlabelled(chosen.left_sum_grad.data(), chosen.right_sum_grad.data(), K, k,
                                                       unlabelled) ? 0 : split_type;
          left_bounds[i].Constrain(type, leaf_search_out[static_cast<size_t>(best_leaf)][i], &left_out[i], &right_out[i]);
          left_bounds[i].Split(type, left_out[i], right_out[i], &left_bounds[i], &right_bounds[i]);
        }
      }
      const double left_out0 = left_out[0];
      const double right_out0 = right_out[0];
      if (record_node_values && !plan.needs_full_refit) {
        std::copy_n(tree->LeafOutputVector(best_leaf), static_cast<size_t>(T),
                    node_values.begin() + static_cast<size_t>(next_leaf_id - 1) * static_cast<size_t>(T));
      }
      const float reported_gain = static_cast<float>(chosen.gain + config_->min_gain_to_split);

      int right_leaf = -1;
      if (!chosen.is_categorical) {
        const double threshold_double = train_data_->RealThreshold(inner_f, chosen.threshold);
        right_leaf = tree->Split(best_leaf, inner_f, chosen.real_feature, chosen.threshold, threshold_double,
                                 left_out0, right_out0, actual_lc, actual_rc,
                                 chosen.left_sum_hessian, chosen.right_sum_hessian,
                                 reported_gain, mt, chosen.default_left);
      } else {
        std::vector<uint32_t> cat_bitset_inner =
            Common::ConstructBitset(chosen.cat_threshold.data(), static_cast<int>(chosen.cat_threshold.size()));
        std::vector<int> threshold_int(chosen.cat_threshold.size());
        for (size_t i = 0; i < chosen.cat_threshold.size(); ++i) {
          threshold_int[i] = static_cast<int>(train_data_->RealThreshold(inner_f, chosen.cat_threshold[i]));
        }
        std::vector<uint32_t> cat_bitset =
            Common::ConstructBitset(threshold_int.data(), static_cast<int>(threshold_int.size()));
        right_leaf = tree->SplitCategorical(best_leaf, inner_f, chosen.real_feature,
                                            cat_bitset_inner.data(), static_cast<int>(cat_bitset_inner.size()),
                                            cat_bitset.data(), static_cast<int>(cat_bitset.size()),
                                            left_out0, right_out0, actual_lc, actual_rc,
                                            chosen.left_sum_hessian, chosen.right_sum_hessian,
                                            reported_gain, mt);
      }
      CHECK_EQ(right_leaf, next_leaf_id);

      leaf_sum_g[static_cast<size_t>(best_leaf)] = chosen.left_sum_grad;
      leaf_sum_h[static_cast<size_t>(best_leaf)] = chosen.left_sum_hessian;
      leaf_sum_h_int[static_cast<size_t>(best_leaf)] = chosen.left_sum_hessian_int;
      leaf_cnt[static_cast<size_t>(best_leaf)] = actual_lc;

      leaf_sum_g[static_cast<size_t>(right_leaf)] = chosen.right_sum_grad;
      leaf_sum_h[static_cast<size_t>(right_leaf)] = chosen.right_sum_hessian;
      leaf_sum_h_int[static_cast<size_t>(right_leaf)] = chosen.right_sum_hessian_int;
      leaf_cnt[static_cast<size_t>(right_leaf)] = actual_rc;
      data_size_t left_labelled = actual_lc;
      data_size_t right_labelled = actual_rc;
      if (!all_rows_labelled) {
        const bool left_smaller = actual_lc < actual_rc;
        data_size_t cnt = 0;
        const data_size_t* idx = data_partition_->GetIndexOnLeaf(left_smaller ? best_leaf : right_leaf, &cnt);
        const data_size_t smaller = LabelledRows(row_hess, idx, cnt);
        const data_size_t larger = leaf_labelled[static_cast<size_t>(best_leaf)] - smaller;
        left_labelled = left_smaller ? smaller : larger;
        right_labelled = left_smaller ? larger : smaller;
      }
      leaf_labelled[static_cast<size_t>(best_leaf)] = left_labelled;
      leaf_labelled[static_cast<size_t>(right_leaf)] = right_labelled;

      if (!plan.needs_full_refit) {
        for (int t = 0; t < T; ++t) {
          tree->SetLeafOutput(best_leaf, t, left_out[static_cast<size_t>(t)]);
          tree->SetLeafOutput(right_leaf, t, right_out[static_cast<size_t>(t)]);
        }
      }
      if (use_reg) {
        leaf_search_out[static_cast<size_t>(best_leaf)] = std::move(left_out);
        leaf_search_out[static_cast<size_t>(right_leaf)] = std::move(right_out);
      }
      const uint64_t parent_key = node_key[static_cast<size_t>(best_leaf)];
      node_key[static_cast<size_t>(best_leaf)] = vector_leaf_key::Left(parent_key);
      node_key[static_cast<size_t>(right_leaf)] = vector_leaf_key::Right(parent_key);

      split_left_leaf = best_leaf;
      split_right_leaf = right_leaf;
      did_split = true;
      break;
    }

    if (!did_split) {
      break;
    }
    if (tree->num_leaves() >= max_leaves) {
      break;
    }

    // Build histogram for the smaller child and subtract from parent for the larger child.
    if (leaf_cnt[static_cast<size_t>(split_left_leaf)] < leaf_cnt[static_cast<size_t>(split_right_leaf)]) {
      // Parent histogram currently lives in leaf_hists[split_left_leaf]: move it to right_leaf.
      leaf_hists[static_cast<size_t>(split_right_leaf)].swap(leaf_hists[static_cast<size_t>(split_left_leaf)]);
      build_hist_for_leaf(split_left_leaf);
      subtract_hist_inplace(split_right_leaf, split_left_leaf);
    } else {
      build_hist_for_leaf(split_right_leaf);
      subtract_hist_inplace(split_left_leaf, split_right_leaf);
    }
    find_best_split_for_leaf(split_left_leaf);
    find_best_split_for_leaf(split_right_leaf);
  }

  for (auto& hbuf : leaf_hists) {
    hist_builder->Release(&hbuf);
  }
  // buffers for the next tree: enough to skip the allocations of small models without holding much between trees
  constexpr double kMaxIdleHistogramMB = 64.0;
  const double idle_mb = config_->histogram_pool_size > 0.0 ? std::min(config_->histogram_pool_size, kMaxIdleHistogramMB)
                                                            : kMaxIdleHistogramMB;
  hist_builder->Trim(static_cast<size_t>(idle_mb * 1024.0 * 1024.0));

  // prune before the refit, so merged leaves are refitted on all their rows
  if (record_node_values && tree->num_leaves() > 1) {
    const int orig_num_leaves = tree->num_leaves();
    std::vector<int> old_to_new_leaf;
    node_values.resize(static_cast<size_t>(orig_num_leaves - 1) * static_cast<size_t>(T));
    tree->SetInternalValuesVec(std::move(node_values));
    if (tree->PostPrune(config_->post_prune_gamma, &old_to_new_leaf) > 0) {
      data_partition_->MergeLeaves(orig_num_leaves, tree->num_leaves(), old_to_new_leaf);
    }
  }

  if (plan.needs_full_refit ||
      (!IsCUDATreeLearner() && config_->use_quantized_grad && config_->quant_train_renew_leaf)) {
    // an oblivious leaf without rows takes its parent's output, which only the walk down the tree knows
    bool has_empty_leaf = false;
    for (int leaf = 0; oblivious && leaf < tree->num_leaves(); ++leaf) {
      has_empty_leaf |= data_partition_->leaf_count(leaf) == 0;
    }
    if (vector_leaf_cpu::UsesRefitWalk(config_) || has_empty_leaf) {
      const Metadata& labels = LabelMetadata();
      vector_leaf_cpu::RefitFullVectorLeavesSmoothCPU(
          tree.get(), train_data_, data_partition_.get(), config_, gradients, hessians, num_data_, T,
          plan.refit_min_sum_hessian,
          vector_leaf_cpu::HasLabelMaskPerTarget(labels, T, num_data_) ? labels.label_missing() : nullptr);
    } else {
      RefitFullVectorLeavesCPU(tree.get(), data_partition_.get(), config_, gradients, hessians, num_data_, T,
                               plan.refit_min_sum_hessian);
    }
    tree->RecomputeInternalValuesFromLeaves();
  }
  return tree.release();
}

void SerialTreeLearner::ReportSketchWithMissingLabels(bool random_projection) {
  if (reported_masked_sketch_) {
    return;
  }
  const bool missing = LabelMetadata().label_missing() != nullptr;
  const std::string reason = missing ? "missing labels" : "objective=" + config_->objective;
  if (random_projection) {
    Log::Warning("sketch_method=random_proj mixes the targets, so with %s its split gains use one Hessian averaged over "
                 "the targets.%s Use sketch_method=top_k (the default with %s, but not for boosting=rf) or random_sample.",
                 reason.c_str(), missing ? " Splits then favour features that say which labels are missing." : "",
                 reason.c_str());
  } else if (config_->ResolvedSketchMethod(true) != config_->ResolvedSketchMethod()) {
    Log::Info("sketch_method=auto uses %s instead of random_proj with %s.",
              config_->ResolvedSketchMethod(true).c_str(), reason.c_str());
  } else {
    return;
  }
  reported_masked_sketch_ = true;
}

int SerialTreeLearner::NumQuantizerSlots(const vector_leaf_cpu::VectorLeafPlan& plan) const {
  return std::max(plan.sketch_targets > 1 ? plan.num_planes() : config_->num_class, 1);
}

void SerialTreeLearner::ConfigureCpuQuantizer(bool is_constant_hessian,
                                              bool preserve_state,
                                              bool rescan_labels,
                                              bool refresh_subcomponents) {
  if (cpu_quantizer_ == nullptr) {
    cpu_quantizer_.reset(new CpuGradientDiscretizer());
  }
  const Config* cfg = (base_config_ != nullptr) ? base_config_ : config_;
  const auto plan = vector_leaf_cpu::ResolvePlan(cfg, LabelMetadata(), trainable_targets_);
  const int num_ef_slots = NumQuantizerSlots(plan);
  const bool disable_ef =
      (plan.full_targets > 1 && plan.sketch_method != vector_leaf_cpu::SketchMethod::kNone);
  const Dataset* full_data = (full_train_data_ != nullptr) ? full_train_data_ : train_data_;
  const data_size_t full_num = (full_data != nullptr) ? full_data->num_data() : num_data_;
  const Metadata* count_meta = (label_metadata_ != nullptr)
                                   ? label_metadata_
                                   : (full_data != nullptr ? &full_data->metadata() : nullptr);
  cpu_quantizer_->Configure(cfg, train_data_, num_data_, is_constant_hessian,
                            num_ef_slots, disable_ef, preserve_state, rescan_labels,
                            full_data, full_num, count_meta,
                            quant_row_mult_.empty() ? nullptr : quant_row_mult_.data(),
                            static_cast<data_size_t>(quant_row_mult_.size()));
  if (!IsCUDATreeLearner()) {
    SyncRareBinaryStepLimitConfig(cpu_quantizer_->rare_override_active(), refresh_subcomponents);
  }
}

bool SerialTreeLearner::SyncRareBinaryStepLimitConfig(bool rare_override_active,
                                                       bool refresh_subcomponents,
                                                       const Config* prev_config_override) {
  const Config* source = (base_config_ != nullptr) ? base_config_ : config_;
  const Config* prev_config = (prev_config_override != nullptr) ? prev_config_override : config_;
  const double prev_max_delta = prev_config->max_delta_step;
  const double auto_limit =
      (rare_override_active && source->max_delta_step_from_auto) ? source->AutoStepLimit() : 0.0;
  std::unique_ptr<Config> old_holder;
  if (auto_limit > 0.0) {
    if (rare_step_config_ == nullptr || config_ != rare_step_config_.get() ||
        rare_step_config_->max_delta_step != auto_limit) {
      old_holder = std::move(rare_step_config_);
      std::unique_ptr<Config> next(new Config(*source));
      next->max_delta_step = auto_limit;
      rare_step_config_ = std::move(next);
      config_ = rare_step_config_.get();
    }
  } else if (config_ != source || rare_step_config_ != nullptr) {
    old_holder = std::move(rare_step_config_);
    config_ = source;
  }
  const bool changed = (prev_max_delta != config_->max_delta_step);
  if (refresh_subcomponents && (changed || (!IsCUDATreeLearner() && prev_config != config_))) {
    OnRareBinaryStepLimitConfigChanged(prev_config);
  }
  return changed;
}

void SerialTreeLearner::OnRareBinaryStepLimitConfigChanged(const Config* /*old_config*/) {
  if (!HostGrowthStateUnused() && train_data_ != nullptr) {
    histogram_pool_.ResetConfig(train_data_, config_);
  }
}

void SerialTreeLearner::FillDrawState(SerialDrawState* state) const {
  if (cpu_quantizer_ != nullptr) {
    state->quantizer.reset(new CpuGradientDiscretizer(*cpu_quantizer_));
  }
  state->extra_tree_rands = histogram_pool_.GetRands();
  state->next_feature_sample = next_tree_feature_sample_;
  state->has_next_feature_sample = has_next_tree_feature_sample_;
  if (cegb_ != nullptr) {
    state->has_cegb = true;
    cegb_->SaveHistory(&state->cegb_used_in_split, &state->cegb_used_in_data);
  }
  state->oblivious_cegb = oblivious_cegb_;
  state->missing_policy_tree_counter = missing_policy_tree_counter_;
  state->honest_tree_counter = honest_tree_counter_;
  state->oblivious_tree_counter = oblivious_tree_counter_;
  state->sparse_oblique_tree_counter = sparse_oblique_tree_counter_;
  state->vec_sketch_iter = vec_sketch_iter_;
}

std::unique_ptr<TreeLearner::DrawState> SerialTreeLearner::SaveDrawState() {
  std::unique_ptr<SerialDrawState> state(new SerialDrawState(col_sampler_));
  FillDrawState(state.get());
  return state;
}

void SerialTreeLearner::RestoreDrawState(const DrawState* state) {
  const auto* saved = static_cast<const SerialDrawState*>(state);
  col_sampler_ = saved->col_sampler;
  col_sampler_.SetConfig(config_);  // the sampler was saved under another config object, maybe
  if (cpu_quantizer_ != nullptr && saved->quantizer != nullptr) {
    *cpu_quantizer_ = *saved->quantizer;
  }
  histogram_pool_.SetRands(saved->extra_tree_rands);
  next_tree_feature_sample_ = saved->next_feature_sample;
  has_next_tree_feature_sample_ = saved->has_next_feature_sample;
  if (cegb_ != nullptr && saved->has_cegb) {
    cegb_->RestoreHistory(saved->cegb_used_in_split, saved->cegb_used_in_data);
  }
  oblivious_cegb_ = saved->oblivious_cegb;
  missing_policy_tree_counter_ = saved->missing_policy_tree_counter;
  honest_tree_counter_ = saved->honest_tree_counter;
  oblivious_tree_counter_ = saved->oblivious_tree_counter;
  sparse_oblique_tree_counter_ = saved->sparse_oblique_tree_counter;
  vec_sketch_iter_ = saved->vec_sketch_iter;
}

double SerialTreeLearner::ComputeCpuQuantHessianRidge(bool is_bagged, bool hessians_exact) {
  quant_hessian_ridge_active_ = false;
  if (cpu_quantizer_ == nullptr || !config_->use_quantized_grad) {
    return 0.0;
  }
  constexpr double kFixedpointHessianRidgeQuanta = 4.0;
  constexpr double kBaggedHessianRidgeQuanta = 1.0;
  if (quant_hessian_ridge_off_ && cpu_quantizer_->is_fixedpoint()) {
    return 0.0;
  }
  const double quanta =
      (cpu_quantizer_->is_fixedpoint() && !hessians_exact)
          ? kFixedpointHessianRidgeQuanta
          : (is_bagged ? kBaggedHessianRidgeQuanta : 0.0);
  quant_hessian_ridge_active_ = cpu_quantizer_->is_fixedpoint() && quanta > 0.0;
  return quanta * cpu_quantizer_->last_hess_dequant();
}

void SerialTreeLearner::RenewQuantizedLeafOutputsCPU(Tree* tree,
                                                     const score_t* orig_gradients,
                                                     const score_t* orig_hessians) const {
  const bool has_monotone = !config_->monotone_constraints.empty();
  if (has_monotone &&
      (config_->tree_growth == std::string("oblivious") ||
       config_->monotone_constraints_method != std::string("basic") ||
       config_->post_prune_gamma > 0.0 ||
       constraints_ == nullptr)) {
    Log::Warning("quant_train_renew_leaf=true is skipped on CPU when using intermediate/advanced/oblivious "
                 "monotone constraints or monotone constraints with post_prune_gamma > 0; retaining strictly "
                 "monotone quantized leaf values.");
    return;
  }
  const int num_leaves = tree->num_leaves();
  std::vector<double> sum_g(static_cast<size_t>(num_leaves), 0.0);
  std::vector<double> sum_h(static_cast<size_t>(num_leaves), 0.0);
  std::vector<data_size_t> leaf_cnts(static_cast<size_t>(num_leaves), 0);
  const int num_threads = OMP_NUM_THREADS();
  for (int leaf_id = 0; leaf_id < num_leaves; ++leaf_id) {
    data_size_t cnt = 0;
    const data_size_t* idx = data_partition_->GetIndexOnLeaf(leaf_id, &cnt);
    leaf_cnts[static_cast<size_t>(leaf_id)] = cnt;
    if (cnt <= 0) {
      continue;
    }
    double sg = 0.0;
    double sh = 0.0;
    if (config_->deterministic || num_threads <= 1 || cnt < 4096) {
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t row = idx[i];
        sg += static_cast<double>(orig_gradients[row]);
        sh += static_cast<double>(orig_hessians[row]);
      }
    } else {
#pragma omp parallel for num_threads(num_threads) schedule(static) reduction(+:sg, sh)
      for (data_size_t i = 0; i < cnt; ++i) {
        const data_size_t row = idx[i];
        sg += static_cast<double>(orig_gradients[row]);
        sh += static_cast<double>(orig_hessians[row]);
      }
    }
    sum_g[static_cast<size_t>(leaf_id)] = sg;
    sum_h[static_cast<size_t>(leaf_id)] = sh;
  }
  if (IsDataParallel() && Network::num_machines() > 1) {
    sum_g = Network::GlobalSum(&sum_g);
    sum_h = Network::GlobalSum(&sum_h);
    leaf_cnts = Network::GlobalSum(&leaf_cnts);
  }
  for (int leaf_id = 0; leaf_id < num_leaves; ++leaf_id) {
    const data_size_t cnt = leaf_cnts[static_cast<size_t>(leaf_id)];
    if (cnt <= 0) {
      tree->SetLeafOutput(leaf_id, 0.0);
      continue;
    }
    double output = FeatureHistogram::CalculateSplittedLeafOutput<true, true, false>(
        sum_g[static_cast<size_t>(leaf_id)],
        sum_h[static_cast<size_t>(leaf_id)],
        config_->lambda_l1,
        config_->lambda_l2,
        config_->max_delta_step,
        0.0,
        cnt,
        0.0);
    if (has_monotone) {
      const auto* entry = dynamic_cast<const BasicConstraintEntry*>(constraints_->Get(leaf_id));
      if (entry != nullptr) {
        output = std::min(std::max(output, entry->min), entry->max);
      }
    }
    tree->SetLeafOutput(leaf_id, output);
  }
}

}  // namespace Falcata
