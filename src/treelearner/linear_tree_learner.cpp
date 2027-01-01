/*!
 * Copyright (c) 2020-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2020-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "linear_tree_learner.h"

#include <Falcata/network.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include "linear_leaf_solver.h"

#if defined(_MSC_VER)
#define FALCATA_LINEAR_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define FALCATA_LINEAR_RESTRICT __restrict__
#else
#define FALCATA_LINEAR_RESTRICT
#endif

namespace Falcata {

namespace {

template <int NUM_FEAT, bool HAS_NAN>
inline void AccumulateRowFixed(int i,
                               const float* const* FALCATA_LINEAR_RESTRICT feat_ptrs,
                               double g_d,
                               double h_d,
                               double* FALCATA_LINEAR_RESTRICT leaf_xtg,
                               double* FALCATA_LINEAR_RESTRICT leaf_xthx,
                               int* my_nonzero_leaf) {
  double curr_row[NUM_FEAT + 1];
  for (int f = 0; f < NUM_FEAT; ++f) {
    const float val = feat_ptrs[f][i];
    if constexpr (HAS_NAN) {
      if (!std::isfinite(val)) {
        return;
      }
    }
    curr_row[f] = static_cast<double>(val);
  }
  if constexpr (HAS_NAN && NUM_FEAT > 0) {
    *my_nonzero_leaf += 1;
  }
  curr_row[NUM_FEAT] = 1.0;
  constexpr int kDim = NUM_FEAT + 1;
  int j = 0;
  for (int feat1 = 0; feat1 < kDim; ++feat1) {
    const double f1_val = curr_row[feat1];
    leaf_xtg[feat1] += f1_val * g_d;
    const double f1_h = f1_val * h_d;
    for (int feat2 = feat1; feat2 < kDim; ++feat2) {
      leaf_xthx[j] += f1_h * curr_row[feat2];
      ++j;
    }
  }
}

inline void AccumulateRowNormalEq(int dim,
                                  double g_d,
                                  double h_d,
                                  const double* FALCATA_LINEAR_RESTRICT curr_row,
                                  double* FALCATA_LINEAR_RESTRICT leaf_xtg,
                                  double* FALCATA_LINEAR_RESTRICT leaf_xthx) {
  for (int feat1 = 0; feat1 < dim; ++feat1) {
    const double f1_val = curr_row[feat1];
    leaf_xtg[feat1] += f1_val * g_d;
    const double f1_h = f1_val * h_d;
    const int rem = dim - feat1;
    const double* const FALCATA_LINEAR_RESTRICT row_slice = curr_row + feat1;
    for (int k = 0; k < rem; ++k) {
      leaf_xthx[k] += f1_h * row_slice[k];
    }
    leaf_xthx += rem;
  }
}

inline void AddDoubleArrays(double* FALCATA_LINEAR_RESTRICT dst,
                            const double* FALCATA_LINEAR_RESTRICT src,
                            size_t n) {
  for (size_t j = 0; j < n; ++j) {
    dst[j] += src[j];
  }
}

}  // namespace

#undef FALCATA_LINEAR_RESTRICT

template <typename TREE_LEARNER_TYPE>
void LinearTreeLearner<TREE_LEARNER_TYPE>::Init(const Dataset* train_data, bool is_constant_hessian) {
  TREE_LEARNER_TYPE::Init(train_data, is_constant_hessian);
  LinearTreeLearner::InitLinear(train_data, this->config_->num_leaves);
}

template <typename TREE_LEARNER_TYPE>
void LinearTreeLearner<TREE_LEARNER_TYPE>::ResetConfig(const Config* config) {
  // Normal-equation workspaces grow lazily per tree/thread in CalculateLinear,
  // so parameter resets (including num_leaves / num_threads changes) do not
  // need to rescan raw data for non-finite values.
  TREE_LEARNER_TYPE::ResetConfig(config);
}

template <typename TREE_LEARNER_TYPE>
void LinearTreeLearner<TREE_LEARNER_TYPE>::ResetTrainingData(const Dataset* train_data, bool is_constant_hessian) {
  if (pl_trainer_ != nullptr) {
    pl_trainer_->InvalidateCache();
  }
  TREE_LEARNER_TYPE::ResetTrainingData(train_data, is_constant_hessian);
  // Row counts and missing-value flags belong to the current raw dataset.
  InitLinear(train_data, this->config_->num_leaves);
}

template <typename TREE_LEARNER_TYPE>
void LinearTreeLearner<TREE_LEARNER_TYPE>::InitLinear(const Dataset* train_data, const int /*max_leaves*/) {
  // the linear models are fit on the raw feature values, which a Dataset keeps only when it was constructed with
  // linear_tree=true; without them raw_index() below read an empty buffer (the Python package checks this through
  // FLC_DatasetUpdateParamChecking, the raw C API and the CLI did not)
  if (!train_data->has_raw()) {
    Log::Fatal("linear_tree=true needs a Dataset constructed with linear_tree=true (it keeps the raw feature "
               "values the linear models are fit on)");
  }
  leaf_map_.assign(train_data->num_data(), -1);
  contains_nan_.assign(train_data->num_features(), 0);
  // identify features containing values a linear model cannot use: NaN, and +-inf (an input
  // beyond the float range, e.g. 1e300, is +-inf in the raw float copy). Such rows take the
  // leaf's constant, at fit and at score time, as NaN always did.
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int feat = 0; feat < train_data->num_features(); ++feat) {
    auto bin_mapper = train_data->FeatureBinMapper(feat);
    if (bin_mapper->bin_type() == BinType::NumericalBin) {
      const float* feat_ptr = train_data->raw_index(feat);
      for (int i = 0; i < train_data->num_data(); ++i) {
        if (!std::isfinite(feat_ptr[i])) {
          contains_nan_[feat] = 1;
          break;
        }
      }
    }
  }
  any_nan_ = false;
  for (int feat = 0; feat < train_data->num_features(); ++feat) {
    if (contains_nan_[feat]) {
      any_nan_ = true;
      break;
    }
  }
  LinearLeafSolver::ComputeFeatureRobustScales(train_data, &feature_robust_scales_);
}

template <typename TREE_LEARNER_TYPE>
Tree* LinearTreeLearner<TREE_LEARNER_TYPE>::Train(const score_t* gradients, const score_t *hessians, bool is_first_tree) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::Train", global_timer);
  if (Network::num_machines() > 1) {
    Log::Fatal("linear_tree=true is not supported with distributed training "
               "(got num_machines=%d, tree_learner=%s).",
               Network::num_machines(), this->config_->tree_learner.c_str());
  }
  this->gradients_ = gradients;
  this->hessians_ = hessians;
  int num_threads = OMP_NUM_THREADS();
  if (this->share_state_->num_threads != num_threads && this->share_state_->num_threads > 0) {
    Log::Warning(
        "Detected that num_threads changed during training (from %d to %d), "
        "it may cause unexpected errors.",
        this->share_state_->num_threads, num_threads);
  }
  this->share_state_->num_threads = num_threads;

  // some initial works before training
  this->BeforeTrain();

  auto tree = std::unique_ptr<Tree>(new Tree(this->config_->num_leaves, true, true));
  auto tree_ptr = tree.get();
  this->constraints_->ShareTreePointer(tree_ptr);

  // root leaf
  int left_leaf = 0;
  int cur_depth = 1;
  // only root leaf can be splitted on first time
  int right_leaf = -1;

  if (this->config_->linear_split_gain) {
    if (pl_trainer_ == nullptr) {
      pl_trainer_.reset(new PiecewiseLinearTreeCPU());
    }
    pl_trainer_->Train(this->train_data_, this->config_, &this->col_sampler_,
                       this->gradients_, this->hessians_,
                       /*is_constant_hessian=*/(this->hessians_ == nullptr),
                       this->data_partition_.get(), tree_ptr);
    cur_depth = 0;
    for (int i = 0; i < tree->num_leaves(); ++i) {
      cur_depth = std::max(cur_depth, tree->leaf_depth(i));
    }
  } else {
    int init_splits = this->ForceSplits(tree_ptr, &left_leaf, &right_leaf, &cur_depth);

    for (int split = init_splits; split < this->config_->num_leaves - 1; ++split) {
      // some initial works before finding best split
      if (this->BeforeFindBestSplit(tree_ptr, left_leaf, right_leaf)) {
        // find best threshold for every feature
        this->FindBestSplits(tree_ptr);
      }
      bool did_split = false;
      while (true) {
        int best_leaf = static_cast<int>(ArrayArgs<SplitInfo>::ArgMax(this->best_split_per_leaf_));
        const SplitInfo& best_leaf_SplitInfo = this->best_split_per_leaf_[best_leaf];
        // !(gain > 0): a NaN gain (from non-finite gradients) is not a positive gain either; SplitInfo ranks it as
        // kMinScore, so it can still win ArgMax over a leaf without any split candidate
        if (!(best_leaf_SplitInfo.gain > 0.0)) {
          Log::Warning("No further splits with positive gain, best gain: %f", best_leaf_SplitInfo.gain);
          break;
        }
        if (this->Split(tree_ptr, best_leaf, &left_leaf, &right_leaf)) {
          did_split = true;
          break;
        }
        this->best_split_per_leaf_[best_leaf].gain = kMinScore;
      }
      if (!did_split) {
        break;
      }
      cur_depth = std::max(cur_depth, tree->leaf_depth(left_leaf));
    }
  }

  if (this->config_->post_prune_gamma > 0.0 && tree->num_leaves() > 1) {
    const int orig_num_leaves = tree->num_leaves();
    std::vector<int> old_to_new_leaf;
    const int pruned = tree->PostPrune(this->config_->post_prune_gamma, &old_to_new_leaf);
    if (pruned > 0) {
      this->data_partition_->MergeLeaves(orig_num_leaves, tree->num_leaves(), old_to_new_leaf);
      cur_depth = 0;
      for (int i = 0; i < tree->num_leaves(); ++i) {
        cur_depth = std::max(cur_depth, tree->leaf_depth(i));
      }
    }
  }

  bool has_nan = false;
  if (any_nan_) {
    for (int i = 0; i < tree->num_leaves() - 1 ; ++i) {
      if (contains_nan_[tree_ptr->split_feature_inner(i)]) {
        has_nan = true;
        break;
      }
    }
  }

  GetLeafMap(tree_ptr);

  const bool skip_first_linear = is_first_tree && !this->config_->linear_split_gain;
  // Fit linear leaves on the original unquantized gradients and hessians (matching CUDA and Metal):
  // BeforeTrain() redirects this->gradients_/this->hessians_ to quantized buffers for histogram split finding.
  if (has_nan) {
    CalculateLinear<true>(tree_ptr, nullptr, gradients, hessians, skip_first_linear);
  } else {
    CalculateLinear<false>(tree_ptr, nullptr, gradients, hessians, skip_first_linear);
  }

  Log::Debug("Trained a tree with leaves = %d and depth = %d", tree->num_leaves(), cur_depth);
  return tree.release();
}

template <typename TREE_LEARNER_TYPE>
Tree* LinearTreeLearner<TREE_LEARNER_TYPE>::FitByExistingTree(const Tree* old_tree, const score_t* gradients, const score_t *hessians) const {
  auto tree = TREE_LEARNER_TYPE::FitByExistingTree(old_tree, gradients, hessians);
  if (!old_tree->is_linear()) {
    // a linear model's constant (no-split) trees are plain trees: they have
    // no per-leaf feature lists, so refit them like any plain tree
    return tree;
  }
  bool has_nan = false;
  if (any_nan_) {
    for (int i = 0; i < tree->num_leaves() - 1 ; ++i) {
      const int inner_feature = this->train_data_->InnerFeatureIndex(tree->split_feature(i));
      if (inner_feature >= 0 && contains_nan_[inner_feature]) {
        has_nan = true;
        break;
      }
    }
  }
  GetLeafMap(tree);
  if (has_nan) {
    CalculateLinear<true>(tree, old_tree, gradients, hessians, false);
  } else {
    CalculateLinear<false>(tree, old_tree, gradients, hessians, false);
  }
  return tree;
}

template <typename TREE_LEARNER_TYPE>
Tree* LinearTreeLearner<TREE_LEARNER_TYPE>::FitByExistingTree(const Tree* old_tree, const std::vector<int>& leaf_pred,
                                           const score_t* gradients, const score_t *hessians) const {
  this->data_partition_->ResetByLeafPred(leaf_pred, old_tree->num_leaves());
  return LinearTreeLearner::FitByExistingTree(old_tree, gradients, hessians);
}

template <typename TREE_LEARNER_TYPE>
void LinearTreeLearner<TREE_LEARNER_TYPE>::GetLeafMap(Tree* tree) const {
  const int num_leaves = tree->num_leaves();
  const data_size_t* const ind = this->data_partition_->indices();
  int* const leaf_map_ptr = leaf_map_.data();
  if (this->num_data_ >= 65536) {
#pragma omp parallel num_threads(OMP_NUM_THREADS())
    {
#pragma omp for schedule(static)
      for (data_size_t i = 0; i < this->num_data_; ++i) {
        leaf_map_ptr[i] = -1;
      }
      // map data to leaf number
#pragma omp for schedule(dynamic)
      for (int i = 0; i < num_leaves; ++i) {
        const data_size_t idx = this->data_partition_->leaf_begin(i);
        const data_size_t cnt = this->data_partition_->leaf_count(i);
        const data_size_t* const leaf_ind = ind + idx;
        for (data_size_t j = 0; j < cnt; ++j) {
          leaf_map_ptr[leaf_ind[j]] = i;
        }
      }
    }
  } else {
    std::fill_n(leaf_map_ptr, this->num_data_, -1);
    // map data to leaf number
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(dynamic) if (num_leaves > 1 && OMP_NUM_THREADS() > 1)
    for (int i = 0; i < num_leaves; ++i) {
      const data_size_t idx = this->data_partition_->leaf_begin(i);
      const data_size_t cnt = this->data_partition_->leaf_count(i);
      const data_size_t* const leaf_ind = ind + idx;
      for (data_size_t j = 0; j < cnt; ++j) {
        leaf_map_ptr[leaf_ind[j]] = i;
      }
    }
  }
}


template<typename TREE_LEARNER_TYPE>
template <bool HAS_NAN>
void LinearTreeLearner<TREE_LEARNER_TYPE>::CalculateLinear(Tree* tree, const Tree* old_tree, const score_t* gradients,
                                                           const score_t* hessians, bool is_first_tree) const {
  const bool is_refit = old_tree != nullptr;
  tree->SetIsLinear(true);
  const int num_leaves = tree->num_leaves();
  const int num_threads = OMP_NUM_THREADS();
  if (is_first_tree) {
    for (int leaf_num = 0; leaf_num < num_leaves; ++leaf_num) {
      tree->SetLeafConst(leaf_num, tree->LeafOutput(leaf_num));
    }
    return;
  }

  // calculate coefficients using the method described in Eq 3 of https://arxiv.org/abs/1802.05640
  // the coefficients vector is given by
  // - (X_T * H * X + lambda) ^ (-1) * (X_T * g)
  // where:
  // X is the matrix where the first column is the feature values and the second is all ones,
  // H is the diagonal matrix of the hessian,
  // lambda is the diagonal matrix with diagonal entries equal to the regularisation term linear_lambda
  // g is the vector of gradients
  // the subscript _T denotes the transpose

  // Build per-leaf feature lists, flat raw-data pointer table, and packed [XTg | XTHX] offsets,
  // reusing vector capacity across trees to avoid per-tree heap reallocations.
  leaf_features_.resize(num_leaves);
  if (is_refit) {
    leaf_old_coeff_idx_.resize(num_leaves);
  }
  leaf_meta_.resize(num_leaves);
  flat_raw_data_ptrs_.clear();

  std::vector<int> raw_features;
  size_t max_num_features = 0;
  size_t total_leaf_doubles = 0;
  size_t max_leaf_doubles = 0;
  for (int i = 0; i < num_leaves; ++i) {
    if (is_refit) {
      raw_features = tree->LeafFeatures(i);
    } else {
      raw_features = tree->branch_features(i);
    }
    std::sort(raw_features.begin(), raw_features.end());
    auto new_end = std::unique(raw_features.begin(), raw_features.end());
    raw_features.erase(new_end, raw_features.end());

    auto& numerical_features = leaf_features_[i];
    numerical_features.clear();
    if (is_refit) {
      leaf_old_coeff_idx_[i].clear();
    }
    for (size_t j = 0; j < raw_features.size(); ++j) {
      const int feat = this->train_data_->InnerFeatureIndex(raw_features[j]);
      // feat may be -1 when a feature from the original model is absent from the refit dataset
      // (e.g. constant-valued feature filtered out during Dataset construction); skip it
      if (feat < 0) continue;
      auto bin_mapper = this->train_data_->FeatureBinMapper(feat);
      if (bin_mapper->bin_type() == BinType::NumericalBin) {
        numerical_features.push_back(feat);
        if (is_refit) {
          leaf_old_coeff_idx_[i].push_back(static_cast<int>(j));
        }
        flat_raw_data_ptrs_.push_back(this->train_data_->raw_index(feat));
      }
    }
    const size_t num_feat = numerical_features.size();
    leaf_meta_[i].num_feat = static_cast<int>(num_feat);
    leaf_meta_[i].buf_offset = total_leaf_doubles;
    const size_t dim = num_feat + 1;
    const size_t leaf_doubles = dim + dim * (dim + 1) / 2;
    total_leaf_doubles += leaf_doubles;
    if (num_feat > max_num_features) {
      max_num_features = num_feat;
    }
    if (leaf_doubles > max_leaf_doubles) {
      max_leaf_doubles = leaf_doubles;
    }
  }
  {
    const float* const* const raw_base = flat_raw_data_ptrs_.data();
    size_t ptr_offset = 0;
    for (int i = 0; i < num_leaves; ++i) {
      leaf_meta_[i].raw_ptrs = raw_base + ptr_offset;
      ptr_offset += static_cast<size_t>(leaf_meta_[i].num_feat);
    }
  }

  // Each thread sums its rows into its own X^T H X and X^T g, and the per-thread sums are added
  // afterwards: the floating-point grouping follows the thread count. deterministic=true promises
  // the same model for any num_threads, so it sums all rows on one thread.
  const bool parallel_rows = (this->num_data_ > 1024) && !this->config_->deterministic && (num_threads > 1);
  const int alloc_threads = parallel_rows ? num_threads : 1;

  // The per-thread normal-equation buffers were sized for the thread count at InitLinear; a
  // prediction on the same process (whose own num_threads sets the process-wide count) can raise
  // it before the next iteration. Grow lazily and retain capacity across trees.
  if (static_cast<int>(normal_eq_by_thread_.size()) < alloc_threads) {
    normal_eq_by_thread_.resize(alloc_threads);
  }
  thread_buf_ptrs_.resize(alloc_threads);
  // Pad by 8 doubles (64 bytes) so adjacent thread allocations never share a cache line.
  const size_t required_doubles = total_leaf_doubles + 8;
  for (int t = 0; t < alloc_threads; ++t) {
    if (normal_eq_by_thread_[t].size() < required_doubles) {
      normal_eq_by_thread_[t].resize(required_doubles);
    }
    thread_buf_ptrs_[t] = normal_eq_by_thread_[t].data();
  }
  if constexpr (HAS_NAN) {
    if (static_cast<int>(num_nonzero_by_thread_.size()) < alloc_threads) {
      num_nonzero_by_thread_.resize(alloc_threads);
    }
    thread_nonzero_ptrs_.resize(alloc_threads);
    const size_t required_ints = static_cast<size_t>(num_leaves) + 16;
    for (int t = 0; t < alloc_threads; ++t) {
      if (num_nonzero_by_thread_[t].size() < required_ints) {
        num_nonzero_by_thread_[t].resize(required_ints);
      }
      thread_nonzero_ptrs_[t] = num_nonzero_by_thread_[t].data();
    }
  }

  const int* const leaf_map_ptr = leaf_map_.data();
  const LeafMeta* const leaf_meta_ptr = leaf_meta_.data();
  double* const* const thread_bufs = thread_buf_ptrs_.data();
  int* const* const thread_nonzeros = HAS_NAN ? thread_nonzero_ptrs_.data() : nullptr;

  const double shrinkage = tree->shrinkage();
  const double decay_rate = this->config_->refit_decay_rate;
  const double linear_lambda = this->config_->linear_lambda;
  const double max_delta_step =
      LinearLeafSolver::EffectiveLinearMaxDeltaStep(*this->config_, this->refit_ignore_auto_max_delta_step_);
  const double min_sum_hessian = this->config_->min_sum_hessian_in_leaf;
  const double learning_rate = this->config_->learning_rate;
  const bool use_hessian_prior =
      !this->share_state_->is_constant_hessian &&
      !LinearLeafSolver::IsFixedHessianObjective(this->config_->objective);
  const double* const feature_scales_ptr =
      feature_robust_scales_.empty() ? nullptr : feature_robust_scales_.data();
  const int num_feature_scales = static_cast<int>(feature_robust_scales_.size());
  const std::vector<int> empty_old_coeff_idx;

  auto accumulate_row = [&](int i, double* my_buf, int* my_nonzero, double* curr_row) {
    const int leaf_num = leaf_map_ptr[i];
    if (leaf_num < 0) {
      return;
    }
    const LeafMeta& meta = leaf_meta_ptr[leaf_num];
    const int num_feat = meta.num_feat;
    const float* const* const feat_ptrs = meta.raw_ptrs;
    double* const leaf_xtg = my_buf + meta.buf_offset;
    double* const leaf_xthx = leaf_xtg + num_feat + 1;
    const double h_d = static_cast<double>(static_cast<float>(hessians[i]));
    const double g_d = static_cast<double>(static_cast<float>(gradients[i]));
    int* const nz_ptr = HAS_NAN ? (my_nonzero + leaf_num) : nullptr;
    switch (num_feat) {
      case 0: AccumulateRowFixed<0, HAS_NAN>(i, feat_ptrs, g_d, h_d, leaf_xtg, leaf_xthx, nz_ptr); return;
      case 1: AccumulateRowFixed<1, HAS_NAN>(i, feat_ptrs, g_d, h_d, leaf_xtg, leaf_xthx, nz_ptr); return;
      case 2: AccumulateRowFixed<2, HAS_NAN>(i, feat_ptrs, g_d, h_d, leaf_xtg, leaf_xthx, nz_ptr); return;
      case 3: AccumulateRowFixed<3, HAS_NAN>(i, feat_ptrs, g_d, h_d, leaf_xtg, leaf_xthx, nz_ptr); return;
      case 4: AccumulateRowFixed<4, HAS_NAN>(i, feat_ptrs, g_d, h_d, leaf_xtg, leaf_xthx, nz_ptr); return;
      case 5: AccumulateRowFixed<5, HAS_NAN>(i, feat_ptrs, g_d, h_d, leaf_xtg, leaf_xthx, nz_ptr); return;
      case 6: AccumulateRowFixed<6, HAS_NAN>(i, feat_ptrs, g_d, h_d, leaf_xtg, leaf_xthx, nz_ptr); return;
      case 7: AccumulateRowFixed<7, HAS_NAN>(i, feat_ptrs, g_d, h_d, leaf_xtg, leaf_xthx, nz_ptr); return;
      case 8: AccumulateRowFixed<8, HAS_NAN>(i, feat_ptrs, g_d, h_d, leaf_xtg, leaf_xthx, nz_ptr); return;
      case 9: AccumulateRowFixed<9, HAS_NAN>(i, feat_ptrs, g_d, h_d, leaf_xtg, leaf_xthx, nz_ptr); return;
      case 10: AccumulateRowFixed<10, HAS_NAN>(i, feat_ptrs, g_d, h_d, leaf_xtg, leaf_xthx, nz_ptr); return;
      default: break;
    }
    if constexpr (HAS_NAN) {
      for (int feat = 0; feat < num_feat; ++feat) {
        const float val = feat_ptrs[feat][i];
        if (!std::isfinite(val)) {
          return;
        }
        curr_row[feat] = static_cast<double>(val);
      }
      // complete rows of a leaf with linear features; a leaf without any (only categorical
      // features on its path) keeps a count of 0 and so the constant fallback below, as
      // before complete rows were counted (and as LightGBM, which counts feature values)
      if (num_feat > 0) {
        *nz_ptr += 1;
      }
    } else {
      for (int feat = 0; feat < num_feat; ++feat) {
        curr_row[feat] = static_cast<double>(feat_ptrs[feat][i]);
      }
    }
    curr_row[num_feat] = 1.0;
    AccumulateRowNormalEq(num_feat + 1, g_d, h_d, curr_row, leaf_xtg, leaf_xthx);
  };

  const int min_rows = this->config_->min_data_in_leaf;
  const bool plain_leaves_constant = LinearLeafSolver::PlainLeavesKeepConstant(old_tree, this->config_->lambda_l1);
  double tree_mean_h = 0.0;
  auto solve_leaf = [&](int leaf_num, int total_nonzero, const double* leaf_xtg, const double* leaf_xthx) {
    const int num_feat = leaf_meta_ptr[leaf_num].num_feat;
    if (LinearLeafSolver::KeepsConstant(num_feat, total_nonzero, min_rows, old_tree, leaf_num,
                                        plain_leaves_constant)) {
      if (is_refit) {
        LinearLeafSolver::StoreRefitConstant(
            tree, *old_tree, leaf_num, leaf_features_[leaf_num], leaf_old_coeff_idx_[leaf_num], this->train_data_,
            decay_rate);
      } else {
        tree->SetLeafConst(leaf_num, tree->LeafOutput(leaf_num));
      }
      return;
    }
    LinearLeafSolver::SolveOptions solve_opts;
    solve_opts.stabilize = true;
    solve_opts.use_hessian_prior = use_hessian_prior;
    solve_opts.leaf_count = total_nonzero;
    solve_opts.tree_mean_h = tree_mean_h;
    solve_opts.max_delta_step = max_delta_step;
    solve_opts.min_sum_hessian = min_sum_hessian;
    solve_opts.learning_rate = learning_rate;
    solve_opts.feature_scales = feature_scales_ptr;
    solve_opts.num_feature_scales = num_feature_scales;
    solve_opts.old_tree = old_tree;
    // Device-agnostic solve + store (shared with the CUDA tree learner).
    LinearLeafSolver::SolveAndStore(
        tree, leaf_num, num_feat, leaf_xthx, leaf_xtg,
        leaf_features_[leaf_num], this->train_data_, linear_lambda,
        is_refit, decay_rate, shrinkage,
        is_refit ? leaf_old_coeff_idx_[leaf_num] : empty_old_coeff_idx,
        solve_opts);
  };

  constexpr size_t kStackRowCap = 64;
  constexpr size_t kStackAggCap = 512;

  if (parallel_rows) {
    const bool need_heap_row = (max_num_features + 1) > kStackRowCap;
    const bool need_heap_agg = max_leaf_doubles > kStackAggCap;
    if (need_heap_row) {
      if (static_cast<int>(row_scratch_by_thread_.size()) < num_threads) {
        row_scratch_by_thread_.resize(num_threads);
      }
      const size_t req = max_num_features + 9;
      for (int t = 0; t < num_threads; ++t) {
        if (row_scratch_by_thread_[t].size() < req) {
          row_scratch_by_thread_[t].resize(req);
        }
      }
    }
    if (need_heap_agg) {
      if (static_cast<int>(agg_scratch_by_thread_.size()) < num_threads) {
        agg_scratch_by_thread_.resize(num_threads);
      }
      const size_t req = max_leaf_doubles + 8;
      for (int t = 0; t < num_threads; ++t) {
        if (agg_scratch_by_thread_[t].size() < req) {
          agg_scratch_by_thread_[t].resize(req);
        }
      }
    }

    int actual_threads = 1;
    OMP_INIT_EX();
#pragma omp parallel num_threads(num_threads)
    {
      const int tid = omp_get_thread_num();
      if (tid == 0) {
#ifdef _OPENMP
        actual_threads = omp_get_num_threads();
#else
        actual_threads = 1;
#endif
      }
      double* const my_buf = thread_bufs[tid];
      std::fill_n(my_buf, total_leaf_doubles, 0.0);
      int* const my_nonzero = HAS_NAN ? thread_nonzeros[tid] : nullptr;
      if constexpr (HAS_NAN) {
        std::fill_n(my_nonzero, num_leaves, 0);
      }

      double stack_row[kStackRowCap];
      double* const curr_row = need_heap_row ? row_scratch_by_thread_[tid].data() : stack_row;

#pragma omp for schedule(static)
      for (int i = 0; i < this->num_data_; ++i) {
        accumulate_row(i, my_buf, my_nonzero, curr_row);
      }
      // Implicit barrier at end of #pragma omp for guarantees all per-thread
      // normal-equation buffers and actual_threads are ready for reduction.
#pragma omp single
      {
        std::vector<double> leaf_h_vec(static_cast<size_t>(num_leaves), 0.0);
        std::vector<int> leaf_c_vec(static_cast<size_t>(num_leaves), 0);
        for (int leaf_num = 0; leaf_num < num_leaves; ++leaf_num) {
          int cnt = 0;
          if constexpr (HAS_NAN) {
            for (int t = 0; t < actual_threads; ++t) {
              cnt += thread_nonzeros[t][leaf_num];
            }
          } else {
            cnt = this->data_partition_->leaf_count(leaf_num);
          }
          leaf_c_vec[static_cast<size_t>(leaf_num)] = cnt;
          if (cnt <= 0) continue;
          const LeafMeta& meta = leaf_meta_ptr[leaf_num];
          const size_t dim = static_cast<size_t>(meta.num_feat) + 1;
          const size_t last_diag = meta.buf_offset + dim + dim * (dim + 1) / 2 - 1;
          double leaf_h = 0.0;
          for (int t = 0; t < actual_threads; ++t) {
            leaf_h += thread_bufs[t][last_diag];
          }
          leaf_h_vec[static_cast<size_t>(leaf_num)] = leaf_h;
        }
        tree_mean_h = LinearLeafSolver::ComputeTreeMeanHessian(
            num_leaves, leaf_h_vec.data(), leaf_c_vec.data());
      }

      double stack_agg[kStackAggCap];
      double* const agg_buf = need_heap_agg ? agg_scratch_by_thread_[tid].data() : stack_agg;

      // Single-barrier loop-inverted thread reduction fused with per-leaf solve:
      // exact tid = 0..actual_threads-1 summation order with L1-resident agg_buf.
#pragma omp for schedule(static)
      for (int leaf_num = 0; leaf_num < num_leaves; ++leaf_num) {
        OMP_LOOP_EX_BEGIN();
        int total_nonzero = 0;
        if constexpr (HAS_NAN) {
          for (int t = 0; t < actual_threads; ++t) {
            total_nonzero += thread_nonzeros[t][leaf_num];
          }
        } else {
          total_nonzero = this->data_partition_->leaf_count(leaf_num);
        }
        const LeafMeta& meta = leaf_meta_ptr[leaf_num];
        const int num_feat = meta.num_feat;
        if (LinearLeafSolver::KeepsConstant(num_feat, total_nonzero, min_rows, old_tree, leaf_num,
                                            plain_leaves_constant)) {
          solve_leaf(leaf_num, total_nonzero, nullptr, nullptr);
        } else {
          const size_t offset = meta.buf_offset;
          const size_t dim = static_cast<size_t>(num_feat) + 1;
          const size_t leaf_doubles = dim + dim * (dim + 1) / 2;
          if (actual_threads == 1) {
            const double* const leaf_xtg = thread_bufs[0] + offset;
            solve_leaf(leaf_num, total_nonzero, leaf_xtg, leaf_xtg + dim);
          } else {
            const double* const src0 = thread_bufs[0] + offset;
            std::memcpy(agg_buf, src0, leaf_doubles * sizeof(double));
            for (int t = 1; t < actual_threads; ++t) {
              AddDoubleArrays(agg_buf, thread_bufs[t] + offset, leaf_doubles);
            }
            solve_leaf(leaf_num, total_nonzero, agg_buf, agg_buf + dim);
          }
        }
        OMP_LOOP_EX_END();
      }
    }
    OMP_THROW_EX();
  } else {
    double* const my_buf = thread_bufs[0];
    std::fill_n(my_buf, total_leaf_doubles, 0.0);
    int* const my_nonzero = HAS_NAN ? thread_nonzeros[0] : nullptr;
    if constexpr (HAS_NAN) {
      std::fill_n(my_nonzero, num_leaves, 0);
    }

    double stack_row[kStackRowCap];
    std::vector<double> heap_row;
    double* curr_row = stack_row;
    if (max_num_features + 1 > kStackRowCap) {
      heap_row.resize(max_num_features + 1);
      curr_row = heap_row.data();
    }
    for (int i = 0; i < this->num_data_; ++i) {
      accumulate_row(i, my_buf, my_nonzero, curr_row);
    }

    {
      std::vector<double> leaf_h_vec(static_cast<size_t>(num_leaves), 0.0);
      std::vector<int> leaf_c_vec(static_cast<size_t>(num_leaves), 0);
      for (int leaf_num = 0; leaf_num < num_leaves; ++leaf_num) {
        const int cnt = HAS_NAN ? my_nonzero[leaf_num]
                                : this->data_partition_->leaf_count(leaf_num);
        leaf_c_vec[static_cast<size_t>(leaf_num)] = cnt;
        if (cnt <= 0) continue;
        const LeafMeta& meta = leaf_meta_ptr[leaf_num];
        const size_t dim = static_cast<size_t>(meta.num_feat) + 1;
        const size_t last_diag = meta.buf_offset + dim + dim * (dim + 1) / 2 - 1;
        leaf_h_vec[static_cast<size_t>(leaf_num)] = my_buf[last_diag];
      }
      tree_mean_h = LinearLeafSolver::ComputeTreeMeanHessian(
          num_leaves, leaf_h_vec.data(), leaf_c_vec.data());
    }

    OMP_INIT_EX();
#pragma omp parallel for num_threads(num_threads) schedule(static) if (num_leaves > 1 && num_threads > 1)
    for (int leaf_num = 0; leaf_num < num_leaves; ++leaf_num) {
      OMP_LOOP_EX_BEGIN();
      const int total_nonzero = HAS_NAN ? my_nonzero[leaf_num]
                                        : this->data_partition_->leaf_count(leaf_num);
      const LeafMeta& meta = leaf_meta_ptr[leaf_num];
      const size_t offset = meta.buf_offset;
      const size_t dim = static_cast<size_t>(meta.num_feat) + 1;
      const double* const leaf_xtg = my_buf + offset;
      solve_leaf(leaf_num, total_nonzero, leaf_xtg, leaf_xtg + dim);
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }
}

template void LinearTreeLearner<SerialTreeLearner>::Init(const Dataset* train_data, bool is_constant_hessian);
template void LinearTreeLearner<SerialTreeLearner>::InitLinear(const Dataset* train_data, const int max_leaves);
template void LinearTreeLearner<SerialTreeLearner>::ResetConfig(const Config* config);
template void LinearTreeLearner<SerialTreeLearner>::ResetTrainingData(const Dataset* train_data, bool is_constant_hessian);
template Tree* LinearTreeLearner<SerialTreeLearner>::Train(const score_t* gradients, const score_t *hessians, bool is_first_tree);
template Tree* LinearTreeLearner<SerialTreeLearner>::FitByExistingTree(const Tree* old_tree, const score_t* gradients, const score_t *hessians) const;
template Tree* LinearTreeLearner<SerialTreeLearner>::FitByExistingTree(const Tree* old_tree, const std::vector<int>& leaf_pred,
                                           const score_t* gradients, const score_t *hessians) const;

}  // namespace Falcata
