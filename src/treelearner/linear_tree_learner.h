/*!
 * Copyright (c) 2020-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2020-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_LINEAR_TREE_LEARNER_H_
#define FALCATA_SRC_TREELEARNER_LINEAR_TREE_LEARNER_H_

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#include "piecewise_linear_tree.hpp"
#include "serial_tree_learner.h"

namespace Falcata {

template <typename TREE_LEARNER_TYPE>
class LinearTreeLearner: public TREE_LEARNER_TYPE {
 public:
  explicit LinearTreeLearner(const Config* config) : TREE_LEARNER_TYPE(config) {}

  void Init(const Dataset* train_data, bool is_constant_hessian) override;

  void InitLinear(const Dataset* train_data, const int max_leaves) override;

  void ResetConfig(const Config* config) override;

  void ResetTrainingData(const Dataset* train_data, bool is_constant_hessian) override;

  void SetBaggingData(const Dataset* subset, const data_size_t* used_indices, data_size_t num_data) override {
    if (pl_trainer_ != nullptr) {
      pl_trainer_->InvalidateCache();
    }
    TREE_LEARNER_TYPE::SetBaggingData(subset, used_indices, num_data);
  }

  Tree* Train(const score_t* gradients, const score_t *hessians, bool is_first_tree) override;

  /*! \brief Create array mapping dataset to leaf index, used for linear trees */
  void GetLeafMap(Tree* tree) const;

  template<bool HAS_NAN>
  void CalculateLinear(Tree* tree, const Tree* old_tree, const score_t* gradients, const score_t* hessians,
                       bool is_first_tree) const;

  Tree* FitByExistingTree(const Tree* old_tree, const score_t* gradients, const score_t* hessians) const override;

  Tree* FitByExistingTree(const Tree* old_tree, const std::vector<int>& leaf_pred,
                          const score_t* gradients, const score_t* hessians) const override;

  void AddPredictionToScore(const Tree* tree,
                            double* out_score) const override {
    if (!tree->is_linear()) {
      // e.g. the constant tree RF adds for a class it skips: it has no
      // linear leaf model, so leaf_const_ etc. are empty
      TREE_LEARNER_TYPE::AddPredictionToScore(tree, out_score);
      return;
    }
    CHECK_LE(tree->num_leaves(), this->data_partition_->num_leaves());
    bool has_nan = false;
    if (any_nan_) {
      for (int i = 0; i < tree->num_leaves() - 1 ; ++i) {
        // use split_feature because split_feature_inner doesn't work when refitting existing tree
        const int inner_feature = this->train_data_->InnerFeatureIndex(tree->split_feature(i));
        if (inner_feature >= 0 && contains_nan_[inner_feature]) {
          has_nan = true;
          break;
        }
      }
    }
    if (has_nan) {
      AddPredictionToScoreInner<true>(tree, out_score);
    } else {
      AddPredictionToScoreInner<false>(tree, out_score);
    }
  }

  template<bool HAS_NAN>
  void AddPredictionToScoreInner(const Tree* tree, double* out_score) const {
    struct ScoreLeafMeta {
      const float* const* fptrs;
      const double* coeffs;
      double leaf_const;
      double leaf_output;
      int num_feat;
    };
    const int num_leaves = tree->num_leaves();
    std::vector<double> leaf_coeff;
    std::vector<std::size_t> leaf_offsets(num_leaves);
    std::vector<const float*> feat_ptr;
    std::vector<ScoreLeafMeta> leaf_meta(num_leaves);
    for (int leaf_num = 0; leaf_num < num_leaves; ++leaf_num) {
      leaf_meta[leaf_num].leaf_const = tree->LeafConst(leaf_num);
      leaf_meta[leaf_num].leaf_output = tree->LeafOutput(leaf_num);
      leaf_offsets[leaf_num] = leaf_coeff.size();
      const auto& coefficients = tree->LeafCoeffs(leaf_num);
      const auto features = tree->LeafFeaturesInner(leaf_num);
      CHECK_GE(coefficients.size(), features.size());
      leaf_coeff.insert(leaf_coeff.end(), coefficients.begin(), coefficients.begin() + features.size());
      for (int feat : features) {
        feat_ptr.push_back(this->train_data_->raw_index(feat));
      }
      leaf_meta[leaf_num].num_feat = static_cast<int>(features.size());
    }
    const double* const leaf_coeff_base = leaf_coeff.data();
    const float* const* const feat_ptr_base = feat_ptr.data();
    for (int leaf_num = 0; leaf_num < num_leaves; ++leaf_num) {
      const std::size_t offset = leaf_offsets[leaf_num];
      leaf_meta[leaf_num].fptrs = feat_ptr_base + offset;
      leaf_meta[leaf_num].coeffs = leaf_coeff_base + offset;
    }
    const ScoreLeafMeta* const leaf_meta_ptr = leaf_meta.data();
    const int* const leaf_map_ptr = leaf_map_.data();
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (this->num_data_ > 1024)
    for (int i = 0; i < this->num_data_; ++i) {
      const int leaf_num = leaf_map_ptr[i];
      if (leaf_num < 0) {
        continue;
      }
      const ScoreLeafMeta& meta = leaf_meta_ptr[leaf_num];
      double output = meta.leaf_const;
      const int num_feat = meta.num_feat;
      const float* const* const leaf_fptrs = meta.fptrs;
      const double* const leaf_coeffs = meta.coeffs;
      if constexpr (HAS_NAN) {
        bool nan_found = false;
        for (int feat_ind = 0; feat_ind < num_feat; ++feat_ind) {
          const float val = leaf_fptrs[feat_ind][i];
          if (!std::isfinite(val)) {
            nan_found = true;
            break;
          }
          output += val * leaf_coeffs[feat_ind];
        }
        if (nan_found) {
          out_score[i] += meta.leaf_output;
        } else {
          out_score[i] += output;
        }
      } else {
        for (int feat_ind = 0; feat_ind < num_feat; ++feat_ind) {
          output += leaf_fptrs[feat_ind][i] * leaf_coeffs[feat_ind];
        }
        out_score[i] += output;
      }
    }
  }

 protected:
  struct LeafMeta {
    const float* const* raw_ptrs;
    std::size_t buf_offset;
    int num_feat;
  };
  /*! \brief whether numerical features contain any nan values */
  std::vector<int8_t> contains_nan_;
  /*! \brief cached per-inner-feature robust scales for stabilized leaf fits */
  std::vector<double> feature_robust_scales_;
  /*! whether any numerical feature contains a nan value */
  bool any_nan_ = false;
  /*! \brief map dataset to leaves */
  mutable std::vector<int> leaf_map_;
  /*! \brief flat per-thread workspaces packing [XTg | XTHX] contiguously across all leaves */
  mutable std::vector<std::vector<double>> normal_eq_by_thread_;
  mutable std::vector<std::vector<int>> num_nonzero_by_thread_;
  /*! \brief reusable overflow scratch buffers when a leaf exceeds stack capacity */
  mutable std::vector<std::vector<double>> row_scratch_by_thread_;
  /*! \brief split-time piecewise-linear tree grower (GBDT-PL, linear_split_gain=true) */
  std::unique_ptr<PiecewiseLinearTreeCPU> pl_trainer_;
  mutable std::vector<std::vector<double>> agg_scratch_by_thread_;
  /*! \brief reusable per-tree metadata buffers (capacity retained across trees) */
  mutable std::vector<std::vector<int>> leaf_features_;
  mutable std::vector<std::vector<int>> leaf_old_coeff_idx_;
  mutable std::vector<LeafMeta> leaf_meta_;
  mutable std::vector<const float*> flat_raw_data_ptrs_;
  mutable std::vector<double*> thread_buf_ptrs_;
  mutable std::vector<int*> thread_nonzero_ptrs_;
};

}  // namespace Falcata
#endif   // FALCATA_SRC_TREELEARNER_LINEAR_TREE_LEARNER_H_
