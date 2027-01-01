/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_TREE_LEARNER_H_
#define FALCATA_INCLUDE_FALCATA_TREE_LEARNER_H_

#include <Falcata/config.h>
#include <Falcata/meta.h>
#include <Falcata/refit_leaves.h>
#include <Falcata/utils/json11.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace Falcata {

using json11_internal_lightgbm::Json;

/*! \brief forward declaration */
class Tree;
class Dataset;
class Metadata;
class ObjectiveFunction;
struct HistogramStore;

/*!
* \brief Interface for tree learner
*/
class TreeLearner {
 public:
  /*! \brief virtual destructor */
  virtual ~TreeLearner() {}

  /*!
  * \brief Initialize tree learner with training dataset
  * \param train_data The used training data
  * \param is_constant_hessian True if all hessians share the same value
  */
  virtual void Init(const Dataset* train_data, bool is_constant_hessian) = 0;

  /*!
  * \brief Take the histogram memory from a store shared with other learners that train on the same thread, never at
  *        the same time. Call before Init. A learner that ignores this keeps histograms of its own.
  */
  virtual void ShareHistogramStore(std::shared_ptr<HistogramStore> /*store*/) {}

  /*! Initialise some temporary storage, only needed for the linear tree; needs to be a method of TreeLearner since we call it in GBDT::RefitTree */
  virtual void InitLinear(const Dataset* /*train_data*/, const int /*max_leaves*/) {}

  virtual void ResetIsConstantHessian(bool is_constant_hessian) = 0;

  /*! \brief Invalidate cached label/weight-derived state (e.g. after in-place field or objective updates). */
  virtual void ResetTrainFieldDependentState() {}

  /*! \brief Invalidate caches keyed by gradient buffer pointers when gradients are rewritten in place. */
  virtual void InvalidateGradientCaches() {}

  /*! \brief Record persistent row_mult mask so rare-class detection excludes masked-out rows (row_mult == 0). */
  virtual void SetQuantRareClassRowMult(const uint8_t* /*row_mult*/, data_size_t /*num_data*/) {}

  virtual void ResetTrainingData(const Dataset* train_data,
                                 bool is_constant_hessian) = 0;

  /*!
  * \brief Reset tree configs
  * \param config config of tree
  */
  virtual void ResetConfig(const Config* config) = 0;

  /*!
  * \brief Reset boosting_on_gpu_
  * \param boosting_on_gpu flag for boosting on GPU
  */
  virtual void ResetBoostingOnGPU(const bool /*boosting_on_gpu*/) {}

  #ifdef USE_CUDA
  /*!
  * \brief Hand the CUDA tree learner per-1024-row block min/max partials already
  * computed by the objective's GetGradients kernel (cuda_plan key grad_minmax_fuse).
  */
  virtual void SetPrecomputedGradMinMax(
    const score_t* /*grad_min_blocks*/, const score_t* /*grad_max_blocks*/,
    const score_t* /*hess_min_blocks*/, const score_t* /*hess_max_blocks*/,
    const score_t* /*for_gradients*/, const score_t* /*for_hessians*/,
    data_size_t /*num_data*/, int /*num_blocks*/, int /*plane*/) {}
  #endif  // USE_CUDA

  /*! \brief Give the learner of a feature view the labels behind the gradients: those of the training data, not of the
   *         view */
  void SetLabelMetadata(const Metadata* label_metadata) { label_metadata_ = label_metadata; }

  /*!
   * \brief Whether labels set since Init or ResetTrainingData need another histogram layout: with missing labels, vector
   *        leaves hold Hessians of single targets. The caller then calls ResetTrainingData before Train.
   */
  virtual bool LabelsChangeHistogramLayout() { return false; }

  /*!
   * \brief Targets of a vector-leaf tree that have gradients (ObjectiveFunction::TargetHasGradients), for the
   *        random_sample sketch. Empty: all of them.
   */
  void SetTrainableTargets(std::vector<bool> trainable_targets) { trainable_targets_ = std::move(trainable_targets); }

  virtual void SetForcedSplit(const Json* forced_split_json) = 0;

  /*!
  * \brief training tree model on dataset
  * \param gradients The first order gradients
  * \param hessians The second order gradients
  * \param is_first_tree If linear tree learning is enabled, first tree needs to be handled differently
  * \return A trained tree
  */
  virtual Tree* Train(const score_t* gradients, const score_t* hessians, bool is_first_tree) = 0;

  /*! \brief whether the last Train charged splits the hessian ridge of fixed-point quantized training */
  virtual bool QuantHessianRidgeActive() const { return false; }

  /*! \brief whether the following Train calls grow without that ridge */
  virtual void SetQuantHessianRidgeOff(bool /*off*/) {}

  /*! \brief what Train draws from and carries to the next tree: random streams, tree counters, rounding residuals */
  struct DrawState {
    virtual ~DrawState() = default;
  };

  /*! \brief the draw state now; RestoreDrawState with it makes the next Train draw what a Train after this call draws */
  virtual std::unique_ptr<DrawState> SaveDrawState() { return nullptr; }

  virtual void RestoreDrawState(const DrawState* /*state*/) {}

  /*!
  * \brief use an existing tree to fit the new gradients and hessians.
  */
  virtual Tree* FitByExistingTree(const Tree* old_tree, const score_t* gradients, const score_t* hessians) const = 0;

  virtual Tree* FitByExistingTree(const Tree* old_tree, const std::vector<int>& leaf_pred,
                                  const score_t* gradients, const score_t* hessians) const = 0;

  /*!
  * \brief Set bagging data
  * \param subset subset of bagging
  * \param used_indices Used data indices
  * \param num_data Number of used data
  */
  virtual void SetBaggingData(const Dataset* subset,
                              const data_size_t* used_indices,
                              data_size_t num_data) = 0;

  /*!
  * \brief Using last trained tree to predict score then adding to out_score;
  * \param out_score output score
  */
  virtual void AddPredictionToScore(const Tree* tree, double* out_score) const = 0;

  /*!
  * \brief FitByExistingTree for tree tree_index of leaf predictions that several refits share
  */
  virtual Tree* FitBySharedLeaves(const Tree* old_tree, RefitLeaves* leaves, int tree_index,
                                  const score_t* gradients, const score_t* hessians) const {
    CHECK(!leaves->columns.empty());
    return FitByExistingTree(old_tree, leaves->columns[tree_index], gradients, hessians);
  }

  /*!
  * \brief Put the rows of the bag back in bag order, as AddPredictionToScore does on the CUDA learner (the next tree's
  * partition starts from the index order the last one left), for a caller that does not add the last tree's
  * predictions (rf's deferred train score, cuda_plan key rf_lazy_train_score)
  */
  virtual void RestoreBagOrder() {}

  /*! \brief Device per-row leaf map for the most recently trained tree (CUDA learner only; nullptr otherwise). */
  virtual const int* CUDATrainingLeafMap() const { return nullptr; }

  /*! \brief True when CUDA wide column-parallel mtry-only learner is active (p >> n). */
  virtual bool IsWideColParallelMode() const { return false; }

  /*! \brief Reset per-tree learner state (quantizer iteration/residuals, RNG counters)
   *  after the first boosting iteration fails before any tree is committed. */
  virtual void ResetAfterFailedFirstIter() {}

  virtual void RenewTreeOutput(Tree* tree, const ObjectiveFunction* obj, std::function<double(const label_t*, int)> residual_getter,
                               data_size_t total_num_data, const data_size_t* bag_indices, data_size_t bag_cnt, const double* train_score) const = 0;

  virtual void RenewTreeOutputForClass(int /*class_id*/, Tree* tree, const ObjectiveFunction* obj,
                                       std::function<double(const label_t*, int)> residual_getter,
                                       data_size_t total_num_data, const data_size_t* bag_indices,
                                       data_size_t bag_cnt, const double* train_score) const {
    RenewTreeOutput(tree, obj, residual_getter, total_num_data, bag_indices, bag_cnt, train_score);
  }

  /*! \brief Allow leaves with zero active rows during refit leaf renewal (sets them to 0.0 instead of asserting). */
  virtual void SetAllowEmptyLeafRenewal(bool /*allow*/) {}

  /*! \brief Optional active-row mask (0 = excluded, non-zero = included) applied during refit leaf renewal. */
  virtual void SetRenewalRowMask(const uint8_t* /*host_row_mult*/, const uint8_t* /*cuda_row_mult*/) const {}

  /*! \brief Skip host readback inside RenewTreeOutputForClass when caller blends CUDA leaf outputs on device. */
  virtual void SetSkipRenewalHostSync(bool /*skip*/) const {}

  /*! \brief Ignore automatic GBDT max_delta_step during refit of forest members inside merged ensembles. */
  void SetRefitIgnoreAutoMaxDeltaStep(bool ignore) const { refit_ignore_auto_max_delta_step_ = ignore; }

  virtual void RenewTreeOutputVector(Tree* /*tree*/, const ObjectiveFunction* /*obj*/,
                                     const double* /*train_score*/) const {
    Log::Fatal("RenewTreeOutputVector is not implemented for this tree learner.");
  }

  /*!
   * \brief Restrict split search to a subset of raw features (length num_total_features, non-zero = allowed).
   *        Passing an empty vector clears the restriction.
   */
  virtual void SetAllowedFeatures(const std::vector<uint8_t>& /*allowed_raw_mask*/) {}

  /*!
   * \brief Replace binary RF leaf outputs with prior-smoothed Breiman empirical log-odds:
   *        p_hat = (sum_wy + alpha * prior) / (sum_w + alpha), output = log(p_hat / (1 - p_hat)) / sigmoid.
   */
  virtual void RenewTreeOutputBreimanBinary(Tree* /*tree*/,
                                            const label_t* /*labels*/,
                                            const label_t* /*weights*/,
                                            const uint8_t* /*row_mult*/,
                                            double /*prior*/,
                                            double /*alpha*/,
                                            double /*sigmoid*/,
                                            double /*label_w_neg*/,
                                            double /*label_w_pos*/,
                                            data_size_t /*total_num_data*/,
                                            const data_size_t* /*bag_indices*/,
                                            data_size_t /*bag_cnt*/,
                                            const uint8_t* /*cuda_row_mult*/ = nullptr,
                                            const Metadata* /*label_meta_override*/ = nullptr) const {}

  /*!
   * \brief Compute and attach PGBM (Sprangers et al., JMLR 2021) per-leaf delta-method variance
   *        estimates on the just-grown tree using the learner's current leaf partition and gradients/hessians.
   */
  virtual void ComputePGBMLeafVariance(Tree* /*tree*/) const {}

  /*!
   * \brief Synchronize forest-wide CEGB first-use (coupled) feature history from existing trees
   *        (used on model continuation / merge, refit, rollback, and rotating feature views).
   */
  virtual void SyncCEGBUsedFeatures(const std::vector<int>& /*used_real_features*/,
                                    bool /*reset_existing*/) {}

  /*!
   * \brief Override the per-tree ColSampler feature subset for the next Train() call
   *        (used by CPU Ensemble shared_feature_sampling).
   */
  virtual void SetNextTreeFeatureSample(const std::vector<int>& /*used_feature_indices*/) {}

  /*!
   * \brief Set the explicit error-feedback residual slot (e.g. multiclass class_id) for the
   *        next CPU quantized Train() call so skipped classes never cross-contaminate slots.
   */
  virtual void SetNextQuantEfSlot(int /*slot_id*/) {}

  TreeLearner() = default;
  /*! \brief Disable copy */
  TreeLearner& operator=(const TreeLearner&) = delete;
  /*! \brief Disable copy */
  TreeLearner(const TreeLearner&) = delete;

  /*!
  * \brief Create object of tree learner
  * The selected device_type controls the backend independently of config->device_type.
  * Both cpu and cuda backends support full-precision and quantized gradient training
  * (quant_mode=none, stochastic, fixedpoint).
  * \param learner_type Type of tree learner
  * \param device_type Training backend
  * \param config config of tree
  * \param boosting_on_cuda Whether boosting runs on CUDA
  */
  static TreeLearner* CreateTreeLearner(const std::string& learner_type,
                                        const std::string& device_type,
                                        const Config* config,
                                        const bool boosting_on_cuda);

 protected:
  /*! \brief See SetLabelMetadata; nullptr when the labels are those of the learner's own dataset */
  const Metadata* label_metadata_ = nullptr;
  /*! \brief See SetTrainableTargets */
  std::vector<bool> trainable_targets_;
  /*! \brief See SetRefitIgnoreAutoMaxDeltaStep */
  mutable bool refit_ignore_auto_max_delta_step_ = false;
};

}  // namespace Falcata

#endif   // FALCATA_INCLUDE_FALCATA_TREE_LEARNER_H_
