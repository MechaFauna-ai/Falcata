/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_GBDT_H_
#define FALCATA_SRC_BOOSTING_GBDT_H_

#include <Falcata/boosting.h>
#include <Falcata/objective_function.h>
#include <Falcata/prediction_early_stop.h>
#include <Falcata/cuda/vector_cudahost.h>
#include <Falcata/utils/json11.h>
#include <Falcata/utils/threading.h>
#include <Falcata/sample_strategy.h>

#include <string>
#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cuda/cuda_score_updater.hpp"
#include "feature_neutral.hpp"
#include "flat_forest.hpp"
#include "oob_early_stopping.hpp"
#include "score_updater.hpp"

#ifdef USE_METAL
#include "metal/metal_boosting_ops.hpp"
#endif  // USE_METAL

#ifdef USE_CUDA
namespace Falcata {
class CUDAForestTrainer;
class CUDAMulticlassTrainer;
class CUDAOOBLoss;
}  // namespace Falcata
#endif  // USE_CUDA

#ifdef USE_METAL
namespace Falcata {
class MetalMulticlassTrainer;
class MetalRoundTrainer;
}  // namespace Falcata
#endif  // USE_METAL

namespace Falcata {

namespace Compressor {
struct GBDTAccess;
}  // namespace Compressor

using json11_internal_lightgbm::Json;

/*! \brief Shrinkage of a tree: the learning rate, under trees_per_gradient = K > 1 at most 1 / K (a batch of K trees
 *  then moves at most one full step along its average tree) */
inline double BatchedShrinkage(double learning_rate, int trees_per_gradient) {
  return trees_per_gradient > 1 ? std::min(learning_rate, 1.0 / trees_per_gradient) : learning_rate;
}

/*!
* \brief GBDT algorithm implementation. including Training, prediction, bagging.
*/
namespace ModelExport {
struct Exporter;
}  // namespace ModelExport

class GBDT : public GBDTBase {
 public:
  /*! \brief trees_per_gradient > 1: refuse the settings that cannot reuse a batch's gradients or grow identical trees */
  static void CheckTreesPerGradient(const Config& config);

  /*! \brief CheckTreesPerGradient, and what this training holds (row_mult): before a parameter reset commits anything */
  void CheckTreesPerGradientForTraining(const Config& config) const;

  /*! \brief oob_early_stopping_window > 0: refuse an objective without a per-row loss (custom ones included) and
   *  row_mult, before anything is committed */
  void CheckOOBEarlyStopping(const Config& config, const ObjectiveFunction* objective_function) const;

  /*! \brief The rule's state, for a parameter reset that fails half-way to put back */
  const OOBEarlyStopping& oob_early_stopping() const { return oob_early_stopping_; }
  void RestoreOOBEarlyStopping(const OOBEarlyStopping& state);

  /*!
  * \brief Constructor
  */
  GBDT();

  /*!
  * \brief Destructor
  */
  ~GBDT();


  /*!
  * \brief Initialization logic
  * \param gbdt_config Config for boosting
  * \param train_data Training data
  * \param objective_function Training objective function
  * \param training_metrics Training metrics
  */
  void Init(const Config* gbdt_config, const Dataset* train_data,
            const ObjectiveFunction* objective_function,
            const std::vector<const Metric*>& training_metrics) override;

  /*!
  * \brief Traverse the tree of forced splits and check that all indices are less than the number of features.
  */
  void CheckForcedSplitFeatures(const Json& forced_splits) const;

  /*! \brief Parse a forced splits file, failing on malformed JSON or a non-object root */
  static Json ParseForcedSplits(const std::string& content, const std::string& filename);

  /*! \brief Return the model's current monotone_constraints vector. */
  const std::vector<int8_t>& monotone_constraints() const { return monotone_constraints_; }

  /*! \brief Check per-feature config parameters (lengths, categorical monotone constraints, interaction indices). */
  static void CheckPerFeatureParameters(const Config& config, const Dataset& train_data);

  /*! \brief Verify existing trees do not conflict with new monotone_constraints before merging, continuing, or resetting.
  *        Only a constraint that differs from existing_constraints is an error. With warn_if_unchanged, trees that break an
  *        unchanged one give a warning: existing_constraints then come from a model header, which can be out of date
  *        (1.4.0 did not update it in a reset, and merged models take that of their first member). */
  static void CheckMonotoneConstraintsForExistingTrees(
      const std::vector<std::unique_ptr<Tree>>& trees,
      const std::vector<int8_t>& existing_constraints,
      const std::vector<int8_t>& new_constraints,
      bool warn_if_unchanged = false);

  /*!
  * \brief Merge model from other boosting object. Will insert to the front of current boosting object
  * \param other
  */
  void MergeFrom(const Boosting* other) override {
    auto other_gbdt = reinterpret_cast<const GBDT*>(other);
    std::vector<const Tree*> merged_models;
    merged_models.reserve(other_gbdt->models_.size() + models_.size());
    for (const auto& tree : other_gbdt->models_) {
      merged_models.push_back(tree.get());
    }
    for (const auto& tree : models_) {
      merged_models.push_back(tree.get());
    }
    CheckLeafValueDimensions(merged_models);
    CheckMonotoneConstraintsForExistingTrees(
        other_gbdt->models_, other_gbdt->monotone_constraints_, monotone_constraints_, /*warn_if_unchanged=*/true);
    // the merged trees are scored as this model's iterations and over this model's feature vector: a model
    // with another number of trees per iteration would be summed into the wrong outputs, and one with more
    // features would read past the prediction buffer (heap-buffer-overflow)
    if (other_gbdt->num_tree_per_iteration_ != num_tree_per_iteration_) {
      Log::Fatal("Cannot merge a model with %d trees per iteration into one with %d",
                 other_gbdt->num_tree_per_iteration_, num_tree_per_iteration_);
    }
    if (other_gbdt->max_feature_idx_ > max_feature_idx_) {
      Log::Fatal("Cannot merge a model with %d features into one with %d",
                 other_gbdt->max_feature_idx_ + 1, max_feature_idx_ + 1);
    }
    if ((other_gbdt->cat_ctr_pool_ == nullptr) != (cat_ctr_pool_ == nullptr) ||
        (cat_ctr_pool_ != nullptr && *other_gbdt->cat_ctr_pool_ != *cat_ctr_pool_)) {
      Log::Fatal("Cannot merge models with incompatible embedded CatCTR pools");
    }
    if ((other_gbdt->feature_pool_ == nullptr) != (feature_pool_ == nullptr) ||
        (feature_pool_ != nullptr && *other_gbdt->feature_pool_ != *feature_pool_)) {
      Log::Fatal("Cannot merge models with incompatible embedded FeaturePools");
    }
    if ((other_gbdt->oblique_pool_ == nullptr) != (oblique_pool_ == nullptr) ||
        (oblique_pool_ != nullptr && *other_gbdt->oblique_pool_ != *oblique_pool_)) {
      Log::Fatal("Cannot merge models with incompatible embedded oblique pools");
    }
    // also against a custom objective, which has no objective_function_
    const auto is_ordinal = [](const ObjectiveFunction* objective) {
      return objective != nullptr &&
             objective->DescribeOutputTransform().kind == ObjectiveFunction::OutputTransformKind::kOrdinalCDF;
    };
    if (!other_gbdt->models_.empty() && is_ordinal(other_gbdt->objective_function_) != is_ordinal(objective_function_)) {
      Log::Fatal("Cannot merge an ordinal_cdf model with a model of another objective");
    }
    if (!other_gbdt->models_.empty() && other_gbdt->objective_function_ != nullptr && objective_function_ != nullptr) {
      const auto other_t = other_gbdt->objective_function_->DescribeOutputTransform();
      const auto this_t = objective_function_->DescribeOutputTransform();
      if ((other_t.kind == ObjectiveFunction::OutputTransformKind::kNormalize) !=
          (this_t.kind == ObjectiveFunction::OutputTransformKind::kNormalize)) {
        Log::Fatal("Cannot merge models with incompatible objectives '%s' and '%s' "
                   "(incompatible leaf output representation)",
                   other_gbdt->objective_function_->ToString().c_str(), objective_function_->ToString().c_str());
      }
      if ((other_t.kind == ObjectiveFunction::OutputTransformKind::kDistributional) !=
              (this_t.kind == ObjectiveFunction::OutputTransformKind::kDistributional) ||
          (other_t.kind == ObjectiveFunction::OutputTransformKind::kDistributional &&
           other_t.param != this_t.param)) {
        Log::Fatal("Cannot merge models with incompatible objectives '%s' and '%s' "
                   "(distributional family mismatch)",
                   other_gbdt->objective_function_->ToString().c_str(), objective_function_->ToString().c_str());
      }
      if (!objective_function_->HasSameOutputs(*other_gbdt->objective_function_)) {
        Log::Fatal("Cannot merge ordinal_cdf models with different ordinal_thresholds. "
                   "To continue training, use the ordinal_thresholds of the first model.");
      }
    }

    if (!other_gbdt->models_.empty() && !models_.empty() && other_gbdt->average_output_ != average_output_) {
      Log::Fatal("Cannot merge a random forest that averages its trees with a model that adds them; "
                 "merge_boosters does this.");
    }

    // Ensure any pending lazy model_shrink_rate factors are materialized on both boosters before copying trees.
    FlushLazyShrinkage();
    other_gbdt->FlushLazyShrinkage();

    // Preserve forest_tree_scales_ and merged_member_trees_ when prepending another merged model.
    if (!other_gbdt->models_.empty()) {
      if (models_.empty()) {
        forest_tree_scales_ = other_gbdt->forest_tree_scales_;
        merged_member_trees_ = other_gbdt->merged_member_trees_;
      } else if (HasForestTreeScales() && other_gbdt->HasForestTreeScales()) {
        std::vector<ForestTreeScale> combined;
        combined.reserve(other_gbdt->forest_tree_scales_.size() + forest_tree_scales_.size());
        combined.insert(combined.end(), other_gbdt->forest_tree_scales_.begin(),
                        other_gbdt->forest_tree_scales_.end());
        combined.insert(combined.end(), forest_tree_scales_.begin(), forest_tree_scales_.end());
        forest_tree_scales_ = std::move(combined);
        merged_member_trees_.clear();
      } else if (HasMergedMemberTrees() && other_gbdt->HasMergedMemberTrees()) {
        int next_member_id = 0;
        for (const auto& m : other_gbdt->merged_member_trees_) {
          next_member_id = std::max(next_member_id, m.member_id + 1);
        }
        std::vector<MergedMemberTree> combined;
        combined.reserve(other_gbdt->merged_member_trees_.size() + merged_member_trees_.size());
        combined.insert(combined.end(), other_gbdt->merged_member_trees_.begin(),
                        other_gbdt->merged_member_trees_.end());
        for (auto m : merged_member_trees_) {
          m.member_id += next_member_id;
          combined.push_back(m);
        }
        merged_member_trees_ = std::move(combined);
        forest_tree_scales_.clear();
      } else {
        forest_tree_scales_.clear();
        merged_member_trees_.clear();
      }
    }
    // When a summing model (GBDT/DART) continues from an averaging random forest, fold 1 / num_init_iters
    // into each copied forest tree so the initial trees sum to the forest's average instead of its raw sum.
    double init_rf_scale = 1.0;
    const bool continuing_from_rf =
        !average_output_ && other_gbdt->average_output_ && !other_gbdt->models_.empty() &&
        other_gbdt->num_tree_per_iteration_ > 0;
    if (continuing_from_rf) {
      const int other_iters = static_cast<int>(other_gbdt->models_.size()) / other_gbdt->num_tree_per_iteration_;
      if (other_iters > 1) {
        init_rf_scale = 1.0 / static_cast<double>(other_iters);
      }
    }
    // tmp move to other vector
    auto original_models = std::move(models_);
    models_ = std::vector<std::unique_ptr<Tree>>();
    // push model from other first
    for (const auto& tree : other_gbdt->models_) {
      auto new_tree = std::unique_ptr<Tree>(new Tree(*(tree.get())));
      if (init_rf_scale != 1.0) {
        new_tree->Shrinkage(init_rf_scale);
      }
      models_.push_back(std::move(new_tree));
    }
    num_init_iteration_ = static_cast<int>(models_.size()) / num_tree_per_iteration_;
    init_iterations_need_scoring_ = false;
    continued_from_averaged_rf_ = continuing_from_rf && original_models.empty();
    continued_from_init_score_ = false;
    refitted_dropped_init_score_ = false;
    oob_early_stopping_.Shift(num_init_iteration_);
    // push model in current object
    for (const auto& tree : original_models) {
      auto new_tree = std::unique_ptr<Tree>(new Tree(*(tree.get())));
      models_.push_back(std::move(new_tree));
    }
    num_iteration_for_pred_ = static_cast<int>(models_.size()) / num_tree_per_iteration_;
    if (other_gbdt->pgbm_init_var_ > 0.0) {
      pgbm_init_var_ = other_gbdt->pgbm_init_var_;
    }
    ValidateLeafValueDimensions();
    ResetLazyShrinkage();
    InvalidateFlatForest();
    // Other trees were put in front, so the remembered round no longer names the same tree.
    if (QuantRidgeOff()) {
      quant_ridge_off_from_tree_ = 0;
    }
    SyncCEGBUsedFeaturesFromModels(false);
  }

  /*! \brief Reorder a merged model's iterations as ``std::rotate`` does: ``[middle, last)`` moves before ``first``. */
  void RotateIterations(int first, int middle, int last) {
    CHECK(0 <= first && first <= middle && middle <= last && last <= NumberOfTotalModel() / num_tree_per_iteration_);
    CHECK(train_data_ == nullptr);
    FlushLazyShrinkage();
    const auto at = [this](int iter) { return models_.begin() + static_cast<int64_t>(iter) * num_tree_per_iteration_; };
    std::rotate(at(first), at(middle), at(last));
    if (HasForestTreeScales()) {
      const auto scale_at = [this](int iter) {
        return forest_tree_scales_.begin() + static_cast<int64_t>(iter) * num_tree_per_iteration_;
      };
      std::rotate(scale_at(first), scale_at(middle), scale_at(last));
    }
    merged_member_trees_.clear();
    ResetLazyShrinkage();
    InvalidateFlatForest();
  }

  /*! \brief Whether predictions are the mean of the trees (random forest) instead of their sum. */
  bool average_output() const { return average_output_; }

  void SetContinuedFromInitScore(bool continued) override { continued_from_init_score_ = continued; }

  void ShuffleModels(int start_iter, int end_iter) override {
    FlushLazyShrinkage();
    int total_iter = static_cast<int>(models_.size()) / num_tree_per_iteration_;
    start_iter = std::max(0, start_iter);
    if (end_iter <= 0) {
      end_iter = total_iter;
    }
    end_iter = std::min(total_iter, end_iter);
    if (oob_early_stopping_.enabled() && start_iter + 1 < end_iter) {
      // the measured iterations are no longer where they were
      if (train_data_ != nullptr) {
        ResetOOBEarlyStopping();
      } else {
        oob_early_stopping_ = OOBEarlyStopping();
      }
    }
    auto original_models = std::move(models_);
    std::vector<int> indices(total_iter);
    for (int i = 0; i < total_iter; ++i) {
      indices[i] = i;
    }
    // Fixed seed, as in LightGBM: a given model and range always shuffle to the
    // same order, independent of the training seed.
    Random tmp_rand(17);
    for (int i = start_iter; i < end_iter - 1; ++i) {
      int j = tmp_rand.NextShort(i + 1, end_iter);
      std::swap(indices[i], indices[j]);
    }
    models_ = std::vector<std::unique_ptr<Tree>>();
    const auto original_scales = std::move(forest_tree_scales_);
    forest_tree_scales_.clear();
    const auto original_merged_members = std::move(merged_member_trees_);
    merged_member_trees_.clear();
    const bool preserve_merged_forest_members =
        original_merged_members.size() == original_models.size() &&
        !original_merged_members.empty() &&
        std::all_of(original_merged_members.begin(), original_merged_members.end(),
                    [](const MergedMemberTree& e) { return IsForestMemberKind(e.kind); });
    if (!boost_from_average_bias_.empty() &&
        boost_from_average_iter_ >= 0 && boost_from_average_iter_ < total_iter) {
      for (int i = 0; i < total_iter; ++i) {
        if (indices[i] == boost_from_average_iter_) {
          boost_from_average_iter_ = i;
          break;
        }
      }
    }
    for (int i = 0; i < total_iter; ++i) {
      for (int j = 0; j < num_tree_per_iteration_; ++j) {
        int tree_idx = indices[i] * num_tree_per_iteration_ + j;
        if (original_scales.size() == original_models.size()) {
          forest_tree_scales_.push_back(original_scales[tree_idx]);
        }
        if (preserve_merged_forest_members) {
          merged_member_trees_.push_back(original_merged_members[tree_idx]);
        }
        auto new_tree = std::unique_ptr<Tree>(new Tree(*(original_models[tree_idx].get())));
        models_.push_back(std::move(new_tree));
      }
    }
    // The trees changed order, so the remembered round no longer names the same tree.
    if (QuantRidgeOff()) {
      quant_ridge_off_from_tree_ = 0;
    }
    ResetLazyShrinkage();
    InvalidateFlatForest();
  }

  /*!
  * \brief Expose an incoming config to ResetTrainingData and RF::Boosting while Booster::ResetConfig validates
  *        before ResetConfig commits.
  */
  class ScopedPendingResetConfig {
   public:
    ScopedPendingResetConfig(GBDT* gbdt, const Config* target_config)
        : gbdt_(gbdt), prev_(gbdt != nullptr ? gbdt->pending_reset_config_ : nullptr) {
      if (gbdt_ != nullptr) {
        gbdt_->pending_reset_config_ = target_config;
      }
    }
    ~ScopedPendingResetConfig() {
      if (gbdt_ != nullptr) {
        gbdt_->pending_reset_config_ = prev_;
      }
    }
    ScopedPendingResetConfig(const ScopedPendingResetConfig&) = delete;
    ScopedPendingResetConfig& operator=(const ScopedPendingResetConfig&) = delete;

   private:
    GBDT* gbdt_;
    const Config* prev_;
  };

  /*!
  * \brief Reset the training data
  * \param train_data New Training data
  * \param objective_function Training objective function
  * \param training_metrics Training metrics
  */
  void ResetTrainingData(const Dataset* train_data, const ObjectiveFunction* objective_function,
                         const std::vector<const Metric*>& training_metrics) override;

  /*!
  * \brief Reset Boosting Config
  * \param gbdt_config Config for boosting
  */
  void ResetConfig(const Config* gbdt_config) override;

  std::string ParametersAfterReset(const Config& config,
                                   const std::unordered_map<std::string, std::string>& requested) const;
  void CommitDetachedParameters(std::string stored) noexcept {
    loaded_parameter_.swap(stored);
    detached_reset_ = true;
  }

  void SetRowMult(const uint8_t* row_mult, data_size_t num_data) override;

  void SetFeatureViews(const std::vector<const Dataset*>& views) override;

  /*!
  * \brief Adding a validation dataset
  * \param valid_data Validation dataset
  * \param valid_metrics Metrics for validation dataset
  */
  void AddValidDataset(const Dataset* valid_data,
                       const std::vector<const Metric*>& valid_metrics) override;

  /*!
  * \brief Replace the metrics of a validation dataset
  * \param valid_idx Index of the validation dataset
  * \param valid_metrics New metrics, as many as before
  */
  void ResetValidMetrics(int valid_idx, const std::vector<const Metric*>& valid_metrics) override;

  /*!
  * \brief Perform a full training procedure
  * \param snapshot_freq frequency of snapshot
  * \param model_output_path path of model file
  */
  void Train(int snapshot_freq, const std::string& model_output_path) override;

  void RefitTree(const int* tree_leaf_prediction, const size_t nrow, const size_t ncol) override;

  void RefitTreeShared(RefitLeaves* leaves) override;

  /*!
  * \brief Training logic
  * \param gradients nullptr for using default objective, otherwise use self-defined boosting
  * \param hessians nullptr for using default objective, otherwise use self-defined boosting
  * \return True if cannot train any more
  */
  bool TrainOneIter(const score_t* gradients, const score_t* hessians) override;

  bool TryTrainManyItersDecoupled(int num_iters,
                                  bool stop_on_empty_tree,
                                  int* out_completed_iters,
                                  bool* out_produced_empty) override;

  /*! \brief one vector-leaf multi-target boosting iteration: the objective's T
   *  gradient planes feed ONE shared-structure tree with T-vector leaves */
  bool VectorTrainOneIter();

  /*!
  * \brief Rollback one iteration
  */
  void RollbackOneIter() override;

  /*!
  * \brief Rollback to a specific total iteration count, restoring exact tree scales and rebuilding scores once.
  */
  void RollbackToIteration(int target_iteration) override;

  /*!
  * \brief Whether keeping trees past target_iteration alters predictions or stateful objective history.
  */
  bool NeedsPrefixRollback(int target_iteration) const override;

  /*!
  * \brief Whether discarding iterations past target_iteration requires restoring historical tree scales
  *        (model_shrink_rate, active/completed Nesterov phases, or DART normalization).
  */
  virtual bool HasPrefixTreeRescaling(int target_iteration) const;

  /*!
  * \brief Subclass hook for extra per-tree multiplicative prefix restoration in Clone() (e.g. DART).
  */
  virtual bool ComputeExtraPrefixScale(size_t start_model, size_t end_model,
                                       std::vector<double>* out_scales) const {
    (void)start_model;
    (void)end_model;
    (void)out_scales;
    return false;
  }

  /*!
  * \brief Subclass hook called after RefitTrees replaces leaf values to clear extra history.
  */
  virtual void OnRefitClearHistory() {}

  /*!
  * \brief Subclass hook indicating the last committed iteration normalized earlier trees (DART).
  */
  virtual bool HasLastIterDartNormalization() const { return false; }

  /*!
  * \brief Subclass hook to undo DART normalization for iterations >= target_iteration before popping trees.
  */
  virtual void ReverseDartNormalizationForPrefix(int target_iteration) { (void)target_iteration; }

  /*!
  * \brief Subclass hook indicating DART has a pending drop from GetTrainingScore() that must be restored first.
  */
  virtual bool HasPendingDartDrop() const { return false; }

  /*!
  * \brief Subclass hook to undo pending DART drop sign-flip on models_ without touching score updaters.
  */
  virtual void RestorePendingDartDropModels() {}

  /*!
  * \brief Get current iteration
  */
  int GetCurrentIteration() const override { return static_cast<int>(models_.size()) / num_tree_per_iteration_; }

  bool IsTrainingFinished() const override;

  std::vector<int> GetOOBStopIterations() const override { return oob_early_stopping_.stop_iterations(); }

  /*!
  * \brief Get parameters as a JSON string
  */
  std::string GetLoadedParam() const override {
    if (loaded_parameter_.empty()) {
      return std::string("{}");
    }
    auto param_types = Config::ParameterTypes();
    param_types.emplace("trees_per_gradient", "int");  // [no-save], written only when above 1
    param_types.emplace("oob_early_stopping_window", "int");  // the same, above 0
    const auto lines = Common::Split(loaded_parameter_.c_str(), "\n");
    bool first = true;
    bool has_rf_breiman_leaves = false;
    std::stringstream str_buf;
    str_buf << "{";
    for (const auto& line : lines) {
      // a "[name: value]" line; skip anything else rather than index past it. The value may itself contain ':' (a
      // Windows path, host:port in machines, a cuda_plan key:value override): split at the first ": " only -- the old
      // split at every ':' returned "" or a cut value (minus its last character) to Booster.params and refit
      const auto colon = line.find(": ");
      if (line.size() < 4 || line.front() != '[' || line.back() != ']' || colon == std::string::npos || colon < 2) {
        continue;
      }
      const auto param = line.substr(1, colon - 1);
      const auto value_str = line.substr(colon + 2, line.size() - colon - 3);
      if (value_str.empty()) {
        continue;
      }
      // A model without quant_mode (LightGBM's) writes use_quantized_grad's default. Booster.params is passed on to
      // new trainings, where naming the key is a choice of mode (Config::CheckParamConflict): leave the default out.
      if (param == "use_quantized_grad" && value_str == "0" &&
          loaded_parameter_.find("[quant_mode: ") == std::string::npos) {
        continue;
      }
      if (param == "rf_breiman_leaves") {
        has_rf_breiman_leaves = true;
      }
      auto iter = param_types.find(param);
      if (iter == param_types.end()) {
        Log::Warning("Ignoring unrecognized parameter '%s' found in model string.", param.c_str());
        continue;
      }
      std::string param_type = iter->second;
      if (first) {
        first = false;
        str_buf << "\"";
      } else {
        str_buf << ",\"";
      }
      str_buf << param << "\": ";
      if (param_type == "string") {
        // JSON-escaped: a backslash (any Windows path) or a quote made the whole parameter JSON invalid, and Python
        // could not load the model at all
        str_buf << Json(value_str).dump();
      } else if (param_type == "int") {
        int value;
        Common::Atoi(value_str.c_str(), &value);
        str_buf << value;
      } else if (param_type == "double") {
        double value;
        Common::Atof(value_str.c_str(), &value);
        str_buf << value;
      } else if (param_type == "bool") {
        bool value = value_str == "1";
        str_buf << std::boolalpha << value;
      } else if (param_type.substr(0, 6) == "vector") {
        str_buf << "[";
        if (param_type.substr(7, 6) == "string") {
          const auto parts = Common::Split(value_str.c_str(), ",");
          for (size_t i = 0; i < parts.size(); ++i) {
            str_buf << (i > 0 ? "," : "") << Json(parts[i]).dump();
          }
        } else {
          str_buf << value_str;
        }
        str_buf << "]";
      }
    }
    // A pre-1.4 / LightGBM binary RF model file has no [rf_breiman_leaves: ...] entry because it used
    // 1-step Newton leaves. Expose rf_breiman_leaves: false so refit() / refit_many() preserve those
    // leaves instead of auto-enabling Breiman leaves when re-parsing Booster.params.
    if (!has_rf_breiman_leaves &&
        (average_output_ || loaded_parameter_.find("[boosting: rf]") != std::string::npos)) {
      if (first) {
        first = false;
        str_buf << "\"";
      } else {
        str_buf << ",\"";
      }
      str_buf << "rf_breiman_leaves\": false";
    }
    str_buf << "}";
    return str_buf.str();
  }

  /*!
  * \brief Can use early stopping for prediction or not
  * \return True if cannot use early stopping for prediction
  */
  bool NeedAccuratePrediction() const override {
    if (objective_function_ == nullptr) {
      return true;
    } else {
      return objective_function_->NeedAccuratePrediction();
    }
  }

  /*!
  * \brief Get evaluation result at data_idx data
  * \param data_idx 0: training data, 1: 1st validation data
  * \return evaluation result
  */
  std::vector<double> GetEvalAt(int data_idx) const override;

  /*!
  * \brief Get current training score
  * \param out_len length of returned score
  * \return training score
  */
  const double* GetTrainingScore(int64_t* out_len) override;

  /*!
  * \brief Get size of prediction at data_idx data
  * \param data_idx 0: training data, 1: 1st validation data
  * \return The size of prediction
  */
  int64_t GetNumPredictAt(int data_idx) const override {
    CHECK(data_idx >= 0 && data_idx <= static_cast<int>(valid_score_updater_.size()));
    data_size_t num_data = train_data_->num_data();
    if (data_idx > 0) {
      num_data = valid_score_updater_[data_idx - 1]->num_data();
    }
    return static_cast<int64_t>(num_data) * num_class_;
  }

  /*!
  * \brief Get prediction result at data_idx data
  * \param data_idx 0: training data, 1: 1st validation data
  * \param result used to store prediction result, should allocate memory before call this function
  * \param out_len length of returned score
  */
  void GetPredictAt(int data_idx, double* out_result, int64_t* out_len) override;

  /*!
  * \brief Get raw (pre-ConvertOutput) score pointer for a validation dataset
  * \param valid_idx 0-based validation dataset index
  * \param out_len length of returned score array
  * \return pointer to raw validation scores (host memory for CPU boosting)
  */
  const double* GetValidRawScore(int valid_idx, int64_t* out_len) const {
    CHECK(!boosting_on_gpu_);
    CHECK(valid_idx >= 0 && valid_idx < static_cast<int>(valid_score_updater_.size()));
    const data_size_t num_data = valid_score_updater_[valid_idx]->num_data();
    *out_len = static_cast<int64_t>(num_data) * NumOutputPerIteration();
    return valid_score_updater_[valid_idx]->score();
  }

  /*! \brief Copy raw (pre-ConvertOutput) validation scores to host vector (supports both CPU and CUDA). */
  void CopyValidRawScores(int valid_idx, std::vector<double>* out_scores) const;

  /*! \brief Restrict the underlying tree learner to a subset of raw features (empty clears restriction). */
  virtual void SetAllowedFeatures(const std::vector<uint8_t>& allowed_raw_mask);

  /*! \brief TreeLearner::ShareHistogramStore for the learner that Init creates. Call before Init. */
  void ShareHistogramStore(std::shared_ptr<HistogramStore> store) { histogram_store_ = std::move(store); }

  /*! \brief Provide per-tree ColSampler samples for the next TrainOneIter (used by shared_feature_sampling on CPU). */
  void SetNextIterSharedFeatureSamples(const std::vector<std::vector<int>>& per_tree_samples) {
    next_iter_shared_feature_samples_ = per_tree_samples;
  }

  /*!
  * \brief Get number of prediction for one data
  * \param start_iteration Start index of the iteration to predict
  * \param num_iteration number of used iterations
  * \param is_pred_leaf True if predicting leaf index
  * \param is_pred_contrib True if predicting feature contribution
  * \return number of prediction
  */
  inline int NumPredictOneRow(int start_iteration, int num_iteration, bool is_pred_leaf, bool is_pred_contrib) const override {
    return static_cast<int>(NumPredictOneRow64(start_iteration, num_iteration, is_pred_leaf, is_pred_contrib, false));
  }

  inline int64_t NumPredictOneRow64(int start_iteration, int num_iteration, bool is_pred_leaf,
                                     bool is_pred_contrib, bool is_pred_interactions = false) const override {
    int64_t num_pred_in_one_row = num_class_;
    if (is_pred_leaf) {
      num_pred_in_one_row = num_tree_per_iteration_;
      int max_iteration = GetCurrentIteration();
      start_iteration = std::max(start_iteration, 0);
      start_iteration = std::min(start_iteration, max_iteration);
      if (num_iteration > 0) {
        num_pred_in_one_row *= static_cast<int64_t>(std::min(max_iteration - start_iteration, num_iteration));
      } else {
        num_pred_in_one_row *= static_cast<int64_t>(max_iteration - start_iteration);
      }
    } else if (is_pred_interactions) {
      const int64_t f1 = static_cast<int64_t>(max_feature_idx_) + 2LL;
      if (f1 > 0 && f1 > std::numeric_limits<int64_t>::max() / f1) {
        Log::Fatal("SHAP interaction matrix size overflow for %" PRId64 " features", f1 - 1);
      }
      const int64_t mat = f1 * f1;
      const int64_t k = static_cast<int64_t>(num_tree_per_iteration_);
      if (k > 0 && mat > std::numeric_limits<int64_t>::max() / k) {
        Log::Fatal("SHAP interaction output width overflow (%" PRId64 " * %" PRId64 ")", k, mat);
      }
      num_pred_in_one_row = k * mat;
      if (num_pred_in_one_row > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(sizeof(double))) {
        Log::Fatal("SHAP interaction row byte size overflow (%" PRId64 " doubles)", num_pred_in_one_row);
      }
    } else if (is_pred_contrib) {
      const int64_t f1 = static_cast<int64_t>(max_feature_idx_) + 2LL;
      const int64_t k = static_cast<int64_t>(num_tree_per_iteration_);
      if (k > 0 && f1 > std::numeric_limits<int64_t>::max() / k) {
        Log::Fatal("SHAP contribution output width overflow (%" PRId64 " * %" PRId64 ")", k, f1);
      }
      num_pred_in_one_row = k * f1;
    }
    return num_pred_in_one_row;
  }

  void PredictRaw(const double* features, double* output,
                  const PredictionEarlyStopInstance* earlyStop) const override;

  void PredictRawByMap(const std::unordered_map<int, double>& features, double* output,
                       const PredictionEarlyStopInstance* early_stop) const override;

  void Predict(const double* features, double* output,
               const PredictionEarlyStopInstance* earlyStop) const override;

  void PredictByMap(const std::unordered_map<int, double>& features, double* output,
                    const PredictionEarlyStopInstance* early_stop) const override;

  void PredictLeafIndex(const double* features, double* output) const override;

  void PredictLeafIndexByMap(const std::unordered_map<int, double>& features, double* output) const override;

  void PredictContrib(const double* features, double* output) const override;

  void PredictContribByMap(const std::unordered_map<int, double>& features,
                           std::vector<std::unordered_map<int, double>>* output) const override;

  void PredictInteractions(const double* features, double* output) const override;

  double PGBMInitVar() const override { return pgbm_init_var_; }

  double DefaultPGBMTreeCorrelation() const override {
    return pgbm_tree_correlation_;
  }

  void SetPGBMTreeCorrelation(double corr) override {
    if (!std::isfinite(corr) || corr < -1.0 || corr > 0.5) {
      Log::Fatal("pgbm_tree_correlation must be finite and in [-1.0, 0.5] (got %g).", corr);
    }
    pgbm_tree_correlation_ = corr;
  }

  bool HasPGBMLeafVariance(int start_iteration, int num_iteration) const override;

  void PackPGBMLeafTables(int start_iteration,
                          int num_iteration,
                          std::vector<int64_t>* out_leaf_offsets,
                          std::vector<double>* out_leaf_values,
                          std::vector<double>* out_leaf_vars) const override;

  void PredictPGBMRow(const double* features,
                      int start_iteration,
                      int num_iteration,
                      double tree_correlation,
                      double init_var,
                      bool raw_score,
                      double* out_mean,
                      double* out_var) const override;

  void PredictPGBMRowUnchecked(const double* features,
                               const PredictRange& range,
                               double tree_correlation,
                               double init_var,
                               bool raw_score,
                               double* out_mean,
                               double* out_var) const override;

  void PredictRawInRange(const double* features, double* output, const PredictionEarlyStopInstance* early_stop,
                         const PredictRange& range) const override;
  void PredictRawByMapInRange(const std::unordered_map<int, double>& features, double* output,
                              const PredictionEarlyStopInstance* early_stop, const PredictRange& range) const override;
  void PredictInRange(const double* features, double* output, const PredictionEarlyStopInstance* early_stop,
                      const PredictRange& range) const override;
  void PredictByMapInRange(const std::unordered_map<int, double>& features, double* output,
                           const PredictionEarlyStopInstance* early_stop, const PredictRange& range) const override;
  void PredictLeafIndexInRange(const double* features, double* output, const PredictRange& range) const override;
  void PredictLeafIndexByMapInRange(const std::unordered_map<int, double>& features, double* output,
                                    const PredictRange& range) const override;
  void PredictContribInRange(const double* features, double* output, const PredictRange& range) const override;
  void PredictContribByMapInRange(const std::unordered_map<int, double>& features,
                                  std::vector<std::unordered_map<int, double>>* output,
                                  const PredictRange& range) const override;
  void PredictInteractionsInRange(const double* features, double* output,
                                  const PredictRange& range) const override;
  void PartialDependenceRecursion(const int32_t* target_features,
                                  int num_target_features,
                                  const double* grid_values,
                                  int num_grid_points,
                                  const PredictRange& range,
                                  double* out) const override;
  void PartialDependenceBrute(const int32_t* target_features,
                              int num_target_features,
                              const double* grid_values,
                              int num_grid_points,
                              const void* data,
                              int data_type,
                              int64_t nrow,
                              int32_t ncol,
                              int64_t row_stride,
                              int64_t col_stride,
                              const double* sample_weight,
                              bool raw_score,
                              const PredictRange& range,
                              double* out) const override;
  void PredictDenseBatchInRange(const double* const* rows, int num_rows, double* output,
                                bool is_raw_score, const PredictionEarlyStopInstance* early_stop,
                                const PredictRange& range) const override;
  void PredictLeafIndexBatchInRange(const double* const* rows, int num_rows, double* output,
                                    const PredictRange& range) const override;
  bool NeedsZeroThresholdSanitize() const override {
    return EnsureFlatForest()->needs_zero_threshold_sanitize;
  }
  bool SupportsDenseFloatPredict() const override {
    return EnsureFlatForestF32()->all_trees_flat;
  }
  void PredictRawFloatInRange(const float* features, double* output,
                              const PredictRange& range) const override;
  void PredictFloatInRange(const float* features, double* output,
                           const PredictRange& range) const override;
  void PredictDenseBatchFloatInRange(const float* const* rows, int num_rows, double* output,
                                     bool is_raw_score, const PredictRange& range) const override;
  TreeRangeView TreesInRange(const PredictRange& range) const override;
  TreeRangeView RangeShape(const PredictRange& range) const override;
  void ConvertRawToPrediction(double* output, const PredictRange& range) const override;
  const ObjectiveFunction* GetObjectiveFunction() const override { return objective_function_; }
  void ConvertOutputScores(int64_t num_rows, const double* raw_scores, double* out_scores) const override {
    const int k = num_class_;
    if (objective_function_ == nullptr) {
      const int64_t total = num_rows * static_cast<int64_t>(k);
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (total >= 4096)
      for (int64_t i = 0; i < total; ++i) {
        out_scores[i] = raw_scores[i];
      }
      return;
    }
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) if (num_rows >= 1024)
    for (int64_t i = 0; i < num_rows; ++i) {
      objective_function_->ConvertOutput(raw_scores + i * k, out_scores + i * k);
    }
  }
  bool HasOutputConversion() const override { return average_output_ || objective_function_ != nullptr; }
  OutputConversion DescribeOutputConversion(const PredictRange& range) const override;
  /*! \brief the range set by the last InitPredict (the legacy, model-wide prediction state) */
  inline PredictRange InitializedPredictRange() const {
    PredictRange range;
    range.start_iteration = start_iteration_for_pred_;
    range.num_iteration = num_iteration_for_pred_;
    return range;
  }

  /*!
  * \brief Dump model to json format string
  * \param start_iteration The model will be saved start from
  * \param num_iteration Number of iterations that want to dump, -1 means dump all
  * \param feature_importance_type Type of feature importance, 0: split, 1: gain
  * \return Json format string of model
  */
  std::string DumpModel(int start_iteration, int num_iteration,
                        int feature_importance_type) const override;

  std::string DumpSingleTree(int tree_index) const override;

  void GetTreesToDataFrameSizes(int start_iteration,
                                int num_iteration,
                                int64_t* out_num_nodes,
                                int64_t* out_node_index_buf_len,
                                int64_t* out_cat_threshold_buf_len) const override;

  void TreesToDataFrame(int start_iteration,
                        int num_iteration,
                        int64_t num_nodes,
                        int64_t node_index_buf_len,
                        int64_t cat_threshold_buf_len,
                        const TreeDataFrameBuffers& bufs,
                        uint32_t* out_flags) const override;

  void GetSplitThresholds(int start_iteration,
                          int num_iteration,
                          int feature_idx,
                          std::vector<double>* out) const override;

  /*!
  * \brief Translate model to if-else statement
  * \param num_iteration Number of iterations that want to translate, -1 means translate all
  * \return if-else format codes of model
  */
  std::string ModelToIfElse(int num_iteration) const override;

  /*!
  * \brief Translate model to if-else statement
  * \param num_iteration Number of iterations that want to translate, -1 means translate all
  * \param filename Filename that want to save to
  * \return is_finish Is training finished or not
  */
  bool SaveModelToIfElse(int num_iteration, const char* filename) const override;

  /*!
  * \brief Save model to file
  * \param start_iteration The model will be saved start from
  * \param num_iterations Number of model that want to save, -1 means save all
  * \param feature_importance_type Type of feature importance, 0: split, 1: gain
  * \param filename Filename that want to save to
  * \return is_finish Is training finished or not
  */
  bool SaveModelToFile(int start_iteration, int num_iterations,
                       int feature_importance_type,
                       const char* filename) const override;

  /*!
  * \brief Save model to string
  * \param start_iteration The model will be saved start from
  * \param num_iterations Number of model that want to save, -1 means save all
  * \param feature_importance_type Type of feature importance, 0: split, 1: gain
  * \return Non-empty string if succeeded
  */
  std::string SaveModelToString(int start_iteration, int num_iterations, int feature_importance_type) const override;
  /*! \brief SaveModelToString with the trees at their current weights, also for a prefix of a Nesterov booster */
  std::string CurrentModelToString(int start_iteration, int num_iteration, int feature_importance_type) const;

  /*!
  * \brief Serialize the model in the FALB binary format (see
  *        docs/design/binary-model-format-plan.md). Metadata is the text
  *        header verbatim; trees are binary structure-of-arrays.
  * \param with_stats include structural stats (leaf/internal counts+weights),
  *        needed by TreeSHAP / pred_contrib / trees_to_dataframe
  * \param with_diagnostics include split_gain / internal_value
  */
  std::string SaveModelToBinary(int start_iteration, int num_iterations,
                                int feature_importance_type,
                                bool with_stats, bool with_diagnostics,
                                bool f32_leaves, int compress_level) const override;

  std::string ExportTreeliteJson(int start_iteration, int num_iterations,
                                 bool expand_pools, bool raw_score) const override;

  std::vector<char> ExportOnnx(int start_iteration, int num_iterations,
                               const std::string& model_name,
                               bool raw_score) const override;

  std::string ExportPmml(int start_iteration, int num_iterations,
                         const std::string& model_name,
                         bool raw_score) const override;

  std::string ExportLightGBMModel(int start_iteration, int num_iterations,
                                  int feature_importance_type,
                                  std::vector<std::string>* warnings) const override;

  friend struct ModelExport::Exporter;

  /*! \brief Load a FALB binary model. The buffer is treated as untrusted
  *          input: every offset and length is validated before use. */
  bool LoadModelFromBinary(const char* buffer, size_t len) override;

  /*! \brief Import an XGBoost JSON model directly into memory. */
  bool LoadModelFromXGBoostJson(
      const char* buffer, size_t len,
      const std::vector<std::string>* feature_names) override;

  /*! \brief Import a CatBoost JSON model directly into memory. */
  bool LoadModelFromCatBoostJson(
      const char* buffer, size_t len,
      const std::vector<std::string>* feature_names) override;

  /*!
  * \brief Restore from a serialized buffer
  */
  bool LoadModelFromString(const char* buffer, size_t len) override;

  /*!
  * \brief Deep-copy this model in memory, detached from training/validation datasets
  */
  std::unique_ptr<Boosting> Clone(int start_iteration, int num_iteration) const override;

  /*!
  * \brief Number of iterations to clone (-1: all) when a fold model of an ensemble stopped early.
  *
  * With ``model_shrink_rate`` or ``nesterov`` each iteration rescales the earlier trees, so the first iterations of
  * the full model are not the model of the best iteration. Cloning only these restores their scales.
  *
  * \param config Parameters of the fold model
  * \param best_iteration Best iteration of the fold model, or 0 if there is none
  */
  static int FoldModelIterations(const Config& config, int best_iteration) {
    return (best_iteration > 0 && (config.model_shrink_rate > 0.0 || config.nesterov)) ? best_iteration : -1;
  }

  /*!
  * \brief Build a detached model-only GBDT from a trained sequence of trees (used by CUDAEnsembleTrainer).
  */
  static std::unique_ptr<GBDT> BuildFromTrainedTrees(
      const Config& config, const Dataset& train_data, const ObjectiveFunction* objective_function,
      std::vector<std::unique_ptr<Tree>>&& trees, int num_tree_per_iteration = 1);

  /*!
  * \brief Merge K single-output GBDT members into one detached GBDT:
  *        - strided_members == false (margin_mean): concatenate trees with member k's leaves scaled by weights[k].
  *        - strided_members == true  (per-member raw): num_tree_per_iteration = K, iteration-major layout
  *          (padded with zero stumps for unequal member lengths) for single-pass (N, K) raw-margin prediction.
  *        Optional num_iterations (empty or length K, <= 0 uses all trees) truncates each member's trees.
  *        forest_shares_as_margins (margin_mean only): class shares of multiclass forests are inputs of the softmax,
  *        and the merged model has the plain softmax objective, also if all members are forests.
  *        multiclass_softmax_output (margin_mean only): accept multiclass (softmax or class_share) and multiclassova
  *        members in any mix and emit the plain softmax objective (multiclass num_class:C).
  */
  static std::unique_ptr<GBDT> BuildMergedEnsemble(
      const std::vector<const GBDT*>& members, const std::vector<double>& weights, bool strided_members,
      const std::vector<int>& num_iterations = {}, double intercept = 0.0,
      const std::vector<double>& class_intercepts = {}, bool forest_shares_as_margins = false,
      bool multiclass_softmax_output = false);

  /*!
  * \brief Calculate feature importances
  * \param num_iteration Number of model that want to use for feature importance, -1 means use all
  * \param importance_type: 0 for split, 1 for gain
  * \return vector of feature_importance
  */
  std::vector<double> FeatureImportance(int num_iteration, int importance_type) const override;

  std::vector<double> FeatureImportancePerOutput(int num_iteration, int importance_type,
                                                 int* out_num_outputs) const override;

  /*!
  * \brief Calculate upper bound value
  * \return upper bound value
  */
  double GetUpperBoundValue() const override;

  /*!
  * \brief Calculate lower bound value
  * \return lower bound value
  */
  double GetLowerBoundValue() const override;

  /*!
  * \brief Get max feature index of this model
  * \return Max feature index of this model
  */
  inline int MaxFeatureIdx() const override { return max_feature_idx_; }

  /*!
  * \brief Get feature names of this model
  * \return Feature names of this model
  */
  inline std::vector<std::string> FeatureNames() const override { return feature_names_; }

  /*!
  * \brief Get index of label column
  * \return index of label column
  */
  inline int LabelIdx() const override { return label_idx_; }

  /*!
  * \brief Get number of weak sub-models
  * \return Number of weak sub-models
  */
  inline int NumberOfTotalModel() const override { return static_cast<int>(models_.size()); }

  /*!
  * \brief Get number of tree per iteration
  * \return number of tree per iteration
  */
  inline int NumModelPerIteration() const override { return num_tree_per_iteration_; }

  /*!
  * \brief Get number of classes
  * \return Number of classes
  */
  inline int NumberOfClasses() const override { return num_class_; }

  inline void InitPredict(int start_iteration, int num_iteration, bool is_pred_contrib) override {
    const PredictRange range = ResolvePredictRange(start_iteration, num_iteration, is_pred_contrib);
    num_iteration_for_pred_ = range.num_iteration;
    start_iteration_for_pred_ = range.start_iteration;
  }

  inline PredictRange ResolvePredictRange(int start_iteration, int num_iteration,
                                          bool is_pred_contrib) const override {
    PredictRange range;
    const int total_iterations = static_cast<int>(models_.size()) / num_tree_per_iteration_;
    start_iteration = std::max(start_iteration, 0);
    start_iteration = std::min(start_iteration, total_iterations);
    if (num_iteration > 0) {
      range.num_iteration = std::min(num_iteration, total_iterations - start_iteration);
    } else {
      range.num_iteration = total_iterations - start_iteration;
    }
    range.start_iteration = start_iteration;

    if (is_pred_contrib && leaf_value_dim_ > 1) {
      Log::Fatal(
          "pred_contrib is not supported for vector-leaf models "
          "(leaf_value_dim=%d).",
          leaf_value_dim_);
    }
    if (is_pred_contrib && falb_without_stats_) {
      Log::Fatal(
          "this model was loaded from a FALB file saved WITHOUT structural "
          "stats, and pred_contrib (TreeSHAP) weights every path by each "
          "node's data count -- without them the contributions would be "
          "NaN/Inf rather than wrong-but-plausible. Re-save the model with "
          "save_model(..., with_stats=True) (or format='txt').");
    }
    if (is_pred_contrib) {
      // Flush any deferred lazy model_shrink_rate scaling BEFORE acquiring instance_mutex_
      // and initializing TreeSHAP caches (Tree::Shrinkage/AddBias invalidate SHAP caches).
      FlushLazyShrinkage();
      std::lock_guard<std::mutex> lock(instance_mutex_);
      // The first contribution prediction computes every tree's depth (a depth read from a model file is not
      // trusted). Later ones compute it for the trees added since (further training, a merge), which have none:
      // they would otherwise fail CHECK_GE(max_depth_, 0) in Tree::PredictContrib.
      const bool all_trees = !models_initialized_;
      #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      for (int i = 0; i < static_cast<int>(models_.size()); ++i) {
        if (all_trees || !models_[i]->HasShapCache()) {
          models_[i]->RecomputeMaxDepth();
        }
      }

      models_initialized_ = true;
    }
    return range;
  }

  inline double GetLeafValue(int tree_idx, int leaf_idx) const override {
    FlushLazyShrinkage();
    CHECK(tree_idx >= 0 && static_cast<size_t>(tree_idx) < models_.size());
    CHECK(leaf_idx >= 0 && leaf_idx < models_[tree_idx]->num_leaves());
    if (models_[tree_idx]->leaf_value_dim() > 1) {
      Log::Fatal(
          "GetLeafValue is scalar-only and cannot address vector leaves "
          "(tree %d has leaf_value_dim=%d).",
          tree_idx, models_[tree_idx]->leaf_value_dim());
    }
    return models_[tree_idx]->LeafOutput(leaf_idx);
  }

  /*!
  * \brief Rewrite the trees so that the raw prediction becomes scale * prediction + bias.
  *
  * Holds for every iteration range that starts at 0, so best_iteration stays valid.
  */
  void ApplyAffineToOutput(double scale, double bias);

  inline void SetLeafValue(int tree_idx, int leaf_idx, double val) override {
    FlushLazyShrinkage();
    CHECK(tree_idx >= 0 && static_cast<size_t>(tree_idx) < models_.size());
    CHECK(leaf_idx >= 0 && leaf_idx < models_[tree_idx]->num_leaves());
    if (models_[tree_idx]->leaf_value_dim() > 1) {
      Log::Fatal(
          "SetLeafValue is scalar-only and cannot address vector leaves "
          "(tree %d has leaf_value_dim=%d).",
          tree_idx, models_[tree_idx]->leaf_value_dim());
    }
    models_[tree_idx]->SetLeafOutput(leaf_idx, val);
    const size_t tidx = static_cast<size_t>(tree_idx);
    if (tidx < tree_unscaled_snapshots_.size() && tree_unscaled_snapshots_[tidx] != nullptr &&
        tidx < tree_materialized_scale_.size()) {
      auto& snap = *tree_unscaled_snapshots_[tidx];
      const double s = tree_materialized_scale_[tidx];
      if (s > 0.0 && static_cast<size_t>(leaf_idx) < snap.leaf_value.size()) {
        double bias = 0.0;
        if (!vector_leaf_mode_ && tree_idx < NumOutputPerIteration() &&
            tidx < boost_from_average_bias_.size()) {
          bias = boost_from_average_bias_[tidx];
        }
        snap.leaf_value[static_cast<size_t>(leaf_idx)] = (val - bias * (1.0 - s)) / s;
      }
    }
    InvalidateFlatForest();
  }

  /*!
  * \brief Get Type name of this boosting object
  */
  const char* SubModelName() const override { return "tree"; }

  bool IsLinear() const override { return linear_tree_; }

  bool IsAverageOutput() const override { return average_output_; }

  bool IsForestModel() const override { return average_output_ || HasForestParameters(); }

  bool UsesBreimanBinaryRF() const override { return HasBreimanForestParameters(); }

  void ConvertAveragedToSum() override;

  /*! \brief Objectives of the members of a strided merge, which drops them; kept in memory only, not saved */
  const std::vector<std::string>& StridedMemberObjectives() const { return strided_member_objectives_; }

  std::string ObjectiveString() const {
    return (objective_function_ != nullptr) ? objective_function_->ToString() : std::string();
  }

  int LeafValueDim() const override { return leaf_value_dim_; }

  inline std::string ParserConfigStr() const override {return parser_config_str_;}

  const EmbeddedCatCTRPool* GetCatCTRPool() const override { return cat_ctr_pool_.get(); }

  void SetCatCTRPool(std::unique_ptr<EmbeddedCatCTRPool> pool) override {
    if (pool != nullptr) {
      const int32_t expected_out =
          (feature_pool_ != nullptr)
              ? feature_pool_->num_input_features
              : ((oblique_pool_ != nullptr) ? oblique_pool_->num_raw_features : (max_feature_idx_ + 1));
      pool->ValidateAndPrepare(expected_out);
      if (pool->TotalAugmentedFeatures() != expected_out) {
        Log::Fatal("EmbeddedCatCTRPool: augmented features (%d) must equal expected feature count (%d)"
                   " (attach pools in reverse execution order: ObliquePool -> FeaturePool -> CatCTRPool)",
                   pool->TotalAugmentedFeatures(), expected_out);
      }
    }
    cat_ctr_pool_ = std::move(pool);
  }

  const EmbeddedFeaturePool* GetFeaturePool() const override { return feature_pool_.get(); }

  void SetFeaturePool(std::unique_ptr<EmbeddedFeaturePool> pool) override {
    if (pool != nullptr) {
      const int32_t expected_out =
          (oblique_pool_ != nullptr) ? oblique_pool_->num_raw_features : (max_feature_idx_ + 1);
      pool->ValidateAndPrepare(expected_out);
      if (pool->TotalAugmentedFeatures() != expected_out) {
        Log::Fatal("EmbeddedFeaturePool: augmented features (%d) must equal expected feature count (%d)"
                   " (when composing with an oblique pool, attach the oblique pool first)",
                   pool->TotalAugmentedFeatures(), expected_out);
      }
      if (cat_ctr_pool_ != nullptr && pool->num_input_features != cat_ctr_pool_->TotalAugmentedFeatures()) {
        Log::Fatal("EmbeddedFeaturePool: num_input_features (%d) must equal embedded CatCTR pool augmented features (%d)",
                   pool->num_input_features, cat_ctr_pool_->TotalAugmentedFeatures());
      }
    } else if (cat_ctr_pool_ != nullptr) {
      const int32_t expected_ctr_out =
          (oblique_pool_ != nullptr) ? oblique_pool_->num_raw_features : (max_feature_idx_ + 1);
      if (cat_ctr_pool_->TotalAugmentedFeatures() != expected_ctr_out) {
        Log::Fatal("Cannot clear embedded FeaturePool while embedded CatCTR pool augmented features (%d) "
                   "do not match expected feature count (%d)",
                   cat_ctr_pool_->TotalAugmentedFeatures(), expected_ctr_out);
      }
    }
    feature_pool_ = std::move(pool);
  }

  const EmbeddedObliquePool* GetObliquePool() const override { return oblique_pool_.get(); }

  void SetObliquePool(std::unique_ptr<EmbeddedObliquePool> pool) override {
    if (pool != nullptr) {
      pool->ValidateAndPrepare(max_feature_idx_ + 1);
      if (feature_pool_ != nullptr && pool->num_raw_features != feature_pool_->TotalAugmentedFeatures()) {
        Log::Fatal("EmbeddedObliquePool: num_raw_features (%d) must equal embedded FeaturePool augmented features (%d)",
                   pool->num_raw_features, feature_pool_->TotalAugmentedFeatures());
      } else if (feature_pool_ == nullptr && cat_ctr_pool_ != nullptr &&
                 pool->num_raw_features != cat_ctr_pool_->TotalAugmentedFeatures()) {
        Log::Fatal("EmbeddedObliquePool: num_raw_features (%d) must equal embedded CatCTR pool augmented features (%d)",
                   pool->num_raw_features, cat_ctr_pool_->TotalAugmentedFeatures());
      }
    } else if (feature_pool_ != nullptr && feature_pool_->TotalAugmentedFeatures() != max_feature_idx_ + 1) {
      Log::Fatal("Cannot clear embedded oblique pool while embedded FeaturePool augmented features (%d) "
                 "do not match model feature count (%d)",
                 feature_pool_->TotalAugmentedFeatures(), max_feature_idx_ + 1);
    } else if (feature_pool_ == nullptr && cat_ctr_pool_ != nullptr &&
               cat_ctr_pool_->TotalAugmentedFeatures() != max_feature_idx_ + 1) {
      Log::Fatal("Cannot clear embedded oblique pool while embedded CatCTR pool augmented features (%d) "
                 "do not match model feature count (%d)",
                 cat_ctr_pool_->TotalAugmentedFeatures(), max_feature_idx_ + 1);
    }
    oblique_pool_ = std::move(pool);
  }

  #ifdef USE_METAL
  /*! \brief Share immutable Metal dataset GPU buffers from donor GBDT (must be called before Init). */
  void SetSharedMetalDatasetFrom(const GBDT* donor) {
    shared_metal_dataset_donor_ = (donor != nullptr) ? donor->GetMetalTreeLearner() : nullptr;
  }
  const TreeLearner* GetMetalTreeLearner() const { return tree_learner_.get(); }
  #endif  // USE_METAL

 protected:
  /*! \brief Stop training on a non-finite leaf output (a diverged or degenerate tree), as TrainOneIter does */
  static void CheckTreeOutputsAreFinite(const Tree* tree, int iter, int tree_id);

  /*! \brief Format persisted model parameters (from config_ or loaded_parameter_). */
  std::string FormatLoadedParameter() const;

  /*! \brief Validate per-tree output dimensions after model loading. */
  void ValidateLeafValueDimensions();
  int CheckLeafValueDimensions(const std::vector<const Tree*>& models) const;

  inline int NumOutputPerIteration() const {
    return vector_leaf_mode_ ? leaf_value_dim_ : num_tree_per_iteration_;
  }

  bool IsFeatureNeutralActive() const {
    return config_ != nullptr && config_->feature_neutral_lambda > 0.0 &&
           feature_neutralizer_ != nullptr && feature_neutralizer_->active();
  }

  virtual bool GetIsConstHessian(const ObjectiveFunction* objective_function) {
    if (IsFeatureNeutralActive()) {
      return false;
    }
    if (objective_function != nullptr && data_sample_strategy_ != nullptr &&
        !data_sample_strategy_->IsHessianChange() &&
        !data_sample_strategy_->RowMultHasGt1()) {
      return objective_function->IsConstantHessian();
    } else {
      return false;
    }
  }

  /*! \brief Build and validate a candidate FeatureNeutralizer without mutating GBDT state. */
  std::unique_ptr<FeatureNeutralizer> PrepareFeatureNeutralizer(
      const Dataset* ds, const Config& cfg, bool use_cuda) const;

  /*! \brief Initialize or update in-training feature-neutral regularizer for current train_data_ and config_. */
  void RefreshFeatureNeutralizer();

  /*!
  * \brief Apply active uint8_t row_mult multiplicities (and inactive-row fill) in-place to gradients and hessians.
  * \param current_bag Also fill the rows outside the current bag. False for gradients that outlive it, as in a forest.
  */
  void ApplyRowMultToGradients(score_t* gradients, score_t* hessians, bool current_bag = true);

  /*! \brief Inject calibrated SGLB Gaussian noise into gradient buffers (CPU or CUDA). */
  void ApplyLangevinNoise(score_t* gradients);

  /*! \brief Validate model_shrink_rate preconditions before mutating model state. */
  void ValidateModelShrinkPreconditions(const Config& cfg) const;

  /*! \brief Apply per-iteration model_shrink_rate to existing trees and score updaters. */
  double ApplyModelShrinkage();

  /*! \brief Scale existing trees (lazily in O(1) log-space) and score updaters by factor.
   *  Must set has_pending_lazy_shrink_ BEFORE calling InvalidateFlatForest() so concurrent
   *  flat-forest builders always observe pending shrinkage. */
  virtual void ScaleExistingModel(double factor);

  /*! \brief Materialize any deferred lazy model_shrink_rate scaling onto stored trees (thread-safe).
   *  Acquires instance_mutex_ (non-recursive); callers MUST NOT hold instance_mutex_. */
  void FlushLazyShrinkage() const;

  /*! \brief Materialize pending lazy shrinkage and active/completed Nesterov weights onto models_
   *  from preserved unscaled snapshots in a single pass (acquires instance_mutex_). */
  void MaterializeTreeScales() const;

  /*! \brief Restore per-target boost_from_average bias onto tree 0 of a vector-leaf model after Shrinkage(ratio). */
  void RestoreVectorLeafLazyBias(Tree* tree, double ratio) const;

  /*! \brief Validate that RollbackToIteration(target_iteration) can complete without error BEFORE mutating state. */
  void ValidateRollbackPrerequisites(int target_iteration) const;

  /*! \brief Clamp legacy initialized prediction range [start_iteration_for_pred_, +num_iteration_for_pred_) to total_iters. */
  inline void ClampPredictRangeToTotalIters(int total_iters) {
    if (total_iters <= 0) {
      start_iteration_for_pred_ = 0;
      num_iteration_for_pred_ = 0;
      return;
    }
    if (start_iteration_for_pred_ < 0) {
      start_iteration_for_pred_ = 0;
    }
    if (start_iteration_for_pred_ >= total_iters) {
      start_iteration_for_pred_ = total_iters;
      num_iteration_for_pred_ = 0;
    } else {
      num_iteration_for_pred_ = std::min(num_iteration_for_pred_, total_iters - start_iteration_for_pred_);
    }
  }

  /*! \brief Create a ScoreUpdater matching train_score_updater_'s CPU/CUDA configuration. */
  std::unique_ptr<ScoreUpdater> CreateScoreUpdater(const Dataset* data, bool on_cuda) const;

  /*! \brief Initialize or re-sync Nesterov lookahead buffers from current train/valid score updaters. */
  void InitNesterovBuffers();

  /*! \brief Allocate and populate nesterov_f0/g/f_prev buffers for an active phase starting at nesterov_start_model_idx_. */
  void RebuildNesterovBaselineBuffers();

  /*! \brief Clear Nesterov lookahead buffers and reset momentum state (preserving flushed trees). */
  void ResetNesterovState();

  /*! \brief Flush and archive the active Nesterov phase into completed_nesterov_phases_ before clearing it
   *  (used when reset_parameter disables nesterov or resets training data so prefix rollback/clone stays exact). */
  void ArchiveAndResetNesterovState();

  /*! \brief Clear active Nesterov buffers/state without flushing pending lazy scales or completed phases. */
  void ClearActiveNesterovStateNoFlush();

  /*! \brief Recompute exact per-tree weights (nesterov_tree_w_, nesterov_tree_v_) from nesterov_iter_betas_. */
  void RecomputeNesterovTreeWeights() const;

  /*! \brief Compute total desired Nesterov weights for a prefix [0, end_model) across completed and active phases.
   *  Returns true if any tree in [0, end_model) has desired weight != 1.0. */
  bool ComputeDesiredNesterovWeights(size_t end_model, std::vector<double>* out_target_w) const;

  /*! \brief Rescore train/valid actual (f) and lookahead (G) buffers from models_ after rollback. */
  void RescoreNesterovAfterRollback();

  /*! \brief Rebuild train_score_updater_ and valid_score_updater_ once from init_score + surviving trees. */
  void RebuildScoresFromScratch();

  /*! \brief Reset lazy shrinkage tracking to identity after direct model replacement. */
  inline void ResetLazyShrinkage() {
    lazy_log_scale_ = 0.0;
    tree_birth_log_scale_.assign(models_.size(), 0.0);
    tree_materialized_scale_.assign(models_.size(), 1.0);
    tree_unscaled_snapshots_.clear();
    has_pending_lazy_shrink_.store(false, std::memory_order_release);
    completed_nesterov_phases_.clear();
    ClearActiveNesterovStateNoFlush();
  }

  /*! \brief grow the following trees without the ridge and, where max_delta_step is automatic, with its limit */
  void SetRidgeFree(bool ridge_free);

  /*!
  * \brief per learner that is on one, its config with the automatic step limit; a separate object, as the learner
  *        finds what changed by comparing with the config it holds
  */
  std::unordered_map<const TreeLearner*, std::unique_ptr<Config>> ridge_free_configs_;

  /*! \brief the config tree_learner_ was made or reset with: a rotating feature view's learner has its own */
  const Config* ActiveTreeConfig() const;

  /*! \brief the first of this model's trees grown without the ridge, -1: none; see TrainTreeRidgeFallback */
  int quant_ridge_off_from_tree_ = -1;

  /*! \brief number of failed ridge-free retry attempts on an empty-so-far model (counts discarded stumps too) */
  int quant_ridge_retry_attempts_ = 0;

  bool QuantRidgeOff() const { return quant_ridge_off_from_tree_ >= 0; }

  /*! \brief retry budget resolved from this booster's own configuration (not process-global FalcataPlan::Get) */
  int RidgeRetryBudget() const;

  /*! \brief failed ridge-free attempts so far (counts retained stumps of loaded/RF models and discarded GBDT stumps) */
  int RidgeRetriesUsed() const {
    return std::max(quant_ridge_retry_attempts_, static_cast<int>(models_.size()));
  }

  /*! \brief update ridge-off and retry counters immediately after RollbackOneIter removes trees */
  void SyncQuantRidgeAfterShrink() {
    if (quant_ridge_off_from_tree_ >= static_cast<int>(models_.size())) {
      quant_ridge_off_from_tree_ = -1;
    }
    if (models_.empty()) {
      quant_ridge_retry_attempts_ = 0;
      no_split_ridge_warned_ = false;
    } else if (!ModelHasSplit()) {
      quant_ridge_retry_attempts_ = std::min(quant_ridge_retry_attempts_, static_cast<int>(models_.size()));
    }
  }

  /*! \brief whether this training said that trying without the ridge gave no split */
  bool no_split_ridge_warned_ = false;

  /*! \brief whether the last attempted tree actually had the fixed-point hessian ridge active */
  bool last_tree_ridge_active_ = false;

  /*! \brief whether any tree of the model, loaded or trained, has a split */
  bool ModelHasSplit() const {
    for (const auto& tree : models_) {
      if (tree->num_leaves() > 1) {
        return true;
      }
    }
    return false;
  }

  /*!
  * \brief tree_learner_->Train, regrown without the hessian ridge of fixed-point quantized training when the ridge
  *        would leave a single-output model without any split: under very unequal class weights the ridge costs
  *        more than every split gains. A model that needed this grows all its later trees without the ridge too
  *        (it would block the next tree the same way) and takes the automatic step limit of full precision, as the
  *        ridge was also what kept quantized leaf values small; the model file records neither.
  */
  Tree* TrainTreeRidgeFallback(const score_t* gradients, const score_t* hessians, bool is_first_tree);

  /*! \brief warn about the fixed-point safety term when an attempted round had an active ridge and no split */
  void WarnNoSplitRidge() const;

  /*! \brief the warning that a round grew no split; the caller's trees are not in the model yet or hold none */
  void WarnNoSplit() const;

  /*! \brief Append a trained tree to models_ while recording its birth log-scale for lazy shrinkage. */
  inline void PushModelTree(std::unique_ptr<Tree> tree) {
    CHECK_EQ(tree_birth_log_scale_.size(), models_.size());
    CHECK_EQ(tree_materialized_scale_.size(), models_.size());
    models_.push_back(std::move(tree));
    tree_birth_log_scale_.push_back(lazy_log_scale_);
    tree_materialized_scale_.push_back(1.0);
    if (!tree_unscaled_snapshots_.empty()) {
      tree_unscaled_snapshots_.push_back(nullptr);
    }
  }

  /*! \brief Remove the last tree from models_ while keeping scale tracking aligned. */
  inline void PopModelTree() {
    CHECK(!models_.empty());
    CHECK_EQ(tree_birth_log_scale_.size(), models_.size());
    CHECK_EQ(tree_materialized_scale_.size(), models_.size());
    models_.pop_back();
    tree_birth_log_scale_.pop_back();
    tree_materialized_scale_.pop_back();
    if (tree_unscaled_snapshots_.size() > models_.size()) {
      tree_unscaled_snapshots_.resize(models_.size());
    }
    if (forest_tree_scales_.size() > models_.size()) {
      forest_tree_scales_.resize(models_.size());
    }
    if (merged_member_trees_.size() > models_.size()) {
      merged_member_trees_.resize(models_.size());
    }
  }
  /*!
  * \brief Print eval result and check early stopping
  */
  virtual bool EvalAndCheckEarlyStopping();

  /*!
  * \brief calculate the objective function
  */
  virtual void Boosting();

  /*! \brief Stop training when the mean gradient magnitude climbs far above
  *  its run minimum: the model is getting worse on its own training data
  *  (see the divergence constants in gbdt.cpp). */
  void CheckGradientNormForDivergence(const score_t* gradients);
  /*! \brief Whether the iteration about to run is one that the divergence monitor looks at */
  bool DivergenceCheckDue() const;
  /*! \brief The monitor itself, given the mean gradient magnitude */
  void CheckMeanGradientForDivergence(double mean_abs);

  /*! \brief Synchronize forest-wide CEGB coupled (first-use) feature history across learners from models_. */
  void SyncCEGBUsedFeaturesFromModels(bool reset_existing);

  /*!
  * \brief updating score after tree was trained
  * \param tree Trained tree of this iteration
  * \param cur_tree_id Current tree for multiclass training
  */
  virtual void UpdateScore(const Tree* tree, const int cur_tree_id);

  /*! \brief oob_early_stopping_window > 0: measures the loss of the rows the next iteration leaves out, before its
   *  trees change the scores. bag: every row, in-bag rows first, where the scores are (nullptr: nothing left out) */
  void OOBLossBefore(const data_size_t* bag, data_size_t bag_cnt);

  /*! \brief Measures the same rows once the iteration's trees are in the model and the scores, and stops the targets
   *  whose window mean is not positive. dropped: no target could split, so the iteration is not in the model; its
   *  improvement of 0 counts all the same, or training would go on without end */
  void OOBLossAfter(bool dropped = false);

  /*! \brief Starts the rule anew: every target trains */
  void ResetOOBEarlyStopping();

  /*! \brief Outputs the objective does not train (labels of one class) get no tree but a constant one: they are finished */
  void FinishSkippedOutputs();

  /*! \brief class_need_train_ was computed anew: the stopped targets stay stopped */
  void KeepStoppedTargets();

  /*! \brief Iterations were rolled back: targets that had stopped in them train again */
  void RollbackOOBEarlyStopping();

  /*! \brief An iteration on the current gradients was added to the model */
  void CountBatchIteration() {
    if (gradient_batch_left_ > 0) {
      --gradient_batch_left_;
    }
  }

  /*! \brief The scores or the gradient buffers changed: the next iteration computes new gradients */
  void InvalidateGradientBatch() {
    gradient_batch_left_ = 0;
#ifdef USE_CUDA
    DropGrownRounds();
#endif  // USE_CUDA
  }

#ifdef USE_CUDA
  /*! \brief Whether this training's trees can be grown several at a time (CUDAForestTrainer): one CUDA device and the
   *  single-GPU learner, the device objective, bagging by round (or no row sampling), and nothing that couples a tree to
   *  the trees grown before it on the same learner or to a sampler's shared stream (CEGB, per-node draws from the shared
   *  stream, compact prefill), no linear trees, forced splits or vector leaves. cuda_plan key forest_batched.
   *  config: judged under this one instead of config_ (a reset that has not committed it yet) */
  bool ForestGrowthUsable(const Config* config = nullptr) const;

  /*! \brief Put the train data's original per-column view back when a packed per-tree view is in force */
  void RestoreTrainOriginalColumnView() const;

  /*! \brief Forget the trees grown ahead on the current gradients; the booster learner's tree counters and feature
   *  sampler go back to the first of them */
  void DropGrownRounds();

  /*! \brief Whether two configs differ in nothing but the learning rate */
  static bool SameButLearningRate(const Config& a, const Config& b);

  /*! \brief DropGrownRounds, and free the slots that grew them (the booster learner leaves slot mode) */
  void ReleaseGrowthSlots();

  /*! \brief trees_per_gradient > 1: grow the trees of the next \p rounds iterations together. False when device memory
   *  holds less than two iterations' trees */
  bool GrowBatchRounds(int rounds);

  /*! \brief trees_per_gradient > 1: add the next grown iteration to the model; true when training cannot continue */
  bool AddGrownRound();
#endif  // USE_CUDA

  /*! \brief Shrinkage of a new tree: the learning rate, under trees_per_gradient = K > 1 at most 1 / K */
  double TreeShrinkage() const { return BatchedShrinkage(shrinkage_rate_, config_->trees_per_gradient); }

  /*! \brief Iterations still to grow on the gradients in gradients_pointer_ (0: the next one computes them) */
  int gradient_batch_left_ = 0;
  /*! \brief trees_per_gradient > 1 with a bagging subset: the in-bag gradients of the tree being grown (the batch's
   *  later trees need the whole buffers) */
  std::vector<score_t, Common::AlignmentAllocator<score_t, kAlignedSize>> subset_gradients_;
  std::vector<score_t, Common::AlignmentAllocator<score_t, kAlignedSize>> subset_hessians_;

  /*!
  * \brief eval results for one metric

  */
  virtual std::vector<double> EvalOneMetric(const Metric* metric, const double* score, const data_size_t num_data) const;

#ifdef USE_CUDA
  // Transfer reuse is valid only while evaluating an unchanged set of scores.
  // Nested evaluations invalidate the outer cache rather than restoring stale buffers.
  struct MetricScoreTransferScope {
    explicit MetricScoreTransferScope(const GBDT* model)
        : model_(model), was_active_(model->metric_transfer_scope_active_) {
      model_->metric_transfer_scope_active_ = true;
      model_->metric_transferred_source_ = nullptr;
    }
    ~MetricScoreTransferScope() {
      model_->metric_transfer_scope_active_ = was_active_;
      model_->metric_transferred_source_ = nullptr;
    }
    const GBDT* model_;
    bool was_active_;
  };
  mutable bool metric_transfer_scope_active_ = false;
  mutable const double* metric_transferred_source_ = nullptr;
  mutable size_t metric_transferred_size_ = 0;
#endif  // USE_CUDA

  /*!
  * \brief Print metric result of current iteration
  * \param iter Current iteration
  * \return best_msg if met early_stopping
  */
  std::string OutputMetric(int iter);

  virtual double BoostFromAverage(int class_id, bool update_scorer);

  /*!
  * \brief Write common JSON header fields shared by DumpModel and DumpSingleTree.
  */
  void WriteModelJsonHeader(std::ostream* str_buf) const;

  /*!
  * \brief Reset gradient buffers, must be called after sample strategy is reset
  */
  void ResetGradientBuffers();

  #ifdef USE_CUDA
  /*!
  * \brief ResetTrainingData changed boosting_on_gpu_ (a new objective): switch the CUDA score updaters to hand out
  * the device or the host score, and (same training data) move the gradient buffers
  * \param train_data_changes Whether ResetTrainingData rebuilds the train score updater and buffers itself
  */
  void OnBoostingOnGPUChanged(bool train_data_changes);
  /*! \brief cuda_plan key multiclass_concurrent: whether this multiclass GBDT iteration can run concurrently
   *  across per-class non-blocking CUDA streams on a single host thread. */
  bool MulticlassConcurrentUsable() const;
  /*! \brief Concurrent multiclass body of TrainOneIter (called after Boosting() and Bagging()). */
  bool TrainOneIterMulticlassConcurrent(const score_t* gradients, const score_t* hessians,
                                        std::vector<double>* init_scores);
  #endif  // USE_CUDA

  #ifdef USE_METAL
  /*! \brief Whether this multiclass GBDT iteration can run concurrently across Metal command queues. */
  bool MetalMulticlassConcurrentUsable() const;
  /*! \brief Concurrent Metal multiclass body of TrainOneIter. */
  bool TrainOneIterMetalMulticlassConcurrent(const score_t* gradients, const score_t* hessians,
                                             std::vector<double>* init_scores);
  /*!
   * \brief What keeps the next iteration from running as a GPU round (MetalRoundTrainer)
   * \param spec Output: the gradient formula
   * \param sample Output: how rows are drawn
   * \return nullptr if nothing does, "" if only this iteration has to run on the host, or else the reason
   */
  const char* MetalRoundsBlocker(ObjectiveFunction::DeviceGradientSpec* spec,
                                 SampleStrategy::DeviceSampleSpec* sample) const;
  /*! \brief End GPU rounds while the tree learner still lives on */
  void StopMetalRounds();
  /*! \brief TrainOneIter as a GPU round. Returns false, with nothing changed, if the host path must run it. */
  bool TrainOneIterMetalRound(const ObjectiveFunction::DeviceGradientSpec& spec,
                              const SampleStrategy::DeviceSampleSpec& sample);
  /*! \brief Optional non-owning donor TreeLearner whose immutable Metal dataset buffers are shared. */
  const TreeLearner* shared_metal_dataset_donor_ = nullptr;
  #endif  // USE_METAL

  /*! \brief Subclasses (e.g. NCCLGBDT) that own per-GPU learners/buffers skip allocating the
   *  base single-GPU tree_learner_ and gradient buffers inside GBDT::Init. */
  virtual bool DeferTreeLearnerInit() const { return false; }

  /*! \brief current iteration */
  int iter_;
  /*! \brief Pointer to training data */
  const Dataset* train_data_;
  /*! \brief Config of gbdt */
  std::unique_ptr<Config> config_;
  /*! \brief The configs of failed resets, kept for whatever may still point at one */
  std::vector<std::unique_ptr<Config>> failed_reset_configs_;
  /*! \brief Tree learner, will use this class to learn trees */
  std::unique_ptr<TreeLearner> tree_learner_;
  /*! \brief Set by ShareHistogramStore, handed to the tree learner */
  std::shared_ptr<HistogramStore> histogram_store_;
  /*! \brief Objective function */
  const ObjectiveFunction* objective_function_;
  /*! \brief Store and update training data's score */
  std::unique_ptr<ScoreUpdater> train_score_updater_;
  /*! \brief Metrics for training data */
  std::vector<const Metric*> training_metrics_;
  /*! \brief Store and update validation data's scores */
  std::vector<std::unique_ptr<ScoreUpdater>> valid_score_updater_;
  /*! \brief Metric for validation data */
  std::vector<std::vector<const Metric*>> valid_metrics_;
  /*! \brief Number of rounds for early stopping */
  int early_stopping_round_;
  /*! \brief Minimum improvement for early stopping */
  double early_stopping_min_delta_;
  /*! \brief Only use first metric for early stopping */
  bool es_first_metric_only_;
  /*! \brief Best iteration(s) for early stopping */
  std::vector<std::vector<int>> best_iter_;
  /*! \brief Best score(s) for early stopping */
  std::vector<std::vector<double>> best_score_;
  /*! \brief output message of best iteration */
  std::vector<std::vector<std::string>> best_msg_;
  /*! \brief Trained models(trees) */
  std::vector<std::unique_ptr<Tree>> models_;
  /*! \brief Max feature index of training data*/
  int max_feature_idx_;
  /*! \brief Parser config file content */
  std::string parser_config_str_ = "";
  /*! \brief Invalidate compiled flat AoS prediction arenas on any models_ or tree mutation. */
  inline void InvalidateFlatForest() {
    ++models_gen_;
    flat_forest_gen_.store(0, std::memory_order_release);
    flat_forest_.reset();
    flat_forest_f32_gen_.store(0, std::memory_order_release);
    flat_forest_f32_.reset();
  }

  /*! \brief Lazily build and return the compiled flat AoS forest for CPU inference (thread-safe). */
  const FlatForest* EnsureFlatForest() const;

  /*! \brief Lazily build and return the compiled native float32 flat forest for CPU inference (thread-safe). */
  const FlatForestF32* EnsureFlatForestF32() const;

  /*! \brief Are the models initialized (passed RecomputeMaxDepth phase) */
  mutable std::atomic<bool> models_initialized_{false};
  /*! \brief Mutex for exclusive models initialization */
  /*! \brief Checks and state resets before a refit from nrow x ncol leaf predictions */
  void PrepareRefit(size_t nrow, size_t ncol);

  /*!
  * \brief Refuses a refit of linear trees to an objective that renews leaf outputs. The model can hold linear trees
  *        that linear_tree does not name (continued training). Every refit calls it before it changes anything.
  */
  void CheckRefitObjectiveFitsTrees() const;

  /*!
  * \brief Refuses a training data reset whose objective does not fit linear_tree. Every reset path calls it before
  *        it changes anything.
  */
  void CheckResetObjectiveFitsTrees(const ObjectiveFunction* objective_function) const;

  /*!
  * \brief Refit all trees in boosting order
  * \param fit_by_existing_tree The refit of tree model_index: (old_tree, model_index, gradients, hessians) -> new tree
  */
  void RefitTrees(const std::function<Tree*(const Tree*, int, const score_t*, const score_t*)>& fit_by_existing_tree);

  mutable std::mutex instance_mutex_;
  /*! \brief Compiled flat AoS tree arena for fast CPU prediction (invalidated on mutation) */
  mutable std::unique_ptr<FlatForest> flat_forest_;
  uint64_t models_gen_ = 1;
  mutable std::atomic<uint64_t> flat_forest_gen_{0};
  /*! \brief Compiled native float32 flat tree arena for zero-copy float32 CPU prediction */
  mutable std::unique_ptr<FlatForestF32> flat_forest_f32_;
  mutable std::atomic<uint64_t> flat_forest_f32_gen_{0};

#ifdef USE_CUDA
  /*! \brief First order derivative of training data */
  std::vector<score_t, CHAllocator<score_t>> gradients_;
  /*! \brief Second order derivative of training data */
  std::vector<score_t, CHAllocator<score_t>> hessians_;
#else
  /*! \brief First order derivative of training data */
  std::vector<score_t, Common::AlignmentAllocator<score_t, kAlignedSize>> gradients_;
  /*! \brief Second order derivative of training data */
  std::vector<score_t, Common::AlignmentAllocator<score_t, kAlignedSize>> hessians_;
#endif
  /*! \brief Pointer to gradient vector, can be on CPU or GPU */
  score_t* gradients_pointer_;
  /*! \brief Pointer to hessian vector, can be on CPU or GPU */
  score_t* hessians_pointer_;
  /*! \brief Whether boosting is done on GPU, used for device_type=cuda */
  bool boosting_on_gpu_;
  /*! \brief Smallest sampled mean gradient magnitude this run has seen; the
   *  divergence monitor fires when the mean climbs far above it (see
   *  CheckGradientNormForDivergence). */
  double divergence_grad_floor_ = 0.0;
  #ifdef USE_CUDA
  /*! \brief Gradient vector on GPU */
  CUDAVector<score_t> cuda_gradients_;
  /*! \brief Hessian vector on GPU */
  CUDAVector<score_t> cuda_hessians_;
  /*! \brief Reusable 2 * num_classes device scratch for race-free row_mult inactive-row fill */
  CUDAVector<score_t> cuda_row_mult_fill_scratch_;
  /*! \brief Buffer for scores when boosting is on GPU but evaluation is not, used only with device_type=cuda */
  mutable std::vector<double> host_score_;
  /*! \brief Buffer for scores when boosting is not on GPU but evaluation is, used only with device_type=cuda */
  mutable CUDAVector<double> cuda_score_;
  #endif  // USE_CUDA
  #ifdef USE_METAL
  /*! \brief Reusable UMA shared gradient/hessian buffers for zero-copy Metal boosting ops */
  metal::MetalSharedScoreBuffer metal_gradients_;
  metal::MetalSharedScoreBuffer metal_hessians_;
  #endif  // USE_METAL

  /*! \brief Number of training data */
  data_size_t num_data_;
  /*! \brief Number of trees per iterations */
  int num_tree_per_iteration_;
  /*! \brief Number of class */
  int num_class_;
  /*! \brief Number of outputs stored by each tree leaf. */
  int leaf_value_dim_;
  /*! \brief Whether prediction uses one vector-valued tree per iteration. */
  bool vector_leaf_mode_;
  /*! \brief Index of label column */
  data_size_t label_idx_;
  /*! \brief number of used model */
  int num_iteration_for_pred_;
  /*! \brief Start iteration of used model */
  int start_iteration_for_pred_;
  /*! \brief Saved per-output boost_from_average bias so model_shrink_rate and DART dropout scale tree deviations, not the intercept. */
  std::vector<double> boost_from_average_bias_;
  /*! \brief Iteration index currently carrying boost_from_average_bias_ (updated by ShuffleModels). */
  int boost_from_average_iter_ = 0;
  /*! \brief Initial baseline variance V_0 for PGBM leaf variance propagation (0.0 when disabled or link-transformed). */
  double pgbm_init_var_ = 0.0;
  /*! \brief Default PGBM tree_correlation persisted across save/load and reset_parameter. */
  double pgbm_tree_correlation_ = 0.03;
  /*! \brief Per-committed-iteration model shrinkage factors (for exact rollback and early-stopping recovery). */
  std::vector<double> shrink_factors_;
  /*! \brief Owning CUDA device ordinal for CUDATree kernels launched during deferred flushes. */
  int cuda_device_id_ = 0;
  /*! \brief Whether lazy per-tree shrinkage factors need materialization before reading models_. */
  mutable std::atomic<bool> has_pending_lazy_shrink_{false};
  /*! \brief Cumulative log scale factor applied to existing trees. */
  mutable double lazy_log_scale_ = 0.0;
  /*! \brief Immutable value of lazy_log_scale_ when each tree in models_ was added. */
  mutable std::vector<double> tree_birth_log_scale_;
  /*! \brief Effective scale currently materialized into each tree in models_ relative to its unscaled birth state. */
  mutable std::vector<double> tree_materialized_scale_;
  /*! \brief Lazily captured unscaled birth values for trees mutated by MaterializeTreeScales() so subsequent
   *  prefix rollback/clone/save remains lossless even after flushing strong shrinkage. */
  mutable std::vector<std::unique_ptr<Tree::LeafScaleSnapshot>> tree_unscaled_snapshots_;
  /*! \brief Closed Nesterov phases archived when reset_parameter disables nesterov mid-training. */
  struct CompletedNesterovPhase {
    size_t start_model_idx = 0;
    size_t end_model_idx = 0;
    std::vector<double> iter_betas;
    std::vector<int> iter_ks;
    std::vector<double> applied_w;
  };
  std::vector<CompletedNesterovPhase> completed_nesterov_phases_;
  /*! \brief Nesterov-accelerated boosting (AGB) state. */
  bool nesterov_initialized_ = false;
  bool nesterov_use_lookahead_for_grad_ = false;
  int nesterov_k_ = 0;
  size_t nesterov_start_model_idx_ = 0;
  std::vector<double> nesterov_iter_betas_;
  std::vector<int> nesterov_iter_ks_;
  mutable std::vector<double> nesterov_tree_applied_w_;
  mutable std::vector<double> nesterov_tree_w_;
  mutable std::vector<double> nesterov_tree_v_;
  std::unique_ptr<ScoreUpdater> nesterov_f0_train_;
  std::unique_ptr<ScoreUpdater> nesterov_g_train_;
  std::unique_ptr<ScoreUpdater> nesterov_f_prev_train_;
  std::vector<std::unique_ptr<ScoreUpdater>> nesterov_f0_valid_;
  std::vector<std::unique_ptr<ScoreUpdater>> nesterov_g_valid_;
  std::vector<std::unique_ptr<ScoreUpdater>> nesterov_f_prev_valid_;
  std::vector<score_t> nesterov_raw_grad_host_;
  #ifdef USE_CUDA
  CUDAVector<score_t> nesterov_raw_grad_cuda_;
  #endif  // USE_CUDA
  /*! \brief Subclass hook invoked when the first iteration rolls back before any tree is committed. */
  virtual void OnFirstIterRollback() {}

  /*! \brief RAII helper that rolls back first-iteration state (BoostFromAverage score additions,
   *  partial trees, Nesterov init, gradient batch) if TrainOneIter / VectorTrainOneIter throws before commit. */
  struct ScopedFirstIterRollbackGuard {
    GBDT* owner = nullptr;
    bool armed = false;
    bool nesterov_was_uninitialized = false;

    explicit ScopedFirstIterRollbackGuard(GBDT* gbdt) : owner(gbdt) {}
    ~ScopedFirstIterRollbackGuard();
    void Arm();
    void Dismiss() { armed = false; }
    ScopedFirstIterRollbackGuard(const ScopedFirstIterRollbackGuard&) = delete;
    ScopedFirstIterRollbackGuard& operator=(const ScopedFirstIterRollbackGuard&) = delete;
  };

  /*! \brief RAII helper that activates feature_view_datasets_[iter % M] and its warm TreeLearner
   *  for the current boosting iteration without resetting or re-scoring train/valid scores. */
  struct ScopedFeatureViewGuard {
    GBDT* owner = nullptr;
    size_t view_idx = 0;
    bool active = false;
    bool swapped_learner = false;
    bool sync_cegb_on_exit = false;
    const Dataset* orig_train_data = nullptr;

    ScopedFeatureViewGuard(GBDT* gbdt, int iter);
    ~ScopedFeatureViewGuard();
    ScopedFeatureViewGuard(const ScopedFeatureViewGuard&) = delete;
    ScopedFeatureViewGuard& operator=(const ScopedFeatureViewGuard&) = delete;
  };

  /*! \brief Sync active bagging indices onto the current rotated feature-view learner when bagging_freq > 1. */
  void SyncBaggingToActiveFeatureView();
  /*! \brief Give the tree learner the current bag again, after it was replaced or reset */
  void HandBagToTreeLearner();

  /*! \brief Return the feature view Dataset used to grow iteration iter_idx (or train_data_ if none). */
  const Dataset* FeatureViewForIteration(int iter_idx) const;

  /*! \brief Aligned per-permutation training Dataset views for rotating Ordered Target Statistics. */
  std::vector<const Dataset*> feature_view_datasets_;
  /*! \brief Per-view Configs with distinct deterministic RNG seeds (slot is null when view == train_data_). */
  std::vector<std::unique_ptr<Config>> feature_view_configs_;
  /*! \brief Warm TreeLearners corresponding to feature_view_datasets_ (slot is null when view == train_data_). */
  std::vector<std::unique_ptr<TreeLearner>> feature_view_learners_;
  /*! \brief Birth Dataset pointer for each trained iteration (validated against live views before dereference). */
  std::vector<const Dataset*> iter_birth_views_;
  /*! \brief Last allowed-feature raw mask installed via SetAllowedFeatures (propagated to feature_view_learners_). */
  std::vector<uint8_t> allowed_raw_mask_;
  /*! \brief One-shot per-tree ColSampler samples for the next TrainOneIter call. */
  std::vector<std::vector<int>> next_iter_shared_feature_samples_;

  /*! \brief Shrinkage rate for one iteration */
  double shrinkage_rate_;
  virtual double RefitTreeBias(int /*tree_id*/) const { return 0.0; }
  /*!
   * \brief For refit of a sum of weighted members that are not known, one after the other: the part of the mean output of
   *        every tree but those of the first iteration that refit_decay_rate keeps. All 0 if no first tree is such a sum's.
   *
   * Later members bring their own share of the label average. The scores hold these parts until refit reaches the tree;
   * otherwise the trees before it are fitted to the missing share, which is then in the model twice.
   * of_member: iterations [begin, end) are one member of a merge; the parts are those of its trees without the weight.
   */
  std::vector<double> KeptMeansOfLaterTrees(const std::vector<uint8_t>& rebuild_first_tree, int begin_iteration,
                                            int end_iteration, bool of_member) const;
  /*!
   * \brief How refit rebuilds the first tree of an output: 0 as any other tree; 1 the tree holds the starting score and
   *        has unit shrinkage (Tree::AddBias), so its step needs the learning rate; 2 it holds the starting score times a
   *        weight and keeps its shrinkage; kConstantFirstTree the tree has no split and training, which did not start from the
   *        average, set it to the average after the gradients of the round
   *
   * \param tree_id Output of the tree
   * \param averages Whether training started from the label average
   * \param has_init_score Whether the refit starts from given scores instead, or from an offset
   * \param init_score Set to the score that the refit starts from
   */
  uint8_t FirstTreeRebuild(const Tree& first_tree, int tree_id, bool averages, bool has_init_score,
                           bool is_dart, double* init_score, double first_tree_lr = -1.0) const;
  static constexpr uint8_t kConstantFirstTree = 3;
  static constexpr uint8_t kRebuildKeepShrinkage = 4;

  /*! \brief Renew refitted leaf values for objectives with IsRenewTreeOutput() (e.g. quantile, mape, regression_l1)
   *         and blend with old_tree according to decay and old_tree->shrinkage(). */
  void RenewRefitTreeOutputs(const Tree* old_tree, Tree* new_tree, int tree_id, double decay,
                             const double* score_ptr,
                             std::function<double(const label_t*, int)> residual_getter,
                             bool allow_single_leaf = false,
                             const uint8_t* host_row_mult = nullptr,
                             const uint8_t* cuda_row_mult = nullptr) const;

  /*! \brief Learning rate of the first iteration. shrinkage_rate_ of DART is that of its last one, which dropped trees */
  double FirstTreeLearningRate() const {
    return config_->boosting == std::string("dart")
               ? BatchedShrinkage(config_->learning_rate, config_->trees_per_gradient) : TreeShrinkage();
  }

  /*! \brief Finish the refit of such a first tree: the learner blended decay * old + (1 - decay) * step, training built
   *         init_score + shrinkage * step */
  static void RebuildFirstRefitTree(const Tree& old_tree, Tree* new_tree, double init_score, double decay,
                                    double shrinkage);

  /*! \brief What to add to the scores of its output together with the refitted tree model_index */
  double KeptMeanChange(const std::vector<double>& kept_means, int model_index, bool is_first_iteration) const;
  /*! \brief Called before the trees are refitted, once the arguments are checked. */
  virtual void BeginRefitTrees() {
    if (average_output_ || HasForestTreeScales() || (continued_from_averaged_rf_ && iter_ == 0)) {
      Log::Fatal("Cannot refit a random forest with boosting=%s; use boosting=rf",
                 config_ != nullptr ? config_->boosting.c_str() : "gbdt");
    }
  }
  /*! \brief The tree to refit in place of models_[model_index], if that is not the tree itself. */
  virtual std::unique_ptr<Tree> TreeToRefit(int /*model_index*/) const { return nullptr; }
  /*! \brief Last change of a refitted tree, before it is scored. */
  virtual void FinishRefitTree(Tree* /*new_tree*/, int /*model_index*/) const {}
  /*! \brief Optional per-tree leaf post-processing during RefitTrees (e.g. RF Breiman binary leaves).
   *  Returns true when it owns the final leaf outputs and bias (skipping RefitTreeBias). */
  virtual bool ApplyRefitTreePostProcess(const Tree* /*old_tree*/, Tree* /*new_tree*/, int /*tree_id*/) {
    return false;
  }
  /*! \brief Optional post-refit score adjustment once all iterations have been refitted (e.g. RF score averaging). */
  virtual void FinalizeRefitTrees(int /*num_iterations*/) {}
  double ComputeAutomaticInitialScore(int class_id) const;
  virtual double ConstantClassScore(int class_id) const { return ComputeAutomaticInitialScore(class_id); }
  virtual void InvalidateConstClassCache() {}
  /*! \brief ResetConfig: growth slots that a subclass owns take the new config. The config they hold is still alive
   *  (their learners read it to tell what changed) */
  virtual void ResetOwnGrowthSlots(const Config* /*config*/) {}
  /*! \brief A ResetConfig failed after the learners began to take the new config. restored: all of them took the kept
   *  one back */
  virtual void OnFailedReset(bool /*restored*/) {}
  static uint64_t NextRowMultVersion();
  void SyncObjectiveRowMult(bool allow_cuda_row_mult = true) const;
  uint64_t row_mult_version_ = 0;
  bool in_refit_ = false;
  bool in_gbdt_refit_ = false;
  void CheckResetObliviousHessians(const Dataset* train_data) const;
  static void ValidateSingleTargetLabels(const ObjectiveFunction* objective_function,
                                         const Dataset* data, const char* what);
  void ValidateResetOutputTransformCompatibility(const ObjectiveFunction* objective_function) const;
  const Config* ActiveResetConfig() const {
    return (pending_reset_config_ != nullptr) ? pending_reset_config_ : config_.get();
  }

  /*! \brief Incoming config during Booster::ResetConfig before ResetConfig commits; nullptr otherwise */
  const Config* pending_reset_config_ = nullptr;
  /*! \brief Number of loaded initial models */
  int num_init_iteration_;
  /*! \brief True after RefitTrees replaces [0, num_init_iteration_) so new validation/reset datasets score them too */
  bool init_iterations_need_scoring_ = false;
  /*! \brief True when this summing booster was merged directly from an averaging RF with no own trees yet */
  bool continued_from_averaged_rf_ = false;
  /*! \brief True when train_data_'s init_score came from the initial model during continued training */
  bool continued_from_init_score_ = false;
  /*! \brief True after an in-place refit replaced trees whose predictions were already in continued init_score */
  bool refitted_dropped_init_score_ = false;
  /*! \brief Score models_[start_iter..end_iter) onto updater (using real thresholds for refitted/foreign trees) */
  void AddModelScoresToUpdater(ScoreUpdater* updater, const Dataset* data, int start_iter, int end_iter) const;
  /*! \brief Feature names */
  std::vector<std::string> feature_names_;
  std::vector<std::string> feature_infos_;
  std::vector<bool> class_need_train_;
  OOBEarlyStopping oob_early_stopping_;
  /*! \brief the training data while a feature view stands in for it (ScopedFeatureViewGuard), else nullptr */
  const Dataset* unviewed_train_data_ = nullptr;
  /*! \brief the running iteration's measurement */
  OOBLossInputs oob_inputs_;
  std::vector<double> oob_loss_before_;
  /*! \brief Argument of TreeLearner::SetTrainableTargets */
  static std::vector<bool> TrainableTargets(const ObjectiveFunction* objective, int num_targets) {
    std::vector<bool> trainable;
    for (int t = 0; objective != nullptr && num_targets > 1 && t < num_targets; ++t) {
      trainable.push_back(objective->TargetHasGradients(t));
    }
    return trainable;
  }
  bool is_constant_hessian_ = false;
  uint64_t train_data_field_version_ = 0;
  std::unique_ptr<ObjectiveFunction> loaded_objective_;
  bool average_output_;
  /*!
   * \brief How BuildMergedEnsemble changed a tree of a random forest: it is ``scale * (tree of the forest) + bias``.
   */
  struct ForestTreeScale {
    double scale;
    double bias;
    bool operator==(const ForestTreeScale& other) const { return scale == other.scale && bias == other.bias; }
    bool IsValid() const { return std::isnormal(scale) && std::isfinite(bias); }  // the scale can be divided by
  };
  /*! \brief One entry per tree if the model is a sum of merged random forests and nothing else. Refit needs them. */
  std::vector<ForestTreeScale> forest_tree_scales_;
  /*! \brief Explicitly records that a merged forest has unrecoverable tree scales (blocks uniform 1/N inference on load). */
  bool forest_scales_unknown_ = false;
  bool HasForestTreeScales() const {
    return !average_output_ && !forest_tree_scales_.empty() && forest_tree_scales_.size() == models_.size();
  }
  bool HasForestTreeScalesForRange(int start_model, int end_model) const {
    return !average_output_ && start_model >= 0 && end_model > start_model &&
           static_cast<size_t>(end_model) <= forest_tree_scales_.size() &&
           static_cast<size_t>(end_model) <= models_.size();
  }
  /*! \brief Take over from a model whose trees were copied whether it averages them, and its forest_tree_scales_. */
  void CopyForestStateFrom(const GBDT& other) {
    average_output_ = other.average_output_;
    forest_tree_scales_ = other.forest_tree_scales_;
    forest_scales_unknown_ = other.forest_scales_unknown_;
  }
  std::string ForestTreeScalesToString(int start_model, int end_model) const;
  void ParseForestTreeScales(const std::string& text);
  /*! \brief After the trees are loaded: check forest_tree_scales_, or find them for models merged before 1.5.0. */
  void CheckLoadedForestTreeScales();
  bool HasForestParameters() const { return FormatLoadedParameter().find("[boosting: rf]") != std::string::npos; }
  bool HasDartParameters() const { return FormatLoadedParameter().find("[boosting: dart]") != std::string::npos; }
  // A runtime config installed by a detached reset does not describe how the trees were trained.
  bool HasModelConfig() const { return config_ != nullptr && !detached_reset_; }
  bool HasBoostFromAverage() const {
    if (HasModelConfig()) {
      return config_->boost_from_average;
    }
    return FormatLoadedParameter().find("[boost_from_average: 0]") == std::string::npos;
  }
  bool HasBreimanForestParameters(double* out_smoothing = nullptr) const;
  double MemberLearningRate() const;
  void ComputeBreimanStatsForRefit(double* out_prior, double* out_w_neg, double* out_w_pos,
                                   bool* out_const_class) const;

  /*! \brief Family of an original member inside a non-strided merged ensemble. */
  enum class MergedMemberKind : uint8_t {
    kGBDT = 0,
    kDART = 1,
    kForest = 2,
    kForestBreiman = 3,
    kGBDTNoAvg = 4,
    kForestNoAvg = 5,
  };
  static bool IsForestMemberKind(MergedMemberKind kind) {
    return kind == MergedMemberKind::kForest || kind == MergedMemberKind::kForestBreiman ||
           kind == MergedMemberKind::kForestNoAvg;
  }
  /*!
   * \brief Per-tree provenance for a non-forest-only merged ensemble: each tree belongs to ``member_id`` of family
   *        ``kind`` and equals ``scale * (member tree) + bias``. ``RefitTrees`` uses this to refit each member
   *        independently and re-apply its weight and intercept.
   */
  struct MergedMemberTree {
    int member_id = 0;
    MergedMemberKind kind = MergedMemberKind::kGBDT;
    double scale = 1.0;
    double bias = 0.0;
    double learning_rate = 0.0;   // GBDT/DART: effective TreeShrinkage (0 -> fallback); kForestBreiman: rf_leaf_smoothing
    double orig_shrinkage = 0.0;  // > 0: original tree shrinkage before merge scaling or AddBias(bias)
    bool operator==(const MergedMemberTree& other) const {
      return member_id == other.member_id && kind == other.kind && scale == other.scale && bias == other.bias &&
             learning_rate == other.learning_rate && orig_shrinkage == other.orig_shrinkage;
    }
    bool IsValid() const {
      return member_id >= 0 && std::isnormal(scale) && std::isfinite(bias) &&
             std::isfinite(learning_rate) && learning_rate >= 0.0 &&
             std::isfinite(orig_shrinkage) && orig_shrinkage >= 0.0;
    }
  };
  std::vector<MergedMemberTree> merged_member_trees_;
  bool HasMergedMemberTrees() const {
    return !average_output_ && !merged_member_trees_.empty() && merged_member_trees_.size() == models_.size();
  }
  bool HasMergedMemberTreesForRange(int start_model, int end_model) const {
    return !average_output_ && start_model >= 0 && end_model > start_model &&
           static_cast<size_t>(end_model) <= merged_member_trees_.size() &&
           static_cast<size_t>(end_model) <= models_.size();
  }
  bool CanRefitMergedMembers() const;
  std::unique_ptr<Tree> UnscaleMergedMemberTree(int model_index) const;
  void RefitMergedMembers(
      const std::function<Tree*(const Tree*, int, const score_t*, const score_t*)>& fit_by_existing_tree,
      bool ignore_dataset_init_score);
  std::string MergedMemberTreesToString(int start_model, int end_model) const;
  void ParseMergedMemberTrees(const std::string& text);
  bool need_re_bagging_;
  bool balanced_bagging_;
  std::string loaded_parameter_;
  bool detached_reset_ = false;
  std::vector<std::string> strided_member_objectives_;
  /*! \brief loaded from FALB without the structural-stats section */
  bool falb_without_stats_ = false;
  /*! \brief loaded from FALB without the diagnostics section: every split_gain reads 0 */
  bool falb_without_diagnostics_ = false;
  std::vector<int8_t> monotone_constraints_;
  Json forced_splits_json_;
  bool linear_tree_;
  std::unique_ptr<EmbeddedCatCTRPool> cat_ctr_pool_;
  std::unique_ptr<EmbeddedFeaturePool> feature_pool_;
  std::unique_ptr<EmbeddedObliquePool> oblique_pool_;
  std::unique_ptr<FeatureNeutralizer> feature_neutralizer_;
  friend struct Compressor::GBDTAccess;
  std::unique_ptr<SampleStrategy> data_sample_strategy_;
#ifdef USE_CUDA
  std::unique_ptr<CUDAOOBLoss> cuda_oob_loss_;
  /*! \brief cuda_plan key multiclass_concurrent: declared after tree_learner_ so it destroys before slot 0 */
  std::unique_ptr<CUDAMulticlassTrainer> multiclass_trainer_;

  /*! \brief One iteration grown ahead: its trees by class (null: class not trained), the slot that grew each and its
   *  bag (nullptr: every row) */
  struct GrownRound {
    std::vector<std::unique_ptr<Tree>> trees;
    std::vector<int> slots;
    const data_size_t* bag = nullptr;
    data_size_t bag_cnt = 0;
    /*! \brief the group's job of its first tree, for CUDAForestTrainer::RewindTo */
    int first_job = 0;
  };
  /*! \brief trees_per_gradient > 1: the slots that grow a batch's trees together; declared after tree_learner_ so it
   *  destroys before slot 0 */
  std::unique_ptr<CUDAForestTrainer> batch_trainer_;
  std::deque<GrownRound> grown_rounds_;
  std::vector<std::unique_ptr<CUDAVector<data_size_t>>> batch_bags_;
#endif  // USE_CUDA
#ifdef USE_METAL
  /*! \brief Declared after tree_learner_ so secondary slots destroy before slot 0 */
  std::unique_ptr<MetalMulticlassTrainer> metal_multiclass_trainer_;
  std::unique_ptr<MetalRoundTrainer> metal_round_trainer_;
  bool warned_metal_host_gradients_ = false;
#endif  // USE_METAL
};

}  // namespace Falcata
#endif   // FALCATA_SRC_BOOSTING_GBDT_H_
