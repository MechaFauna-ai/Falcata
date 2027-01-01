/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_BOOSTING_H_
#define FALCATA_INCLUDE_FALCATA_BOOSTING_H_

#include <Falcata/config.h>
#include <Falcata/meta.h>
#include <Falcata/cat_ctr_pool.h>
#include <Falcata/feature_pool.h>
#include <Falcata/oblique_pool.h>
#include <Falcata/refit_leaves.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace Falcata {

/*! \brief forward declaration */
class Dataset;
class Tree;
struct TreeDataFrameBuffers;
class ObjectiveFunction;
class Metric;
struct PredictionEarlyStopInstance;

#ifndef FALCATA_OFFSET_HD
#ifdef __CUDACC__
#define FALCATA_OFFSET_HD __host__ __device__
#else
#define FALCATA_OFFSET_HD
#endif
#endif

/*! \brief A prediction offset to add to raw scores (Boosting::ApplyOffset); all pointers in host or device memory */
struct OffsetRequest {
  const double* scores = nullptr;      // row-major
  int64_t num_rows = 0;
  bool from_prediction = false;        // scores are predictions: convert them back to the margin first
  const double* offset = nullptr;
  int64_t num_offset = 1;              // 1 or num_rows
  bool is_exposure = false;            // offset holds exposures: add their logarithm
  bool raw_score = false;              // return raw scores, not predictions
  bool on_device = false;
  void* stream = nullptr;              // the CUDA stream the device arrays were written on
  bool deterministic = false;
  double* out = nullptr;               // may alias scores

  static const char* InvalidMessage(bool is_exposure) {
    return is_exposure ? "exposure must contain finite strictly positive values."
                       : "offset must contain finite values.";
  }
};

/*!
* \brief The interface for Boosting
*/
class FALCATA_EXPORT Boosting {
 public:
  /*! \brief virtual destructor */
  virtual ~Boosting() {}

  /*!
  * \brief Initialization logic
  * \param config Configs for boosting
  * \param train_data Training data
  * \param objective_function Training objective function
  * \param training_metrics Training metric
  */
  virtual void Init(
    const Config* config,
    const Dataset* train_data,
    const ObjectiveFunction* objective_function,
    const std::vector<const Metric*>& training_metrics) = 0;

  /*!
  * \brief Merge model from other boosting object
  Will insert to the front of current boosting object
  * \param other
  */
  virtual void MergeFrom(const Boosting* other) = 0;

  /*!
  * \brief Shuffle Existing Models
  */
  virtual void ShuffleModels(int start_iter, int end_iter) = 0;

  virtual void ResetTrainingData(const Dataset* train_data, const ObjectiveFunction* objective_function,
                                 const std::vector<const Metric*>& training_metrics) = 0;

  virtual void ResetConfig(const Config* config) = 0;

  /*!
  * \brief Set a 1-byte-per-row sample multiplicity vector row_mult[0..num_data-1].
  *        Pass nullptr to clear.
  */
  virtual void SetRowMult(const uint8_t* /*row_mult*/, data_size_t /*num_data*/) {
    Log::Fatal("SetRowMult is not supported for this boosting type");
  }

  /*!
  * \brief Register aligned training Dataset feature views for per-tree rotating Ordered Target
  *        Statistics (iteration t trains on views[t % views.size()] without re-scoring prior trees).
  *        Pass an empty vector to clear.
  */
  virtual void SetFeatureViews(const std::vector<const Dataset*>& /*views*/) {
    Log::Fatal("SetFeatureViews is not supported for this boosting type");
  }



  /*!
  * \brief Add a validation data
  * \param valid_data Validation data
  * \param valid_metrics Metric for validation data
  */
  virtual void AddValidDataset(const Dataset* valid_data,
                               const std::vector<const Metric*>& valid_metrics) = 0;

  /*!
  * \brief Replace the metrics of a validation dataset (the caller rebuilt them after an objective change)
  * \param valid_idx Index of the validation dataset, in AddValidDataset order
  * \param valid_metrics New metrics, as many as before
  */
  virtual void ResetValidMetrics(int valid_idx, const std::vector<const Metric*>& valid_metrics) = 0;

  virtual void Train(int snapshot_freq, const std::string& model_output_path) = 0;

  /*!
  * \brief Update the tree output by new training data
  */
  virtual void RefitTree(const int* tree_leaf_prediction, const size_t nrow, const size_t ncol) = 0;

  /*!
  * \brief RefitTree with leaf predictions that several refits of the same model share
  */
  virtual void RefitTreeShared(RefitLeaves* leaves);

  /*!
  * \brief Training logic
  * \param gradients nullptr for using default objective, otherwise use self-defined boosting
  * \param hessians nullptr for using default objective, otherwise use self-defined boosting
  * \return True if cannot train anymore
  */
  virtual bool TrainOneIter(const score_t* gradients, const score_t* hessians) = 0;

  /*!
  * \brief True once oob_early_stopping_window has stopped every output: TrainOneIter adds no more iterations
  */
  virtual bool IsTrainingFinished() const { return false; }

  /*!
  * \brief oob_early_stopping_window: per output (tree of an iteration), the number of iterations of the model when it
  *        stopped, 0 while it trains. Empty when the window is off
  */
  virtual std::vector<int> GetOOBStopIterations() const { return std::vector<int>(); }

  /*!
  * \brief Optional multi-iteration decoupled GPU fast path for independent multi-target objectives
  *        (multi_regression, multi_label). Returns true if handled, false to fall back to TrainOneIter loop.
  */
  virtual bool TryTrainManyItersDecoupled(int /*num_iters*/,
                                          bool /*stop_on_empty_tree*/,
                                          int* /*out_completed_iters*/,
                                          bool* /*out_produced_empty*/) {
    return false;
  }

  /*!
  * \brief Rollback one iteration
  */
  virtual void RollbackOneIter() = 0;

  /*!
  * \brief Rollback to a specific total iteration count, restoring exact tree scales and rebuilding scores once.
  * \param target_iteration Total iteration count to keep (>= num_init_iteration; >= GetCurrentIteration() is a no-op)
  */
  virtual void RollbackToIteration(int target_iteration) = 0;

  /*!
  * \brief Whether keeping trees past target_iteration alters predictions or stateful objective history at
  *        target_iteration (for example, model_shrink_rate, nesterov, or stateful dual/dispersion objectives).
  * \param target_iteration Target total iteration count
  * \return True if RollbackToIteration(target_iteration) is required to reproduce the checkpoint at target_iteration
  */
  virtual bool NeedsPrefixRollback(int /*target_iteration*/) const { return false; }

  /*!
  * \brief return current iteration
  */
  virtual int GetCurrentIteration() const = 0;

  /*!
  * \brief Get evaluation result at data_idx data
  * \param data_idx 0: training data, 1: 1st validation data
  * \return evaluation result
  */
  virtual std::vector<double> GetEvalAt(int data_idx) const = 0;

  /*!
  * \brief Get current training score
  * \param out_len length of returned score
  * \return training score
  */
  virtual const double* GetTrainingScore(int64_t* out_len) = 0;

  /*!
  * \brief Get prediction result at data_idx data
  * \param data_idx 0: training data, 1: 1st validation data
  * \return out_len length of returned score
  */
  virtual int64_t GetNumPredictAt(int data_idx) const = 0;

  /*!
  * \brief Get prediction result at data_idx data
  * \param data_idx 0: training data, 1: 1st validation data
  * \param result used to store prediction result, should allocate memory before call this function
  * \param out_len length of returned score
  */
  virtual void GetPredictAt(int data_idx, double* result, int64_t* out_len) = 0;

  virtual int NumPredictOneRow(int start_iteration, int num_iteration, bool is_pred_leaf, bool is_pred_contrib) const = 0;

  /*!
  * \brief Prediction for one record, not sigmoid transform
  * \param feature_values Feature value on this record
  * \param output Prediction result for this record
  * \param early_stop Early stopping instance. If nullptr, no early stopping is applied and all models are evaluated.
  */
  virtual void PredictRaw(const double* features, double* output,
                          const PredictionEarlyStopInstance* early_stop) const = 0;

  virtual void PredictRawByMap(const std::unordered_map<int, double>& features, double* output,
                               const PredictionEarlyStopInstance* early_stop) const = 0;


  /*!
  * \brief Prediction for one record, sigmoid transformation will be used if needed
  * \param feature_values Feature value on this record
  * \param output Prediction result for this record
  * \param early_stop Early stopping instance. If nullptr, no early stopping is applied and all models are evaluated.
  */
  virtual void Predict(const double* features, double* output,
                       const PredictionEarlyStopInstance* early_stop) const = 0;

  virtual void PredictByMap(const std::unordered_map<int, double>& features, double* output,
                            const PredictionEarlyStopInstance* early_stop) const = 0;


  /*!
  * \brief Prediction for one record with leaf index
  * \param feature_values Feature value on this record
  * \param output Prediction result for this record
  */
  virtual void PredictLeafIndex(
    const double* features, double* output) const = 0;

  virtual void PredictLeafIndexByMap(
    const std::unordered_map<int, double>& features, double* output) const = 0;

  /*!
  * \brief Feature contributions for the model's prediction of one record
  * \param feature_values Feature value on this record
  * \param output Prediction result for this record
  */
  virtual void PredictContrib(const double* features, double* output) const = 0;

  virtual void PredictContribByMap(const std::unordered_map<int, double>& features,
                                   std::vector<std::unordered_map<int, double>>* output) const = 0;

  /*!
  * \brief Dump model to json format string
  * \param start_iteration The model will be saved start from
  * \param num_iteration Number of iterations that want to dump, -1 means dump all
  * \param feature_importance_type Type of feature importance, 0: split, 1: gain
  * \return Json format string of model
  */
  virtual std::string DumpModel(int start_iteration, int num_iteration, int feature_importance_type) const = 0;

  /*!
  * \brief Query required buffer sizes for columnar tree dataframe export.
  */
  virtual void GetTreesToDataFrameSizes(int /*start_iteration*/,
                                        int /*num_iteration*/,
                                        int64_t* /*out_num_nodes*/,
                                        int64_t* /*out_node_index_buf_len*/,
                                        int64_t* /*out_cat_threshold_buf_len*/) const {
    Log::Fatal("TreesToDataFrame is not implemented for this boosting type");
  }

  /*!
  * \brief Export trees directly into caller-allocated columnar dataframe buffers.
  */
  virtual void TreesToDataFrame(int /*start_iteration*/,
                                int /*num_iteration*/,
                                int64_t /*num_nodes*/,
                                int64_t /*node_index_buf_len*/,
                                int64_t /*cat_threshold_buf_len*/,
                                const TreeDataFrameBuffers& /*bufs*/,
                                uint32_t* /*out_flags*/) const {
    Log::Fatal("TreesToDataFrame is not implemented for this boosting type");
  }

  /*!
  * \brief Collect all numeric split thresholds for ``feature_idx`` across iterations
  *        ``[start_iteration, start_iteration + num_iteration)`` (or all remaining iterations if ``num_iteration <= 0``).
  */
  virtual void GetSplitThresholds(int /*start_iteration*/,
                                  int /*num_iteration*/,
                                  int /*feature_idx*/,
                                  std::vector<double>* /*out*/) const {
    Log::Fatal("GetSplitThresholds is not implemented for this boosting type");
  }

  /*!
  * \brief Translate model to if-else statement
  * \param num_iteration Number of iterations that want to translate, -1 means translate all
  * \return if-else format codes of model
  */
  virtual std::string ModelToIfElse(int num_iteration) const = 0;

  /*!
  * \brief Translate model to if-else statement
  * \param num_iteration Number of iterations that want to translate, -1 means translate all
  * \param filename Filename that want to save to
  * \return is_finish Is training finished or not
  */
  virtual bool SaveModelToIfElse(int num_iteration, const char* filename) const = 0;

  /*!
  * \brief Save model to file
  * \param start_iteration The model will be saved start from
  * \param num_iterations Number of model that want to save, -1 means save all
  * \param feature_importance_type Type of feature importance, 0: split, 1: gain
  * \param filename Filename that want to save to
  * \return true if succeeded
  */
  virtual bool SaveModelToFile(int start_iteration, int num_iterations, int feature_importance_type, const char* filename) const = 0;

  /*!
  * \brief Save model to string
  * \param start_iteration The model will be saved start from
  * \param num_iterations Number of model that want to save, -1 means save all
  * \param feature_importance_type Type of feature importance, 0: split, 1: gain
  * \return Non-empty string if succeeded
  */
  virtual std::string SaveModelToString(int start_iteration, int num_iterations, int feature_importance_type) const = 0;

  /*!
  * \brief Restore from a serialized string
  * \param buffer The content of model
  * \param len The length of buffer
  * \return true if succeeded
  */
  virtual bool LoadModelFromString(const char* buffer, size_t len) = 0;

  /*!
  * \brief Save model in the FALB binary format. Boosting types that do not
  *        implement it fail loudly rather than silently emitting text.
  */
  virtual std::string SaveModelToBinary(int /*start_iteration*/, int /*num_iterations*/,
                                        int /*feature_importance_type*/,
                                        bool /*with_stats*/,
                                        bool /*with_diagnostics*/,
                                        bool /*f32_leaves*/,
                                        int /*compress_level*/) const {
    Log::Fatal("FALB binary serialization is not implemented for this boosting type");
    return std::string();
  }

  /*! \brief Restore from a FALB binary model. */
  virtual bool LoadModelFromBinary(const char* /*buffer*/, size_t /*len*/) {
    Log::Fatal("FALB binary deserialization is not implemented for this boosting type");
    return false;
  }

  /*! \brief Export model to Treelite v4/v5 JSON (optionally expanding 1-way embedded pools). */
  virtual std::string ExportTreeliteJson(int /*start_iteration*/, int /*num_iterations*/,
                                         bool /*expand_pools*/, bool /*raw_score*/) const {
    Log::Fatal("Treelite JSON export is not implemented for this boosting type");
    return std::string();
  }

  /*! \brief Export model to standalone ONNX protobuf binary (.onnx). */
  virtual std::vector<char> ExportOnnx(int /*start_iteration*/, int /*num_iterations*/,
                                       const std::string& /*model_name*/,
                                       bool /*raw_score*/) const {
    Log::Fatal("ONNX export is not implemented for this boosting type");
    return std::vector<char>();
  }

  /*! \brief Export model to PMML 4.4 XML (.pmml). */
  virtual std::string ExportPmml(int /*start_iteration*/, int /*num_iterations*/,
                                 const std::string& /*model_name*/,
                                 bool /*raw_score*/) const {
    Log::Fatal("PMML export is not implemented for this boosting type");
    return std::string();
  }

  /*!
   * \brief Text model that stock LightGBM predicts identically; fails for any model where it would not.
   * What LightGBM gets wrong besides the predictions is added to the warnings, one sentence or two per entry.
   */
  virtual std::string ExportLightGBMModel(int /*start_iteration*/, int /*num_iterations*/,
                                          int /*feature_importance_type*/,
                                          std::vector<std::string>* /*warnings*/) const {
    Log::Fatal("Stock LightGBM cannot represent this model: it is a composite of several models");
    return std::string();
  }

  /*! \brief Import an XGBoost JSON model directly into memory. */
  virtual bool LoadModelFromXGBoostJson(
      const char* /*buffer*/, size_t /*len*/,
      const std::vector<std::string>* /*feature_names*/) {
    Log::Fatal("XGBoost JSON import is not implemented for this boosting type");
    return false;
  }

  /*! \brief Import a CatBoost JSON model directly into memory. */
  virtual bool LoadModelFromCatBoostJson(
      const char* /*buffer*/, size_t /*len*/,
      const std::vector<std::string>* /*feature_names*/) {
    Log::Fatal("CatBoost JSON import is not implemented for this boosting type");
    return false;
  }

  /*!
  * \brief Calculate feature importances
  * \param num_iteration Number of model that want to use for feature importance, -1 means use all
  * \param importance_type: 0 for split, 1 for gain
  * \return vector of feature_importance
  */
  virtual std::vector<double> FeatureImportance(int num_iteration, int importance_type) const = 0;

  /*!
  * \brief Calculate feature importances separately for every raw model output (target, class, ...)
  * \param num_iteration Number of iterations to use, <= 0 means use all
  * \param importance_type: 0 for split, 1 for gain (the only type a vector-leaf model supports)
  * \param[out] out_num_outputs Number of outputs (rows)
  * \return Row-major [output][feature] importances; summed over the outputs they are FeatureImportance's
  */
  virtual std::vector<double> FeatureImportancePerOutput(int num_iteration, int importance_type,
                                                         int* out_num_outputs) const = 0;

  /*! \brief Raise an error if FeatureImportancePerOutput does not support importance_type for this model */
  void CheckImportancePerOutput(int importance_type) const {
    if (importance_type != 0 && importance_type != 1) {
      Log::Fatal("Unknown importance type: only support split=0 and gain=1");
    }
    if (importance_type == 0 && LeafValueDim() > 1) {
      Log::Fatal("Split importance per output is not defined for vector-leaf models: every split serves all %d outputs. "
                 "Use gain importance, or the split importance summed over the outputs", LeafValueDim());
    }
  }

  /*!
  * \brief Calculate upper bound value
  * \return max possible value
  */
  virtual double GetUpperBoundValue() const = 0;

  /*!
  * \brief Calculate lower bound value
  * \return min possible value
  */
  virtual double GetLowerBoundValue() const = 0;

  /*!
  * \brief Get max feature index of this model
  * \return Max feature index of this model
  */
  virtual int MaxFeatureIdx() const = 0;

  /*!
  * \brief Get feature names of this model
  * \return Feature names of this model
  */
  virtual std::vector<std::string> FeatureNames() const = 0;

  /*!
  * \brief Get index of label column
  * \return index of label column
  */
  virtual int LabelIdx() const = 0;

  /*!
  * \brief Get number of weak sub-models
  * \return Number of weak sub-models
  */
  virtual int NumberOfTotalModel() const = 0;

  /*!
  * \brief Get number of models per iteration
  * \return Number of models per iteration
  */
  virtual int NumModelPerIteration() const = 0;

  /*!
  * \brief Get number of classes
  * \return Number of classes
  */
  virtual int NumberOfClasses() const = 0;

  /*! \brief The prediction should be accurate or not. True will disable early stopping for prediction. */
  virtual bool NeedAccuratePrediction() const = 0;

  /*!
  * \brief Initial work for the prediction
  * \param start_iteration Start index of the iteration to predict
  * \param num_iteration number of used iteration
  * \param is_pred_contrib
  */
  virtual void InitPredict(int start_iteration, int num_iteration, bool is_pred_contrib) = 0;

  /*!
  * \brief The iterations a prediction uses, resolved like InitPredict but without changing the model, so that
  *        predictors with different ranges can coexist (a Predictor captures its range at construction; with the
  *        shared InitPredict state, a later or concurrent prediction with another range changed it under it)
  */
  struct PredictRange {
    int start_iteration = 0;
    int num_iteration = 0;
  };
  virtual PredictRange ResolvePredictRange(int start_iteration, int num_iteration, bool is_pred_contrib) const = 0;

  /*! \brief PredictRaw / Predict / PredictLeafIndex / PredictContrib over an explicit iteration range */
  virtual void PredictRawInRange(const double* features, double* output, const PredictionEarlyStopInstance* early_stop,
                                 const PredictRange& range) const = 0;
  virtual void PredictRawByMapInRange(const std::unordered_map<int, double>& features, double* output,
                                      const PredictionEarlyStopInstance* early_stop,
                                      const PredictRange& range) const = 0;
  virtual void PredictInRange(const double* features, double* output, const PredictionEarlyStopInstance* early_stop,
                              const PredictRange& range) const = 0;
  virtual void PredictByMapInRange(const std::unordered_map<int, double>& features, double* output,
                                   const PredictionEarlyStopInstance* early_stop, const PredictRange& range) const = 0;
  virtual void PredictLeafIndexInRange(const double* features, double* output, const PredictRange& range) const = 0;
  virtual void PredictLeafIndexByMapInRange(const std::unordered_map<int, double>& features, double* output,
                                            const PredictRange& range) const = 0;
  virtual void PredictContribInRange(const double* features, double* output, const PredictRange& range) const = 0;
  virtual void PredictContribByMapInRange(const std::unordered_map<int, double>& features,
                                          std::vector<std::unordered_map<int, double>>* output,
                                          const PredictRange& range) const = 0;

  /*!
  * \brief Predict a batch of dense rows (each pointer has at least MaxFeatureIdx() + 1 doubles)
  *        over an explicit iteration range. Default implementation falls back to row-by-row calls.
  */
  virtual void PredictDenseBatchInRange(const double* const* rows, int num_rows, double* output,
                                        bool is_raw_score, const PredictionEarlyStopInstance* early_stop,
                                        const PredictRange& range) const {
    const int num_out = NumPredictOneRow(range.start_iteration, range.num_iteration, false, false);
    for (int r = 0; r < num_rows; ++r) {
      double* out_row = output + static_cast<size_t>(r) * static_cast<size_t>(num_out);
      if (is_raw_score) {
        PredictRawInRange(rows[r], out_row, early_stop, range);
      } else {
        PredictInRange(rows[r], out_row, early_stop, range);
      }
    }
  }

  /*!
  * \brief Predict leaf indices for a batch of dense rows (each pointer has at least MaxFeatureIdx() + 1 doubles)
  *        over an explicit iteration range. Default implementation falls back to row-by-row calls.
  */
  virtual void PredictLeafIndexBatchInRange(const double* const* rows, int num_rows, double* output,
                                            const PredictRange& range) const {
    const int num_out = NumPredictOneRow(range.start_iteration, range.num_iteration, true, false);
    for (int r = 0; r < num_rows; ++r) {
      PredictLeafIndexInRange(rows[r], output + static_cast<size_t>(r) * static_cast<size_t>(num_out), range);
    }
  }

  /*!
  * \brief Whether dense float64 rows need kZeroThreshold sanitization (0 < |v| <= kZeroThreshold -> 0.0)
  *        to guarantee bit-identical output. True conservatively by default; false when every split in the
  *        forest is a numerical split with |threshold| > kZeroThreshold or a categorical split, and no
  *        linear leaf has active feature terms.
  */
  virtual bool NeedsZeroThresholdSanitize() const { return true; }

  /*!
  * \brief Whether this boosting model supports zero-copy native float32 dense prediction
  *        (all trees are flat numerical/constant trees representable in FlatForestF32).
  */
  virtual bool SupportsDenseFloatPredict() const { return false; }

  /*!
  * \brief Predict raw scores for one dense float32 row (length >= MaxFeatureIdx() + 1)
  *        over an explicit iteration range. Valid only when SupportsDenseFloatPredict() is true.
  */
  virtual void PredictRawFloatInRange(const float* /*features*/, double* /*output*/,
                                      const PredictRange& /*range*/) const {
    Log::Fatal("Native float32 prediction is not supported for this boosting type");
  }

  /*!
  * \brief Predict transformed scores for one dense float32 row (length >= MaxFeatureIdx() + 1)
  *        over an explicit iteration range. Valid only when SupportsDenseFloatPredict() is true.
  */
  virtual void PredictFloatInRange(const float* /*features*/, double* /*output*/,
                                   const PredictRange& /*range*/) const {
    Log::Fatal("Native float32 prediction is not supported for this boosting type");
  }

  /*!
  * \brief Predict a batch of dense float32 rows (each pointer has at least MaxFeatureIdx() + 1 floats)
  *        over an explicit iteration range. Valid only when SupportsDenseFloatPredict() is true.
  */
  virtual void PredictDenseBatchFloatInRange(const float* const* /*rows*/, int /*num_rows*/, double* /*output*/,
                                             bool /*is_raw_score*/, const PredictRange& /*range*/) const {
    Log::Fatal("Native float32 batch prediction is not supported for this boosting type");
  }

  /*!
  * \brief What a predictor that evaluates the trees itself (the CUDA predictor) needs: the trees of an iteration
  *        range in the order PredictRawInRange adds them, and how they map to outputs
  */
  struct TreeRangeView {
    /*! \brief trees in prediction order: iteration by iteration, and within an iteration tree k feeds output k */
    std::vector<const Tree*> trees;
    /*! \brief trees per iteration (num_class for multiclass, 1 for vector leaves) */
    int num_tree_per_iteration = 1;
    /*! \brief raw outputs per row (NumOutputPerIteration) */
    int num_output = 1;
    /*! \brief true when every tree adds a vector of num_output values (vector-leaf models) */
    bool vector_leaf = false;
    /*! \brief number of input features the model expects (MaxFeatureIdx() + 1) */
    int num_feature = 0;
  };
  virtual TreeRangeView TreesInRange(const PredictRange& /*range*/) const {
    Log::Fatal("This boosting type does not expose its trees to device predictors");
    return TreeRangeView();
  }

  /*! \brief TreesInRange without the tree list (the shape fields only): what a prediction from a packed copy needs */
  virtual TreeRangeView RangeShape(const PredictRange& /*range*/) const {
    Log::Fatal("This boosting type does not expose its trees to device predictors");
    return TreeRangeView();
  }

  /*!
  * \brief Turn the raw scores of one row (as PredictRawInRange leaves them) into the normal prediction, in place:
  *        the average of a forest, then the objective's output transform; PredictInRange applies exactly this
  */
  virtual void ConvertRawToPrediction(double* /*output*/, const PredictRange& /*range*/) const {
    Log::Fatal("This boosting type does not convert raw scores for device predictors");
  }

  /*! \brief The objective that converts the raw scores, nullptr when there is none */
  virtual const ObjectiveFunction* GetObjectiveFunction() const { return nullptr; }

  /*! \brief Apply the objective's link inverse transform to row-major raw scores (without RF averaging). */
  virtual void ConvertOutputScores(int64_t num_rows, const double* raw_scores, double* out_scores) const {
    const int64_t n = num_rows * static_cast<int64_t>(NumberOfClasses());
    for (int64_t i = 0; i < n; ++i) {
      out_scores[i] = raw_scores[i];
    }
  }

  /*! \brief Whether ConvertRawToPrediction can change a raw score (an average or an objective with a transform) */
  virtual bool HasOutputConversion() const { return true; }

  /*!
  * \brief Description of ConvertRawToPrediction for device-side execution in CUDAPredictor.
  *        When average_divisor > 1, raw scores are first divided by average_divisor, then the
  *        objective transform `kind` is applied.
  */
  struct OutputConversion {
    enum Kind {
      kNone = 0,           // identity (no objective transform)
      kSigmoid = 1,        // 1.0 / (1.0 + exp(-param * x))
      kSoftmax = 2,        // row-wise softmax over num_output classes
      kExp = 3,            // exp(x)
      kRegSqrt = 4,        // Sign(x) * x * x
      kSoftplus = 5,       // max(x, 0.0) + log1p(exp(-fabs(x)))
      kNormalize = 6,      // row-wise max(x, 0.0) / sum_j max(x_j, 0.0), uniform 1/K if sum <= 0
      kMeanVariance = 7,   // 2-output [mu, log_std] -> [mu, exp(2 * clamp(log_std))]
      kSortQuantiles = 8,  // row-wise ascending sort for non-crossing multi-quantile outputs
      kHostOnly = 9,       // unsupported on device: fall back to host ConvertRawToPrediction
      kDistributional = 10,  // multi-parameter distributional output transform (param encodes DistFamily)
      kOrdinalCDF = 11,      // sigmoid, then row-wise monotone tail probabilities (param: outputs with threshold <= 0)
    };
    Kind kind = kHostOnly;
    double param = 1.0;
    int average_divisor = 0;
    bool is_noop() const { return kind == kNone && average_divisor <= 1; }
    bool is_rowwise() const {
      return kind == kSoftmax || kind == kNormalize || kind == kMeanVariance || kind == kSortQuantiles ||
             kind == kDistributional || kind == kOrdinalCDF;
    }
    bool uses_transcendental() const {
      return kind == kSigmoid || kind == kSoftmax || kind == kExp || kind == kSoftplus || kind == kMeanVariance ||
             kind == kDistributional || kind == kOrdinalCDF;
    }
  };

  /*!
  * \brief The inverse of the elementwise output conversions, on the host and in kernels. A blend can leave the range of
  *        the conversion: probabilities are limited to [0, 1], and where only negative values are out of range, the
  *        caller converts the magnitude of a negative prediction and restores its sign.
  */
  struct OutputToMargin {
    static bool Supports(const OutputConversion& conv) {
      return conv.kind == OutputConversion::kNone || conv.kind == OutputConversion::kSigmoid ||
             conv.kind == OutputConversion::kExp || conv.kind == OutputConversion::kRegSqrt ||
             conv.kind == OutputConversion::kSoftplus;
    }
    FALCATA_OFFSET_HD static bool Negate(int kind, double prediction) {
      return prediction < 0.0 && (kind == OutputConversion::kExp || kind == OutputConversion::kSoftplus);
    }
    FALCATA_OFFSET_HD static double Convert(int kind, double param, double prediction) {
      switch (kind) {
        case OutputConversion::kSigmoid:
          prediction = prediction < 0.0 ? 0.0 : (prediction > 1.0 ? 1.0 : prediction);
          return (log(prediction) - log1p(-prediction)) / param;
        case OutputConversion::kExp:
          return log(prediction);
        case OutputConversion::kRegSqrt:
          return prediction < 0.0 ? -sqrt(-prediction) : sqrt(prediction);
        case OutputConversion::kSoftplus:
          return prediction + log(-expm1(-prediction));
        default:
          return prediction;
      }
    }
  };

  virtual OutputConversion DescribeOutputConversion(const PredictRange& /*range*/) const {
    OutputConversion conv;
    conv.kind = HasOutputConversion() ? OutputConversion::kHostOnly : OutputConversion::kNone;
    return conv;
  }

  /*! \brief Like DescribeOutputConversion, resolving the objective's link independently of OutputTemperature(). */
  OutputConversion DescribeObjectiveOutputConversion(const PredictRange& range) const;

  /*! \brief Add an offset to host scores with num_output values per row and convert them (FLC_BoosterApplyOffset) */
  void ApplyOffsetOnHost(const PredictRange& range, int num_output, const OffsetRequest& request) const;

  /*! \brief Stored PGBM initial variance V_0 (0.0 when unset). */
  virtual double PGBMInitVar() const { return 0.0; }

  /*! \brief Default PGBM tree_correlation persisted on the model (0.03 if unavailable). */
  virtual double DefaultPGBMTreeCorrelation() const { return 0.03; }

  /*! \brief Update the model's persisted PGBM tree_correlation without mutating training config. */
  virtual void SetPGBMTreeCorrelation(double /*corr*/) {
    Log::Fatal("SetPGBMTreeCorrelation is not supported for this boosting model.");
  }

  /*! \brief Whether all trees in [start_iteration, start_iteration + num_iteration) carry PGBM leaf_var_. */
  virtual bool HasPGBMLeafVariance(int /*start_iteration*/, int /*num_iteration*/) const { return false; }

  /*! \brief Pack flattened leaf_offsets[M+1], leaf_values[total_leaves], leaf_vars[total_leaves] for PGBM range. */
  virtual void PackPGBMLeafTables(int /*start_iteration*/,
                                  int /*num_iteration*/,
                                  std::vector<int64_t>* /*out_leaf_offsets*/,
                                  std::vector<double>* /*out_leaf_values*/,
                                  std::vector<double>* /*out_leaf_vars*/) const {
    Log::Fatal("PackPGBMLeafTables is not supported for this boosting model.");
  }

  /*! \brief Overflow-safe single-tree PGBM variance propagation step (Eq. 16). */
  static inline double PropagatePGBMVarianceStep(double var, double lv, double tree_correlation) {
    if (!(lv > 0.0)) {
      return var;
    }
    double next_v;
    if (tree_correlation == 0.0) {
      next_v = var + lv;
    } else {
      const double cross = 2.0 * tree_correlation * (std::sqrt(var) * std::sqrt(lv));
      next_v = var + lv - cross;
    }
    if (std::isnan(next_v) || next_v <= 0.0) {
      return 0.0;
    }
    if (!std::isfinite(next_v)) {
      return std::numeric_limits<double>::max();
    }
    return next_v;
  }

  /*! \brief Apply objective output conversion to PGBM (mean, var) in place (for device-known transforms). */
  static inline void ApplyPGBMOutputConversion(const OutputConversion& conv, double* io_mu, double* io_var) {
    const double kMaxDbl = std::numeric_limits<double>::max();
    double v = 0.0;
    if (*io_var > 0.0) {
      v = std::isfinite(*io_var) ? *io_var : kMaxDbl;
    }
    switch (conv.kind) {
      case OutputConversion::kNone:
        *io_var = v;
        break;
      case OutputConversion::kExp: {
        // Exact LogNormal moments for Y = exp(Z), Z ~ Normal(mu, var), evaluated in log space to avoid spurious 0.
        const double m = *io_mu;
        const double log_mean = m + 0.5 * v;
        const double mean_y = (log_mean > 709.0) ? kMaxDbl : std::exp(log_mean);
        double var_y = 0.0;
        if (v > 0.0) {
          const double log_expm1_v = (v > 700.0) ? v : std::log(std::expm1(v));
          const double log_var = log_expm1_v + 2.0 * m + v;
          if (std::isnan(log_var)) {
            var_y = 0.0;
          } else if (log_var > 709.0) {
            var_y = kMaxDbl;
          } else {
            var_y = std::exp(log_var);
          }
        }
        *io_mu = std::isfinite(mean_y) ? mean_y : kMaxDbl;
        *io_var = (var_y >= 0.0) ? (std::isfinite(var_y) ? var_y : kMaxDbl) : 0.0;
        break;
      }
      case OutputConversion::kSigmoid: {
        const double z = conv.param * (*io_mu);
        double p = 0.5;
        if (z >= 0.0) {
          p = 1.0 / (1.0 + std::exp(-z));
        } else {
          const double ez = std::exp(z);
          p = ez / (1.0 + ez);
        }
        const double deriv = conv.param * p * (1.0 - p);
        const double var_p = deriv * deriv * v;
        *io_mu = p;
        *io_var = (var_p >= 0.0) ? (std::isfinite(var_p) ? var_p : kMaxDbl) : 0.0;
        break;
      }
      case OutputConversion::kRegSqrt: {
        // Exact signed-square Gaussian moments for Y = sign(Z) * Z^2, Z ~ Normal(m, v).
        const double m = *io_mu;
        if (!(v > 0.0)) {
          *io_mu = (m >= 0.0) ? (m * m) : (-m * m);
          *io_var = 0.0;
          break;
        }
        constexpr double kInvSqrt2 = 0.70710678118654752440;
        constexpr double kInvSqrt2Pi = 0.39894228040143267794;
        const double s = std::sqrt(v);
        const double u = m / s;
        const double erf_val = std::erf(u * kInvSqrt2);
        const double phi_val = kInvSqrt2Pi * std::exp(-0.5 * u * u);
        const double m2 = m * m;
        const double ez = (m2 + v) * erf_val + 2.0 * m * s * phi_val;
        const double ez2 = m2 * m2 + 6.0 * m2 * v + 3.0 * v * v;
        const double var_y = ez2 - ez * ez;
        *io_mu = std::isfinite(ez) ? ez : ((m >= 0.0) ? kMaxDbl : -kMaxDbl);
        if (!std::isfinite(ez2) || (std::isfinite(var_y) == false && !std::isnan(var_y))) {
          *io_var = kMaxDbl;
        } else {
          *io_var = (var_y > 0.0) ? var_y : 0.0;
        }
        break;
      }
      case OutputConversion::kSoftplus: {
        const double m = *io_mu;
        const double sp = (m > 0.0) ? (m + std::log1p(std::exp(-m))) : std::log1p(std::exp(m));
        const double sig = (m >= 0.0) ? (1.0 / (1.0 + std::exp(-m))) : (std::exp(m) / (1.0 + std::exp(m)));
        const double var_y = sig * sig * v;
        *io_mu = sp;
        *io_var = (var_y >= 0.0) ? (std::isfinite(var_y) ? var_y : kMaxDbl) : 0.0;
        break;
      }
      default:
        *io_var = v;
        break;
    }
  }

  /*! \brief Validated single-row CPU PGBM (mean, variance) evaluation over [start_iteration, start_iteration + num_iteration). */
  virtual void PredictPGBMRow(const double* /*features*/,
                              int /*start_iteration*/,
                              int /*num_iteration*/,
                              double /*tree_correlation*/,
                              double /*init_var*/,
                              bool /*raw_score*/,
                              double* /*out_mean*/,
                              double* /*out_var*/) const {
    Log::Fatal("PredictPGBMRow is not supported for this boosting model.");
  }

  /*! \brief Unchecked inner-loop single-row CPU PGBM evaluation (caller must have validated & flushed shrinkage). */
  virtual void PredictPGBMRowUnchecked(const double* /*features*/,
                                       const PredictRange& /*range*/,
                                       double /*tree_correlation*/,
                                       double /*init_var*/,
                                       bool /*raw_score*/,
                                       double* /*out_mean*/,
                                       double* /*out_var*/) const {
    Log::Fatal("PredictPGBMRowUnchecked is not supported for this boosting model.");
  }

  /*! \brief Virtual ensemble uncertainty aggregation kind for C_API_VIRTUAL_ENSEMBLE_TOTAL_UNCERTAINTY. */
  enum class VirtualUncertaintyKind : int {
    kRegression = 0,       // [mean, knowledge_var] (width 2, C == 1)
    kMeanVariance = 1,     // [mean, knowledge_var, data_var] (width 3, C == 2)
    kBinary = 2,           // [mean_prob, knowledge_mi, data_entropy] (width 3, C == 1)
    kMulticlass = 3,       // [total_entropy, knowledge_mi, data_entropy] (width 3, C >= 2)
    kMultiRegression = 4,  // [mean_0, var_0, ..., mean_{C-1}, var_{C-1}] (width 2*C, C > 1)
  };

  /*! \brief Compute strictly increasing iteration endpoints e_0 < e_1 < ... < e_{K-1} == end_iter
   *         for a virtual ensemble of K members. When start_iteration <= 0, defaults the first
   *         endpoint to max(1, end_iter / 2) (CatBoost burn-in convention). */
  static std::vector<int> ComputeVirtualEnsembleEndpoints(int total_iterations,
                                                          int start_iteration,
                                                          int num_iteration,
                                                          int virtual_ensembles_count) {
    if (virtual_ensembles_count < 2) {
      Log::Fatal("virtual_ensembles_count must be >= 2, got %d", virtual_ensembles_count);
    }
    if (total_iterations <= 0) {
      Log::Fatal("Cannot compute virtual ensemble on a model with 0 iterations.");
    }
    int end_iter = total_iterations;
    if (num_iteration > 0) {
      end_iter = std::min(total_iterations, num_iteration);
    }
    if (end_iter < virtual_ensembles_count) {
      Log::Fatal("virtual_ensembles_count (%d) cannot exceed effective num_iteration (%d).",
                 virtual_ensembles_count, end_iter);
    }
    int first_end = (start_iteration > 0) ? std::min(start_iteration, end_iter)
                                          : std::max(1, end_iter / 2);
    if (end_iter - first_end + 1 < virtual_ensembles_count) {
      first_end = end_iter - virtual_ensembles_count + 1;
    }
    std::vector<int> endpoints(static_cast<size_t>(virtual_ensembles_count));
    const int64_t span = static_cast<int64_t>(end_iter) - static_cast<int64_t>(first_end);
    const int64_t denom = static_cast<int64_t>(virtual_ensembles_count - 1);
    for (int m = 0; m < virtual_ensembles_count; ++m) {
      endpoints[static_cast<size_t>(m)] =
          first_end + static_cast<int>((span * static_cast<int64_t>(m)) / denom);
    }
    return endpoints;
  }

  static VirtualUncertaintyKind ResolveVirtualUncertaintyKind(const OutputConversion& conv,
                                                              int num_output,
                                                              bool raw_score) {
    if (!raw_score) {
      if (conv.kind == OutputConversion::kMeanVariance && num_output == 2) {
        return VirtualUncertaintyKind::kMeanVariance;
      }
      if (conv.kind == OutputConversion::kSigmoid && num_output == 1) {
        return VirtualUncertaintyKind::kBinary;
      }
      if ((conv.kind == OutputConversion::kSoftmax || conv.kind == OutputConversion::kNormalize) &&
          num_output >= 2) {
        return VirtualUncertaintyKind::kMulticlass;
      }
    }
    return (num_output > 1) ? VirtualUncertaintyKind::kMultiRegression
                            : VirtualUncertaintyKind::kRegression;
  }

  static int VirtualEnsembleOutputWidth(int predict_type,
                                        int virtual_ensembles_count,
                                        int num_output,
                                        const OutputConversion& conv,
                                        bool raw_score) {
    int64_t width64 = 2;
    if (predict_type == 0) {  // C_API_VIRTUAL_ENSEMBLE_MEMBERS
      width64 = static_cast<int64_t>(virtual_ensembles_count) * static_cast<int64_t>(num_output);
    } else {
      const VirtualUncertaintyKind uk = ResolveVirtualUncertaintyKind(conv, num_output, raw_score);
      switch (uk) {
        case VirtualUncertaintyKind::kRegression:
          width64 = 2;
          break;
        case VirtualUncertaintyKind::kMeanVariance:
        case VirtualUncertaintyKind::kBinary:
        case VirtualUncertaintyKind::kMulticlass:
          width64 = 3;
          break;
        case VirtualUncertaintyKind::kMultiRegression:
          width64 = 2 * static_cast<int64_t>(num_output);
          break;
      }
    }
    if (width64 <= 0 || width64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      Log::Fatal("Virtual ensemble output width (%lld) exceeds 32-bit int range.",
                 static_cast<long long>(width64));  // NOLINT(runtime/int)
    }
    return static_cast<int>(width64);
  }

  static void AggregateVirtualEnsembleRow(const double* members,
                                          int num_members,
                                          int num_output,
                                          VirtualUncertaintyKind kind,
                                          double* out) {
    const double inv_k = 1.0 / static_cast<double>(num_members);
    auto entropy_term = [](double p) -> double {
      if (p <= 0.0) {
        return 0.0;
      }
      return -p * std::log(p);
    };
    switch (kind) {
      case VirtualUncertaintyKind::kRegression: {
        double mean = 0.0;
        for (int m = 0; m < num_members; ++m) {
          mean += members[m];
        }
        mean *= inv_k;
        double var = 0.0;
        for (int m = 0; m < num_members; ++m) {
          const double d = members[m] - mean;
          var += d * d;
        }
        out[0] = mean;
        out[1] = var * inv_k;
        break;
      }
      case VirtualUncertaintyKind::kMeanVariance: {
        double mean_mu = 0.0;
        double mean_data_var = 0.0;
        for (int m = 0; m < num_members; ++m) {
          mean_mu += members[2 * m];
          mean_data_var += members[2 * m + 1];
        }
        mean_mu *= inv_k;
        mean_data_var *= inv_k;
        double know_var = 0.0;
        for (int m = 0; m < num_members; ++m) {
          const double d = members[2 * m] - mean_mu;
          know_var += d * d;
        }
        out[0] = mean_mu;
        out[1] = know_var * inv_k;
        out[2] = mean_data_var;
        break;
      }
      case VirtualUncertaintyKind::kBinary: {
        double mean_p = 0.0;
        double data_ent = 0.0;
        for (int m = 0; m < num_members; ++m) {
          const double p = members[m];
          mean_p += p;
          data_ent += entropy_term(p) + entropy_term(1.0 - p);
        }
        mean_p *= inv_k;
        data_ent *= inv_k;
        const double total_ent = entropy_term(mean_p) + entropy_term(1.0 - mean_p);
        out[0] = mean_p;
        out[1] = std::max(0.0, total_ent - data_ent);
        out[2] = data_ent;
        break;
      }
      case VirtualUncertaintyKind::kMulticlass: {
        double data_ent = 0.0;
        for (int m = 0; m < num_members; ++m) {
          const double* pm = members + static_cast<size_t>(m) * static_cast<size_t>(num_output);
          for (int c = 0; c < num_output; ++c) {
            data_ent += entropy_term(pm[c]);
          }
        }
        data_ent *= inv_k;
        double total_ent = 0.0;
        for (int c = 0; c < num_output; ++c) {
          double mean_pc = 0.0;
          for (int m = 0; m < num_members; ++m) {
            mean_pc += members[static_cast<size_t>(m) * static_cast<size_t>(num_output) + c];
          }
          mean_pc *= inv_k;
          total_ent += entropy_term(mean_pc);
        }
        out[0] = total_ent;
        out[1] = std::max(0.0, total_ent - data_ent);
        out[2] = data_ent;
        break;
      }
      case VirtualUncertaintyKind::kMultiRegression: {
        for (int c = 0; c < num_output; ++c) {
          double mean = 0.0;
          for (int m = 0; m < num_members; ++m) {
            mean += members[static_cast<size_t>(m) * static_cast<size_t>(num_output) + c];
          }
          mean *= inv_k;
          double var = 0.0;
          for (int m = 0; m < num_members; ++m) {
            const double d = members[static_cast<size_t>(m) * static_cast<size_t>(num_output) + c] - mean;
            var += d * d;
          }
          out[2 * c] = mean;
          out[2 * c + 1] = var * inv_k;
        }
        break;
      }
    }
  }

  /*!
  * \brief Name of submodel
  */
  virtual const char* SubModelName() const = 0;

  Boosting() = default;
  /*! \brief Disable copy */
  Boosting& operator=(const Boosting&) = delete;
  /*! \brief Disable copy */
  Boosting(const Boosting&) = delete;

  static bool LoadFileToBoosting(Boosting* boosting, const char* filename);

  /*!
  * \brief Create boosting object
  * \param type Type of boosting
  * \param format Format of model
  * \param config config for boosting
  * \param filename name of model file, if existing will continue to train from this model
  * \param device_type type of device, can be cpu, gpu or cuda
  * \param num_gpu number of GPUs to use
  * \return The boosting object
  */
  static Boosting* CreateBoosting(const std::string& type, const char* filename, const std::string& device_type, const int num_gpu);

  virtual std::string GetLoadedParam() const = 0;

  virtual bool IsLinear() const { return false; }

  /*! \brief Whether this model averages its trees' outputs across iterations (random forest). */
  virtual bool IsAverageOutput() const { return false; }

  /*! \brief Whether this model is a random forest (averaged or homogeneous merged forest). */
  virtual bool IsForestModel() const { return IsAverageOutput(); }

  /*! \brief Whether this forest uses Breiman empirical log-odds binary RF leaves. */
  virtual bool UsesBreimanBinaryRF() const { return false; }

  /*! \brief Fold 1 / num_iterations into each tree and switch from averaged to summed outputs. */
  virtual void ConvertAveragedToSum() {}

  /*! \brief Mark whether train/valid Dataset init_score holds predictions of the initial [0, num_init_iteration_) trees. */
  virtual void SetContinuedFromInitScore(bool /*continued*/) {}

  /*! \brief Whether this boosting model is a native C++ CompositeBoosting. */
  virtual bool IsComposite() const { return false; }

  /*!
  * \brief Number of values stored per leaf; > 1 marks a vector-leaf model
  */
  virtual int LeafValueDim() const { return 1; }

  virtual std::string ParserConfigStr() const = 0;

  /*! \brief Return the embedded CatBoost-style categorical CTR pool, or nullptr if none is attached. */
  virtual const EmbeddedCatCTRPool* GetCatCTRPool() const { return nullptr; }

  /*! \brief Attach (or clear when nullptr) an embedded CatBoost-style categorical CTR pool. */
  virtual void SetCatCTRPool(std::unique_ptr<EmbeddedCatCTRPool> /*pool*/) {
    Log::Fatal("SetCatCTRPool is not implemented for this boosting type");
  }

  /*! \brief Return the embedded FeaturePool (interactions + group-by aggs), or nullptr if none is attached. */
  virtual const EmbeddedFeaturePool* GetFeaturePool() const { return nullptr; }

  /*! \brief Attach (or clear when nullptr) an embedded FeaturePool. */
  virtual void SetFeaturePool(std::unique_ptr<EmbeddedFeaturePool> /*pool*/) {
    Log::Fatal("SetFeaturePool is not implemented for this boosting type");
  }

  /*! \brief Return the embedded sparse oblique projection pool, or nullptr if none is attached. */
  virtual const EmbeddedObliquePool* GetObliquePool() const { return nullptr; }

  /*! \brief Attach (or clear when nullptr) an embedded sparse oblique projection pool. */
  virtual void SetObliquePool(std::unique_ptr<EmbeddedObliquePool> /*pool*/) {
    Log::Fatal("SetObliquePool is not implemented for this boosting type");
  }

  /*! \brief Expected raw input column count at predict time (accounts for embedded CatCTR, Feature, and/or oblique pools). */
  inline int ExpectedInputNumFeatures() const {
    const EmbeddedCatCTRPool* ctr = GetCatCTRPool();
    if (ctr != nullptr) {
      return ctr->num_raw_features;
    }
    const EmbeddedFeaturePool* fp = GetFeaturePool();
    if (fp != nullptr) {
      return fp->num_input_features;
    }
    const EmbeddedObliquePool* pool = GetObliquePool();
    return (pool != nullptr) ? pool->num_raw_features : (MaxFeatureIdx() + 1);
  }

  /*!
  * \brief Dump a single tree and minimal model metadata to json format string
  * \param tree_index Zero-based index of the tree to dump
  * \return Json format string containing model metadata and the single tree
  */
  virtual std::string DumpSingleTree(int /*tree_index*/) const {
    Log::Fatal("DumpSingleTree is not implemented for this boosting type");
    return std::string();
  }

  /*!
  * \brief Deep-copy this boosting model in memory, detached from any training or validation datasets.
  * \param start_iteration Start iteration to include (clamped to [0, total_iterations]).
  * \param num_iteration Number of iterations to include (<= 0 means all remaining iterations).
  * \return Independent Boosting instance with cloned trees and prediction metadata.
  */
  virtual std::unique_ptr<Boosting> Clone(int start_iteration, int num_iteration) const {
    (void)start_iteration;
    (void)num_iteration;
    Log::Fatal("Clone is not implemented for this boosting type");
    return nullptr;
  }

  /*!
  * \brief 64-bit count of prediction outputs per row (supports quadratic SHAP interaction width).
  */
  virtual int64_t NumPredictOneRow64(int start_iteration, int num_iteration, bool is_pred_leaf,
                                     bool is_pred_contrib, bool is_pred_interactions = false) const {
    if (is_pred_interactions) {
      Log::Fatal("PredictInteractions is not implemented for this boosting type");
    }
    return static_cast<int64_t>(NumPredictOneRow(start_iteration, num_iteration, is_pred_leaf, is_pred_contrib));
  }

  /*!
  * \brief Pairwise SHAP interaction values for one record: num_tree_per_iteration * (F + 1) * (F + 1).
  */
  virtual void PredictInteractions(const double* /*features*/, double* /*output*/) const {
    Log::Fatal("PredictInteractions is not implemented for this boosting type");
  }

  /*!
  * \brief Pairwise SHAP interaction values over an explicit iteration range.
  */
  virtual void PredictInteractionsInRange(const double* /*features*/, double* /*output*/,
                                          const PredictRange& /*range*/) const {
    Log::Fatal("PredictInteractionsInRange is not implemented for this boosting type");
  }

  /*!
  * \brief Compute exact tree-based partial dependence (Friedman 2001 recursion method) on CPU.
  */
  virtual void PartialDependenceRecursion(const int32_t* /*target_features*/,
                                          int /*num_target_features*/,
                                          const double* /*grid_values*/,
                                          int /*num_grid_points*/,
                                          const PredictRange& /*range*/,
                                          double* /*out*/) const {
    Log::Fatal("PartialDependenceRecursion is not implemented for this boosting type");
  }

  /*!
  * \brief Compute exact empirical partial dependence (brute-force average over background data) on CPU.
  */
  virtual void PartialDependenceBrute(const int32_t* /*target_features*/,
                                      int /*num_target_features*/,
                                      const double* /*grid_values*/,
                                      int /*num_grid_points*/,
                                      const void* /*data*/,
                                      int /*data_type*/,
                                      int64_t /*nrow*/,
                                      int32_t /*ncol*/,
                                      int64_t /*row_stride*/,
                                      int64_t /*col_stride*/,
                                      const double* /*sample_weight*/,
                                      bool /*raw_score*/,
                                      const PredictRange& /*range*/,
                                      double* /*out*/) const {
    Log::Fatal("PartialDependenceBrute is not implemented for this boosting type");
  }

  /*! \brief What ConvertRawToPrediction divides raw scores by before the objective converts them, besides averaging.
  *         Declared last, so that the other virtual methods keep their slots. */
  virtual double OutputTemperature() const { return 1.0; }
};

class GBDTBase : public Boosting {
 public:
  virtual double GetLeafValue(int tree_idx, int leaf_idx) const = 0;
  virtual void SetLeafValue(int tree_idx, int leaf_idx, double val) = 0;
};

}  // namespace Falcata

#endif   // FALCATA_INCLUDE_FALCATA_BOOSTING_H_
