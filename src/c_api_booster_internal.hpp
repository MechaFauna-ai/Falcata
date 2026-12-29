/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_C_API_BOOSTER_INTERNAL_HPP_
#define FALCATA_SRC_C_API_BOOSTER_INTERNAL_HPP_

#include <Falcata/boosting.h>
#include <Falcata/config.h>
#include <Falcata/meta.h>
#include <Falcata/metric.h>
#include <Falcata/objective_function.h>
#include <Falcata/utils/log.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "c_api_internal.hpp"

namespace Falcata {

#ifndef LGB_R_BUILD
class ArrowChunkedArray;
#endif  // LGB_R_BUILD
class Dataset;
class Predictor;
class SingleRowPredictorInner;
struct SingleRowPredictor;

enum class FastConfigKind : uint8_t {
  kDense = 0,
  kCSR = 1,
  kColumnArrays = 2,
};

struct SingleRowPredictorInnerDeleter {
  void operator()(SingleRowPredictorInner* ptr) const;
};

#ifdef USE_CUDA
class CUDAPredictor;
struct CUDACSRPredictRequest;
struct CUDAArrowPredictRequest;
struct CUDAPredictJob;
struct CUDAPredictRequest;
struct CUDAPredictStats;

CUDAPredictor* CreateCUDAPredictor();

struct CUDAPredictorDeleter {
  void operator()(CUDAPredictor* ptr) const;
};
#endif  // USE_CUDA

#ifdef USE_METAL
class GBDT;
class MetalDeviceCatCTRPool;
class MetalDeviceFeaturePool;
class MetalPredictor;
class MetalVectorPredictor;
struct MetalPredictStats;

struct MetalPredictorDeleter {
  void operator()(MetalPredictor* ptr) const;
};

struct MetalVectorPredictorDeleter {
  void operator()(MetalVectorPredictor* ptr) const;
};

struct MetalDeviceCatCTRPoolDeleter {
  void operator()(MetalDeviceCatCTRPool* ptr) const;
};

struct MetalDeviceFeaturePoolDeleter {
  void operator()(MetalDeviceFeaturePool* ptr) const;
};
#endif  // USE_METAL

class Booster {
 public:
  explicit Booster(const char* filename);

  explicit Booster(std::unique_ptr<Boosting> boosting);

  /*! \brief init_model, if given, is the model to continue: its ordinal_thresholds are used and its trees copied */
  Booster(const Dataset* train_data, const char* parameters, const Booster* init_model = nullptr,
          bool continued_from_init_score = false);

  std::unique_ptr<Booster> Clone(int start_iteration, int num_iteration) const;

  void MergeFrom(const Booster* other);

  ~Booster();

  void CreateObjectiveAndMetrics();

  std::vector<std::unique_ptr<Metric>> CreateMetrics(const Dataset* data) const;

  void ResetTrainingData(const Dataset* train_data);

  /*! \brief Keep the objective and metrics of a failed reset alive: GBDT may still point at them */
  void KeepRejected(std::unique_ptr<ObjectiveFunction> objective, std::vector<std::unique_ptr<Metric>> metrics);

  static void CheckDatasetResetConfig(
      const Config& old_config,
      const std::unordered_map<std::string, std::string>& new_param);

  /*! \brief Whether a reset map sets one of the given parameters */
  template <size_t N>
  static bool ResetsAnyOf(const std::unordered_map<std::string, std::string>& param, const char* const (&names)[N]) {
    for (const char* name : names) {
      if (param.count(name) > 0) {
        return true;
      }
    }
    return false;
  }

  void ResetConfig(const char* parameters);

  void SetRowMult(const uint8_t* row_mult, int32_t num_data);

  void SetFeatureViews(const std::vector<const Dataset*>& views);

  void AddValidData(const Dataset* valid_data);

  std::vector<double> GetEvalAt(int data_idx);

  bool TrainOneIter();

  void TrainManyIters(int num_iters,
                      bool stop_on_empty_tree,
                      int* out_completed_iters,
                      int* out_produced_empty_tree);

  void TrainManyItersWithEval(
      int num_iters,
      int init_iteration,
      int start_step,
      int total_iters,
      int eval_freq,
      int num_eval_datasets,
      const int* eval_data_indices,
      int stopping_rounds,
      int min_iterations,
      const int8_t* early_stop_active,
      const int8_t* higher_better,
      const double* min_delta,
      int* es_has_best,
      double* es_best_score,
      int* es_best_iter,
      int* es_evals_since_best,
      double* es_best_score_rows,
      int* out_completed_iters,
      int* out_num_evals,
      int* out_stop_reason,
      int* out_winning_slot,
      double* out_eval_results,
      double* out_last_eval_results);

  static void TrainCVManyItersWithEval(
      const BoosterHandle* handles,
      int num_folds,
      int num_iters,
      int init_iteration,
      int start_step,
      int total_iters,
      int eval_freq,
      int num_eval_datasets,
      const int* eval_data_indices,
      int stopping_rounds,
      int min_iterations,
      const int8_t* early_stop_active,
      const int8_t* higher_better,
      const double* min_delta,
      int* es_has_best,
      double* es_best_score,
      int* es_best_iter,
      int* es_evals_since_best,
      double* es_best_mean_rows,
      double* es_best_std_rows,
      int* out_completed_iters,
      int* out_num_evals,
      int* out_stop_reason,
      int* out_winning_slot,
      double* out_eval_means,
      double* out_eval_stds,
      double* out_last_eval_means,
      double* out_last_eval_stds);

  void Refit(const int32_t* leaf_preds, int32_t nrow, int32_t ncol);

  /*!
  * \brief Refit this model to several targets, each time starting from this model, which is not changed
  * \param train_data The rows of leaves; its label is replaced during the call and restored at the end
  * \param get_leaves Returns the leaf of every row in every tree of this model. Called once, after the first refit's
  *        training state is set up, so that it sees how much device memory is left.
  * \param targets num_targets labels, one after the other
  * \return One prediction-only Booster per target
  */
  std::vector<std::unique_ptr<Booster>> RefitMany(Dataset* train_data, const char* parameters,
                                                  const std::function<RefitLeaves()>& get_leaves,
                                                  const float* targets, int32_t num_targets) const;

  /*!
  * \brief Leaves of the rows of a dense matrix, for RefitMany. Only for a snapshot that no other thread uses: it drops
  *        the CUDA predictor afterwards.
  * \param config Prediction parameters
  * \param refit_config Refit parameters: a refit on the GPU gets its leaves from the CUDA predictor
  */
  RefitLeaves PredictRefitLeaves(const void* data, int data_type, int32_t nrow, int32_t ncol, int is_row_major,
                                 const Config& config, const Config& refit_config) const;

  bool TrainOneIter(const score_t* gradients, const score_t* hessians);

  void CheckTrainDataUnchanged() const;

  void CheckDistributedLinearTree() const;

  void RebuildObjectiveIfTrainFieldsChanged();
  /*! \brief Fatal if an ordinal_cdf objective that cannot be rebuilt has seen its labels or weights change */
  void CheckOrdinalTrainFieldsUnchanged() const;
  /*! \brief The step after the leaves are refitted, for Refit and RefitMany: ordinal_cdf refits its bin means too */
  void RefitObjectiveState();
  /*! \brief Before an ordinal_cdf objective is refitted or replaced: drop its old bin means if trees were added since */
  void DropStaleOrdinalMeans();

  void RequireTrainData(const char* operation) const;

  void RollbackOneIter();

  void RollbackToIteration(int target_iteration);

  bool NeedsPrefixRollback(int target_iteration) const;

  void SetSingleRowPredictorInner(int start_iteration, int num_iteration, int predict_type, const Config& config);

  std::unique_ptr<SingleRowPredictor> InitSingleRowPredictor(int predict_type, int start_iteration, int num_iteration,
                                                             int data_type, int32_t num_cols, const char* parameters,
                                                             int is_row_major = 1,
                                                             FastConfigKind kind = FastConfigKind::kDense);

  void PredictSingleRow(int predict_type, int ncol,
                        std::function<std::vector<std::pair<int, double>>(int row_idx)> get_row_fun,
                        const Config& config,
                        double* out_result, int64_t* out_len) const;

  void PredictSingleRowDense(int start_iteration, int num_iteration, int predict_type,
                             const void* data, int data_type, int32_t ncol, int is_row_major,
                             const Config& config, double* out_result, int64_t* out_len) const;

  void PredictDenseMat(int start_iteration, int num_iteration, int predict_type,
                       const void* data, int data_type, int32_t nrow, int32_t ncol, int is_row_major,
                       const Config& config, double* out_result, int64_t* out_len) const;

  /*! \brief ``num_threads`` caps the threads of this prediction (<= 0: ``OMP_NUM_THREADS()``) */
  void PredictDenseMatUnlocked(int start_iteration, int num_iteration, int predict_type,
                               const void* data, int data_type, int32_t nrow, int32_t ncol, int is_row_major,
                               const Config& config, double* out_result, int64_t* out_len,
                               int num_threads = 0) const;

  /*! \brief Row-tree visits of a prediction: the work measure of ``ChoosePredictBatchThreads`` */
  int64_t PredictWorkUnlocked(int start_iteration, int num_iteration, int32_t nrow) const;

  int32_t VirtualEnsembleOutputWidth(int virtual_ensembles_count, int predict_type,
                                     int start_iteration, int num_iteration, bool raw_score) const;

  void PredictVirtualEnsembleMat(const void* data, int data_type, int32_t nrow, int32_t ncol,
                                 int is_row_major, int virtual_ensembles_count, int predict_type,
                                 int start_iteration, int num_iteration, bool raw_score,
                                 int use_cuda, bool deterministic, const Config& config,
                                 int64_t out_capacity, int64_t* out_len, int32_t* out_width,
                                 double* out_result) const;

  void PredictPGBMMat(const void* data, int data_type, int32_t nrow, int32_t ncol,
                      int is_row_major, int start_iteration, int num_iteration,
                      const double* tree_correlation, const double* init_var, bool raw_score,
                      int use_cuda, const Config& config,
                      int64_t out_capacity, int64_t* out_len, double* out_result) const;

  void PartialDependenceMat(const int32_t* target_features, int32_t num_target_features,
                            const double* grid_values, int32_t num_grid_points,
                            const void* data, int data_type, int32_t nrow, int32_t ncol,
                            int is_row_major, const double* sample_weight, int method,
                            bool raw_score, int start_iteration, int num_iteration,
                            int use_cuda, const Config& config, int64_t out_capacity,
                            int64_t* out_len, double* out_result) const;

  void CalibratePGBM(const void* data, int data_type, int32_t nrow, int32_t ncol,
                     int is_row_major, const double* label, const double* weight,
                     int start_iteration, int num_iteration, const double* init_var,
                     bool raw_score, int use_cuda, bool update_booster, const Config& config,
                     double* out_tree_correlation, double* out_best_nll);

  void DistributionalIntervals(const double* params, int64_t nrow, int32_t ncol,
                               double alpha, const char* family_override,
                               double* out_point, double* out_lower, double* out_upper) const;

  void OrdinalExpectedValue(const double* probabilities, int64_t nrow, int32_t ncol, int data_on_device,
                            void* stream, double* out_result) const;

  void GetOrdinalInfo(int32_t capacity, int32_t* out_num_thresholds, double* out_thresholds,
                      double* out_coefficients, double* out_center) const;

  void PredictDenseRows(int start_iteration, int num_iteration, int predict_type,
                        const void** data, int data_type, int32_t nrow, int32_t ncol,
                        const Config& config, double* out_result, int64_t* out_len) const;

  Predictor CreatePredictor(int start_iteration, int num_iteration, int predict_type, int ncol,
                            const Config& config) const;

#ifndef LGB_R_BUILD
  void PredictArrow(int start_iteration, int num_iteration, int predict_type,
                    int32_t total_rows, const ArrowChunkedArray& chunked_array,
                    const Config& config, double* out_result, int64_t* out_len) const;
#endif  // LGB_R_BUILD

  void PredictColumnArrays(int start_iteration, int num_iteration, int predict_type,
                           int32_t nrow, const std::vector<ColumnArrayDesc>& cols,
                           const Config& config, double* out_result, int64_t* out_len) const;

  void PredictCSRSingleRow(int start_iteration, int num_iteration, int predict_type,
                           const void* indptr, int indptr_type, const int32_t* indices,
                           const void* data, int data_type, int32_t ncol,
                           const Config& config, double* out_result, int64_t* out_len);

  void PredictCSR(int start_iteration, int num_iteration, int predict_type,
                  int32_t nrow, int32_t ncol,
                  const void* indptr, int indptr_type, const int32_t* indices,
                  const void* data, int data_type,
                  const Config& config, double* out_result, int64_t* out_len) const;

  void PredictCSC(int start_iteration, int num_iteration, int predict_type,
                  int32_t nrow, int32_t ncol,
                  const void* col_ptr, int col_ptr_type, const int32_t* indices,
                  const void* data, int data_type,
                  const Config& config, double* out_result, int64_t* out_len) const;

  void Predict(int start_iteration, int num_iteration, int predict_type, int nrow, int ncol,
               std::function<std::vector<std::pair<int, double>>(int row_idx)> get_row_fun,
               const Config& config,
               double* out_result, int64_t* out_len) const;

  void PredictSparse(int start_iteration, int num_iteration, int predict_type, int64_t nrow, int ncol,
                     std::function<std::vector<std::pair<int, double>>(int64_t row_idx)> get_row_fun,
                     const Config& config, int64_t* out_elements_size,
                     std::vector<std::vector<std::unordered_map<int, double>>>* agg_ptr,
                     int32_t** out_indices, void** out_data, int data_type,
                     bool* is_data_float32_ptr, int num_matrices) const;

  void PredictSparseCSR(int start_iteration, int num_iteration, int predict_type, int64_t nrow, int ncol,
                        std::function<std::vector<std::pair<int, double>>(int64_t row_idx)> get_row_fun,
                        const Config& config,
                        int64_t* out_len, void** out_indptr, int indptr_type,
                        int32_t** out_indices, void** out_data, int data_type) const;

  void PredictSparseCSC(int start_iteration, int num_iteration, int predict_type, int64_t nrow, int ncol,
                        std::function<std::vector<std::pair<int, double>>(int64_t row_idx)> get_row_fun,
                        const Config& config,
                        int64_t* out_len, void** out_col_ptr, int col_ptr_type,
                        int32_t** out_indices, void** out_data, int data_type) const;

  void Predict(int start_iteration, int num_iteration, int predict_type, const char* data_filename,
               int data_has_header, const Config& config,
               const char* result_filename) const;

  void PredictToArray(int start_iteration, int num_iteration, int predict_type, const char* data_filename,
                      int data_has_header, const Config& config, std::vector<double>* out_result,
                      int64_t* out_num_row) const;

  void GetPredictAt(int data_idx, double* out_result, int64_t* out_len) const;

  int64_t GetNumPredictAt(int data_idx) const;

  void SaveModelToFile(int start_iteration, int num_iteration, int feature_importance_type,
                       const char* filename) const;

  void LoadModelFromString(const char* model_str);

  std::string SaveModelToString(int start_iteration, int num_iteration,
                                int feature_importance_type) const;

  std::string SaveModelToBinary(int start_iteration, int num_iteration,
                                int feature_importance_type, bool with_stats,
                                bool with_diagnostics, bool f32_leaves,
                                int compress_level) const;

  std::string ExportTreeliteJson(int start_iteration, int num_iteration,
                                 bool expand_pools, bool raw_score) const;

  std::vector<char> ExportOnnx(int start_iteration, int num_iteration,
                               const std::string& model_name,
                               bool raw_score) const;

  int64_t ContribToInput(const double* contrib, int64_t contrib_len, int64_t nrow, int start_iteration,
                         int num_iteration, const int32_t* column_sources, int32_t num_source_columns,
                         int64_t out_capacity, double* out) const;

  std::string ExportPmml(int start_iteration, int num_iteration,
                         const std::string& model_name,
                         bool raw_score) const;

  std::string ExportLightGBMModel(int start_iteration, int num_iteration,
                                  int feature_importance_type,
                                  std::vector<std::string>* warnings) const;

  void LoadModelFromBinary(const char* buffer, size_t len);

  void LoadModelFromXGBoostJson(const char* buffer, size_t len,
                                const std::vector<std::string>* feature_names);

  void LoadModelFromCatBoostJson(const char* buffer, size_t len,
                                 const std::vector<std::string>* feature_names);

  std::string DumpModel(int start_iteration, int num_iteration,
                        int feature_importance_type) const;

  std::string DumpSingleTree(int tree_index) const;

  void GetTreesToDataFrameSizes(int start_iteration,
                                int num_iteration,
                                int64_t* out_num_nodes,
                                int64_t* out_node_index_buf_len,
                                int64_t* out_cat_threshold_buf_len) const;

  void TreesToDataFrame(int start_iteration,
                        int num_iteration,
                        int64_t num_nodes,
                        int64_t node_index_buf_len,
                        int64_t cat_threshold_buf_len,
                        const TreeDataFrameBuffers& bufs,
                        uint32_t* out_flags) const;

  void GetSplitThresholds(int start_iteration,
                          int num_iteration,
                          int feature_idx,
                          std::vector<double>* out) const;

  std::vector<double> FeatureImportance(int num_iteration, int importance_type) const;

  /*! \brief See FLC_BoosterFeatureImportancePerOutput */
  void FeatureImportancePerOutput(int num_iteration, int importance_type, int64_t buffer_len, int64_t* out_len,
                                  int* out_num_outputs, double* out_results) const;

  int GetCurrentIteration() const;

  std::vector<int> GetOOBStopIterations() const;

  int64_t CalcNumPredict(int num_row, int predict_type, int start_iteration, int num_iteration) const;

  double UpperBoundValue() const;

  double LowerBoundValue() const;

  double GetLeafValue(int tree_idx, int leaf_idx) const;

  void SetLeafValue(int tree_idx, int leaf_idx, double val);

  void ShuffleModels(int start_iter, int end_iter);

  int GetEvalCounts() const;

  int GetEvalNames(char** out_strs, const int len, const size_t buffer_len, size_t* out_buffer_len) const;

  int GetFeatureNames(char** out_strs, const int len, const size_t buffer_len, size_t* out_buffer_len) const;

  const Boosting* GetBoosting() const { return boosting_.get(); }

  void SetCatCTRPool(std::unique_ptr<EmbeddedCatCTRPool> pool);

  bool GetCatCTRPoolInfo(int32_t* out_num_raw_features, int32_t* out_num_ctr_features) const;

  void SetFeaturePool(std::unique_ptr<EmbeddedFeaturePool> pool);

  bool GetFeaturePoolInfo(int32_t* out_num_input_features, int32_t* out_num_generated_features) const;

  void SetObliquePool(std::unique_ptr<EmbeddedObliquePool> pool);

  bool GetObliquePoolInfo(int32_t* out_num_raw_features, int32_t* out_num_proj) const;

  void CUDAPredictCostInputs(int start_iteration, int num_iteration, int gpu_device_id, int what, double* out) const;

  void ChoosePredictDevice(int64_t nrow, int32_t ncol, int in_itemsize, int predict_type,
                           int start_iteration, int num_iteration, int gpu_device_id,
                           int num_threads, int gpu_loaded_override, const double* cost_overrides,
                           int* out_use_cuda, double* out_diagnostics) const;

  void ChoosePredictDeviceMetal(int64_t nrow, int32_t ncol, int in_itemsize, int predict_type,
                                int start_iteration, int num_iteration,
                                int* out_use_metal) const;

  std::unique_ptr<yamc::shared_lock<yamc::alternate::shared_mutex>> SharedLock() const;

#ifdef USE_CUDA
  void PredictCUDA(int start_iteration, int num_iteration, const Config& config, CUDAPredictRequest request,
                   int64_t* out_len, CUDAPredictStats* stats) const;

  void PredictCSRCUDA(int start_iteration, int num_iteration, const Config& config, CUDACSRPredictRequest request,
                      int64_t* out_len, CUDAPredictStats* stats) const;

  void PredictCSCCUDA(int start_iteration, int num_iteration, int predict_type,
                      int64_t nrow, int32_t ncol,
                      const void* col_ptr, int col_ptr_type, const int32_t* indices,
                      const void* data, int data_type, const Config& config,
                      bool deterministic, void* out_result, int64_t* out_len, CUDAPredictStats* stats,
                      bool ordinal_mean = false, bool fold_contrib_to_input = false,
                      const int32_t* column_sources = nullptr, int32_t num_source_columns = 0) const;

  void PredictSparseOutputCUDA(int start_iteration, int num_iteration, int predict_type,
                               int matrix_type, int64_t nrow, int32_t ncol,
                               const void* indptr, int indptr_type, const int32_t* indices,
                               const void* data, int data_type, int64_t nelem,
                               const Config& config, bool deterministic,
                               int64_t* out_len, void** out_indptr, int32_t** out_indices, void** out_data,
                               CUDAPredictStats* stats) const;

#ifndef LGB_R_BUILD
  void PredictArrowCUDA(int start_iteration, int num_iteration, int predict_type,
                        const ArrowChunkedArray& chunked_array, const Config& config,
                        bool deterministic, void* out_result, int64_t* out_len, CUDAPredictStats* stats,
                        bool ordinal_mean = false, bool fold_contrib_to_input = false,
                        const int32_t* column_sources = nullptr, int32_t num_source_columns = 0) const;
#endif  // LGB_R_BUILD

  CUDAPredictJob CUDAJob(int start_iteration, int num_iteration, const Config& config, int predict_type,
                         const void* data, int64_t nrow, int32_t ncol, int64_t row_stride, int64_t col_stride,
                         void* out, int64_t* out_len) const;
#endif  // USE_CUDA

#ifdef USE_METAL
  void PredictMetal(int start_iteration, int num_iteration, int predict_type,
                    const void* data, int data_type, int32_t nrow, int32_t ncol,
                    int is_row_major, const Config& config, double* out_result,
                    int64_t* out_len, MetalPredictStats* out_stats = nullptr) const;

  void PredictMetalUnlocked(int start_iteration, int num_iteration, int predict_type,
                            const void* data, int data_type, int32_t nrow, int32_t ncol,
                            int is_row_major, const Config& config, double* out_result,
                            int64_t* out_len, MetalPredictStats* out_stats = nullptr) const;

  void PredictLeafMetalUnlocked(int start_iteration, int num_iteration,
                                const void* data, int data_type, int32_t nrow, int32_t ncol,
                                int is_row_major, const Config& config, int32_t* out_result,
                                int64_t* out_len) const;

  void PredictLeafMetal(int start_iteration, int num_iteration,
                        const void* data, int data_type, int32_t nrow, int32_t ncol,
                        int is_row_major, const Config& config, int32_t* out_result,
                        int64_t* out_len) const;

  void PredictCSRMetal(int start_iteration, int num_iteration, int predict_type,
                       int32_t nrow, int32_t ncol, const void* indptr, int indptr_type,
                       const int32_t* indices, const void* data, int data_type,
                       const Config& config, double* out_result, int64_t* out_len) const;

  void PredictCSCMetal(int start_iteration, int num_iteration, int predict_type,
                       int32_t nrow, int32_t ncol, const void* col_ptr, int col_ptr_type,
                       const int32_t* row_indices, const void* data, int data_type,
                       const Config& config, double* out_result, int64_t* out_len) const;

  void PredictMTLBuffer(int start_iteration, int num_iteration, int predict_type,
                        void* in_mtl_buffer, int64_t in_byte_offset, int data_type,
                        int32_t nrow, int32_t ncol, int is_row_major, const Config& config,
                        void* out_mtl_buffer, int64_t out_byte_offset, int out_data_type,
                        void* out_host_result, int64_t* out_len) const;

#ifndef LGB_R_BUILD
  void PredictArrowMetal(int start_iteration, int num_iteration, int predict_type,
                         int32_t total_rows, const ArrowChunkedArray& chunked_array,
                         const Config& config, double* out_result, int64_t* out_len) const;
#endif  // LGB_R_BUILD
#endif  // USE_METAL

  void ExportFpga(const char* options_json,
                  const char* out_dir,
                  const float* calib_data,
                  int32_t calib_nrow,
                  int32_t calib_ncol,
                  int64_t report_buf_len,
                  int64_t* out_report_len,
                  char* out_report_json) const;

  void ConvertOutputScores(int64_t num_rows, const double* raw_scores, double* out_scores) const {
    yamc::shared_lock<yamc::alternate::shared_mutex> lock(&mutex_);
    boosting_->ConvertOutputScores(num_rows, raw_scores, out_scores);
  }

  void ApplyOffset(int start_iteration, int num_iteration, const Falcata::OffsetRequest& request) const;

  bool HasNonIdentityOutputTransform() const {
    yamc::shared_lock<yamc::alternate::shared_mutex> lock(&mutex_);
    const auto full_range = boosting_->ResolvePredictRange(0, -1, false);
    const auto conv = boosting_->DescribeOutputConversion(full_range);
    return conv.kind != Boosting::OutputConversion::kNone;
  }

 private:
  /*! \brief the model changed: device copies, cached single-row predictors, and external FastConfigs are stale */
  void InvalidateDevicePredictor();

#ifdef USE_CUDA
  /*! \brief the model packed for the CUDA predictor, kept across predictions until the model changes */
  mutable std::unique_ptr<CUDAPredictor, CUDAPredictorDeleter> cuda_predictor_{CreateCUDAPredictor()};
#endif  // USE_CUDA

#ifdef USE_METAL
  mutable std::mutex metal_predictor_mutex_;
  mutable std::unique_ptr<MetalPredictor, MetalPredictorDeleter> metal_predictor_;
  mutable std::unique_ptr<MetalVectorPredictor, MetalVectorPredictorDeleter> metal_vector_predictor_;
  mutable std::unique_ptr<MetalDeviceCatCTRPool, MetalDeviceCatCTRPoolDeleter> metal_ctr_pool_;
  mutable std::unique_ptr<MetalDeviceFeaturePool, MetalDeviceFeaturePoolDeleter> metal_fp_pool_;
  mutable std::unordered_map<const GBDT*, std::unique_ptr<MetalPredictor, MetalPredictorDeleter>> metal_sub_predictors_;
#endif  // USE_METAL

  // nullptr for a model-loaded Booster: the filename constructor never
  // attaches training data
  const Dataset* train_data_ = nullptr;
  /*! \brief train_data_->field_version() when the objective and training metrics were built from its metadata */
  uint64_t train_data_field_version_ = 0;
  /*! \brief train_data_->target_version() when this Booster took the training data */
  uint64_t train_data_target_version_ = 0;
  /*! \brief Number of trees when an ordinal_cdf objective took the bin means of the model before it */
  int ordinal_old_means_num_models_ = 0;
  /*! \brief Whether ordinal_thresholds were auto-chosen from training labels rather than explicitly specified */
  bool ordinal_thresholds_auto_ = false;
  /*! \brief User-requested sketch_outputs before SetOrdinalNumClass clamped it to num_thresholds */
  int ordinal_requested_sketch_outputs_ = 0;
  /*! \brief Whether row_mult is currently active on boosting_ */
  bool has_row_mult_ = false;
  /*! \brief Rotating feature views attached to boosting_ (re-applied if boosting_ is rebuilt before iter 1) */
  std::vector<const Dataset*> feature_views_;
  /*! \brief valid_data_[i]->field_version() when valid_metrics_[i] were built */
  std::vector<uint64_t> valid_data_field_versions_;
  /*! \brief train_data_->num_total_features() when the boosting was set up on it */
  int train_data_num_total_features_ = 0;
  std::unique_ptr<Boosting> boosting_;
  std::unique_ptr<SingleRowPredictorInner, SingleRowPredictorInnerDeleter> single_row_predictor_[PREDICTOR_TYPES];

  /*! \brief All configs */
  Config config_;
  /*! \brief Metric for training data */
  std::vector<std::unique_ptr<Metric>> train_metric_;
  /*! \brief objectives and metrics of failed ResetTrainingData calls, which GBDT may still point at */
  std::vector<std::unique_ptr<ObjectiveFunction>> rejected_reset_objectives_;
  std::vector<std::vector<std::unique_ptr<Metric>>> rejected_reset_metrics_;
  /*! \brief Metrics for validation data */
  std::vector<std::vector<std::unique_ptr<Metric>>> valid_metrics_;
  /*! \brief Validation data, one per valid_metrics_ entry (their metrics are rebuilt when the objective changes) */
  std::vector<const Dataset*> valid_data_;
  /*! \brief Training objective function */
  std::unique_ptr<ObjectiveFunction> objective_fun_;
  /*! \brief Monotonic counter incremented on every model or parameter mutation for O(1) FastConfig validation */
  std::atomic<uint64_t> model_generation_{0};
  /*! \brief mutex for threading safe call */
  mutable yamc::alternate::shared_mutex mutex_;
};

/*!
 * \brief Puts the out-of-fold raw scores of regression families with a link function (e.g. poisson, reg_sqrt) on the
 *  scale of the label, through any member of the family.
 * \param oof row-major [n_rows, n_families]
 * \param member_handles Boosters; null entries are skipped
 * \param[out] converted copy of oof with those columns converted; untouched if there are none
 * \param[out] has_link 1 for each family with a link function
 * \return whether there is such a family
 */
inline bool ConvertLinkFamilies(const char* caller, const double* oof, int64_t n_rows, int n_families,
                                void* const* member_handles, const int* member_family_ids, int num_members,
                                std::vector<double>* converted, std::vector<uint8_t>* has_link,
                                bool allow_non_finite = false) {
  const size_t N = static_cast<size_t>(n_rows);
  const size_t M = static_cast<size_t>(n_families);
  std::vector<const Booster*> fam_rep(M, nullptr);
  for (int m = 0; m < num_members; ++m) {
    const int fid = member_family_ids[m];
    if (fid < 0 || fid >= n_families) {
      Log::Fatal("%s: member_family_ids[%d]=%d out of range [0, %d)", caller, m, fid, n_families);
    }
    if (fam_rep[static_cast<size_t>(fid)] == nullptr) {
      fam_rep[static_cast<size_t>(fid)] = reinterpret_cast<const Booster*>(member_handles[m]);
    }
  }
  has_link->assign(M, 0u);
  bool any_link = false;
  std::vector<double> col_in;
  std::vector<double> col_out;
  for (size_t j = 0; j < M; ++j) {
    if (fam_rep[j] == nullptr || !fam_rep[j]->HasNonIdentityOutputTransform()) {
      continue;
    }
    if (!any_link) {
      any_link = true;
      converted->assign(oof, oof + N * M);
      col_in.resize(N);
      col_out.resize(N);
    }
    (*has_link)[j] = 1u;
    for (size_t i = 0; i < N; ++i) {
      col_in[i] = oof[i * M + j];
    }
    fam_rep[j]->ConvertOutputScores(n_rows, col_in.data(), col_out.data());
    for (size_t i = 0; i < N; ++i) {
      if (!allow_non_finite && (!std::isfinite(col_in[i]) || !std::isfinite(col_out[i]))) {
        Log::Fatal("%s: OOF at row %zu, family %zu is non-finite: raw score %g, converted %g", caller, i, j, col_in[i],
                   col_out[i]);
      }
      (*converted)[i * M + j] = col_out[i];
    }
  }
  return any_link;
}

}  // namespace Falcata

#endif  // FALCATA_SRC_C_API_BOOSTER_INTERNAL_HPP_
