/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_BOOSTING_COMPOSITE_BOOSTING_HPP_
#define FALCATA_SRC_BOOSTING_COMPOSITE_BOOSTING_HPP_

#include <Falcata/boosting.h>
#include <Falcata/objective_function.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "gbdt.h"
#include "input_contrib.hpp"
#include "../io/neural_tabular.hpp"
#include "../io/rff_kernel.hpp"

namespace Falcata {

enum class CompositeKind : int {
  kAdditiveResidual = 0,
  kL2ResidualStack = 1,
  kHybridAdditive = 2,
};

struct HybridLog1pTerm {
  std::unique_ptr<GBDT> booster;
  double weight = 1.0;
  double smearing = 1.0;
  double z_lo = -20.0;
  double z_hi = 20.0;
};

struct HybridRFFTerm {
  std::unique_ptr<RFFKernelModelData> model;
  std::vector<int32_t> col_indices;
  double weight = 1.0;
};

struct HybridNeuralTerm {
  std::unique_ptr<NeuralTabularModelData> model;
  std::vector<int32_t> num_col_indices;
  std::vector<int32_t> cat_col_indices;
  double weight = 1.0;
};

/*!
 * \brief Two-model signed term: the mean over K model pairs of ``min(max(0, size), cap) * (2 * q - 1)``.
 *
 * Both boosters have K outputs per row, and output k of one belongs to output k of the other.
 */
struct HybridSignedMagnitudeTerm {
  std::unique_ptr<GBDT> size;
  std::unique_ptr<GBDT> direction;
  double weight = 1.0;
  double magnitude_cap = 0.0;  // 0 = no bound
};

struct HybridSignedMagnitudeSpec {
  const GBDT* size = nullptr;
  const GBDT* direction = nullptr;
  double weight = 1.0;
  double magnitude_cap = 0.0;
};

struct HybridLog1pSpec {
  const GBDT* booster = nullptr;
  double weight = 1.0;
  double smearing = 1.0;
  double z_lo = -20.0;
  double z_hi = 20.0;
};

struct HybridRFFSpec {
  const RFFKernelModelData* model = nullptr;
  std::vector<int32_t> col_indices;
  double weight = 1.0;
};

struct HybridNeuralSpec {
  const NeuralTabularModelData* model = nullptr;
  std::vector<int32_t> num_col_indices;
  std::vector<int32_t> cat_col_indices;
  double weight = 1.0;
  int32_t group_id = -1;  // if >= 0, weight is divided natively by the number of specs sharing group_id
};

/*!
 * \brief Native C++ composite Boosting behind the Boosting / C ABI interface.
 *
 * Supports three single-Booster composite pipelines with ONE final ``objective_function_->ConvertOutput``
 * call (preserving full objective link support for regression, binary, poisson, gamma, tweedie,
 * huber, multiclass, etc.):
 *
 *  1. ``kAdditiveResidual``: evaluates an optional primary GBDT plus a secondary GBDT (e.g. a
 *     ``linear_tree=true`` residual booster) with optional raw-margin clipping ``[clip_lo, clip_hi]``.
 *  2. ``kL2ResidualStack``: evaluates a strided L1 GBDT (``K`` family margins), computes
 *     ``z_l1 = (fam_raw * sig_scale) @ w + b`` and meta-features
 *     ``[z_l1, std, min, max, spread, fam_scaled[0..K-1], x_raw[top_cols]]``, evaluates the L2
 *     residual GBDT, and adds ``(z_l1 / sig_scale) + delta``.
 *  3. ``kHybridAdditive``: combines an optional primary GBDT, optional clipped/weighted linear-tree
 *     GBDT, optional ``log1p`` Duan-smearing GBDT terms, optional ``RFFKernelModelData`` term,
 *     optional ``NeuralTabularModelData`` terms, scalar or per-class intercepts, and optional
 *     temperature scaling before objective output conversion. Two-model signed magnitude terms
 *     (``HybridSignedMagnitudeTerm``) are part of this kind.
 *
 * Persists natively in both text (``composite\n...`` v1/v2/v3) and binary (``FLCC`` v1/v2/v3 magic)
 * formats and integrates directly with ``AutoCompressorModel`` (``FLC_CompressAuto``).
 */
class CompositeBoosting final : public Boosting {
 public:
  static constexpr char kBinaryMagic[4] = {'F', 'L', 'C', 'C'};
  static constexpr uint32_t kBinaryVersionV1 = 1;
  static constexpr uint32_t kBinaryVersion = 2;
  /*! \brief Written only by models with signed magnitude terms, which older readers must refuse */
  static constexpr uint32_t kBinaryVersionV3 = 3;
  static constexpr int32_t kMaxRawFeatures = 1 << 20;
  static constexpr uint32_t kMaxHybridTerms = 256;

  CompositeBoosting() = default;
  ~CompositeBoosting() override = default;

  static std::unique_ptr<CompositeBoosting> CreateAdditive(
      const GBDT* primary,
      const GBDT* secondary,
      bool has_clip_bounds,
      double clip_lo,
      double clip_hi,
      double fallback_intercept = 0.0,
      const std::string& objective_str = std::string());

  static std::unique_ptr<CompositeBoosting> CreateL2Stack(
      const GBDT* l1_strided,
      const GBDT* l2_residual,
      const std::vector<double>& weights,
      double intercept,
      double sig_scale,
      const std::vector<int32_t>& top_col_indices,
      const std::string& objective_str = std::string());

  static std::unique_ptr<CompositeBoosting> CreateHybrid(
      int32_t num_raw_features,
      const GBDT* primary,
      const GBDT* linear,
      double linear_weight,
      bool has_linear_clip,
      double linear_clip_lo,
      double linear_clip_hi,
      const std::vector<HybridLog1pSpec>& log1p_specs,
      const HybridRFFSpec* rff_spec,
      const std::vector<HybridNeuralSpec>& neural_specs,
      double scalar_intercept,
      const std::vector<double>& class_intercepts,
      double temperature,
      bool is_binary,
      int32_t num_classes,
      const std::string& objective_str = std::string(),
      const std::vector<std::string>& feature_names = {});

  /*!
   * \brief Copy ``base`` as a scalar hybrid model and add signed magnitude terms to it.
   * \param base      Single-output GBDT or hybrid composite with an identity output, or null for the terms alone
   * \param terms     Terms to append (at least one)
   * \param intercept Constant added to the base's own
   */
  static std::unique_ptr<CompositeBoosting> CreateWithSignedMagnitude(
      const Boosting* base, const std::vector<HybridSignedMagnitudeSpec>& terms, double intercept);

  bool IsComposite() const override { return true; }
  /*! \brief one submodel whose feature contributions enter the composite's, times weight */
  struct ContribTerm {
    const GBDT* booster = nullptr;
    double weight = 1.0;
    PredictRange range;  // all of the submodel's trees
    std::unique_ptr<InputContribMap> to_input;
  };
  /*!
   * \brief The submodels pred_contrib sums, or a fatal error naming the part of this composite that has no exact
   *        contributions. Built once per model; safe to call from many threads.
   */
  const std::vector<ContribTerm>& ContribTerms() const;
  /*! \brief add the intercepts to the expected values of one row of contributions */
  void AddContribIntercepts(double* output) const;

  CompositeKind kind() const { return kind_; }
  int num_raw_features() const { return num_raw_features_; }
  const GBDT* primary_gbdt() const { return primary_.get(); }
  const GBDT* secondary_gbdt() const { return secondary_.get(); }
  bool has_clip_bounds() const { return has_clip_bounds_; }
  double clip_lo() const { return clip_lo_; }
  double clip_hi() const { return clip_hi_; }
  double linear_weight() const { return linear_weight_; }
  double fallback_intercept() const { return fallback_intercept_; }
  double sig_scale() const { return sig_scale_; }
  double l2_intercept() const { return l2_intercept_; }
  const std::vector<double>& l2_weights() const { return l2_weights_; }
  const std::vector<int32_t>& l2_top_col_indices() const { return l2_top_col_indices_; }
  const std::vector<HybridLog1pTerm>& hybrid_log1p_terms() const { return log1p_terms_; }
  const HybridRFFTerm* hybrid_rff_term() const { return rff_term_.get(); }
  const std::vector<HybridNeuralTerm>& hybrid_neural_terms() const { return neural_terms_; }
  const std::vector<HybridSignedMagnitudeTerm>& hybrid_signed_terms() const { return signed_terms_; }
  double hybrid_scalar_intercept() const { return hybrid_scalar_intercept_; }
  const std::vector<double>& hybrid_class_intercepts() const { return hybrid_class_intercepts_; }
  double temperature() const { return temperature_; }
  double OutputTemperature() const override { return kind_ == CompositeKind::kHybridAdditive ? temperature_ : 1.0; }
  const std::string& objective_str() const { return objective_str_; }
  const ObjectiveFunction* objective_function() const { return objective_function_.get(); }

  // Shared L2 meta-feature row assembler used by CompositeBoosting, AutoCompressorModel,
  // and FLC_EnsembleBuildL2Matrix. Matches DiverseEnsemble._assemble_l2_matrix exact
  // dot-then-intercept order, NumPy NaN propagation, and float32 feature quantization.
  // Returns z_l1 (in FP64). When weights != nullptr, computes z_l1 = dot(fam_raw * sig_scale, weights) + l2_intercept;
  // when weights == nullptr, uses z_l1_override directly. When top_col_indices != nullptr, gathers
  // raw_row[top_col_indices[i]]; otherwise reads raw_row[i] directly for i in [0, n_top_cols).
  template <typename OutT, typename RawT>
  static inline double ComputeL2RowCore(const double* fam_raw,
                                        const double* weights,
                                        int k_families,
                                        double l2_intercept,
                                        double sig_scale,
                                        double z_l1_override,
                                        const RawT* raw_row,
                                        const int32_t* top_col_indices,
                                        int n_top_cols,
                                        OutT* out_meta_row) {
    double dot = 0.0;
    double f_sum = 0.0;
    double f_min = std::numeric_limits<double>::infinity();
    double f_max = -std::numeric_limits<double>::infinity();
    bool any_nan = false;
    for (int j = 0; j < k_families; ++j) {
      const double fs = (sig_scale != 1.0) ? (fam_raw[j] * sig_scale) : fam_raw[j];
      if (std::isnan(fs)) {
        any_nan = true;
      } else {
        if (fs < f_min) f_min = fs;
        if (fs > f_max) f_max = fs;
      }
      f_sum += fs;
      if (weights != nullptr) {
        dot += fs * weights[j];
      }
      out_meta_row[5 + j] = static_cast<OutT>(static_cast<float>(fs));
    }
    const double z_l1 = (weights != nullptr) ? (dot + l2_intercept) : z_l1_override;
    double f_std = std::numeric_limits<double>::quiet_NaN();
    double f_spread = std::numeric_limits<double>::quiet_NaN();
    if (any_nan) {
      f_min = std::numeric_limits<double>::quiet_NaN();
      f_max = std::numeric_limits<double>::quiet_NaN();
    } else {
      const double f_mean = f_sum / static_cast<double>(k_families);
      double sq_sum = 0.0;
      for (int j = 0; j < k_families; ++j) {
        const double fs = (sig_scale != 1.0) ? (fam_raw[j] * sig_scale) : fam_raw[j];
        const double d = fs - f_mean;
        sq_sum += d * d;
      }
      const double var = sq_sum / static_cast<double>(k_families);
      f_std = std::isnan(var) ? std::numeric_limits<double>::quiet_NaN() : std::sqrt(std::max(0.0, var));
      f_spread = f_max - f_min;
    }
    out_meta_row[0] = static_cast<OutT>(static_cast<float>(z_l1));
    out_meta_row[1] = static_cast<OutT>(static_cast<float>(f_std));
    out_meta_row[2] = static_cast<OutT>(static_cast<float>(f_min));
    out_meta_row[3] = static_cast<OutT>(static_cast<float>(f_max));
    out_meta_row[4] = static_cast<OutT>(static_cast<float>(f_spread));
    const size_t base = static_cast<size_t>(5 + k_families);
    if (top_col_indices != nullptr) {
      for (int i = 0; i < n_top_cols; ++i) {
        out_meta_row[base + static_cast<size_t>(i)] =
            static_cast<OutT>(static_cast<float>(raw_row[top_col_indices[i]]));
      }
    } else {
      for (int i = 0; i < n_top_cols; ++i) {
        out_meta_row[base + static_cast<size_t>(i)] = static_cast<OutT>(static_cast<float>(raw_row[i]));
      }
    }
    return z_l1;
  }

  template <typename OutT, typename RawT>
  static inline double ComputeL2Row(const double* fam_raw,
                                    const double* weights,
                                    int k_families,
                                    double l2_intercept,
                                    double sig_scale,
                                    const RawT* raw_row,
                                    const std::vector<int32_t>& top_col_indices,
                                    OutT* out_meta_row) {
    return ComputeL2RowCore<OutT, RawT>(
        fam_raw, weights, k_families, l2_intercept, sig_scale, 0.0, raw_row,
        top_col_indices.empty() ? nullptr : top_col_indices.data(),
        static_cast<int>(top_col_indices.size()), out_meta_row);
  }

  static void EvalGBDTOnRawBatch(const GBDT& sub,
                                 const double* const* raw_rows,
                                 int num_rows,
                                 int num_raw_features,
                                 double* out_raw);

  // ---- Boosting interface ----
  void Init(const Config* config,
            const Dataset* train_data,
            const ObjectiveFunction* objective_function,
            const std::vector<const Metric*>& training_metrics) override;
  void MergeFrom(const Boosting* other) override;
  void ShuffleModels(int start_iter, int end_iter) override;
  void ResetTrainingData(const Dataset* train_data,
                         const ObjectiveFunction* objective_function,
                         const std::vector<const Metric*>& training_metrics) override;
  void ResetConfig(const Config* config) override;
  void AddValidDataset(const Dataset* valid_data,
                       const std::vector<const Metric*>& valid_metrics) override;
  void ResetValidMetrics(int valid_idx, const std::vector<const Metric*>& valid_metrics) override;
  void Train(int snapshot_freq, const std::string& model_output_path) override;
  void RefitTree(const int* tree_leaf_prediction, const size_t nrow, const size_t ncol) override;
  bool TrainOneIter(const score_t* gradients, const score_t* hessians) override;
  void RollbackOneIter() override;
  void RollbackToIteration(int target_iteration) override;
  int GetCurrentIteration() const override;
  std::vector<double> GetEvalAt(int data_idx) const override;
  const double* GetTrainingScore(int64_t* out_len) override;
  int64_t GetNumPredictAt(int data_idx) const override;
  void GetPredictAt(int data_idx, double* result, int64_t* out_len) override;

  int NumPredictOneRow(int start_iteration, int num_iteration, bool is_pred_leaf, bool is_pred_contrib) const override;
  void PredictRaw(const double* features, double* output,
                  const PredictionEarlyStopInstance* early_stop) const override;
  void PredictRawByMap(const std::unordered_map<int, double>& features, double* output,
                       const PredictionEarlyStopInstance* early_stop) const override;
  void Predict(const double* features, double* output,
               const PredictionEarlyStopInstance* early_stop) const override;
  void PredictByMap(const std::unordered_map<int, double>& features, double* output,
                    const PredictionEarlyStopInstance* early_stop) const override;
  void PredictLeafIndex(const double* features, double* output) const override;
  void PredictLeafIndexByMap(const std::unordered_map<int, double>& features, double* output) const override;
  void PredictContrib(const double* features, double* output) const override;
  void PredictContribByMap(const std::unordered_map<int, double>& features,
                           std::vector<std::unordered_map<int, double>>* output) const override;

  std::string DumpModel(int start_iteration, int num_iteration, int feature_importance_type) const override;
  std::string ModelToIfElse(int num_iteration) const override;
  bool SaveModelToIfElse(int num_iteration, const char* filename) const override;
  bool SaveModelToFile(int start_iteration, int num_iterations, int feature_importance_type,
                       const char* filename) const override;
  std::string SaveModelToString(int start_iteration, int num_iterations, int feature_importance_type) const override;
  bool LoadModelFromString(const char* buffer, size_t len) override;
  std::string SaveModelToBinary(int start_iteration, int num_iterations, int feature_importance_type,
                                bool with_stats, bool with_diagnostics, bool f32_leaves,
                                int compress_level) const override;
  bool LoadModelFromBinary(const char* buffer, size_t len) override;

  std::vector<double> FeatureImportance(int num_iteration, int importance_type) const override;

  std::vector<double> FeatureImportancePerOutput(int num_iteration, int importance_type,
                                                 int* out_num_outputs) const override;
  double GetUpperBoundValue() const override;
  double GetLowerBoundValue() const override;
  int MaxFeatureIdx() const override { return std::max(0, num_raw_features_ - 1); }
  std::vector<std::string> FeatureNames() const override { return feature_names_; }
  int LabelIdx() const override { return 0; }
  int NumberOfTotalModel() const override;
  int NumModelPerIteration() const override { return num_class_; }
  int NumberOfClasses() const override { return num_class_; }
  bool NeedAccuratePrediction() const override { return true; }
  bool NeedsZeroThresholdSanitize() const override {
    // Preserve exact tiny numeric magnitudes (<= kZeroThreshold) until each
    // submodel runs its own embedded pools (CatCTR / FeaturePool / ObliquePool),
    // RFF, or neural term; GBDT submodels sanitize after pool evaluation inside
    // EvalGBDTOnRawBatch / PredictContribInRange, matching plain Booster and CUDA.
    return false;
  }
  bool IsLinear() const override;
  void InitPredict(int start_iteration, int num_iteration, bool is_pred_contrib) override;
  PredictRange ResolvePredictRange(int start_iteration, int num_iteration, bool is_pred_contrib) const override;

  void PredictRawInRange(const double* features, double* output, const PredictionEarlyStopInstance* early_stop,
                         const PredictRange& range) const override;
  void PredictRawByMapInRange(const std::unordered_map<int, double>& features, double* output,
                              const PredictionEarlyStopInstance* early_stop,
                              const PredictRange& range) const override;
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

  void PredictDenseBatchInRange(const double* const* rows, int num_rows, double* output,
                                bool is_raw_score, const PredictionEarlyStopInstance* early_stop,
                                const PredictRange& range) const override;

  void ConvertRawToPrediction(double* output, const PredictRange& range) const override;
  bool HasOutputConversion() const override {
    return objective_function_ != nullptr || (kind_ == CompositeKind::kHybridAdditive && temperature_ != 1.0);
  }
  const ObjectiveFunction* GetObjectiveFunction() const override { return objective_function_.get(); }
  OutputConversion DescribeOutputConversion(const PredictRange& range) const override;

  const char* SubModelName() const override { return "composite"; }
  std::string GetLoadedParam() const override {
    if (!loaded_parameter_.empty()) return loaded_parameter_;
    return signed_terms_.empty() ? std::string("{}") : EmbeddedDeviceParam();
  }
  std::string ParserConfigStr() const override { return std::string(); }
  std::unique_ptr<Boosting> Clone(int start_iteration, int num_iteration) const override;

 private:
  void InitObjectiveFromString();
  void ValidateState() const;
  void ResetAllFields();
  /*! \brief A submodel to take feature names from, or null */
  const GBDT* SchemaReference() const;
  /*! \brief The GPU device_type of the submodels as a JSON object ("{}" for CPU ones), so that a reloaded model
  * still routes prediction the way it did before saving */
  std::string EmbeddedDeviceParam() const;
  void ExpandMapRow(const std::unordered_map<int, double>& features, std::vector<double>* dense) const;
  std::string SaveModelToStringV2(int feature_importance_type) const;
  bool LoadModelFromStringV2(const char* buffer, size_t len);
  std::string SaveModelToBinaryV2(int feature_importance_type, bool with_stats, bool with_diagnostics,
                                  bool f32_leaves, int compress_level) const;
  bool LoadModelFromBinaryV2(const char* buffer, size_t len);

  CompositeKind kind_ = CompositeKind::kAdditiveResidual;
  int num_raw_features_ = 0;
  int num_class_ = 1;
  std::vector<std::string> feature_names_;
  std::string objective_str_;
  std::string loaded_parameter_;
  std::unique_ptr<ObjectiveFunction> objective_function_;

  std::unique_ptr<GBDT> primary_;
  std::unique_ptr<GBDT> secondary_;

  // what ContribTerms() built, valid once contrib_ready_ is set
  mutable std::mutex contrib_mutex_;
  mutable std::atomic<bool> contrib_ready_{false};
  mutable std::vector<ContribTerm> contrib_terms_;

  // kAdditiveResidual & kHybridAdditive linear-tree clip/weight fields
  bool has_clip_bounds_ = false;
  double clip_lo_ = 0.0;
  double clip_hi_ = 0.0;
  double linear_weight_ = 1.0;
  double fallback_intercept_ = 0.0;

  // kL2ResidualStack fields
  double sig_scale_ = 1.0;
  double l2_intercept_ = 0.0;
  std::vector<double> l2_weights_;
  std::vector<int32_t> l2_top_col_indices_;

  // kHybridAdditive fields
  std::vector<HybridLog1pTerm> log1p_terms_;
  std::unique_ptr<HybridRFFTerm> rff_term_;
  std::vector<HybridNeuralTerm> neural_terms_;
  std::vector<HybridSignedMagnitudeTerm> signed_terms_;
  double hybrid_scalar_intercept_ = 0.0;
  std::vector<double> hybrid_class_intercepts_;
  double temperature_ = 1.0;

  PredictionEarlyStopInstance no_early_stop_ =
      CreatePredictionEarlyStopInstance("none", PredictionEarlyStopConfig());
};

}  // namespace Falcata

#endif  // FALCATA_SRC_BOOSTING_COMPOSITE_BOOSTING_HPP_
