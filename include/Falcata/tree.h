/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_TREE_H_
#define FALCATA_INCLUDE_FALCATA_TREE_H_

#include <Falcata/dataset.h>
#include <Falcata/meta.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Falcata {

namespace FALB {
// The FALB binary serializer reads and writes the tree arrays directly. It is
// a friend rather than a set of public setters so that the binary format stays
// out of this header, and so no caller outside serialization can assemble a
// Tree from raw arrays without going through the validating loader.
struct TreeIO;
}  // namespace FALB

namespace ModelImport {
// The native XGBoost/CatBoost model importers construct Tree instances
// directly from parsed JSON arrays without round-tripping through text.
struct TreeBuilder;
}  // namespace ModelImport

namespace ModelExport {
// Native zero-dependency model exporters (Treelite JSON, ONNX, PMML).
struct Exporter;
}  // namespace ModelExport

// The CUDA predictor packs the tree arrays into its device layout; a friend
// for the same reason as FALB::TreeIO: read-only access to the raw arrays
// without widening the public interface.
struct TreeDevicePacker;
struct TreeFlatPacker;

namespace Compressor {
struct TreeAccess;
}  // namespace Compressor

#define kCategoricalMask (1)
#define kDefaultLeftMask (2)
#define kObliqueMask (16)

/*! \brief Summary flags emitted by Tree/GBDT columnar dataframe export. */
constexpr uint32_t kTreeDataFrameFlagHasSplit = 1u << 0;
constexpr uint32_t kTreeDataFrameFlagHasSingleNodeTree = 1u << 1;
constexpr uint32_t kTreeDataFrameFlagHasNumericSplit = 1u << 2;
constexpr uint32_t kTreeDataFrameFlagHasCategoricalSplit = 1u << 3;
constexpr uint32_t kTreeDataFrameFlagAllWeightsInt = 1u << 4;
constexpr uint32_t kTreeDataFrameFlagAllValuesInt = 1u << 5;

/*! \brief Output column buffers for direct tree-to-dataframe export. */
struct TreeDataFrameBuffers {
  int64_t* tree_index = nullptr;
  int64_t* node_depth = nullptr;
  int64_t* node_index_offsets = nullptr;
  char* node_index_buf = nullptr;
  int32_t* left_child_row = nullptr;
  int32_t* right_child_row = nullptr;
  int32_t* parent_row = nullptr;
  int32_t* split_feature = nullptr;
  double* split_gain = nullptr;
  double* threshold = nullptr;
  int64_t* cat_threshold_offsets = nullptr;
  char* cat_threshold_buf = nullptr;
  int8_t* decision_type = nullptr;
  int8_t* missing_direction = nullptr;
  int8_t* missing_type = nullptr;
  double* value = nullptr;
  double* weight = nullptr;
  int64_t* count = nullptr;
  int32_t leaf_value_dim = 1;
  double* vector_leaf_values = nullptr;
};

/*!
* \brief Tree model
*/
class Tree {
 public:
  /*!
  * \brief Constructor
  * \param max_leaves The number of max leaves
  * \param track_branch_features Whether to keep track of ancestors of leaf nodes
  * \param is_linear Whether the tree has linear models at each leaf
  * \param leaf_value_dim Number of outputs stored in each leaf
  */
  explicit Tree(int max_leaves, bool track_branch_features, bool is_linear,
                int leaf_value_dim = 1);

  /*!
  * \brief Constructor, from a string
  * \param str Model string
  * \param used_len used count of str
  */
  Tree(const char* str, size_t* used_len);

  /*!
  * \brief Deep-copy this tree for inference/serialization, omitting training-only dataset bin arrays.
  */
  std::unique_ptr<Tree> Clone() const;

  virtual ~Tree() noexcept = default;

  /*!
  * \brief Performing a split on tree leaves.
  * \param leaf Index of leaf to be split
  * \param feature Index of feature; the converted index after removing useless features
  * \param real_feature Index of feature, the original index on data
  * \param threshold_bin Threshold(bin) of split
  * \param threshold_double Threshold on feature value
  * \param left_value Model Left child output
  * \param right_value Model Right child output
  * \param left_cnt Count of left child
  * \param right_cnt Count of right child
  * \param left_weight Weight of left child
  * \param right_weight Weight of right child
  * \param gain Split gain
  * \param missing_type missing type
  * \param default_left default direction for missing value
  * \return The index of new leaf.
  */
  int Split(int leaf, int feature, int real_feature, uint32_t threshold_bin,
            double threshold_double, double left_value, double right_value,
            int left_cnt, int right_cnt, double left_weight, double right_weight,
            float gain, MissingType missing_type, bool default_left);

  /*!
  * \brief Performing a split on tree leaves, with categorical feature
  * \param leaf Index of leaf to be split
  * \param feature Index of feature; the converted index after removing useless features
  * \param real_feature Index of feature, the original index on data
  * \param threshold_bin Threshold(bin) of split, use bitset to represent
  * \param num_threshold_bin size of threshold_bin
  * \param threshold Thresholds of real feature value, use bitset to represent
  * \param num_threshold size of threshold
  * \param left_value Model Left child output
  * \param right_value Model Right child output
  * \param left_cnt Count of left child
  * \param right_cnt Count of right child
  * \param left_weight Weight of left child
  * \param right_weight Weight of right child
  * \param gain Split gain
  * \return The index of new leaf.
  */
  int SplitCategorical(int leaf, int feature, int real_feature, const uint32_t* threshold_bin, int num_threshold_bin,
                       const uint32_t* threshold, int num_threshold, double left_value, double right_value,
                       int left_cnt, int right_cnt, double left_weight, double right_weight, float gain, MissingType missing_type);

  /*!
  * \brief Performing a sparse oblique split on tree leaves:
  *        sum_k weights[k] * (isnan(x[real_features[k]]) ? imputes[k] : x[real_features[k]]) <= threshold_double.
  */
  int SplitOblique(int leaf, int primary_inner_feature, int primary_real_feature,
                   const std::vector<int>& real_features,
                   const std::vector<double>& weights,
                   const std::vector<double>& imputes,
                   double threshold_double, double left_value, double right_value,
                   int left_cnt, int right_cnt, double left_weight, double right_weight, float gain);

  /*!
  * \brief Bottom-up post-pruning (XGBoost-style min_split_loss) in Falcata's native split_gain units.
  *        Collapses any internal node whose children are both leaves and whose split_gain_ < min_gain,
  *        recursively exposing parents, and compacts surviving nodes/leaves into contiguous arrays.
  * \param min_gain Threshold in split_gain_ units (<= 0.0 is a no-op).
  * \param old_to_new_leaf Optional output mapping each original leaf index [0, L_orig) to its surviving
  *        compacted leaf index [0, L_new).
  * \return Number of internal splits pruned (0 if unchanged).
  */
  int PostPrune(double min_gain, std::vector<int>* old_to_new_leaf = nullptr);

  /*! \brief Vector leaves, training only: every internal node's outputs, flat [node][target] (what each node's leaf held
   *  before it was split). PostPrune gives them to the leaves it merges, then drops them; not part of the model. */
  void SetInternalValuesVec(std::vector<double> values) { internal_values_vec_ = std::move(values); }

  /*! \brief Get the output of one leaf */
  inline double LeafOutput(int leaf) const { return leaf_value_[leaf]; }

  /*! \brief Whether this tree stores PGBM per-leaf variance estimates. */
  inline bool has_leaf_var() const { return static_cast<int>(leaf_var_.size()) >= num_leaves_ && !leaf_var_.empty(); }

  /*! \brief Get PGBM per-leaf variance vector (empty if not populated). */
  inline const std::vector<double>& leaf_var() const { return leaf_var_; }

  /*! \brief Get PGBM variance estimate for one leaf (0.0 if unset). */
  inline double LeafVar(int leaf) const {
    return (leaf >= 0 && static_cast<size_t>(leaf) < leaf_var_.size()) ? leaf_var_[static_cast<size_t>(leaf)] : 0.0;
  }

  /*! \brief Set PGBM per-leaf variance vector (empty clears variance metadata). */
  inline void SetLeafVar(std::vector<double> vars) {
    if (!vars.empty()) {
      CHECK_EQ(static_cast<int>(vars.size()), num_leaves_);
    }
    leaf_var_ = std::move(vars);
  }

  /*! \brief Clear PGBM per-leaf variance metadata. */
  inline void ClearLeafVar() { leaf_var_.clear(); }

  /*! \brief Get one target from a vector leaf. */
  inline double LeafOutput(int leaf, int target) const {
    CHECK_GE(target, 0);
    CHECK_LT(target, leaf_value_dim_);
    if (leaf_value_dim_ == 1) {
      return leaf_value_[leaf];
    }
    return leaf_values_vec_[static_cast<size_t>(leaf) * leaf_value_dim_ + target];
  }

  /*! \brief Get all outputs of one leaf as a contiguous vector. */
  inline const double* LeafOutputVector(int leaf) const {
    if (leaf_value_dim_ == 1) {
      return leaf_value_.data() + leaf;
    }
    return leaf_values_vec_.data() + static_cast<size_t>(leaf) * leaf_value_dim_;
  }

  /*! \brief Number of outputs stored in each leaf. */
  inline int leaf_value_dim() const { return leaf_value_dim_; }

  /*! \brief Set the output of one leaf */
  inline void SetLeafOutput(int leaf, double output) {
    CHECK_EQ(leaf_value_dim_, 1);
    leaf_value_[leaf] = MaybeRoundToZero(output);
    InvalidateShapCache();
  }

  /*! \brief Set one target in a vector leaf. */
  inline void SetLeafOutput(int leaf, int target, double output) {
    CHECK_GE(target, 0);
    CHECK_LT(target, leaf_value_dim_);
    const double rounded = MaybeRoundToZero(output);
    if (leaf_value_dim_ == 1) {
      leaf_value_[leaf] = rounded;
      InvalidateShapCache();
      return;
    }
    leaf_values_vec_[static_cast<size_t>(leaf) * leaf_value_dim_ + target] = rounded;
    if (target == 0) {
      leaf_value_[leaf] = rounded;
      InvalidateShapCache();
    }
  }

  /*!
  * \brief Adding prediction value of this tree model to scores
  * \param data The dataset
  * \param num_data Number of total data
  * \param score Will add prediction to score
  */
  virtual void AddPredictionToScore(const Dataset* data,
                            data_size_t num_data,
                            double* score) const;

  /*!
  * \brief Adding prediction value of this tree model to scores
  * \param data The dataset
  * \param used_data_indices Indices of used data
  * \param num_data Number of total data
  * \param score Will add prediction to score
  */
  virtual void AddPredictionToScore(const Dataset* data,
                            const data_size_t* used_data_indices,
                            data_size_t num_data, double* score) const;

  /*!
  * \brief Score a Dataset using this tree's real feature indices and thresholds (not training bin indices).
  *        Safe for trees loaded from a model file or refitted onto a Dataset with different bin mappers.
  */
  void AddPredictionToScoreByRealThreshold(const Dataset* data,
                                           data_size_t num_data,
                                           double* score) const;

  /*!
  * \brief Clone this tree with split_feature_inner_ / threshold_in_bin_ bound exactly to \p data's numerical
  *        bin mappers, so device-side CUDATree scoring can run without host fallbacks. Returns nullptr when any
  *        node is categorical, oblique, linear, dropped, straddles a bin, or has a mismatched missing type.
  */
  std::unique_ptr<Tree> TryRebindForNumericalDataset(const Dataset* data) const;

  /*!
  * \brief Route binned training rows through this tree and write their leaf indices.
  * \param data The dataset
  * \param used_data_indices Row indices to route (must be non-null)
  * \param num_data Number of rows in used_data_indices
  * \param out_leaf_indices Output array of length num_data (out_leaf_indices[i] = leaf of used_data_indices[i])
  */
  void GetLeafIndices(const Dataset* data,
                      const data_size_t* used_data_indices,
                      data_size_t num_data, int* out_leaf_indices) const;

  /*!
  * \brief Get upper bound leaf value of this tree model
  */
  double GetUpperBoundValue() const;

  /*!
  * \brief Get lower bound leaf value of this tree model
  */
  double GetLowerBoundValue() const;

  /*!
  * \brief Prediction on one record
  * \param feature_values Feature value of this record
  * \return Prediction result
  */
  inline double Predict(const double* feature_values) const;
  inline double PredictByMap(const std::unordered_map<int, double>& feature_values) const;

  /*! \brief Predict all leaf outputs after one tree traversal. */
  inline const double* PredictVector(const double* feature_values) const;
  inline const double* PredictVectorByMap(
      const std::unordered_map<int, double>& feature_values) const;

  inline int PredictLeafIndex(const double* feature_values) const;
  inline int PredictLeafIndexByMap(const std::unordered_map<int, double>& feature_values) const;

  inline void PredictContrib(const double* feature_values, int num_features, double* output);
  inline void PredictContribClassic(const double* feature_values, int num_features, double* output);
  inline void PredictContribByMap(const std::unordered_map<int, double>& feature_values,
                                  int num_features, std::unordered_map<int, double>* output);
  inline void PredictInteractions(const double* feature_values, int num_features, double* output);

  /*! \brief Get Number of leaves*/
  inline int num_leaves() const { return num_leaves_; }

  /*! \brief Get Number of categorical split nodes*/
  inline int num_cat() const { return num_cat_; }

  /*! \brief Get Number of sparse oblique split nodes*/
  inline int num_oblique() const { return num_oblique_; }

  inline bool IsObliqueSplit(int node_idx) const {
    return GetDecisionType(decision_type_[node_idx], kObliqueMask);
  }

  /*! \brief Rebuild per-node oblique index map from decision_type_ after loading/mutation. */
  void RebuildObliqueNodeMap();

  /*!
  * \brief Return true iff this tree is a complete oblivious (symmetric) binary tree of depth D >= 1
  *        (exactly 2^D leaves all at depth D, and every internal node at depth d shares the identical
  *        split feature, decision type, and numerical threshold / categorical bitset).
  * \param out_depth Optional output receiving D.
  * \param out_level_nodes Optional output receiving length-D representative internal node index per depth.
  * \param out_bit_to_leaf Optional output receiving length-2^D map from bit-path index
  *        (updated as idx = (idx << 1) | go_right across d = 0..D-1) to Tree leaf index.
  */
  bool IsOblivious(int* out_depth = nullptr,
                   std::vector<int>* out_level_nodes = nullptr,
                   std::vector<int>* out_bit_to_leaf = nullptr) const;

  /*!
  * \brief The split nodes a row passes on its way to a leaf, on average: the training rows through each split node over
  *        the rows at the root (each split node's share of the data), or the mean depth of the leaves when the tree
  *        has no row counts (a model saved without them). The cost a predictor pays per row and tree.
  */
  double MeanSplitsPerRow() const;

  /*! \brief Get depth of specific leaf*/
  inline int leaf_depth(int leaf_idx) const { return leaf_depth_[leaf_idx]; }

  /*! \brief Get parent of specific leaf*/
  inline int leaf_parent(int leaf_idx) const {return leaf_parent_[leaf_idx]; }

  /*! \brief Get feature of specific split (original feature index)*/
  inline int split_feature(int split_idx) const { return split_feature_[split_idx]; }

  /*! \brief Get feature of specific split*/
  inline int split_feature_inner(int split_idx) const { return split_feature_inner_[split_idx]; }

  /*! \brief Get features on leaf's branch*/
  inline std::vector<int> branch_features(int leaf) const { return branch_features_[leaf]; }

  inline double split_gain(int split_idx) const { return split_gain_[split_idx]; }

  /*!
  * \brief Add the gain of every split of a vector-leaf tree to its feature, divided between the targets.
  *
  * A split of a vector-leaf tree records one gain, summed over the targets. Target t's part of it is taken in
  * proportion to w_l * w_r / (w_l + w_r) * (v_l[t] - v_r[t])^2, where w and v are the children's Hessian sums and
  * Hessian-weighted mean outputs. For Hessians shared by all targets (multi_regression), no leaf
  * regularization (lambda_l2, or cat_l2 on categorical splits) and neither quantized nor sketched gradients this is
  * exactly the gain the split has on target t.
  * A split whose children have equal outputs (a tree shrunk to zero) is divided equally.
  * \param num_features Number of features (columns) of out
  * \param out Row-major [target][feature] array that is added to
  */
  void AddSplitGainPerTarget(size_t num_features, double* out) const;

  inline bool IsNumericalSplit(int node_idx) const {
    return !GetDecisionType(decision_type_[node_idx], kCategoricalMask);
  }

  inline int left_child(int node_idx) const { return left_child_[node_idx]; }

  inline int right_child(int node_idx) const { return right_child_[node_idx]; }

  inline double threshold(int node_idx) const {
    return threshold_[node_idx];
  }

  inline uint32_t threshold_in_bin(int node_idx) const {
    return threshold_in_bin_[node_idx];
  }

  inline int8_t decision_type(int node_idx) const {
    return decision_type_[node_idx];
  }

  inline int cat_boundaries(int cat_idx) const {
    return cat_boundaries_[cat_idx];
  }

  inline uint32_t cat_threshold(int idx) const {
    return cat_threshold_[idx];
  }

  inline int cat_boundaries_inner(int cat_idx) const {
    return cat_boundaries_inner_[cat_idx];
  }

  inline uint32_t cat_threshold_inner(int idx) const {
    return cat_threshold_inner_[idx];
  }

  /*! \brief Get the number of data points that fall at or below this node*/
  inline int data_count(int node) const { return node >= 0 ? internal_count_[node] : leaf_count_[~node]; }

  /*!
  * \brief Shrinkage for the tree's output
  *        shrinkage rate (a.k.a learning rate) is used to tune the training process
  * \param rate The factor of shrinkage
  */
  virtual inline void Shrinkage(double rate) {
    if (leaf_value_dim_ > 1) {
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 1024) if (num_leaves_ * leaf_value_dim_ >= 2048)
      for (int i = 0; i < num_leaves_ * leaf_value_dim_; ++i) {
        leaf_values_vec_[i] = MaybeRoundToZero(leaf_values_vec_[i] * rate);
      }
    }
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 1024) if (num_leaves_ >= 2048)
    for (int i = 0; i < num_leaves_ - 1; ++i) {
      leaf_value_[i] = MaybeRoundToZero(leaf_value_[i] * rate);
      internal_value_[i] = MaybeRoundToZero(internal_value_[i] * rate);
      if (is_linear_) {
        leaf_const_[i] = MaybeRoundToZero(leaf_const_[i] * rate);
        for (size_t j = 0; j < leaf_coeff_[i].size(); ++j) {
          leaf_coeff_[i][j] = MaybeRoundToZero(leaf_coeff_[i][j] * rate);
        }
      }
    }
    leaf_value_[num_leaves_ - 1] =
        MaybeRoundToZero(leaf_value_[num_leaves_ - 1] * rate);
    if (is_linear_) {
      leaf_const_[num_leaves_ - 1] = MaybeRoundToZero(leaf_const_[num_leaves_ - 1] * rate);
      for (size_t j = 0; j < leaf_coeff_[num_leaves_ - 1].size(); ++j) {
        leaf_coeff_[num_leaves_ - 1][j] = MaybeRoundToZero(leaf_coeff_[num_leaves_ - 1][j] * rate);
      }
    }
    if (!leaf_var_.empty()) {
      const double rate2 = rate * rate;
      const int n_var = std::min<int>(num_leaves_, static_cast<int>(leaf_var_.size()));
      for (int i = 0; i < n_var; ++i) {
        leaf_var_[static_cast<size_t>(i)] *= rate2;
      }
    }
    shrinkage_ *= rate;
    InvalidateShapCache();
  }

  inline double shrinkage() const { return shrinkage_; }

  inline void SetShrinkage(double shrinkage) { shrinkage_ = shrinkage; }

  /*! \brief Unscaled birth values of a tree's outputs for lossless lazy scale restoration. */
  struct LeafScaleSnapshot {
    std::vector<double> leaf_value;
    std::vector<double> internal_value;
    std::vector<double> leaf_values_vec;
    std::vector<double> leaf_const;
    std::vector<std::vector<double>> leaf_coeff;
    std::vector<double> leaf_var;
    double shrinkage = 1.0;
  };

  /*! \brief Capture a snapshot of this tree's current output values and shrinkage. */
  inline LeafScaleSnapshot CaptureScaleSnapshot() const {
    LeafScaleSnapshot snap;
    snap.leaf_value = leaf_value_;
    snap.internal_value = internal_value_;
    snap.leaf_values_vec = leaf_values_vec_;
    snap.leaf_const = leaf_const_;
    snap.leaf_coeff = leaf_coeff_;
    snap.leaf_var = leaf_var_;
    snap.shrinkage = shrinkage_;
    return snap;
  }

  /*! \brief Restore output values and shrinkage from a previously captured snapshot. */
  virtual inline void RestoreScaleSnapshot(const LeafScaleSnapshot& snap) {
    leaf_value_ = snap.leaf_value;
    internal_value_ = snap.internal_value;
    leaf_values_vec_ = snap.leaf_values_vec;
    leaf_const_ = snap.leaf_const;
    leaf_coeff_ = snap.leaf_coeff;
    leaf_var_ = snap.leaf_var;
    shrinkage_ = snap.shrinkage;
    InvalidateShapCache();
  }

  virtual inline void AddBias(double val) {
    if (leaf_value_dim_ > 1) {
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 1024) if (num_leaves_ * leaf_value_dim_ >= 2048)
      for (int i = 0; i < num_leaves_ * leaf_value_dim_; ++i) {
        leaf_values_vec_[i] = MaybeRoundToZero(leaf_values_vec_[i] + val);
      }
    }
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 1024) if (num_leaves_ >= 2048)
    for (int i = 0; i < num_leaves_ - 1; ++i) {
      leaf_value_[i] = MaybeRoundToZero(leaf_value_[i] + val);
      internal_value_[i] = MaybeRoundToZero(internal_value_[i] + val);
    }
    leaf_value_[num_leaves_ - 1] =
        MaybeRoundToZero(leaf_value_[num_leaves_ - 1] + val);
    if (is_linear_) {
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 1024) if (num_leaves_ >= 2048)
      for (int i = 0; i < num_leaves_ - 1; ++i) {
        leaf_const_[i] = MaybeRoundToZero(leaf_const_[i] + val);
      }
      leaf_const_[num_leaves_ - 1] = MaybeRoundToZero(leaf_const_[num_leaves_ - 1] + val);
    }
    // force to 1.0
    shrinkage_ = 1.0f;
    InvalidateShapCache();
  }

  /*! \brief Add val to the leaf outputs only. A refit keeps the internal values of the tree it refits, and those
   *  already hold the init score that AddBias added in training. */
  inline void AddBiasToLeaves(double val) {
    const std::vector<double> internal_value = internal_value_;
    AddBias(val);
    internal_value_ = internal_value;
  }

  virtual inline void AddBiasVec(const std::vector<double>& biases) {
    CHECK_EQ(static_cast<int>(biases.size()), leaf_value_dim_);
    if (leaf_value_dim_ > 1) {
      for (int l = 0; l < num_leaves_; ++l) {
        for (int t = 0; t < leaf_value_dim_; ++t) {
          const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(leaf_value_dim_) + static_cast<size_t>(t);
          leaf_values_vec_[idx] = MaybeRoundToZero(leaf_values_vec_[idx] + biases[static_cast<size_t>(t)]);
        }
        leaf_value_[l] = leaf_values_vec_[static_cast<size_t>(l) * static_cast<size_t>(leaf_value_dim_)];
      }
      const double b0 = biases[0];
      for (int i = 0; i < num_leaves_ - 1; ++i) {
        internal_value_[i] = MaybeRoundToZero(internal_value_[i] + b0);
      }
    } else if (!biases.empty()) {
      AddBias(biases[0]);
      return;
    }
    shrinkage_ = 1.0f;
    InvalidateShapCache();
  }

  virtual inline void AsConstantTree(double val, int count = 0) {
    num_leaves_ = 1;
    shrinkage_ = 1.0f;
    leaf_value_[0] = val;
    if (leaf_value_dim_ > 1) {
      for (int target = 0; target < leaf_value_dim_; ++target) {
        leaf_values_vec_[target] = val;
      }
    }
    if (is_linear_) {
      leaf_const_[0] = val;
    }
    leaf_count_[0] = count;
    if (!leaf_var_.empty()) {
      leaf_var_.assign(1, 0.0);
    }
    InvalidateShapCache();
  }

  virtual inline void AsConstantTreeVec(const std::vector<double>& vals, int count = 0) {
    CHECK_EQ(static_cast<int>(vals.size()), leaf_value_dim_);
    num_leaves_ = 1;
    shrinkage_ = 1.0f;
    leaf_value_[0] = vals.empty() ? 0.0 : vals[0];
    if (leaf_value_dim_ > 1) {
      for (int target = 0; target < leaf_value_dim_; ++target) {
        leaf_values_vec_[target] = vals[static_cast<size_t>(target)];
      }
    }
    if (is_linear_) {
      leaf_const_[0] = leaf_value_[0];
    }
    leaf_count_[0] = count;
    if (!leaf_var_.empty()) {
      leaf_var_.assign(1, 0.0);
    }
    InvalidateShapCache();
  }

  /*! \brief Recompute internal_value_ bottom-up as the count-weighted average of target-0 child values.
   *  Used after GPU full-output vector-leaf refit so internal node values reflect target-0 refitted
   *  leaf outputs rather than plane-0 sketched split-scoring projections. */
  inline void RecomputeInternalValuesFromLeaves() {
    const int num_internal = num_leaves_ - 1;
    if (num_internal <= 0 || static_cast<int>(internal_value_.size()) < num_internal ||
        static_cast<int>(leaf_value_.size()) < num_leaves_) {
      return;
    }
    // Nodes are created in parent-before-child topological order, so reverse iteration visits
    // every child before its parent.
    std::vector<double> node_weight(static_cast<size_t>(num_internal), 0.0);
    for (int node = num_internal - 1; node >= 0; --node) {
      const auto child_val_weight = [&](int child, double* val, double* w) {
        if (child < 0) {
          const int leaf = ~child;
          *val = (leaf < num_leaves_) ? leaf_value_[static_cast<size_t>(leaf)] : 0.0;
          *w = (leaf < static_cast<int>(leaf_count_.size()) && leaf_count_[static_cast<size_t>(leaf)] > 0)
                   ? static_cast<double>(leaf_count_[static_cast<size_t>(leaf)])
                   : 1.0;
        } else if (child < num_internal) {
          *val = internal_value_[static_cast<size_t>(child)];
          *w = node_weight[static_cast<size_t>(child)];
        } else {
          *val = 0.0;
          *w = 0.0;
        }
      };
      double lv = 0.0, lw = 0.0, rv = 0.0, rw = 0.0;
      child_val_weight(left_child_[static_cast<size_t>(node)], &lv, &lw);
      child_val_weight(right_child_[static_cast<size_t>(node)], &rv, &rw);
      const double tw = lw + rw;
      internal_value_[static_cast<size_t>(node)] = (tw > 0.0) ? ((lv * lw + rv * rw) / tw) : 0.0;
      node_weight[static_cast<size_t>(node)] = tw;
    }
    InvalidateShapCache();
  }

  /*! \brief Serialize this object to string*/
  std::string ToString() const;

  /*! \brief Append serialized text representation of this tree to `out` */
  void AppendToString(std::string* out, const std::string* preformatted_shrinkage = nullptr) const;

  /*! \brief Estimate serialized text length in bytes for pre-reservation */
  size_t EstimateTextSize() const;

  /*! \brief Serialize this object to json*/
  std::string ToJSON() const;

  /*! \brief Compute exact row count and string byte sizes for columnar dataframe export. */
  void GetDataFrameExportSizes(int tree_idx,
                               int64_t* out_num_nodes,
                               int64_t* out_node_index_buf_len,
                               int64_t* out_cat_threshold_buf_len) const;

  /*! \brief Export all nodes of this tree in pre-order DFS directly into columnar buffers. */
  uint32_t ExportToDataFrameColumns(int tree_idx,
                                    int64_t row_offset,
                                    int64_t node_index_byte_offset,
                                    int64_t cat_threshold_byte_offset,
                                    const TreeDataFrameBuffers& bufs) const;

  /*! \brief Append numerical split thresholds for ``feature_idx`` into ``out``; fatal on categorical split. */
  void CollectSplitThresholds(int feature_idx, std::vector<double>* out) const;

  /*! \brief Friedman (2001) exact tree-based weighted traversal for partial dependence. */
  void PartialDependenceRecursion(const int32_t* target_features,
                                  const double* grid_point,
                                  int num_target_features,
                                  double* out) const;

  /*! \brief Serialize linear model of tree node to json*/
  std::string LinearModelToJSON(int index) const;

  /*! \brief Serialize this object to if-else statement*/
  std::string ToIfElse(int index, bool predict_leaf_index) const;

  inline static bool IsZero(double fval) {
    return (fval >= -kZeroThreshold && fval <= kZeroThreshold);
  }

  inline static double MaybeRoundToZero(double fval) {
    return IsZero(fval) ? 0 : fval;
  }

  inline static bool GetDecisionType(int8_t decision_type, int8_t mask) {
    return (decision_type & mask) > 0;
  }

  inline static void SetDecisionType(int8_t* decision_type, bool input, int8_t mask) {
    if (input) {
      (*decision_type) |= mask;
    } else {
      (*decision_type) &= (127 - mask);
    }
  }

  inline static int8_t GetMissingType(int8_t decision_type) {
    return (decision_type >> 2) & 3;
  }

  inline static void SetMissingType(int8_t* decision_type, int8_t input) {
    (*decision_type) &= 3;
    (*decision_type) |= (input << 2);
  }

  void RecomputeMaxDepth();
  /*! \brief Whether the maximum depth is known (computed by RecomputeMaxDepth or read from a FALB model) */
  inline bool HasMaxDepth() const { return max_depth_ >= 0; }
  /*! \brief Whether TreeSHAP precomputed metadata (max_depth, expected value, node cover ratios) is valid */
  inline bool HasShapCache() const { return max_depth_ >= 0 && shap_cache_valid_; }

  /*!
  * \brief Check a deserialized tree before anything walks it: children form
  *        one tree rooted at node 0 (no cycle, no out-of-range or repeated
  *        child), split features index inputs below num_features, categorical
  *        splits name a valid bitset, and linear leaves use valid features.
  *        Calls Log::Fatal on the first violation.
  */
  void CheckLoadedStructure(int num_features) const;

  int NextLeafId() const { return num_leaves_; }

  /*! \brief Get the linear model constant term (bias) of one leaf */
  inline double LeafConst(int leaf) const { return leaf_const_[leaf]; }

  /*! \brief Get the linear model coefficients of one leaf */
  inline std::vector<double> LeafCoeffs(int leaf) const { return leaf_coeff_[leaf]; }

  /*! \brief Get the linear model features of one leaf */
  inline std::vector<int> LeafFeaturesInner(int leaf) const {return leaf_features_inner_[leaf]; }

  /*! \brief Whether the per-leaf linear regressions are actually populated.
   *
   * is_linear() only says the tree was GROWN as a linear tree. Refit hands
   * back a tree that has not had its leaf features and coefficients rebuilt
   * yet, so anything that reads them must ask this first rather than trusting
   * the flag. */
  inline bool HasDatasetScoringMetadata() const {
    // what AddPredictionToScore(const Dataset*, ...) needs: the inner split features and bin thresholds a trained
    // tree has and a tree loaded from a model string or file lacks (a constant tree needs neither)
    return num_leaves_ <= 1 ||
           (split_feature_inner_.size() >= static_cast<size_t>(num_leaves_ - 1) &&
            threshold_in_bin_.size() >= static_cast<size_t>(num_leaves_ - 1));
  }

  inline bool HasLinearMetadata() const {
    return is_linear_ &&
           static_cast<int>(leaf_features_inner_.size()) >= num_leaves_ &&
           static_cast<int>(leaf_coeff_.size()) >= num_leaves_ &&
           static_cast<int>(leaf_const_.size()) >= num_leaves_;
  }

  /*! \brief Get the linear model features of one leaf */
  inline std::vector<int> LeafFeatures(int leaf) const {return leaf_features_[leaf]; }

  /*! \brief Set the linear model coefficients on one leaf */
  inline void SetLeafCoeffs(int leaf, const std::vector<double>& output) {
    leaf_coeff_[leaf].resize(output.size());
    for (size_t i = 0; i < output.size(); ++i) {
      leaf_coeff_[leaf][i] = MaybeRoundToZero(output[i]);
    }
  }

  /*! \brief Set the linear model constant term (bias) on one leaf */
  inline void SetLeafConst(int leaf, double output) {
    leaf_const_[leaf] = MaybeRoundToZero(output);
  }

  /*! \brief Set the linear model features on one leaf */
  inline void SetLeafFeaturesInner(int leaf, const std::vector<int>& features) {
    leaf_features_inner_[leaf] = features;
  }

  /*! \brief Set the linear model features on one leaf */
  inline void SetLeafFeatures(int leaf, const std::vector<int>& features) {
    leaf_features_[leaf] = features;
  }

  inline bool is_linear() const { return is_linear_; }

  #ifdef USE_CUDA
  inline bool is_cuda_tree() const { return is_cuda_tree_; }
  #endif  // USE_CUDA

  inline void SetIsLinear(bool is_linear) {
    is_linear_ = is_linear;
  }

  friend struct FALB::TreeIO;
  friend struct ModelImport::TreeBuilder;
  friend struct ModelExport::Exporter;
  friend struct TreeDevicePacker;
  friend struct TreeFlatPacker;
  friend struct Compressor::TreeAccess;

 protected:
  std::string NumericalDecisionIfElse(int node) const;

  std::string CategoricalDecisionIfElse(int node) const;

  inline int NumericalDecision(double fval, int node) const {
    uint8_t missing_type = GetMissingType(decision_type_[node]);
    if (std::isnan(fval) && missing_type != MissingType::NaN) {
      fval = 0.0f;
    }
    if ((missing_type == MissingType::Zero && IsZero(fval))
        || (missing_type == MissingType::NaN && std::isnan(fval))) {
      if (GetDecisionType(decision_type_[node], kDefaultLeftMask)) {
        return left_child_[node];
      } else {
        return right_child_[node];
      }
    }
    if (fval <= threshold_[node]) {
      return left_child_[node];
    } else {
      return right_child_[node];
    }
  }

  inline int NumericalDecisionInner(uint32_t fval, int node, uint32_t default_bin, uint32_t max_bin) const {
    uint8_t missing_type = GetMissingType(decision_type_[node]);
    if ((missing_type == MissingType::Zero && fval == default_bin)
        || (missing_type == MissingType::NaN && fval == max_bin)) {
      if (GetDecisionType(decision_type_[node], kDefaultLeftMask)) {
        return left_child_[node];
      } else {
        return right_child_[node];
      }
    }
    if (fval <= threshold_in_bin_[node]) {
      return left_child_[node];
    } else {
      return right_child_[node];
    }
  }

  inline int CategoricalDecision(double fval, int node) const {
    int int_fval;
    if (!(fval >= static_cast<double>(std::numeric_limits<int>::min()) &&
          fval <= static_cast<double>(std::numeric_limits<int>::max()))) {
      return right_child_[node];
    } else {
      int_fval = static_cast<int>(fval);
      if (int_fval < 0) {
        return right_child_[node];
      }
    }
    int cat_idx = static_cast<int>(threshold_[node]);
    if (Common::FindInBitset(cat_threshold_.data() + cat_boundaries_[cat_idx],
                             cat_boundaries_[cat_idx + 1] - cat_boundaries_[cat_idx], int_fval)) {
      return left_child_[node];
    }
    return right_child_[node];
  }

  inline int CategoricalDecisionInner(uint32_t fval, int node) const {
    int cat_idx = static_cast<int>(threshold_in_bin_[node]);
    if (Common::FindInBitset(cat_threshold_inner_.data() + cat_boundaries_inner_[cat_idx],
                             cat_boundaries_inner_[cat_idx + 1] - cat_boundaries_inner_[cat_idx], fval)) {
      return left_child_[node];
    }
    return right_child_[node];
  }

  inline int ObliqueDecision(const double* feature_values, int node) const {
    const int ob_idx = oblique_node_idx_[node];
    const int start = oblique_boundaries_[ob_idx];
    const int end = oblique_boundaries_[ob_idx + 1];
    double acc = 0.0;
    for (int k = start; k < end; ++k) {
      double v = feature_values[oblique_features_[k]];
      if (std::isnan(v)) {
        v = oblique_imputes_[k];
      }
      acc += oblique_weights_[k] * v;
    }
    return (acc <= threshold_[node]) ? left_child_[node] : right_child_[node];
  }

  inline int ObliqueDecisionByMap(const std::unordered_map<int, double>& feature_values, int node) const {
    const int ob_idx = oblique_node_idx_[node];
    const int start = oblique_boundaries_[ob_idx];
    const int end = oblique_boundaries_[ob_idx + 1];
    double acc = 0.0;
    for (int k = start; k < end; ++k) {
      const auto it = feature_values.find(oblique_features_[k]);
      double v = (it != feature_values.end()) ? it->second : 0.0;
      if (std::isnan(v)) {
        v = oblique_imputes_[k];
      }
      acc += oblique_weights_[k] * v;
    }
    return (acc <= threshold_[node]) ? left_child_[node] : right_child_[node];
  }

  inline int Decision(double fval, int node) const {
    if (GetDecisionType(decision_type_[node], kCategoricalMask)) {
      return CategoricalDecision(fval, node);
    } else {
      return NumericalDecision(fval, node);
    }
  }

  inline int DecisionInner(uint32_t fval, int node, uint32_t default_bin, uint32_t max_bin) const {
    if (GetDecisionType(decision_type_[node], kCategoricalMask)) {
      return CategoricalDecisionInner(fval, node);
    } else {
      return NumericalDecisionInner(fval, node, default_bin, max_bin);
    }
  }

  inline void Split(int leaf, int feature, int real_feature, double left_value, double right_value, int left_cnt, int right_cnt,
                    double left_weight, double right_weight, float gain);
  /*!
  * \brief Find leaf index of which record belongs by features
  * \param feature_values Feature value of this record
  * \return Leaf index
  */
  inline int GetLeaf(const double* feature_values) const;
  inline int GetLeafByMap(const std::unordered_map<int, double>& feature_values) const;

  /*! \brief Serialize one node to json*/
  std::string NodeToJSON(int index) const;

  /*! \brief Serialize one node to if-else statement*/
  std::string NodeToIfElse(int index, bool predict_leaf_index) const;

  std::string NodeToIfElseByMap(int index, bool predict_leaf_index) const;

  double ExpectedValue() const;

  /*! \brief This is used fill in leaf_depth_ after reloading a model*/
  inline void RecomputeLeafDepths(int node = 0, int depth = 0);

  /*!
  * \brief Used by TreeSHAP for data we keep about our decision path
  */
  struct PathElement {
    int feature_index;
    double zero_fraction;
    double one_fraction;

    // note that pweight is included for convenience and is not tied with the other attributes,
    // the pweight of the i'th path element is the permutation weight of paths with i-1 ones in them
    double pweight;

    PathElement() {}
    PathElement(int i, double z, double o, double w) : feature_index(i), zero_fraction(z), one_fraction(o), pweight(w) {}
  };

  /*! \brief Quadrature-TreeSHAP (Gauss-Legendre, arXiv:2605.04497) for O(L*n) SHAP values and O(L*D*n) interactions */
  void TreeSHAPQuadrature(const double* feature_values, double* phi) const;
  void TreeSHAPQuadratureByMap(const std::unordered_map<int, double>& feature_values,
                               std::unordered_map<int, double>* phi) const;
  void TreeSHAPInteractionsQuadrature(const double* feature_values, int num_features, double* interactions) const;

  /*! \brief Polynomial time algorithm for SHAP values (arXiv:1706.06060)*/
  void TreeSHAP(const double *feature_values, double *phi,
                int node, int unique_depth,
                PathElement *parent_unique_path, double parent_zero_fraction,
                double parent_one_fraction, int parent_feature_index) const;

  void TreeSHAPByMap(const std::unordered_map<int, double>& feature_values,
                     std::unordered_map<int, double>* phi,
                     int node, int unique_depth,
                     PathElement *parent_unique_path, double parent_zero_fraction,
                     double parent_one_fraction, int parent_feature_index) const;

  /*! \brief Extend our decision path with a fraction of one and zero extensions for TreeSHAP*/
  static void ExtendPath(PathElement *unique_path, int unique_depth,
                         double zero_fraction, double one_fraction, int feature_index);
  static void ExtendPathFast(PathElement *unique_path, int unique_depth,
                             double zero_fraction, double one_fraction, int feature_index,
                             bool no_zero_cover);

  /*! \brief Undo a previous extension of the decision path for TreeSHAP*/
  static void UnwindPath(PathElement *unique_path, int unique_depth, int path_index);

  /*! determine what the total permutation weight would be if we unwound a previous extension in the decision path*/
  static double UnwoundPathSum(const PathElement *unique_path, int unique_depth, int path_index);

  /*! \brief Tag for subclasses (CUDATree) that grow structure on device and size
   *  the 16 host structure vectors once at final num_leaves_ instead of
   *  allocating max_leaves_ up front and calling shrink_to_fit() on every tree. */
  struct DeferredHostStorageTag {};

  Tree() = default;

  Tree(int max_leaves, bool track_branch_features, bool is_linear,
       int leaf_value_dim, DeferredHostStorageTag, int reserve_leaves = 0);

  /*! \brief Number of max leaves*/
  int max_leaves_ = 0;
  /*! \brief Number of current leaves*/
  int num_leaves_ = 0;
  // following values used for non-leaf node
  /*! \brief A non-leaf node's left child */
  std::vector<int> left_child_;
  /*! \brief A non-leaf node's right child */
  std::vector<int> right_child_;
  /*! \brief A non-leaf node's split feature */
  std::vector<int> split_feature_inner_;
  /*! \brief A non-leaf node's split feature, the original index */
  std::vector<int> split_feature_;
  /*! \brief A non-leaf node's split threshold in bin */
  std::vector<uint32_t> threshold_in_bin_;
  /*! \brief A non-leaf node's split threshold in feature value */
  std::vector<double> threshold_;
  int num_cat_ = 0;
  std::vector<int> cat_boundaries_inner_;
  std::vector<uint32_t> cat_threshold_inner_;
  std::vector<int> cat_boundaries_;
  std::vector<uint32_t> cat_threshold_;
  int num_oblique_ = 0;
  std::vector<int> oblique_boundaries_;
  std::vector<int> oblique_features_;
  std::vector<double> oblique_weights_;
  std::vector<double> oblique_imputes_;
  std::vector<int> oblique_node_idx_;
  /*! \brief Store the information for categorical feature handle and missing value handle. */
  std::vector<int8_t> decision_type_;
  /*! \brief A non-leaf node's split gain */
  std::vector<float> split_gain_;
  // used for leaf node
  /*! \brief The parent of leaf */
  std::vector<int> leaf_parent_;
  /*! \brief Output of leaves */
  std::vector<double> leaf_value_;
  /*! \brief Number of outputs in each leaf. */
  int leaf_value_dim_ = 1;
  /*! \brief Flat [leaf][target] outputs when leaf_value_dim_ > 1. */
  std::vector<double> leaf_values_vec_;
  /*! \brief Flat [internal node][target] outputs, only between SetInternalValuesVec and PostPrune. */
  std::vector<double> internal_values_vec_;
  /*! \brief weight of leaves */
  std::vector<double> leaf_weight_;
  /*! \brief Optional PGBM per-leaf variance estimates (scaled by tree shrinkage^2; empty when disabled). */
  std::vector<double> leaf_var_;
  /*! \brief DataCount of leaves */
  std::vector<int> leaf_count_;
  /*! \brief Output of non-leaf nodes */
  std::vector<double> internal_value_;
  /*! \brief weight of non-leaf nodes */
  std::vector<double> internal_weight_;
  /*! \brief DataCount of non-leaf nodes */
  std::vector<int> internal_count_;
  /*! \brief Depth for leaves */
  std::vector<int> leaf_depth_;
  /*! \brief whether to keep track of ancestor nodes for each leaf (only needed when feature interactions are restricted) */
  bool track_branch_features_ = false;
  /*! \brief Features on leaf's branch, original index */
  std::vector<std::vector<int>> branch_features_;
  void InvalidateShapCache() {
    if (!shap_cache_valid_) {
      return;
    }
    shap_cache_valid_ = false;
    has_zero_cover_ = true;
    expected_value_ = 0.0;
    left_zero_fraction_.clear();
    right_zero_fraction_.clear();
  }

  template <typename Fn>
  static inline void WithShapPathScratch(int max_depth, const Fn& fn) {
    const size_t max_path_len = static_cast<size_t>(max_depth) + 1;
    const size_t needed = max_path_len * (max_path_len + 1) / 2;
    constexpr size_t kStackPathCapacity = 512;
    constexpr size_t kMaxRetainedTlsCapacity = 65536;  // <= 2 MiB per thread
    if (needed <= kStackPathCapacity) {
      PathElement stack_path[kStackPathCapacity];
      fn(stack_path);
    } else if (needed <= kMaxRetainedTlsCapacity) {
      static thread_local std::vector<PathElement> tl_unique_path_data;
      if (tl_unique_path_data.size() < needed) {
        tl_unique_path_data.resize(needed);
      }
      fn(tl_unique_path_data.data());
    } else {
      std::vector<PathElement> unique_path_data(needed);
      fn(unique_path_data.data());
    }
  }

  template <int NQuad, bool HasCat, bool Interactions>
  void TreeSHAPQuadDenseImpl(const double* feature_values, int num_features, double* out) const;

  template <int NQuad, bool HasCat>
  void TreeSHAPQuadByMapImpl(const std::unordered_map<int, double>& feature_values,
                             std::unordered_map<int, double>* phi) const;

  template <bool HasCat>
  void TreeSHAPImpl(const double* feature_values, double* phi,
                    int node, int unique_depth,
                    PathElement* parent_unique_path, double parent_zero_fraction,
                    double parent_one_fraction, int parent_feature_index) const;

  template <bool HasCat>
  void TreeSHAPByMapImpl(const std::unordered_map<int, double>& feature_values,
                         std::unordered_map<int, double>* phi,
                         int node, int unique_depth,
                         PathElement* parent_unique_path, double parent_zero_fraction,
                         double parent_one_fraction, int parent_feature_index) const;

  double shrinkage_ = 1.0;
  int max_depth_ = -1;
  /*! \brief Precomputed TreeSHAP metadata populated by RecomputeMaxDepth() and invalidated on tree mutation */
  bool shap_cache_valid_ = false;
  bool has_zero_cover_ = true;
  double expected_value_ = 0.0;
  std::vector<double> left_zero_fraction_;
  std::vector<double> right_zero_fraction_;
  /*! \brief Tree has linear model at each leaf */
  bool is_linear_ = false;
  /*! \brief coefficients of linear models on leaves */
  std::vector<std::vector<double>> leaf_coeff_;
  /*! \brief constant term (bias) of linear models on leaves */
  std::vector<double> leaf_const_;
  /* \brief features used in leaf linear models; indexing is relative to num_total_features_ */
  std::vector<std::vector<int>> leaf_features_;
  /* \brief features used in leaf linear models; indexing is relative to used_features_ */
  std::vector<std::vector<int>> leaf_features_inner_;
  #ifdef USE_CUDA
  /*! \brief Marks whether this tree is a CUDATree */
  bool is_cuda_tree_ = false;
  #endif  // USE_CUDA
};

inline void Tree::Split(int leaf, int feature, int real_feature,
                        double left_value, double right_value, int left_cnt, int right_cnt,
                        double left_weight, double right_weight, float gain) {
  int new_node_idx = num_leaves_ - 1;
  // update parent info
  int parent = leaf_parent_[leaf];
  if (parent >= 0) {
    // if cur node is left child
    if (left_child_[parent] == ~leaf) {
      left_child_[parent] = new_node_idx;
    } else {
      right_child_[parent] = new_node_idx;
    }
  }
  // add new node
  split_feature_inner_[new_node_idx] = feature;
  split_feature_[new_node_idx] = real_feature;
  split_gain_[new_node_idx] = gain;
  // add two new leaves
  left_child_[new_node_idx] = ~leaf;
  right_child_[new_node_idx] = ~num_leaves_;
  // update new leaves
  leaf_parent_[leaf] = new_node_idx;
  leaf_parent_[num_leaves_] = new_node_idx;
  // save current leaf value to internal node before change
  internal_weight_[new_node_idx] = left_weight + right_weight;
  internal_value_[new_node_idx] = leaf_value_[leaf];
  internal_count_[new_node_idx] = left_cnt + right_cnt;
  leaf_value_[leaf] = std::isnan(left_value) ? 0.0f : left_value;
  leaf_weight_[leaf] = left_weight;
  leaf_count_[leaf] = left_cnt;
  leaf_value_[num_leaves_] = std::isnan(right_value) ? 0.0f : right_value;
  leaf_weight_[num_leaves_] = right_weight;
  leaf_count_[num_leaves_] = right_cnt;
  // update leaf depth
  leaf_depth_[num_leaves_] = leaf_depth_[leaf] + 1;
  leaf_depth_[leaf]++;
  if (track_branch_features_) {
    branch_features_[num_leaves_] = branch_features_[leaf];
    branch_features_[num_leaves_].push_back(split_feature_[new_node_idx]);
    branch_features_[leaf].push_back(split_feature_[new_node_idx]);
  }
  InvalidateShapCache();
}

inline double Tree::Predict(const double* feature_values) const {
  if (is_linear_) {
      int leaf = (num_leaves_ > 1) ? GetLeaf(feature_values) : 0;
      double output = leaf_const_[leaf];
      bool nan_found = false;
      for (size_t i = 0; i < leaf_features_[leaf].size(); ++i) {
        int feat_raw = leaf_features_[leaf][i];
        double feat_val = feature_values[feat_raw];
        // NaN, +-inf, or beyond the float range: the leaf's constant applies, as in training,
        // where the linear features are read from a float copy (1e300 is inf there)
        if (!std::isfinite(static_cast<float>(feat_val))) {
          nan_found = true;
          break;
        } else {
          output += leaf_coeff_[leaf][i] * feat_val;
        }
      }
      if (nan_found) {
        return LeafOutput(leaf);
      } else {
        return output;
      }
  } else {
    if (num_leaves_ > 1) {
      int leaf = GetLeaf(feature_values);
      return LeafOutput(leaf);
    } else {
      return leaf_value_[0];
    }
  }
}

inline double Tree::PredictByMap(const std::unordered_map<int, double>& feature_values) const {
  if (is_linear_) {
    int leaf = (num_leaves_ > 1) ? GetLeafByMap(feature_values) : 0;
    double output = leaf_const_[leaf];
    bool nan_found = false;
    for (size_t i = 0; i < leaf_features_[leaf].size(); ++i) {
      int feat = leaf_features_[leaf][i];
      auto val_it = feature_values.find(feat);
      if (val_it != feature_values.end()) {
        double feat_val = val_it->second;
        if (!std::isfinite(static_cast<float>(feat_val))) {
          nan_found = true;
          break;
        } else {
          output += leaf_coeff_[leaf][i] * feat_val;
        }
      }
    }
    if (nan_found) {
      return LeafOutput(leaf);
    } else {
      return output;
    }
  } else {
    if (num_leaves_ > 1) {
      int leaf = GetLeafByMap(feature_values);
      return LeafOutput(leaf);
    } else {
      return leaf_value_[0];
    }
  }
}

inline const double* Tree::PredictVector(const double* feature_values) const {
  CHECK(!is_linear_);
  const int leaf = num_leaves_ > 1 ? GetLeaf(feature_values) : 0;
  return LeafOutputVector(leaf);
}

inline const double* Tree::PredictVectorByMap(
    const std::unordered_map<int, double>& feature_values) const {
  CHECK(!is_linear_);
  const int leaf = num_leaves_ > 1 ? GetLeafByMap(feature_values) : 0;
  return LeafOutputVector(leaf);
}

inline int Tree::PredictLeafIndex(const double* feature_values) const {
  if (num_leaves_ > 1) {
    int leaf = GetLeaf(feature_values);
    return leaf;
  } else {
    return 0;
  }
}

inline int Tree::PredictLeafIndexByMap(const std::unordered_map<int, double>& feature_values) const {
  if (num_leaves_ > 1) {
    int leaf = GetLeafByMap(feature_values);
    return leaf;
  } else {
    return 0;
  }
}

inline void Tree::PredictContrib(const double* feature_values, int num_features, double* output) {
  if (num_oblique_ > 0) {
    Log::Fatal("Predicting SHAP feature contributions is not implemented for oblique trees.");
  }
  output[num_features] += ExpectedValue();
  if (num_leaves_ > 1) {
    CHECK_GE(max_depth_, 0);
    TreeSHAPQuadrature(feature_values, output);
  }
}

inline void Tree::PredictContribClassic(const double* feature_values, int num_features, double* output) {
  if (num_oblique_ > 0) {
    Log::Fatal("Predicting SHAP feature contributions is not implemented for oblique trees.");
  }
  output[num_features] += ExpectedValue();
  // Run the recursion with stack scratch for typical depths (<=30) or bounded TLS scratch for deep trees
  if (num_leaves_ > 1) {
    CHECK_GE(max_depth_, 0);
    WithShapPathScratch(max_depth_, [&](PathElement* scratch) {
      TreeSHAP(feature_values, output, 0, 0, scratch, 1, 1, -1);
    });
  }
}

inline void Tree::PredictContribByMap(const std::unordered_map<int, double>& feature_values,
                                      int num_features, std::unordered_map<int, double>* output) {
  if (num_oblique_ > 0) {
    Log::Fatal("Predicting SHAP feature contributions is not implemented for oblique trees.");
  }
  (*output)[num_features] += ExpectedValue();
  if (num_leaves_ > 1) {
    CHECK_GE(max_depth_, 0);
    TreeSHAPQuadratureByMap(feature_values, output);
  }
}

inline void Tree::PredictInteractions(const double* feature_values, int num_features, double* output) {
  if (num_oblique_ > 0) {
    Log::Fatal("Predicting SHAP interaction values is not implemented for oblique trees.");
  }
  CHECK_GE(num_features, 0);
  const size_t stride = static_cast<size_t>(num_features) + 1u;
  output[static_cast<size_t>(num_features) * stride + static_cast<size_t>(num_features)] += ExpectedValue();
  if (num_leaves_ > 1) {
    CHECK_GE(max_depth_, 0);
    for (int i = 0; i < num_leaves_ - 1; ++i) {
      CHECK_GE(split_feature_[i], 0);
      CHECK_LT(split_feature_[i], num_features);
    }
    TreeSHAPInteractionsQuadrature(feature_values, num_features, output);
  }
}

inline void Tree::RecomputeLeafDepths(int node, int depth) {
  if (node == 0) leaf_depth_.resize(num_leaves());
  // iterative: one stack frame per level overflowed the stack on deep trees
  std::vector<std::pair<int, int>> stack(1, {node, depth});
  while (!stack.empty()) {
    const std::pair<int, int> cur = stack.back();
    stack.pop_back();
    if (cur.first < 0) {
      leaf_depth_[~cur.first] = cur.second;
    } else {
      stack.emplace_back(right_child_[cur.first], cur.second + 1);
      stack.emplace_back(left_child_[cur.first], cur.second + 1);
    }
  }
}

inline int Tree::GetLeaf(const double* feature_values) const {
  int node = 0;
  if (num_oblique_ > 0) {
    while (node >= 0) {
      if (GetDecisionType(decision_type_[node], kObliqueMask)) {
        node = ObliqueDecision(feature_values, node);
      } else {
        node = Decision(feature_values[split_feature_[node]], node);
      }
    }
  } else if (num_cat_ > 0) {
    while (node >= 0) {
      node = Decision(feature_values[split_feature_[node]], node);
    }
  } else {
    while (node >= 0) {
      node = NumericalDecision(feature_values[split_feature_[node]], node);
    }
  }
  return ~node;
}

inline int Tree::GetLeafByMap(const std::unordered_map<int, double>& feature_values) const {
  int node = 0;
  if (num_oblique_ > 0) {
    while (node >= 0) {
      if (GetDecisionType(decision_type_[node], kObliqueMask)) {
        node = ObliqueDecisionByMap(feature_values, node);
      } else {
        const auto it = feature_values.find(split_feature_[node]);
        node = Decision(it != feature_values.end() ? it->second : 0.0, node);
      }
    }
  } else if (num_cat_ > 0) {
    while (node >= 0) {
      const auto it = feature_values.find(split_feature_[node]);
      node = Decision(it != feature_values.end() ? it->second : 0.0, node);
    }
  } else {
    while (node >= 0) {
      const auto it = feature_values.find(split_feature_[node]);
      node = NumericalDecision(it != feature_values.end() ? it->second : 0.0, node);
    }
  }
  return ~node;
}

}  // namespace Falcata

#endif   // FALCATA_INCLUDE_FALCATA_TREE_H_
