/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_RANGER_FOREST_H_
#define FALCATA_INCLUDE_FALCATA_RANGER_FOREST_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace Falcata {

// Task modes matching ranger's forest types.
constexpr int32_t kRangerTaskRegression = 0;
constexpr int32_t kRangerTaskClassification = 1;
constexpr int32_t kRangerTaskProbability = 2;

// Split rules matching ranger's splitrule options.
constexpr int32_t kRangerSplitVariance = 0;
constexpr int32_t kRangerSplitGini = 1;
constexpr int32_t kRangerSplitExtraTrees = 2;
constexpr int32_t kRangerSplitHellinger = 3;
constexpr int32_t kRangerSplitMaxstat = 4;
constexpr int32_t kRangerSplitBeta = 5;
constexpr int32_t kRangerSplitPoisson = 6;
// Extra-Trees as published (Geurts, Ernst & Wehenkel 2006) and as scikit-learn implements them: one threshold per
// candidate, uniform between the smallest and largest value of the feature in the node, features redrawn while every
// candidate is constant in the node, no gain threshold and no depth cap. ``extratrees`` (code 2) is ranger's rule,
// which draws among the occupied bins of the node instead.
constexpr int32_t kRangerSplitGeurts = 7;

// Importance modes matching ranger's importance options.
constexpr int32_t kRangerImpNone = 0;
constexpr int32_t kRangerImpImpurity = 1;
constexpr int32_t kRangerImpImpurityCorrected = 2;  // AIR (Nembrini et al. 2018)
constexpr int32_t kRangerImpPermutation = 3;

// Unordered categorical factor handling.
constexpr int32_t kRangerFactorIgnore = 0;
constexpr int32_t kRangerFactorOrder = 1;

// Standard error estimation modes.
constexpr int32_t kRangerSENone = 0;
constexpr int32_t kRangerSEJack = 1;
constexpr int32_t kRangerSEInfJack = 2;

// Device modes.
constexpr int32_t kRangerDeviceAuto = 0;
constexpr int32_t kRangerDeviceCPU = 1;
constexpr int32_t kRangerDeviceCUDA = 2;
constexpr int32_t kRangerDeviceMetal = 3;

constexpr uint8_t kRangerMissingBin = 255u;

struct RangerParams {
  int32_t task_type = kRangerTaskRegression;
  int32_t split_rule = kRangerSplitVariance;
  int32_t num_trees = 500;
  int32_t mtry = 0;  // 0 => floor(sqrt(p))
  int32_t min_node_size = 5;
  int32_t max_depth = 0;  // 0 => unlimited (capped at 32 with ranger's rules)
  int32_t max_bin = 254;
  int32_t replace = 1;
  double sample_fraction = 1.0;  // scalar default when per_class_sample_fraction empty
  int32_t num_random_splits = 1;
  double alpha = 0.5;     // maxstat p-value cutoff
  double minprop = 0.1;   // maxstat min split proportion
  int32_t importance_mode = kRangerImpNone;
  int32_t scale_permutation_importance = 0;
  int32_t local_importance = 0;
  int32_t quantreg = 0;
  int32_t keep_inbag = 0;
  int32_t holdout = 0;
  int32_t respect_unordered_factors = kRangerFactorIgnore;
  uint32_t seed = 42u;
  int32_t num_threads = 0;
  int32_t device_type = kRangerDeviceAuto;
  int32_t gpu_device_id = 0;
  // 1: scikit-learn's rules. Draw more features while all drawn ones are constant in the node, accept splits without a
  // gain (variance, gini, extratrees, hellinger), compare min_node_size with the distinct rows of the node, do not cap
  // the depth, put a threshold halfway to the next bin with rows of the node, send a missing value to the child with
  // more rows if the node had none in training, leave rows of classes with weight 0 out, round a fraction of the rows
  // down, and average the normalized importances of the trees. kRangerSplitGeurts always does.
  int32_t sklearn_rules = 0;
  // kRangerSplitGeurts, or any rule with sklearn_rules:
  int32_t min_bucket = 1;            // smallest number of training rows in a child
  int32_t num_draws = 0;             // rows drawn per tree with replacement; 0: sample_fraction of the drawable rows
  double min_weight_fraction = 0.0;  // smallest share of the tree's total weight in a child
};

struct RangerFitInput {
  const float* x = nullptr;          // [n_rows, n_features] row-major float32
  const float* y = nullptr;          // [n_rows] regression targets or class labels 0..C-1
  int32_t n_rows = 0;
  int32_t n_features = 0;
  int32_t num_classes = 1;           // 1 for regression, >= 2 for classification/probability
  const float* case_weights = nullptr;          // optional [n_rows]: probabilities of being drawn into a tree
  const double* class_weights = nullptr;        // optional [num_classes]
  const double* per_class_sample_frac = nullptr;  // optional [num_classes]
  const double* split_select_weights = nullptr;   // optional [n_features] or [num_trees * n_features]
  int32_t split_select_weights_per_tree = 0;      // 1 if [num_trees, n_features]
  const int32_t* always_split_vars = nullptr;     // optional [n_always_split]
  int32_t n_always_split = 0;
  const uint8_t* is_categorical = nullptr;        // optional [n_features] (1 = unordered factor)
  const double* sample_weights = nullptr;        // optional [n_rows]: weights in the split score and the leaf values
                                                // (kRangerSplitGeurts only)
};

// One compact decision tree in ranger's node-array representation.
struct RangerTree {
  // Node arrays of length n_nodes:
  //   left_child[nid] < 0 => terminal leaf (prediction stored at leaf_pred_offset[nid]).
  std::vector<int32_t> left_child;
  std::vector<int32_t> right_child;
  std::vector<int32_t> split_feature;     // -1 for terminal leaf
  std::vector<double> split_threshold;    // numerical upper bound or cat bitmask start
  std::vector<uint8_t> split_bin;         // binned split threshold (or ordered rank cutoff)
  std::vector<uint8_t> default_left;      // 1 => NaN goes left
  std::vector<uint8_t> is_cat_split;      // 1 => categorical bitset split
  std::vector<int32_t> cat_mask_offset;   // offset into cat_bitsets (4 x uint64_t = 256 bins)
  std::vector<uint64_t> cat_bitsets;      // 4 uint64_t words per categorical split node
  std::vector<int32_t> leaf_count;        // total inbag weight/count in node

  // Leaf predictions:
  //   Regression: 1 double per node (only meaningful at terminal nodes).
  //   Classification/Probability: num_classes doubles per node (normalized class probabilities).
  std::vector<double> node_values;

  // Quantile regression forest leaf observation store (only populated when quantreg == 1):
  //   For terminal node nid, leaf_y_offsets[nid]..leaf_y_offsets[nid+1] indexes leaf_y_vals & leaf_y_weights.
  std::vector<int32_t> leaf_y_offsets;
  std::vector<float> leaf_y_vals;
  std::vector<float> leaf_y_weights;
};

struct RangerPredictCache;
struct RangerCUDAPredictCache;

// Copy-resetting, thread-safe lazy cache slot for compiled CPU prediction trees.
// Copying a RangerForestModel resets the slot so mutating a copied model never observes stale compiled nodes.
struct RangerPredictCacheSlot {
  mutable std::mutex mu;
  mutable std::atomic<const RangerPredictCache*> fast_ptr{nullptr};
  mutable std::shared_ptr<const RangerPredictCache> owner;

  RangerPredictCacheSlot() = default;
  ~RangerPredictCacheSlot();
  RangerPredictCacheSlot(const RangerPredictCacheSlot&) {}
  RangerPredictCacheSlot& operator=(const RangerPredictCacheSlot&) {
    fast_ptr.store(nullptr, std::memory_order_release);
    owner.reset();
    return *this;
  }
  RangerPredictCacheSlot(RangerPredictCacheSlot&& other) noexcept
      : owner(std::move(other.owner)) {
    fast_ptr.store(owner.get(), std::memory_order_release);
    other.fast_ptr.store(nullptr, std::memory_order_release);
  }
  RangerPredictCacheSlot& operator=(RangerPredictCacheSlot&& other) noexcept {
    if (this != &other) {
      owner = std::move(other.owner);
      fast_ptr.store(owner.get(), std::memory_order_release);
      other.fast_ptr.store(nullptr, std::memory_order_release);
    }
    return *this;
  }
};

// Copy-resetting, thread-safe lazy cache slot for compiled CUDA prediction trees.
struct RangerCUDAPredictCacheSlot {
  mutable std::mutex mu;
  mutable std::shared_ptr<const RangerCUDAPredictCache> owner;

  RangerCUDAPredictCacheSlot() = default;
  ~RangerCUDAPredictCacheSlot();
  RangerCUDAPredictCacheSlot(const RangerCUDAPredictCacheSlot&) {}
  RangerCUDAPredictCacheSlot& operator=(const RangerCUDAPredictCacheSlot&) {
    std::lock_guard<std::mutex> lock(mu);
    owner.reset();
    return *this;
  }
  RangerCUDAPredictCacheSlot(RangerCUDAPredictCacheSlot&& other) noexcept
      : owner(std::move(other.owner)) {}
  RangerCUDAPredictCacheSlot& operator=(RangerCUDAPredictCacheSlot&& other) noexcept {
    if (this != &other) {
      std::lock_guard<std::mutex> lock(mu);
      owner = std::move(other.owner);
    }
    return *this;
  }
};

struct RangerForestModel {
  RangerParams params;
  int32_t n_rows = 0;
  int32_t n_features = 0;
  int32_t num_classes = 1;
  bool used_cuda = false;

  // Per-feature binning metadata (for fast binned prediction & cat mapping).
  std::vector<int32_t> num_bins;
  std::vector<int32_t> bin_offsets;
  std::vector<double> bin_bounds;         // numerical upper bounds or integer category values
  std::vector<uint8_t> is_categorical;

  // Fitted trees.
  std::vector<RangerTree> trees;

  // Feature importances of length n_features (unnormalized raw + normalized).
  std::vector<double> importance_raw;
  std::vector<double> importance_normalized;

  // Optional local permutation importance [n_rows * n_features] (row-major).
  std::vector<double> local_importance;

  // Out-of-bag predictions:
  //   Regression: [n_rows]
  //   Classification/Probability: [n_rows * num_classes] (probabilities)
  std::vector<double> oob_predictions;
  double oob_error = 0.0;

  // Optional inbag counts [n_rows * num_trees] (row-major [i * num_trees + t]) when keep_inbag or SE needed.
  std::vector<uint16_t> inbag_counts;

  // Predict point/probability predictions.
  //   Regression: out_preds has length n_test.
  //   Classification/Probability: out_preds has length n_test * num_classes (class probabilities).
  //   Optional out_se (length n_test * out_dim) when se_mode != kRangerSENone (requires inbag_counts).
  void Predict(const float* x, int32_t n_test, int32_t se_mode, int32_t num_threads,
               double* out_preds, double* out_se) const;

  // Predict terminal node IDs [n_test * num_trees] (row-major).
  void PredictTerminalNodes(const float* x, int32_t n_test, int32_t num_threads,
                            int32_t* out_nodes) const;

  // Predict quantiles [n_test * n_quantiles] (row-major) when quantreg == 1.
  void PredictQuantiles(const float* x, int32_t n_test,
                        const double* quantiles, int32_t n_quantiles,
                        int32_t num_threads, double* out_quantiles) const;

  // Releases the lazily compiled compact CPU prediction cache.
  // Call this after mutating trees or binning metadata in place on an already-used model
  // (copying a RangerForestModel resets the cache automatically).
  void InvalidatePredictCache() const;

  // Lazily compiled compact traversal layouts for fast CPU and CUDA prediction, apply, quantiles, and OOB.
  RangerPredictCacheSlot predict_cache_;
  RangerCUDAPredictCacheSlot cuda_predict_cache_;
};

// Entrypoints (CPU baseline + optimized CUDA backend).
std::unique_ptr<RangerForestModel> FitRangerForestCPU(const RangerFitInput& input,
                                                      const RangerParams& params);

#ifdef USE_CUDA
std::unique_ptr<RangerForestModel> FitRangerForestCUDA(const RangerFitInput& input,
                                                       const RangerParams& params);
#endif

#ifdef USE_METAL
std::unique_ptr<RangerForestModel> FitRangerForestMetal(const RangerFitInput& input,
                                                        const RangerParams& params);
#endif

std::unique_ptr<RangerForestModel> FitRangerForest(const RangerFitInput& input,
                                                   const RangerParams& params);

// Binary serialization ("FLRF" v1). Deserialize checks every index a prediction follows, so a corrupted buffer is
// refused instead of read out of bounds.
void SerializeRangerForest(const RangerForestModel& model, std::string* out_bytes);
size_t ComputeRangerForestSerializedBytes(const RangerForestModel& model);
void DeserializeRangerForest(const char* buffer, size_t buffer_len, std::unique_ptr<RangerForestModel>* out_model);

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_RANGER_FOREST_H_
