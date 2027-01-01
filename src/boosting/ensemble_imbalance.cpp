/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "ensemble_imbalance.hpp"

#include <Falcata/bin.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <Falcata/utils/row_mult.hpp>

namespace Falcata {

ImbalanceProfile ComputeImbalanceProfile(const float* labels, const float* weights, int64_t num_data,
                                         double threshold) {
  if (!(threshold > 0.0 && threshold <= 0.5)) {
    Log::Fatal("Imbalance threshold must lie in (0, 0.5], got %g", threshold);
  }
  if (weights != nullptr) {
    for (int64_t i = 0; i < num_data; ++i) {
      const double w = static_cast<double>(weights[i]);
      if (!std::isfinite(w) || w < 0.0) {
        Log::Fatal("ComputeImbalanceProfile: weights[%" PRId64 "] must be finite and >= 0, got %g", i, w);
      }
    }
  }
  double w_pos = 0.0;
  double w_neg = 0.0;
  #pragma omp parallel for num_threads(num_data >= 16384 ? OMP_NUM_THREADS() : 1) schedule(static) reduction(+:w_pos, w_neg)
  for (int64_t i = 0; i < num_data; ++i) {
    const double w = weights != nullptr ? static_cast<double>(weights[i]) : 1.0;
    if (labels[i] > 0.5f) {
      w_pos += w;
    } else {
      w_neg += w;
    }
  }
  ImbalanceProfile p;
  const double w_all = w_pos + w_neg;
  if (w_all <= 0.0) {
    return p;
  }
  // Divide the smaller class's weight directly (not 1 - rate) so flipping the labels gives the same rate.
  p.minority_label = w_pos <= w_neg ? 1 : 0;
  p.minority_rate = std::min(w_pos, w_neg) / w_all;
  p.auto_ratio = AutoBalanceRatio(p.minority_rate);
  p.apply = p.minority_rate > 0.0 && p.minority_rate < threshold;
  return p;
}

namespace {

// One parameter value: rendered verbatim into JSON (numbers, true/false) or quoted (strings).
struct Param {
  const char* key;
  std::string value;
  bool quoted;
};

Param Num(const char* k, double v) {
  std::ostringstream os;
  os.precision(17);
  os << v;
  return {k, os.str(), false};
}
Param Int(const char* k, int v) { return {k, std::to_string(v), false}; }
Param Bool(const char* k, bool v) { return {k, v ? "true" : "false", false}; }
Param Str(const char* k, const char* v) { return {k, v, true}; }

struct Family {
  const char* name;
  std::vector<Param> params;
  RowMultPolicy row_policy;
  double row_param;  // <= 0: auto
  bool tomek;
  bool oblique;
  int num_boost_round;        // -1: ensemble default
  int early_stopping_rounds;  // -1: ensemble default
  const char* target_transform = "";
  bool sparse_pruned = false;
  bool mask_interactions = false;
};

std::vector<Param> Concat(std::vector<Param> a, const std::vector<Param>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

std::vector<Param> GbdtBalanced() {
  return {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.05),
          Num("feature_fraction", 0.75), Int("min_data_in_leaf", 20), Num("lambda_l2", 1.0)};
}

std::vector<Param> RandomForest(bool is_binary, double smoothing = 2.0) {
  // max_depth=10 with num_leaves=1024 satisfies 2^max_depth <= num_leaves + 1, enabling
  // batched level-wise GPU growth (5-10x faster than unbounded-depth leaf-by-leaf splits).
  std::vector<Param> p = {Str("boosting", "rf"), Int("max_depth", 10), Int("num_leaves", 1024),
                          Num("bagging_fraction", 0.75), Int("bagging_freq", 1), Num("feature_fraction", 0.7),
                          Num("feature_fraction_bynode", 0.5), Int("min_data_in_leaf", 5), Num("lambda_l2", 0.1)};
  if (is_binary) {
    p.push_back(Bool("rf_breiman_leaves", true));
    p.push_back(Num("rf_leaf_smoothing", smoothing));
  }
  return p;
}

std::vector<Param> ErtDeep(bool is_binary) {
  std::vector<Param> p = {Str("boosting", "rf"), Bool("extra_trees", true), Int("max_depth", 10),
                          Int("num_leaves", 1024), Num("bagging_fraction", 0.85), Int("bagging_freq", 1),
                          Num("feature_fraction", 0.8), Num("feature_fraction_bynode", 0.6),
                          Int("min_data_in_leaf", 3), Num("lambda_l2", 0.1)};
  if (is_binary) {
    p.push_back(Bool("rf_breiman_leaves", true));
    p.push_back(Num("rf_leaf_smoothing", 2.0));
  }
  return p;
}

inline bool IsMaxPreset(const std::string& preset) {
  return preset == "max" || preset == "tabarena";
}

inline bool IsValidPreset(const std::string& preset) {
  return preset == "fast" || preset == "standard" || preset == "automl" || IsMaxPreset(preset);
}

std::vector<Family> StandardFamilies(const std::string& task, const std::string& preset,
                                     bool has_categoricals, bool include_oblique,
                                     double na_rate = 0.0) {
  if (task != "binary" && task != "regression" && task != "multiclass") {
    Log::Fatal("Unknown diverse ensemble task '%s' (expected binary, regression or multiclass)", task.c_str());
  }
  const bool is_max = IsMaxPreset(preset);
  const bool automl = (preset == "automl") || is_max;
  const bool standard = (preset == "standard") || automl;
  if (!IsValidPreset(preset)) {
    Log::Fatal("Unknown diverse ensemble preset '%s' (expected fast, standard, automl, max or tabarena)",
               preset.c_str());
  }
  const bool is_binary = (task == "binary");
  const bool is_multiclass = (task == "multiclass");
  const auto all = RowMultPolicy::kAll;

  if (is_multiclass) {
    std::vector<Family> f = {
        {"gbdt_shallow",
         {Str("boosting", "gbdt"), Int("max_depth", 4), Int("num_leaves", 15), Num("learning_rate", 0.08),
          Num("feature_fraction", 0.8), Int("min_data_in_leaf", 20), Num("lambda_l2", 1.0)},
         all, 1.0, false, false, -1, -1},
        {"gbdt_balanced", GbdtBalanced(), all, 1.0, false, false, -1, -1},
        {"gbdt_deep",
         {Str("boosting", "gbdt"), Int("max_depth", 10), Int("num_leaves", 255), Num("learning_rate", 0.03),
          Num("feature_fraction", 0.65), Int("min_data_in_leaf", 30), Num("lambda_l2", 5.0)},
         all, 1.0, false, false, -1, -1},
        {"et_gbdt_med",
         {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 7), Int("num_leaves", 63),
          Num("learning_rate", 0.05), Num("feature_fraction", 0.8), Num("feature_fraction_bynode", 0.7),
          Int("min_data_in_leaf", 15), Num("lambda_l2", 1.0)},
         all, 1.0, false, false, -1, -1},
        {"gbdt_path_smooth_pruned",
         {Str("boosting", "gbdt"), Int("max_depth", 8), Int("num_leaves", 127), Num("learning_rate", 0.04),
          Num("feature_fraction", 0.7), Num("feature_fraction_bynode", 0.7), Num("path_smooth", 10.0),
          Num("post_prune_gamma", 0.5), Int("min_data_in_leaf", 15), Num("lambda_l2", 2.0)},
         all, 1.0, false, false, -1, -1},
        {"gbdt_smooth_d5",
         {Str("boosting", "gbdt"), Int("max_depth", 5), Int("num_leaves", 31), Num("learning_rate", 0.03),
          Num("feature_fraction", 0.7), Num("bagging_fraction", 0.8), Int("bagging_freq", 1),
          Num("path_smooth", 15.0), Int("min_data_in_leaf", 20), Num("lambda_l2", 5.0)},
         all, 1.0, false, false, -1, -1},
        {"et_gbdt_deep",
         {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 10), Int("num_leaves", 255),
          Num("learning_rate", 0.04), Num("feature_fraction", 0.75), Num("feature_fraction_bynode", 0.6),
          Int("min_data_in_leaf", 10), Num("lambda_l2", 2.0)},
         all, 1.0, false, false, -1, -1},
    };
    if (!standard && has_categoricals) {
      f.push_back({"gbdt_cat_rand",
                   {Str("boosting", "gbdt"), Int("cat_random_search", 16), Int("max_depth", 7), Int("num_leaves", 63),
                    Num("learning_rate", 0.05), Num("feature_fraction", 0.75), Int("min_data_in_leaf", 20),
                    Num("lambda_l2", 2.0)},
                   all, 1.0, false, false, -1, -1});
    }
    if (standard) {
      f.push_back({"oblivious_d6",
                   {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 6), Int("num_leaves", 64),
                    Num("learning_rate", 0.08), Num("feature_fraction", 0.75), Int("min_data_in_leaf", 20),
                    Num("lambda_l2", 5.0)},
                   all, 1.0, false, false, 180, -1});
      f.push_back({"gbdt_stumps_d3",
                   {Str("boosting", "gbdt"), Int("max_depth", 3), Int("num_leaves", 7), Num("learning_rate", 0.1),
                    Num("feature_fraction", 0.85), Int("min_data_in_leaf", 20), Num("lambda_l2", 0.5)},
                   all, 1.0, false, false, -1, -1});
      f.push_back({"gbdt_heavy_reg",
                   {Str("boosting", "gbdt"), Int("max_depth", 7), Int("num_leaves", 63), Num("learning_rate", 0.03),
                    Num("feature_fraction", 0.6), Num("bagging_fraction", 0.8), Int("bagging_freq", 1),
                    Num("lambda_l1", 1.0), Num("lambda_l2", 10.0), Int("min_data_in_leaf", 40)},
                   all, 1.0, false, false, -1, -1});
      f.push_back({"gbdt_lr02_leaves127",
                   {Str("boosting", "gbdt"), Int("max_depth", 8), Int("num_leaves", 127), Num("learning_rate", 0.02),
                    Num("feature_fraction", 0.7), Num("bagging_fraction", 0.85), Int("bagging_freq", 1),
                    Int("min_data_in_leaf", 20), Num("lambda_l2", 3.0)},
                   all, 1.0, false, false, -1, -1});
      if (has_categoricals) {
        f.push_back({"gbdt_cat_rand",
                     {Str("boosting", "gbdt"), Int("cat_random_search", 16), Int("max_depth", 7), Int("num_leaves", 63),
                      Num("learning_rate", 0.05), Num("feature_fraction", 0.75), Int("min_data_in_leaf", 20),
                      Num("lambda_l2", 2.0)},
                     all, 1.0, false, false, -1, -1});
        f.push_back({"gbdt_cat_smooth_hi",
                     {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.03),
                      Num("feature_fraction", 0.7), Num("cat_smooth", 50.0), Num("cat_l2", 30.0),
                      Int("max_cat_to_onehot", 16), Int("min_data_in_leaf", 20), Num("lambda_l2", 5.0)},
                     all, 1.0, false, false, -1, -1});
      }
    }
    if (automl) {
      f.push_back({"oblivious_d8",
                   {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 8),
                    Int("num_leaves", 256), Num("learning_rate", 0.05), Num("feature_fraction", 0.65),
                    Int("min_data_in_leaf", 25), Num("lambda_l2", 8.0)},
                   all, 1.0, false, false, 200, -1});
      f.push_back({"gbdt_wide_leaves255",
                   {Str("boosting", "gbdt"), Int("max_depth", 11), Int("num_leaves", 255), Num("learning_rate", 0.025),
                    Num("feature_fraction", 0.55), Num("feature_fraction_bynode", 0.7), Int("min_data_in_leaf", 25),
                    Num("lambda_l2", 8.0)},
                   all, 1.0, false, false, -1, -1});
      f.push_back({"et_gbdt_shallow",
                   {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 5), Int("num_leaves", 31),
                    Num("learning_rate", 0.07), Num("feature_fraction", 0.85), Int("min_data_in_leaf", 15),
                    Num("lambda_l2", 0.5)},
                   all, 1.0, false, false, -1, -1});
      f.push_back({"et_gbdt_bagged",
                   {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 8), Int("num_leaves", 127),
                    Num("learning_rate", 0.035), Num("bagging_fraction", 0.75), Int("bagging_freq", 1),
                    Num("feature_fraction", 0.7), Num("path_smooth", 5.0), Int("min_data_in_leaf", 10),
                    Num("lambda_l2", 2.0)},
                   all, 1.0, false, false, -1, -1});
      if (has_categoricals) {
        f.push_back({"et_gbdt_cat_rand",
                     {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("cat_random_search", 24),
                      Int("max_depth", 8), Int("num_leaves", 127), Num("learning_rate", 0.04),
                      Num("feature_fraction", 0.75), Int("min_data_in_leaf", 15), Num("lambda_l2", 3.0)},
                     all, 1.0, false, false, -1, -1});
      }
    }
    if (is_max) {
      f.push_back({"gbdt_lr015_l2_15_d6",
                   {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.015),
                    Num("feature_fraction", 0.6), Num("bagging_fraction", 0.8), Int("bagging_freq", 1),
                    Int("min_data_in_leaf", 15), Num("lambda_l2", 15.0)},
                   all, 1.0, false, false, -1, -1});
      f.push_back({"gbdt_colsample_low",
                   {Str("boosting", "gbdt"), Int("max_depth", 7), Int("num_leaves", 63), Num("learning_rate", 0.03),
                    Num("feature_fraction", 0.4), Num("feature_fraction_bynode", 0.65), Num("bagging_fraction", 0.8),
                    Int("bagging_freq", 1), Num("lambda_l1", 1.0), Num("lambda_l2", 8.0), Int("min_data_in_leaf", 20)},
                   all, 1.0, false, false, -1, -1});
      f.push_back({"oblivious_d7_lr025",
                   {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 7),
                    Int("num_leaves", 128), Num("learning_rate", 0.03), Num("feature_fraction", 0.7),
                    Int("min_data_in_leaf", 15), Num("lambda_l2", 4.0)},
                   all, 1.0, false, false, 300, -1});
      f.push_back({"et_gbdt_lr02_d7",
                   {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 7), Int("num_leaves", 63),
                    Num("learning_rate", 0.025), Num("feature_fraction", 0.65), Num("feature_fraction_bynode", 0.7),
                    Num("bagging_fraction", 0.85), Int("bagging_freq", 1), Int("min_data_in_leaf", 10),
                    Num("lambda_l2", 3.0)},
                   all, 1.0, false, false, -1, -1});
      f.push_back({"gbdt_l1_sparse_d5",
                   {Str("boosting", "gbdt"), Int("max_depth", 5), Int("num_leaves", 31), Num("learning_rate", 0.03),
                    Num("feature_fraction", 0.5), Num("lambda_l1", 3.0), Num("lambda_l2", 5.0),
                    Int("min_data_in_leaf", 15)},
                   all, 1.0, false, false, -1, -1});
      if (has_categoricals) {
        f.push_back({"oblivious_cat_smooth",
                     {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 6),
                      Int("num_leaves", 64), Num("learning_rate", 0.03), Num("feature_fraction", 0.7),
                      Num("cat_smooth", 40.0), Num("cat_l2", 20.0), Int("max_cat_to_onehot", 16),
                      Int("min_data_in_leaf", 15), Num("lambda_l2", 8.0)},
                     all, 1.0, false, false, 300, -1});
      }
    }
    if (include_oblique) {
      f.push_back({"oblique_gbdt",
                   {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.05),
                    Num("feature_fraction", 0.65), Int("min_data_in_leaf", 20), Num("lambda_l2", 2.0)},
                   all, 1.0, false, true, -1, -1});
      if (standard) {
        f.push_back({"oblique_et_gbdt",
                     {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 8), Int("num_leaves", 127),
                      Num("learning_rate", 0.04), Num("feature_fraction", 0.7), Int("min_data_in_leaf", 15),
                      Num("lambda_l2", 2.0)},
                     all, 1.0, false, true, -1, -1});
      }
      if (automl) {
        f.push_back({"oblique_gbdt_deep",
                     {Str("boosting", "gbdt"), Int("max_depth", 9), Int("num_leaves", 255), Num("learning_rate", 0.03),
                      Num("feature_fraction", 0.55), Int("min_data_in_leaf", 25), Num("lambda_l2", 5.0)},
                     all, 1.0, false, true, -1, -1});
      }
      if (is_max) {
        f.push_back({"oblique_gbdt_lr02",
                     {Str("boosting", "gbdt"), Int("max_depth", 7), Int("num_leaves", 63), Num("learning_rate", 0.025),
                      Num("feature_fraction", 0.6), Num("bagging_fraction", 0.85), Int("bagging_freq", 1),
                      Int("min_data_in_leaf", 12), Num("lambda_l2", 4.0)},
                     all, 1.0, false, true, -1, -1});
      }
    }
    return f;
  }
  std::vector<Family> f = {
      {"gbdt_shallow",
       {Str("boosting", "gbdt"), Int("max_depth", 4), Int("num_leaves", 15), Num("learning_rate", 0.08),
        Num("feature_fraction", 0.8), Int("min_data_in_leaf", 20), Num("lambda_l2", 1.0)},
       all, 1.0, false, false, -1, -1},
      {"gbdt_balanced", GbdtBalanced(), all, 1.0, false, false, -1, -1},
      {"gbdt_deep",
       {Str("boosting", "gbdt"), Int("max_depth", 10), Int("num_leaves", 255), Num("learning_rate", 0.03),
        Num("feature_fraction", 0.65), Int("min_data_in_leaf", 30), Num("lambda_l2", 5.0)},
       all, 1.0, false, false, -1, -1},
      {"et_gbdt_med",
       {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 7), Int("num_leaves", 63),
        Num("learning_rate", 0.05), Num("feature_fraction", 0.8), Num("feature_fraction_bynode", 0.7),
        Int("min_data_in_leaf", 15), Num("lambda_l2", 1.0)},
       all, 1.0, false, false, -1, -1},
  };
  if (!standard) {
    // Fast preset stays 100% Phase-1 parallel (no DART/RF/oblivious drain) while adding high-Elo pure-tree
    // families (gbdt_path_smooth_pruned, gbdt_heavy_reg, ert_deep, gbdt_cat_rand, lean gbdt_fine_fast for
    // regression, and gbdt_smooth_d5 / gbdt_stumps_d3 for binary).
    f.push_back({"gbdt_path_smooth_pruned",
                 {Str("boosting", "gbdt"), Int("max_depth", 8), Int("num_leaves", 127), Num("learning_rate", 0.04),
                  Num("feature_fraction", 0.7), Num("feature_fraction_bynode", 0.7), Num("path_smooth", 10.0),
                  Num("post_prune_gamma", 0.5), Int("min_data_in_leaf", 15), Num("lambda_l2", 2.0)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"gbdt_heavy_reg",
                 {Str("boosting", "gbdt"), Int("max_depth", 7), Int("num_leaves", 63), Num("learning_rate", 0.03),
                  Num("feature_fraction", 0.6), Num("bagging_fraction", 0.8), Int("bagging_freq", 1),
                  Num("lambda_l1", 1.0), Num("lambda_l2", 10.0), Int("min_data_in_leaf", 40)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"ert_deep", ErtDeep(is_binary), all, 1.0, false, false, 200, 0});
    if (has_categoricals) {
      f.push_back({"gbdt_cat_rand",
                   {Str("boosting", "gbdt"), Int("cat_random_search", 16), Int("max_depth", 7), Int("num_leaves", 63),
                    Num("learning_rate", 0.05), Num("feature_fraction", 0.75), Int("min_data_in_leaf", 20),
                    Num("lambda_l2", 2.0)},
                   all, 1.0, false, false, -1, -1});
    }
    if (is_binary) {
      f.push_back({"gbdt_smooth_d5",
                   {Str("boosting", "gbdt"), Int("max_depth", 5), Int("num_leaves", 31), Num("learning_rate", 0.03),
                    Num("feature_fraction", 0.7), Num("bagging_fraction", 0.8), Int("bagging_freq", 1),
                    Num("path_smooth", 20.0), Int("min_data_in_leaf", 20), Num("lambda_l2", 5.0)},
                   all, 1.0, false, false, -1, -1});
      f.push_back({"gbdt_stumps_d3",
                   {Str("boosting", "gbdt"), Int("max_depth", 3), Int("num_leaves", 7), Num("learning_rate", 0.1),
                    Num("feature_fraction", 0.85), Int("min_data_in_leaf", 20), Num("lambda_l2", 0.5)},
                   all, 1.0, false, false, -1, -1});
    }
    if (task == "regression") {
      f.push_back({"gbdt_fine_fast",
                   {Str("boosting", "gbdt"), Int("max_depth", 10), Int("num_leaves", 127), Num("learning_rate", 0.04),
                    Num("feature_fraction", 0.75), Int("min_data_in_leaf", 5), Num("min_sum_hessian_in_leaf", 1e-4),
                    Num("lambda_l2", 2.0)},
                   all, 1.0, false, false, -1, -1});
    }
  } else {
    // Preserve exact family ordering (and therefore per-family RNG seeds) for standard/automl/max/tabarena.
    f.push_back({"dart_med",
                 {Str("boosting", "dart"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.1),
                  Num("drop_rate", 0.1), Num("feature_fraction", 0.75), Int("min_data_in_leaf", 20),
                  Num("lambda_l2", 1.0)},
                 all, 1.0, false, false, 250, 0});
    f.push_back({"rf_deep", RandomForest(is_binary), all, 1.0, false, false, 250, 0});
    f.push_back({"ert_deep", ErtDeep(is_binary), all, 1.0, false, false, 300, 0});
    f.push_back({"oblivious_d6",
                 {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 6), Int("num_leaves", 64),
                  Num("learning_rate", 0.06), Num("feature_fraction", 0.75), Int("min_data_in_leaf", 20),
                  Num("lambda_l2", 5.0)},
                 all, 1.0, false, false, 300, -1});
    f.push_back({"gbdt_path_smooth_pruned",
                 {Str("boosting", "gbdt"), Int("max_depth", 8), Int("num_leaves", 127), Num("learning_rate", 0.04),
                  Num("feature_fraction", 0.7), Num("feature_fraction_bynode", 0.7), Num("path_smooth", 10.0),
                  Num("post_prune_gamma", 0.5), Int("min_data_in_leaf", 15), Num("lambda_l2", 2.0)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"gbdt_smooth_d5",
                 {Str("boosting", "gbdt"), Int("max_depth", 5), Int("num_leaves", 31), Num("learning_rate", 0.03),
                  Num("feature_fraction", 0.7), Num("bagging_fraction", 0.8), Int("bagging_freq", 1),
                  Num("path_smooth", 20.0), Int("min_data_in_leaf", 20), Num("lambda_l2", 5.0)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"gbdt_stumps_d3",
                 {Str("boosting", "gbdt"), Int("max_depth", 3), Int("num_leaves", 7), Num("learning_rate", 0.1),
                  Num("feature_fraction", 0.85), Int("min_data_in_leaf", 20), Num("lambda_l2", 0.5)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"gbdt_heavy_reg",
                 {Str("boosting", "gbdt"), Int("max_depth", 7), Int("num_leaves", 63), Num("learning_rate", 0.03),
                  Num("feature_fraction", 0.6), Num("bagging_fraction", 0.8), Int("bagging_freq", 1),
                  Num("lambda_l1", 1.0), Num("lambda_l2", 10.0), Int("min_data_in_leaf", 40)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"et_gbdt_deep",
                 {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 10), Int("num_leaves", 255),
                  Num("learning_rate", 0.04), Num("feature_fraction", 0.75), Num("feature_fraction_bynode", 0.6),
                  Int("min_data_in_leaf", 10), Num("lambda_l2", 2.0)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"dart_et",
                 {Str("boosting", "dart"), Bool("extra_trees", true), Int("max_depth", 7), Int("num_leaves", 63),
                  Num("learning_rate", 0.12), Num("drop_rate", 0.1), Num("feature_fraction", 0.8),
                  Int("min_data_in_leaf", 15), Num("lambda_l2", 1.0)},
                 all, 1.0, false, false, 250, 0});
    if (has_categoricals) {
      f.push_back({"gbdt_cat_rand",
                   {Str("boosting", "gbdt"), Int("cat_random_search", 16), Int("max_depth", 7), Int("num_leaves", 63),
                    Num("learning_rate", 0.05), Num("feature_fraction", 0.75), Int("min_data_in_leaf", 20),
                    Num("lambda_l2", 2.0)},
                   all, 1.0, false, false, -1, -1});
      f.push_back({"gbdt_cat_smooth_hi",
                   {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.03),
                    Num("feature_fraction", 0.7), Num("cat_smooth", 50.0), Num("cat_l2", 30.0),
                    Int("max_cat_to_onehot", 16), Int("min_data_in_leaf", 20), Num("lambda_l2", 5.0)},
                   all, 1.0, false, false, -1, -1});
    }
    if (task == "regression") {
      f.push_back({"gbdt_fine_deep",
                   {Str("boosting", "gbdt"), Int("max_depth", 12), Int("num_leaves", 255), Num("learning_rate", 0.025),
                    Num("feature_fraction", 0.75), Int("min_data_in_leaf", 5), Num("min_sum_hessian_in_leaf", 1e-4),
                    Num("lambda_l2", 2.0)},
                   all, 1.0, false, false, -1, -1});
      f.push_back({"gbdt_lr015_reg",
                   {Str("boosting", "gbdt"), Int("max_depth", 8), Int("num_leaves", 127), Num("learning_rate", 0.015),
                    Num("feature_fraction", 0.7), Num("bagging_fraction", 0.85), Int("bagging_freq", 1),
                    Int("min_data_in_leaf", 10), Num("lambda_l2", 3.0)},
                   all, 1.0, false, false, -1, -1});
    }
  }

  if (automl) {
    f.push_back({"gbdt_lr02_leaves127",
                 {Str("boosting", "gbdt"), Int("max_depth", 8), Int("num_leaves", 127), Num("learning_rate", 0.02),
                  Num("feature_fraction", 0.7), Num("bagging_fraction", 0.85), Int("bagging_freq", 1),
                  Int("min_data_in_leaf", 20), Num("lambda_l2", 3.0)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"gbdt_wide_leaves255",
                 {Str("boosting", "gbdt"), Int("max_depth", 11), Int("num_leaves", 255), Num("learning_rate", 0.025),
                  Num("feature_fraction", 0.55), Num("feature_fraction_bynode", 0.7), Int("min_data_in_leaf", 25),
                  Num("lambda_l2", 8.0)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"oblivious_d8",
                 {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 8),
                  Int("num_leaves", 256), Num("learning_rate", 0.04), Num("feature_fraction", 0.65),
                  Int("min_data_in_leaf", 25), Num("lambda_l2", 8.0)},
                 all, 1.0, false, false, 300, -1});
    f.push_back({"et_gbdt_shallow",
                 {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 5), Int("num_leaves", 31),
                  Num("learning_rate", 0.07), Num("feature_fraction", 0.85), Int("min_data_in_leaf", 15),
                  Num("lambda_l2", 0.5)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"et_gbdt_bagged",
                 {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 8), Int("num_leaves", 127),
                  Num("learning_rate", 0.035), Num("bagging_fraction", 0.75), Int("bagging_freq", 1),
                  Num("feature_fraction", 0.7), Num("path_smooth", 5.0), Int("min_data_in_leaf", 10),
                  Num("lambda_l2", 2.0)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"dart_deep",
                 {Str("boosting", "dart"), Int("max_depth", 8), Int("num_leaves", 127), Num("learning_rate", 0.08),
                  Num("drop_rate", 0.12), Num("feature_fraction", 0.65), Int("min_data_in_leaf", 20),
                  Num("lambda_l2", 3.0)},
                 all, 1.0, false, false, 300, 0});
    std::vector<Param> rf_wide = {Str("boosting", "rf"), Int("max_depth", 11), Int("num_leaves", 2048),
                                  Num("bagging_fraction", 0.7), Int("bagging_freq", 1), Num("feature_fraction", 0.5),
                                  Num("feature_fraction_bynode", 0.4), Int("min_data_in_leaf", 3),
                                  Num("lambda_l2", 0.05)};
    if (is_binary) {
      rf_wide.push_back(Bool("rf_breiman_leaves", true));
      rf_wide.push_back(Num("rf_leaf_smoothing", 2.0));
    }
    f.push_back({"rf_wide", rf_wide, all, 1.0, false, false, 300, 0});
    std::vector<Param> ert_med = {Str("boosting", "rf"), Bool("extra_trees", true), Int("max_depth", 12),
                                  Int("num_leaves", 512), Num("bagging_fraction", 0.8), Int("bagging_freq", 1),
                                  Num("feature_fraction", 0.75), Num("feature_fraction_bynode", 0.5),
                                  Int("min_data_in_leaf", 5), Num("lambda_l2", 0.2)};
    if (is_binary) {
      ert_med.push_back(Bool("rf_breiman_leaves", true));
      ert_med.push_back(Num("rf_leaf_smoothing", 3.0));
    }
    f.push_back({"ert_med", ert_med, all, 1.0, false, false, 300, 0});
    if (has_categoricals) {
      f.push_back({"et_gbdt_cat_rand",
                   {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("cat_random_search", 24),
                    Int("max_depth", 8), Int("num_leaves", 127), Num("learning_rate", 0.04),
                    Num("feature_fraction", 0.75), Int("min_data_in_leaf", 15), Num("lambda_l2", 3.0)},
                   all, 1.0, false, false, -1, -1});
      f.push_back({"gbdt_cat_onehot_fine",
                   {Str("boosting", "gbdt"), Int("max_depth", 7), Int("num_leaves", 63), Num("learning_rate", 0.03),
                    Num("feature_fraction", 0.7), Num("cat_smooth", 2.0), Num("cat_l2", 2.0),
                    Int("max_cat_to_onehot", 32), Int("min_data_in_leaf", 15), Num("lambda_l2", 3.0)},
                   all, 1.0, false, false, -1, -1});
    }
  }

  if (is_max) {
    // Wide structural & hyperparameter screening pool for 2-stage GPU successive halving ("max" / "tabarena").
    f.push_back({"gbdt_lr015_l2_15_d6",
                 {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.015),
                  Num("feature_fraction", 0.6), Num("bagging_fraction", 0.8), Int("bagging_freq", 1),
                  Int("min_data_in_leaf", 15), Num("lambda_l2", 15.0)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"gbdt_lr015_deep_reg",
                 {Str("boosting", "gbdt"), Int("max_depth", 9), Int("num_leaves", 191), Num("learning_rate", 0.015),
                  Num("feature_fraction", 0.5), Num("feature_fraction_bynode", 0.7), Num("bagging_fraction", 0.85),
                  Int("bagging_freq", 1), Num("lambda_l1", 0.5), Num("lambda_l2", 10.0), Int("min_data_in_leaf", 12)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"gbdt_lr02_d4_bag",
                 {Str("boosting", "gbdt"), Int("max_depth", 4), Int("num_leaves", 15), Num("learning_rate", 0.02),
                  Num("feature_fraction", 0.7), Num("bagging_fraction", 0.75), Int("bagging_freq", 1),
                  Num("path_smooth", 10.0), Int("min_data_in_leaf", 10), Num("lambda_l2", 3.0)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"gbdt_colsample_low",
                 {Str("boosting", "gbdt"), Int("max_depth", 7), Int("num_leaves", 63), Num("learning_rate", 0.03),
                  Num("feature_fraction", 0.35), Num("feature_fraction_bynode", 0.6), Num("bagging_fraction", 0.8),
                  Int("bagging_freq", 1), Num("lambda_l1", 1.0), Num("lambda_l2", 8.0), Int("min_data_in_leaf", 20)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"gbdt_l1_sparse_d5",
                 {Str("boosting", "gbdt"), Int("max_depth", 5), Int("num_leaves", 31), Num("learning_rate", 0.03),
                  Num("feature_fraction", 0.5), Num("lambda_l1", 3.0), Num("lambda_l2", 5.0),
                  Int("min_data_in_leaf", 15)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"gbdt_high_leaves_reg",
                 {Str("boosting", "gbdt"), Int("max_depth", 12), Int("num_leaves", 511), Num("learning_rate", 0.02),
                  Num("feature_fraction", 0.6), Num("bagging_fraction", 0.8), Int("bagging_freq", 1),
                  Num("path_smooth", 15.0), Int("min_data_in_leaf", 10), Num("lambda_l2", 20.0)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"gbdt_sub_bag_06",
                 {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 47), Num("learning_rate", 0.03),
                  Num("feature_fraction", 0.75), Num("bagging_fraction", 0.6), Int("bagging_freq", 1),
                  Int("min_data_in_leaf", 12), Num("lambda_l2", 4.0)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"oblivious_d7_lr025",
                 {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 7),
                  Int("num_leaves", 128), Num("learning_rate", 0.025), Num("feature_fraction", 0.7),
                  Int("min_data_in_leaf", 10), Num("lambda_l2", 3.0)},
                 all, 1.0, false, false, 800, -1});
    f.push_back({"oblivious_d5_reg",
                 {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 5),
                  Int("num_leaves", 32), Num("learning_rate", 0.04), Num("feature_fraction", 0.8),
                  Int("min_data_in_leaf", 15), Num("lambda_l2", 10.0)},
                 all, 1.0, false, false, 600, -1});
    f.push_back({"et_gbdt_lr02_d7",
                 {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 7), Int("num_leaves", 63),
                  Num("learning_rate", 0.02), Num("feature_fraction", 0.65), Num("feature_fraction_bynode", 0.7),
                  Num("bagging_fraction", 0.85), Int("bagging_freq", 1), Int("min_data_in_leaf", 8),
                  Num("lambda_l2", 3.0)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"et_gbdt_heavy_reg",
                 {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 6), Int("num_leaves", 31),
                  Num("learning_rate", 0.03), Num("feature_fraction", 0.5), Num("lambda_l1", 1.0),
                  Num("lambda_l2", 10.0), Int("min_data_in_leaf", 20)},
                 all, 1.0, false, false, -1, -1});
    f.push_back({"dart_shallow_reg",
                 {Str("boosting", "dart"), Int("max_depth", 4), Int("num_leaves", 15), Num("learning_rate", 0.08),
                  Num("drop_rate", 0.08), Num("feature_fraction", 0.7), Int("min_data_in_leaf", 15),
                  Num("lambda_l2", 3.0)},
                 all, 1.0, false, false, 300, 0});
    if (has_categoricals) {
      f.push_back({"oblivious_cat_smooth",
                   {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 6),
                    Int("num_leaves", 64), Num("learning_rate", 0.03), Num("feature_fraction", 0.7),
                    Num("cat_smooth", 40.0), Num("cat_l2", 20.0), Int("max_cat_to_onehot", 16),
                    Int("min_data_in_leaf", 15), Num("lambda_l2", 8.0)},
                   all, 1.0, false, false, 600, -1});
    }
  }

  if (include_oblique) {
    f.push_back({"oblique_gbdt",
                 {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.05),
                  Num("feature_fraction", 0.65), Int("min_data_in_leaf", 20), Num("lambda_l2", 2.0)},
                 all, 1.0, false, true, -1, -1});
    if (standard) {
      f.push_back({"oblique_oblivious_d6",
                   {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 6), Int("num_leaves", 64),
                    Num("learning_rate", 0.06), Num("feature_fraction", 0.65), Int("min_data_in_leaf", 20),
                    Num("lambda_l2", 5.0)},
                   all, 1.0, false, true, 300, -1});
      f.push_back({"oblique_et_gbdt",
                   {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 8), Int("num_leaves", 127),
                    Num("learning_rate", 0.04), Num("feature_fraction", 0.7), Int("min_data_in_leaf", 15),
                    Num("lambda_l2", 2.0)},
                   all, 1.0, false, true, -1, -1});
      std::vector<Param> ob_ert = {Str("boosting", "rf"), Bool("extra_trees", true), Int("max_depth", 10),
                                   Int("num_leaves", 1024), Num("bagging_fraction", 0.85), Int("bagging_freq", 1),
                                   Num("feature_fraction", 0.7), Num("feature_fraction_bynode", 0.5),
                                   Int("min_data_in_leaf", 5), Num("lambda_l2", 0.1)};
      if (is_binary) {
        ob_ert.push_back(Bool("rf_breiman_leaves", true));
        ob_ert.push_back(Num("rf_leaf_smoothing", 2.0));
      }
      f.push_back({"oblique_ert", ob_ert, all, 1.0, false, true, 250, 0});
    }
    if (automl) {
      f.push_back({"oblique_gbdt_deep",
                   {Str("boosting", "gbdt"), Int("max_depth", 9), Int("num_leaves", 255), Num("learning_rate", 0.03),
                    Num("feature_fraction", 0.55), Int("min_data_in_leaf", 25), Num("lambda_l2", 5.0)},
                   all, 1.0, false, true, -1, -1});
      f.push_back({"oblique_dart",
                   {Str("boosting", "dart"), Int("max_depth", 7), Int("num_leaves", 63), Num("learning_rate", 0.1),
                    Num("drop_rate", 0.1), Num("feature_fraction", 0.65), Int("min_data_in_leaf", 20),
                    Num("lambda_l2", 2.0)},
                   all, 1.0, false, true, 250, 0});
    }
    if (is_max) {
      f.push_back({"oblique_gbdt_lr02",
                   {Str("boosting", "gbdt"), Int("max_depth", 7), Int("num_leaves", 63), Num("learning_rate", 0.02),
                    Num("feature_fraction", 0.6), Num("bagging_fraction", 0.85), Int("bagging_freq", 1),
                    Int("min_data_in_leaf", 12), Num("lambda_l2", 4.0)},
                   all, 1.0, false, true, -1, -1});
      f.push_back({"oblique_oblivious_d7",
                   {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 7),
                    Int("num_leaves", 128), Num("learning_rate", 0.03), Num("feature_fraction", 0.65),
                    Int("min_data_in_leaf", 15), Num("lambda_l2", 6.0)},
                   all, 1.0, false, true, 700, -1});
    }
  }
  if (na_rate >= 0.01) {
    f.push_back({"gbdt_local_imp",
                 {Str("boosting", "gbdt"), Str("missing_value_policy", "local_imputation"), Int("max_depth", 6),
                  Int("num_leaves", 63), Num("learning_rate", 0.05), Num("feature_fraction", 0.75),
                  Int("min_data_in_leaf", 20), Num("lambda_l2", 2.0)},
                 all, 1.0, false, false, -1, -1});
    if (standard) {
      f.push_back({"et_local_imp",
                   {Str("boosting", "gbdt"), Bool("extra_trees", true), Str("missing_value_policy", "local_imputation"),
                    Int("max_depth", 8), Int("num_leaves", 127), Num("learning_rate", 0.04),
                    Num("feature_fraction", 0.75), Num("feature_fraction_bynode", 0.7), Int("min_data_in_leaf", 15),
                    Num("lambda_l2", 2.0)},
                   all, 1.0, false, false, -1, -1});
    }
  }
  return f;
}

std::vector<Family> ImbalancedFamilies(const std::string& preset,
                                       int default_num_boost_round = 500,
                                       int default_early_stopping_rounds = 50,
                                       bool include_asl = true) {
  const bool is_max = IsMaxPreset(preset);
  const bool automl = (preset == "automl") || is_max;
  const bool standard = (preset == "standard") || automl;
  if (!IsValidPreset(preset)) {
    Log::Fatal("Unknown imbalanced ensemble preset '%s' (expected fast, standard, automl, max or tabarena)",
               preset.c_str());
  }
  const bool expand_rounds = (default_num_boost_round == 500 && default_early_stopping_rounds > 0);
  const int shallow_rounds = expand_rounds ? (standard ? 1000 : 800) : -1;
  const int asl_rounds = expand_rounds ? (standard ? 1500 : 800) : -1;
  const int asl_es = (expand_rounds && default_early_stopping_rounds == 50) ? (standard ? 75 : 50) : -1;
  const int obl_asl_rounds = expand_rounds ? 1000 : -1;
  constexpr double kAuto = -1.0;
  const auto rus = RowMultPolicy::kBalancedRUS;
  const auto rus_dyn = RowMultPolicy::kBalancedRUSDynamic;
  const auto ros = RowMultPolicy::kBalancedROS;
  const auto all = RowMultPolicy::kAll;
  std::vector<Family> f = {
      {"gbdt_rus", GbdtBalanced(), rus, kAuto, false, false, -1, -1},
      {"gbdt_ros", GbdtBalanced(), ros, kAuto, false, false, -1, -1},
      {"gbdt_focal", Concat(GbdtBalanced(), {Str("objective", "focal"), Num("focal_gamma", 2.0)}), all, 1.0,
       false, false, -1, -1},
      {"gbdt_fine_tail",
       {Str("boosting", "gbdt"), Int("max_depth", 8), Int("num_leaves", 127), Num("learning_rate", 0.03),
        Num("feature_fraction", 0.7), Int("min_data_in_leaf", 3), Num("min_sum_hessian_in_leaf", 1e-4),
        Num("lambda_l2", 10.0)},
       all, 1.0, false, false, -1, -1},
      // True "Balanced Random Forest" (Chen, Liaw & Breiman 2004): dynamic per-tree RUS on GPU/CPU so every tree
      // draws a fresh balanced sample from the full majority class instead of freezing one subsample per fold.
      {"rf_rus", RandomForest(true), rus_dyn, kAuto, false, false, standard ? 250 : 200, 0},
  };
  if (!standard) {
    f.push_back({"gbdt_imb_shallow_reg",
                 {Str("boosting", "gbdt"), Int("max_depth", 3), Int("num_leaves", 7), Num("learning_rate", 0.04),
                  Int("min_data_in_leaf", 50), Num("min_sum_hessian_in_leaf", 1e-4), Num("feature_fraction", 0.35),
                  Num("lambda_l1", 1.0), Num("lambda_l2", 15.0), Num("bagging_fraction", 0.80), Int("bagging_freq", 1)},
                 all, 1.0, false, false, shallow_rounds, -1});
    if (include_asl) {
      f.push_back({"gbdt_asl_neg2",
                   {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.05),
                    Num("feature_fraction", 0.75), Int("min_data_in_leaf", 20), Num("lambda_l2", 2.0),
                    Num("asl_gamma_neg", 2.0)},
                   all, 1.0, false, false, asl_rounds, asl_es});
    }
  }
  if (standard) {
    f.push_back({"et_gbdt_rus",
                 {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 7), Int("num_leaves", 63),
                  Num("learning_rate", 0.05), Num("feature_fraction", 0.8), Num("feature_fraction_bynode", 0.7),
                  Int("min_data_in_leaf", 15), Num("lambda_l2", 1.0)},
                 rus, kAuto, false, false, -1, -1});
    std::vector<Param> ert = RandomForest(true);
    for (auto& p : ert) {
      if (std::string(p.key) == "bagging_fraction") p = Num("bagging_fraction", 0.85);
      if (std::string(p.key) == "min_data_in_leaf") p = Int("min_data_in_leaf", 3);
    }
    ert.push_back(Bool("extra_trees", true));
    f.push_back({"ert_rus", ert, rus_dyn, kAuto, false, false, 300, 0});
    f.push_back({"gbdt_tomek_focal", Concat(GbdtBalanced(), {Str("objective", "focal"), Num("focal_gamma", 1.0)}),
                 all, 1.0, true, false, -1, -1});
    f.push_back({"gbdt_is_unbalance", Concat(GbdtBalanced(), {Bool("is_unbalance", true)}), all, 1.0, false, false, -1,
                 -1});
    // Regularized shallow (depth-3 / depth-2) imbalanced GBDT families: resist overfitting on noisy
    // high-dimensional rare-positive tables (e.g. kddcup09_appetency, APSFailure).
    f.push_back({"gbdt_imb_shallow_reg",
                 {Str("boosting", "gbdt"), Int("max_depth", 3), Int("num_leaves", 7), Num("learning_rate", 0.04),
                  Int("min_data_in_leaf", 50), Num("min_sum_hessian_in_leaf", 1e-4), Num("feature_fraction", 0.35),
                  Num("lambda_l1", 1.0), Num("lambda_l2", 15.0), Num("bagging_fraction", 0.80), Int("bagging_freq", 1)},
                 all, 1.0, false, false, shallow_rounds, -1});
    f.push_back({"gbdt_imb_d2_reg",
                 {Str("boosting", "gbdt"), Int("max_depth", 2), Int("num_leaves", 4), Num("learning_rate", 0.05),
                  Int("min_data_in_leaf", 60), Num("min_sum_hessian_in_leaf", 1e-4), Num("feature_fraction", 0.30),
                  Num("lambda_l1", 2.0), Num("lambda_l2", 20.0), Num("bagging_fraction", 0.75), Int("bagging_freq", 1)},
                 all, 1.0, false, false, shallow_rounds, -1});
    // Top-tail Asymmetric Loss (ASL, gamma_neg=2) concentrates gradient budget on separating true positives
    // from high-scoring hard false positives for PR-AUC, but down-scaling easy negatives by p^gamma_neg
    // distorts mid/low-score ROC-AUC ranking; gate ASL to PR-AUC selectors via SelectorPrefersASL().
    if (include_asl) {
      f.push_back({"gbdt_asl_neg2",
                   {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.05),
                    Num("feature_fraction", 0.75), Int("min_data_in_leaf", 20), Num("lambda_l2", 2.0),
                    Num("asl_gamma_neg", 2.0)},
                   all, 1.0, false, false, asl_rounds, asl_es});
      f.push_back({"et_gbdt_asl_neg2",
                   {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 8), Int("num_leaves", 127),
                    Num("learning_rate", 0.04), Num("feature_fraction", 0.75), Num("feature_fraction_bynode", 0.7),
                    Int("min_data_in_leaf", 15), Num("lambda_l2", 2.0), Num("asl_gamma_neg", 2.0)},
                   all, 1.0, false, false, asl_rounds, asl_es});
      f.push_back({"oblivious_d5_asl_neg2",
                   {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 5), Int("num_leaves", 32),
                    Num("learning_rate", 0.05), Num("feature_fraction", 0.50), Int("min_data_in_leaf", 25),
                    Num("lambda_l2", 10.0), Num("asl_gamma_neg", 2.0)},
                   all, 1.0, false, false, obl_asl_rounds, asl_es});
    }
    f.push_back({"gbdt_ldam",
                 {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.05),
                  Num("feature_fraction", 0.75), Int("min_data_in_leaf", 20), Num("lambda_l2", 2.0),
                  Num("binary_pos_margin", 1.5)},
                 all, 1.0, false, false, -1, -1});
  }
  if (automl) {
    f.push_back({"gbdt_deep_rus",
                 {Str("boosting", "gbdt"), Int("max_depth", 10), Int("num_leaves", 255), Num("learning_rate", 0.03),
                  Num("feature_fraction", 0.65), Int("min_data_in_leaf", 30), Num("lambda_l2", 5.0)},
                 rus, kAuto, false, false, -1, -1});
    f.push_back({"gbdt_shallow_focal_rus",
                 {Str("boosting", "gbdt"), Str("objective", "focal"), Num("focal_gamma", 1.0), Int("max_depth", 4),
                  Int("num_leaves", 15), Num("learning_rate", 0.08), Num("feature_fraction", 0.8),
                  Int("min_data_in_leaf", 20), Num("lambda_l2", 1.0)},
                 rus, kAuto, false, false, -1, -1});
    f.push_back({"rf_ros", RandomForest(true), ros, kAuto, false, false, 250, 0});
  }
  if (is_max) {
    if (include_asl) {
      f.push_back({"gbdt_asl_neg3",
                   {Str("boosting", "gbdt"), Int("max_depth", 5), Int("num_leaves", 31), Num("learning_rate", 0.04),
                    Num("feature_fraction", 0.65), Int("min_data_in_leaf", 25), Num("lambda_l2", 5.0),
                    Num("asl_gamma_neg", 3.0)},
                   all, 1.0, false, false, asl_rounds, asl_es});
      f.push_back({"gbdt_asl_neg2_deep",
                   {Str("boosting", "gbdt"), Int("max_depth", 8), Int("num_leaves", 127), Num("learning_rate", 0.03),
                    Num("feature_fraction", 0.6), Num("bagging_fraction", 0.8), Int("bagging_freq", 1),
                    Int("min_data_in_leaf", 15), Num("lambda_l2", 5.0), Num("asl_gamma_neg", 2.0)},
                   all, 1.0, false, false, asl_rounds, asl_es});
    }
    f.push_back({"gbdt_ldam_m25",
                 {Str("boosting", "gbdt"), Int("max_depth", 5), Int("num_leaves", 31), Num("learning_rate", 0.04),
                  Num("feature_fraction", 0.7), Int("min_data_in_leaf", 25), Num("lambda_l2", 4.0),
                  Num("binary_pos_margin", 2.5)},
                 all, 1.0, false, false, -1, -1});
    if (include_asl) {
      f.push_back({"oblivious_d6_asl_neg2",
                   {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 6), Int("num_leaves", 64),
                    Num("learning_rate", 0.04), Num("feature_fraction", 0.7), Int("min_data_in_leaf", 20),
                    Num("lambda_l2", 6.0), Num("asl_gamma_neg", 2.0)},
                   all, 1.0, false, false, obl_asl_rounds, asl_es});
    }
    f.push_back({"gbdt_imb_d3_lr02",
                 {Str("boosting", "gbdt"), Int("max_depth", 3), Int("num_leaves", 7), Num("learning_rate", 0.02),
                  Int("min_data_in_leaf", 40), Num("min_sum_hessian_in_leaf", 1e-4), Num("feature_fraction", 0.35),
                  Num("lambda_l1", 1.0), Num("lambda_l2", 15.0), Num("bagging_fraction", 0.80), Int("bagging_freq", 1)},
                 all, 1.0, false, false, asl_rounds, asl_es});
  }
  return f;
}

void ApplySmallNScaling(std::vector<Family>* families,
                        int64_t n_rows,
                        int nfold,
                        int64_t min_class_count,
                        int default_num_boost_round,
                        int default_early_stopping_rounds) {
  if (min_class_count < 0) {
    Log::Fatal("DiverseEnsembleFamiliesAdaptiveJSON: min_class_count must be >= 0, got %" PRId64, min_class_count);
  }
  if (families == nullptr || n_rows <= 0 || nfold < 2) {
    return;
  }
  if (default_num_boost_round <= 0) {
    Log::Fatal("DiverseEnsembleFamiliesAdaptiveJSON: default_num_boost_round must be > 0, got %d",
               default_num_boost_round);
  }
  const int64_t fold_n = std::max<int64_t>(
      1, static_cast<int64_t>(std::llround(static_cast<double>(n_rows) * static_cast<double>(nfold - 1) /
                                           static_cast<double>(nfold))));
  if (fold_n >= 5000) {
    return;
  }
  const double leaf_scale = std::max(0.15, std::min(1.0, static_cast<double>(fold_n) / 5000.0));
  int max_mdl = -1;
  if (min_class_count > 0) {
    const int64_t clamped_min = std::min(min_class_count, n_rows);
    const int64_t min_cls_fold = std::max<int64_t>(
        1, static_cast<int64_t>(std::llround(static_cast<double>(clamped_min) * static_cast<double>(nfold - 1) /
                                             static_cast<double>(nfold))));
    const int64_t cap64 = std::min<int64_t>(5000, std::max<int64_t>(2, min_cls_fold / 4));
    max_mdl = static_cast<int>(cap64);
  }

  const bool expand_small_n_rounds = (default_num_boost_round == 500 && default_early_stopping_rounds > 0);
  for (auto& fam : *families) {
    bool is_gbdt = true;
    bool is_linear = false;
    bool is_oblivious = false;
    int mdl_idx = -1;
    bool has_msh = false;
    for (size_t i = 0; i < fam.params.size(); ++i) {
      const std::string key(fam.params[i].key);
      if (key == "boosting") {
        is_gbdt = (fam.params[i].value == "gbdt");
      } else if (key == "linear_tree") {
        is_linear = (fam.params[i].value == "true");
      } else if (key == "tree_growth") {
        is_oblivious = (fam.params[i].value == "oblivious");
      } else if (key == "min_data_in_leaf") {
        mdl_idx = static_cast<int>(i);
      } else if (key == "min_sum_hessian_in_leaf") {
        has_msh = true;
      }
    }
    const int orig_mdl = (mdl_idx >= 0) ? std::stoi(fam.params[static_cast<size_t>(mdl_idx)].value) : 20;
    // Keep linear_tree leaves >= 25 rows so multi-feature leaf OLS never overfits tiny leaves.
    const int mdl_floor = is_linear ? 25 : 2;
    const int scaled_mdl = static_cast<int>(std::llround(static_cast<double>(orig_mdl) * leaf_scale));
    int new_mdl = std::min(orig_mdl, std::max(mdl_floor, scaled_mdl));
    if (max_mdl > 0 && !is_linear) {
      new_mdl = std::max(2, std::min(new_mdl, max_mdl));
    }
    if (mdl_idx >= 0) {
      fam.params[static_cast<size_t>(mdl_idx)] = Int("min_data_in_leaf", new_mdl);
    } else {
      fam.params.push_back(Int("min_data_in_leaf", new_mdl));
    }
    if (!has_msh) {
      fam.params.push_back(Num("min_sum_hessian_in_leaf", 1e-4));
    }
    if (is_gbdt && !is_oblivious && expand_small_n_rounds) {
      // Lift unset (-1) and fast-preset imbalanced (<1000) GBDTs to 1000 rounds on small-N when early stopping is on.
      if (fam.num_boost_round < 1000) {
        fam.num_boost_round = 1000;
      }
    }
  }

  const int fine_mdl = std::max(2, std::min(5, max_mdl > 0 ? max_mdl : 5));
  const int fine_rounds = expand_small_n_rounds ? 1500 : default_num_boost_round;
  const int fine_es = (default_early_stopping_rounds == 50) ? 60 : default_early_stopping_rounds;
  families->push_back(
      {"gbdt_small_n_fine",
       {Str("boosting", "gbdt"), Int("max_depth", 8), Int("num_leaves", 63), Num("learning_rate", 0.025),
        Num("feature_fraction", 0.85), Int("min_data_in_leaf", fine_mdl), Num("min_sum_hessian_in_leaf", 1e-4),
        Num("lambda_l2", 0.5)},
       RowMultPolicy::kAll, 1.0, false, false, fine_rounds, fine_es});
}

void ApplyRegressionConvergence(std::vector<Family>* families,
                                const std::string& task,
                                const std::string& preset,
                                int default_num_boost_round,
                                int default_early_stopping_rounds) {
  if (families == nullptr || task != "regression") {
    return;
  }
  const bool standard = (preset == "standard" || preset == "automl" || IsMaxPreset(preset));
  if ((!standard && preset != "fast") || default_num_boost_round != 500 || default_early_stopping_rounds <= 0) {
    return;
  }
  for (auto& fam : *families) {
    bool is_gbdt = true;
    bool is_oblivious = false;
    for (const auto& p : fam.params) {
      const std::string key(p.key);
      if (key == "boosting") {
        is_gbdt = (p.value == "gbdt");
      } else if (key == "tree_growth") {
        is_oblivious = (p.value == "oblivious");
      }
    }
    if (!is_gbdt) {
      continue;
    }
    if (!standard) {
      // Fast regression convergence: lift the 500-round cap to 1000 for moderate-leaf GBDTs (800 for 255-leaf
      // gbdt_deep on large-N, while preserving small-N scaling's 1000 rounds when fold_n < 5000) and keep default
      // early-stopping patience so fast stays quick on GPU.
      const std::string fname(fam.name);
      const int fast_cap = (fname == "gbdt_deep") ? 800 : 1000;
      if (!is_oblivious) {
        fam.num_boost_round = std::max(fam.num_boost_round, fast_cap);
      }
      continue;
    }
    const std::string fname(fam.name);
    if (fname == "gbdt_lr015_reg") {
      fam.num_boost_round = 3000;
      if (default_early_stopping_rounds == 50) {
        fam.early_stopping_rounds = 80;
      }
    } else if (fname == "gbdt_fine_deep") {
      fam.num_boost_round = 2500;
      if (default_early_stopping_rounds == 50) {
        fam.early_stopping_rounds = 75;
      }
    } else if (is_oblivious) {
      if (fam.num_boost_round <= 300) {
        fam.num_boost_round = 1000;
      }
      if (fam.early_stopping_rounds < 0 && default_early_stopping_rounds == 50) {
        fam.early_stopping_rounds = 60;
      }
    } else {
      fam.num_boost_round = std::max(fam.num_boost_round, 2500);
      if (fam.early_stopping_rounds < 0 && default_early_stopping_rounds == 50) {
        fam.early_stopping_rounds = 75;
      }
    }
  }
}

int FamilyArchetypeId(const Family& fam) {
  if (fam.oblique) return 5;
  if (fam.row_policy != RowMultPolicy::kAll || fam.tomek) return 6;
  bool is_oblivious = false;
  bool is_dart = false;
  bool is_rf = false;
  bool is_et = false;
  bool is_imb = false;
  bool is_asl = false;
  bool is_sparse_oblique = false;
  for (const auto& p : fam.params) {
    const std::string k(p.key);
    if (k == "tree_growth" && p.value == "oblivious") is_oblivious = true;
    else if (k == "boosting" && p.value == "dart") is_dart = true;
    else if (k == "boosting" && (p.value == "rf" || p.value == "random_forest")) is_rf = true;
    else if (k == "extra_trees" && p.value == "true") is_et = true;
    else if (k == "is_unbalance" && p.value == "true") is_imb = true;
    else if (k == "objective" && (p.value == "focal" || p.value == "binary_focal")) is_imb = true;
    else if (k == "asl_gamma_neg" && std::stod(p.value) > 0.0) is_asl = true;
    else if (k == "binary_pos_margin" && std::stod(p.value) > 0.0) is_imb = true;
    else if (k == "split_axis" && p.value == "sparse_oblique") is_sparse_oblique = true;
  }
  if (is_sparse_oblique) return 11;
  if (is_asl) return 8;
  if (is_imb) return 6;
  if (fam.sparse_pruned) return 7;
  if (fam.mask_interactions) return 10;
  if (fam.name != nullptr && std::strncmp(fam.name, "gbdt_imb_", 9) == 0) return 9;
  if (is_oblivious) return 2;
  if (is_dart) return 3;
  if (is_rf) return 4;
  if (is_et) return 1;
  return 0;
}

std::string SerializeFamiliesJSON(const std::vector<Family>& fams) {
  std::ostringstream os;
  os.precision(17);
  os << "[";
  for (size_t i = 0; i < fams.size(); ++i) {
    const Family& fam = fams[i];
    os << (i ? "," : "") << "{\"name\":\"" << fam.name << "\",\"params\":{";
    for (size_t j = 0; j < fam.params.size(); ++j) {
      const Param& p = fam.params[j];
      os << (j ? "," : "") << "\"" << p.key << "\":";
      if (p.quoted) {
        os << "\"" << p.value << "\"";
      } else {
        os << p.value;
      }
    }
    os << "},\"row_policy\":" << static_cast<int>(fam.row_policy) << ",\"row_param\":" << fam.row_param
       << ",\"row_stochastic\":true,\"tomek\":" << (fam.tomek ? "true" : "false")
       << ",\"oblique\":" << (fam.oblique ? "true" : "false")
       << ",\"num_boost_round\":" << fam.num_boost_round
       << ",\"early_stopping_rounds\":" << fam.early_stopping_rounds
       << ",\"archetype\":" << FamilyArchetypeId(fam);
    if (fam.target_transform != nullptr && fam.target_transform[0] != '\0') {
      os << ",\"target_transform\":\"" << fam.target_transform << "\"";
    }
    if (fam.sparse_pruned) {
      os << ",\"sparse_pruned\":true";
    }
    if (fam.mask_interactions) {
      os << ",\"mask_interactions\":true";
    }
    os << "}";
  }
  os << "]";
  return os.str();
}

}  // namespace

bool SelectorPrefersASL(const std::string& selector) {
  return selector.empty() || selector == "pr_auc_blend" || selector == "caruana_pr_auc" ||
         selector == "caruana_pr_auc_calibrated";
}

std::string LowerTrimCopy(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
    ++b;
  }
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
    --e;
  }
  std::string out = s.substr(b, e - b);
  for (char& ch : out) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return out;
}

bool IsTruthyParamString(const std::string& v) {
  const std::string low = LowerTrimCopy(v);
  return low == "true" || low == "1" || low == "yes" || low == "on";
}

void FilterFamiliesForDevice(std::vector<Family>* fams, const std::string& device_type) {
  const std::string dev = LowerTrimCopy(device_type);
  if (dev != "metal") {
    return;
  }
  fams->erase(
      std::remove_if(fams->begin(), fams->end(), [](const Family& fam) {
        for (const auto& p : fam.params) {
          const std::string k = LowerTrimCopy(p.key);
          const std::string v = LowerTrimCopy(p.value);
          if (k == "tree_growth" && !v.empty() && v != "leaf_wise" &&
              v != "oblivious" && v != "symmetric" && v != "oblivious_trees") {
            return true;
          }
        }
        return false;
      }),
      fams->end());
}

std::string ImbalancedEnsembleFamiliesJSON(const std::string& preset) {
  return SerializeFamiliesJSON(ImbalancedFamilies(preset));
}

std::string DiverseEnsembleFamiliesAdaptiveJSON(const std::string& task,
                                                const std::string& preset,
                                                bool has_categoricals,
                                                bool include_oblique,
                                                bool include_imbalanced,
                                                int64_t n_rows,
                                                int nfold,
                                                int64_t min_class_count,
                                                int default_num_boost_round,
                                                int default_early_stopping_rounds,
                                                double na_rate,
                                                bool enable_regression_convergence,
                                                const std::string& selector,
                                                const std::string& device_type) {
  std::vector<Family> fams = StandardFamilies(task, preset, has_categoricals, include_oblique, na_rate);
  if (include_imbalanced) {
    if (task != "binary") {
      Log::Fatal("DiverseEnsembleFamiliesJSON: include_imbalanced=true requires task='binary'");
    }
    const bool include_asl = SelectorPrefersASL(selector);
    std::vector<Family> imb =
        ImbalancedFamilies(preset, default_num_boost_round, default_early_stopping_rounds, include_asl);
    fams.insert(fams.end(), imb.begin(), imb.end());
  }
  ApplySmallNScaling(&fams, n_rows, nfold, min_class_count, default_num_boost_round, default_early_stopping_rounds);
  if (enable_regression_convergence) {
    ApplyRegressionConvergence(&fams, task, preset, default_num_boost_round, default_early_stopping_rounds);
  }
  FilterFamiliesForDevice(&fams, device_type);
  return SerializeFamiliesJSON(fams);
}

int ComputeEnsembleAutoMaxBin(int64_t n_rows, int n_features, bool is_cuda) {
  if (n_rows < 0) {
    Log::Fatal("ComputeEnsembleAutoMaxBin: n_rows must be >= 0, got %" PRId64, n_rows);
  }
  if (n_features < 0) {
    Log::Fatal("ComputeEnsembleAutoMaxBin: n_features must be >= 0, got %d", n_features);
  }
  if (is_cuda) {
    // Multi-chunk 16-bit CUDA split finders (#929) keep batched levels, device trees,
    // and quantized training active up to >256 numerical bins. Use 1023 on compact
    // tables and 511 on medium tables while preserving 8-bit throughput on large/wide data.
    if (n_features >= 1 && n_features <= 24 && n_rows >= 1000 && n_rows <= 10000) {
      return 1023;
    }
    if (n_features >= 1 && n_features <= 96 && n_rows >= 2000 && n_rows <= 60000) {
      return 511;
    }
    return 255;
  }
  if (n_features >= 1 && n_features <= 24 && n_rows >= 1000 && n_rows <= 200000) {
    return 1023;
  }
  if (n_features >= 1 && n_features <= 96 && n_rows >= 2000 && n_rows <= 200000) {
    return 511;
  }
  return 255;
}

int ComputeEnsembleAutoMaxBinForDevice(int64_t n_rows, int n_features, const std::string& device_type) {
  if (n_rows < 0) {
    Log::Fatal("ComputeEnsembleAutoMaxBinForDevice: n_rows must be >= 0, got %" PRId64, n_rows);
  }
  if (n_features < 0) {
    Log::Fatal("ComputeEnsembleAutoMaxBinForDevice: n_features must be >= 0, got %d", n_features);
  }
  const std::string dev = LowerTrimCopy(device_type);
  if (dev == "metal") {
    // MetalTreeLearner uses 8-bit GPU histogram kernels for num_bin <= 256 and falls back to CPU
    // wide-feature histograms above 256 bins; keep auto max_bin <= 255 on Metal.
    return 255;
  }
  if (dev == "cuda" || dev == "gpu") {
    return ComputeEnsembleAutoMaxBin(n_rows, n_features, /*is_cuda=*/true);
  }
  if (dev.empty() || dev == "cpu") {
    return ComputeEnsembleAutoMaxBin(n_rows, n_features, /*is_cuda=*/false);
  }
  Log::Fatal("ComputeEnsembleAutoMaxBinForDevice: unknown device_type '%s' (expected cpu, cuda, gpu or metal)",
             device_type.c_str());
  return 255;
}

std::string ResolveSpecDeviceType(const std::string& effective_device, const std::string& spec_params) {
  const std::string dev = LowerTrimCopy(effective_device);
  if (dev != "metal" || spec_params.empty()) {
    return dev.empty() ? std::string("cpu") : dev;
  }
  auto pmap = Config::Str2Map(spec_params.c_str());
  ParameterAlias::KeyAliasTransform(&pmap);
  auto get_low = [&](const char* key) -> std::string {
    auto it = pmap.find(key);
    return (it == pmap.end()) ? std::string() : LowerTrimCopy(it->second);
  };
  const std::string tg = get_low("tree_growth");
  if (!tg.empty() && tg != "leaf_wise" && tg != "leafwise" &&
      tg != "best_first" && tg != "best_first_global" &&
      tg != "oblivious" && tg != "symmetric" && tg != "oblivious_trees") {
    return "cpu";
  }
  const std::string tm = get_low("tree_mode");
  const bool has_custom_sampling =
      !get_low("split_select_weights").empty() ||
      !get_low("always_split_variables").empty() ||
      !get_low("feature_groups").empty() ||
      !get_low("feature_group_weights").empty();
  if (has_custom_sampling) {
    auto is_true = [&](const char* key) -> bool {
      const std::string v = get_low(key);
      return v == "true" || v == "1" || v == "yes" || v == "on";
    };
    auto is_positive = [&](const char* key) -> bool {
      const std::string v = get_low(key);
      if (v.empty()) return false;
      double val = 0.0;
      return (*Common::AtofPrecise(v.c_str(), &val) == '\0') && std::isfinite(val) && val > 0.0;
    };
    const std::string sa = get_low("split_axis");
    const std::string qm = get_low("quant_mode");
    const std::string mvp = get_low("missing_value_policy");
    const std::string esm = get_low("era_split_mode");
    const std::string obj = get_low("objective");
    const bool quantized = (!qm.empty() && qm != "none" && qm != "auto") ||
                           ((qm.empty() || qm == "auto") && is_true("use_quantized_grad"));
    const bool unsupported_obj = (obj == "regression_l1" || obj == "l1" || obj == "mae" ||
                                  obj == "mean_absolute_error" || obj == "huber" || obj == "fair" ||
                                  obj == "quantile" || obj == "multi_quantile" || obj == "mape" ||
                                  obj == "mean_absolute_percentage_error");
    if (tm == "vector_leaf" ||
        tg == "oblivious" || tg == "symmetric" || tg == "oblivious_trees" ||
        is_true("linear_tree") ||
        sa == "sparse_oblique" ||
        !get_low("monotone_constraints").empty() ||
        !get_low("forcedsplits_filename").empty() ||
        !get_low("interaction_constraints").empty() ||
        is_true("honest") ||
        is_true("pgbm_leaf_variance") ||
        quantized ||
        is_positive("post_prune_gamma") ||
        (!mvp.empty() && mvp != "default_direction") ||
        (!esm.empty() && esm != "none") ||
        is_positive("cegb_penalty_split") ||
        !get_low("cegb_penalty_feature_lazy").empty() ||
        !get_low("cegb_penalty_feature_coupled").empty() ||
        unsupported_obj) {
      return "cpu";
    }
  }
  return "metal";
}

int ComputeEnsembleAutoNFold(const std::string& preset, int64_t n_rows, int64_t min_class_count) {
  if (!IsValidPreset(preset)) {
    Log::Fatal("ComputeEnsembleAutoNFold: unknown preset '%s' (expected fast, standard, automl, max or tabarena)",
               preset.c_str());
  }
  if (n_rows < 2) {
    Log::Fatal("ComputeEnsembleAutoNFold: n_rows must be >= 2, got %" PRId64, n_rows);
  }
  if (min_class_count < 0 || min_class_count > n_rows) {
    Log::Fatal("ComputeEnsembleAutoNFold: min_class_count must be in [0, n_rows], got %" PRId64 " (n_rows=%" PRId64 ")",
               min_class_count, n_rows);
  }
  int target = 5;
  // Require >= 250 minority samples (~31 per validation fold) before expanding classification CV
  // from 5-fold to 8-fold so rare-positive early stopping and ranking selectors stay low-variance.
  const bool class_ok_8fold = (min_class_count == 0 || min_class_count >= 250);
  if ((preset == "standard" || preset == "automl" || IsMaxPreset(preset)) && n_rows >= 40 && n_rows <= 250000 &&
      class_ok_8fold) {
    target = 8;
  } else if (preset == "fast" && min_class_count == 0 && n_rows >= 40 && n_rows <= 3000) {
    // Small-N regression gains strongly from 8-fold CV without tiny-minority fold noise;
    // classification on preset="fast" stays at 5-fold for lower variance and faster training.
    target = 8;
  }
  if (min_class_count > 0 && min_class_count < target) {
    target = static_cast<int>(std::max<int64_t>(2, min_class_count));
  }
  if (n_rows < target) {
    target = static_cast<int>(n_rows);
  }
  return target;
}

int ComputeEnsembleAutoNRepeats(const std::string& preset, int64_t n_rows, int nfold) {
  if (!IsValidPreset(preset)) {
    Log::Fatal("ComputeEnsembleAutoNRepeats: unknown preset '%s' (expected fast, standard, automl, max or tabarena)",
               preset.c_str());
  }
  if (n_rows < 2) {
    Log::Fatal("ComputeEnsembleAutoNRepeats: n_rows must be >= 2, got %" PRId64, n_rows);
  }
  if (nfold < 2) {
    Log::Fatal("ComputeEnsembleAutoNRepeats: nfold must be >= 2, got %d", nfold);
  }
  if (preset == "fast" || n_rows < static_cast<int64_t>(nfold) * 2) {
    return 1;
  }
  if (IsMaxPreset(preset)) {
    return (n_rows <= 2000) ? 2 : 1;
  }
  if (n_rows <= 1000) {
    return 3;
  }
  if (n_rows <= 3000) {
    return 2;
  }
  return 1;
}

void SelectDiverseTopKFamilies(int n_families,
                               const double* oof_losses,
                               const int32_t* archetype_ids,
                               int top_k,
                               int min_per_archetype,
                               int32_t* out_selected_indices,
                               int* out_num_selected) {
  CHECK_NOTNULL(oof_losses);
  CHECK_NOTNULL(out_selected_indices);
  if (n_families < 1) {
    Log::Fatal("SelectDiverseTopKFamilies: n_families must be >= 1, got %d", n_families);
  }
  if (top_k < 1) {
    Log::Fatal("SelectDiverseTopKFamilies: top_k must be >= 1, got %d", top_k);
  }
  if (min_per_archetype < 0) {
    Log::Fatal("SelectDiverseTopKFamilies: min_per_archetype must be >= 0, got %d", min_per_archetype);
  }
  int n_finite = 0;
  for (int i = 0; i < n_families; ++i) {
    if (std::isfinite(oof_losses[i])) ++n_finite;
  }
  if (n_finite == 0) {
    Log::Fatal("SelectDiverseTopKFamilies: all %d candidate OOF losses are non-finite", n_families);
  }
  const int eff_k = std::min({top_k, n_families, n_finite});
  if (eff_k == n_finite) {
    int out_pos = 0;
    for (int i = 0; i < n_families; ++i) {
      if (std::isfinite(oof_losses[i])) {
        out_selected_indices[out_pos++] = static_cast<int32_t>(i);
      }
    }
    if (out_num_selected != nullptr) *out_num_selected = out_pos;
    return;
  }

  auto loss_less = [oof_losses](int a, int b) {
    const double la = oof_losses[a];
    const double lb = oof_losses[b];
    const bool fa = std::isfinite(la);
    const bool fb = std::isfinite(lb);
    if (fa != fb) return fa;
    if (fa && la != lb) return la < lb;
    return a < b;
  };

  std::vector<int> ranked;
  ranked.reserve(static_cast<size_t>(n_finite));
  for (int i = 0; i < n_families; ++i) {
    if (std::isfinite(oof_losses[i])) ranked.push_back(i);
  }
  std::stable_sort(ranked.begin(), ranked.end(), loss_less);

  std::vector<uint8_t> picked(static_cast<size_t>(n_families), 0u);
  std::vector<int32_t> selected;
  selected.reserve(static_cast<size_t>(eff_k));

  // 1. Always preserve the overall top floor(eff_k / 2) (at least 1) finite performers by OOF loss.
  const int core_k = std::max(1, eff_k / 2);
  for (int pos = 0; pos < core_k && static_cast<int>(selected.size()) < eff_k; ++pos) {
    const int idx = ranked[static_cast<size_t>(pos)];
    picked[static_cast<size_t>(idx)] = 1u;
    selected.push_back(static_cast<int32_t>(idx));
  }

  // 2. Best-effort archetype quotas (bounded by eff_k; exits immediately if a pass adds 0 members).
  if (archetype_ids != nullptr && min_per_archetype > 0 && static_cast<int>(selected.size()) < eff_k) {
    std::vector<int32_t> arch_order;
    std::vector<std::vector<int>> arch_members;
    std::vector<int> arch_picked_cnt;
    for (int idx : ranked) {
      const int32_t aid = archetype_ids[idx];
      size_t slot = arch_order.size();
      for (size_t s = 0; s < arch_order.size(); ++s) {
        if (arch_order[s] == aid) {
          slot = s;
          break;
        }
      }
      if (slot == arch_order.size()) {
        arch_order.push_back(aid);
        arch_members.emplace_back();
        arch_picked_cnt.push_back(0);
      }
      arch_members[slot].push_back(idx);
      if (picked[static_cast<size_t>(idx)] != 0u) {
        ++arch_picked_cnt[slot];
      }
    }
    const int max_quota = std::min(min_per_archetype, eff_k);
    for (int quota = 0; quota < max_quota && static_cast<int>(selected.size()) < eff_k; ++quota) {
      bool any_added = false;
      for (size_t s = 0; s < arch_order.size() && static_cast<int>(selected.size()) < eff_k; ++s) {
        if (arch_picked_cnt[s] > quota) continue;
        for (int idx : arch_members[s]) {
          if (picked[static_cast<size_t>(idx)] == 0u) {
            picked[static_cast<size_t>(idx)] = 1u;
            selected.push_back(static_cast<int32_t>(idx));
            ++arch_picked_cnt[s];
            any_added = true;
            break;
          }
        }
      }
      if (!any_added) break;
    }
  }

  // 3. Fill remaining slots up to eff_k strictly by lowest remaining OOF loss.
  for (int idx : ranked) {
    if (static_cast<int>(selected.size()) >= eff_k) break;
    if (picked[static_cast<size_t>(idx)] == 0u) {
      picked[static_cast<size_t>(idx)] = 1u;
      selected.push_back(static_cast<int32_t>(idx));
    }
  }

  std::sort(selected.begin(), selected.end());
  for (size_t i = 0; i < selected.size(); ++i) {
    out_selected_indices[i] = selected[i];
  }
  if (out_num_selected != nullptr) *out_num_selected = static_cast<int>(selected.size());
}

void ComputeSparseFeatureMask(const Dataset* ds,
                              double max_missing_rate,
                              int min_keep_features,
                              int feature_limit,
                              uint8_t* out_mask,
                              int* out_num_pruned,
                              double* out_pruned_ratio) {
  ComputeSparseFeatureMaskEx(ds, max_missing_rate, /*gain_missing_threshold=*/1.0,
                             /*min_oof_gain=*/0.0, /*labels=*/nullptr, /*num_classes=*/1,
                             min_keep_features, feature_limit, out_mask, out_num_pruned, out_pruned_ratio);
}

void ComputeSparseFeatureMaskEx(const Dataset* ds,
                                double max_missing_rate,
                                double gain_missing_threshold,
                                double min_oof_gain,
                                const float* labels,
                                int num_classes,
                                int min_keep_features,
                                int feature_limit,
                                uint8_t* out_mask,
                                int* out_num_pruned,
                                double* out_pruned_ratio) {
  CHECK_NOTNULL(ds);
  CHECK_NOTNULL(out_mask);
  if (!std::isfinite(max_missing_rate) || max_missing_rate <= 0.0 || max_missing_rate > 1.0) {
    Log::Fatal("ComputeSparseFeatureMask: max_missing_rate must be finite and in (0, 1], got %g", max_missing_rate);
  }
  if (!std::isfinite(gain_missing_threshold) || gain_missing_threshold < 0.0 || gain_missing_threshold > 1.0) {
    Log::Fatal("ComputeSparseFeatureMask: gain_missing_threshold must be finite and in [0, 1], got %g",
               gain_missing_threshold);
  }
  if (!std::isfinite(min_oof_gain) || min_oof_gain < 0.0) {
    Log::Fatal("ComputeSparseFeatureMask: min_oof_gain must be finite and >= 0, got %g", min_oof_gain);
  }
  if (min_keep_features < 0) {
    Log::Fatal("ComputeSparseFeatureMask: min_keep_features must be >= 0, got %d", min_keep_features);
  }
  if (feature_limit < 0) {
    Log::Fatal("ComputeSparseFeatureMask: feature_limit must be >= 0, got %d", feature_limit);
  }
  if (labels != nullptr && (num_classes < 1 || num_classes > 64)) {
    Log::Fatal("ComputeSparseFeatureMask: num_classes must lie in [1, 64] when labels are provided, got %d",
               num_classes);
  }
  const int n_total = ds->num_total_features();
  const data_size_t num_data = ds->num_data();
  for (int f = 0; f < n_total; ++f) {
    out_mask[f] = 1u;
  }
  const int limit = (feature_limit > 0 && feature_limit < n_total) ? feature_limit : n_total;
  if (limit <= 0 || num_data <= 0) {
    if (out_num_pruned != nullptr) *out_num_pruned = 0;
    if (out_pruned_ratio != nullptr) *out_pruned_ratio = 0.0;
    return;
  }

  const bool do_gain_screen =
      (labels != nullptr && num_data >= 100 && gain_missing_threshold < max_missing_rate);

  // Hash-mixed deterministic 2-fold assignment (immune to alternating/sorted label orderings).
  auto split_half = [](data_size_t i) -> int {
    uint64_t x = (static_cast<uint64_t>(i) + 1ULL) * 0x9e3779b97f4a7c15ULL;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return static_cast<int>(x & 1ULL);
  };
  auto parse_mc_label = [num_classes](float raw_y) -> int {
    const double yv = static_cast<double>(raw_y);
    if (!std::isfinite(yv) || yv < 0.0 || yv >= static_cast<double>(num_classes) || std::floor(yv) != yv) {
      return -1;
    }
    return static_cast<int>(yv);
  };

  // Precompute global target baseline stats for 2-fold OOF 1-feature histogram screening.
  double y_mean_h[2] = {0.0, 0.0};
  double y_var_tot = 0.0;
  std::vector<double> mc_prior_h;
  double mc_brier_tot = 0.0;
  if (do_gain_screen) {
    if (num_classes == 1) {
      double s0 = 0.0, s1 = 0.0;
      int64_t c0 = 0, c1 = 0;
      for (data_size_t i = 0; i < num_data; ++i) {
        const double yv = static_cast<double>(labels[i]);
        if (!std::isfinite(yv)) continue;
        if (split_half(i) == 0) {
          s0 += yv;
          ++c0;
        } else {
          s1 += yv;
          ++c1;
        }
      }
      y_mean_h[0] = (c0 > 0) ? (s0 / static_cast<double>(c0)) : 0.0;
      y_mean_h[1] = (c1 > 0) ? (s1 / static_cast<double>(c1)) : 0.0;
      for (data_size_t i = 0; i < num_data; ++i) {
        const double yv = static_cast<double>(labels[i]);
        if (!std::isfinite(yv)) continue;
        const double mu_tr = y_mean_h[split_half(i) ^ 1];
        const double d = yv - mu_tr;
        y_var_tot += d * d;
      }
    } else {
      mc_prior_h.assign(static_cast<size_t>(2 * num_classes), 0.0);
      int64_t ch[2] = {0, 0};
      for (data_size_t i = 0; i < num_data; ++i) {
        const int c = parse_mc_label(labels[i]);
        if (c < 0) continue;
        const int h = split_half(i);
        mc_prior_h[static_cast<size_t>(h * num_classes + c)] += 1.0;
        ++ch[h];
      }
      for (int h = 0; h < 2; ++h) {
        const double denom = (ch[h] > 0) ? static_cast<double>(ch[h]) : 1.0;
        for (int c = 0; c < num_classes; ++c) {
          mc_prior_h[static_cast<size_t>(h * num_classes + c)] /= denom;
        }
      }
      for (data_size_t i = 0; i < num_data; ++i) {
        const int c = parse_mc_label(labels[i]);
        if (c < 0) continue;
        const int tr_h = split_half(i) ^ 1;
        for (int k = 0; k < num_classes; ++k) {
          const double p = mc_prior_h[static_cast<size_t>(tr_h * num_classes + k)];
          const double t = (k == c) ? 1.0 : 0.0;
          const double d = t - p;
          mc_brier_tot += d * d;
        }
      }
    }
  }

  std::vector<double> missing_rates(static_cast<size_t>(limit), 0.0);
  std::vector<double> oof_gains(static_cast<size_t>(limit), 1.0);
  std::vector<uint8_t> is_trivial(static_cast<size_t>(limit), 0u);
  std::vector<uint8_t> is_active(static_cast<size_t>(limit), 0u);
  const int nthreads = (limit >= 16 && num_data >= 256) ? std::max(1, OMP_NUM_THREADS()) : 1;
  (void)nthreads;

  OMP_INIT_EX();
  #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 4)
  for (int f = 0; f < limit; ++f) {
    OMP_LOOP_EX_BEGIN();
    const int inner_f = ds->InnerFeatureIndex(f);
    if (inner_f < 0) {
      is_trivial[static_cast<size_t>(f)] = 1u;
      missing_rates[static_cast<size_t>(f)] = 2.0;
      oof_gains[static_cast<size_t>(f)] = -1.0;
      continue;
    }
    const BinMapper* mapper = ds->FeatureBinMapper(inner_f);
    if (mapper == nullptr || mapper->is_trivial() || mapper->num_bin() <= 1) {
      is_trivial[static_cast<size_t>(f)] = 1u;
      missing_rates[static_cast<size_t>(f)] = 2.0;
      oof_gains[static_cast<size_t>(f)] = -1.0;
      continue;
    }
    is_active[static_cast<size_t>(f)] = 1u;
    const MissingType mtype = mapper->missing_type();
    const bool has_missing_bin = (mtype == MissingType::NaN || mtype == MissingType::Zero);
    uint32_t missing_bin = 0u;
    if (mtype == MissingType::NaN) {
      missing_bin =
          (mapper->bin_type() == BinType::CategoricalBin) ? 0u : static_cast<uint32_t>(mapper->num_bin() - 1);
    } else if (mtype == MissingType::Zero) {
      missing_bin = mapper->GetDefaultBin();
    }
    std::unique_ptr<BinIterator> it(ds->FeatureIterator(inner_f));
    it->Reset(0);
    const uint32_t first_bin = it->Get(0);
    bool all_same = true;
    int64_t miss_cnt = (has_missing_bin && first_bin == missing_bin) ? 1 : 0;
    for (data_size_t i = 1; i < num_data; ++i) {
      const uint32_t b = it->Get(i);
      if (b != first_bin) {
        all_same = false;
        if (!has_missing_bin) {
          break;
        }
      }
      if (has_missing_bin && b == missing_bin) {
        ++miss_cnt;
      }
    }
    if (all_same) {
      is_trivial[static_cast<size_t>(f)] = 1u;
      missing_rates[static_cast<size_t>(f)] = 2.0;
      oof_gains[static_cast<size_t>(f)] = -1.0;
      continue;
    }
    const double mr = has_missing_bin ? (static_cast<double>(miss_cnt) / static_cast<double>(num_data)) : 0.0;
    missing_rates[static_cast<size_t>(f)] = mr;
    if (mr >= max_missing_rate) {
      // Unscored ultra-sparse column ranks strictly below screened moderately-sparse columns during min_keep restoration.
      oof_gains[static_cast<size_t>(f)] = -0.5;
    }

    if (do_gain_screen && mr >= gain_missing_threshold && mr < max_missing_rate) {
      const int raw_nbins = mapper->num_bin();
      const bool is_cat = (mapper->bin_type() == BinType::CategoricalBin);
      // Fold wide numeric bins into <= 32 buckets; keep categorical bins up to 256 (hash overflow buckets).
      // Reserve dedicated bucket `nb` exclusively for `missing_bin` so missingness signal is never blurred.
      const int nb = is_cat ? std::min(raw_nbins, 256) : std::min(raw_nbins, 32);
      const int nb_tot = nb + 1;
      auto map_bucket = [&](uint32_t raw_b) -> int {
        if (has_missing_bin && raw_b == missing_bin) {
          return nb;
        }
        const int b = is_cat ? static_cast<int>(raw_b % static_cast<uint32_t>(nb))
                             : static_cast<int>((static_cast<uint64_t>(raw_b) * static_cast<uint64_t>(nb)) /
                                                static_cast<uint64_t>(std::max(1, raw_nbins)));
        return std::min(b, nb - 1);
      };
      constexpr double kPrior = 20.0;
      it->Reset(0);
      if (num_classes == 1 && y_var_tot > 1e-12) {
        std::vector<double> sum_y(static_cast<size_t>(2 * nb_tot), 0.0);
        std::vector<double> cnt_y(static_cast<size_t>(2 * nb_tot), 0.0);
        for (data_size_t i = 0; i < num_data; ++i) {
          const uint32_t raw_b = it->Get(i);
          const double yv = static_cast<double>(labels[i]);
          if (!std::isfinite(yv)) continue;
          const int bb = map_bucket(raw_b);
          const size_t slot = static_cast<size_t>(split_half(i) * nb_tot + bb);
          sum_y[slot] += yv;
          cnt_y[slot] += 1.0;
        }
        it->Reset(0);
        double sse = 0.0;
        for (data_size_t i = 0; i < num_data; ++i) {
          const uint32_t raw_b = it->Get(i);
          const double yv = static_cast<double>(labels[i]);
          if (!std::isfinite(yv)) continue;
          const int bb = map_bucket(raw_b);
          const int tr_h = split_half(i) ^ 1;
          const size_t slot = static_cast<size_t>(tr_h * nb_tot + bb);
          const double pred = (sum_y[slot] + kPrior * y_mean_h[tr_h]) / (cnt_y[slot] + kPrior);
          const double d = yv - pred;
          sse += d * d;
        }
        oof_gains[static_cast<size_t>(f)] = (y_var_tot - sse) / y_var_tot;
      } else if (num_classes > 1 && mc_brier_tot > 1e-12) {
        std::vector<double> cnt_bc(static_cast<size_t>(2 * nb_tot * num_classes), 0.0);
        std::vector<double> cnt_b(static_cast<size_t>(2 * nb_tot), 0.0);
        for (data_size_t i = 0; i < num_data; ++i) {
          const uint32_t raw_b = it->Get(i);
          const int c = parse_mc_label(labels[i]);
          if (c < 0) continue;
          const int bb = map_bucket(raw_b);
          const int h = split_half(i);
          cnt_b[static_cast<size_t>(h * nb_tot + bb)] += 1.0;
          cnt_bc[static_cast<size_t>((h * nb_tot + bb) * num_classes + c)] += 1.0;
        }
        it->Reset(0);
        double brier = 0.0;
        for (data_size_t i = 0; i < num_data; ++i) {
          const uint32_t raw_b = it->Get(i);
          const int c = parse_mc_label(labels[i]);
          if (c < 0) continue;
          const int bb = map_bucket(raw_b);
          const int tr_h = split_half(i) ^ 1;
          const double denom = cnt_b[static_cast<size_t>(tr_h * nb_tot + bb)] + kPrior;
          for (int k = 0; k < num_classes; ++k) {
            const double p = (cnt_bc[static_cast<size_t>((tr_h * nb_tot + bb) * num_classes + k)] +
                              kPrior * mc_prior_h[static_cast<size_t>(tr_h * num_classes + k)]) /
                             denom;
            const double d = ((k == c) ? 1.0 : 0.0) - p;
            brier += d * d;
          }
        }
        oof_gains[static_cast<size_t>(f)] = (mc_brier_tot - brier) / mc_brier_tot;
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  int kept = 0;
  for (int f = 0; f < limit; ++f) {
    const double mr = missing_rates[static_cast<size_t>(f)];
    const bool prune_by_miss = (is_trivial[static_cast<size_t>(f)] != 0u || mr >= max_missing_rate);
    const bool prune_by_gain =
        (do_gain_screen && mr >= gain_missing_threshold && oof_gains[static_cast<size_t>(f)] <= min_oof_gain);
    if (prune_by_miss || prune_by_gain) {
      out_mask[f] = 0u;
    } else {
      out_mask[f] = 1u;
      ++kept;
    }
  }

  const int target_keep = std::min(min_keep_features, limit);
  if (kept < target_keep) {
    std::vector<int> order(static_cast<size_t>(limit));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      if (is_trivial[static_cast<size_t>(a)] != is_trivial[static_cast<size_t>(b)]) {
        return is_trivial[static_cast<size_t>(a)] < is_trivial[static_cast<size_t>(b)];
      }
      const bool ultra_a = (missing_rates[static_cast<size_t>(a)] >= max_missing_rate);
      const bool ultra_b = (missing_rates[static_cast<size_t>(b)] >= max_missing_rate);
      if (ultra_a != ultra_b) {
        return !ultra_a;
      }
      if (oof_gains[static_cast<size_t>(a)] != oof_gains[static_cast<size_t>(b)]) {
        return oof_gains[static_cast<size_t>(a)] > oof_gains[static_cast<size_t>(b)];
      }
      return missing_rates[static_cast<size_t>(a)] < missing_rates[static_cast<size_t>(b)];
    });
    for (int idx = 0; idx < limit && kept < target_keep; ++idx) {
      const int f = order[static_cast<size_t>(idx)];
      if (out_mask[f] == 0u) {
        out_mask[f] = 1u;
        ++kept;
      }
    }
  }

  int active_total = 0;
  int active_pruned = 0;
  for (int f = 0; f < limit; ++f) {
    if (is_active[static_cast<size_t>(f)] != 0u) {
      ++active_total;
      if (out_mask[f] == 0u) {
        ++active_pruned;
      }
    }
  }
  if (out_num_pruned != nullptr) *out_num_pruned = active_pruned;
  if (out_pruned_ratio != nullptr) {
    *out_pruned_ratio = (active_total > 0) ? (static_cast<double>(active_pruned) / static_cast<double>(active_total))
                                           : 0.0;
  }
}

std::string SparsePrunedFamiliesJSON(const std::string& task,
                                     const std::string& preset,
                                     bool include_imbalanced,
                                     int64_t n_rows,
                                     int nfold,
                                     int64_t min_class_count,
                                     int default_num_boost_round,
                                     int default_early_stopping_rounds,
                                     const std::string& device_type) {
  if (task != "binary" && task != "regression" && task != "multiclass") {
    Log::Fatal("SparsePrunedFamiliesJSON: unknown task '%s' (expected binary, regression or multiclass)", task.c_str());
  }
  if (!IsValidPreset(preset)) {
    Log::Fatal("SparsePrunedFamiliesJSON: unknown preset '%s' (expected fast, standard, automl, max or tabarena)",
               preset.c_str());
  }
  if (n_rows < 0) {
    Log::Fatal("SparsePrunedFamiliesJSON: n_rows must be >= 0, got %" PRId64, n_rows);
  }
  if (default_num_boost_round <= 0) {
    Log::Fatal("SparsePrunedFamiliesJSON: default_num_boost_round must be > 0, got %d", default_num_boost_round);
  }
  if (include_imbalanced && task != "binary") {
    Log::Fatal("SparsePrunedFamiliesJSON: include_imbalanced=true requires task='binary'");
  }
  const bool expand = (default_num_boost_round == 500 && default_early_stopping_rounds > 0);
  const int rounds = expand ? 1000 : -1;
  const auto all = RowMultPolicy::kAll;
  std::vector<Family> f;
  f.push_back({"gbdt_sparse_pruned",
               {Str("boosting", "gbdt"), Int("max_depth", 4), Int("num_leaves", 15), Num("learning_rate", 0.05),
                Int("min_data_in_leaf", 25), Num("min_sum_hessian_in_leaf", 1e-4), Num("feature_fraction", 0.60),
                Num("lambda_l1", 0.5), Num("lambda_l2", 5.0), Num("bagging_fraction", 0.80), Int("bagging_freq", 1)},
               all, 1.0, false, false, rounds, -1, "", true});
  if (include_imbalanced) {
    f.push_back({"gbdt_imb_sparse_reg",
                 {Str("boosting", "gbdt"), Int("max_depth", 3), Int("num_leaves", 7), Num("learning_rate", 0.05),
                  Int("min_data_in_leaf", 40), Num("min_sum_hessian_in_leaf", 1e-4), Num("feature_fraction", 0.50),
                  Num("lambda_l1", 1.0), Num("lambda_l2", 10.0), Num("bagging_fraction", 0.80), Int("bagging_freq", 1)},
                 all, 1.0, false, false, rounds, -1, "", true});
    const bool standard = (preset == "standard" || preset == "automl" || IsMaxPreset(preset));
    if (standard) {
      f.push_back({"oblivious_sparse_pruned",
                   {Str("boosting", "gbdt"), Str("tree_growth", "oblivious"), Int("max_depth", 5), Int("num_leaves", 32),
                    Num("learning_rate", 0.05), Int("min_data_in_leaf", 30), Num("min_sum_hessian_in_leaf", 1e-4),
                    Num("feature_fraction", 0.50), Num("lambda_l2", 10.0)},
                   all, 1.0, false, false, rounds, -1, "", true});
    }
  }
  // Scale min_data_in_leaf on small-N tables without appending a duplicate gbdt_small_n_fine family.
  if (n_rows > 0 && nfold >= 2) {
    const size_t n_before = f.size();
    ApplySmallNScaling(&f, n_rows, nfold, min_class_count, default_num_boost_round, default_early_stopping_rounds);
    if (f.size() > n_before) {
      f.resize(n_before);
    }
  }
  FilterFamiliesForDevice(&f, device_type);
  return SerializeFamiliesJSON(f);
}

std::string NoInteractionFamiliesJSON(const std::string& task,
                                      const std::string& preset,
                                      int64_t n_rows,
                                      int nfold,
                                      int64_t min_class_count,
                                      int default_num_boost_round,
                                      int default_early_stopping_rounds,
                                      const std::string& device_type) {
  if (task != "binary" && task != "regression" && task != "multiclass") {
    Log::Fatal("NoInteractionFamiliesJSON: unknown task '%s' (expected binary, regression or multiclass)",
               task.c_str());
  }
  if (!IsValidPreset(preset)) {
    Log::Fatal("NoInteractionFamiliesJSON: unknown preset '%s' (expected fast, standard, automl, max or tabarena)",
               preset.c_str());
  }
  if (n_rows < 0) {
    Log::Fatal("NoInteractionFamiliesJSON: n_rows must be >= 0, got %" PRId64, n_rows);
  }
  if (nfold < 0) {
    Log::Fatal("NoInteractionFamiliesJSON: nfold must be >= 0, got %d", nfold);
  }
  if (min_class_count < 0 || (n_rows > 0 && min_class_count > n_rows)) {
    Log::Fatal("NoInteractionFamiliesJSON: min_class_count must be in [0, n_rows], got %" PRId64, min_class_count);
  }
  if (default_num_boost_round <= 0) {
    Log::Fatal("NoInteractionFamiliesJSON: default_num_boost_round must be > 0, got %d", default_num_boost_round);
  }
  const bool is_reg = (task == "regression");
  const bool is_fast = (preset == "fast");
  const bool expand = (default_num_boost_round == 500 && default_early_stopping_rounds > 0);
  const int rounds = expand ? (is_reg ? (is_fast ? 1000 : 2500) : 1000) : -1;
  const int es = (expand && is_reg && !is_fast && default_early_stopping_rounds == 50) ? 70 : -1;
  const auto all = RowMultPolicy::kAll;
  std::vector<Family> f;
  f.push_back({"gbdt_no_fi_reg",
               {Str("boosting", "gbdt"), Int("max_depth", 5), Int("num_leaves", 31), Num("learning_rate", 0.04),
                Int("min_data_in_leaf", 25), Num("min_sum_hessian_in_leaf", 1e-4), Num("feature_fraction", 0.75),
                Num("lambda_l1", 0.2), Num("lambda_l2", 3.0), Num("bagging_fraction", 0.85), Int("bagging_freq", 1)},
               all, 1.0, false, false, rounds, es, "", false, true});
  f.push_back({"et_gbdt_no_fi",
               {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 6), Int("num_leaves", 63),
                Num("learning_rate", 0.04), Int("min_data_in_leaf", 20), Num("min_sum_hessian_in_leaf", 1e-4),
                Num("feature_fraction", 0.75), Num("lambda_l2", 3.0), Num("bagging_fraction", 0.85),
                Int("bagging_freq", 1)},
               all, 1.0, false, false, rounds, es, "", false, true});
  if (n_rows > 0 && nfold >= 2) {
    const size_t n_before = f.size();
    ApplySmallNScaling(&f, n_rows, nfold, min_class_count, default_num_boost_round, default_early_stopping_rounds);
    if (f.size() > n_before) {
      f.resize(n_before);
    }
  }
  FilterFamiliesForDevice(&f, device_type);
  return SerializeFamiliesJSON(f);
}

std::string DiverseEnsembleFamiliesJSON(const std::string& task,
                                        const std::string& preset,
                                        bool has_categoricals,
                                        bool include_oblique,
                                        bool include_imbalanced,
                                        double na_rate) {
  return DiverseEnsembleFamiliesAdaptiveJSON(task, preset, has_categoricals, include_oblique, include_imbalanced, 0, 5,
                                             0, 500, 50, na_rate, false);
}

std::string LinearEnsembleFamiliesJSON(const std::string& task,
                                       const std::string& preset,
                                       int n_orig_num,
                                       int64_t n_rows,
                                       double na_rate,
                                       bool force) {
  if (task != "binary" && task != "regression") {
    return "[]";
  }
  const bool automl = (preset == "automl" || IsMaxPreset(preset));
  const bool standard = (preset == "standard" || automl);
  const bool auto_ok =
      standard && n_orig_num >= 2 && n_orig_num <= 64 && n_rows >= 200 && n_rows <= 250000 && na_rate < 0.30;
  if (!force && !auto_ok) {
    return "[]";
  }
  const auto all = RowMultPolicy::kAll;
  std::vector<Family> f = {
      {"gbdt_linear_d4",
       {Str("boosting", "gbdt"), Bool("linear_tree", true), Int("max_depth", 4), Int("num_leaves", 15),
        Num("learning_rate", 0.05), Num("linear_lambda", 10.0), Num("feature_fraction", 0.8),
        Int("min_data_in_leaf", 35), Num("lambda_l2", 5.0)},
       all, 1.0, false, false, -1, -1},
  };
  if (automl) {
    f.push_back({"gbdt_linear_d6",
                 {Str("boosting", "gbdt"), Bool("linear_tree", true), Int("max_depth", 6), Int("num_leaves", 31),
                  Num("learning_rate", 0.04), Num("linear_lambda", 20.0), Num("feature_fraction", 0.75),
                  Int("min_data_in_leaf", 50), Num("lambda_l2", 10.0)},
                 all, 1.0, false, false, -1, -1});
  }
  if (task == "regression" && automl) {
    // GPU/CPU Split-Time Piecewise-Linear Trees (GBDT-PL): respects ensemble round & patience budget.
    f.push_back({"gbdt_pl_d4",
                 {Str("boosting", "gbdt"), Bool("linear_tree", true), Bool("linear_split_gain", true),
                  Int("linear_pl_max_features", 5), Int("max_depth", 4), Int("num_leaves", 15),
                  Num("learning_rate", 0.06), Num("linear_lambda", 5.0), Num("feature_fraction", 0.85),
                  Int("min_data_in_leaf", 25), Num("lambda_l2", 3.0)},
                 all, 1.0, false, false, -1, -1});
  }
  return SerializeFamiliesJSON(f);
}

std::string SparseObliqueFamiliesJSON(const std::string& task,
                                      const std::string& preset,
                                      bool has_categoricals,
                                      int n_orig_num,
                                      int64_t n_rows,
                                      int num_class,
                                      int nfold,
                                      int64_t min_class_count,
                                      int default_num_boost_round,
                                      int default_early_stopping_rounds,
                                      bool force) {
  if (task != "binary" && task != "regression" && task != "multiclass") {
    Log::Fatal("SparseObliqueFamiliesJSON: unknown task '%s' (expected binary, regression or multiclass)",
               task.c_str());
  }
  if (!IsValidPreset(preset)) {
    Log::Fatal("SparseObliqueFamiliesJSON: unknown preset '%s' (expected fast, standard, automl, max or tabarena)",
               preset.c_str());
  }
  if (n_orig_num < 0 || n_rows < 0 || num_class < 1 || nfold < 0) {
    Log::Fatal("SparseObliqueFamiliesJSON: invalid shape parameters (n_orig_num=%d, n_rows=%" PRId64
               ", num_class=%d, nfold=%d)",
               n_orig_num, n_rows, num_class, nfold);
  }
  if (task == "multiclass" && num_class < 2) {
    Log::Fatal("SparseObliqueFamiliesJSON: task='multiclass' requires num_class >= 2, got %d", num_class);
  }
  if (min_class_count < 0 || (n_rows > 0 && min_class_count > n_rows)) {
    Log::Fatal("SparseObliqueFamiliesJSON: min_class_count must be in [0, n_rows], got %" PRId64, min_class_count);
  }
  if (default_num_boost_round <= 0) {
    Log::Fatal("SparseObliqueFamiliesJSON: default_num_boost_round must be > 0, got %d", default_num_boost_round);
  }
  if (has_categoricals || n_orig_num < 2) {
    return "[]";
  }
  const bool automl = (preset == "automl" || IsMaxPreset(preset));
  const bool standard = (preset == "standard" || automl);
  const int64_t max_rows = automl ? 30000 : 15000;
  const bool auto_ok = standard && n_orig_num <= 64 && n_rows >= 100 && n_rows <= max_rows && num_class <= 16;
  if (!force && !auto_ok) {
    return "[]";
  }
  const bool use_default_budget = (default_num_boost_round == 500 && default_early_stopping_rounds > 0);
  const int rounds_mhld = use_default_budget ? 400 : -1;
  const int rounds_pure = use_default_budget ? 350 : -1;
  const int es = (use_default_budget && default_early_stopping_rounds == 50) ? 35 : -1;
  const auto all = RowMultPolicy::kAll;
  std::vector<Family> f;
  // Compact fast random sparse oblique + per-node supervised MHLD + adaptive exact/histogram splits.
  f.push_back({"gbdt_sparse_oblique_mhld",
               {Str("boosting", "gbdt"), Str("split_axis", "sparse_oblique"),
                Str("sparse_oblique_weights", "continuous"), Bool("sparse_oblique_mhld", true),
                Str("sparse_oblique_split_mode", "adaptive"), Int("sparse_oblique_exact_threshold", 256),
                Int("sparse_oblique_max_num_projections", 64), Int("sparse_oblique_mhld_max_features", 16),
                Int("max_depth", 5), Int("num_leaves", 31), Num("learning_rate", 0.06), Int("min_data_in_leaf", 15),
                Num("min_sum_hessian_in_leaf", 1e-4), Num("lambda_l2", 2.0), Num("bagging_fraction", 0.85),
                Int("bagging_freq", 1)},
               all, 1.0, false, false, rounds_mhld, es});
  if (automl) {
    // Pure supervised MHLD + Fisher oblique splits with axis-aligned fallback and stronger regularization.
    f.push_back({"gbdt_mhld_pure",
                 {Str("boosting", "gbdt"), Str("split_axis", "sparse_oblique"),
                  Str("sparse_oblique_weights", "mhld"), Str("sparse_oblique_split_mode", "adaptive"),
                  Int("sparse_oblique_exact_threshold", 256), Int("sparse_oblique_mhld_max_features", 16),
                  Int("max_depth", 5), Int("num_leaves", 31), Num("learning_rate", 0.06),
                  Int("min_data_in_leaf", 20), Num("min_sum_hessian_in_leaf", 1e-4), Num("lambda_l2", 3.0),
                  Num("bagging_fraction", 0.85), Int("bagging_freq", 1)},
                 all, 1.0, false, false, rounds_pure, es});
  }
  if (n_rows > 0 && nfold >= 2) {
    const size_t n_before = f.size();
    std::vector<int> saved_rounds;
    saved_rounds.reserve(n_before);
    for (const auto& fam : f) saved_rounds.push_back(fam.num_boost_round);
    ApplySmallNScaling(&f, n_rows, nfold, min_class_count, default_num_boost_round, default_early_stopping_rounds);
    if (f.size() > n_before) {
      f.resize(n_before);
    }
    // Preserve compact MHLD round budgets so small-N scaling only adapts min_data_in_leaf.
    for (size_t i = 0; i < n_before; ++i) {
      f[i].num_boost_round = saved_rounds[i];
    }
  }
  return SerializeFamiliesJSON(f);
}

std::string NeuralEnsembleConfigsJSON(const std::string& task,
                                      const std::string& preset,
                                      int64_t n_rows,
                                      int n_num,
                                      int n_cat,
                                      bool is_cuda,
                                      int default_k_members,
                                      int default_hidden_dim,
                                      int default_max_epochs) {
  if (task != "binary" && task != "regression" && task != "multiclass") {
    Log::Fatal("NeuralEnsembleConfigsJSON: unknown task '%s' (expected binary, regression or multiclass)",
               task.c_str());
  }
  if (!IsValidPreset(preset)) {
    Log::Fatal("NeuralEnsembleConfigsJSON: unknown preset '%s' (expected fast, standard, automl, max or tabarena)",
               preset.c_str());
  }
  if (n_rows < 0 || n_num < 0 || n_cat < 0) {
    Log::Fatal("NeuralEnsembleConfigsJSON: invalid shape (n_rows=%" PRId64 ", n_num=%d, n_cat=%d)",
               n_rows, n_num, n_cat);
  }
  if (default_k_members < 1 || default_k_members > 16) {
    Log::Fatal("NeuralEnsembleConfigsJSON: default_k_members must lie in [1, 16], got %d", default_k_members);
  }
  if (default_hidden_dim != 0 && (default_hidden_dim < 16 || default_hidden_dim > 512)) {
    Log::Fatal("NeuralEnsembleConfigsJSON: default_hidden_dim must be 0 or in [16, 512], got %d", default_hidden_dim);
  }
  if (default_max_epochs < 1 || default_max_epochs > 1000) {
    Log::Fatal("NeuralEnsembleConfigsJSON: default_max_epochs must lie in [1, 1000], got %d", default_max_epochs);
  }

  struct NeuralCfg {
    const char* name;
    int k_members;
    int hidden_dim;
    int max_epochs;
    int patience;
    double learning_rate;
    double weight_decay;
    double dropout;
  };
  std::vector<NeuralCfg> cfgs;
  cfgs.push_back({"tabm_neural", default_k_members, default_hidden_dim, default_max_epochs, 16, 2e-3, 1e-3, 0.10});

  const bool user_overrode = (default_k_members != 8 || default_hidden_dim != 0 || default_max_epochs != 120);
  const int64_t n_total_cols = static_cast<int64_t>(n_num) + static_cast<int64_t>(n_cat);
  if (IsMaxPreset(preset) && !user_overrode) {
    if (is_cuda || n_rows <= 2000) {
      const int reg_hidden = (n_rows < 1500) ? 128 : 160;
      const int reg_epochs = (n_rows <= 40000) ? 140 : 100;
      cfgs.push_back({"tabm_regularized", 16, reg_hidden, reg_epochs, 20, 1.5e-3, 3e-3, 0.28});
    }
    const bool allow_wide = is_cuda && ((task == "regression" && n_rows <= 50000 && n_total_cols <= 250) ||
                                        (task != "regression" && n_rows <= 25000 && n_total_cols <= 120));
    if (allow_wide) {
      const bool is_reg = (task == "regression");
      cfgs.push_back({"tabm_wide", 16, 256, is_reg ? 240 : 180, is_reg ? 28 : 22, 2.5e-3, is_reg ? 1e-4 : 3e-4,
                      is_reg ? 0.02 : 0.05});
    }
  }

  std::ostringstream os;
  os.precision(9);
  os << "[";
  for (size_t i = 0; i < cfgs.size(); ++i) {
    const auto& c = cfgs[i];
    os << (i ? "," : "") << "{\"name\":\"" << c.name << "\",\"k_members\":" << c.k_members
       << ",\"hidden_dim\":" << c.hidden_dim << ",\"max_epochs\":" << c.max_epochs
       << ",\"patience\":" << c.patience << ",\"learning_rate\":" << c.learning_rate
       << ",\"weight_decay\":" << c.weight_decay << ",\"dropout\":" << c.dropout << "}";
  }
  os << "]";
  return os.str();
}

RegressionTargetProfile ComputeRegressionTargetProfile(const float* y, int64_t n_rows) {
  if (n_rows < 0) {
    Log::Fatal("ComputeRegressionTargetProfile: n_rows must be >= 0, got %" PRId64, n_rows);
  }
  RegressionTargetProfile prof;
  if (n_rows == 0) {
    return prof;
  }
  CHECK_NOTNULL(y);
  double y_min = static_cast<double>(y[0]);
  double y_max = y_min;
  double sum = 0.0;
  for (int64_t i = 0; i < n_rows; ++i) {
    const double v = static_cast<double>(y[i]);
    if (!std::isfinite(v)) {
      Log::Fatal("ComputeRegressionTargetProfile: non-finite target value at index %" PRId64, i);
    }
    if (v < y_min) y_min = v;
    if (v > y_max) y_max = v;
    sum += v;
  }
  prof.y_min = y_min;
  prof.y_max = y_max;
  if (n_rows < 2 || y_max <= y_min) {
    prof.skewness = 0.0;
    prof.huber_alpha = 1.0;
    return prof;
  }
  const double mean = sum / static_cast<double>(n_rows);
  double m2 = 0.0;
  double m3 = 0.0;
  for (int64_t i = 0; i < n_rows; ++i) {
    const double d = static_cast<double>(y[i]) - mean;
    const double d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
  }
  const double var = m2 / static_cast<double>(n_rows);
  if (!(var > 0.0) || !std::isfinite(var)) {
    prof.skewness = 0.0;
    prof.huber_alpha = 1.0;
    return prof;
  }
  const double std_dev = std::sqrt(var);
  // Compute robust MAD-based Huber delta (1.345 * MAD / 0.6745) in O(n), falling back to 1.35 * std_dev.
  std::vector<double> tmp(static_cast<size_t>(n_rows));
  for (int64_t i = 0; i < n_rows; ++i) {
    tmp[static_cast<size_t>(i)] = static_cast<double>(y[i]);
  }
  const size_t mid = static_cast<size_t>(n_rows) / 2;
  std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(mid), tmp.end());
  double med = tmp[mid];
  if ((n_rows % 2) == 0) {
    const double left_max = *std::max_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(mid));
    med = 0.5 * (med + left_max);
  }
  for (int64_t i = 0; i < n_rows; ++i) {
    tmp[static_cast<size_t>(i)] = std::fabs(static_cast<double>(y[i]) - med);
  }
  std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(mid), tmp.end());
  double mad = tmp[mid];
  if ((n_rows % 2) == 0) {
    const double left_max = *std::max_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(mid));
    mad = 0.5 * (mad + left_max);
  }
  const double robust_sigma = (mad > 0.0 && std::isfinite(mad)) ? (mad / 0.67448975) : std_dev;
  prof.huber_alpha = std::max(1e-6, 1.345 * robust_sigma);
  if (n_rows < 3) {
    prof.skewness = 0.0;
    return prof;
  }
  const double skew = (m3 / static_cast<double>(n_rows)) / (std_dev * std_dev * std_dev);
  prof.skewness = std::isfinite(skew) ? skew : 0.0;
  if (n_rows >= 30) {
    prof.recommend_log1p = (y_min >= 0.0 && prof.skewness > 1.0);
    prof.recommend_huber = (std::fabs(prof.skewness) > 1.5);
  }
  return prof;
}

std::string SkewedRegressionFamiliesJSON(const std::string& preset,
                                         bool recommend_huber,
                                         bool recommend_log1p,
                                         bool include_oblique,
                                         double huber_alpha,
                                         int default_num_boost_round,
                                         int default_early_stopping_rounds) {
  if (!IsValidPreset(preset)) {
    Log::Fatal("SkewedRegressionFamiliesJSON: unknown preset '%s' (expected fast, standard, automl, max or tabarena)",
               preset.c_str());
  }
  if (default_num_boost_round <= 0) {
    Log::Fatal("SkewedRegressionFamiliesJSON: default_num_boost_round must be > 0, got %d",
               default_num_boost_round);
  }
  if (!std::isfinite(huber_alpha) || huber_alpha <= 0.0) {
    Log::Fatal("SkewedRegressionFamiliesJSON: huber_alpha must be finite and > 0, got %g", huber_alpha);
  }
  const bool automl = (preset == "automl" || IsMaxPreset(preset));
  const bool standard = (preset == "standard" || automl);
  const bool expand = (default_num_boost_round == 500 && default_early_stopping_rounds > 0);
  const int gbdt_rounds = expand ? (standard ? 2500 : 1000) : -1;
  const int gbdt_es = (expand && default_early_stopping_rounds == 50) ? (standard ? 75 : 60) : -1;
  const int huber_rounds = expand ? (standard ? 2000 : 1000) : -1;
  const auto all = RowMultPolicy::kAll;
  std::vector<Family> f;
  if (recommend_huber) {
    f.push_back({"gbdt_huber",
                 {Str("boosting", "gbdt"), Str("objective", "huber"), Num("alpha", huber_alpha), Int("max_depth", 7),
                  Int("num_leaves", 63), Num("learning_rate", 0.04), Num("feature_fraction", 0.75),
                  Int("min_data_in_leaf", 20), Num("lambda_l2", 3.0)},
                 all, 1.0, false, false, huber_rounds, gbdt_es, ""});
  }
  if (recommend_log1p) {
    f.push_back({"gbdt_log1p",
                 {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.03),
                  Num("feature_fraction", 0.7), Num("bagging_fraction", 0.85), Int("bagging_freq", 1),
                  Int("min_data_in_leaf", 20), Num("lambda_l2", 5.0)},
                 all, 1.0, false, false, gbdt_rounds, gbdt_es, "log1p"});
    if (standard) {
      f.push_back({"gbdt_log1p_deep",
                   {Str("boosting", "gbdt"), Int("max_depth", 10), Int("num_leaves", 255), Num("learning_rate", 0.025),
                    Num("feature_fraction", 0.7), Int("min_data_in_leaf", 10), Num("min_sum_hessian_in_leaf", 1e-4),
                    Num("lambda_l2", 5.0)},
                   all, 1.0, false, false, gbdt_rounds, gbdt_es, "log1p"});
      if (include_oblique) {
        f.push_back({"oblique_gbdt_log1p",
                     {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.03),
                      Num("feature_fraction", 0.65), Int("min_data_in_leaf", 20), Num("lambda_l2", 5.0)},
                     all, 1.0, false, true, gbdt_rounds, gbdt_es, "log1p"});
      }
    }
    if (automl) {
      f.push_back({"et_gbdt_log1p",
                   {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 9), Int("num_leaves", 127),
                    Num("learning_rate", 0.03), Num("feature_fraction", 0.75), Num("feature_fraction_bynode", 0.7),
                    Int("min_data_in_leaf", 10), Num("lambda_l2", 3.0)},
                   all, 1.0, false, false, gbdt_rounds, gbdt_es, "log1p"});
    }
  }
  return SerializeFamiliesJSON(f);
}

void ComputeDuanSmearingCV(const double* y_log,
                           const double* z_log_oof,
                           const uint8_t* fold_ids,
                           int64_t n_rows,
                           int nfold,
                           double* out_global_smearing,
                           double* out_oof_inverted,
                           double* out_z_min_clamp,
                           double* out_z_max_clamp) {
  if (n_rows < 2) {
    Log::Fatal("ComputeDuanSmearingCV: n_rows must be >= 2, got %" PRId64, n_rows);
  }
  if (nfold < 2 || nfold > 256 || static_cast<int64_t>(nfold) > n_rows) {
    Log::Fatal("ComputeDuanSmearingCV: nfold (%d) must be in [2, min(256, n_rows=%" PRId64 ")]", nfold, n_rows);
  }
  CHECK_NOTNULL(y_log);
  CHECK_NOTNULL(z_log_oof);
  CHECK_NOTNULL(fold_ids);
  CHECK_NOTNULL(out_global_smearing);
  CHECK_NOTNULL(out_oof_inverted);
  CHECK_NOTNULL(out_z_min_clamp);
  CHECK_NOTNULL(out_z_max_clamp);

  constexpr double kMaxResidual = 10.0;
  constexpr double kMaxZ = 650.0;
  const size_t F = static_cast<size_t>(nfold);
  std::vector<double> fold_exp_sum(F, 0.0);
  std::vector<int64_t> fold_cnt(F, 0);
  std::vector<double> fold_ymin(F, std::numeric_limits<double>::infinity());
  std::vector<double> fold_ymax(F, -std::numeric_limits<double>::infinity());

  for (int64_t i = 0; i < n_rows; ++i) {
    const double yl = y_log[i];
    const double zl = z_log_oof[i];
    if (!std::isfinite(yl) || !std::isfinite(zl)) {
      Log::Fatal("ComputeDuanSmearingCV: non-finite y_log or z_log_oof at index %" PRId64, i);
    }
    const int f = static_cast<int>(fold_ids[i]);
    if (f < 0 || f >= nfold) {
      Log::Fatal("ComputeDuanSmearingCV: fold_ids[%" PRId64 "]=%d out of [0, %d)", i, f, nfold);
    }
    const size_t fu = static_cast<size_t>(f);
    if (yl < fold_ymin[fu]) fold_ymin[fu] = yl;
    if (yl > fold_ymax[fu]) fold_ymax[fu] = yl;
    const double r = std::max(-kMaxResidual, std::min(kMaxResidual, yl - zl));
    fold_exp_sum[fu] += std::exp(r);
    fold_cnt[fu] += 1;
  }

  double total_exp_sum = 0.0;
  double global_ymin = std::numeric_limits<double>::infinity();
  double global_ymax = -std::numeric_limits<double>::infinity();
  for (size_t f = 0; f < F; ++f) {
    if (fold_cnt[f] <= 0 || fold_cnt[f] >= n_rows) {
      Log::Fatal("ComputeDuanSmearingCV: fold %zu has invalid row count %" PRId64 " (n_rows=%" PRId64 ")",
                 f, fold_cnt[f], n_rows);
    }
    total_exp_sum += fold_exp_sum[f];
    if (fold_ymin[f] < global_ymin) global_ymin = fold_ymin[f];
    if (fold_ymax[f] > global_ymax) global_ymax = fold_ymax[f];
  }

  auto make_z_lo = [](double ymin) { return (ymin >= 0.0) ? std::max(0.0, ymin - 2.0) : (ymin - 2.0); };
  auto make_z_hi = [kMaxZ](double ymax) { return std::min(kMaxZ, ymax + 2.0); };

  *out_global_smearing = total_exp_sum / static_cast<double>(n_rows);
  *out_z_min_clamp = make_z_lo(global_ymin);
  *out_z_max_clamp = make_z_hi(global_ymax);

  // Sum complementary folds directly (zero subtraction cancellation, zero held-out clamp leakage).
  std::vector<double> oof_smearing(F, 1.0);
  std::vector<double> oof_zlo(F, 0.0);
  std::vector<double> oof_zhi(F, kMaxZ);
  for (size_t f = 0; f < F; ++f) {
    double other_sum = 0.0;
    int64_t other_cnt = 0;
    double other_ymin = std::numeric_limits<double>::infinity();
    double other_ymax = -std::numeric_limits<double>::infinity();
    for (size_t g = 0; g < F; ++g) {
      if (g == f) continue;
      other_sum += fold_exp_sum[g];
      other_cnt += fold_cnt[g];
      if (fold_ymin[g] < other_ymin) other_ymin = fold_ymin[g];
      if (fold_ymax[g] > other_ymax) other_ymax = fold_ymax[g];
    }
    oof_smearing[f] = other_sum / static_cast<double>(other_cnt);
    oof_zlo[f] = make_z_lo(other_ymin);
    oof_zhi[f] = make_z_hi(other_ymax);
  }

  for (int64_t i = 0; i < n_rows; ++i) {
    const size_t fu = static_cast<size_t>(fold_ids[i]);
    const double zc = std::max(oof_zlo[fu], std::min(oof_zhi[fu], z_log_oof[i]));
    out_oof_inverted[i] = std::exp(zc) * oof_smearing[fu] - 1.0;
  }
}

}  // namespace Falcata
