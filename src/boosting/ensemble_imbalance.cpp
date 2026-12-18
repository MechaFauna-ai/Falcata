/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/utils/log.h>

#include <algorithm>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <Falcata/utils/row_mult.hpp>

#include "ensemble_imbalance.hpp"

namespace Falcata {

ImbalanceProfile ComputeImbalanceProfile(const float* labels, const float* weights, int64_t num_data,
                                         double threshold) {
  if (!(threshold > 0.0 && threshold <= 0.5)) {
    Log::Fatal("Imbalance threshold must lie in (0, 0.5], got %g", threshold);
  }
  double w_pos = 0.0;
  double w_neg = 0.0;
  for (int64_t i = 0; i < num_data; ++i) {
    const double w = weights != nullptr ? static_cast<double>(weights[i]) : 1.0;
    if (labels[i] > 0) {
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
  int num_boost_round;        // -1: ensemble default
  int early_stopping_rounds;  // -1: ensemble default
};

std::vector<Param> Concat(std::vector<Param> a, const std::vector<Param>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

std::vector<Param> GbdtBalanced() {
  return {Str("boosting", "gbdt"), Int("max_depth", 6), Int("num_leaves", 63), Num("learning_rate", 0.05),
          Num("feature_fraction", 0.75), Int("min_data_in_leaf", 20), Num("lambda_l2", 1.0)};
}

// Deep unconstrained binary random forest with Breiman log-odds leaves (as the standard rf_deep family).
std::vector<Param> RandomForest() {
  return {Str("boosting", "rf"), Int("max_depth", -1), Int("num_leaves", 1024), Num("bagging_fraction", 0.75),
          Int("bagging_freq", 1), Num("feature_fraction", 0.7), Num("feature_fraction_bynode", 0.5),
          Int("min_data_in_leaf", 5), Num("lambda_l2", 0.1), Bool("rf_breiman_leaves", true),
          Num("rf_leaf_smoothing", 2.0)};
}

std::vector<Family> Families(const std::string& preset) {
  const bool standard = preset == "standard" || preset == "automl";
  const bool automl = preset == "automl";
  if (preset != "fast" && !standard) {
    Log::Fatal("Unknown imbalanced ensemble preset '%s' (expected fast, standard or automl)", preset.c_str());
  }
  constexpr double kAuto = -1.0;
  const auto rus = RowMultPolicy::kBalancedRUS;
  const auto ros = RowMultPolicy::kBalancedROS;
  const auto all = RowMultPolicy::kAll;
  std::vector<Family> f = {
      {"gbdt_rus", GbdtBalanced(), rus, kAuto, false, -1, -1},
      {"gbdt_ros", GbdtBalanced(), ros, kAuto, false, -1, -1},
      {"gbdt_focal", Concat(GbdtBalanced(), {Str("objective", "focal"), Num("focal_gamma", 2.0)}), all, 1.0,
       false, -1, -1},
      // "Balanced Random Forest" (Chen, Liaw & Breiman 2004): RF on undersampled majority rows.
      {"rf_rus", RandomForest(), rus, kAuto, false, 250, 0},
  };
  if (standard) {
    f.push_back({"et_gbdt_rus",
                 {Str("boosting", "gbdt"), Bool("extra_trees", true), Int("max_depth", 7), Int("num_leaves", 63),
                  Num("learning_rate", 0.05), Num("feature_fraction", 0.8), Num("feature_fraction_bynode", 0.7),
                  Int("min_data_in_leaf", 15), Num("lambda_l2", 1.0)},
                 rus, kAuto, false, -1, -1});
    std::vector<Param> ert = RandomForest();
    for (auto& p : ert) {
      if (std::string(p.key) == "bagging_fraction") p = Num("bagging_fraction", 0.85);
      if (std::string(p.key) == "min_data_in_leaf") p = Int("min_data_in_leaf", 3);
    }
    ert.push_back(Bool("extra_trees", true));
    f.push_back({"ert_rus", ert, rus, kAuto, false, 300, 0});
    f.push_back({"gbdt_tomek_focal", Concat(GbdtBalanced(), {Str("objective", "focal"), Num("focal_gamma", 1.0)}),
                 all, 1.0, true, -1, -1});
    f.push_back({"gbdt_is_unbalance", Concat(GbdtBalanced(), {Bool("is_unbalance", true)}), all, 1.0, false, -1,
                 -1});
  }
  if (automl) {
    f.push_back({"gbdt_deep_rus",
                 {Str("boosting", "gbdt"), Int("max_depth", 10), Int("num_leaves", 255), Num("learning_rate", 0.03),
                  Num("feature_fraction", 0.65), Int("min_data_in_leaf", 30), Num("lambda_l2", 5.0)},
                 rus, kAuto, false, -1, -1});
    f.push_back({"gbdt_shallow_focal_rus",
                 {Str("boosting", "gbdt"), Str("objective", "focal"), Num("focal_gamma", 1.0), Int("max_depth", 4),
                  Int("num_leaves", 15), Num("learning_rate", 0.08), Num("feature_fraction", 0.8),
                  Int("min_data_in_leaf", 20), Num("lambda_l2", 1.0)},
                 rus, kAuto, false, -1, -1});
    f.push_back({"rf_ros", RandomForest(), ros, kAuto, false, 250, 0});
  }
  return f;
}

}  // namespace

std::string ImbalancedEnsembleFamiliesJSON(const std::string& preset) {
  std::ostringstream os;
  os.precision(17);
  os << "[";
  const std::vector<Family> fams = Families(preset);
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
       << ",\"num_boost_round\":" << fam.num_boost_round
       << ",\"early_stopping_rounds\":" << fam.early_stopping_rounds << "}";
  }
  os << "]";
  return os.str();
}

}  // namespace Falcata
