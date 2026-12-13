/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/utils/templates.hpp>

#include <Falcata/config.h>
#include <Falcata/utils/json11.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace Falcata {

namespace {

using json11_internal_lightgbm::Json;

constexpr int kMaxEnsembleRecipeMembers = 4096;

std::string ToLower(const char* s) {
  if (s == nullptr) {
    return "";
  }
  std::string out(s);
  for (char& ch : out) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return out;
}

struct DiverseProfile {
  int num_leaves;
  int max_depth;
  int min_data_in_leaf;
  double feature_fraction;
  double lambda_l2;
  bool extra_trees;
  double learning_rate;
};

struct EnsembleTemplateSpec {
  std::string name;
  int default_num_iterations;
  double default_subsample;
  Json::object base_params;
  std::vector<DiverseProfile> profiles;
};

const std::map<std::string, Json::object>& SingleTemplates() {
  static const std::map<std::string, Json::object> kSingle = {
      {"better_default@v1",
       Json::object{
           {"num_leaves", Json(63)},
           {"max_depth", Json(-1)},
           {"min_data_in_leaf", Json(20)},
           {"learning_rate", Json(0.05)},
           {"num_iterations", Json(300)},
           {"feature_fraction", Json(0.8)},
           {"bagging_fraction", Json(0.8)},
           {"bagging_freq", Json(1)},
           {"lambda_l2", Json(1.0)},
           {"cat_smooth", Json(10.0)},
           {"cat_l2", Json(10.0)},
       }},
      {"benchmark_rank1@v1",
       Json::object{
           {"num_leaves", Json(127)},
           {"max_depth", Json(-1)},
           {"min_data_in_leaf", Json(20)},
           {"learning_rate", Json(0.03)},
           {"num_iterations", Json(600)},
           {"feature_fraction", Json(0.7)},
           {"feature_fraction_bynode", Json(0.8)},
           {"bagging_fraction", Json(0.8)},
           {"bagging_freq", Json(1)},
           {"lambda_l1", Json(0.1)},
           {"lambda_l2", Json(5.0)},
           {"path_smooth", Json(10.0)},
           {"cat_smooth", Json(20.0)},
           {"cat_l2", Json(10.0)},
       }},
  };
  return kSingle;
}

const std::map<std::string, EnsembleTemplateSpec>& EnsembleTemplates() {
  static const std::map<std::string, EnsembleTemplateSpec> kEnsemble = {
      {"diverse_ensemble@v1",
       EnsembleTemplateSpec{
           "diverse_ensemble@v1",
           300,
           0.8,
           Json::object{
               {"learning_rate", Json(0.05)},
               {"cat_smooth", Json(15.0)},
               {"cat_l2", Json(10.0)},
               {"feature_pre_filter", Json(false)},
               {"verbosity", Json(-1)},
           },
           {
               // 0: Balanced standard GBDT (medium capacity, light regularization)
               {31, 6, 20, 0.85, 1.0, false, 0.05},
               // 1: Extremely randomized medium tree (strong split-threshold decorrelation)
               {63, 8, 15, 0.70, 1.0, true, 0.06},
               // 2: Deep high-capacity standard GBDT with strong L2 regularization
               {127, -1, 30, 0.75, 5.0, false, 0.04},
               // 3: Deep extremely randomized tree with narrow feature subsampling
               {127, 10, 25, 0.55, 3.0, true, 0.05},
               // 4: Shallow high-bias / low-variance compact GBDT
               {15, 5, 40, 0.90, 2.0, false, 0.07},
               // 5: Heavily L2-regularized smooth GBDT
               {63, 7, 50, 0.65, 15.0, false, 0.04},
               // 6: High-capacity extra_trees with strong regularization
               {255, -1, 40, 0.60, 10.0, true, 0.05},
               // 7: Medium standard GBDT with narrow column subsampling
               {63, 8, 20, 0.50, 5.0, false, 0.05},
           },
       }},
  };
  return kEnsemble;
}

void ApplyTaskParams(const char* task, int num_class, Json::object* out) {
  const std::string t = ToLower((task != nullptr && task[0] != '\0') ? task : "binary");
  if (t == "binary") {
    if (num_class > 0 && num_class != 1) {
      Log::Fatal("task='binary' expects num_class=None or 1, got %d", num_class);
    }
    (*out)["objective"] = Json("binary");
    return;
  }
  if (t == "focal") {
    if (num_class > 0 && num_class != 1) {
      Log::Fatal("task='focal' expects num_class=None or 1, got %d", num_class);
    }
    (*out)["objective"] = Json("binary_focal");
    return;
  }
  if (t == "regression") {
    if (num_class > 0 && num_class != 1) {
      Log::Fatal("task='regression' expects num_class=None or 1, got %d", num_class);
    }
    (*out)["objective"] = Json("regression");
    return;
  }
  if (t == "multiclass") {
    if (num_class < 2) {
      Log::Fatal("task='multiclass' requires num_class >= 2, got %d", num_class);
    }
    (*out)["objective"] = Json("multiclass");
    (*out)["num_class"] = Json(num_class);
    return;
  }
  Log::Fatal("Unsupported task='%s'; expected one of ['binary', 'focal', 'multiclass', 'regression']",
             task != nullptr ? task : "");
}

std::string JoinNames(const std::vector<std::string>& names) {
  std::string out = "[";
  for (size_t i = 0; i < names.size(); ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += "'" + names[i] + "'";
  }
  out += "]";
  return out;
}

std::string CanonicalizeParamKey(const std::string& key) {
  const auto& aliases = Config::alias_table();
  const auto it = aliases.find(key);
  return (it != aliases.end()) ? it->second : key;
}

// Parse a JSON object and merge into `target` with canonical parameter names.
// When multiple aliases for the same canonical parameter appear in one JSON object,
// the canonical name takes precedence (otherwise Config::SortAlias priority) with a warning.
// Returns the set of canonical keys supplied by the caller.
std::set<std::string> MergeJsonObjectCanonical(const char* json_str,
                                               const char* label,
                                               Json::object* target) {
  std::set<std::string> caller_keys;
  if (json_str == nullptr || json_str[0] == '\0') {
    return caller_keys;
  }
  std::string err;
  const Json parsed = Json::parse(json_str, &err);
  if (!err.empty() || !parsed.is_object()) {
    Log::Fatal("%s must be a valid JSON object: %s", label, err.c_str());
  }
  std::map<std::string, std::string> winner_raw_key;
  for (const auto& kv : parsed.object_items()) {
    const std::string canon = CanonicalizeParamKey(kv.first);
    auto prev = winner_raw_key.find(canon);
    if (prev != winner_raw_key.end()) {
      const bool prev_is_canon = (prev->second == canon);
      const bool cur_is_canon = (kv.first == canon);
      const bool keep_prev = prev_is_canon || (!cur_is_canon && Config::SortAlias(prev->second, kv.first));
      if (keep_prev) {
        Log::Warning("Template override specifies both '%s' and '%s' for '%s'; keeping '%s'.",
                     prev->second.c_str(), kv.first.c_str(), canon.c_str(), prev->second.c_str());
        continue;
      }
      Log::Warning("Template override specifies both '%s' and '%s' for '%s'; keeping '%s'.",
                   prev->second.c_str(), kv.first.c_str(), canon.c_str(), kv.first.c_str());
    }
    winner_raw_key[canon] = kv.first;
    (*target)[canon] = kv.second;
    caller_keys.insert(canon);
  }
  return caller_keys;
}

bool IsMulticlassObjectiveName(const std::string& obj_lower) {
  return obj_lower == "multiclass" || obj_lower == "softmax" ||
         obj_lower == "multiclassova" || obj_lower == "multiclass_ova" ||
         obj_lower == "ova" || obj_lower == "ovr";
}

}  // namespace

std::string ListTemplatesJson(const char* kind) {
  const std::string k = (kind == nullptr || kind[0] == '\0') ? std::string("all") : ToLower(kind);
  std::vector<std::string> names;
  if (k == "single") {
    for (const auto& kv : SingleTemplates()) {
      names.push_back(kv.first);
    }
  } else if (k == "ensemble") {
    for (const auto& kv : EnsembleTemplates()) {
      names.push_back(kv.first);
    }
  } else if (k == "all") {
    for (const auto& kv : SingleTemplates()) {
      names.push_back(kv.first);
    }
    for (const auto& kv : EnsembleTemplates()) {
      names.push_back(kv.first);
    }
  } else {
    Log::Fatal("kind must be 'all', 'single', or 'ensemble', got '%s'", kind != nullptr ? kind : "");
  }
  std::sort(names.begin(), names.end());
  Json::array arr;
  arr.reserve(names.size());
  for (const auto& n : names) {
    arr.emplace_back(n);
  }
  return Json(arr).dump();
}

std::string GetTemplateParamsJson(const char* name,
                                  const char* task,
                                  int num_class,
                                  const char* device,
                                  const char* extra_params_json) {
  const std::string nm = (name != nullptr) ? std::string(name) : std::string();
  if (EnsembleTemplates().count(nm) > 0) {
    Log::Fatal("Template '%s' is an ensemble recipe; call get_ensemble_recipe('%s', ...) "
               "or Ensemble.from_template('%s', ...) instead.",
               nm.c_str(), nm.c_str(), nm.c_str());
  }
  const auto it = SingleTemplates().find(nm);
  if (it == SingleTemplates().end()) {
    std::vector<std::string> avail;
    for (const auto& kv : SingleTemplates()) {
      avail.push_back(kv.first);
    }
    Log::Fatal("Unknown template '%s'; available single templates: %s",
               nm.c_str(), JoinNames(avail).c_str());
  }
  Json::object params = it->second;
  ApplyTaskParams(task, num_class, &params);
  if (device != nullptr && device[0] != '\0') {
    params["device_type"] = Json(std::string(device));
  }
  const std::set<std::string> caller_keys =
      MergeJsonObjectCanonical(extra_params_json, "extra_params_json", &params);
  // Keep objective / num_class consistent when caller explicitly overrides objective.
  if (caller_keys.count("objective") > 0 && caller_keys.count("num_class") == 0) {
    const auto it_obj = params.find("objective");
    if (it_obj != params.end() && it_obj->second.is_string() &&
        !IsMulticlassObjectiveName(ToLower(it_obj->second.string_value().c_str()))) {
      params.erase("num_class");
    }
  }
  return Json(params).dump();
}

std::string GetEnsembleRecipeJson(const char* name,
                                  const char* task,
                                  int num_class,
                                  int k,
                                  const char* device,
                                  int base_seed,
                                  double subsample,
                                  int num_boost_round,
                                  const char* feature_sampling,
                                  const char* pack,
                                  const char* extra_params_json,
                                  const char* extra_overrides_json) {
  const std::string nm = (name != nullptr && name[0] != '\0') ? std::string(name) : std::string("diverse_ensemble@v1");
  const auto it = EnsembleTemplates().find(nm);
  if (it == EnsembleTemplates().end()) {
    std::vector<std::string> avail;
    for (const auto& kv : EnsembleTemplates()) {
      avail.push_back(kv.first);
    }
    Log::Fatal("Unknown ensemble recipe '%s'; available ensemble recipes: %s",
               nm.c_str(), JoinNames(avail).c_str());
  }
  const std::string t = ToLower((task != nullptr && task[0] != '\0') ? task : "binary");
  if (t == "multiclass") {
    Log::Fatal("flc.Ensemble currently supports single-output tasks ('binary', 'regression', 'focal'); "
               "for multiclass use get_template('better_default@v1', task='multiclass', num_class=...).");
  }
  const EnsembleTemplateSpec& spec = it->second;
  const int n_members = (k == -1) ? static_cast<int>(spec.profiles.size()) : k;
  if (n_members < 1 || n_members > kMaxEnsembleRecipeMembers) {
    Log::Fatal("k must be >= 1 and <= %d, got %d", kMaxEnsembleRecipeMembers, n_members);
  }
  const double sub_frac = std::isnan(subsample) ? spec.default_subsample : subsample;
  if (!std::isfinite(sub_frac) || !(sub_frac > 0.0 && sub_frac <= 1.0)) {
    Log::Fatal("subsample must be in (0, 1], got %g", sub_frac);
  }
  const std::string fs = (feature_sampling != nullptr && feature_sampling[0] != '\0')
                             ? ToLower(feature_sampling)
                             : std::string("per_member");
  if (fs != "per_member" && fs != "shared_per_iter") {
    Log::Fatal("feature_sampling must be 'per_member' or 'shared_per_iter', got '%s'",
               feature_sampling != nullptr ? feature_sampling : "");
  }
  const std::string pk =
      (pack != nullptr && pack[0] != '\0') ? ToLower(pack) : std::string("bucketed");
  if (pk != "bucketed" && pk != "lockstep") {
    Log::Fatal("pack must be 'bucketed' or 'lockstep', got '%s'", pack != nullptr ? pack : "");
  }

  Json::object base_params = spec.base_params;
  ApplyTaskParams(t.c_str(), num_class, &base_params);
  base_params["device_type"] =
      Json((device != nullptr && device[0] != '\0') ? std::string(device) : std::string("cuda"));
  const std::set<std::string> caller_param_keys =
      MergeJsonObjectCanonical(extra_params_json, "extra_params_json", &base_params);

  const auto it_obj = base_params.find("objective");
  if (it_obj != base_params.end() && it_obj->second.is_string() &&
      IsMulticlassObjectiveName(ToLower(it_obj->second.string_value().c_str()))) {
    Log::Fatal("flc.Ensemble currently supports single-output tasks ('binary', 'regression', 'focal'); "
               "got multiclass objective '%s'.",
               it_obj->second.string_value().c_str());
  }

  int rounds = (num_boost_round == -1) ? spec.default_num_iterations : num_boost_round;
  const auto it_niter = base_params.find("num_iterations");
  if (it_niter != base_params.end()) {
    if (!it_niter->second.is_number() ||
        std::floor(it_niter->second.number_value()) != it_niter->second.number_value()) {
      Log::Fatal("num_iterations in extra_params_json must be an integer.");
    }
    if (num_boost_round == -1) {
      rounds = it_niter->second.int_value();
    }
    base_params.erase(it_niter);
  }
  if (rounds <= 0) {
    Log::Fatal("num_boost_round must be > 0, got %d", rounds);
  }

  Json::array ov_num_leaves;
  Json::array ov_max_depth;
  Json::array ov_min_data;
  Json::array ov_feat_frac;
  Json::array ov_l2;
  Json::array ov_extra;
  Json::array ov_lr;
  double ff_sum = 0.0;
  for (int i = 0; i < n_members; ++i) {
    const DiverseProfile& p = spec.profiles[static_cast<size_t>(i) % spec.profiles.size()];
    ov_num_leaves.emplace_back(p.num_leaves);
    ov_max_depth.emplace_back(p.max_depth);
    ov_min_data.emplace_back(p.min_data_in_leaf);
    ov_feat_frac.emplace_back(p.feature_fraction);
    ov_l2.emplace_back(p.lambda_l2);
    ov_extra.emplace_back(p.extra_trees);
    ov_lr.emplace_back(p.learning_rate);
    ff_sum += p.feature_fraction;
  }

  Json::object member_overrides{
      {"extra_trees", Json(ov_extra)},
      {"lambda_l2", Json(ov_l2)},
      {"learning_rate", Json(ov_lr)},
      {"max_depth", Json(ov_max_depth)},
      {"min_data_in_leaf", Json(ov_min_data)},
      {"num_leaves", Json(ov_num_leaves)},
  };
  if (fs == "shared_per_iter") {
    if (base_params.find("feature_fraction") == base_params.end()) {
      base_params["feature_fraction"] = Json(ff_sum / static_cast<double>(n_members));
    }
  } else {
    member_overrides["feature_fraction"] = Json(ov_feat_frac);
  }

  // Caller-supplied base params override the recipe's per-member default schedule for those keys.
  for (const std::string& pkey : caller_param_keys) {
    member_overrides.erase(pkey);
  }

  // Merge and validate caller-supplied per-member overrides in C++.
  if (extra_overrides_json != nullptr && extra_overrides_json[0] != '\0') {
    Json::object parsed_ov;
    const std::set<std::string> ov_keys =
        MergeJsonObjectCanonical(extra_overrides_json, "extra_overrides_json", &parsed_ov);
    for (const std::string& okey : ov_keys) {
      const Json& val = parsed_ov.at(okey);
      if (!val.is_array() || static_cast<int>(val.array_items().size()) != n_members) {
        Log::Fatal("Override '%s' must be a JSON array of length %d.", okey.c_str(), n_members);
      }
      if (fs == "shared_per_iter" && okey == "feature_fraction") {
        Log::Fatal("Override 'feature_fraction' cannot vary across members when feature_sampling='shared_per_iter'.");
      }
      member_overrides[okey] = val;
    }
  }

  Json::object result{
      {"name", Json(spec.name)},
      {"k", Json(n_members)},
      {"base_seed", Json(base_seed)},
      {"subsample", Json(sub_frac)},
      {"num_boost_round", Json(rounds)},
      {"feature_sampling", Json(fs)},
      {"pack", Json(pk)},
      {"params", Json(base_params)},
      {"overrides", Json(member_overrides)},
  };
  return Json(result).dump();
}

}  // namespace Falcata
