/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "diverse_ensemble_planner.hpp"

#include <Falcata/config.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/json11.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Falcata {

namespace {

using json11_internal_lightgbm::Json;

enum class PlannerTask { kBinary, kRegression, kMulticlass };

std::string ToLowerTrimmed(const std::string& s) {
  size_t lo = 0;
  size_t hi = s.size();
  while (lo < hi && std::isspace(static_cast<unsigned char>(s[lo]))) {
    ++lo;
  }
  while (hi > lo && std::isspace(static_cast<unsigned char>(s[hi - 1]))) {
    --hi;
  }
  std::string out;
  out.reserve(hi - lo);
  for (size_t i = lo; i < hi; ++i) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
  }
  return out;
}

std::string StripMatchingQuotes(const std::string& s) {
  if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
    return s.substr(1, s.size() - 2);
  }
  return s;
}

// Locale-independent strict signed 64-bit integer parser (no UB, no long long).
bool ParseInt64Strict(const std::string& raw, int64_t* out) {
  const std::string s = Common::Trim(raw);
  if (s.empty()) {
    return false;
  }
  size_t idx = 0;
  bool neg = false;
  if (s[idx] == '+') {
    ++idx;
  } else if (s[idx] == '-') {
    neg = true;
    ++idx;
  }
  if (idx >= s.size()) {
    return false;
  }
  const uint64_t limit = neg
                             ? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
                             : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  uint64_t acc = 0;
  for (; idx < s.size(); ++idx) {
    const unsigned char ch = static_cast<unsigned char>(s[idx]);
    if (ch < '0' || ch > '9') {
      return false;
    }
    const uint64_t digit = static_cast<uint64_t>(ch - '0');
    if (acc > (limit - digit) / 10ULL) {
      return false;
    }
    acc = acc * 10ULL + digit;
  }
  if (neg) {
    if (acc == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL) {
      *out = std::numeric_limits<int64_t>::min();
    } else {
      *out = -static_cast<int64_t>(acc);
    }
  } else {
    *out = static_cast<int64_t>(acc);
  }
  return true;
}

// Locale-independent double parser matching Python float() semantics.
bool ParseDoubleLocaleIndependent(const std::string& raw, double* out) {
  const std::string low = ToLowerTrimmed(raw);
  if (low.empty()) {
    return false;
  }
  if (low == "nan" || low == "+nan" || low == "-nan") {
    *out = std::numeric_limits<double>::quiet_NaN();
    return true;
  }
  if (low == "inf" || low == "+inf" || low == "infinity" || low == "+infinity") {
    *out = std::numeric_limits<double>::infinity();
    return true;
  }
  if (low == "-inf" || low == "-infinity") {
    *out = -std::numeric_limits<double>::infinity();
    return true;
  }
  if (low == "na" || low == "+na" || low == "-na" || low == "null" || low == "+null" || low == "-null") {
    return false;
  }
  return Common::AtofAndCheck(low.c_str(), out);
}

PlannerTask ParseTask(const char* task_str, const char* caller) {
  if (task_str == nullptr) {
    Log::Fatal("%s: task must not be null", caller);
  }
  const std::string t = ToLowerTrimmed(task_str);
  if (t == "binary") {
    return PlannerTask::kBinary;
  }
  if (t == "regression") {
    return PlannerTask::kRegression;
  }
  if (t == "multiclass") {
    return PlannerTask::kMulticlass;
  }
  Log::Fatal("%s: unknown task '%s' (expected 'binary', 'regression', or 'multiclass')", caller, task_str);
  return PlannerTask::kBinary;
}

void ValidateTriState(int v, const char* name) {
  if (v != -1 && v != 0 && v != 1) {
    Log::Fatal("FLC_EnsemblePlanAutoGating: tri-state flag '%s' must be -1 (auto), 0 (false), or 1 (true), got %d",
               name, v);
  }
}

struct ParamValue {
  enum class Kind { kNull, kBool, kNumber, kString, kArray, kObject };
  Kind kind = Kind::kNull;
  bool bool_val = false;
  double num_val = 0.0;
  std::string str_val;
  bool container_nonempty = false;

  static ParamValue FromJson(const Json& j) {
    ParamValue v;
    if (j.is_null()) {
      v.kind = Kind::kNull;
    } else if (j.is_bool()) {
      v.kind = Kind::kBool;
      v.bool_val = j.bool_value();
    } else if (j.is_number()) {
      v.kind = Kind::kNumber;
      v.num_val = j.number_value();
    } else if (j.is_string()) {
      v.kind = Kind::kString;
      v.str_val = j.string_value();
    } else if (j.is_array()) {
      v.kind = Kind::kArray;
      v.container_nonempty = !j.array_items().empty();
    } else if (j.is_object()) {
      v.kind = Kind::kObject;
      v.container_nonempty = !j.object_items().empty();
    }
    return v;
  }

  static ParamValue FromString(std::string s) {
    ParamValue v;
    v.kind = Kind::kString;
    v.str_val = std::move(s);
    return v;
  }

  bool IsNull() const { return kind == Kind::kNull; }

  // Matches Python's bool(val).
  bool IsTruthy() const {
    switch (kind) {
      case Kind::kNull:
        return false;
      case Kind::kBool:
        return bool_val;
      case Kind::kNumber:
        return num_val != 0.0;
      case Kind::kString:
        return !str_val.empty();
      case Kind::kArray:
      case Kind::kObject:
        return container_nonempty;
    }
    return false;
  }

  // Matches Python's _parse_bool_param(val) plus Config::GetBool()'s '+' token.
  bool ParseBool() const {
    switch (kind) {
      case Kind::kNull:
        return false;
      case Kind::kBool:
        return bool_val;
      case Kind::kNumber:
        return num_val != 0.0;
      case Kind::kString: {
        const std::string low = ToLowerTrimmed(str_val);
        return low == "1" || low == "true" || low == "yes" || low == "on" || low == "+";
      }
      case Kind::kArray:
      case Kind::kObject:
        return container_nonempty;
    }
    return false;
  }

  // Matches Python's str(val).strip().lower().
  std::string AsLowerString() const {
    switch (kind) {
      case Kind::kNull:
        return "none";
      case Kind::kBool:
        return bool_val ? "true" : "false";
      case Kind::kNumber: {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", num_val);
        return ToLowerTrimmed(buf);
      }
      case Kind::kString:
        return ToLowerTrimmed(str_val);
      case Kind::kArray:
      case Kind::kObject:
        return "";
    }
    return "";
  }

  // Matches Python's float(val or default_val) when or_default_if_falsy == true,
  // or float(val) when or_default_if_falsy == false. Throws Log::Fatal on malformed values.
  double AsDouble(double default_val, bool or_default_if_falsy, const char* key_name, const char* caller) const {
    if (or_default_if_falsy && !IsTruthy()) {
      return default_val;
    }
    switch (kind) {
      case Kind::kNumber:
        return num_val;
      case Kind::kBool:
        return bool_val ? 1.0 : 0.0;
      case Kind::kString: {
        double parsed = 0.0;
        if (ParseDoubleLocaleIndependent(str_val, &parsed)) {
          return parsed;
        }
        Log::Fatal("%s: parameter '%s' must be a valid number, got '%s'", caller, key_name, str_val.c_str());
        return default_val;
      }
      case Kind::kNull:
      case Kind::kArray:
      case Kind::kObject:
        Log::Fatal("%s: parameter '%s' must be a valid number", caller, key_name);
        return default_val;
    }
    return default_val;
  }

  // Matches Python's int(val or default_val) with strict bounds checking (no UB).
  int64_t AsInt(int64_t default_val, bool or_default_if_falsy, const char* key_name, const char* caller) const {
    if (or_default_if_falsy && !IsTruthy()) {
      return default_val;
    }
    switch (kind) {
      case Kind::kNumber: {
        if (!std::isfinite(num_val)) {
          Log::Fatal("%s: parameter '%s' must be a finite integer, got %g", caller, key_name, num_val);
        }
        const double tr = std::trunc(num_val);
        // -2^63 is exact in IEEE-754 double; 2^63 is exact and strictly greater than INT64_MAX.
        if (tr < -9223372036854775808.0 || tr >= 9223372036854775808.0) {
          Log::Fatal("%s: parameter '%s' out of int64 range, got %g", caller, key_name, num_val);
        }
        return static_cast<int64_t>(tr);
      }
      case Kind::kBool:
        return bool_val ? 1 : 0;
      case Kind::kString: {
        int64_t parsed = 0;
        if (ParseInt64Strict(str_val, &parsed)) {
          return parsed;
        }
        Log::Fatal("%s: parameter '%s' must be a valid integer, got '%s'", caller, key_name, str_val.c_str());
        return default_val;
      }
      case Kind::kNull:
      case Kind::kArray:
      case Kind::kObject:
        Log::Fatal("%s: parameter '%s' must be a valid integer", caller, key_name);
        return default_val;
    }
    return default_val;
  }
};

using ParamMap = std::unordered_map<std::string, ParamValue>;

std::string CanonicalKey(const std::string& key) {
  const auto& aliases = Config::alias_table();
  const auto it = aliases.find(key);
  return (it != aliases.end()) ? it->second : key;
}

// Parse either:
// - JSON object ("{...}") or ordered JSON pair list ("[[k, v], ...]"): canonical key wins, last alias wins
//   (exact parity with Python's _canonicalize_params).
// - Whitespace-separated Falcata "k=v" parameter string: strip matching quotes, first duplicate wins,
//   canonical key wins over aliases, and conflicting aliases resolve via Config::SortAlias (exact parity
//   with Config::Str2Map + ParameterAlias::KeyAliasTransform without logging warnings on unknown keys).
ParamMap ParseCanonicalParams(const char* params_str, const char* caller) {
  ParamMap out;
  if (params_str == nullptr) {
    return out;
  }
  const char* p = params_str;
  while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) {
    ++p;
  }
  if (*p == '\0') {
    return out;
  }

  if (*p == '{' || *p == '[') {
    std::string err;
    const Json parsed = Json::parse(p, &err);
    if (!err.empty()) {
      Log::Fatal("%s: failed to parse JSON params: %s", caller, err.c_str());
    }
    std::vector<std::pair<std::string, ParamValue>> entries;
    if (parsed.is_object()) {
      entries.reserve(parsed.object_items().size());
      for (const auto& kv : parsed.object_items()) {
        entries.emplace_back(kv.first, ParamValue::FromJson(kv.second));
      }
    } else if (parsed.is_array()) {
      entries.reserve(parsed.array_items().size());
      for (const auto& item : parsed.array_items()) {
        if (!item.is_array() || item.array_items().size() != 2 || !item.array_items()[0].is_string()) {
          Log::Fatal("%s: JSON params array must contain [key, value] pairs", caller);
        }
        entries.emplace_back(item.array_items()[0].string_value(), ParamValue::FromJson(item.array_items()[1]));
      }
    } else {
      Log::Fatal("%s: JSON params must be an object or array of [key, value] pairs", caller);
    }

    // Pass 1: non-canonical aliases (last alias wins).
    for (const auto& kv : entries) {
      const std::string canon = CanonicalKey(kv.first);
      if (kv.first != canon) {
        out[canon] = kv.second;
      }
    }
    // Pass 2: canonical keys always win over aliases.
    for (const auto& kv : entries) {
      const std::string canon = CanonicalKey(kv.first);
      if (kv.first == canon) {
        out[canon] = kv.second;
      }
    }
    return out;
  }

  // Standard whitespace-separated key=value parameter string: mirror Config::Str2Map + KeyAliasTransform.
  std::unordered_map<std::string, ParamValue> raw_first;
  const std::vector<std::string> tokens = Common::Split(p, " \t\n\r");
  for (const std::string& raw_tok : tokens) {
    const std::string tok = Common::Trim(raw_tok);
    if (tok.empty()) {
      continue;
    }
    const size_t eq = tok.find('=');
    if (eq == std::string::npos) {
      continue;
    }
    const std::string k = Common::Trim(tok.substr(0, eq));
    const std::string v = StripMatchingQuotes(Common::Trim(tok.substr(eq + 1)));
    if (!k.empty() && raw_first.find(k) == raw_first.end()) {
      raw_first.emplace(k, ParamValue::FromString(v));
    }
  }

  // Resolve aliases using Config::SortAlias (shorter alias name wins, then lexicographically smaller).
  std::unordered_map<std::string, std::string> best_alias_for_canon;
  for (const auto& kv : raw_first) {
    const std::string canon = CanonicalKey(kv.first);
    if (kv.first == canon) {
      out[canon] = kv.second;
    } else {
      const auto it = best_alias_for_canon.find(canon);
      if (it == best_alias_for_canon.end() || Config::SortAlias(kv.first, it->second)) {
        best_alias_for_canon[canon] = kv.first;
      }
    }
  }
  for (const auto& kv : best_alias_for_canon) {
    if (out.find(kv.first) == out.end()) {
      out.emplace(kv.first, raw_first.at(kv.second));
    }
  }
  return out;
}

std::string GetLowerStr(const ParamMap& m, const std::string& key, const std::string& def) {
  const auto it = m.find(key);
  if (it == m.end()) {
    return def;
  }
  return it->second.AsLowerString();
}

std::string GetLowerStrNonNull(const ParamMap& m, const std::string& key, const std::string& def) {
  const auto it = m.find(key);
  if (it == m.end() || it->second.IsNull()) {
    return def;
  }
  return it->second.AsLowerString();
}

bool GetBoolParam(const ParamMap& m, const std::string& key, bool def) {
  const auto it = m.find(key);
  if (it == m.end()) {
    return def;
  }
  return it->second.ParseBool();
}

bool GetTruthy(const ParamMap& m, const std::string& key) {
  const auto it = m.find(key);
  if (it == m.end()) {
    return false;
  }
  return it->second.IsTruthy();
}

double GetDoubleOrDefault(const ParamMap& m, const std::string& key, double def, const char* caller) {
  const auto it = m.find(key);
  if (it == m.end()) {
    return def;
  }
  return it->second.AsDouble(def, /*or_default_if_falsy=*/true, key.c_str(), caller);
}

int64_t GetIntOrDefault(const ParamMap& m, const std::string& key, int64_t def, const char* caller) {
  const auto it = m.find(key);
  if (it == m.end()) {
    return def;
  }
  return it->second.AsInt(def, /*or_default_if_falsy=*/true, key.c_str(), caller);
}

bool IsSparseObliqueAxis(const std::string& axis_lower) {
  return axis_lower == "sparse_oblique" || axis_lower == "sparse-oblique" || axis_lower == "oblique";
}

bool IsFocalObjective(const std::string& obj_lower) {
  return obj_lower == "focal" || obj_lower == "binary_focal" || obj_lower == "focal_loss";
}

bool IsCudaDeviceName(const std::string& dev_lower) {
  return dev_lower == "cuda" || dev_lower == "gpu";
}

std::string CanonicalRegObj(const std::string& obj_lower) {
  if (obj_lower == "regression" || obj_lower == "regression_l2" || obj_lower == "l2" ||
      obj_lower == "mean_squared_error" || obj_lower == "mse" || obj_lower == "l2_root" ||
      obj_lower == "root_mean_squared_error" || obj_lower == "rmse") {
    return "regression";
  }
  return obj_lower;
}

int32_t ResolveBoostingKind(const ParamMap& merged) {
  const std::string kind = GetLowerStr(merged, "boosting", "gbdt");
  if (kind == "gbdt" || kind == "gbrt") {
    return kBoostingKindGbdt;
  }
  if (kind == "dart") {
    return kBoostingKindDart;
  }
  if (kind == "rf" || kind == "random_forest") {
    return kBoostingKindRf;
  }
  if (kind == "goss") {
    return kBoostingKindGoss;
  }
  return kBoostingKindOther;
}

bool BaseParamsDisallowGbdtPl(const ParamMap& canon_base, const char* caller) {
  const std::string mvp = GetLowerStr(canon_base, "missing_value_policy", "default_direction");
  return GetIntOrDefault(canon_base, "num_machines", 1, caller) > 1 ||
         GetTruthy(canon_base, "forcedsplits_filename") ||
         GetTruthy(canon_base, "monotone_constraints") ||
         GetTruthy(canon_base, "interaction_constraints") ||
         GetBoolParam(canon_base, "honest", false) ||
         GetIntOrDefault(canon_base, "trees_per_gradient", 1, caller) > 1 ||
         GetDoubleOrDefault(canon_base, "lambda_l1", 0.0, caller) > 0.0 ||
         GetDoubleOrDefault(canon_base, "path_smooth", 0.0, caller) > 0.0 ||
         GetBoolParam(canon_base, "extra_trees", false) ||
         GetDoubleOrDefault(canon_base, "cegb_penalty_split", 0.0, caller) > 0.0 ||
         GetTruthy(canon_base, "cegb_penalty_feature_lazy") ||
         GetTruthy(canon_base, "cegb_penalty_feature_coupled") ||
         GetTruthy(canon_base, "feature_contri") ||
         (!mvp.empty() && mvp != "default_direction");
}

bool BaseParamsDisallowSparseOblique(const ParamMap& canon_base,
                                     const std::string& default_device_lower,
                                     const char* caller) {
  const std::string dev = GetLowerStrNonNull(canon_base, "device_type", default_device_lower);
  const std::string mvp = GetLowerStr(canon_base, "missing_value_policy", "default_direction");
  const std::string era = GetLowerStr(canon_base, "era_split_mode", "none");
  const std::string qmode = GetLowerStr(canon_base, "quant_mode", "none");
  return GetBoolParam(canon_base, "linear_tree", false) ||
         GetBoolParam(canon_base, "zero_as_missing", false) ||
         GetBoolParam(canon_base, "reg_sqrt", false) ||
         GetLowerStr(canon_base, "tree_mode", "") == "vector_leaf" ||
         GetLowerStr(canon_base, "tree_growth", "") == "oblivious" ||
         (!era.empty() && era != "none") ||
         GetTruthy(canon_base, "forcedsplits_filename") ||
         GetTruthy(canon_base, "interaction_constraints") ||
         GetTruthy(canon_base, "monotone_constraints") ||
         GetIntOrDefault(canon_base, "num_machines", 1, caller) > 1 ||
         GetTruthy(canon_base, "missing_sentinel") ||
         GetTruthy(canon_base, "feature_contri") ||
         GetDoubleOrDefault(canon_base, "cegb_tradeoff", 1.0, caller) != 1.0 ||
         GetDoubleOrDefault(canon_base, "cegb_penalty_split", 0.0, caller) > 0.0 ||
         GetTruthy(canon_base, "cegb_penalty_feature_lazy") ||
         GetTruthy(canon_base, "cegb_penalty_feature_coupled") ||
         GetBoolParam(canon_base, "extra_trees", false) ||
         (GetBoolParam(canon_base, "deterministic", false) && dev != "cpu" && dev != "metal" &&
          !IsCudaDeviceName(dev)) ||
         GetBoolParam(canon_base, "use_quantized_grad", false) ||
         (!qmode.empty() && qmode != "none" && qmode != "auto") ||
         (!mvp.empty() && mvp != "default_direction") ||
         GetBoolParam(canon_base, "honest", false);
}

bool QuantizationIsOff(const ParamMap& canon_base) {
  const std::string qmode = GetLowerStrNonNull(canon_base, "quant_mode", "");
  if (!qmode.empty() && qmode != "auto") {
    return qmode == "none";
  }
  const auto it = canon_base.find("use_quantized_grad");
  if (it == canon_base.end() || it->second.IsNull()) {
    return false;
  }
  if (it->second.kind == ParamValue::Kind::kString && ToLowerTrimmed(it->second.str_val).empty()) {
    return false;
  }
  return !it->second.ParseBool();
}

bool BaseParamsDisallowOblivious(const ParamMap& canon_base,
                                 const std::string& default_device_lower,
                                 const char* caller) {
  const std::string dev = GetLowerStrNonNull(canon_base, "device_type", default_device_lower);
  const std::string mvp = GetLowerStrNonNull(canon_base, "missing_value_policy", "");
  const bool det = GetBoolParam(canon_base, "deterministic", false);
  return GetBoolParam(canon_base, "linear_tree", false) ||
         GetLowerStr(canon_base, "tree_mode", "") == "vector_leaf" ||
         GetTruthy(canon_base, "monotone_constraints") ||
         GetTruthy(canon_base, "interaction_constraints") ||
         GetTruthy(canon_base, "feature_contri") ||
         GetTruthy(canon_base, "forcedsplits_filename") ||
         (!mvp.empty() && mvp != "default_direction") ||
         GetDoubleOrDefault(canon_base, "post_prune_gamma", 0.0, caller) > 0.0 ||
         (det && IsCudaDeviceName(dev) && QuantizationIsOff(canon_base));
}

bool BaseParamsHaveFixedWidth(const ParamMap& canon_base) {
  return GetTruthy(canon_base, "monotone_constraints") ||
         GetTruthy(canon_base, "feature_contri") ||
         GetTruthy(canon_base, "max_bin_by_feature") ||
         GetTruthy(canon_base, "cegb_penalty_feature_coupled") ||
         GetTruthy(canon_base, "cegb_penalty_feature_lazy") ||
         GetTruthy(canon_base, "interaction_constraints");
}

// The members of an ensemble are merged into one model with one tree per class, which multi-target vector leaves cannot
// join. Refusing them here comes before any member is trained.
void CheckScalarLeaves(const ParamMap& base_canon, const ParamMap& spec_canon, const std::string& where,
                       const char* caller) {
  const int64_t base_num_class = GetIntOrDefault(base_canon, "num_class", 1, caller);
  const int64_t num_class = GetIntOrDefault(spec_canon, "num_class", base_num_class, caller);
  if (num_class > 1 && GetLowerStr(spec_canon, "tree_mode", GetLowerStr(base_canon, "tree_mode", "")) == "vector_leaf") {
    Log::Fatal("%s: tree_mode=vector_leaf with num_class > 1 is not supported in ensembles (%s). Their members are "
               "merged into one model of scalar trees; use tree_mode=scalar.", caller, where.c_str());
  }
}

bool IsLinearSpec(const ParamMap& base_canon, const ParamMap& spec_canon) {
  const auto it_sp = spec_canon.find("linear_tree");
  if (it_sp != spec_canon.end() && !it_sp->second.IsNull()) {
    return it_sp->second.ParseBool();
  }
  const auto it_base = base_canon.find("linear_tree");
  if (it_base != base_canon.end() && !it_base->second.IsNull()) {
    return it_base->second.ParseBool();
  }
  return false;
}

bool IsSparseObliqueSpec(const ParamMap& base_canon, const ParamMap& spec_canon) {
  const auto it_sp = spec_canon.find("split_axis");
  if (it_sp != spec_canon.end() && !it_sp->second.IsNull()) {
    return IsSparseObliqueAxis(it_sp->second.AsLowerString());
  }
  const auto it_base = base_canon.find("split_axis");
  if (it_base != base_canon.end() && !it_base->second.IsNull()) {
    return IsSparseObliqueAxis(it_base->second.AsLowerString());
  }
  return false;
}

bool HasAltRegressionObjective(const ParamMap& base_canon, const ParamMap& spec_canon, PlannerTask task) {
  if (task != PlannerTask::kRegression) {
    return false;
  }
  const auto it_sp = spec_canon.find("objective");
  if (it_sp == spec_canon.end() || it_sp->second.IsNull()) {
    return false;
  }
  const std::string sp_obj = CanonicalRegObj(it_sp->second.AsLowerString());
  const std::string base_obj = CanonicalRegObj(GetLowerStr(base_canon, "objective", "regression"));
  return sp_obj != base_obj;
}

int32_t ComputeSpecArchetypeId(const ParamMap& base_canon,
                               const ParamMap& spec_canon,
                               const std::string& spec_name,
                               int32_t explicit_archetype,
                               uint32_t in_flags,
                               const char* caller) {
  if (explicit_archetype >= 0) {
    return explicit_archetype;
  }
  ParamMap merged = base_canon;
  for (const auto& kv : spec_canon) {
    merged[kv.first] = kv.second;
  }
  if ((in_flags & kSpecInOblique) != 0u) {
    return 5;
  }
  if (IsSparseObliqueAxis(GetLowerStr(merged, "split_axis", ""))) {
    return 11;
  }
  if ((in_flags & (kSpecInHasRows | kSpecInTomek)) != 0u) {
    return 6;
  }
  if (GetDoubleOrDefault(merged, "asl_gamma_neg", 0.0, caller) > 0.0) {
    return 8;
  }
  if (GetBoolParam(merged, "is_unbalance", false) ||
      GetDoubleOrDefault(merged, "binary_pos_margin", 0.0, caller) > 0.0 ||
      IsFocalObjective(GetLowerStr(merged, "objective", ""))) {
    return 6;
  }
  if ((in_flags & kSpecInSparsePruned) != 0u) {
    return 7;
  }
  if ((in_flags & kSpecInMaskInteractions) != 0u) {
    return 10;
  }
  if (spec_name.rfind("gbdt_imb_", 0) == 0) {
    return 9;
  }
  if (GetLowerStr(merged, "tree_growth", "leaf_wise") == "oblivious") {
    return 2;
  }
  const int32_t kind = ResolveBoostingKind(merged);
  if (kind == kBoostingKindDart) {
    return 3;
  }
  if (kind == kBoostingKindRf) {
    return 4;
  }
  if (GetBoolParam(merged, "extra_trees", false)) {
    return 1;
  }
  return 0;
}

// Strict JSON helpers for request deserialization (reject fractional numbers & out-of-range values).
int32_t CheckedJsonInt32(const Json& j, const char* key) {
  if (!j.is_number()) {
    Log::Fatal("FLC_EnsemblePlanAutoGating: field '%s' must be an integer", key);
  }
  const double d = j.number_value();
  if (!std::isfinite(d) || std::floor(d) != d ||
      d < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
      d > static_cast<double>(std::numeric_limits<int32_t>::max())) {
    Log::Fatal("FLC_EnsemblePlanAutoGating: field '%s' must be an exact int32 integer, got %g", key, d);
  }
  return static_cast<int32_t>(d);
}

int GetJsonInt(const Json::object& obj, const char* key, int def) {
  const auto it = obj.find(key);
  if (it == obj.end() || it->second.is_null()) {
    return def;
  }
  return static_cast<int>(CheckedJsonInt32(it->second, key));
}

int64_t GetJsonInt64(const Json::object& obj, const char* key, int64_t def) {
  const auto it = obj.find(key);
  if (it == obj.end() || it->second.is_null()) {
    return def;
  }
  if (!it->second.is_number()) {
    Log::Fatal("FLC_EnsemblePlanAutoGating: field '%s' must be an integer", key);
  }
  const double d = it->second.number_value();
  if (!std::isfinite(d) || std::floor(d) != d ||
      d < -9223372036854775808.0 || d >= 9223372036854775808.0) {
    Log::Fatal("FLC_EnsemblePlanAutoGating: field '%s' must be an exact int64 integer, got %g", key, d);
  }
  return static_cast<int64_t>(d);
}

double GetJsonDouble(const Json::object& obj, const char* key, double def) {
  const auto it = obj.find(key);
  if (it == obj.end() || it->second.is_null()) {
    return def;
  }
  if (!it->second.is_number()) {
    Log::Fatal("FLC_EnsemblePlanAutoGating: field '%s' must be a number", key);
  }
  return it->second.number_value();
}

bool GetJsonBool(const Json::object& obj, const char* key, bool def) {
  const auto it = obj.find(key);
  if (it == obj.end() || it->second.is_null()) {
    return def;
  }
  if (it->second.is_bool()) {
    return it->second.bool_value();
  }
  if (it->second.is_number()) {
    const int32_t iv = CheckedJsonInt32(it->second, key);
    if (iv != 0 && iv != 1) {
      Log::Fatal("FLC_EnsemblePlanAutoGating: boolean field '%s' must be bool, 0, or 1, got %d", key, iv);
    }
    return iv != 0;
  }
  Log::Fatal("FLC_EnsemblePlanAutoGating: field '%s' must be a bool or 0/1 integer", key);
  return def;
}

std::string GetJsonStr(const Json::object& obj, const char* key, const char* def) {
  const auto it = obj.find(key);
  if (it == obj.end() || it->second.is_null()) {
    return def;
  }
  if (!it->second.is_string()) {
    Log::Fatal("FLC_EnsemblePlanAutoGating: field '%s' must be a string", key);
  }
  return it->second.string_value();
}

const std::unordered_set<std::string>& KnownRequestKeys() {
  static const std::unordered_set<std::string> kKeys = {
      "task", "preset", "default_device_type", "n_rows", "n_raw_features", "num_class", "nfold",
      "min_class_count", "minority_rate", "imbalance_threshold", "na_rate", "n_orig_num", "n_cat",
      "n_promoted_bin", "ctr_cat_cards", "n_fp_num", "n_fp_cont_num", "is_sparse", "has_inf",
      "has_custom_specs", "has_compression", "small_n_scaling", "include_oblique", "reg_rec_huber",
      "reg_rec_log1p", "reg_y_min", "imbalance", "skewed_target", "include_linear_trees",
      "include_sparse_oblique", "cat_ctr", "cat_ctr_rsfc", "cat_ctr_nested", "feature_interactions",
      "groupby_aggs", "freq_encoding", "row_stats", "sparse_svd", "missing_summary", "sparse_pruning",
      "rff_kernel", "neural_tabular", "sparse_svd_rank", "cat_high_card_threshold",
      "sparse_missing_threshold", "sparse_gain_threshold", "rff_n_features", "oblique_densities",
      "oblique_n_num_cols",
  };
  return kKeys;
}

}  // namespace

std::vector<double> ResolveObliqueDensities(const std::vector<double>& densities, int n_num_cols) {
  const double cap = static_cast<double>(n_num_cols);
  std::vector<double> dedup;
  dedup.reserve(densities.size());
  for (double d : densities) {
    if (std::isnan(d)) {
      Log::Fatal("FLC_EnsemblePlanAutoGating: oblique_densities must not contain NaN");
    }
    const double clamped = std::max(1.0, std::min(d, cap));
    bool seen = false;
    for (double prev : dedup) {
      if (prev == clamped) {
        seen = true;
        break;
      }
    }
    if (!seen) {
      dedup.push_back(clamped);
    }
  }
  return dedup;
}

EnsembleAutoGatingPlan PlanEnsembleAutoGating(const EnsembleAutoGatingRequest& req,
                                              const char* base_params_str) {
  const char* kCaller = "FLC_EnsemblePlanAutoGating";
  const PlannerTask task = ParseTask(req.task.c_str(), kCaller);
  if (req.n_rows < 0) {
    Log::Fatal("%s: n_rows must be >= 0, got %" PRId64, kCaller, req.n_rows);
  }
  if (req.n_raw_features < 0) {
    Log::Fatal("%s: n_raw_features must be >= 0, got %d", kCaller, req.n_raw_features);
  }
  if (req.num_class < 1) {
    Log::Fatal("%s: num_class must be >= 1, got %d", kCaller, req.num_class);
  }
  if (req.nfold < 0) {
    Log::Fatal("%s: nfold must be >= 0, got %d", kCaller, req.nfold);
  }
  if (!std::isfinite(req.imbalance_threshold) || !(req.imbalance_threshold > 0.0 && req.imbalance_threshold <= 0.5)) {
    Log::Fatal("%s: imbalance_threshold must be in (0, 0.5], got %g", kCaller, req.imbalance_threshold);
  }
  if (!std::isfinite(req.na_rate) || req.na_rate < 0.0 || req.na_rate > 1.0) {
    Log::Fatal("%s: na_rate must be finite and in [0, 1], got %g", kCaller, req.na_rate);
  }
  if (req.minority_rate >= 0.0 && (!std::isfinite(req.minority_rate) || req.minority_rate > 1.0)) {
    Log::Fatal("%s: minority_rate must be < 0 (unset) or in [0, 1], got %g", kCaller, req.minority_rate);
  }
  if (!std::isfinite(req.sparse_missing_threshold) || !std::isfinite(req.sparse_gain_threshold)) {
    Log::Fatal("%s: sparse thresholds must be finite", kCaller);
  }
  if (req.n_orig_num < 0 || req.n_cat < 0 || req.n_promoted_bin < 0 ||
      req.rff_n_features < 0 || req.sparse_svd_rank < 0) {
    Log::Fatal("%s: feature and rank counts must be >= 0", kCaller);
  }
  for (int32_t c : req.ctr_cat_cards) {
    if (c < 0) {
      Log::Fatal("%s: ctr_cat_cards entries must be >= 0, got %d", kCaller, c);
    }
  }

  ValidateTriState(req.imbalance, "imbalance");
  ValidateTriState(req.skewed_target, "skewed_target");
  ValidateTriState(req.include_linear_trees, "include_linear_trees");
  ValidateTriState(req.include_sparse_oblique, "include_sparse_oblique");
  ValidateTriState(req.cat_ctr, "cat_ctr");
  ValidateTriState(req.cat_ctr_rsfc, "cat_ctr_rsfc");
  ValidateTriState(req.cat_ctr_nested, "cat_ctr_nested");
  ValidateTriState(req.feature_interactions, "feature_interactions");
  ValidateTriState(req.groupby_aggs, "groupby_aggs");
  ValidateTriState(req.freq_encoding, "freq_encoding");
  ValidateTriState(req.row_stats, "row_stats");
  ValidateTriState(req.sparse_svd, "sparse_svd");
  ValidateTriState(req.missing_summary, "missing_summary");
  ValidateTriState(req.sparse_pruning, "sparse_pruning");
  ValidateTriState(req.rff_kernel, "rff_kernel");
  ValidateTriState(req.neural_tabular, "neural_tabular");

  const ParamMap base_canon = ParseCanonicalParams(base_params_str, kCaller);
  const std::string default_dev = ToLowerTrimmed(req.default_device_type.empty() ? "cpu" : req.default_device_type);
  const std::string preset_lower = ToLowerTrimmed(req.preset);

  EnsembleAutoGatingPlan plan;

  // 1. Base-params derived flags & compatibility rules.
  plan.effective_device_type = GetLowerStrNonNull(base_canon, "device_type", default_dev);
  plan.is_cuda_dev = IsCudaDeviceName(plan.effective_device_type);
  plan.has_fixed_width_params = BaseParamsHaveFixedWidth(base_canon);
  plan.base_linear_tree = GetBoolParam(base_canon, "linear_tree", false);
  plan.base_has_missing_value_policy = base_canon.count("missing_value_policy") > 0;
  plan.base_has_min_sum_hessian_in_leaf = base_canon.count("min_sum_hessian_in_leaf") > 0;
  plan.base_has_max_cat_bins = base_canon.count("max_cat_bins") > 0;
  plan.base_has_max_bin = base_canon.count("max_bin") > 0;
  plan.base_has_tail_bin_fraction = base_canon.count("tail_bin_fraction") > 0;
  plan.base_split_axis_is_sparse_oblique = IsSparseObliqueAxis(GetLowerStr(base_canon, "split_axis", ""));
  plan.use_small_n = req.small_n_scaling && !plan.base_linear_tree;
  plan.disallow_gbdt_pl = BaseParamsDisallowGbdtPl(base_canon, kCaller);
  plan.disallow_sparse_oblique = BaseParamsDisallowSparseOblique(base_canon, default_dev, kCaller);
  plan.disallow_oblivious = BaseParamsDisallowOblivious(base_canon, default_dev, kCaller);
  plan.strip_rf_breiman_leaves = GetTruthy(base_canon, "monotone_constraints");

  // 2. Objective compatibility (L2 regression, linear trees, RFF/Neural).
  const std::string default_obj = (task == PlannerTask::kBinary)
                                      ? "binary"
                                      : ((task == PlannerTask::kMulticlass) ? "multiclass" : "regression");
  const std::string base_obj = GetLowerStr(base_canon, "objective", default_obj);
  const bool soft_labels = base_obj == "cross_entropy" || base_obj == "xentropy";  // no classes, so no minority
  if (soft_labels) {
    if (req.imbalance == 1) {
      Log::Fatal("%s: imbalance=1 needs hard 0/1 labels, not objective=%s", kCaller, base_obj.c_str());
    }
    plan.strip_rf_breiman_leaves = true;  // Breiman leaves are fitted for hard classes
  }
  const bool base_reg_sqrt = GetBoolParam(base_canon, "reg_sqrt", false);
  const bool base_zero_as_missing = GetBoolParam(base_canon, "zero_as_missing", false);

  plan.reg_l2_ok = (CanonicalRegObj(base_obj) == "regression") && !base_reg_sqrt;
  plan.lin_compat_ok = !base_zero_as_missing &&
                       (base_obj == "binary" || base_obj == "binary_logloss" || base_obj == "regression" ||
                        base_obj == "regression_l2" || base_obj == "l2" || base_obj == "rmse" ||
                        base_obj == "l2_root");

  if (task == PlannerTask::kBinary) {
    plan.rff_obj_ok = (base_obj == "binary" || base_obj == "binary_logloss");
  } else if (task == PlannerTask::kMulticlass) {
    plan.rff_obj_ok = (base_obj == "multiclass" || base_obj == "softmax") && req.num_class <= 64;
  } else {
    plan.rff_obj_ok = plan.reg_l2_ok;
  }
  if (req.rff_kernel == 1) {
    const int64_t rff_total_width =
        1LL + static_cast<int64_t>(req.n_orig_num) + static_cast<int64_t>(req.rff_n_features);
    if (!plan.rff_obj_ok) {
      plan.rff_error_code = 1;
    } else if (req.is_sparse) {
      plan.rff_error_code = 2;
    } else if (rff_total_width > 4096LL) {
      plan.rff_error_code = 3;
    }
  }
  if (req.neural_tabular == 1) {
    const int64_t total_feats = static_cast<int64_t>(req.n_orig_num) + static_cast<int64_t>(req.n_cat);
    if (!plan.rff_obj_ok) {
      plan.neural_error_code = 1;
    } else if (req.is_sparse || total_feats < 1LL) {
      plan.neural_error_code = 2;
    }
  }

  // 3. Auto imbalance & tail_bin_fraction gating.
  const bool has_minority_rate = (req.minority_rate >= 0.0);
  const bool is_imbalanced = (req.minority_rate > 0.0 && req.minority_rate < req.imbalance_threshold);
  plan.imbalance_applied = (task == PlannerTask::kBinary) && !soft_labels &&
                           (req.imbalance == 1 || (req.imbalance == -1 && is_imbalanced));
  plan.effective_tail_bin_fraction =
      (plan.imbalance_applied && !plan.base_has_tail_bin_fraction) ? 0.2 : -1.0;

  // 4. Skewed regression gating (only active for auto-catalog when !has_custom_specs).
  if (!req.has_custom_specs && task == PlannerTask::kRegression) {
    if (req.skewed_target == 1 && !plan.reg_l2_ok) {
      plan.skew_error_code = 1;
    }
    if (req.skewed_target != 0 && plan.reg_l2_ok && !plan.base_linear_tree) {
      plan.want_huber = (req.skewed_target == 1) ? true : req.reg_rec_huber;
      plan.want_log1p = (req.skewed_target == 1) ? (req.reg_y_min >= 0.0) : req.reg_rec_log1p;
      plan.apply_skewed_regression = plan.want_huber || plan.want_log1p;
    }
  }

  // 5. Linear trees & sparse-oblique gating.
  plan.apply_linear_trees = (!req.has_custom_specs) && (task != PlannerTask::kMulticlass) &&
                            (req.include_linear_trees != 0) && !plan.base_linear_tree &&
                            (req.include_linear_trees == 1 || plan.lin_compat_ok);

  const bool has_cats = (req.n_cat > 0);
  if (!req.has_custom_specs) {
    if (req.include_sparse_oblique == 1) {
      if (has_cats) {
        plan.sparse_oblique_error_code = 1;
      } else if (req.is_sparse) {
        plan.sparse_oblique_error_code = 2;
      } else if (req.has_inf) {
        plan.sparse_oblique_error_code = 3;
      } else if (plan.disallow_sparse_oblique) {
        plan.sparse_oblique_error_code = 4;
      } else {
        plan.apply_sparse_oblique = true;
      }
    } else if (req.include_sparse_oblique == -1) {
      plan.apply_sparse_oblique = !req.has_compression && !has_cats && !req.is_sparse && !req.has_inf &&
                                  !plan.disallow_sparse_oblique && !plan.base_split_axis_is_sparse_oblique;
    }
  }

  // 6. Auto CatCTR & k-way RSFC gating.
  const int n_ctr_cat = static_cast<int>(req.ctr_cat_cards.size());
  int32_t max_ctr_card = 0;
  int64_t sum_ctr_card = 0;
  for (int32_t c : req.ctr_cat_cards) {
    if (c > max_ctr_card) {
      max_ctr_card = c;
    }
    sum_ctr_card += static_cast<int64_t>(c);
  }
  if (task == PlannerTask::kMulticlass && req.cat_ctr == 1 && req.num_class > 64) {
    plan.cat_ctr_error_code = 1;
  }
  if (n_ctr_cat == 0 || req.cat_ctr == 0) {
    plan.should_apply_cat_ctr = false;
  } else if (req.cat_ctr == 1) {
    plan.should_apply_cat_ctr = true;
  } else {
    plan.should_apply_cat_ctr = (max_ctr_card >= 16) || (n_ctr_cat >= 2 && sum_ctr_card >= 32);
  }
  const bool mc_auto_ok = (req.num_class > 2 && req.num_class <= 12) &&
                          (n_ctr_cat <= 25 || max_ctr_card >= 16);
  const bool ctr_task_ok = (task != PlannerTask::kMulticlass) ||
                           (req.cat_ctr == 1 && req.num_class >= 2 && req.num_class <= 64) ||
                           (req.cat_ctr == -1 && mc_auto_ok);
  plan.apply_cat_ctr = ctr_task_ok && plan.should_apply_cat_ctr &&
                       (req.cat_ctr == 1 || !plan.has_fixed_width_params);

  const bool rsfc_task_ok = (task != PlannerTask::kMulticlass) ||
                            (req.cat_ctr_rsfc == 1 && req.num_class >= 2 && req.num_class <= 64) ||
                            (req.cat_ctr_rsfc == -1 && req.num_class > 2 && req.num_class <= 12);
  const bool rsfc_rare_mixed = (task == PlannerTask::kBinary && has_minority_rate &&
                                req.minority_rate < 0.05 && req.n_orig_num >= 10);
  const int64_t rsfc_discrete_cnt = static_cast<int64_t>(req.n_cat) + static_cast<int64_t>(req.n_promoted_bin);
  plan.apply_cat_ctr_rsfc =
      rsfc_task_ok && !req.is_sparse &&
      (req.cat_ctr_rsfc == 1 ||
       (req.cat_ctr_rsfc == -1 && req.cat_ctr != 0 && !req.has_custom_specs && !plan.has_fixed_width_params &&
        !rsfc_rare_mixed && req.n_rows >= 250 && req.n_raw_features <= 250 && rsfc_discrete_cnt >= 3LL));

  const bool is_hi_preset =
      (preset_lower == "standard" || preset_lower == "automl" || preset_lower == "max" || preset_lower == "tabarena");
  const bool is_max_fp = (preset_lower == "max" || preset_lower == "tabarena");

  plan.eff_max_rsfc = plan.apply_cat_ctr_rsfc ? (is_hi_preset ? 6 : 4) : 0;
  plan.eff_rsfc_min_gain = std::max(0.025, 0.75 / std::sqrt(static_cast<double>(std::max<int64_t>(req.n_rows, 1))));
  plan.effective_cat_high_card_threshold =
      (req.cat_high_card_threshold > 0 && !plan.base_has_max_cat_bins) ? req.cat_high_card_threshold : 0;

  // 7. Auto FeaturePool gating (interactions, group-by aggs, freq encoding, row stats, sparse SVD).
  const bool fp_mc_ok = (task != PlannerTask::kMulticlass) || (req.num_class <= 1024);
  if ((req.feature_interactions == 1 || req.groupby_aggs == 1) && !fp_mc_ok) {
    plan.fp_error_code = 1;
  }
  const bool rare_minority_noisy_wide = (task == PlannerTask::kBinary && has_minority_rate &&
                                         req.minority_rate < 0.05 && req.na_rate >= 0.30 &&
                                         req.n_raw_features >= 100);
  plan.use_fi = (req.feature_interactions == 1) ||
                (req.feature_interactions == -1 && !req.has_custom_specs && !plan.has_fixed_width_params &&
                 fp_mc_ok && req.n_rows >= 100 && req.n_raw_features <= 250 && !rare_minority_noisy_wide);
  plan.use_gb = (req.groupby_aggs == 1) ||
                (req.groupby_aggs == -1 && !req.has_custom_specs && !plan.has_fixed_width_params &&
                 fp_mc_ok && req.n_rows >= 100 && req.n_raw_features <= 250 && !rare_minority_noisy_wide);
  plan.use_freq = (req.freq_encoding == 1) ||
                  (req.freq_encoding == -1 && !req.has_custom_specs && !plan.has_fixed_width_params &&
                   fp_mc_ok && req.n_rows >= 250 && req.n_raw_features <= 250 && max_ctr_card >= 16);
  plan.use_row_stats = (req.row_stats == 1) ||
                       (req.row_stats == -1 && !req.has_custom_specs && !plan.has_fixed_width_params &&
                        fp_mc_ok && req.n_rows >= 2500 && req.n_raw_features <= 500);
  plan.use_sparse_svd = (req.sparse_svd_rank > 0) &&
                        (req.sparse_svd == 1 ||
                         (req.sparse_svd == -1 && is_hi_preset && !req.has_custom_specs &&
                          !plan.has_fixed_width_params && task != PlannerTask::kMulticlass &&
                          req.n_rows >= 2500 && req.n_raw_features <= 500 && req.n_cat >= 12));

  if ((plan.use_fi || plan.use_gb || plan.use_freq || plan.use_row_stats || plan.use_sparse_svd) &&
      req.n_raw_features > 0 && !req.is_sparse) {
    const int n_fp_num = (req.n_fp_num >= 0) ? req.n_fp_num : req.n_orig_num;
    const int n_fp_cat = req.n_cat;
    const int n_fp_cont = (req.n_fp_cont_num >= 0) ? req.n_fp_cont_num : std::max(0, n_fp_num - req.n_promoted_bin);
    const bool small_n_fp = (req.n_rows < 2500);

    int eff_max_inter = (plan.use_fi && n_fp_num >= 2) ? (is_max_fp ? 32 : (is_hi_preset ? 24 : 16)) : 0;
    if (small_n_fp && req.feature_interactions == -1) {
      eff_max_inter = std::min(eff_max_inter, 16);
    }
    const bool eff_low_card_gb = plan.use_gb && is_hi_preset;
    int eff_max_gb = 0;
    if (plan.use_gb && n_fp_cat >= 1 && n_fp_num >= 1) {
      eff_max_gb = is_hi_preset ? 8 : 6;
    } else if (plan.use_gb && n_fp_cat == 0 && n_fp_num >= 2 &&
               (eff_low_card_gb || (n_fp_num >= 3 && n_fp_num <= 32 && req.n_rows >= 1500))) {
      eff_max_gb = eff_low_card_gb ? 6 : 4;
    }
    if (small_n_fp && req.groupby_aggs == -1) {
      eff_max_gb = std::min(eff_max_gb, 4);
    }
    const int eff_max_freq =
        (plan.use_freq && (n_fp_cat >= 1 || n_fp_num >= 1)) ? (is_max_fp ? 16 : 12) : 0;
    const int eff_min_freq_card = (req.freq_encoding == -1) ? 16 : 2;
    int eff_row_stats = 0;
    if (req.row_stats == 1) {
      eff_row_stats = (n_fp_num >= 6) ? 1 : 0;
    } else if (plan.use_row_stats && n_fp_cont >= 20) {
      eff_row_stats = 2;
    }
    const int eff_svd_rank = plan.use_sparse_svd ? req.sparse_svd_rank : 0;
    const double eff_min_inter_gain =
        (req.feature_interactions == -1)
            ? std::max(0.02, 0.5 / std::sqrt(static_cast<double>(std::max<int64_t>(req.n_rows, 1))))
            : 0.015;

    plan.eff_max_inter = eff_max_inter;
    plan.eff_max_gb = eff_max_gb;
    plan.eff_low_card_gb = eff_low_card_gb;
    plan.eff_max_freq = eff_max_freq;
    plan.eff_min_freq_card = eff_min_freq_card;
    plan.eff_row_stats = eff_row_stats;
    plan.eff_svd_rank = eff_svd_rank;
    plan.eff_min_inter_gain = eff_min_inter_gain;
    plan.apply_feature_pool = (eff_max_inter > 0 || eff_max_gb > 0 || eff_max_freq > 0 ||
                               eff_row_stats > 0 || eff_svd_rank > 0);
  }

  // 8. Oblique gating & density resolution.
  // When oblique_n_num_cols is explicitly supplied (>= 0), use that post-transform numeric width directly;
  // otherwise determine pre-transform eligibility across original numerics, CatCTR, and FeaturePool.
  plan.oblique_uses_orig_num = (req.n_orig_num >= 2);
  if (req.oblique_n_num_cols >= 0) {
    plan.apply_oblique = req.include_oblique && (req.oblique_n_num_cols >= 2);
  } else {
    plan.apply_oblique =
        req.include_oblique && (plan.oblique_uses_orig_num || plan.apply_cat_ctr || plan.apply_feature_pool);
  }
  plan.expect_nested_ctr_ob_policy =
      (!plan.oblique_uses_orig_num) &&
      (req.cat_ctr_nested == 1 ||
       (req.cat_ctr_nested == -1 && max_ctr_card >= 64 &&
        req.n_rows >= 400 && req.n_rows <= 150000 && req.nfold <= 10));
  const int ob_n_cols = (req.oblique_n_num_cols >= 0) ? req.oblique_n_num_cols : req.n_orig_num;
  plan.oblique_densities = ResolveObliqueDensities(req.oblique_densities, ob_n_cols);

  // 9. NA-summary gating.
  if (req.n_raw_features >= 1) {
    plan.apply_na_summary = (req.missing_summary == 1) ||
                            (req.missing_summary == -1 && !plan.has_fixed_width_params &&
                             req.na_rate >= 0.01 && req.n_raw_features >= 4);
    plan.na_summary_blocks = plan.apply_na_summary ? std::min(4, req.n_raw_features) : 0;
  }

  // 10. Effective sparse gain threshold.
  if (req.n_rows >= 500 && req.n_raw_features >= 30 &&
      req.sparse_gain_threshold < req.sparse_missing_threshold) {
    plan.effective_sparse_gain_threshold = req.sparse_gain_threshold;
  } else {
    plan.effective_sparse_gain_threshold = 1.0;
  }

  return plan;
}

std::string PlanEnsembleAutoGatingJSON(const char* request_json, const char* base_params_str) {
  if (request_json == nullptr) {
    Log::Fatal("FLC_EnsemblePlanAutoGating: request_json must not be null");
  }
  std::string err;
  const Json parsed = Json::parse(request_json, &err);
  if (!err.empty() || !parsed.is_object()) {
    Log::Fatal("FLC_EnsemblePlanAutoGating: invalid request_json object: %s",
               err.empty() ? "expected JSON object" : err.c_str());
  }
  const auto& obj = parsed.object_items();
  const auto& known_keys = KnownRequestKeys();
  for (const auto& kv : obj) {
    if (known_keys.find(kv.first) == known_keys.end()) {
      Log::Fatal("FLC_EnsemblePlanAutoGating: unknown request field '%s'", kv.first.c_str());
    }
  }

  EnsembleAutoGatingRequest req;
  req.task = GetJsonStr(obj, "task", "binary");
  req.preset = GetJsonStr(obj, "preset", "standard");
  req.default_device_type = GetJsonStr(obj, "default_device_type", "cpu");
  req.n_rows = GetJsonInt64(obj, "n_rows", 0);
  req.n_raw_features = GetJsonInt(obj, "n_raw_features", 0);
  req.num_class = GetJsonInt(obj, "num_class", 1);
  req.nfold = GetJsonInt(obj, "nfold", 5);
  req.min_class_count = GetJsonInt64(obj, "min_class_count", 0);
  req.minority_rate = GetJsonDouble(obj, "minority_rate", -1.0);
  req.imbalance_threshold = GetJsonDouble(obj, "imbalance_threshold", 0.2);
  req.na_rate = GetJsonDouble(obj, "na_rate", 0.0);
  req.n_orig_num = GetJsonInt(obj, "n_orig_num", 0);
  req.n_cat = GetJsonInt(obj, "n_cat", 0);
  req.n_promoted_bin = GetJsonInt(obj, "n_promoted_bin", 0);
  req.n_fp_num = GetJsonInt(obj, "n_fp_num", -1);
  req.n_fp_cont_num = GetJsonInt(obj, "n_fp_cont_num", -1);

  if (const auto it = obj.find("ctr_cat_cards"); it != obj.end() && !it->second.is_null()) {
    if (!it->second.is_array()) {
      Log::Fatal("FLC_EnsemblePlanAutoGating: field 'ctr_cat_cards' must be an array of ints");
    }
    req.ctr_cat_cards.reserve(it->second.array_items().size());
    for (const auto& el : it->second.array_items()) {
      req.ctr_cat_cards.push_back(CheckedJsonInt32(el, "ctr_cat_cards"));
    }
  }

  req.is_sparse = GetJsonBool(obj, "is_sparse", false);
  req.has_inf = GetJsonBool(obj, "has_inf", false);
  req.has_custom_specs = GetJsonBool(obj, "has_custom_specs", false);
  req.has_compression = GetJsonBool(obj, "has_compression", false);
  req.small_n_scaling = GetJsonBool(obj, "small_n_scaling", true);
  req.include_oblique = GetJsonBool(obj, "include_oblique", true);
  req.reg_rec_huber = GetJsonBool(obj, "reg_rec_huber", false);
  req.reg_rec_log1p = GetJsonBool(obj, "reg_rec_log1p", false);
  req.reg_y_min = GetJsonDouble(obj, "reg_y_min", 0.0);

  req.imbalance = GetJsonInt(obj, "imbalance", -1);
  req.skewed_target = GetJsonInt(obj, "skewed_target", -1);
  req.include_linear_trees = GetJsonInt(obj, "include_linear_trees", -1);
  req.include_sparse_oblique = GetJsonInt(obj, "include_sparse_oblique", -1);
  req.cat_ctr = GetJsonInt(obj, "cat_ctr", -1);
  req.cat_ctr_rsfc = GetJsonInt(obj, "cat_ctr_rsfc", -1);
  req.cat_ctr_nested = GetJsonInt(obj, "cat_ctr_nested", -1);
  req.feature_interactions = GetJsonInt(obj, "feature_interactions", -1);
  req.groupby_aggs = GetJsonInt(obj, "groupby_aggs", -1);
  req.freq_encoding = GetJsonInt(obj, "freq_encoding", -1);
  req.row_stats = GetJsonInt(obj, "row_stats", -1);
  req.sparse_svd = GetJsonInt(obj, "sparse_svd", -1);
  req.missing_summary = GetJsonInt(obj, "missing_summary", -1);
  req.sparse_pruning = GetJsonInt(obj, "sparse_pruning", -1);
  req.rff_kernel = GetJsonInt(obj, "rff_kernel", -1);
  req.neural_tabular = GetJsonInt(obj, "neural_tabular", -1);

  req.sparse_svd_rank = GetJsonInt(obj, "sparse_svd_rank", 16);
  req.cat_high_card_threshold = GetJsonInt(obj, "cat_high_card_threshold", 32);
  req.sparse_missing_threshold = GetJsonDouble(obj, "sparse_missing_threshold", 0.95);
  req.sparse_gain_threshold = GetJsonDouble(obj, "sparse_gain_threshold", 0.5);
  req.rff_n_features = GetJsonInt(obj, "rff_n_features", 128);
  req.oblique_n_num_cols = GetJsonInt(obj, "oblique_n_num_cols", -1);

  if (const auto it = obj.find("oblique_densities"); it != obj.end() && !it->second.is_null()) {
    if (!it->second.is_array()) {
      Log::Fatal("FLC_EnsemblePlanAutoGating: field 'oblique_densities' must be an array of numbers");
    }
    req.oblique_densities.reserve(it->second.array_items().size());
    for (const auto& el : it->second.array_items()) {
      if (!el.is_number()) {
        Log::Fatal("FLC_EnsemblePlanAutoGating: 'oblique_densities' elements must be numbers");
      }
      req.oblique_densities.push_back(el.number_value());
    }
  }

  const EnsembleAutoGatingPlan plan = PlanEnsembleAutoGating(req, base_params_str);

  Json::array ob_dens_json;
  ob_dens_json.reserve(plan.oblique_densities.size());
  for (double d : plan.oblique_densities) {
    ob_dens_json.emplace_back(d);
  }

  Json::object out_obj;
  out_obj["imbalance_applied"] = Json(plan.imbalance_applied);
  out_obj["effective_tail_bin_fraction"] = Json(plan.effective_tail_bin_fraction);
  out_obj["effective_device_type"] = Json(plan.effective_device_type);
  out_obj["is_cuda_dev"] = Json(plan.is_cuda_dev);
  out_obj["has_fixed_width_params"] = Json(plan.has_fixed_width_params);
  out_obj["base_linear_tree"] = Json(plan.base_linear_tree);
  out_obj["base_has_missing_value_policy"] = Json(plan.base_has_missing_value_policy);
  out_obj["base_has_min_sum_hessian_in_leaf"] = Json(plan.base_has_min_sum_hessian_in_leaf);
  out_obj["base_has_max_cat_bins"] = Json(plan.base_has_max_cat_bins);
  out_obj["base_has_max_bin"] = Json(plan.base_has_max_bin);
  out_obj["base_has_tail_bin_fraction"] = Json(plan.base_has_tail_bin_fraction);
  out_obj["base_split_axis_is_sparse_oblique"] = Json(plan.base_split_axis_is_sparse_oblique);
  out_obj["use_small_n"] = Json(plan.use_small_n);
  out_obj["reg_l2_ok"] = Json(plan.reg_l2_ok);
  out_obj["lin_compat_ok"] = Json(plan.lin_compat_ok);
  out_obj["disallow_gbdt_pl"] = Json(plan.disallow_gbdt_pl);
  out_obj["disallow_sparse_oblique"] = Json(plan.disallow_sparse_oblique);
  out_obj["disallow_oblivious"] = Json(plan.disallow_oblivious);
  out_obj["strip_rf_breiman_leaves"] = Json(plan.strip_rf_breiman_leaves);
  out_obj["rff_obj_ok"] = Json(plan.rff_obj_ok);
  out_obj["rff_error_code"] = Json(plan.rff_error_code);
  out_obj["neural_error_code"] = Json(plan.neural_error_code);
  out_obj["skew_error_code"] = Json(plan.skew_error_code);
  out_obj["apply_skewed_regression"] = Json(plan.apply_skewed_regression);
  out_obj["want_huber"] = Json(plan.want_huber);
  out_obj["want_log1p"] = Json(plan.want_log1p);
  out_obj["apply_linear_trees"] = Json(plan.apply_linear_trees);
  out_obj["sparse_oblique_error_code"] = Json(plan.sparse_oblique_error_code);
  out_obj["apply_sparse_oblique"] = Json(plan.apply_sparse_oblique);
  out_obj["cat_ctr_error_code"] = Json(plan.cat_ctr_error_code);
  out_obj["should_apply_cat_ctr"] = Json(plan.should_apply_cat_ctr);
  out_obj["apply_cat_ctr"] = Json(plan.apply_cat_ctr);
  out_obj["apply_cat_ctr_rsfc"] = Json(plan.apply_cat_ctr_rsfc);
  out_obj["eff_max_rsfc"] = Json(plan.eff_max_rsfc);
  out_obj["eff_rsfc_min_gain"] = Json(plan.eff_rsfc_min_gain);
  out_obj["effective_cat_high_card_threshold"] = Json(plan.effective_cat_high_card_threshold);
  out_obj["fp_error_code"] = Json(plan.fp_error_code);
  out_obj["apply_feature_pool"] = Json(plan.apply_feature_pool);
  out_obj["use_fi"] = Json(plan.use_fi);
  out_obj["use_gb"] = Json(plan.use_gb);
  out_obj["use_freq"] = Json(plan.use_freq);
  out_obj["use_row_stats"] = Json(plan.use_row_stats);
  out_obj["use_sparse_svd"] = Json(plan.use_sparse_svd);
  out_obj["eff_max_inter"] = Json(plan.eff_max_inter);
  out_obj["eff_max_gb"] = Json(plan.eff_max_gb);
  out_obj["eff_low_card_gb"] = Json(plan.eff_low_card_gb);
  out_obj["eff_max_freq"] = Json(plan.eff_max_freq);
  out_obj["eff_min_freq_card"] = Json(plan.eff_min_freq_card);
  out_obj["eff_row_stats"] = Json(plan.eff_row_stats);
  out_obj["eff_svd_rank"] = Json(plan.eff_svd_rank);
  out_obj["eff_min_inter_gain"] = Json(plan.eff_min_inter_gain);
  out_obj["apply_oblique"] = Json(plan.apply_oblique);
  out_obj["oblique_uses_orig_num"] = Json(plan.oblique_uses_orig_num);
  out_obj["expect_nested_ctr_ob_policy"] = Json(plan.expect_nested_ctr_ob_policy);
  out_obj["oblique_densities"] = Json(std::move(ob_dens_json));
  out_obj["apply_na_summary"] = Json(plan.apply_na_summary);
  out_obj["na_summary_blocks"] = Json(plan.na_summary_blocks);
  out_obj["effective_sparse_gain_threshold"] = Json(plan.effective_sparse_gain_threshold);
  return Json(std::move(out_obj)).dump();
}

void ClassifyEnsembleSpecs(
    const char* task_str,
    const char* default_device_type,
    const char* base_params_str,
    int num_specs,
    const char* const* spec_names,
    const char* const* spec_params_strs,
    const int32_t* explicit_archetypes,
    const uint32_t* spec_input_flags,
    int32_t* out_archetype_ids,
    int32_t* out_boosting_kinds,
    uint32_t* out_spec_flags,
    uint32_t* out_compat_flags) {
  const char* kCaller = "FLC_EnsembleClassifySpecs";
  const PlannerTask task = ParseTask(task_str, kCaller);
  if (num_specs < 0) {
    Log::Fatal("%s: num_specs must be >= 0, got %d", kCaller, num_specs);
  }
  const std::string default_dev =
      ToLowerTrimmed((default_device_type != nullptr && *default_device_type != '\0') ? default_device_type : "cpu");
  const ParamMap base_canon = ParseCanonicalParams(base_params_str, kCaller);

  CheckScalarLeaves(base_canon, base_canon, "base_params", kCaller);
  const bool disallow_gbdt_pl = BaseParamsDisallowGbdtPl(base_canon, kCaller);
  const bool disallow_so = BaseParamsDisallowSparseOblique(base_canon, default_dev, kCaller);
  const bool disallow_obliv = BaseParamsDisallowOblivious(base_canon, default_dev, kCaller);
  const bool has_monotone = GetTruthy(base_canon, "monotone_constraints");
  const bool has_fixed_width = BaseParamsHaveFixedWidth(base_canon);

  uint32_t compat_flags = 0u;
  if (disallow_gbdt_pl) compat_flags |= kCompatDisallowGbdtPl;
  if (disallow_so) compat_flags |= kCompatDisallowSparseOblique;
  if (disallow_obliv) compat_flags |= kCompatDisallowOblivious;
  if (has_monotone) compat_flags |= kCompatHasMonotoneConstraints;
  if (has_fixed_width) compat_flags |= kCompatHasFixedWidthParams;

  const double base_sigmoid = [&]() -> double {
    const auto it = base_canon.find("sigmoid");
    if (it == base_canon.end() || it->second.IsNull()) {
      return 1.0;
    }
    return it->second.AsDouble(1.0, /*or_default_if_falsy=*/false, "sigmoid", kCaller);
  }();
  const bool base_reg_sqrt = GetBoolParam(base_canon, "reg_sqrt", false);
  const std::string base_reg_obj = CanonicalRegObj(GetLowerStr(base_canon, "objective", "regression"));
  const bool base_non_l2_reg = (task == PlannerTask::kRegression) && (base_reg_obj != "regression" || base_reg_sqrt);

  // Parse and evaluate all specs into temporary buffers before committing to caller outputs
  // so an error on a later spec never leaves earlier output slots partially mutated.
  std::vector<int32_t> tmp_archs(static_cast<size_t>(num_specs));
  std::vector<int32_t> tmp_kinds(static_cast<size_t>(num_specs));
  std::vector<uint32_t> tmp_sflags(static_cast<size_t>(num_specs));

  for (int i = 0; i < num_specs; ++i) {
    const std::string sp_name = (spec_names != nullptr && spec_names[i] != nullptr) ? std::string(spec_names[i]) : "";
    const char* sp_pstr = (spec_params_strs != nullptr) ? spec_params_strs[i] : nullptr;
    const ParamMap sp_canon = ParseCanonicalParams(sp_pstr, kCaller);
    CheckScalarLeaves(base_canon, sp_canon, sp_name, kCaller);
    const int32_t exp_arch = (explicit_archetypes != nullptr) ? explicit_archetypes[i] : -1;
    const uint32_t in_flags = (spec_input_flags != nullptr) ? spec_input_flags[i] : 0u;

    if (out_archetype_ids != nullptr) {
      tmp_archs[static_cast<size_t>(i)] =
          ComputeSpecArchetypeId(base_canon, sp_canon, sp_name, exp_arch, in_flags, kCaller);
    }
    if (out_boosting_kinds != nullptr) {
      ParamMap merged = base_canon;
      for (const auto& kv : sp_canon) {
        merged[kv.first] = kv.second;
      }
      tmp_kinds[static_cast<size_t>(i)] = ResolveBoostingKind(merged);
    }
    if (out_spec_flags != nullptr) {
      const bool is_lin = IsLinearSpec(base_canon, sp_canon);
      const bool is_so = IsSparseObliqueSpec(base_canon, sp_canon);
      const bool has_alt_reg = HasAltRegressionObjective(base_canon, sp_canon, task);
      const bool lin_split_gain = GetBoolParam(sp_canon, "linear_split_gain", false);
      const bool is_obliv = (GetLowerStr(sp_canon, "tree_growth", "leaf_wise") == "oblivious");
      const bool has_rf_breiman = GetBoolParam(sp_canon, "rf_breiman_leaves", false);
      const bool has_tt = (in_flags & kSpecInHasTargetTransform) != 0u;
      const bool is_log1p = (in_flags & kSpecInLog1p) != 0u;
      const bool is_signed = (in_flags & kSpecInSignedMagnitude) != 0u;

      bool sigmoid_mismatch = false;
      if (const auto it_sig = sp_canon.find("sigmoid"); it_sig != sp_canon.end() && !it_sig->second.IsNull()) {
        const double sp_sig = it_sig->second.AsDouble(std::numeric_limits<double>::quiet_NaN(),
                                                      /*or_default_if_falsy=*/false, "sigmoid", kCaller);
        sigmoid_mismatch = (sp_sig != base_sigmoid);
      }

      const bool sp_reg_sqrt = [&]() {
        const auto it = sp_canon.find("reg_sqrt");
        if (it != sp_canon.end() && !it->second.IsNull()) {
          return it->second.ParseBool();
        }
        return base_reg_sqrt;
      }();
      const bool needs_alt_reg_group =
          has_alt_reg || (task == PlannerTask::kRegression && (base_non_l2_reg || sp_reg_sqrt));

      const bool log1p_invalid_reg_sqrt = GetBoolParam(sp_canon, "reg_sqrt", false) || base_reg_sqrt;
      bool log1p_invalid_obj = false;
      if (const auto it_obj = sp_canon.find("objective"); it_obj != sp_canon.end()) {
        log1p_invalid_obj = (CanonicalRegObj(it_obj->second.AsLowerString()) != "regression");
      } else if ((has_tt && !is_log1p) || is_signed) {
        log1p_invalid_obj = (CanonicalRegObj(GetLowerStr(base_canon, "objective", "regression")) != "regression");
      }

      uint32_t sf = 0u;
      if (is_lin) sf |= kSpecOutIsLinear;
      if (is_so) sf |= kSpecOutIsSparseOblique;
      if (has_alt_reg) sf |= kSpecOutHasAltRegObj;
      if (lin_split_gain) sf |= kSpecOutLinearSplitGain;
      if (is_obliv) sf |= kSpecOutIsOblivious;
      if (has_rf_breiman) sf |= kSpecOutHasRfBreimanLeaves;
      if (disallow_gbdt_pl && lin_split_gain) sf |= kSpecOutFilterGbdtPl;
      if (disallow_obliv && is_obliv) sf |= kSpecOutFilterOblivious;
      if (is_signed) {
        sf |= kSpecOutGroupSignedMagnitude;
      } else if (is_log1p) {
        sf |= kSpecOutGroupLog1p;
      } else if (has_tt) {
        sf |= kSpecOutGroupTransformed;
      } else {
        if (is_lin) {
          sf |= kSpecOutGroupLinear;
        } else if (is_so) {
          sf |= kSpecOutGroupSparseOblique;
        } else if (needs_alt_reg_group) {
          sf |= kSpecOutGroupAltObj;
        } else {
          sf |= kSpecOutGroupNonLinear;
        }
      }
      if (sigmoid_mismatch) sf |= kSpecOutSigmoidMismatch;
      if (log1p_invalid_reg_sqrt) sf |= kSpecOutLog1pInvalidRegSqrt;
      if (log1p_invalid_obj) sf |= kSpecOutLog1pInvalidObj;
      if ((has_tt && !is_log1p) || is_signed) {
        // the trainer refuses these too; checking here keeps the answer independent of a time limit
        ParamMap merged = base_canon;
        for (const auto& kv : sp_canon) merged[kv.first] = kv.second;
        const auto it_shrink = merged.find("model_shrink_rate");
        const double shrink = (it_shrink == merged.end())
                                  ? 0.0
                                  : it_shrink->second.AsDouble(0.0, /*or_default_if_falsy=*/true, "model_shrink_rate", kCaller);
        const bool refused_by_signed =
            is_signed && (GetBoolParam(merged, "reg_sqrt", false) || ResolveBoostingKind(merged) == kBoostingKindRf ||
                          GetTruthy(merged, "monotone_constraints") ||
                          GetLowerStr(merged, "tree_mode", "") == "vector_leaf");
        if (shrink > 0.0 || GetBoolParam(merged, "nesterov", false) || refused_by_signed) {
          sf |= kSpecOutUnsupportedParam;
        }
      }
      tmp_sflags[static_cast<size_t>(i)] = sf;
    }
  }

  // Commit all outputs atomically after validation succeeds.
  if (out_compat_flags != nullptr) {
    *out_compat_flags = compat_flags;
  }
  if (num_specs > 0) {
    if (out_archetype_ids != nullptr) {
      std::memcpy(out_archetype_ids, tmp_archs.data(), static_cast<size_t>(num_specs) * sizeof(int32_t));
    }
    if (out_boosting_kinds != nullptr) {
      std::memcpy(out_boosting_kinds, tmp_kinds.data(), static_cast<size_t>(num_specs) * sizeof(int32_t));
    }
    if (out_spec_flags != nullptr) {
      std::memcpy(out_spec_flags, tmp_sflags.data(), static_cast<size_t>(num_specs) * sizeof(uint32_t));
    }
  }
}

void BuildEnsembleSpecFeatureMasks(
    int n_raw,
    int n_after_ctr,
    int n_after_fp_inter,
    int n_after_fp,
    int n_after_oblique,
    int n_total_cols,
    const int8_t* sparse_mask,
    int sparse_mask_len,
    bool oblique_uses_orig_num,
    int fp_num_groupby,
    int fp_groupby_stride,
    int num_specs,
    const uint32_t* spec_mask_flags,
    int8_t* out_masks,
    int* out_any_masked) {
  if (n_raw < 0 || n_after_ctr < n_raw || n_after_fp_inter < n_after_ctr ||
      n_after_fp < n_after_fp_inter || n_after_oblique < n_after_fp || n_total_cols < n_after_oblique) {
    Log::Fatal(
        "FLC_EnsembleBuildSpecFeatureMasks: invalid monotonic column layout "
        "(n_raw=%d, n_after_ctr=%d, n_after_fp_inter=%d, n_after_fp=%d, n_after_oblique=%d, n_total_cols=%d)",
        n_raw, n_after_ctr, n_after_fp_inter, n_after_fp, n_after_oblique, n_total_cols);
  }
  if (num_specs < 0) {
    Log::Fatal("FLC_EnsembleBuildSpecFeatureMasks: num_specs must be >= 0, got %d", num_specs);
  }
  if (sparse_mask_len < 0 || sparse_mask_len > n_total_cols) {
    Log::Fatal("FLC_EnsembleBuildSpecFeatureMasks: sparse_mask_len (%d) must be in [0, n_total_cols=%d]",
               sparse_mask_len, n_total_cols);
  }
  if (sparse_mask_len > 0 && sparse_mask == nullptr) {
    Log::Fatal("FLC_EnsembleBuildSpecFeatureMasks: sparse_mask must not be null when sparse_mask_len=%d",
               sparse_mask_len);
  }
  if (fp_num_groupby < 0 || fp_groupby_stride < 0) {
    Log::Fatal("FLC_EnsembleBuildSpecFeatureMasks: fp_num_groupby (%d) and fp_groupby_stride (%d) must be >= 0",
               fp_num_groupby, fp_groupby_stride);
  }
  if (num_specs > 0 && spec_mask_flags == nullptr) {
    Log::Fatal("FLC_EnsembleBuildSpecFeatureMasks: spec_mask_flags must not be null when num_specs=%d", num_specs);
  }
  if (num_specs > 0 && n_total_cols > 0 && out_masks == nullptr) {
    Log::Fatal("FLC_EnsembleBuildSpecFeatureMasks: out_masks must not be null");
  }

  if (num_specs == 0 || n_total_cols == 0) {
    if (out_any_masked != nullptr) {
      *out_any_masked = 0;
    }
    return;
  }

  bool has_non_oblique = false;
  for (int i = 0; i < num_specs; ++i) {
    if ((spec_mask_flags[i] & kMaskIsOblique) == 0u) {
      has_non_oblique = true;
      break;
    }
  }
  const bool has_oblique_cols = (n_after_oblique > n_after_fp);

  int any_masked = 0;
  for (int i = 0; i < num_specs; ++i) {
    const uint32_t f = spec_mask_flags[i];
    const bool is_oblique = (f & kMaskIsOblique) != 0u;
    const bool is_sparse_pruned = (f & kMaskIsSparsePruned) != 0u;
    const bool is_no_interaction = (f & kMaskIsNoInteraction) != 0u;
    const bool is_sparse_oblique = (f & kMaskIsSparseOblique) != 0u;
    const bool is_linear = (f & kMaskIsLinear) != 0u;
    const bool include_ctr = (f & kMaskIncludeCtr) != 0u;
    const bool include_fp = (f & kMaskIncludeFp) != 0u;
    const bool include_na = (f & kMaskIncludeNa) != 0u;

    int8_t* row = out_masks + static_cast<size_t>(i) * static_cast<size_t>(n_total_cols);
    std::memset(row, 1, static_cast<size_t>(n_total_cols));

    // 1. Unified oblique vs non-oblique partition.
    if (has_oblique_cols && has_non_oblique) {
      if (!is_oblique) {
        std::memset(row + n_after_fp, 0, static_cast<size_t>(n_after_oblique - n_after_fp));
      } else if (oblique_uses_orig_num && n_after_ctr > n_raw) {
        std::memset(row + n_raw, 0, static_cast<size_t>(n_after_ctr - n_raw));
      }
    }

    // 2. Explicit per-section exclusions.
    if (!include_ctr && n_after_ctr > n_raw) {
      std::memset(row + n_raw, 0, static_cast<size_t>(n_after_ctr - n_raw));
    }
    if (!include_fp && n_after_fp > n_after_ctr) {
      std::memset(row + n_after_ctr, 0, static_cast<size_t>(n_after_fp - n_after_ctr));
    }
    if (!include_na && n_total_cols > n_after_oblique) {
      std::memset(row + n_after_oblique, 0, static_cast<size_t>(n_total_cols - n_after_oblique));
    }

    // 3. Sparse-oblique and linear-tree FeaturePool exclusions.
    if ((is_sparse_oblique || is_linear) && n_after_fp_inter > n_after_ctr) {
      std::memset(row + n_after_ctr, 0, static_cast<size_t>(n_after_fp_inter - n_after_ctr));
    }
    if (is_linear && fp_num_groupby > 0 && fp_groupby_stride == 5) {
      for (int g = 0; g < fp_num_groupby; ++g) {
        const int64_t rr_col = static_cast<int64_t>(n_after_fp_inter) + static_cast<int64_t>(g) * 5 + 4;
        if (rr_col < static_cast<int64_t>(n_after_fp)) {
          row[rr_col] = 0;
        }
      }
    }

    // 4. Sparse-pruned mask overlay.
    if (is_sparse_pruned && sparse_mask != nullptr && sparse_mask_len > 0) {
      for (int c = 0; c < sparse_mask_len; ++c) {
        if (sparse_mask[c] == 0) {
          row[c] = 0;
        }
      }
    }

    // 5. Interaction-masked families (only zero interactions if >= 1 feature remains active).
    if (is_no_interaction && n_after_fp_inter > n_after_ctr) {
      bool has_other_active = false;
      for (int c = 0; c < n_after_ctr; ++c) {
        if (row[c] != 0) {
          has_other_active = true;
          break;
        }
      }
      if (!has_other_active) {
        for (int c = n_after_fp_inter; c < n_total_cols; ++c) {
          if (row[c] != 0) {
            has_other_active = true;
            break;
          }
        }
      }
      if (has_other_active) {
        std::memset(row + n_after_ctr, 0, static_cast<size_t>(n_after_fp_inter - n_after_ctr));
      }
    }

    if (any_masked == 0) {
      for (int c = 0; c < n_total_cols; ++c) {
        if (row[c] == 0) {
          any_masked = 1;
          break;
        }
      }
    }
  }

  if (out_any_masked != nullptr) {
    *out_any_masked = any_masked;
  }
}

}  // namespace Falcata
