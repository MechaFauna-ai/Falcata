/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/config.h>
#include <Falcata/falcata_plan.h>

#include <Falcata/cuda/vector_cudahost.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/random.h>

#include <algorithm>
#include <cctype>
#include <limits>
#include <thread>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_driver_shim.hpp>
#ifdef USE_METAL
#include "../metal/metal_context.hpp"
#endif  // USE_METAL

namespace Falcata {

#ifdef USE_CUDA
// Defined in src/cuda/cuda_device_probe.cu, i.e. compiled by nvcc. Declared here
// rather than pulled in from a header because cuda_algorithms.hpp is device
// code and will not compile in a host TU.
size_t CUDASideSizeOfConfig();
bool CUDADeviceUsableByDefault(int device_id);
#endif  // USE_CUDA

namespace {

size_t EditDistance(const std::string& a, const std::string& b) {
  const size_t n = a.size();
  const size_t m = b.size();
  if (n == 0) return m;
  if (m == 0) return n;
  std::vector<size_t> prev(m + 1), curr(m + 1);
  for (size_t j = 0; j <= m; ++j) prev[j] = j;
  for (size_t i = 1; i <= n; ++i) {
    curr[0] = i;
    for (size_t j = 1; j <= m; ++j) {
      const size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
      curr[j] = std::min({prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost});
    }
    std::swap(prev, curr);
  }
  return prev[m];
}

void KV2MapCollect(std::unordered_map<std::string, std::vector<std::string>>* params,
                   std::vector<std::string>* malformed,
                   const char* kv) {
  if (kv == nullptr || kv[0] == '\0') {
    return;
  }
  const std::string raw(kv);
  const size_t eq_count = static_cast<size_t>(std::count(raw.begin(), raw.end(), '='));
  if (eq_count > 1 || raw[0] == '=') {
    malformed->emplace_back(raw);
    return;
  }
  const size_t eq_pos = raw.find('=');
  std::string key = Common::RemoveQuotationSymbol(
      Common::Trim(eq_pos == std::string::npos ? raw : raw.substr(0, eq_pos)));
  std::string value = (eq_pos == std::string::npos)
                          ? ""
                          : Common::RemoveQuotationSymbol(Common::Trim(raw.substr(eq_pos + 1)));
  if (key.size() > 0) {
    params->operator[](key).emplace_back(value);
  } else {
    malformed->emplace_back(raw);
  }
}

std::string FormatUnknownKeyEntries(std::vector<std::pair<std::string, std::string>> entries) {
  std::sort(entries.begin(), entries.end(),
            [](const std::pair<std::string, std::string>& a, const std::pair<std::string, std::string>& b) {
              return a.first < b.first;
            });
  entries.erase(std::unique(entries.begin(), entries.end(),
                            [](const std::pair<std::string, std::string>& a,
                               const std::pair<std::string, std::string>& b) {
                              return a.first == b.first;
                            }),
                entries.end());
  std::string out;
  for (size_t i = 0; i < entries.size(); ++i) {
    if (i > 0) {
      out += "; ";
    }
    out += "'" + entries[i].first + "'";
    const std::string hint = Config::UnknownParameterHint(entries[i].first, entries[i].second);
    if (!hint.empty()) {
      out += " (" + hint + ")";
    }
  }
  return out;
}

}  // namespace

bool Config::IsStrictParamsEnabled(const std::unordered_map<std::string, std::string>& params) {
  bool strict = false;
  if (params.count("strict_params") > 0) {
    GetBool(params, "strict_params", &strict);
    return strict;
  }
  if (params.count("strict_parameter_validation") > 0) {
    GetBool(params, "strict_parameter_validation", &strict);
    return strict;
  }
  return false;
}

std::string Config::UnknownParameterHint(const std::string& key, const std::string& value) {
  std::string lower = key;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  std::string lower_val = value;
  std::transform(lower_val.begin(), lower_val.end(), lower_val.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lower == "oblivious_tree" || lower == "oblivious" || lower == "oblivious_trees" ||
      lower == "symmetric_tree" || lower == "symmetric_trees") {
    return "use tree_growth=\"oblivious\" for symmetric/oblivious trees";
  }
  if (lower == "grow_policy" || lower == "growth_policy") {
    if (lower_val == "lossguide" || lower_val == "depthwise") {
      return "use tree_growth=\"leaf_wise\" or tree_growth=\"oblivious\"";
    }
    return "use tree_growth=\"oblivious\" for symmetric/oblivious trees";
  }
  if (lower.size() < 3) {
    return "";
  }
  size_t best_dist = std::numeric_limits<size_t>::max();
  std::string best_match;
  auto consider = [&](const std::string& cand) {
    const size_t max_len = std::max(lower.size(), cand.size());
    const size_t len_diff = (lower.size() > cand.size()) ? (lower.size() - cand.size()) : (cand.size() - lower.size());
    if (len_diff > 2 || len_diff >= best_dist) {
      return;
    }
    const size_t d = EditDistance(lower, cand);
    if (d <= 2 && d * 3 <= max_len && (d < best_dist || (d == best_dist && cand < best_match))) {
      best_dist = d;
      best_match = cand;
    }
  };
  for (const auto& canonical : parameter_set()) {
    consider(canonical);
  }
  for (const auto& kv : alias_table()) {
    consider(kv.first);
  }
  if (best_match.empty()) {
    return "";
  }
  auto alias_it = alias_table().find(best_match);
  if (alias_it != alias_table().end()) {
    return "did you mean '" + best_match + "' (alias of '" + alias_it->second + "')?";
  }
  return "did you mean '" + best_match + "'?";
}

void Config::CheckStrictUnknownKeys(const std::unordered_map<std::string, std::string>& params) {
  if (!IsStrictParamsEnabled(params)) {
    return;
  }
  std::vector<std::pair<std::string, std::string>> unknown_entries;
  for (const auto& pair : params) {
    if (alias_table().find(pair.first) == alias_table().end() &&
        parameter_set().find(pair.first) == parameter_set().end()) {
      unknown_entries.emplace_back(pair.first, pair.second);
    }
  }
  if (!unknown_entries.empty()) {
    const std::string details = FormatUnknownKeyEntries(std::move(unknown_entries));
    Log::Fatal("Unknown parameter%s (strict_params=true): %s",
               details.find("; ") != std::string::npos ? "s" : "", details.c_str());
  }
}

void Config::ValidateParameterKeys(const int32_t num_keys, const char* const* keys,
                                   const char* const* values, const int32_t strict_flag) {
  if (strict_flag == 0 || num_keys <= 0 || keys == nullptr) {
    return;
  }
  std::vector<std::pair<std::string, std::string>> unknown_entries;
  for (int32_t i = 0; i < num_keys; ++i) {
    const std::string k = (keys[i] != nullptr) ? std::string(keys[i]) : std::string();
    const std::string v = (values != nullptr && values[i] != nullptr) ? std::string(values[i]) : std::string();
    if (alias_table().find(k) == alias_table().end() &&
        parameter_set().find(k) == parameter_set().end()) {
      unknown_entries.emplace_back(k, v);
    }
  }
  if (!unknown_entries.empty()) {
    const std::string details = FormatUnknownKeyEntries(std::move(unknown_entries));
    Log::Fatal("Unknown parameter%s (strict_params=true): %s",
               details.find("; ") != std::string::npos ? "s" : "", details.c_str());
  }
}

void Config::ValidateParameters(const char* parameters) {
  if (parameters == nullptr || parameters[0] == '\0') {
    return;
  }
  std::unordered_map<std::string, std::vector<std::string>> all_params;
  std::vector<std::string> malformed;
  auto args = Common::Split(parameters, " \t\n\r");
  for (const auto& arg : args) {
    const std::string trimmed = Common::Trim(arg);
    if (!trimmed.empty()) {
      KV2MapCollect(&all_params, &malformed, trimmed.c_str());
    }
  }
  std::unordered_map<std::string, std::string> first_params;
  first_params.reserve(all_params.size());
  for (const auto& pair : all_params) {
    if (!pair.second.empty()) {
      first_params.emplace(pair.first, pair.second[0]);
    }
  }
  if (!IsStrictParamsEnabled(first_params)) {
    // Reject malformed strict_params / strict_parameter_validation tokens even if not parsed into map.
    for (const auto& tok : malformed) {
      if (tok.rfind("strict_params=", 0) == 0 || tok.rfind("strict_parameter_validation=", 0) == 0) {
        Log::Fatal("Malformed strict parameter token: '%s'", tok.c_str());
      }
    }
    return;
  }
  std::vector<std::pair<std::string, std::string>> unknown_entries;
  for (const auto& tok : malformed) {
    unknown_entries.emplace_back(tok, "");
  }
  for (const auto& pair : first_params) {
    if (alias_table().find(pair.first) == alias_table().end() &&
        parameter_set().find(pair.first) == parameter_set().end()) {
      unknown_entries.emplace_back(pair.first, pair.second);
    }
  }
  if (!unknown_entries.empty()) {
    const std::string details = FormatUnknownKeyEntries(std::move(unknown_entries));
    Log::Fatal("Unknown parameter%s (strict_params=true): %s",
               details.find("; ") != std::string::npos ? "s" : "", details.c_str());
  }
}

void Config::KV2Map(std::unordered_map<std::string, std::vector<std::string>>* params, const char* kv) {
  std::vector<std::string> malformed;
  KV2MapCollect(params, &malformed, kv);
  for (const auto& tok : malformed) {
    Log::Warning("Unknown parameter %s", tok.c_str());
  }
}

void GetFirstValueAsInt(const std::unordered_map<std::string, std::vector<std::string>>& params, std::string key, int* out) {
  const auto pair = params.find(key);
  if (pair != params.end()) {
    auto candidate = pair->second[0].c_str();
    if (!Common::AtoiAndCheck(candidate, out)) {
      Log::Fatal("Parameter %s should be of type int, got \"%s\"", key.c_str(), candidate);
    }
  }
}

void Config::SetVerbosity(const std::unordered_map<std::string, std::vector<std::string>>& params) {
  int verbosity = 1;

  // if "verbosity" was found in params, prefer that to any other aliases
  const auto verbosity_iter = params.find("verbosity");
  if (verbosity_iter != params.end()) {
    GetFirstValueAsInt(params, "verbosity", &verbosity);
  } else {
    // if "verbose" was found in params and "verbosity" was not, use that value
    const auto verbose_iter = params.find("verbose");
    if (verbose_iter != params.end()) {
      GetFirstValueAsInt(params, "verbose", &verbosity);
    } else {
      // if "verbosity" and "verbose" were both missing from params, don't modify Falcata's log level
      return;
    }
  }

  // otherwise, update Falcata's log level based on the passed-in value
  if (verbosity < 0) {
    Falcata::Log::ResetLogLevel(Falcata::LogLevel::Fatal);
  } else if (verbosity == 0) {
    Falcata::Log::ResetLogLevel(Falcata::LogLevel::Warning);
  } else if (verbosity == 1) {
    Falcata::Log::ResetLogLevel(Falcata::LogLevel::Info);
  } else {
    Falcata::Log::ResetLogLevel(Falcata::LogLevel::Debug);
  }
}

void Config::KeepFirstValues(const std::unordered_map<std::string, std::vector<std::string>>& params, std::unordered_map<std::string, std::string>* out) {
  for (auto pair = params.begin(); pair != params.end(); ++pair) {
    auto name = pair->first.c_str();
    auto values = pair->second;
    out->emplace(name, values[0]);
    for (size_t i = 1; i < pair->second.size(); ++i) {
      Log::Warning("%s is set=%s, %s=%s will be ignored. Current value: %s=%s",
        name, values[0].c_str(),
        name, values[i].c_str(),
        name, values[0].c_str());
    }
  }
}

std::unordered_map<std::string, std::string> Config::Str2Map(const char* parameters) {
  std::unordered_map<std::string, std::vector<std::string>> all_params;
  std::unordered_map<std::string, std::string> params;
  std::vector<std::string> malformed;
  auto args = Common::Split(parameters, " \t\n\r");
  for (auto arg : args) {
    const std::string trimmed = Common::Trim(arg);
    if (!trimmed.empty()) {
      KV2MapCollect(&all_params, &malformed, trimmed.c_str());
    }
  }
  SetVerbosity(all_params);
  KeepFirstValues(all_params, &params);
  if (!malformed.empty()) {
    if (IsStrictParamsEnabled(params)) {
      std::vector<std::pair<std::string, std::string>> entries;
      entries.reserve(malformed.size());
      for (const auto& tok : malformed) {
        entries.emplace_back(tok, "");
      }
      const std::string details = FormatUnknownKeyEntries(std::move(entries));
      Log::Fatal("Unknown parameter%s (strict_params=true): %s",
                 details.find("; ") != std::string::npos ? "s" : "", details.c_str());
    }
    for (const auto& tok : malformed) {
      if (tok.rfind("strict_params=", 0) == 0 || tok.rfind("strict_parameter_validation=", 0) == 0) {
        Log::Fatal("Malformed strict parameter token: '%s'", tok.c_str());
      }
      Log::Warning("Unknown parameter %s", tok.c_str());
    }
  }
  ParameterAlias::KeyAliasTransform(&params);
  return params;
}

void GetBoostingType(const std::unordered_map<std::string, std::string>& params, std::string* boosting) {
  std::string value;
  if (Config::GetString(params, "boosting", &value)) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c){ return std::tolower(c); });
    if (value == std::string("gbdt") || value == std::string("gbrt")) {
      *boosting = "gbdt";
    } else if (value == std::string("dart")) {
      *boosting = "dart";
    } else if (value == std::string("goss")) {
      *boosting = "goss";
    } else if (value == std::string("rf") || value == std::string("random_forest")) {
      *boosting = "rf";
    } else {
      Log::Fatal("Unknown boosting type %s", value.c_str());
    }
  }
}

void GetDataSampleStrategy(const std::unordered_map<std::string, std::string>& params, std::string* strategy) {
  std::string value;
  if (Config::GetString(params, "data_sample_strategy", &value)) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c){ return std::tolower(c); });
    if (value == std::string("goss")) {
      *strategy = "goss";
    } else if (value == std::string("bagging")) {
      *strategy = "bagging";
    } else if (value == std::string("mvs")) {
      *strategy = "mvs";
    } else {
      Log::Fatal("Unknown sample strategy %s", value.c_str());
    }
  }
}

void ParseMetrics(const std::string& value, std::vector<std::string>* out_metric) {
  std::unordered_set<std::string> metric_sets;
  out_metric->clear();
  std::vector<std::string> metrics = Common::Split(value.c_str(), ',');
  for (auto& met : metrics) {
    auto type = ParseMetricAlias(met);
    if (metric_sets.count(type) <= 0) {
      out_metric->push_back(type);
      metric_sets.insert(type);
    }
  }
}

void GetObjectiveType(const std::unordered_map<std::string, std::string>& params, std::string* objective) {
  std::string value;
  if (Config::GetString(params, "objective", &value)) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c){ return std::tolower(c); });
    *objective = ParseObjectiveAlias(value);
  }
}

void GetMetricType(const std::unordered_map<std::string, std::string>& params, const std::string& objective, std::vector<std::string>* metric) {
  std::string value;
  if (Config::GetString(params, "metric", &value)) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c){ return std::tolower(c); });
    ParseMetrics(value, metric);
  }
  // add names of objective function if not providing metric
  if (metric->empty() && value.size() == 0) {
    ParseMetrics(objective, metric);
  }
}

void GetTaskType(const std::unordered_map<std::string, std::string>& params, TaskType* task) {
  std::string value;
  if (Config::GetString(params, "task", &value)) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c){ return std::tolower(c); });
    if (value == std::string("train") || value == std::string("training")) {
      *task = TaskType::kTrain;
    } else if (value == std::string("predict") || value == std::string("prediction")
               || value == std::string("test")) {
      *task = TaskType::kPredict;
    } else if (value == std::string("convert_model")) {
      *task = TaskType::kConvertModel;
    } else if (value == std::string("refit") || value == std::string("refit_tree")) {
      *task = TaskType::KRefitTree;
    } else if (value == std::string("save_binary")) {
      *task = TaskType::kSaveBinary;
    } else {
      Log::Fatal("Unknown task type %s", value.c_str());
    }
  }
}

void GetDeviceType(const std::unordered_map<std::string, std::string>& params, std::string* device_type) {
  std::string value;
  if (Config::GetString(params, "device_type", &value)) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c){ return std::tolower(c); });
    if (value == std::string("cpu")) {
      *device_type = "cpu";
    } else if (value == std::string("gpu")) {
      // device_type=gpu selected the OpenCL backend inherited from LightGBM, which was removed; it now routes to cuda
      Log::Warning("device_type=gpu (the OpenCL backend) has been removed; routing to device_type=cuda. "
                   "'gpu' will be removed in a future version -- use 'cuda'.");
      *device_type = "cuda";
    } else if (value == std::string("cuda")) {
      *device_type = "cuda";
    } else if (value == std::string("metal")) {
      *device_type = "metal";
    } else {
      Log::Fatal("Unknown device type %s", value.c_str());
    }
  }
}

void GetTreeLearnerType(const std::unordered_map<std::string, std::string>& params, std::string* tree_learner) {
  std::string value;
  if (Config::GetString(params, "tree_learner", &value)) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c){ return std::tolower(c); });
    if (value == std::string("serial")) {
      *tree_learner = "serial";
    } else if (value == std::string("feature") || value == std::string("feature_parallel")) {
      *tree_learner = "feature";
    } else if (value == std::string("data") || value == std::string("data_parallel")) {
      *tree_learner = "data";
    } else if (value == std::string("voting") || value == std::string("voting_parallel")) {
      *tree_learner = "voting";
    } else {
      Log::Fatal("Unknown tree learner type %s", value.c_str());
    }
  }
}

void Config::GetAucMuWeights() {
  // Only explicit weights are expanded here (their size is the user's): the default all-ones matrix is
  // num_class x num_class and only the auc_mu metric reads it, so AucMuMetric builds it. Building it on every
  // Config::Set took num_class^2 doubles for any Dataset, Booster, prediction or reset (num_class=65536: 32 GB).
  auc_mu_weights_matrix.clear();
  if (auc_mu_weights.empty()) {
    return;
  }
  const int64_t num_weights = static_cast<int64_t>(num_class) * num_class;
  if (num_class <= 0 || static_cast<int64_t>(auc_mu_weights.size()) != num_weights) {
    Log::Fatal("auc_mu_weights must have %s elements (num_class squared), but found %zu",
               std::to_string(num_weights).c_str(), auc_mu_weights.size());
  }
  auc_mu_weights_matrix = std::vector<std::vector<double>> (num_class, std::vector<double>(num_class, 0));
  for (size_t i = 0; i < static_cast<size_t>(num_class); ++i) {
    for (size_t j = 0; j < static_cast<size_t>(num_class); ++j) {
      if (i == j) {
        auc_mu_weights_matrix[i][j] = 0;
        if (std::fabs(auc_mu_weights[i * num_class + j]) > kZeroThreshold) {
          Log::Info("AUC-mu matrix must have zeros on diagonal. Overwriting value in position %zu of auc_mu_weights with 0.", i * num_class + j);
        }
      } else {
        if (std::fabs(auc_mu_weights[i * num_class + j]) < kZeroThreshold) {
          Log::Fatal("AUC-mu matrix must have non-zero values for non-diagonal entries. Found zero value in position %zu of auc_mu_weights.", i * num_class + j);
        }
        auc_mu_weights_matrix[i][j] = auc_mu_weights[i * num_class + j];
      }
    }
  }
}

// interaction_constraints is a list of bracketed lists of feature indices ("[0,1],[2,3]", optionally inside one more
// pair of brackets). SplitBrackets keeps whatever sits between a '[' and the next ']', so "x", "[[0,1]" or "[]x" were
// read as fewer constraints (or none) without a word, and the raw string went into the saved model, which the Python
// package then failed to load (its parameters are read back as JSON).
static void CheckInteractionConstraintsSyntax(const std::string& value) {
  int depth = 0;
  bool ok = true;
  for (const char c : value) {
    if (c == '[') {
      ok = ++depth <= 2;
    } else if (c == ']') {
      ok = --depth >= 0;
    } else if (c == ',' || c == ' ' || c == '\t') {
      continue;
    } else if ((c >= '0' && c <= '9') || c == '-' || c == '+') {
      ok = depth > 0;  // an index outside any list
    } else {
      ok = false;
    }
    if (!ok) {
      break;
    }
  }
  if (!ok || depth != 0) {
    Log::Fatal("Invalid interaction_constraints '%s': expected lists of feature indices, such as [0,1],[2,3]",
               value.c_str());
  }
}

void Config::GetInteractionConstraints() {
  if (interaction_constraints == "") {
    interaction_constraints_vector = std::vector<std::vector<int>>();
  } else {
    CheckInteractionConstraintsSyntax(interaction_constraints);
    interaction_constraints_vector = Common::StringToArrayofArrays<int>(interaction_constraints, '[', ']', ',');
  }
}

#ifdef USE_CUDA
namespace {
// See CUDASideSizeOfConfig(): if nvcc and the host compiler disagree about Config's layout, every class holding one
// by value has its members shifted between translation units and the failure surfaces as a wild pointer in an
// unrelated kernel. Checked once (Set and SetForPrediction), loudly; a size comparison, no CUDA call.
void CheckConfigLayoutOnce() {
  static std::once_flag config_layout_checked;
  std::call_once(config_layout_checked, []() {
    const size_t host_size = sizeof(Config);
    const size_t device_size = CUDASideSizeOfConfig();
    if (host_size != device_size) {
      Log::Fatal("Config layout differs between the host compiler (%zu bytes) and nvcc "
                 "(%zu bytes). A member is almost certainly declared inside an "
                 "`#ifndef __NVCC__` block in config.h, which hides it from nvcc; only "
                 "`#pragma region` markers belong in there.",
                 host_size, device_size);
    }
  });
}
}  // namespace
#endif  // USE_CUDA

void Config::Set(const std::unordered_map<std::string, std::string>& params) {
  // Enforce opt-in strict unknown-key validation before device probing or any allocation.
  CheckStrictUnknownKeys(params);
  // generate seeds by seed.
  if (GetInt(params, "seed", &seed)) {
    Random rand(seed);
    int int_max = std::numeric_limits<int16_t>::max();
    data_random_seed = static_cast<int>(rand.NextShort(0, int_max));
    bagging_seed = static_cast<int>(rand.NextShort(0, int_max));
    drop_seed = static_cast<int>(rand.NextShort(0, int_max));
    feature_fraction_seed = static_cast<int>(rand.NextShort(0, int_max));
    objective_seed = static_cast<int>(rand.NextShort(0, int_max));
    extra_seed = static_cast<int>(rand.NextShort(0, int_max));
  }

  GetTaskType(params, &task);
  GetBoostingType(params, &boosting);
  GetDataSampleStrategy(params, &data_sample_strategy);
  std::string raw_objective;
  if (Config::GetString(params, "objective", &raw_objective)) {
    std::transform(raw_objective.begin(), raw_objective.end(), raw_objective.begin(),
                   [](unsigned char c){ return std::tolower(c); });
  }
  const bool focal_alias = (raw_objective == std::string("focal") ||
                            raw_objective == std::string("binary_focal") ||
                            raw_objective == std::string("focal_loss"));
  GetObjectiveType(params, &objective);
  if (params.count("focal_gamma") != 0) {
    focal_gamma_source = 2;
  } else if (focal_alias && focal_gamma_source == 0) {
    focal_gamma = 2.0;
    focal_gamma_source = 1;
  } else if (!raw_objective.empty() && !focal_alias && focal_gamma_source == 1) {
    // Switching objective away from a focal alias clears only the implicit 2.0 default.
    focal_gamma = 0.0;
    focal_gamma_source = 0;
  }
  GetMetricType(params, focal_alias ? std::string("binary_focal") : objective, &metric);
  GetDeviceType(params, &device_type);
#ifdef USE_CUDA
  CheckConfigLayoutOnce();
  // device_type keeps LightGBM's "cpu" spelling in parameter files, but in
  // this library UNSET means auto: a CUDA build with a usable GPU trains on
  // it. Passing device_type explicitly (either value) pins the choice.
  int auto_device_id = -1;  // gpu_device_id is parsed below, with the other members
  GetInt(params, "gpu_device_id", &auto_device_id);
  if (params.count("device_type") == 0 && CUDADeviceUsableByDefault(auto_device_id)) {
    device_type = "cuda";
    device_type_from_auto = true;
    static std::once_flag auto_cuda_logged;
    std::call_once(auto_cuda_logged, []() {
      Log::Info(
          "device_type is unset and a usable GPU is present: training on "
          "CUDA. Pass device_type=cpu to override.");
    });
  }
#endif  // USE_CUDA
  if (device_type == std::string("cuda")) {
#if defined(USE_CUDA)
    // Refuse here, before any CUDA object exists: a driverless host otherwise
    // fails inside allocators whose destructors then fail again during
    // unwinding, and the process terminates instead of raising.
    if (const char* missing_driver = CudaDriverShim::MissingDriverMessage()) {
      Log::Fatal("%s", missing_driver);
    }
#endif
    if (FLC_config_::current_device != lgbm_device_cuda) {
      FLC_config_::current_device = lgbm_device_cuda;
    }
  } else if (device_type == std::string("metal")) {
#if defined(USE_METAL)
    if (!metal::HasMetalDevice()) {
      Log::Fatal("device_type=metal requested, but no Metal-capable GPU device was found.");
    }
#else
    Log::Fatal("device_type=metal requires a Metal build of Falcata (rebuild on macOS with -DUSE_METAL=ON).");
#endif  // USE_METAL
  }
  GetTreeLearnerType(params, &tree_learner);

  // Validate raw CEGB scalar/vector tokens before Common::Atof clamps "inf"/"infinity" to 1e308.
  auto check_finite_raw_double = [](const std::string& token, const char* param_name) {
    const std::string trimmed = Common::Trim(token);
    if (trimmed.empty()) return;
    char* endptr = nullptr;
    const double val = std::strtod(trimmed.c_str(), &endptr);
    if (endptr != trimmed.c_str() && (!std::isfinite(val) || val < 0.0)) {
      Log::Fatal("%s must contain finite non-negative values (got \"%s\").",
                 param_name, trimmed.c_str());
    }
  };
  for (const char* scalar_key : {"cegb_tradeoff", "cegb_penalty_split"}) {
    auto it = params.find(scalar_key);
    if (it != params.end() && !it->second.empty()) {
      check_finite_raw_double(it->second, scalar_key);
    }
  }
  for (const char* vec_key : {"cegb_penalty_feature_coupled", "cegb_penalty_feature_lazy"}) {
    auto it = params.find(vec_key);
    if (it != params.end() && !it->second.empty()) {
      for (const auto& tok : Common::Split(it->second.c_str(), ',')) {
        check_finite_raw_double(tok, vec_key);
      }
    }
  }

  GetMembersFromString(params);
  // Allow reset_parameter with explicitly empty penalty vectors (e.g. []) to clear prior penalties.
  if (params.count("cegb_penalty_feature_coupled") > 0 && params.at("cegb_penalty_feature_coupled").empty()) {
    cegb_penalty_feature_coupled.clear();
  }
  if (params.count("cegb_penalty_feature_lazy") > 0 && params.at("cegb_penalty_feature_lazy").empty()) {
    cegb_penalty_feature_lazy.clear();
  }
  if (focal_alpha == 0.0) {
    Log::Fatal("focal_alpha should be in (0, 1) when enabled (or negative to disable)");
  }

  if (params.count("max_delta_step") != 0 || max_delta_step < 0.0) {
    max_delta_step_from_auto = max_delta_step < 0.0;
  }
  const auto quant_bins_it = params.find("num_grad_quant_bins");
  if ((quant_bins_it != params.end() && !quant_bins_it->second.empty()) || num_grad_quant_bins == 0) {
    quant_bins_from_auto = (num_grad_quant_bins == 0);
  }
  bool use_quantized_grad_requested = false;
  const bool names_use_quantized_grad = GetBool(params, "use_quantized_grad", &use_quantized_grad_requested);
  const auto qm_set_it = params.find("quant_mode");
  std::string raw_qm_set = (qm_set_it != params.end()) ? Common::Trim(qm_set_it->second) : std::string();
  std::transform(raw_qm_set.begin(), raw_qm_set.end(), raw_qm_set.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  const bool names_quant_mode_set = !raw_qm_set.empty() && raw_qm_set != std::string("auto");
  if (names_use_quantized_grad && !names_quant_mode_set && raw_qm_set != std::string("auto")) {
    // A partial Config::Set() naming only use_quantized_grad without quant_mode must be allowed to
    // change away from a previously resolved quant_mode so Booster::ResetConfig rejects the switch.
    const bool prev_quant = (quant_mode != std::string("none") && quant_mode != std::string("auto"));
    if (use_quantized_grad_requested != prev_quant) {
      quant_mode = std::string("auto");
    }
  }
  if (names_quant_mode_set || names_use_quantized_grad) {
    quant_mode_from_user = true;
  }
  const auto renew_it = params.find("quant_train_renew_leaf");
  if (renew_it != params.end() && !renew_it->second.empty()) {
    quant_train_renew_leaf_from_auto = false;
  }
  const auto breiman_it = params.find("rf_breiman_leaves");
  if (breiman_it != params.end() && !breiman_it->second.empty()) {
    rf_breiman_leaves_from_auto = false;
    rf_breiman_leaves_inherit_mode = 0;
  }
  ResolveFalcataParams();

  GetAucMuWeights();

  GetInteractionConstraints();

  // sort eval_at
  std::sort(eval_at.begin(), eval_at.end());

  std::vector<std::string> new_valid;
  for (size_t i = 0; i < valid.size(); ++i) {
    if (valid[i] != data) {
      // Only push the non-training data
      new_valid.push_back(valid[i]);
    } else {
      is_provide_training_metric = true;
    }
  }
  valid = new_valid;

  if ((task == TaskType::kSaveBinary) && !save_binary) {
    Log::Info("save_binary parameter set to true because task is save_binary");
    save_binary = true;
  }

  // check for conflicts
  CheckParamConflict(params);

  // Resolve the step policy after GOSS normalization and deterministic CUDA
  // quantization promotion, so the policy follows the final training mode.
  if (max_delta_step_from_auto) {
    max_delta_step = use_quantized_grad ? 0.0 : AutoStepLimit();
  }
  if (rf_breiman_leaves_from_auto) {
    rf_breiman_leaves = CanAutoEnableBreimanBinaryRF();
  } else if (rf_breiman_leaves_inherit_mode == 1 && rf_breiman_leaves && !CanAutoEnableBreimanBinaryRF()) {
    rf_breiman_leaves = false;
  } else if (rf_breiman_leaves_inherit_mode == 2 && rf_breiman_leaves && !CanUseBreimanBinaryRF()) {
    rf_breiman_leaves = false;
  }
}

double Config::AutoStepLimit() const {
  const bool sigmoid_objective = objective == "binary" || objective == "multiclassova" || objective == "fairgbm" ||
                                 objective == "ordinal_cdf";
  const bool auto_capped = sigmoid_objective || objective == "multiclass" || objective == "survival_cox";
  if (!auto_capped || (boosting != "gbdt" && boosting != "dart")) {
    return 0.0;
  }
  // Bound the applied score step, rather than imposing the same raw leaf
  // cap at every learning rate or sigmoid scale. The existing constrained
  // split math measures gains at this usable output on every backend.
  const double score_scale = sigmoid_objective ? sigmoid : 1.0;
  const double scaled_rate = learning_rate * score_scale;
  if (scaled_rate > 0.0 && std::isfinite(scaled_rate)) {
    return std::min(std::numeric_limits<double>::max(), 1.0 / scaled_rate);
  }
  // Handle underflow/overflow of the product without silently disabling
  // the guard for otherwise representable parameter combinations.
  const double log_cap = -std::log(learning_rate) - std::log(score_scale);
  const double limit = std::exp(std::min(std::log(std::numeric_limits<double>::max()), log_cap));
  CHECK_GT(limit, 0.0);
  return limit;
}

void Config::ResolveFalcataParams() {
  std::string resolved_tree_mode = Common::Trim(tree_mode);
  std::transform(resolved_tree_mode.begin(), resolved_tree_mode.end(),
                 resolved_tree_mode.begin(), [](unsigned char c){ return std::tolower(c); });
  if (resolved_tree_mode != std::string("scalar") &&
      resolved_tree_mode != std::string("vector_leaf")) {
    Log::Fatal("Unknown tree_mode \"%s\": must be scalar or vector_leaf",
               tree_mode.c_str());
  }
  tree_mode = resolved_tree_mode;

  // quant_mode: "auto" defers to use_quantized_grad for backward compatibility;
  // an explicit mode is authoritative and drives use_quantized_grad.
  std::string mode = Common::Trim(quant_mode);
  std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c){ return std::tolower(c); });
  if (mode == std::string("auto")) {
    mode = use_quantized_grad ? "stochastic" : "none";
  } else if (mode == std::string("none") || mode == std::string("stochastic") ||
             mode == std::string("fixedpoint")) {
    use_quantized_grad = (mode != std::string("none"));
  } else {
    Log::Fatal("Unknown quant_mode \"%s\": must be one of auto, none, stochastic, fixedpoint",
               quant_mode.c_str());
  }
  quant_mode = mode;
  if (mode != std::string("none") && device_type != std::string("cuda") &&
      device_type != std::string("cpu") && device_type != std::string("metal")) {
    Log::Fatal("Quantized training (quant_mode=%s) is supported only with device_type=cuda, device_type=metal, or device_type=cpu.",
               mode.c_str());
  }
  // quant_bins: 0 means auto (the Falcata-historical 4 for stochastic; 64 for
  // fixedpoint, whose deterministic rounding needs the finer scale). The CUDA
  // discretizer stores each row's quantized gradient (up to bins/2) AND hessian
  // (up to bins: a constant hessian quantizes to exactly bins) as int16, so bins
  // must fit int16 itself. Above 32767 the hessian saturated and training with a
  // constant-hessian objective silently grew trees without a single split.
  if (quant_bins_from_auto) {
    num_grad_quant_bins = (mode == std::string("fixedpoint")) ? 64 : 4;
  } else if (num_grad_quant_bins < 2 || num_grad_quant_bins > 32767) {
    Log::Fatal("quant_bins=%d is out of range: must be 0 (auto) or in [2, 32767]",
               num_grad_quant_bins);
  }
  // cuda_precision
  std::string precision = Common::Trim(cuda_precision);
  std::transform(precision.begin(), precision.end(), precision.begin(), [](unsigned char c){ return std::tolower(c); });
  if (precision != std::string("fp64") && precision != std::string("fp32")) {
    Log::Fatal("Unknown cuda_precision \"%s\": must be fp64 or fp32", cuda_precision.c_str());
  }
  cuda_precision = precision;
}

/*! \brief Name of the per-era correlation objectives and metrics */
bool IsEraCorrelation(const std::string& name) {
  return name == std::string("era_corr") || name == std::string("era_sharpe");
}

bool CheckMultiClassObjective(const std::string& objective) {
  // multi_regression and multi_label ride the multiclass plumbing (num_class = target count)
  return (objective == std::string("multiclass") || objective == std::string("multiclassova")
          || objective == std::string("multi_regression") || objective == std::string("multi_label"));
}

Config Config::ForPrediction(const char* parameters) {
  Config config;
  config.SetForPrediction(Str2Map(parameters != nullptr ? parameters : ""));
  return config;
}

void Config::SetForPrediction(const std::unordered_map<std::string, std::string>& params) {
#ifdef USE_CUDA
  CheckConfigLayoutOnce();
#endif  // USE_CUDA
  // device_type keeps the caller's value (cpu when unset): a prediction never probes for a training device
  GetDeviceType(params, &device_type);
  // every member, with the per-member checks of the generated parser (e.g. num_gpu > 0)
  GetMembersFromString(params);
  if (focal_alpha == 0.0) {
    Log::Fatal("focal_alpha should be in (0, 1) when enabled (or negative to disable)");
  }
  CheckSharedParams();
}

void Config::CheckOOBEarlyStopping() const {
  if (oob_early_stopping_window <= 0) {
    return;
  }
  auto unsupported = [](const std::string& what) {
    Log::Fatal("oob_early_stopping_window > 0 is not supported with %s", what.c_str());
  };
  if (boosting != std::string("gbdt")) {
    // dart rescales earlier trees and rf averages independent ones: neither has a loss before and after one tree
    unsupported("boosting=" + boosting);
  }
  if (data_sample_strategy != std::string("bagging")) {
    unsupported("data_sample_strategy=" + data_sample_strategy + ": its left-out rows are not a random sample");
  }
  if (tree_mode == std::string("vector_leaf")) {
    unsupported("tree_mode=vector_leaf: one tree serves every target, so targets cannot stop on their own");
  }
  if (nesterov) {
    unsupported("nesterov=true");
  }
  if (model_shrink_rate > 0.0) {
    unsupported("model_shrink_rate > 0");
  }
  if (num_gpu > 1) {
    unsupported("num_gpu > 1");
  }
  // that rows are left out at all is checked in GBDT::CheckOOBEarlyStopping: a parameter reset parses its keys alone
}

void Config::CheckParamConflict(const std::unordered_map<std::string, std::string>& params) {
  // before the checks below, which compare it
  std::transform(monotone_constraints_method.begin(), monotone_constraints_method.end(),
                 monotone_constraints_method.begin(), [](unsigned char c) { return std::tolower(c); });
  // monotone_constraints takes -1, 0 or 1. Other values were accepted, and the learners disagree on them: most code
  // tests the sign, but the advanced method's constraint propagation tests == 1 / == -1, so 2 trained a model that
  // breaks the monotonicity 1 would have enforced
  for (size_t i = 0; i < monotone_constraints.size(); ++i) {
    if (monotone_constraints[i] < -1 || monotone_constraints[i] > 1) {
      Log::Fatal("monotone_constraints must be -1, 0 or 1 for every feature, got %d for feature %zu",
                 static_cast<int>(monotone_constraints[i]), i);
    }
  }
  CheckOOBEarlyStopping();
  // check if objective, metric, and num_class match
  if (objective == std::string("rmse_with_uncertainty")) {
    if (num_class == 1) {
      if (params.count("num_class") != 0) {
        Log::Info("rmse_with_uncertainty produces 2 outputs (mean and variance); overriding num_class=1 to 2.");
      }
      num_class = 2;
    } else if (num_class != 2) {
      Log::Fatal("rmse_with_uncertainty always produces 2 outputs (mean and variance), got num_class=%d",
                 num_class);
    }
  }
  const bool objective_is_mq = (objective == std::string("multi_quantile"));
  if (objective_is_mq) {
    if (quantile_alpha.size() < 2) {
      Log::Fatal("objective=multi_quantile requires quantile_alpha with at least 2 levels in (0, 1), got %zu. "
                 "For a single quantile use objective=quantile with alpha.",
                 quantile_alpha.size());
    }
    for (size_t k = 0; k < quantile_alpha.size(); ++k) {
      if (!std::isfinite(quantile_alpha[k]) || !(quantile_alpha[k] > 0.0 && quantile_alpha[k] < 1.0)) {
        Log::Fatal("multi_quantile requires every quantile_alpha in (0, 1), got quantile_alpha[%zu]=%g",
                   k, quantile_alpha[k]);
      }
      if (quantile_non_crossing && k > 0 && quantile_alpha[k] < quantile_alpha[k - 1]) {
        Log::Fatal("quantile_non_crossing=true requires quantile_alpha to be sorted in ascending order "
                   "(got quantile_alpha[%zu]=%g < quantile_alpha[%zu]=%g).",
                   k, quantile_alpha[k], k - 1, quantile_alpha[k - 1]);
      }
    }
    const int k_quantiles = static_cast<int>(quantile_alpha.size());
    if (num_class == 1) {
      if (params.count("num_class") != 0) {
        Log::Info("multi_quantile with %d quantile_alpha levels overrides num_class=1 to %d.",
                  k_quantiles, k_quantiles);
      }
      num_class = k_quantiles;
    } else if (num_class != k_quantiles) {
      Log::Fatal("multi_quantile num_class (%d) must match len(quantile_alpha) (%d).",
                 num_class, k_quantiles);
    }
  }
  const bool objective_is_ordinal = (objective == std::string("ordinal_cdf"));
  if (objective_is_ordinal) {
    if (sigmoid != 1.0) {
      Log::Fatal("objective=ordinal_cdf does not support sigmoid=%g, only 1", sigmoid);
    }
    if (ordinal_threshold_method != std::string("auto") && ordinal_threshold_method != std::string("quantile") &&
        ordinal_threshold_method != std::string("tick")) {
      Log::Fatal("Unknown ordinal_threshold_method=%s (expected auto, quantile or tick)",
                 ordinal_threshold_method.c_str());
    }
    const bool has_monotone = std::any_of(monotone_constraints.begin(), monotone_constraints.end(),
                                          [](int8_t c) { return c != 0; });
    if (has_monotone) {
      // one direction for every output would bend the lower tails, and so the expected value, the wrong way
      Log::Fatal("objective=ordinal_cdf does not support monotone_constraints yet");
    }
    if (ordinal_thresholds.size() == 1) {
      Log::Fatal("objective=ordinal_cdf requires at least 2 ordinal_thresholds. For one threshold use "
                 "objective=binary.");
    }
    // labels are stored in single precision: without this a label 0.7 would lie below a threshold 0.7
    for (double& threshold : ordinal_thresholds) {
      threshold = static_cast<double>(static_cast<label_t>(threshold));
    }
    if (ordinal_thresholds.empty()) {
      // The Booster chooses them from the labels (ResolveOrdinalThresholds) and then sets or checks num_class. Until
      // then it is at most 16, the widest vector leaf without a sketch, so that none is refused too early.
      if (num_class == 1) {
        num_class = std::min(ordinal_num_thresholds, 16);
        ordinal_num_class_from_auto = true;
      }
    } else {
      const int num_thresholds = static_cast<int>(ordinal_thresholds.size());
      if (num_class != 1 && num_class != num_thresholds) {
        Log::Fatal("ordinal_cdf num_class (%d) must match the number of ordinal_thresholds (%d). Leave num_class "
                   "unset.", num_class, num_thresholds);
      }
      num_class = num_thresholds;
    }
  }
  const bool objective_is_dist = (objective == std::string("distributional"));
  auto normalize_dist_family = [](const std::string& raw) -> std::string {
    std::string s = Common::Trim(raw);
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "normal" || s == "gaussian") return "normal";
    if (s == "student_t" || s == "studentt" || s == "t") return "student_t";
    if (s == "laplace") return "laplace";
    if (s == "lognormal" || s == "log_normal") return "lognormal";
    if (s == "gamma") return "gamma";
    if (s == "negbin" || s == "negative_binomial" || s == "nb") return "negbin";
    return "";
  };
  auto normalize_dist_scoring = [](const std::string& raw) -> std::string {
    std::string s = Common::Trim(raw);
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "nll" || s == "logscore" || s == "log_score") return "nll";
    if (s == "crps") return "crps";
    return "";
  };
  bool any_dist_metric = false;
  for (const auto& mt : metric) {
    if (mt == std::string("dist_nll") || mt == std::string("dist_crps")) {
      any_dist_metric = true;
      break;
    }
  }
  int dist_num_params = 2;
  if (objective_is_dist || any_dist_metric) {
    const std::string norm_fam = normalize_dist_family(dist_family);
    if (norm_fam.empty()) {
      Log::Fatal("Unknown dist_family '%s'; expected one of normal, student_t, laplace, lognormal, gamma, negbin.",
                 dist_family.c_str());
    }
    dist_family = norm_fam;
    dist_num_params = (dist_family == std::string("student_t")) ? 3 : 2;
  }
  if (objective_is_dist) {
    const std::string norm_sr = normalize_dist_scoring(dist_scoring_rule);
    if (norm_sr.empty()) {
      Log::Fatal("Unknown dist_scoring_rule '%s'; expected nll or crps.", dist_scoring_rule.c_str());
    }
    dist_scoring_rule = norm_sr;
    if (dist_scoring_rule == std::string("crps") &&
        dist_family != std::string("normal") && dist_family != std::string("laplace")) {
      Log::Fatal("dist_scoring_rule=crps is only supported for dist_family=normal or laplace (got %s).",
                 dist_family.c_str());
    }
    if (dist_scoring_rule == std::string("crps") && params.count("metric") == 0 &&
        metric.size() == 1 && metric[0] == std::string("dist_nll")) {
      metric[0] = "dist_crps";
    }
    if (num_class == 1) {
      if (params.count("num_class") != 0) {
        Log::Info("distributional (%s) produces %d outputs; overriding num_class=1 to %d.",
                  dist_family.c_str(), dist_num_params, dist_num_params);
      }
      num_class = dist_num_params;
    } else if (num_class != dist_num_params) {
      Log::Fatal("distributional (%s) always produces %d outputs, got num_class=%d.",
                 dist_family.c_str(), dist_num_params, num_class);
    }
  }
  int num_class_check = num_class;
  const bool objective_is_uq = (objective == std::string("rmse_with_uncertainty"));
  bool objective_type_multiclass = CheckMultiClassObjective(objective) ||
                                   (IsEraCorrelation(objective) && num_class_check > 1) ||
                                   (objective == std::string("custom") && num_class_check > 1);

  if (objective_type_multiclass) {
    if (num_class_check <= 1) {
      Log::Fatal("Number of classes should be specified and greater than 1 for multiclass training");
    }
  } else if (!objective_is_uq && !objective_is_mq && !objective_is_dist && !objective_is_ordinal) {
    if (task == TaskType::kTrain && num_class_check != 1) {
      Log::Fatal("Number of classes must be 1 for non-multiclass training");
    }
  }
  for (std::string metric_type : metric) {
    const bool metric_is_uq = (metric_type == std::string("rmse_with_uncertainty"));
    const bool metric_is_mq = (metric_type == std::string("multi_quantile"));
    const bool metric_is_ordinal = (metric_type == std::string("ordinal_cdf") ||
                                    metric_type == std::string("ordinal_rmse"));
    const bool metric_is_dist = (metric_type == std::string("dist_nll") || metric_type == std::string("dist_crps"));
    bool metric_type_multiclass = (CheckMultiClassObjective(metric_type)
                                   || metric_type == std::string("multi_logloss")
                                   || metric_type == std::string("multi_binary_logloss")
                                   || metric_type == std::string("multi_error")
                                   || metric_type == std::string("multi_rmse")
                                   || metric_type == std::string("auc_mu")
                                   || (IsEraCorrelation(metric_type) && num_class_check > 1)
                                   || (metric_type == std::string("custom") && num_class_check > 1));
    if (metric_type == std::string("dist_crps") &&
        dist_family != std::string("normal") && dist_family != std::string("laplace")) {
      Log::Fatal("metric=dist_crps is only supported for dist_family=normal or laplace (got %s).",
                 dist_family.c_str());
    }
    if (IsEraCorrelation(objective) && num_class_check > 1) {
      if (!IsEraCorrelation(metric_type) && metric_type != std::string("multi_rmse") &&
          metric_type != std::string("custom")) {
        Log::Fatal("Multi-target %s only supports the era_corr, era_sharpe, multi_rmse (or custom) metrics, got '%s'",
                   objective.c_str(), metric_type.c_str());
      }
    } else if (objective_is_uq) {
      if (!metric_is_uq && metric_type != std::string("custom")) {
        Log::Fatal("rmse_with_uncertainty objective only supports rmse_with_uncertainty (or custom) metric, got '%s'",
                   metric_type.c_str());
      }
    } else if (objective_is_mq) {
      if (!metric_is_mq && metric_type != std::string("custom")) {
        Log::Fatal("multi_quantile objective only supports multi_quantile (or custom) metric, got '%s'",
                   metric_type.c_str());
      }
    } else if (objective_is_ordinal || metric_is_ordinal) {
      if (objective_is_ordinal != metric_is_ordinal && metric_type != std::string("custom")) {
        Log::Fatal("The ordinal_cdf and ordinal_rmse metrics and objective=ordinal_cdf go together, got metric '%s' "
                   "with objective '%s'", metric_type.c_str(), objective.c_str());
      }
    } else if (objective_is_dist) {
      if (!metric_is_dist && metric_type != std::string("custom")) {
        Log::Fatal("distributional objective only supports dist_nll, dist_crps, or custom metric, got '%s'",
                   metric_type.c_str());
      }
    } else if (metric_is_uq) {
      if (!(objective == std::string("custom") && num_class_check == 2)) {
        Log::Fatal("rmse_with_uncertainty metric requires objective=rmse_with_uncertainty (or custom with num_class=2)");
      }
    } else if (metric_is_mq) {
      if (!(objective == std::string("custom") && num_class_check > 1 &&
            static_cast<int>(quantile_alpha.size()) == num_class_check)) {
        Log::Fatal("multi_quantile metric requires objective=multi_quantile (or custom with num_class == len(quantile_alpha))");
      }
    } else if (metric_is_dist) {
      if (!(objective == std::string("custom") && num_class_check == dist_num_params)) {
        Log::Fatal("%s metric requires objective=distributional (or custom with num_class=%d for dist_family=%s)",
                   metric_type.c_str(), dist_num_params, dist_family.c_str());
      }
    } else if ((objective_type_multiclass && !metric_type_multiclass)
               || (!objective_type_multiclass && metric_type_multiclass)) {
      Log::Fatal("Multiclass objective and metrics don't match");
    }
  }

  {
    std::string sm = Common::Trim(sketch_method);
    std::transform(sm.begin(), sm.end(), sm.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (sm != std::string("auto") && sm != std::string("none") && sm != std::string("top_k") &&
        sm != std::string("random_proj") && sm != std::string("random_sample")) {
      Log::Fatal("Unknown sketch_method=%s (expected auto, none, top_k, random_proj, or random_sample).",
                 sketch_method.c_str());
    }
    sketch_method = sm;
  }

  const auto is_vector_leaf_multi_obj = [](const std::string& obj) {
    return obj == std::string("multi_regression") || obj == std::string("multi_quantile") ||
           obj == std::string("multiclass") || obj == std::string("multiclassova") ||
           obj == std::string("multi_label") || obj == std::string("ordinal_cdf") ||
           obj == std::string("distributional") || IsEraCorrelation(obj);
  };

  if (!target_weights.empty() && task == TaskType::kTrain) {
    if (tree_mode != std::string("vector_leaf") || num_class <= 1) {
      Log::Fatal("target_weights weights the shared splits of multi-target tree_mode=vector_leaf training; "
                 "with tree_mode=%s and num_class=%d every tree has a single target.",
                 tree_mode.c_str(), num_class);
    }
    if (static_cast<int>(target_weights.size()) != num_class) {
      Log::Fatal("target_weights needs one value per target: got %zu for num_class=%d.",
                 target_weights.size(), num_class);
    }
    double weight_sum = 0.0;
    for (const double w : target_weights) {
      if (!std::isfinite(w) || w < 0.0) {
        Log::Fatal("target_weights must be finite and >= 0 (got %g).", w);
      }
      if (w > 0.0 && (w < 1e-20 || w > 1e20)) {
        Log::Fatal("target_weights must be 0 or between 1e-20 and 1e20 (got %g): the split search scales "
                   "single-precision gradients by them.", w);
      }
      weight_sum += w;
    }
    if (!std::isfinite(weight_sum) || !(weight_sum > 0.0)) {
      Log::Fatal("target_weights must have a positive finite sum (got %g).", weight_sum);
    }
  }

  if (tree_mode == std::string("vector_leaf") && task == TaskType::kTrain) {
    const bool multi_target = is_vector_leaf_multi_obj(objective) && num_class > 1;
    if (!multi_target && (objective != std::string("regression") || num_class != 1)) {
      Log::Fatal(
          "tree_mode=vector_leaf training supports objective=multi_regression, multi_quantile, "
          "multiclass, multiclassova, multi_label, ordinal_cdf, distributional, era_corr, or era_sharpe with num_class>1 "
          "(vector-leaf multi-target) "
          "or objective=regression with num_class=1 (the T=1 plumbing milestone). Use tree_mode=scalar "
          "for the round-robin baseline.");
    }
    if (device_type != std::string("cpu") && device_type != std::string("cuda") &&
        device_type != std::string("metal")) {
      Log::Fatal(
          "tree_mode=vector_leaf supports device_type=cpu, device_type=cuda, and device_type=metal; "
          "device_type=%s is not supported.",
          device_type.c_str());
    }
    if (quant_mode != std::string("none") && !multi_target) {
      Log::Fatal(
          "tree_mode=vector_leaf quantized training needs the multi-target "
          "configuration (num_class>1 with a vector-leaf objective); the "
          "T=1 plumbing milestone runs fp64 only. Set quant_mode=none.");
    }
    if (linear_tree) {
      Log::Fatal("tree_mode=vector_leaf does not support linear_tree=true.");
    }
    if (multi_target) {
      if (sketch_method == std::string("none")) {
        if (num_class > 16) {
          Log::Fatal("tree_mode=vector_leaf with sketch_method=none supports at most 16 targets "
                     "(num_class=%d requested). Use sketch_method=auto, random_proj, top_k, or random_sample.",
                     num_class);
        }
        if (sketch_outputs > 0 && sketch_outputs != num_class && !ordinal_num_class_from_auto) {
          Log::Fatal("sketch_outputs=%d conflicts with sketch_method=none and num_class=%d.",
                     sketch_outputs, num_class);
        }
      } else if (sketch_outputs > 0) {
        // while num_class is provisional, SetOrdinalNumClass does this once the thresholds are known
        if (objective == std::string("ordinal_cdf") && !ordinal_num_class_from_auto && sketch_outputs > num_class) {
          Log::Warning("sketch_outputs=%d is more than the %d ordinal_thresholds, using %d", sketch_outputs, num_class,
                       num_class);
          sketch_outputs = num_class;
        }
        const int max_k = ordinal_num_class_from_auto ? 16 : std::min(num_class, 16);
        if (sketch_outputs < 2 || sketch_outputs > max_k) {
          Log::Fatal("sketch_outputs must be in [2, min(num_class, 16)] = [2, %d] (got %d).",
                     max_k, sketch_outputs);
        }
      }
      if (boosting != std::string("gbdt")) {
        if (boosting != std::string("dart") && boosting != std::string("rf")) {
          Log::Fatal("tree_mode=vector_leaf multi-target training supports boosting=gbdt, dart and rf, not %s.",
                     boosting.c_str());
        }
        if (device_type == std::string("metal") || (device_type == std::string("cuda") && num_gpu > 1)) {
          Log::Fatal("tree_mode=vector_leaf multi-target training with boosting=%s supports device_type=cpu and "
                     "device_type=cuda with num_gpu=1.", boosting.c_str());
        }
      }
      // plain per-row bagging is supported: the CUDA bagging path is
      // index-based (one shared row subset feeds every target's histogram
      // plane); GOSS, query bagging and balanced (pos/neg) bagging are not
      if (data_sample_strategy != std::string("bagging")) {
        Log::Fatal("tree_mode=vector_leaf multi-target training does not "
                   "support data_sample_strategy=%s yet.", data_sample_strategy.c_str());
      }
      if (bagging_by_query || pos_bagging_fraction < 1.0 ||
          neg_bagging_fraction < 1.0) {
        Log::Fatal("tree_mode=vector_leaf multi-target training supports "
                   "plain per-row bagging only (no bagging_by_query, no "
                   "pos/neg balanced bagging).");
      }
      if (device_type == std::string("metal") &&
          (HasPerTargetLeafLimit() || path_smooth > 0.0 || extra_trees ||
           feature_fraction_bynode < 1.0 || post_prune_gamma > 0.0 || !interaction_constraints.empty() ||
           cat_random_search > 0 || missing_value_policy != std::string("default_direction"))) {
        Log::Fatal("tree_mode=vector_leaf multi-target training on device_type=metal does not support lambda_l1, "
                   "path_smooth, max_delta_step, extra_trees, feature_fraction_bynode, post_prune_gamma, "
                   "monotone_constraints, interaction_constraints, cat_random_search or missing_value_policy yet; "
                   "use device_type=cpu or cuda.");
      }
      if (sketch_method == std::string("random_proj") && HasPerTargetLeafLimit()) {
        Log::Fatal("sketch_method=random_proj cannot be combined with lambda_l1, max_delta_step or "
                   "monotone_constraints: they limit each target separately, and a projection mixes the targets. "
                   "Use sketch_method=top_k, or sketch_method=none with at most 16 targets.");
      }
      if (HasMonotoneConstraint() && monotone_constraints_method != std::string("basic")) {
        Log::Fatal("tree_mode=vector_leaf multi-target training supports monotone_constraints_method=basic only "
                   "(got %s).", monotone_constraints_method.c_str());
      }
      if (!forcedsplits_filename.empty() || feature_fraction_bylevel < 1.0) {
        Log::Fatal("tree_mode=vector_leaf multi-target training does not support forced splits or "
                   "feature_fraction_bylevel yet.");
      }
      if (cegb_tradeoff != 1.0 || cegb_penalty_split != 0.0 ||
          !cegb_penalty_feature_coupled.empty() ||
          !cegb_penalty_feature_lazy.empty()) {
        Log::Fatal("tree_mode=vector_leaf multi-target training does not "
                   "support CEGB penalties yet.");
      }
      if (num_machines > 1) {
        Log::Fatal("tree_mode=vector_leaf multi-target training is "
                   "single-machine only.");
      }
      if (boosting == std::string("rf") && sketch_method == std::string("top_k") &&
          ResolvedSketchOutputs() < num_class) {
        Log::Warning("sketch_method=top_k with boosting=rf picks nearly the same targets for every tree, because a "
                     "forest's gradients do not change between trees: the other targets do not shape any split. Use "
                     "sketch_method=random_proj or random_sample.");
      }
    }
  }

  // Normalize and validate tree_growth (leaf_wise | oblivious).
  {
    std::string tg = tree_growth;
    std::transform(tg.begin(), tg.end(), tg.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (tg == "leaf_wise" || tg == "leafwise" || tg == "best_first" || tg == "best_first_global") {
      tree_growth = "leaf_wise";
    } else if (tg == "oblivious" || tg == "symmetric" || tg == "oblivious_trees") {
      tree_growth = "oblivious";
    } else {
      Log::Fatal("Unknown tree_growth=%s (expected \"leaf_wise\" or \"oblivious\").",
                 tree_growth.c_str());
    }
  }
  if (tree_growth == std::string("oblivious")) {
    if (linear_tree) {
      Log::Fatal("tree_growth=oblivious does not support linear_tree=true.");
    }
    if (tree_mode == std::string("vector_leaf") &&
        (device_type == std::string("metal") || (device_type == std::string("cuda") && num_gpu > 1))) {
      Log::Fatal("tree_growth=oblivious with tree_mode=vector_leaf supports device_type=cpu and device_type=cuda "
                 "with num_gpu=1.");
    }
    if (tree_mode == std::string("vector_leaf") && cat_random_search > 0) {
      Log::Fatal("tree_growth=oblivious with tree_mode=vector_leaf does not support cat_random_search.");
    }
    if (!forcedsplits_filename.empty()) {
      Log::Fatal("tree_growth=oblivious does not support forcedsplits_filename.");
    }
    if (!interaction_constraints.empty()) {
      Log::Fatal("tree_growth=oblivious does not support interaction_constraints.");
    }
    if (!monotone_constraints.empty()) {
      Log::Fatal("tree_growth=oblivious does not support monotone_constraints.");
    }
    if (num_machines > 1) {
      Log::Fatal("tree_growth=oblivious currently requires single-machine training.");
    }
    if (post_prune_gamma > 0.0) {
      Log::Fatal("tree_growth=oblivious does not support post_prune_gamma > 0 (node-wise pruning breaks symmetric tree structure).");
    }
    if (!feature_contri.empty()) {
      Log::Fatal("tree_growth=oblivious does not support feature_contri.");
    }
    if (missing_value_policy != std::string("default_direction")) {
      Log::Fatal("tree_growth=oblivious does not support missing_value_policy=%s "
                 "(only missing_value_policy=default_direction is supported).",
                 missing_value_policy.c_str());
    }
    constexpr int kMaxObliviousDepth = 12;
    constexpr int kDefaultObliviousDepth = 6;
    if (max_depth <= 0) {
      if (num_leaves == kDefaultNumLeaves) {
        max_depth = kDefaultObliviousDepth;
      } else {
        int d = 1;
        while ((1 << (d + 1)) <= num_leaves && d < kMaxObliviousDepth) {
          ++d;
        }
        max_depth = d;
      }
    }
    if (max_depth > kMaxObliviousDepth) {
      Log::Fatal("tree_growth=oblivious supports max_depth <= %d (2^%d = %d leaves); got max_depth=%d.",
                 kMaxObliviousDepth, kMaxObliviousDepth, 1 << kMaxObliviousDepth, max_depth);
    }
    const int needed_leaves = 1 << max_depth;
    if (num_leaves < needed_leaves) {
      num_leaves = needed_leaves;
    }
  }

  // Normalize and validate era_split_mode (none | mean | boltzmann | directional | directional_gain).
  {
    std::string esm = era_split_mode;
    std::transform(esm.begin(), esm.end(), esm.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (esm == "none" || esm == "off" || esm == "false") {
      era_split_mode = "none";
    } else if (esm == "mean" || esm == "era_mean") {
      era_split_mode = "mean";
    } else if (esm == "boltzmann" || esm == "softmin" || esm == "soft_min") {
      era_split_mode = "boltzmann";
    } else if (esm == "directional" || esm == "dir") {
      era_split_mode = "directional";
    } else if (esm == "directional_gain" || esm == "dir_gain" || esm == "hybrid") {
      era_split_mode = "directional_gain";
    } else {
      Log::Fatal("Unknown era_split_mode=%s (expected \"none\", \"mean\", \"boltzmann\", "
                 "\"directional\", or \"directional_gain\").",
                 era_split_mode.c_str());
    }
    if (!std::isfinite(era_split_beta)) {
      Log::Fatal("era_split_beta must be finite (got %g).", era_split_beta);
    }
    if (!std::isfinite(era_split_directional_power) || era_split_directional_power < 0.0) {
      Log::Fatal("era_split_directional_power must be finite and >= 0 (got %g).",
                 era_split_directional_power);
    }
  }
  if (era_split_mode != std::string("none")) {
    if (tree_growth == std::string("oblivious")) {
      Log::Fatal("era_split_mode=%s does not support tree_growth=oblivious.", era_split_mode.c_str());
    }
    if (split_axis == std::string("sparse_oblique")) {
      Log::Fatal("era_split_mode=%s does not support split_axis=sparse_oblique.", era_split_mode.c_str());
    }
    if (tree_mode == std::string("vector_leaf")) {
      if (num_class <= 1) {
        Log::Fatal("era_split_mode=%s with tree_mode=vector_leaf needs num_class > 1; use tree_mode=scalar for a "
                   "single target.", era_split_mode.c_str());
      }
      if (device_type == std::string("metal") || num_gpu > 1) {
        Log::Fatal("era_split_mode=%s with tree_mode=vector_leaf supports device_type=cpu, and device_type=cuda with "
                   "num_gpu=1.", era_split_mode.c_str());
      }
      if (lambda_l1 > 0.0 || path_smooth > 0.0 || (max_delta_step > 0.0 && !max_delta_step_from_auto) ||
          feature_fraction_bynode < 1.0 || post_prune_gamma > 0.0 || extra_trees) {
        Log::Fatal("era_split_mode=%s with tree_mode=vector_leaf does not support lambda_l1, path_smooth, "
                   "explicit max_delta_step, feature_fraction_bynode, post_prune_gamma or extra_trees.",
                   era_split_mode.c_str());
      }
      // named here as well when the general checks of tree_mode=vector_leaf refuse them: those may be lifted for the
      // other split searches
      if (feature_fraction_bylevel < 1.0 || cat_random_search > 0) {
        Log::Fatal("era_split_mode=%s with tree_mode=vector_leaf does not support feature_fraction_bylevel or "
                   "cat_random_search.", era_split_mode.c_str());
      }
      // the era split search of vector leaves has no bounds on the outputs: it would ignore the constraints
      const bool constrained = std::any_of(monotone_constraints.begin(), monotone_constraints.end(),
                                           [](int8_t type) { return type != 0; });
      if (constrained) {
        Log::Fatal("era_split_mode=%s with tree_mode=vector_leaf does not support monotone_constraints.",
                   era_split_mode.c_str());
      }
    }
    if (linear_tree) {
      Log::Fatal("era_split_mode=%s does not support linear_tree=true.", era_split_mode.c_str());
    }
    if (!forcedsplits_filename.empty()) {
      Log::Fatal("era_split_mode=%s does not support forcedsplits_filename.", era_split_mode.c_str());
    }
    if (!interaction_constraints.empty()) {
      Log::Fatal("era_split_mode=%s does not support interaction_constraints.", era_split_mode.c_str());
    }
    if (num_machines > 1) {
      Log::Fatal("era_split_mode=%s currently requires single-machine training.",
                 era_split_mode.c_str());
    }
    if (missing_value_policy != std::string("default_direction")) {
      Log::Fatal("era_split_mode=%s only supports missing_value_policy=default_direction (got %s).",
                 era_split_mode.c_str(), missing_value_policy.c_str());
    }
    if (!feature_contri.empty()) {
      Log::Fatal("era_split_mode=%s does not support feature_contri.", era_split_mode.c_str());
    }
    if (!split_select_weights.empty() || !always_split_variables.empty() || !feature_groups.empty() ||
        !feature_group_weights.empty()) {
      Log::Fatal("era_split_mode=%s does not support split_select_weights, always_split_variables, feature_groups or "
                 "feature_group_weights.", era_split_mode.c_str());
    }
    if (cegb_penalty_split > 0.0 ||
        !cegb_penalty_feature_coupled.empty() || !cegb_penalty_feature_lazy.empty() ||
        std::fabs(cegb_tradeoff - 1.0) > kEpsilon) {
      Log::Fatal("era_split_mode=%s does not support CEGB feature penalties or cegb_tradeoff != 1.0.",
                 era_split_mode.c_str());
    }
    if (extra_trees) {
      Log::Fatal("era_split_mode=%s does not support extra_trees=true yet.", era_split_mode.c_str());
    }
    if (!monotone_constraints.empty()) {
      if (monotone_constraints_method != std::string("basic")) {
        Log::Fatal("era_split_mode=%s only supports monotone_constraints_method=basic (got %s).",
                   era_split_mode.c_str(), monotone_constraints_method.c_str());
      }
      if (monotone_penalty > 0.0) {
        Log::Fatal("era_split_mode=%s does not support monotone_penalty > 0 (got %g).",
                   era_split_mode.c_str(), monotone_penalty);
      }
    }
    if (era_split_buckets > 0 && era_split_buckets < era_split_min_eras) {
      Log::Fatal("era_split_buckets (%d) cannot be smaller than era_split_min_eras (%d).",
                 era_split_buckets, era_split_min_eras);
    }
  }

  // Normalize and validate split_axis (axis_aligned | sparse_oblique).
  {
    std::string sa = split_axis;
    std::transform(sa.begin(), sa.end(), sa.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (sa == "axis_aligned" || sa == "axis-aligned") {
      split_axis = "axis_aligned";
    } else if (sa == "sparse_oblique" || sa == "sparse-oblique" || sa == "oblique") {
      split_axis = "sparse_oblique";
    } else {
      Log::Fatal("Unknown split_axis=%s (expected \"axis_aligned\" or \"sparse_oblique\").",
                 split_axis.c_str());
    }
  }
  {
    std::string sn = sparse_oblique_normalization;
    std::transform(sn.begin(), sn.end(), sn.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (sn == "min_max" || sn == "minmax") {
      sparse_oblique_normalization = "min_max";
    } else if (sn == "standard_deviation" || sn == "std" || sn == "zscore") {
      sparse_oblique_normalization = "standard_deviation";
    } else if (sn == "none") {
      sparse_oblique_normalization = "none";
    } else {
      Log::Fatal("Unknown sparse_oblique_normalization=%s (expected \"min_max\", \"standard_deviation\", or \"none\").",
                 sparse_oblique_normalization.c_str());
    }
  }
  {
    std::string sw = sparse_oblique_weights;
    std::transform(sw.begin(), sw.end(), sw.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (sw == "continuous" || sw == "binary" || sw == "mhld") {
      sparse_oblique_weights = sw;
    } else {
      Log::Fatal("Unknown sparse_oblique_weights=%s (expected \"continuous\", \"binary\", or \"mhld\").",
                 sparse_oblique_weights.c_str());
    }
  }
  {
    std::string sm = sparse_oblique_split_mode;
    std::transform(sm.begin(), sm.end(), sm.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (sm == "histogram" || sm == "adaptive" || sm == "exact") {
      sparse_oblique_split_mode = sm;
    } else {
      Log::Fatal("Unknown sparse_oblique_split_mode=%s (expected \"histogram\", \"adaptive\", or \"exact\").",
                 sparse_oblique_split_mode.c_str());
    }
  }
  if (split_axis == std::string("sparse_oblique")) {
    if (era_split_mode != std::string("none")) {
      Log::Fatal("split_axis=sparse_oblique does not support era_split_mode=%s.", era_split_mode.c_str());
    }
    if (linear_tree) {
      Log::Fatal("split_axis=sparse_oblique does not support linear_tree=true.");
    }
    if (tree_mode == std::string("vector_leaf")) {
      Log::Fatal("split_axis=sparse_oblique does not support tree_mode=vector_leaf.");
    }
    if (!forcedsplits_filename.empty()) {
      Log::Fatal("split_axis=sparse_oblique does not support forcedsplits_filename.");
    }
    if (!interaction_constraints.empty()) {
      Log::Fatal("split_axis=sparse_oblique does not support interaction_constraints.");
    }
    if (!monotone_constraints.empty()) {
      Log::Fatal("split_axis=sparse_oblique does not support monotone_constraints.");
    }
    if (num_machines > 1) {
      Log::Fatal("split_axis=sparse_oblique currently requires single-machine training.");
    }
    if (zero_as_missing) {
      Log::Fatal("split_axis=sparse_oblique does not support zero_as_missing=true.");
    }
    if (!missing_sentinel.empty()) {
      Log::Fatal("split_axis=sparse_oblique does not support missing_sentinel.");
    }
    if (!feature_contri.empty()) {
      Log::Fatal("split_axis=sparse_oblique does not support feature_contri.");
    }
    if (cegb_penalty_split > 0.0 ||
        !cegb_penalty_feature_coupled.empty() || !cegb_penalty_feature_lazy.empty()) {
      Log::Fatal("split_axis=sparse_oblique does not support CEGB feature penalties.");
    }
    if (extra_trees) {
      Log::Fatal("split_axis=sparse_oblique does not support extra_trees=true.");
    }
    if (use_quantized_grad || quant_mode != std::string("none")) {
      Log::Fatal("split_axis=sparse_oblique does not support quantized gradient training "
                 "(quant_mode=%s). Set quant_mode=none.",
                 quant_mode.c_str());
    }
    if (tree_growth == std::string("oblivious")) {
      Log::Fatal("split_axis=sparse_oblique does not support tree_growth=oblivious.");
    }
    if (missing_value_policy != std::string("default_direction")) {
      Log::Fatal("split_axis=sparse_oblique does not support missing_value_policy=%s "
                 "(only default_direction is supported).",
                 missing_value_policy.c_str());
    }
    if (honest) {
      Log::Fatal("split_axis=sparse_oblique does not support honest=true yet.");
    }
  }

  if (linear_tree && num_machines > 1) {
    Log::Fatal("linear_tree=true is not supported with distributed training "
               "(got num_machines=%d, tree_learner=%s).",
               num_machines, tree_learner.c_str());
  }

  if (num_machines > 1) {
    is_parallel = true;
  } else {
    is_parallel = false;
    // tree_learner=feature doubles as the CUDA multi-GPU strategy selector
    // (feature-parallel: full rows per GPU, feature stripes, tiny per-level
    // winner merge); keep it for that combination instead of downgrading.
    if (!(device_type == std::string("cuda") && num_gpu > 1 &&
          tree_learner == std::string("feature"))) {
      tree_learner = "serial";
    }
  }

  bool is_single_tree_learner = tree_learner == std::string("serial");

  if (is_single_tree_learner) {
    is_parallel = false;
    num_machines = 1;
  }

  if (is_single_tree_learner || tree_learner == std::string("feature")) {
    is_data_based_parallel = false;
  } else if (tree_learner == std::string("data")
             || tree_learner == std::string("voting")) {
    is_data_based_parallel = true;
    if (histogram_pool_size >= 0
        && tree_learner == std::string("data")) {
      Log::Warning("Histogram LRU queue was enabled (histogram_pool_size=%f).\n"
                   "Will disable this to reduce communication costs",
                   histogram_pool_size);
      // Change pool size to -1 (no limit) when using data parallel to reduce communication costs
      histogram_pool_size = -1;
    }
  }
  if (is_data_based_parallel) {
    if (!forcedsplits_filename.empty()) {
      Log::Fatal("Don't support forcedsplits in %s tree learner",
                 tree_learner.c_str());
    }
  }

  // max_depth defaults to -1, so max_depth>0 implies "you explicitly overrode the default"
  //
  // Changing max_depth while leaving num_leaves at its default (31) can lead to 2 undesirable situations:
  //
  //   * (0 <= max_depth <= 4) it's not possible to produce a tree with 31 leaves
  //     - this block reduces num_leaves to 2^max_depth
  //   * (max_depth > 4) 31 leaves is less than a full depth-wise tree, which might lead to underfitting
  //     - this block warns about that
  // ref: https://github.com/lightgbm-org/LightGBM/issues/2898#issuecomment-1002860601
  if (max_depth > 0 && (params.count("num_leaves") == 0 || params.at("num_leaves").empty())) {
    double full_num_leaves = std::pow(2, max_depth);
    if (full_num_leaves > num_leaves) {
      Log::Warning("Provided parameters constrain tree depth (max_depth=%d) without explicitly setting 'num_leaves'. "
                   "This can lead to underfitting. To resolve this warning, pass 'num_leaves' (<=%.0f) in params. "
                   "Alternatively, pass (max_depth=-1) and just use 'num_leaves' to constrain model complexity.",
                   max_depth,
                   full_num_leaves);
    }

    if (full_num_leaves < num_leaves) {
      // Fits in an int, and is more restrictive than the current num_leaves
      num_leaves = static_cast<int>(full_num_leaves);
    }
  }
  // Naming quant_mode or use_quantized_grad settles the mode: the CUDA mappings
  // below infer one for callers who expressed no preference, and inferring over
  // a stated one would leave non-quantized training unreachable under
  // deterministic=true. quant_mode decides when both are named.
  bool use_quantized_grad_requested = false;
  const bool names_use_quantized_grad = GetBool(params, "use_quantized_grad", &use_quantized_grad_requested);
  auto qm_it = params.find("quant_mode");
  std::string raw_qm = (qm_it != params.end()) ? Common::Trim(qm_it->second) : std::string();
  std::transform(raw_qm.begin(), raw_qm.end(), raw_qm.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  const bool names_quant_mode = !raw_qm.empty() && raw_qm != std::string("auto");
  const bool quant_mode_chosen_by_user = quant_mode_from_user;
  if (names_quant_mode && names_use_quantized_grad &&
      use_quantized_grad_requested != (quant_mode != std::string("none"))) {
    Log::Warning("use_quantized_grad=%s contradicts quant_mode=%s: quant_mode wins.",
                 use_quantized_grad_requested ? "true" : "false", quant_mode.c_str());
  }
  if (device_type == std::string("cuda")) {
    // force row-wise for cuda version
    force_col_wise = false;
    force_row_wise = true;
    // Requests that keep deterministic off the quantized path. Quantized CUDA
    // training ignores forced splits (a tree-learner warning); monotone and
    // interaction constraints are supported on the quantized path when
    // requested explicitly, while deterministic=true keeps them on the
    // non-quantized path so they match CPU. Single-target vector-leaf trees do
    // not run quantized. An explicitly requested feature outranks an inferred
    // execution mode.
    const char* quant_incompatible_request = nullptr;
    if (!forcedsplits_filename.empty()) {
      quant_incompatible_request = "forced splits";
    } else if (!monotone_constraints.empty()) {
      // the quantized finder honours monotone constraints; deterministic still
      // keeps them on the non-quantized path, which matches CPU exactly
      quant_incompatible_request = "monotone constraints";
    } else if (!interaction_constraints_vector.empty()) {
      // the quantized finder honours interaction constraints (per-node masks)
      // since the bynodequant fix; deterministic still keeps them on the
      // non-quantized path, which matches CPU exactly
      quant_incompatible_request = "interaction constraints";
    } else if (tree_mode == std::string("vector_leaf") &&
               !(is_vector_leaf_multi_obj(objective) && num_class > 1)) {
      // multi-target vector-leaf trees DO run quantized (one discretized
      // gradient plane per target); the T=1 plumbing milestone does not
      quant_incompatible_request = "single-target vector-leaf trees";
    } else if (split_axis == std::string("sparse_oblique")) {
      // sparse oblique splits operate on full-precision raw projections;
      // deterministic=true runs its fixed-point deterministic histograms instead
      quant_incompatible_request = "sparse oblique splits";
    }
    if (deterministic && quant_incompatible_request != nullptr &&
        !quant_mode_chosen_by_user &&
        ResolvedQuantMode() == QuantMode::kNone) {
      // deterministic=true also turns on the deterministic histograms of the non-quantized path (cuda_plan key
      // nonquant_deterministic, off by default; FalcataPlan::FromConfig), so the run repeats run to run; what it does
      // not promise is the quantized mode's identity across GPU models
      if (split_axis == std::string("sparse_oblique")) {
        Log::Warning("deterministic=true with device_type=cuda normally switches to "
                     "quant_mode=fixedpoint; with %s it keeps the non-quantized path "
                     "with deterministic fixed-point histograms (run-to-run deterministic "
                     "unless cuda_plan has nonquant_deterministic:off), as sparse oblique "
                     "splits do not support quantized gradients.",
                     quant_incompatible_request);
      } else {
        Log::Warning("deterministic=true with device_type=cuda normally switches to "
                     "quant_mode=fixedpoint; with %s it keeps the non-quantized path "
                     "instead, with its deterministic histograms (run-to-run deterministic "
                     "unless cuda_plan has nonquant_deterministic:off). Set "
                     "quant_mode=fixedpoint explicitly to prefer the quantized mode instead.",
                     quant_incompatible_request);
      }
    } else if (deterministic && !quant_mode_chosen_by_user &&
               ResolvedQuantMode() == QuantMode::kNone) {
      // quantized CUDA training is deterministic across runs, machines and
      // GPU models; non-quantized training is run-to-run deterministic only
      // with its deterministic histograms (cuda_plan key nonquant_deterministic,
      // off by default, on under deterministic=true when non-quantized
      // training is chosen) and not across GPU models. deterministic=true is an
      // explicit opt-in to execution changes for reproducibility, so map it to
      // the near-lossless quantized mode. The tree learner auto-raises the bin
      // count to the finest safe resolution.
      Log::Info("deterministic=true with device_type=cuda: using "
                "quant_mode=fixedpoint (near-lossless, bit-reproducible across "
                "runs, machines and GPU models). Set use_quantized_grad or "
                "quant_mode explicitly to override.");
      quant_mode = std::string("fixedpoint");
      use_quantized_grad = true;
      if (quant_bins_from_auto && num_grad_quant_bins == 4) {
        // the 0->auto default resolved to the stochastic/none value of 4
        // BEFORE this mapping ran; restore the auto sentinel so the tree
        // learner's deterministic auto-raise picks the finest safe count.
        // An explicit quant_bins=4 (quant_bins_from_auto false) is kept.
        num_grad_quant_bins = 0;
      }
    }
    if (ResolvedCudaPrecision() == CudaPrecision::kFP32) {
      const bool vector_leaves = tree_mode == std::string("vector_leaf") && num_class > 1;
      if (tree_growth == std::string("oblivious")) {
        Log::Warning("cuda_precision=fp32 has no effect with tree_growth=oblivious, which uses double precision.");
      } else if (vector_leaves && ResolvedQuantMode() != QuantMode::kNone) {
        Log::Warning("cuda_precision=fp32 has no effect on multi-target vector leaves with quantized gradients: their "
                     "split gains use double precision.");
      }
    }
    // cegb_penalty_feature_lazy is supported on single-GPU CUDA via per-(feature, row) device bitsets.
    // multi-target vector leaves sum in fixed point, so they repeat exactly without quantized gradients too
    if (tree_growth == std::string("oblivious") && deterministic && ResolvedQuantMode() == QuantMode::kNone &&
        !(tree_mode == std::string("vector_leaf") && num_class > 1)) {
      Log::Fatal("tree_growth=oblivious with device_type=cuda and deterministic=true requires quantized gradients "
                 "(omit quant_mode and use_quantized_grad, or set quant_mode=fixedpoint; non-quantized training "
                 "uses non-deterministic floating-point atomics).");
    }
  }
  if (num_machines > 1 || is_data_based_parallel) {
    if (objective == std::string("survival_cox")) {
      Log::Fatal("objective=survival_cox is not supported with distributed / row-partitioned training "
                 "(global Cox risk sets are not yet synchronized across workers).");
    }
    for (const auto& m : metric) {
      if (m == std::string("cox_nll") || m == std::string("c_index") ||
          m == std::string("fpr_diff") || m == std::string("fnr_diff") ||
          m == std::string("equalized_odds_diff") || m == std::string("demographic_parity_diff")) {
        Log::Fatal("metric=%s is not supported with distributed / row-partitioned training.", m.c_str());
      }
    }
  }
  if (objective == std::string("survival_aft") ||
      std::find(metric.begin(), metric.end(), std::string("aft_nll")) != metric.end()) {
    if (!std::isfinite(aft_loss_distribution_scale) || aft_loss_distribution_scale <= 0.0 ||
        !std::isfinite(1.0 / (aft_loss_distribution_scale * aft_loss_distribution_scale))) {
      Log::Fatal("Invalid aft_loss_distribution_scale=%g (must be finite, positive, and have finite 1/scale^2).",
                 aft_loss_distribution_scale);
    }
  }
  for (size_t i = 0; i < cegb_penalty_feature_coupled.size(); ++i) {
    const double v = cegb_penalty_feature_coupled[i];
    if (!std::isfinite(v) || v < 0.0) {
      Log::Fatal("cegb_penalty_feature_coupled (first_feature_use_penalties) must contain finite non-negative values "
                 "(got %g at index %zu).", v, i);
    }
  }
  for (size_t i = 0; i < cegb_penalty_feature_lazy.size(); ++i) {
    const double v = cegb_penalty_feature_lazy[i];
    if (!std::isfinite(v) || v < 0.0) {
      Log::Fatal("cegb_penalty_feature_lazy (per_object_feature_penalties) must contain finite non-negative values "
                 "(got %g at index %zu).", v, i);
    }
  }
  if (!std::isfinite(cegb_tradeoff) || cegb_tradeoff < 0.0) {
    Log::Fatal("cegb_tradeoff (penalties_coefficient) must be finite and non-negative (got %g).", cegb_tradeoff);
  }
  if (!std::isfinite(cegb_penalty_split) || cegb_penalty_split < 0.0) {
    Log::Fatal("cegb_penalty_split must be finite and non-negative (got %g).", cegb_penalty_split);
  }
  if (linear_split_gain) {
    if (!linear_tree) {
      Log::Fatal("linear_split_gain=true requires linear_tree=true.");
    }
    if (!forcedsplits_filename.empty()) {
      Log::Fatal("linear_split_gain=true does not support forcedsplits_filename.");
    }
    if (!monotone_constraints.empty()) {
      Log::Fatal("linear_split_gain=true does not support monotone_constraints.");
    }
    if (!interaction_constraints.empty()) {
      Log::Fatal("linear_split_gain=true does not support interaction_constraints.");
    }
    if (honest) {
      Log::Fatal("linear_split_gain=true does not support honest=true.");
    }
    if (trees_per_gradient > 1) {
      Log::Fatal("linear_split_gain=true does not support trees_per_gradient > 1 (got %d).", trees_per_gradient);
    }
    if (lambda_l1 > 0.0) {
      Log::Fatal("linear_split_gain=true does not support lambda_l1 > 0 (got %g).", lambda_l1);
    }
    if (path_smooth > 0.0) {
      Log::Fatal("linear_split_gain=true does not support path_smooth > 0 (got %g).", path_smooth);
    }
    if (extra_trees) {
      Log::Fatal("linear_split_gain=true does not support extra_trees=true.");
    }
    if (cegb_penalty_split > 0.0 ||
        !cegb_penalty_feature_lazy.empty() || !cegb_penalty_feature_coupled.empty()) {
      Log::Fatal("linear_split_gain=true does not support CEGB feature/split penalties.");
    }
    if (!feature_contri.empty()) {
      Log::Fatal("linear_split_gain=true does not support feature_contri.");
    }
    if (missing_value_policy != std::string("default_direction")) {
      Log::Fatal("linear_split_gain=true does not support missing_value_policy=%s.",
                 missing_value_policy.c_str());
    }
  }
  if (device_type == std::string("metal")) {
    // force row-wise for metal version
    force_col_wise = false;
    force_row_wise = true;
    if (tree_growth != std::string("leaf_wise") && tree_growth != std::string("oblivious")) {
      Log::Fatal("tree_growth=%s is not yet supported with device_type=metal; use device_type=cpu, tree_growth=leaf_wise, or tree_growth=oblivious.",
                 tree_growth.c_str());
    }
    if (tree_mode == std::string("vector_leaf") &&
        (!split_select_weights.empty() || !always_split_variables.empty() ||
         !feature_groups.empty() || !feature_group_weights.empty())) {
      Log::Fatal("split_select_weights, always_split_variables, feature_groups and feature_group_weights are not yet "
                 "supported with device_type=metal and tree_mode=vector_leaf; use device_type=cpu.");
    }
  }
  // linear tree learner must be serial type and run on CPU, CUDA, or Metal device
  if (linear_tree) {
    if (device_type != std::string("cpu") && device_type != std::string("cuda") &&
        device_type != std::string("metal")) {
      device_type = "cpu";
      Log::Warning("Linear tree learner only works with CPU, CUDA, and Metal. Falling back to CPU now.");
    }
    if (tree_learner != std::string("serial") &&
        !(device_type == std::string("cuda") && num_gpu > 1 &&
          tree_learner == std::string("feature"))) {
      Log::Fatal("linear_tree=true requires tree_learner=serial (or tree_learner=feature with "
                 "device_type=cuda and num_gpu>1); got tree_learner=%s.",
                 tree_learner.c_str());
    }
    if (zero_as_missing) {
      Log::Fatal("zero_as_missing must be false when fitting linear trees.");
    }
    // these replace leaf outputs by residual percentiles, which linear leaves do not predict with (#1555). Only for
    // fitting tasks, so a training config can be reused to predict; GBDT checks the objective it actually trains.
    if ((task == TaskType::kTrain || task == TaskType::KRefitTree) &&
        (objective == std::string("regression_l1") || objective == std::string("quantile") ||
         objective == std::string("mape") || objective == std::string("multi_quantile"))) {
      Log::Fatal("Cannot use %s objective when fitting linear trees.", objective.c_str());
    }
  }
  if (feature_fraction_bylevel < 1.0 && (!split_select_weights.empty() || !always_split_variables.empty() ||
                                         !feature_groups.empty() || !feature_group_weights.empty())) {
    // these draw every node's features by rules of their own out of all features, which no level's sample contains
    Log::Fatal("feature_fraction_bylevel does not support split_select_weights, always_split_variables, "
               "feature_groups or feature_group_weights; use feature_fraction_bynode with them.");
  }
  // min_data_in_leaf must be at least 2 if path smoothing is active. This is because when the split is calculated
  // the count is calculated using the proportion of hessian in the leaf which is rounded up to nearest int, so it can
  // be 1 when there is actually no data in the leaf. In rare cases this can cause a bug because with path smoothing the
  // calculated split gain can be positive even with zero gradient and hessian.
  if (path_smooth > kEpsilon && min_data_in_leaf < 2) {
    min_data_in_leaf = 2;
    Log::Warning("min_data_in_leaf has been increased to 2 because this is required when path smoothing is active.");
  }
  // any other value silently fell back to the basic method (LeafConstraintsBase::Create tests the two other names,
  // case-sensitively: "Intermediate" was basic too)
  if (monotone_constraints_method != std::string("basic") && monotone_constraints_method != std::string("intermediate") &&
      monotone_constraints_method != std::string("advanced")) {
    Log::Fatal("Unknown monotone_constraints_method \"%s\": must be basic, intermediate or advanced",
               monotone_constraints_method.c_str());
  }
  if (is_parallel && (monotone_constraints_method == std::string("intermediate") || monotone_constraints_method == std::string("advanced"))) {
    // In distributed mode, local node doesn't have histograms on all features, cannot perform "intermediate" monotone constraints.
    Log::Warning("Cannot use \"intermediate\" or \"advanced\" monotone constraints in distributed learning, auto set to \"basic\" method.");
    monotone_constraints_method = "basic";
  }
  if ((feature_fraction_bynode != 1.0 || feature_fraction_bylevel != 1.0) && (monotone_constraints_method == std::string("intermediate") || monotone_constraints_method == std::string("advanced"))) {
    // "intermediate" monotone constraints need to recompute splits. If the features are sampled when computing the
    // split initially, then the sampling needs to be recorded or done once again, which is currently not supported
    Log::Warning("Cannot use \"intermediate\" or \"advanced\" monotone constraints with feature fraction different from 1, auto set monotone constraints to \"basic\" method.");
    monotone_constraints_method = "basic";
  }
  if (HasMonotoneConstraint() && monotone_constraints_method != std::string("basic") &&
      (!split_select_weights.empty() || !always_split_variables.empty() || !feature_groups.empty() ||
       !feature_group_weights.empty())) {
    // these sample the features of every node too, as feature_fraction_bynode does
    Log::Warning("Cannot use \"%s\" monotone constraints with split_select_weights, always_split_variables, feature_groups "
                 "or feature_group_weights, auto set to \"basic\" method.", monotone_constraints_method.c_str());
    monotone_constraints_method = "basic";
  }
  if (histogram_pool_size > 0 && HasMonotoneConstraint() && monotone_constraints_method != std::string("basic")) {
    // these methods revise the best split of older leaves, which needs the histograms of all leaves
    Log::Warning("histogram_pool_size=%g is ignored with monotone_constraints_method=%s, which needs the histograms of "
                 "all leaves to keep the constraints", histogram_pool_size, monotone_constraints_method.c_str());
    histogram_pool_size = -1;
  }
  if (post_prune_gamma > 0.0 && !monotone_constraints.empty() && monotone_constraints_method != std::string("basic")) {
    // intermediate/advanced fit other leaves against the outputs of a subtree's leaves, so collapsing that subtree to
    // its internal value can break monotonicity; basic bounds are fixed when a node is created, so collapsing is safe
    Log::Fatal("post_prune_gamma > 0 only supports the \"basic\" monotone_constraints_method. Got \"%s\".",
               monotone_constraints_method.c_str());
  }
  if (missing_value_policy != std::string("default_direction") &&
      missing_value_policy != std::string("local_imputation") &&
      missing_value_policy != std::string("random_local_imputation")) {
    Log::Fatal("Unknown missing_value_policy '%s'; expected 'default_direction', 'local_imputation', or 'random_local_imputation'.",
               missing_value_policy.c_str());
  }
  if (honest) {
    if (linear_tree) {
      Log::Fatal("honest=true is not yet supported with linear_tree=true.");
    }
    if (tree_mode == std::string("vector_leaf")) {
      Log::Fatal("honest=true is not yet supported with tree_mode=vector_leaf.");
    }
    bool has_monotone = false;
    for (int8_t mc : monotone_constraints) {
      if (mc != 0) {
        has_monotone = true;
        break;
      }
    }
    if (has_monotone) {
      Log::Fatal("honest=true is not supported with monotone_constraints.");
    }
    if (honest_ratio_leaf_examples <= 0.0 || honest_ratio_leaf_examples >= 1.0) {
      Log::Fatal("honest_ratio_leaf_examples must be strictly between 0 and 1, got %g.",
                 honest_ratio_leaf_examples);
    }
  }
  if (max_depth > 0 && monotone_penalty >= max_depth) {
    Log::Warning("Monotone penalty greater than tree depth. Monotone features won't be used.");
  }
  if (min_data_in_leaf <= 0 && min_sum_hessian_in_leaf <= kEpsilon) {
    Log::Warning(
        "Cannot set both min_data_in_leaf and min_sum_hessian_in_leaf to 0. "
        "Will set min_data_in_leaf to 1.");
    min_data_in_leaf = 1;
  }
  if (boosting == std::string("goss")) {
    boosting = std::string("gbdt");
    data_sample_strategy = std::string("goss");
    Log::Warning("Found boosting=goss. For backwards compatibility reasons, Falcata interprets this as boosting=gbdt, data_sample_strategy=goss."
                 "To suppress this warning, set data_sample_strategy=goss instead.");
  }

  if (task == TaskType::kTrain) {
    CheckMultiGPUBoostingSupport();
  }

  if (bagging_by_query && data_sample_strategy != std::string("bagging")) {
    Log::Warning("bagging_by_query=true is only compatible with data_sample_strategy=bagging. Setting bagging_by_query=false.");
    bagging_by_query = false;
  }
  {
    std::string dist_lower = aft_loss_distribution;
    std::transform(dist_lower.begin(), dist_lower.end(), dist_lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (dist_lower != std::string("normal") && dist_lower != std::string("logistic") &&
        dist_lower != std::string("extreme")) {
      Log::Fatal("Unknown aft_loss_distribution '%s'; expected 'normal', 'logistic', or 'extreme'.",
                 aft_loss_distribution.c_str());
    }
    aft_loss_distribution = dist_lower;
  }
  {
    std::string mode_lower = model_shrink_mode;
    std::transform(mode_lower.begin(), mode_lower.end(), mode_lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (mode_lower != std::string("constant") && mode_lower != std::string("decreasing")) {
      Log::Fatal("Unknown model_shrink_mode '%s'; expected 'constant' or 'decreasing'.",
                 model_shrink_mode.c_str());
    }
    model_shrink_mode = mode_lower;
  }
  if (!std::isfinite(mvs_reg)) {
    Log::Fatal("mvs_reg must be finite (got %g).", mvs_reg);
  }
  if (!std::isfinite(diffusion_temperature) || !(diffusion_temperature > 0.0)) {
    Log::Fatal("diffusion_temperature must be finite and > 0.0 (got %g).", diffusion_temperature);
  }
  if (!std::isfinite(model_shrink_rate) || model_shrink_rate < 0.0) {
    Log::Fatal("model_shrink_rate must be finite and >= 0.0 (got %g).", model_shrink_rate);
  }
  if (model_shrink_rate > 0.0) {
    if (boosting != std::string("gbdt")) {
      Log::Fatal("model_shrink_rate > 0 is only supported with boosting=gbdt (got boosting=%s).",
                 boosting.c_str());
    }
    if (model_shrink_mode == std::string("constant") && learning_rate * model_shrink_rate >= 1.0) {
      Log::Fatal("For model_shrink_mode=constant, learning_rate * model_shrink_rate must be < 1.0 "
                 "(got learning_rate=%g, model_shrink_rate=%g).",
                 learning_rate, model_shrink_rate);
    }
    if (model_shrink_mode == std::string("decreasing") && model_shrink_rate >= 1.0) {
      Log::Fatal("For model_shrink_mode=decreasing, model_shrink_rate must be < 1.0 (got %g).",
                 model_shrink_rate);
    }
  }
  if (langevin && (boosting == std::string("rf") || boosting == std::string("dart"))) {
    Log::Fatal("langevin=true is not supported with boosting=%s.", boosting.c_str());
  }
  if (!std::isfinite(nesterov_max_momentum) || !(nesterov_max_momentum > 0.0) || !(nesterov_max_momentum < 1.0)) {
    Log::Fatal("nesterov_max_momentum must be finite and strictly in (0, 1) (got %g).", nesterov_max_momentum);
  }
  {
    std::string ns = nesterov_schedule;
    std::transform(ns.begin(), ns.end(), ns.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ns == "nesterov" || ns == "constant") {
      nesterov_schedule = ns;
    } else {
      Log::Fatal("Unknown nesterov_schedule=%s (expected \"nesterov\" or \"constant\").", nesterov_schedule.c_str());
    }
  }
  if (nesterov) {
    if (boosting != std::string("gbdt")) {
      Log::Fatal("nesterov=true is only supported with boosting=gbdt (got boosting=%s).", boosting.c_str());
    }
    if (trees_per_gradient > 1) {
      Log::Fatal("nesterov=true is not supported with trees_per_gradient > 1 (got %d).", trees_per_gradient);
    }
    if (model_shrink_rate > 0.0) {
      Log::Fatal("nesterov=true cannot be combined with model_shrink_rate > 0 (got %g).", model_shrink_rate);
    }
    if (linear_tree) {
      Log::Fatal("nesterov=true is not supported with linear_tree=true.");
    }
    if (tree_mode == std::string("vector_leaf")) {
      Log::Fatal("nesterov=true is not supported with tree_mode=vector_leaf.");
    }
    if (bagging_by_query) {
      Log::Fatal("nesterov=true is not supported with bagging_by_query=true.");
    }
  }
  // Normalize and validate FairGBM fairness parameters.
  {
    std::string fc = Common::Trim(fairness_constraint);
    std::transform(fc.begin(), fc.end(), fc.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (fc == "equalized_odds" || fc == "eo") {
      fairness_constraint = "equalized_odds";
    } else if (fc == "fpr_parity" || fc == "predictive_equality" || fc == "fpr") {
      fairness_constraint = "fpr_parity";
    } else if (fc == "fnr_parity" || fc == "equal_opportunity" || fc == "fnr") {
      fairness_constraint = "fnr_parity";
    } else if (fc == "demographic_parity" || fc == "statistical_parity" || fc == "dp") {
      fairness_constraint = "demographic_parity";
    } else {
      Log::Fatal("Unknown fairness_constraint=%s (expected \"equalized_odds\", \"fpr_parity\", "
                 "\"fnr_parity\", or \"demographic_parity\").",
                 fairness_constraint.c_str());
    }

    std::string dm = Common::Trim(fairness_dual_mode);
    std::transform(dm.begin(), dm.end(), dm.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (dm == "hard" || dm == "soft") {
      fairness_dual_mode = dm;
    } else {
      Log::Fatal("Unknown fairness_dual_mode=%s (expected \"hard\" or \"soft\").",
                 fairness_dual_mode.c_str());
    }
  }
  if (!std::isfinite(fairness_multiplier_lr) || fairness_multiplier_lr < 0.0) {
    Log::Fatal("fairness_multiplier_lr must be finite and >= 0 (got %g).", fairness_multiplier_lr);
  }
  if (!std::isfinite(fairness_threshold) || fairness_threshold <= 0.0 || fairness_threshold >= 1.0) {
    Log::Fatal("fairness_threshold must be finite and in (0, 1) (got %g).", fairness_threshold);
  }
  if (!std::isfinite(fairness_slack) || fairness_slack < 0.0) {
    Log::Fatal("fairness_slack must be finite and >= 0 (got %g).", fairness_slack);
  }
  if (!std::isfinite(fairness_multiplier_max) || fairness_multiplier_max <= 0.0) {
    Log::Fatal("fairness_multiplier_max must be finite and > 0 (got %g).", fairness_multiplier_max);
  }
  if (objective == std::string("fairgbm")) {
    if (boosting != std::string("gbdt")) {
      Log::Fatal("objective=fairgbm is only supported with boosting=gbdt (got boosting=%s).", boosting.c_str());
    }
    if (num_machines > 1) {
      Log::Fatal("objective=fairgbm currently requires single-machine training.");
    }
    if (trees_per_gradient > 1) {
      Log::Fatal("objective=fairgbm is not supported with trees_per_gradient > 1 (got %d).",
                 trees_per_gradient);
    }
    if (tree_mode == std::string("vector_leaf")) {
      Log::Fatal("objective=fairgbm is not supported with tree_mode=vector_leaf.");
    }
    if (nesterov) {
      Log::Fatal("objective=fairgbm cannot be combined with nesterov=true.");
    }
    if (bagging_by_query) {
      Log::Fatal("objective=fairgbm cannot be combined with bagging_by_query=true.");
    }
    if (langevin) {
      Log::Fatal("objective=fairgbm cannot be combined with langevin=true.");
    }
    if (is_unbalance || focal_gamma > 0.0 || asl_gamma_neg > 0.0 || binary_pos_margin > 0.0 || focal_alpha >= 0.0) {
      Log::Fatal("objective=fairgbm cannot be combined with is_unbalance, focal_gamma, asl_gamma_neg, "
                 "binary_pos_margin, or focal_alpha (use scale_pos_weight if needed).");
    }
  }
  for (const auto& m : metric) {
    if (m == std::string("fpr_diff") || m == std::string("fnr_diff") ||
        m == std::string("equalized_odds_diff") || m == std::string("demographic_parity_diff")) {
      if (num_class > 1 || objective == std::string("multiclass") || objective == std::string("multiclassova") ||
          objective == std::string("multi_label") || objective == std::string("multi_regression") ||
          objective == std::string("multi_quantile") || objective == std::string("rmse_with_uncertainty") ||
          objective == std::string("ordinal_cdf") || objective == std::string("distributional")) {
        Log::Fatal("metric=%s is only supported for single-output binary classification (got objective=%s, num_class=%d).",
                   m.c_str(), objective.c_str(), num_class);
      }
    }
    if (m == std::string("pearson") && num_machines > 1) {
      // machines evaluate the rows they hold, and the pooled correlation is no average of theirs
      Log::Fatal("metric=pearson currently requires single-machine training.");
    }
    if (m == std::string("pearson")) {
      if (num_class > 1 || objective == std::string("multiclass") || objective == std::string("multiclassova") ||
          objective == std::string("multi_label") || objective == std::string("multi_regression") ||
          objective == std::string("multi_quantile") || objective == std::string("rmse_with_uncertainty") ||
          objective == std::string("ordinal_cdf") || objective == std::string("distributional")) {
        Log::Fatal("metric=%s is only supported for single-output objectives (got objective=%s, num_class=%d).",
                   m.c_str(), objective.c_str(), num_class);
      }
    }
    if (IsEraCorrelation(m) && !IsEraCorrelation(objective) && objective != std::string("multi_regression") &&
        (num_class > 1 || objective == std::string("ordinal_cdf") || objective == std::string("distributional"))) {
      Log::Fatal("metric=%s with num_class > 1 needs one label column per output: objective=multi_regression, "
                 "era_corr, or era_sharpe (got objective=%s, num_class=%d).",
                 m.c_str(), objective.c_str(), num_class);
    }
  }
  if (!std::isfinite(era_corr_eps) || era_corr_eps < 1e-12 || era_corr_eps > 1e6) {
    Log::Fatal("era_corr_eps must be finite and in [1e-12, 1e6] (got %g).", era_corr_eps);
  }
  if (!std::isfinite(era_sharpe_eps) || era_sharpe_eps < 1e-12 || era_sharpe_eps > 1e6) {
    Log::Fatal("era_sharpe_eps must be finite and in [1e-12, 1e6] (got %g).", era_sharpe_eps);
  }
  if (!std::isfinite(era_sharpe_min_weight) || era_sharpe_min_weight < 0.0 || era_sharpe_min_weight > 1e6) {
    Log::Fatal("era_sharpe_min_weight must be finite and in [0, 1e6] (got %g).", era_sharpe_min_weight);
  }
  auto check_single_node_gbdt_or_dart = [&](const char* feat_name) {
    if (boosting != std::string("gbdt") && boosting != std::string("dart")) {
      Log::Fatal("%s is only supported with boosting=gbdt or dart (got boosting=%s).",
                 feat_name, boosting.c_str());
    }
    if (num_machines > 1) {
      Log::Fatal("%s currently requires single-machine training.", feat_name);
    }
    if (trees_per_gradient > 1) {
      Log::Fatal("%s is not supported with trees_per_gradient > 1 (got %d).",
                 feat_name, trees_per_gradient);
    }
    if (bagging_by_query) {
      Log::Fatal("%s cannot be combined with bagging_by_query=true.", feat_name);
    }
  };
  if (IsEraCorrelation(objective)) {
    const std::string label = std::string("objective=") + objective;
    check_single_node_gbdt_or_dart(label.c_str());
    if (num_class > 1 && num_gpu > 1 && device_type == std::string("cuda")) {
      Log::Fatal("objective=%s with num_class > 1 is not supported with num_gpu > 1.", objective.c_str());
    }
  }
  if (!std::isfinite(feature_neutral_lambda) || feature_neutral_lambda < 0.0 || feature_neutral_lambda > 1e6) {
    Log::Fatal("feature_neutral_lambda must be finite and in [0, 1e6] (got %g).", feature_neutral_lambda);
  }
  if (feature_neutral_max_features < 0) {
    Log::Fatal("feature_neutral_max_features must be >= 0 (got %d).", feature_neutral_max_features);
  }
  if (feature_neutral_lambda > 0.0) {
    check_single_node_gbdt_or_dart("feature_neutral_lambda > 0");
    if (tree_mode == std::string("vector_leaf")) {
      Log::Fatal("feature_neutral_lambda > 0 is not supported with tree_mode=vector_leaf.");
    }
    if (num_class > 1 || objective == std::string("multiclass") || objective == std::string("multiclassova") ||
        objective == std::string("multi_label") || objective == std::string("multi_regression") ||
        objective == std::string("multi_quantile") || objective == std::string("rmse_with_uncertainty") ||
        objective == std::string("ordinal_cdf") || objective == std::string("distributional") || objective == std::string("custom")) {
      Log::Fatal("feature_neutral_lambda > 0 is only supported for single-output built-in objectives "
                 "(got objective=%s, num_class=%d).", objective.c_str(), num_class);
    }
    if (objective == std::string("regression_l1") || objective == std::string("quantile") ||
        objective == std::string("mape")) {
      Log::Fatal("feature_neutral_lambda > 0 is not supported with renewed-leaf objective '%s' "
                 "whose leaf values overwrite Newton steps with residual quantiles.", objective.c_str());
    }
  }
  if (!std::isfinite(pgbm_tree_correlation) || pgbm_tree_correlation < -1.0 || pgbm_tree_correlation > 0.5) {
    Log::Fatal("pgbm_tree_correlation must be finite and in [-1.0, 0.5] (got %g).", pgbm_tree_correlation);
  }
  if (pgbm_leaf_variance) {
    if (boosting != std::string("gbdt")) {
      Log::Fatal("pgbm_leaf_variance=true is only supported with boosting=gbdt (got boosting=%s).", boosting.c_str());
    }
    if (num_class > 1 || objective == std::string("multiclass") || objective == std::string("multiclassova") ||
        objective == std::string("multi_label") || objective == std::string("multi_regression") ||
        objective == std::string("multi_quantile") || objective == std::string("rmse_with_uncertainty") ||
        objective == std::string("ordinal_cdf") || objective == std::string("distributional")) {
      Log::Fatal("pgbm_leaf_variance=true is only supported for single-output objectives (got objective=%s, num_class=%d).",
                 objective.c_str(), num_class);
    }
    if (objective == std::string("regression_l1") || objective == std::string("quantile") ||
        objective == std::string("mape")) {
      Log::Fatal("pgbm_leaf_variance=true is not supported for renewed-leaf objectives (%s) whose leaf outputs "
                 "replace Newton steps with residual quantiles.",
                 objective.c_str());
    }
    if (data_sample_strategy != std::string("bagging")) {
      Log::Fatal("pgbm_leaf_variance=true is not supported with data_sample_strategy=%s (in-place gradient "
                 "reweighting biases second moments; use bagging).",
                 data_sample_strategy.c_str());
    }
    if (langevin) {
      Log::Fatal("pgbm_leaf_variance=true is not supported with langevin=true (gradient noise inflates leaf variances).");
    }
    if (tree_mode == std::string("vector_leaf")) {
      Log::Fatal("pgbm_leaf_variance=true is not supported with tree_mode=vector_leaf.");
    }
    if (linear_tree) {
      Log::Fatal("pgbm_leaf_variance=true is not supported with linear_tree=true.");
    }
    if (post_prune_gamma > 0.0) {
      Log::Fatal("pgbm_leaf_variance=true is not supported with post_prune_gamma > 0 (got %g).", post_prune_gamma);
    }
    if (honest) {
      Log::Fatal("pgbm_leaf_variance=true is not supported with honest=true.");
    }
    if (num_machines > 1) {
      Log::Fatal("pgbm_leaf_variance=true currently requires single-machine training.");
    }
    if (trees_per_gradient > 1) {
      Log::Fatal("pgbm_leaf_variance=true is not supported with trees_per_gradient > 1 (got %d).",
                 trees_per_gradient);
    }
    if (bagging_by_query) {
      Log::Fatal("pgbm_leaf_variance=true is not supported with bagging_by_query=true.");
    }
  }
  CheckSharedParams();
}

void Config::CheckMultiGPUBoostingSupport() const {
  if (device_type == std::string("cuda") && num_gpu > 1) {
    if (boosting != std::string("gbdt") && boosting != std::string("rf") &&
        boosting != std::string("dart")) {
      Log::Fatal("Multi-GPU training (num_gpu=%d > 1) is only supported with boosting=gbdt, rf, or dart, "
                 "not boosting=%s; set num_gpu=1.",
                 num_gpu, boosting.c_str());
    }
  }
}

void Config::CheckSharedParams() const {
  // libgomp lays out a parallel team's start-up state on the calling thread's stack (alloca), so num_threads=100000
  // overflowed the stack and the process segfaulted in the first parallel region. More threads than this never help.
  // Predictions set the same OpenMP thread count from their own parameters, so they check it too.
  const int max_num_threads = std::max(1024, 4 * static_cast<int>(std::thread::hardware_concurrency()));
  if (num_threads > max_num_threads) {
    Log::Fatal("num_threads=%d is more than the supported %d (4 x the %u hardware threads, at least 1024)", num_threads,
               max_num_threads, std::thread::hardware_concurrency());
  }
}

std::string Config::ToString() const {
  std::stringstream str_buf;
  str_buf << "[boosting: " << boosting << "]\n";
  str_buf << "[objective: " << objective << "]\n";
  str_buf << "[metric: " << Common::Join(metric, ",") << "]\n";
  str_buf << "[tree_learner: " << tree_learner << "]\n";
  str_buf << "[device_type: " << device_type << "]\n";
  str_buf << SaveMembersToString();
  return str_buf.str();
}

const std::string Config::DumpAliases() {
  auto map = Config::parameter2aliases();
  for (auto& pair : map) {
    std::sort(pair.second.begin(), pair.second.end(), SortAlias);
  }
  std::stringstream str_buf;
  str_buf << "{\n";
  bool first = true;
  for (const auto& pair : map) {
    if (first) {
      str_buf << "   \"";
      first = false;
    } else {
      str_buf << "   , \"";
    }
    str_buf << pair.first << "\": [";
    if (pair.second.size() > 0) {
      str_buf << "\"" << CommonC::Join(pair.second, "\", \"") << "\"";
    }
    str_buf << "]\n";
  }
  str_buf << "}\n";
  return str_buf.str();
}

}  // namespace Falcata
