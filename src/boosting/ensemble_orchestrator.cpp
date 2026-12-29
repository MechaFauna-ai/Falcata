/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "ensemble_orchestrator.hpp"

#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/tree.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/deadline_clock.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Falcata/utils/tomek_links.hpp>

#include "ensemble_imbalance.hpp"
#include "ensemble_override_policy.hpp"
#include "ensemble_selector.hpp"
#include "ensemble_train_cpu.hpp"
#include "ensemble_train_cv.hpp"
#ifdef USE_CUDA
#include <cuda_runtime.h>
#include "../treelearner/cuda/cuda_ensemble_trainer.hpp"
#endif  // USE_CUDA

namespace Falcata {

namespace {

using ParamMap = std::unordered_map<std::string, std::string>;

std::string ToLowerCopy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

bool HasUsableCUDADevice() {
#ifdef USE_CUDA
  int device_count = 0;
  const cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return device_count > 0;
#else
  return false;
#endif
}

bool IsBinaryObjectiveStr(const std::string& obj) {
  return obj == "binary" || obj == "binary_logloss" || obj == "focal" ||
         obj == "binary_focal" || obj == "focal_loss";
}

bool IsSoftLabelObjectiveStr(const std::string& obj) {
  return obj == "cross_entropy" || obj == "xentropy";
}

bool IsMulticlassObjectiveStr(const std::string& obj) {
  return obj == "multiclass" || obj == "softmax";
}

ParamMap ParseCanonicalParamMap(const std::string& params) {
  ParamMap m = params.empty() ? ParamMap{} : Config::Str2Map(params.c_str());
  ParameterAlias::KeyAliasTransform(&m);
  return m;
}

std::string SerializeParamMap(const ParamMap& m) {
  if (m.empty()) {
    return std::string();
  }
  std::vector<std::string> keys;
  keys.reserve(m.size());
  for (const auto& kv : m) {
    keys.push_back(kv.first);
  }
  std::sort(keys.begin(), keys.end());
  std::string out;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (i > 0) {
      out.push_back(' ');
    }
    const auto it = m.find(keys[i]);
    out.append(it->first);
    out.push_back('=');
    out.append(it->second);
  }
  return out;
}

std::string ResolveBoostingKind(const ParamMap& base_map, const ParamMap& ov_map) {
  std::string kind = "gbdt";
  auto it_ov = ov_map.find("boosting");
  if (it_ov != ov_map.end() && !it_ov->second.empty()) {
    kind = ToLowerCopy(it_ov->second);
  } else {
    auto it_base = base_map.find("boosting");
    if (it_base != base_map.end() && !it_base->second.empty()) {
      kind = ToLowerCopy(it_base->second);
    }
  }
  if (kind == "random_forest") {
    return "rf";
  }
  return kind;
}

bool IsRFOrDart(const std::string& kind) {
  return kind == "rf" || kind == "dart";
}

bool TryParseDouble(const std::string& s, double* out) {
  if (s.empty()) return false;
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || *end != '\0' || !std::isfinite(v)) return false;
  *out = v;
  return true;
}

bool TryParseInt(const std::string& s, int* out) {
  if (s.empty()) return false;
  char* end = nullptr;
  const int64_t v = static_cast<int64_t>(std::strtoll(s.c_str(), &end, 10));
  if (end == s.c_str() || *end != '\0') return false;
  if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
  *out = static_cast<int>(v);
  return true;
}

int ResolveDefaultValidMetricKind(const Config& cfg, const ParamMap& merged_map, bool require_supported) {
  const std::string obj = ToLowerCopy(cfg.objective);
  const bool is_binary = IsBinaryObjectiveStr(obj);
  const bool is_focal = (obj == "focal" || obj == "binary_focal" || obj == "focal_loss" || cfg.focal_gamma > 0.0);
  const bool is_multi = IsMulticlassObjectiveStr(obj);
  const bool is_soft = IsSoftLabelObjectiveStr(obj);

  auto it_m = merged_map.find("metric");
  if (it_m != merged_map.end() && !it_m->second.empty()) {
    std::vector<std::string> toks;
    for (const auto& raw_tok : Common::Split(it_m->second.c_str(), ',')) {
      const std::string t = Common::Trim(raw_tok);
      if (!t.empty()) {
        toks.push_back(ToLowerCopy(t));
      }
    }
    if (toks.size() > 1) {
      if (require_supported) {
        Log::Fatal("FLC_EnsembleTrainGroup: fold validation supports at most one metric, got '%s'",
                   it_m->second.c_str());
      }
    } else if (toks.size() == 1) {
      const std::string& m0 = toks[0];
      if (is_multi) {
        if (m0 == "multi_logloss" || m0 == "multiclass" || m0 == "softmax") return 6;
        if (m0 == "multi_error" || m0 == "multiclass_error") return 7;
      } else if (is_binary) {
        if (m0 == "binary_focal" || m0 == "focal" || m0 == "focal_loss") return 3;
        if (m0 == "average_precision" || m0 == "pr_auc" || m0 == "prauc" || m0 == "ap") return 9;
        if (m0 == "auc" || m0 == "roc_auc") return 10;
        if (m0 == "binary_logloss" || m0 == "binary") return 2;
      } else if (is_soft) {
        if (IsSoftLabelObjectiveStr(m0)) return 11;
      } else {
        if (m0 == "rmse" || m0 == "l2_root" || m0 == "root_mean_squared_error") return 1;
        if (m0 == "l2" || m0 == "regression" || m0 == "regression_l2" || m0 == "mse" ||
            m0 == "mean_squared_error") {
          return 0;
        }
      }
      if (require_supported) {
        const char* supported = is_multi ? "multi_logloss, multi_error"
                                         : (is_binary ? "binary_logloss, binary_focal, average_precision, auc"
                                                      : (is_soft ? "cross_entropy" : "l2, rmse"));
        Log::Fatal("FLC_EnsembleTrainGroup: fold validation does not support metric='%s' "
                   "(supported for objective '%s': %s)",
                   m0.c_str(), obj.c_str(), supported);
      }
    }
  }
  if (is_multi) return 6;
  if (is_soft) return 11;
  if (is_focal) return 3;
  if (is_binary) return 2;
  return 0;
}

void ValidateBatchedFamilyOverrides(const ParamMap& base_map,
                                    const Config& base_cfg,
                                    const std::vector<ParamMap>& fam_ov_maps) {
  const bool base_is_bin = IsBinaryObjectiveStr(ToLowerCopy(base_cfg.objective));
  for (size_t p = 0; p < fam_ov_maps.size(); ++p) {
    for (const auto& kv : fam_ov_maps[p]) {
      const int cls = ClassifyEnsembleOverrideKey(kv.first);
      if (cls == C_API_ENSEMBLE_OVERRIDE_IMMUTABLE) {
        const bool compat_bin_focal =
            base_is_bin && kv.first == "objective" && IsBinaryObjectiveStr(ToLowerCopy(kv.second));
        const bool same_soft = kv.first == "objective" && IsSoftLabelObjectiveStr(ToLowerCopy(base_cfg.objective)) &&
                               IsSoftLabelObjectiveStr(ToLowerCopy(kv.second));
        if (compat_bin_focal || same_soft) {
          continue;
        }
        auto it_base = base_map.find(kv.first);
        if (it_base != base_map.end() && ToLowerCopy(it_base->second) == ToLowerCopy(kv.second)) {
          continue;
        }
        Log::Fatal("FLC_EnsembleTrainGroup: family %zu overrides dataset/global-immutable parameter '%s'.",
                   p, kv.first.c_str());
      }
    }
  }
}

int64_t ComputeMemberSeed(const GroupTrainConfig& cfg, int rep_idx, int spec_idx, int fold_idx) {
  const int64_t rep_off = static_cast<int64_t>(rep_idx) * 10007LL;
  if (cfg.seed_mode == EnsembleOrchestratorSeedMode::kMulticlass) {
    return static_cast<int64_t>(cfg.seed) + static_cast<int64_t>(cfg.base_seed_offset) + rep_off +
           static_cast<int64_t>(spec_idx) * 1009LL + static_cast<int64_t>(fold_idx) * 31LL;
  }
  return static_cast<int64_t>(cfg.seed) + static_cast<int64_t>(cfg.base_seed_offset) + rep_off +
         static_cast<int64_t>(spec_idx) * 100LL + static_cast<int64_t>(fold_idx);
}

std::string BuildMemberOverrideString(const ParamMap& ov_map,
                                      EnsembleOrchestratorSeedMode seed_mode,
                                      int64_t raw_seed,
                                      bool include_drop_seed,
                                      bool strip_num_iterations) {
  ParamMap m = ov_map;
  if (strip_num_iterations) {
    m.erase("num_iterations");
  }
  const std::string s = std::to_string(static_cast<int32_t>(raw_seed));
  auto set_default_seed = [&](const char* key) {
    const auto it = m.find(key);
    if (it == m.end() || Common::Trim(it->second).empty()) {
      m[key] = s;
    }
  };
  switch (seed_mode) {
    case EnsembleOrchestratorSeedMode::kBatched:
      set_default_seed("bagging_seed");
      set_default_seed("extra_seed");
      set_default_seed("feature_fraction_seed");
      if (include_drop_seed) {
        set_default_seed("drop_seed");
      }
      break;
    case EnsembleOrchestratorSeedMode::kMulticlass:
      m.emplace("seed", s);
      break;
    case EnsembleOrchestratorSeedMode::kFoldMembers:
      m["seed"] = s;
      break;
    case EnsembleOrchestratorSeedMode::kSparseOblique:
      m["split_axis"] = "sparse_oblique";
      m["seed"] = s;
      m["sparse_oblique_seed"] = s;
      break;
    default:
      Log::Fatal("FLC_EnsembleTrainGroup: invalid seed_mode %d", static_cast<int>(seed_mode));
  }
  return SerializeParamMap(m);
}

// The sampling seeds that a family sets itself. A family trained on its own has all its parameters in the base config,
// but its members still get an override with their own seeds, which must not replace these.
ParamMap FamilySamplingSeeds(const ParamMap& fam_ov_map) {
  ParamMap seeds;
  for (const char* name : {"bagging_seed", "extra_seed", "feature_fraction_seed"}) {
    const auto it = fam_ov_map.find(name);
    if (it != fam_ov_map.end() && !Common::Trim(it->second).empty()) {
      seeds.insert(*it);
    }
  }
  return seeds;
}

uint32_t ResolveOrchestratorMemberSeed(const ParamMap& fam_ov_map, int64_t raw_seed) {
  const auto it = fam_ov_map.find("bagging_seed");
  if (it != fam_ov_map.end()) {
    const std::string trimmed = Common::Trim(it->second);
    if (!trimmed.empty()) {
      int parsed = 0;
      if (Common::AtoiAndCheck(trimmed.c_str(), &parsed)) {
        return static_cast<uint32_t>(parsed);
      }
    }
  }
  return static_cast<uint32_t>(static_cast<uint64_t>(raw_seed) & 0xFFFFFFFFULL);
}

int BoostCostRank(const std::string& kind) {
  if (kind == "dart") return 2;
  if (kind == "gbdt") return 1;
  return 0;
}

int RowDensityTier(RowMultPolicy rp) {
  if (rp == RowMultPolicy::kBalancedRUS || rp == RowMultPolicy::kBalancedRUSDynamic) return 0;
  if (rp == RowMultPolicy::kSubsample || rp == RowMultPolicy::kBootstrap) return 1;
  return 2;
}

struct BatchedMemberInput {
  std::string param_override;
  RowMultPolicy row_policy = RowMultPolicy::kFoldMask;
  int fold_id = 0;
  double row_param = 1.0;
  bool row_stochastic = true;
  uint32_t member_seed = 0u;
  int max_iterations = -1;
  std::vector<uint8_t> allowed_features;
  int oof_group = 0;
  bool apply_base_row_mult = false;
  int early_stopping_rounds = -1;
  int valid_metric_kind = -1;
  // LPT bucketed-packing metadata
  int boost_cost_rank = 1;
  int feat_count = 0;
  int num_leaves = 31;
  int max_depth = -1;
};

struct BatchedWaveOutput {
  std::vector<std::unique_ptr<Boosting>> models;
  std::vector<int> best_iterations;
  std::vector<int64_t> trees_trained;  // per member
  std::vector<double> oof_predictions;  // group-major [num_oof_groups, num_data, num_class]
  int64_t total_trees_trained = 0;
  double peak_vram_mb = 0.0;
  bool time_limit_reached = false;
};

BatchedWaveOutput RunSingleBatchedWave(const Dataset* ds,
                                       const std::string& base_params_str,
                                       const std::vector<BatchedMemberInput>& members,
                                       const uint8_t* fold_ids,
                                       const uint8_t* base_row_mult,
                                       const uint8_t* base_exempt_fold,
                                       int num_iterations,
                                       int early_stopping_rounds,
                                       int early_stopping_mode,
                                       int valid_metric_kind,
                                       int num_oof_groups,
                                       bool use_cuda,
                                       bool use_metal,
                                       bool apply_lpt_pack,
                                       double time_limit_sec) {
  const int k = static_cast<int>(members.size());
  std::vector<int> order(static_cast<size_t>(k));
  std::iota(order.begin(), order.end(), 0);

  if (apply_lpt_pack && k > 1 && !(time_limit_sec > 0.0)) {
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const auto& ma = members[static_cast<size_t>(a)];
      const auto& mb = members[static_cast<size_t>(b)];
      if (ma.boost_cost_rank != mb.boost_cost_rank) return ma.boost_cost_rank > mb.boost_cost_rank;
      if (ma.feat_count != mb.feat_count) return ma.feat_count > mb.feat_count;
      const int da = RowDensityTier(ma.row_policy);
      const int db = RowDensityTier(mb.row_policy);
      if (da != db) return da > db;
      const int ia = (ma.max_iterations > 0) ? ma.max_iterations : num_iterations;
      const int ib = (mb.max_iterations > 0) ? mb.max_iterations : num_iterations;
      if (ia != ib) return ia > ib;
      if (ma.num_leaves != mb.num_leaves) return ma.num_leaves > mb.num_leaves;
      if (ma.max_depth != mb.max_depth) return ma.max_depth > mb.max_depth;
      return a < b;
    });
  }

  std::vector<int> inv_order(static_cast<size_t>(k), 0);
  for (int pos = 0; pos < k; ++pos) {
    inv_order[static_cast<size_t>(order[static_cast<size_t>(pos)])] = pos;
  }

  BatchedWaveOutput out;
  out.models.resize(static_cast<size_t>(k));
  out.best_iterations.resize(static_cast<size_t>(k), 0);
  out.trees_trained.resize(static_cast<size_t>(k), 0);

#ifdef USE_CUDA
  if (use_cuda) {
    std::vector<EnsembleMemberSpec> specs(static_cast<size_t>(k));
    for (int pos = 0; pos < k; ++pos) {
      const auto& src = members[static_cast<size_t>(order[static_cast<size_t>(pos)])];
      auto& dst = specs[static_cast<size_t>(pos)];
      dst.param_overrides = src.param_override;
      dst.row_policy = src.row_policy;
      dst.fold_id = src.fold_id;
      dst.row_param = src.row_param;
      dst.row_stochastic = src.row_stochastic;
      dst.member_seed = src.member_seed;
      dst.has_member_seed = true;
      dst.max_iterations = src.max_iterations;
      dst.allowed_features = src.allowed_features;
      dst.oof_group = src.oof_group;
      dst.apply_base_row_mult = src.apply_base_row_mult;
      dst.early_stopping_rounds = src.early_stopping_rounds;
      dst.valid_metric_kind = src.valid_metric_kind;
    }
    EnsembleTrainResult res = CUDAEnsembleTrainer::TrainMultiGPU(
        ds, base_params_str, specs, fold_ids, base_row_mult,
        /*shared_feature_sampling=*/false, base_exempt_fold, num_iterations,
        early_stopping_rounds, static_cast<EnsembleEarlyStoppingMode>(early_stopping_mode),
        /*return_oof=*/true, /*oof_raw_score=*/true,
        static_cast<EnsembleValidMetricKind>(valid_metric_kind),
        num_oof_groups, /*need_valid_metrics=*/false, time_limit_sec);
    for (int i = 0; i < k; ++i) {
      const size_t src_pos = static_cast<size_t>(inv_order[static_cast<size_t>(i)]);
      out.trees_trained[static_cast<size_t>(i)] =
          (res.models[src_pos] != nullptr) ? res.models[src_pos]->NumberOfTotalModel() : 0;
      out.models[static_cast<size_t>(i)] = std::move(res.models[src_pos]);
      out.best_iterations[static_cast<size_t>(i)] = res.best_iterations[src_pos];
    }
    out.oof_predictions = std::move(res.oof_predictions);
    out.total_trees_trained = res.stats.total_trees_trained;
    out.peak_vram_mb = res.stats.peak_vram_mb;
    out.time_limit_reached = res.stats.time_limit_reached;
    return out;
  }
#else
  (void)use_cuda;
#endif  // USE_CUDA

  std::vector<CpuEnsembleMemberSpec> specs(static_cast<size_t>(k));
  for (int pos = 0; pos < k; ++pos) {
    const auto& src = members[static_cast<size_t>(order[static_cast<size_t>(pos)])];
    auto& dst = specs[static_cast<size_t>(pos)];
    dst.param_override = src.param_override;
    dst.row_policy = src.row_policy;
    dst.fold_id = src.fold_id;
    dst.row_param = src.row_param;
    dst.row_stochastic = src.row_stochastic;
    dst.member_seed = src.member_seed;
    dst.has_member_seed = true;
    dst.max_iterations = src.max_iterations;
    dst.allowed_features = src.allowed_features;
    dst.oof_group = src.oof_group;
    dst.apply_base_row_mult = src.apply_base_row_mult;
    dst.early_stopping_rounds = src.early_stopping_rounds;
    dst.valid_metric_kind = src.valid_metric_kind;
  }
  CpuEnsembleTrainResult res =
      use_metal
          ? TrainEnsembleMetal(
                ds, base_params_str, specs, fold_ids, base_row_mult, num_iterations,
                early_stopping_rounds, early_stopping_mode, /*return_oof=*/true,
                /*oof_raw_score=*/true, valid_metric_kind, num_oof_groups, base_exempt_fold,
                /*need_valid_metrics=*/false, time_limit_sec, /*shared_feature_sampling=*/false)
          : TrainEnsembleCPU(
                ds, base_params_str, specs, fold_ids, base_row_mult, num_iterations,
                early_stopping_rounds, early_stopping_mode, /*return_oof=*/true,
                /*oof_raw_score=*/true, valid_metric_kind, num_oof_groups, base_exempt_fold,
                /*need_valid_metrics=*/false, time_limit_sec, /*shared_feature_sampling=*/false);
  for (int i = 0; i < k; ++i) {
    const size_t src_pos = static_cast<size_t>(inv_order[static_cast<size_t>(i)]);
    out.trees_trained[static_cast<size_t>(i)] = res.member_trees_trained[src_pos];
    out.models[static_cast<size_t>(i)] = std::move(res.models[src_pos]);
    out.best_iterations[static_cast<size_t>(i)] = res.best_iterations[src_pos];
  }
  out.oof_predictions = std::move(res.oof_predictions);
  out.total_trees_trained = res.stats.total_trees_trained;
  out.peak_vram_mb = res.stats.peak_vram_mb;
  out.time_limit_reached = res.stats.time_limit_reached;
  return out;
}

int64_t ComputeEffectiveTrees(const Boosting* model, int best_iter, int num_class) {
  if (model == nullptr) return 0;
  if (best_iter > 0) {
    return static_cast<int64_t>(best_iter) * static_cast<int64_t>(std::max(1, num_class));
  }
  return static_cast<int64_t>(model->NumberOfTotalModel());
}

struct SingleRepeatOutput {
  std::vector<std::vector<std::unique_ptr<Boosting>>> family_models;
  std::vector<std::vector<int>> family_best_iterations;
  std::vector<std::vector<int>> family_member_trees_trained;
  std::vector<double> oof_predictions;  // row-major [num_data, num_families, num_class]
  std::vector<GroupFamilyStats> family_stats;
  double batch_wall_s = 0.0;
  bool time_limit_reached = false;
};

bool IsFamilyRepeatComplete(const SingleRepeatOutput& rep,
                            int pos,
                            int nfold,
                            int64_t num_data,
                            int num_families,
                            int num_class) {
  const auto& models = rep.family_models[static_cast<size_t>(pos)];
  if (static_cast<int>(models.size()) < nfold) {
    return false;
  }
  for (const auto& m : models) {
    if (m == nullptr || m->NumberOfTotalModel() <= 0) {
      return false;
    }
  }
  const size_t M = static_cast<size_t>(num_families);
  const size_t C = static_cast<size_t>(num_class);
  const size_t p = static_cast<size_t>(pos);
  for (int64_t i = 0; i < num_data; ++i) {
    const double* row = rep.oof_predictions.data() + (static_cast<size_t>(i) * M + p) * C;
    for (size_t c = 0; c < C; ++c) {
      if (!std::isfinite(row[c])) {
        return false;
      }
    }
  }
  return true;
}

void ValidateFoldIds(const uint8_t* repeated_fold_ids, int n_repeats, int64_t num_data, int nfold) {
  std::array<int64_t, 256> counts{};
  for (int r = 0; r < n_repeats; ++r) {
    counts.fill(0);
    const uint8_t* fids = repeated_fold_ids + static_cast<size_t>(r) * static_cast<size_t>(num_data);
    for (int64_t i = 0; i < num_data; ++i) {
      const uint8_t f = fids[i];
      if (static_cast<int>(f) >= nfold) {
        Log::Fatal("FLC_EnsembleTrainGroup: repeated_fold_ids[%d][%" PRId64 "]=%u >= nfold (%d)",
                   r, i, static_cast<unsigned>(f), nfold);
      }
      ++counts[f];
    }
    for (int f = 0; f < nfold; ++f) {
      if (counts[static_cast<size_t>(f)] <= 0 || counts[static_cast<size_t>(f)] >= num_data) {
        Log::Fatal("FLC_EnsembleTrainGroup: repeat %d fold %d has %" PRId64
                   " validation rows out of %" PRId64 " (each fold must have >= 1 valid and >= 1 train row)",
                   r, f, counts[static_cast<size_t>(f)], num_data);
      }
    }
  }
}

std::vector<int32_t> ComputeExecOrder(const std::vector<GroupFamilySpec>& families, bool interleave) {
  const int n_grp = static_cast<int>(families.size());
  std::vector<int32_t> order(static_cast<size_t>(n_grp));
  if (interleave && n_grp > 2) {
    std::vector<int32_t> arch_ids(static_cast<size_t>(n_grp));
    std::vector<uint8_t> deferred(static_cast<size_t>(n_grp), 0u);
    for (int p = 0; p < n_grp; ++p) {
      arch_ids[static_cast<size_t>(p)] = families[static_cast<size_t>(p)].archetype_id;
      deferred[static_cast<size_t>(p)] = families[static_cast<size_t>(p)].is_deferred ? 1u : 0u;
    }
    InterleaveByArchetype(arch_ids.data(), deferred.data(), n_grp, order.data());
  } else {
    std::iota(order.begin(), order.end(), 0);
  }
  return order;
}

SingleRepeatOutput RunSingleRepeatBatched(
    const Dataset* train_data,
    const std::vector<const Dataset*>& nested_fold_datasets,
    bool use_nested,
    const std::string& base_params_str,
    const ParamMap& base_map,
    const Config& base_cfg,
    const std::vector<GroupFamilySpec>& families,
    const std::vector<ParamMap>& fam_ov_maps,
    const std::vector<std::string>& fam_boost_kinds,
    const uint8_t* fids_r,
    int64_t num_data,
    const uint8_t* tomek_keep_r,
    const uint8_t* tomek_exempt_r,
    int rep_idx,
    const GroupTrainConfig& cfg,
    bool effective_is_cuda,
    bool effective_is_metal,
    double rep_time_limit_sec) {
  const int n_grp = static_cast<int>(families.size());
  const int nfold = cfg.nfold;
  const int num_class = std::max(1, cfg.num_class);
  const int num_total_features = train_data->num_total_features();
  const bool has_tl = (rep_time_limit_sec > 0.0);
  const auto t_rep_start = DeadlineNow();
  const auto rep_deadline =
      t_rep_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(std::min(rep_time_limit_sec, 1e9)));
  const double kNaN = std::numeric_limits<double>::quiet_NaN();

  const size_t M = static_cast<size_t>(n_grp);
  const size_t N = static_cast<size_t>(num_data);
  const size_t C = static_cast<size_t>(num_class);
  const size_t oof_elems = CheckedEnsembleOOFElements(
      static_cast<data_size_t>(num_data), n_grp, num_class, "FLC_EnsembleTrainGroup");

  SingleRepeatOutput out;
  out.family_models.resize(M);
  out.family_best_iterations.resize(M);
  out.family_member_trees_trained.resize(M);
  out.oof_predictions.assign(oof_elems, kNaN);
  out.family_stats.resize(M);

  const int base_leaves = base_cfg.num_leaves;
  const int base_depth = base_cfg.max_depth;
  const int base_vmk = ResolveDefaultValidMetricKind(base_cfg, base_map, /*require_supported=*/true);
  const bool use_by_family = (cfg.batch_mode == 1 || n_grp == 1);

  // Pre-resolve merged family configs & default validation metrics so packed and by_family paths agree.
  std::vector<ParamMap> fam_merged_maps(M);
  std::vector<int> fam_default_vmks(M, base_vmk);
  std::vector<int> fam_param_es(M, 0);
  for (int pos = 0; pos < n_grp; ++pos) {
    ParamMap fm = base_map;
    for (const auto& kv : fam_ov_maps[static_cast<size_t>(pos)]) {
      fm[kv.first] = kv.second;
    }
    fm.erase("num_iterations");
    Config fcfg;
    fcfg.Set(fm);
    fam_default_vmks[static_cast<size_t>(pos)] =
        ResolveDefaultValidMetricKind(fcfg, fm, /*require_supported=*/true);
    fam_param_es[static_cast<size_t>(pos)] = std::max(0, fcfg.early_stopping_round);
    fam_merged_maps[static_cast<size_t>(pos)] = std::move(fm);
  }

  auto fill_lpt_meta = [&](int pos, BatchedMemberInput* mi) {
    const auto& ov = fam_ov_maps[static_cast<size_t>(pos)];
    mi->boost_cost_rank = BoostCostRank(fam_boost_kinds[static_cast<size_t>(pos)]);
    mi->num_leaves = base_leaves;
    mi->max_depth = base_depth;
    auto it_l = ov.find("num_leaves");
    if (it_l != ov.end()) {
      int v = base_leaves;
      if (TryParseInt(it_l->second, &v)) mi->num_leaves = v;
    }
    auto it_d = ov.find("max_depth");
    if (it_d != ov.end()) {
      int v = base_depth;
      if (TryParseInt(it_d->second, &v)) mi->max_depth = v;
    }
    if (!mi->allowed_features.empty()) {
      int cnt = 0;
      for (uint8_t b : mi->allowed_features) {
        if (b != 0u) ++cnt;
      }
      mi->feat_count = cnt;
    } else {
      mi->feat_count = 0;
    }
  };

  auto copy_group_oof_row_subset = [&](const std::vector<double>& wave_oof,
                                       size_t src_group_idx,
                                       size_t dst_fam_pos,
                                       int filter_fold) {
    const size_t group_stride = N * C;
    if (wave_oof.size() < (src_group_idx + 1) * group_stride) return;
    const double* src_grp = wave_oof.data() + src_group_idx * group_stride;
    for (int64_t i = 0; i < num_data; ++i) {
      if (filter_fold < 0 || static_cast<int>(fids_r[i]) == filter_fold) {
        const double* src_row = src_grp + static_cast<size_t>(i) * C;
        double* dst_row = out.oof_predictions.data() + (static_cast<size_t>(i) * M + dst_fam_pos) * C;
        std::memcpy(dst_row, src_row, C * sizeof(double));
      }
    }
  };

  if (use_nested) {
    if (use_by_family) {
      for (int pos = 0; pos < n_grp; ++pos) {
        const size_t p = static_cast<size_t>(pos);
        const auto& fam = families[p];
        const auto t_f0 = std::chrono::steady_clock::now();
        const std::string fam_base_str = SerializeParamMap(fam_merged_maps[p]);
        const int fam_default_vmk = fam_default_vmks[p];
        const int vmk = (fam.valid_metric_kind >= 0) ? fam.valid_metric_kind : fam_default_vmk;
        const int rounds = (fam.num_iterations > 0) ? fam.num_iterations : cfg.default_num_iterations;
        int es = (fam.early_stopping_rounds >= 0) ? fam.early_stopping_rounds : cfg.default_early_stopping_rounds;
        if (IsRFOrDart(fam_boost_kinds[p])) {
          es = 0;
        }
        const bool use_tomek = (fam.apply_base_row_mult && tomek_keep_r != nullptr);
        int64_t trees_trained_fam = 0;
        double peak_vram_fam = 0.0;
        for (int f = 0; f < nfold; ++f) {
          double rem_f = 0.0;
          if (has_tl) {
            const double rem_left = std::chrono::duration<double>(rep_deadline - DeadlineNow()).count();
            if (rem_left <= 0.0) {
              out.time_limit_reached = true;
              break;
            }
            rem_f = rem_left / static_cast<double>(std::max(1, nfold - f));
          }
          const int64_t raw_seed = ComputeMemberSeed(cfg, rep_idx, fam.spec_index, f);
          BatchedMemberInput mi;
          mi.param_override = BuildMemberOverrideString(
              FamilySamplingSeeds(fam_ov_maps[p]), EnsembleOrchestratorSeedMode::kBatched, raw_seed,
              /*include_drop_seed=*/fam_merged_maps[p].count("drop_seed") == 0,
              /*strip_num_iterations=*/true);
          mi.row_policy = (fam.row_policy == RowMultPolicy::kAll) ? RowMultPolicy::kFoldMask : fam.row_policy;
          mi.fold_id = f;
          mi.row_param = fam.row_param;
          mi.row_stochastic = fam.row_stochastic;
          mi.member_seed = ResolveOrchestratorMemberSeed(fam_ov_maps[p], raw_seed);
          mi.max_iterations = rounds;
          mi.allowed_features = fam.allowed_features;
          mi.oof_group = 0;
          mi.apply_base_row_mult = use_tomek;
          mi.early_stopping_rounds = es;
          mi.valid_metric_kind = vmk;
          BatchedWaveOutput wave = RunSingleBatchedWave(
              nested_fold_datasets[static_cast<size_t>(f)], fam_base_str, {mi}, fids_r,
              use_tomek ? tomek_keep_r : nullptr, use_tomek ? tomek_exempt_r : nullptr,
              rounds, /*early_stopping_rounds=*/0, /*early_stopping_mode=*/(es > 0 ? 2 : 0),
              fam_default_vmk, /*num_oof_groups=*/1, effective_is_cuda, effective_is_metal, /*apply_lpt_pack=*/false, rem_f);
          if (wave.time_limit_reached) {
            out.time_limit_reached = true;
          }
          copy_group_oof_row_subset(wave.oof_predictions, 0, p, f);
          out.family_models[p].push_back(std::move(wave.models[0]));
          out.family_best_iterations[p].push_back(wave.best_iterations[0]);
          out.family_member_trees_trained[p].push_back(static_cast<int>(wave.trees_trained[0]));
          trees_trained_fam += wave.total_trees_trained;
          peak_vram_fam = std::max(peak_vram_fam, wave.peak_vram_mb);
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_f0).count();
        int64_t n_eff = 0;
        const auto& fms = out.family_models[p];
        const auto& fbs = out.family_best_iterations[p];
        for (size_t idx = 0; idx < fms.size(); ++idx) {
          n_eff += ComputeEffectiveTrees(fms[idx].get(), fbs[idx], num_class);
        }
        auto& st = out.family_stats[p];
        st.train_s = dt;
        st.trees_trained = (trees_trained_fam > 0) ? trees_trained_fam : n_eff;
        st.effective_trees = n_eff;
        st.peak_vram_mb = peak_vram_fam;
      }
      return out;
    }

    // Nested all_at_once: outer loop over fold f, batch all families on nested_fold_datasets[f].
    const std::vector<int32_t> exec_order = ComputeExecOrder(families, has_tl);
    double total_wall_s = 0.0;
    double peak_vram_acc = 0.0;
    for (int f = 0; f < nfold; ++f) {
      double rem_f = 0.0;
      if (has_tl) {
        const double rem_left = std::chrono::duration<double>(rep_deadline - DeadlineNow()).count();
        if (rem_left <= 0.0) {
          out.time_limit_reached = true;
          break;
        }
        rem_f = rem_left / static_cast<double>(std::max(1, nfold - f));
      }
      std::vector<BatchedMemberInput> members_f;
      members_f.reserve(M);
      int max_rounds_f = 1;
      bool any_tomek_f = false;
      bool any_es_f = false;
      bool any_masks = false;
      for (int32_t pos : exec_order) {
        if (!families[static_cast<size_t>(pos)].allowed_features.empty()) {
          any_masks = true;
          break;
        }
      }
      std::vector<uint8_t> ones_mask(any_masks ? static_cast<size_t>(num_total_features) : 0, 1u);
      for (int32_t pos : exec_order) {
        const size_t p = static_cast<size_t>(pos);
        const auto& fam = families[p];
        const int r_sp = (fam.num_iterations > 0) ? fam.num_iterations : cfg.default_num_iterations;
        int eff_es = (fam.early_stopping_rounds >= 0) ? fam.early_stopping_rounds : cfg.default_early_stopping_rounds;
        if (IsRFOrDart(fam_boost_kinds[p])) {
          eff_es = 0;
        }
        if (eff_es > 0) any_es_f = true;
        const bool use_tomek = (fam.apply_base_row_mult && tomek_keep_r != nullptr);
        if (use_tomek) any_tomek_f = true;
        max_rounds_f = std::max(max_rounds_f, r_sp);
        const int64_t raw_seed = ComputeMemberSeed(cfg, rep_idx, fam.spec_index, f);
        BatchedMemberInput mi;
        mi.param_override = BuildMemberOverrideString(
            fam_ov_maps[p], EnsembleOrchestratorSeedMode::kBatched, raw_seed,
            /*include_drop_seed=*/fam_merged_maps[p].count("drop_seed") == 0, /*strip_num_iterations=*/true);
        mi.row_policy = (fam.row_policy == RowMultPolicy::kAll) ? RowMultPolicy::kFoldMask : fam.row_policy;
        mi.fold_id = f;
        mi.row_param = fam.row_param;
        mi.row_stochastic = fam.row_stochastic;
        mi.member_seed = ResolveOrchestratorMemberSeed(fam_ov_maps[p], raw_seed);
        mi.max_iterations = r_sp;
        if (any_masks) {
          mi.allowed_features = fam.allowed_features.empty() ? ones_mask : fam.allowed_features;
        }
        mi.oof_group = static_cast<int>(pos);
        mi.apply_base_row_mult = use_tomek;
        mi.early_stopping_rounds = eff_es;
        mi.valid_metric_kind = (fam.valid_metric_kind >= 0) ? fam.valid_metric_kind : fam_default_vmks[p];
        fill_lpt_meta(static_cast<int>(pos), &mi);
        members_f.push_back(std::move(mi));
      }
      const auto t_f = std::chrono::steady_clock::now();
      BatchedWaveOutput wave = RunSingleBatchedWave(
          nested_fold_datasets[static_cast<size_t>(f)], base_params_str, members_f, fids_r,
          any_tomek_f ? tomek_keep_r : nullptr, any_tomek_f ? tomek_exempt_r : nullptr,
          max_rounds_f, /*early_stopping_rounds=*/0, /*early_stopping_mode=*/(any_es_f ? 2 : 0),
          base_vmk, /*num_oof_groups=*/n_grp, effective_is_cuda, effective_is_metal, /*apply_lpt_pack=*/true, rem_f);
      total_wall_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_f).count();
      if (wave.time_limit_reached) {
        out.time_limit_reached = true;
      }
      peak_vram_acc = std::max(peak_vram_acc, wave.peak_vram_mb);
      for (int exec_idx = 0; exec_idx < n_grp; ++exec_idx) {
        const size_t pos = static_cast<size_t>(exec_order[static_cast<size_t>(exec_idx)]);
        out.family_stats[pos].trees_trained += wave.trees_trained[static_cast<size_t>(exec_idx)];
        out.family_models[pos].push_back(std::move(wave.models[static_cast<size_t>(exec_idx)]));
        out.family_best_iterations[pos].push_back(wave.best_iterations[static_cast<size_t>(exec_idx)]);
        out.family_member_trees_trained[pos].push_back(static_cast<int>(wave.trees_trained[static_cast<size_t>(exec_idx)]));
        copy_group_oof_row_subset(wave.oof_predictions, pos, pos, f);
      }
    }
    out.batch_wall_s = total_wall_s;
    for (int pos = 0; pos < n_grp; ++pos) {
      const size_t p = static_cast<size_t>(pos);
      int64_t n_eff = 0;
      const auto& fms = out.family_models[p];
      const auto& fbs = out.family_best_iterations[p];
      for (size_t idx = 0; idx < fms.size(); ++idx) {
        n_eff += ComputeEffectiveTrees(fms[idx].get(), fbs[idx], num_class);
      }
      auto& st = out.family_stats[p];
      st.train_s = total_wall_s / static_cast<double>(std::max(1, n_grp));
      st.effective_trees = n_eff;
      st.peak_vram_mb = peak_vram_acc;
    }
    return out;
  }

  // Non-nested by_family (or n_grp == 1)
  if (use_by_family) {
    for (int pos = 0; pos < n_grp; ++pos) {
      double rem_fam = 0.0;
      if (has_tl) {
        rem_fam = std::chrono::duration<double>(rep_deadline - DeadlineNow()).count();
        if (rem_fam <= 0.0) {
          out.time_limit_reached = true;
          break;
        }
      }
      const size_t p = static_cast<size_t>(pos);
      const auto& fam = families[p];
      const auto t_f0 = std::chrono::steady_clock::now();
      const std::string fam_base_str = SerializeParamMap(fam_merged_maps[p]);
      const int fam_default_vmk = fam_default_vmks[p];
      const int vmk = (fam.valid_metric_kind >= 0) ? fam.valid_metric_kind : fam_default_vmk;
      const int rounds = (fam.num_iterations > 0) ? fam.num_iterations : cfg.default_num_iterations;
      int es = (fam.early_stopping_rounds >= 0) ? fam.early_stopping_rounds : cfg.default_early_stopping_rounds;
      const bool rf_or_dart = IsRFOrDart(fam_boost_kinds[p]);
      if (rf_or_dart) {
        es = 0;
      } else if (es == 0 && fam_param_es[p] > 0) {
        // Match Ensemble.fit(): resolve early_stopping_round from family parameters when explicit patience is 0.
        es = fam_param_es[p];
      }
      const bool use_tomek = (fam.apply_base_row_mult && tomek_keep_r != nullptr);
      std::vector<BatchedMemberInput> members_fam;
      members_fam.reserve(static_cast<size_t>(nfold));
      for (int f = 0; f < nfold; ++f) {
        const int64_t raw_seed = ComputeMemberSeed(cfg, rep_idx, fam.spec_index, f);
        BatchedMemberInput mi;
        // The member seeds of the packed wave below, so that a family trains the same models alone and next to others.
        // A user's own drop_seed stays: the override would replace it.
        mi.param_override = BuildMemberOverrideString(
            FamilySamplingSeeds(fam_ov_maps[p]), EnsembleOrchestratorSeedMode::kBatched, raw_seed,
            /*include_drop_seed=*/fam_merged_maps[p].count("drop_seed") == 0, /*strip_num_iterations=*/true);
        mi.row_policy = (fam.row_policy == RowMultPolicy::kAll) ? RowMultPolicy::kFoldMask : fam.row_policy;
        mi.fold_id = f;
        mi.row_param = fam.row_param;
        mi.row_stochastic = fam.row_stochastic;
        mi.member_seed = ResolveOrchestratorMemberSeed(fam_ov_maps[p], raw_seed);
        mi.max_iterations = -1;
        mi.allowed_features = fam.allowed_features;
        mi.oof_group = 0;
        mi.apply_base_row_mult = use_tomek;
        mi.early_stopping_rounds = -1;
        mi.valid_metric_kind = vmk;
        members_fam.push_back(std::move(mi));
      }
      BatchedWaveOutput wave = RunSingleBatchedWave(
          train_data, fam_base_str, members_fam, fids_r,
          use_tomek ? tomek_keep_r : nullptr, use_tomek ? tomek_exempt_r : nullptr,
          rounds, es, /*early_stopping_mode=*/(es > 0 ? 2 : 0),
          fam_default_vmk, /*num_oof_groups=*/1, effective_is_cuda, effective_is_metal, /*apply_lpt_pack=*/false, rem_fam);
      if (wave.time_limit_reached) {
        out.time_limit_reached = true;
      }
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_f0).count();
      copy_group_oof_row_subset(wave.oof_predictions, 0, p, /*filter_fold=*/-1);
      out.family_models[p] = std::move(wave.models);
      out.family_best_iterations[p] = std::move(wave.best_iterations);
      out.family_member_trees_trained[p].reserve(wave.trees_trained.size());
      for (const int64_t tc : wave.trees_trained) {
        out.family_member_trees_trained[p].push_back(static_cast<int>(tc));
      }
      int64_t n_eff = 0;
      const auto& fms = out.family_models[p];
      const auto& fbs = out.family_best_iterations[p];
      for (size_t idx = 0; idx < fms.size(); ++idx) {
        n_eff += ComputeEffectiveTrees(fms[idx].get(), fbs[idx], num_class);
      }
      auto& st = out.family_stats[p];
      st.train_s = dt;
      st.trees_trained = (wave.total_trees_trained > 0) ? wave.total_trees_trained : n_eff;
      st.effective_trees = n_eff;
      st.peak_vram_mb = wave.peak_vram_mb;
    }
    return out;
  }

  // Non-nested all_at_once: pack every family x nfold into ONE native wave.
  const std::vector<int32_t> exec_order = ComputeExecOrder(families, has_tl);
  std::vector<BatchedMemberInput> members_all;
  members_all.reserve(M * static_cast<size_t>(nfold));
  int max_rounds = 1;
  bool any_tomek = false;
  bool any_es = false;
  bool any_masks = false;
  for (int32_t pos : exec_order) {
    if (!families[static_cast<size_t>(pos)].allowed_features.empty()) {
      any_masks = true;
      break;
    }
  }
  std::vector<uint8_t> ones_mask(any_masks ? static_cast<size_t>(num_total_features) : 0, 1u);

  for (int32_t pos : exec_order) {
    const size_t p = static_cast<size_t>(pos);
    const auto& fam = families[p];
    const int r_sp = (fam.num_iterations > 0) ? fam.num_iterations : cfg.default_num_iterations;
    int eff_es = (fam.early_stopping_rounds >= 0) ? fam.early_stopping_rounds : cfg.default_early_stopping_rounds;
    if (IsRFOrDart(fam_boost_kinds[p])) {
      eff_es = 0;
    }
    if (eff_es > 0) any_es = true;
    const bool use_tomek = (fam.apply_base_row_mult && tomek_keep_r != nullptr);
    if (use_tomek) any_tomek = true;
    max_rounds = std::max(max_rounds, r_sp);
    for (int f = 0; f < nfold; ++f) {
      const int64_t raw_seed = ComputeMemberSeed(cfg, rep_idx, fam.spec_index, f);
      BatchedMemberInput mi;
      mi.param_override = BuildMemberOverrideString(
          fam_ov_maps[p], EnsembleOrchestratorSeedMode::kBatched, raw_seed,
          /*include_drop_seed=*/fam_merged_maps[p].count("drop_seed") == 0, /*strip_num_iterations=*/true);
      mi.row_policy = (fam.row_policy == RowMultPolicy::kAll) ? RowMultPolicy::kFoldMask : fam.row_policy;
      mi.fold_id = f;
      mi.row_param = fam.row_param;
      mi.row_stochastic = fam.row_stochastic;
      mi.member_seed = ResolveOrchestratorMemberSeed(fam_ov_maps[p], raw_seed);
      mi.max_iterations = r_sp;
      if (any_masks) {
        mi.allowed_features = fam.allowed_features.empty() ? ones_mask : fam.allowed_features;
      }
      mi.oof_group = static_cast<int>(pos);
      mi.apply_base_row_mult = use_tomek;
      mi.early_stopping_rounds = eff_es;
      mi.valid_metric_kind = (fam.valid_metric_kind >= 0) ? fam.valid_metric_kind : fam_default_vmks[p];
      fill_lpt_meta(static_cast<int>(pos), &mi);
      members_all.push_back(std::move(mi));
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  BatchedWaveOutput wave = RunSingleBatchedWave(
      train_data, base_params_str, members_all, fids_r,
      any_tomek ? tomek_keep_r : nullptr, any_tomek ? tomek_exempt_r : nullptr,
      max_rounds, /*early_stopping_rounds=*/0, /*early_stopping_mode=*/(any_es ? 2 : 0),
      base_vmk, /*num_oof_groups=*/n_grp, effective_is_cuda, effective_is_metal, /*apply_lpt_pack=*/true, rep_time_limit_sec);
  const double dt_train = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  out.batch_wall_s = dt_train;
  out.time_limit_reached = wave.time_limit_reached;

  for (int exec_idx = 0; exec_idx < n_grp; ++exec_idx) {
    const size_t pos = static_cast<size_t>(exec_order[static_cast<size_t>(exec_idx)]);
    out.family_models[pos].reserve(static_cast<size_t>(nfold));
    out.family_best_iterations[pos].reserve(static_cast<size_t>(nfold));
    out.family_member_trees_trained[pos].reserve(static_cast<size_t>(nfold));
    int64_t n_all = 0;
    int64_t n_eff = 0;
    for (int f = 0; f < nfold; ++f) {
      const size_t m_idx = static_cast<size_t>(exec_idx) * static_cast<size_t>(nfold) + static_cast<size_t>(f);
      auto& mod = wave.models[m_idx];
      const int bi = wave.best_iterations[m_idx];
      n_all += wave.trees_trained[m_idx];
      n_eff += ComputeEffectiveTrees(mod.get(), bi, num_class);
      out.family_models[pos].push_back(std::move(mod));
      out.family_best_iterations[pos].push_back(bi);
      out.family_member_trees_trained[pos].push_back(static_cast<int>(wave.trees_trained[m_idx]));
    }
    copy_group_oof_row_subset(wave.oof_predictions, pos, pos, /*filter_fold=*/-1);
    auto& st = out.family_stats[pos];
    st.train_s = dt_train / static_cast<double>(std::max(1, n_grp));
    st.trees_trained = n_all;
    st.effective_trees = n_eff;
    st.peak_vram_mb = wave.peak_vram_mb;
  }
  return out;
}

SingleRepeatOutput RunSingleRepeatFoldMembers(
    const Dataset* train_data,
    const std::vector<const Dataset*>& nested_fold_datasets,
    bool use_nested,
    const std::string& effective_base_params,
    const std::vector<GroupFamilySpec>& families,
    const std::vector<ParamMap>& fam_ov_maps,
    const uint8_t* fids_r,
    int64_t num_data,
    int rep_idx,
    const GroupTrainConfig& cfg,
    double rep_time_limit_sec) {
  const int n_grp = static_cast<int>(families.size());
  const int nfold = cfg.nfold;
  const int num_class = std::max(1, cfg.num_class);
  const int num_total_features = train_data->num_total_features();
  const bool has_tl = (rep_time_limit_sec > 0.0);
  const auto t_rep_start = DeadlineNow();
  const auto rep_deadline =
      t_rep_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(std::min(rep_time_limit_sec, 1e9)));
  const double kNaN = std::numeric_limits<double>::quiet_NaN();

  const size_t oof_elems = CheckedEnsembleOOFElements(
      static_cast<data_size_t>(num_data), n_grp, num_class, "FLC_EnsembleTrainGroup");
  SingleRepeatOutput out;
  out.family_models.resize(static_cast<size_t>(n_grp));
  out.family_best_iterations.resize(static_cast<size_t>(n_grp));
  out.family_member_trees_trained.resize(static_cast<size_t>(n_grp));
  out.oof_predictions.assign(oof_elems, kNaN);
  out.family_stats.resize(static_cast<size_t>(n_grp));

  const bool do_interleave = (has_tl && cfg.seed_mode == EnsembleOrchestratorSeedMode::kMulticlass);
  const std::vector<int32_t> exec_order = ComputeExecOrder(families, do_interleave);

  bool any_masks = false;
  for (int p = 0; p < n_grp; ++p) {
    if (!families[static_cast<size_t>(p)].allowed_features.empty()) {
      any_masks = true;
      break;
    }
  }
  std::vector<uint8_t> ones_mask(any_masks ? static_cast<size_t>(num_total_features) : 0, 1u);

  if (use_nested) {
    double total_wall_s = 0.0;
    for (int f = 0; f < nfold; ++f) {
      double rem_f = 0.0;
      if (has_tl) {
        const double rem_left = std::chrono::duration<double>(rep_deadline - DeadlineNow()).count();
        if (rem_left <= 0.0) {
          out.time_limit_reached = true;
          break;
        }
        rem_f = rem_left / static_cast<double>(std::max(1, nfold - f));
      }
      std::vector<FoldMemberSpec> specs_f;
      specs_f.reserve(static_cast<size_t>(n_grp));
      int max_rounds_f = 1;
      for (int32_t pos : exec_order) {
        const auto& fam = families[static_cast<size_t>(pos)];
        const int r_sp = (fam.num_iterations > 0) ? fam.num_iterations : cfg.default_num_iterations;
        const int es_sp =
            (fam.early_stopping_rounds >= 0) ? fam.early_stopping_rounds : cfg.default_early_stopping_rounds;
        max_rounds_f = std::max(max_rounds_f, r_sp);
        const int64_t raw_seed = ComputeMemberSeed(cfg, rep_idx, fam.spec_index, f);
        FoldMemberSpec sp;
        sp.param_override = BuildMemberOverrideString(
            fam_ov_maps[static_cast<size_t>(pos)], cfg.seed_mode, raw_seed,
            /*include_drop_seed=*/false, /*strip_num_iterations=*/false);
        sp.fold_id = f;
        sp.max_iterations = r_sp;
        sp.early_stopping_rounds = es_sp;
        sp.oof_group = static_cast<int>(pos);
        sp.row_policy = fam.row_policy;
        sp.row_param = fam.row_param;
        sp.member_seed = ResolveOrchestratorMemberSeed(fam_ov_maps[static_cast<size_t>(pos)], raw_seed);
        sp.has_member_seed = true;
        if (any_masks) {
          sp.allowed_features = fam.allowed_features.empty() ? ones_mask : fam.allowed_features;
        }
        specs_f.push_back(std::move(sp));
      }
      const auto t_f = std::chrono::steady_clock::now();
      FoldMemberTrainResult res_f = TrainEnsembleFoldMembers(
          nested_fold_datasets[static_cast<size_t>(f)], effective_base_params, specs_f, fids_r,
          max_rounds_f, cfg.default_early_stopping_rounds, /*return_oof=*/true, n_grp,
          /*nested_ctr=*/nullptr, rem_f, cfg.fold_row_options);
      total_wall_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_f).count();
      if (res_f.time_limit_reached) {
        out.time_limit_reached = true;
      }
      const size_t M = static_cast<size_t>(n_grp);
      const size_t C = static_cast<size_t>(num_class);
      const bool has_res_oof = res_f.oof_predictions.size() >= oof_elems;
      for (int exec_i = 0; exec_i < n_grp; ++exec_i) {
        const size_t pos = static_cast<size_t>(exec_order[static_cast<size_t>(exec_i)]);
        out.family_stats[pos].trees_trained += res_f.member_trees_trained[static_cast<size_t>(exec_i)];
        out.family_models[pos].push_back(std::move(res_f.models[static_cast<size_t>(exec_i)]));
        out.family_best_iterations[pos].push_back(res_f.best_iterations[static_cast<size_t>(exec_i)]);
        out.family_member_trees_trained[pos].push_back(static_cast<int>(res_f.member_trees_trained[static_cast<size_t>(exec_i)]));
        if (has_res_oof) {
          for (int64_t i = 0; i < num_data; ++i) {
            if (static_cast<int>(fids_r[i]) == f) {
              const size_t off = (static_cast<size_t>(i) * M + pos) * C;
              std::memcpy(out.oof_predictions.data() + off, res_f.oof_predictions.data() + off, C * sizeof(double));
            }
          }
        }
      }
    }
    out.batch_wall_s = total_wall_s;
    for (int pos = 0; pos < n_grp; ++pos) {
      int64_t n_eff = 0;
      const auto& fms = out.family_models[static_cast<size_t>(pos)];
      const auto& fbs = out.family_best_iterations[static_cast<size_t>(pos)];
      for (size_t idx = 0; idx < fms.size(); ++idx) {
        n_eff += ComputeEffectiveTrees(fms[idx].get(), fbs[idx], num_class);
      }
      auto& st = out.family_stats[static_cast<size_t>(pos)];
      st.train_s = total_wall_s / static_cast<double>(std::max(1, n_grp));
      st.effective_trees = n_eff;
      st.peak_vram_mb = 0.0;
    }
    return out;
  }

  // Non-nested: submit all (exec_order x nfold) members to TrainEnsembleFoldMembers in one call.
  std::vector<FoldMemberSpec> specs;
  specs.reserve(static_cast<size_t>(n_grp) * static_cast<size_t>(nfold));
  int max_rounds = 1;
  for (int32_t pos : exec_order) {
    const auto& fam = families[static_cast<size_t>(pos)];
    const int r_sp = (fam.num_iterations > 0) ? fam.num_iterations : cfg.default_num_iterations;
    const int es_sp =
        (fam.early_stopping_rounds >= 0) ? fam.early_stopping_rounds : cfg.default_early_stopping_rounds;
    max_rounds = std::max(max_rounds, r_sp);
    for (int f = 0; f < nfold; ++f) {
      const int64_t raw_seed = ComputeMemberSeed(cfg, rep_idx, fam.spec_index, f);
      FoldMemberSpec sp;
      sp.param_override = BuildMemberOverrideString(
          fam_ov_maps[static_cast<size_t>(pos)], cfg.seed_mode, raw_seed,
          /*include_drop_seed=*/false, /*strip_num_iterations=*/false);
      sp.fold_id = f;
      sp.max_iterations = r_sp;
      sp.early_stopping_rounds = es_sp;
      sp.oof_group = static_cast<int>(pos);
      sp.row_policy = fam.row_policy;
      sp.row_param = fam.row_param;
      sp.member_seed = ResolveOrchestratorMemberSeed(fam_ov_maps[static_cast<size_t>(pos)], raw_seed);
      sp.has_member_seed = true;
      if (any_masks) {
        sp.allowed_features = fam.allowed_features.empty() ? ones_mask : fam.allowed_features;
      }
      specs.push_back(std::move(sp));
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  FoldMemberTrainResult res = TrainEnsembleFoldMembers(
      train_data, effective_base_params, specs, fids_r, max_rounds, cfg.default_early_stopping_rounds,
      /*return_oof=*/true, n_grp, /*nested_ctr=*/nullptr, rep_time_limit_sec, cfg.fold_row_options);
  const double dt_train = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  out.batch_wall_s = dt_train;
  out.time_limit_reached = res.time_limit_reached;
  if (res.oof_predictions.size() >= oof_elems) {
    out.oof_predictions = std::move(res.oof_predictions);
  }

  size_t k_off = 0;
  for (int32_t pos_i : exec_order) {
    const size_t pos = static_cast<size_t>(pos_i);
    out.family_models[pos].reserve(static_cast<size_t>(nfold));
    out.family_best_iterations[pos].reserve(static_cast<size_t>(nfold));
    out.family_member_trees_trained[pos].reserve(static_cast<size_t>(nfold));
    int64_t n_all = 0;
    int64_t n_eff = 0;
    for (int f = 0; f < nfold; ++f) {
      auto& mod = res.models[k_off];
      const int bi = res.best_iterations[k_off];
      const int64_t mt = res.member_trees_trained[k_off];
      n_all += mt;
      ++k_off;
      n_eff += ComputeEffectiveTrees(mod.get(), bi, num_class);
      out.family_models[pos].push_back(std::move(mod));
      out.family_best_iterations[pos].push_back(bi);
      out.family_member_trees_trained[pos].push_back(static_cast<int>(mt));
    }
    auto& st = out.family_stats[pos];
    st.train_s = dt_train / static_cast<double>(std::max(1, n_grp));
    st.trees_trained = n_all;
    st.effective_trees = n_eff;
    st.peak_vram_mb = 0.0;
  }
  return out;
}

}  // namespace

namespace {

/*! \brief Whether every row with a positive weight has the same label. */
bool HasConstantWeightedLabel(const Metadata& meta, int64_t num_data) {
  const label_t* label = meta.label();
  const label_t* weights = meta.weights();
  int64_t first = -1;
  for (int64_t i = 0; i < num_data; ++i) {
    if (weights != nullptr && !(weights[i] > 0.0f)) continue;
    if (first < 0) {
      first = i;
    } else if (label[i] != label[first]) {
      return false;
    }
  }
  return true;
}

}  // namespace

GroupTrainResult TrainEnsembleGroup(
    const Dataset* train_data,
    const std::vector<const Dataset*>& nested_fold_datasets,
    const std::vector<uint8_t>& repeat_use_nested,
    const std::vector<GroupFamilySpec>& families,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    const uint8_t* tomek_keep,
    const uint8_t* tomek_exempt,
    int num_tomek_masks,
    const float* tomek_x,
    int32_t tomek_num_features,
    int tomek_device_type,
    const double* y_log,
    const GroupTrainConfig& cfg) {
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(repeated_fold_ids);
  const int n_grp = static_cast<int>(families.size());
  if (n_grp <= 0) {
    Log::Fatal("FLC_EnsembleTrainGroup: num_families must be > 0, got %d", n_grp);
  }
  if (num_data <= 0 || num_data != static_cast<int64_t>(train_data->num_data())) {
    Log::Fatal("FLC_EnsembleTrainGroup: num_data (%" PRId64 ") != train_data num_data (%d)",
               num_data, train_data->num_data());
  }
  if (cfg.nfold < 2 || cfg.nfold > 256) {
    Log::Fatal("FLC_EnsembleTrainGroup: nfold (%d) must be in [2, 256]", cfg.nfold);
  }
  if (cfg.n_repeats < 1) {
    Log::Fatal("FLC_EnsembleTrainGroup: n_repeats (%d) must be >= 1", cfg.n_repeats);
  }
  if (cfg.batch_mode != 0 && cfg.batch_mode != 1) {
    Log::Fatal("FLC_EnsembleTrainGroup: invalid batch_mode (%d), expected 0 (all_at_once) or 1 (by_family)",
               cfg.batch_mode);
  }
  if (cfg.num_class < 1) {
    Log::Fatal("FLC_EnsembleTrainGroup: num_class (%d) must be >= 1", cfg.num_class);
  }
  if (cfg.default_num_iterations <= 0) {
    Log::Fatal("FLC_EnsembleTrainGroup: default_num_iterations (%d) must be > 0", cfg.default_num_iterations);
  }
  if (cfg.default_early_stopping_rounds < 0) {
    Log::Fatal("FLC_EnsembleTrainGroup: default_early_stopping_rounds (%d) must be >= 0",
               cfg.default_early_stopping_rounds);
  }
  if (!std::isfinite(cfg.time_limit_sec) || cfg.time_limit_sec < 0.0) {
    Log::Fatal("FLC_EnsembleTrainGroup: time_limit_sec (%g) must be finite and >= 0", cfg.time_limit_sec);
  }
  if (!std::isfinite(cfg.min_repeat_remaining_sec) || cfg.min_repeat_remaining_sec < 0.0) {
    Log::Fatal("FLC_EnsembleTrainGroup: min_repeat_remaining_sec (%g) must be finite and >= 0",
               cfg.min_repeat_remaining_sec);
  }
  if (cfg.apply_duan_smearing) {
    if (cfg.num_class != 1) {
      Log::Fatal("FLC_EnsembleTrainGroup: apply_duan_smearing requires num_class == 1, got %d", cfg.num_class);
    }
    if (y_log == nullptr) {
      Log::Fatal("FLC_EnsembleTrainGroup: apply_duan_smearing requires non-null y_log");
    }
  }
  const bool calibrate_target = (cfg.calibration_target != nullptr);
  if (calibrate_target && (cfg.apply_duan_smearing || cfg.num_class != 1)) {
    Log::Fatal("FLC_EnsembleTrainGroupEx: a target transform needs num_class == 1 and no Duan smearing");
  }
  // Models of a constant target differ only by rounding, which must not be scaled up by a fitted slope.
  const bool constant_target = calibrate_target && HasConstantWeightedLabel(train_data->metadata(), num_data);
  if (!nested_fold_datasets.empty()) {
    if (static_cast<int>(nested_fold_datasets.size()) != cfg.nfold) {
      Log::Fatal("FLC_EnsembleTrainGroup: num_nested_fold_datasets (%zu) != nfold (%d)",
                 nested_fold_datasets.size(), cfg.nfold);
    }
    for (int f = 0; f < cfg.nfold; ++f) {
      const Dataset* nds = nested_fold_datasets[static_cast<size_t>(f)];
      CHECK_NOTNULL(nds);
      if (nds->num_data() != train_data->num_data() ||
          nds->num_total_features() != train_data->num_total_features()) {
        Log::Fatal("FLC_EnsembleTrainGroup: nested_fold_datasets[%d] shape (%d, %d) != train_data (%d, %d)",
                   f, nds->num_data(), nds->num_total_features(),
                   train_data->num_data(), train_data->num_total_features());
      }
    }
    if (!repeat_use_nested.empty() && static_cast<int>(repeat_use_nested.size()) != cfg.n_repeats) {
      Log::Fatal("FLC_EnsembleTrainGroup: repeat_use_nested length (%zu) != n_repeats (%d)",
                 repeat_use_nested.size(), cfg.n_repeats);
    }
  }
  if (tomek_keep == nullptr) {
    if (num_tomek_masks != 0) {
      Log::Fatal("FLC_EnsembleTrainGroup: tomek_keep is null but num_tomek_masks=%d", num_tomek_masks);
    }
  } else if (num_tomek_masks != 1 && num_tomek_masks != cfg.n_repeats) {
    Log::Fatal("FLC_EnsembleTrainGroup: num_tomek_masks (%d) must be 1 or n_repeats (%d) when tomek_keep != null",
               num_tomek_masks, cfg.n_repeats);
  }
  if (tomek_x != nullptr) {
    if (tomek_num_features <= 0) {
      Log::Fatal("FLC_EnsembleTrainGroup: tomek_x != null requires tomek_num_features > 0, got %d",
                 tomek_num_features);
    }
    if (tomek_device_type < 0 || tomek_device_type > 2) {
      Log::Fatal("FLC_EnsembleTrainGroup: invalid tomek_device_type %d (expected 0=auto, 1=cpu, 2=cuda)",
                 tomek_device_type);
    }
    if (train_data->metadata().label() == nullptr) {
      Log::Fatal("FLC_EnsembleTrainGroup: lazy Tomek computation requires Dataset labels");
    }
  }
  if (cfg.nfold == 256 && (tomek_exempt != nullptr || tomek_x != nullptr)) {
    Log::Fatal("FLC_EnsembleTrainGroup: CV-clean Tomek exemption supports nfold <= 255 (255 is the sentinel)");
  }

  const int num_total_features = train_data->num_total_features();
  bool any_family_wants_tomek = false;
  for (int p = 0; p < n_grp; ++p) {
    const auto& fam = families[static_cast<size_t>(p)];
    if (!std::isfinite(fam.row_param)) {
      Log::Fatal("FLC_EnsembleTrainGroup: family %d row_param must be finite, got %g", p, fam.row_param);
    }
    if (!fam.allowed_features.empty() && static_cast<int>(fam.allowed_features.size()) != num_total_features) {
      Log::Fatal("FLC_EnsembleTrainGroup: family %d allowed_features length (%zu) != num_total_features (%d)",
                 p, fam.allowed_features.size(), num_total_features);
    }
    if (fam.apply_base_row_mult) {
      any_family_wants_tomek = true;
    }
  }

  ValidateFoldIds(repeated_fold_ids, cfg.n_repeats, num_data, cfg.nfold);

  // CUDA is only requested explicitly here ("auto" is resolved by the caller), so never fall back to the CPU.
  const bool effective_is_cuda = cfg.is_cuda;
  if (effective_is_cuda && !HasUsableCUDADevice()) {
#ifdef USE_CUDA
    Log::Fatal("CUDA was requested for ensemble training, but no usable CUDA device is available.");
#else
    // the same error as training a single booster with device_type=cuda
    Log::Fatal("CUDA Tree Learner was not enabled in this build.\n"
               "Please recompile with CMake option -DUSE_CUDA=1 (NVIDIA GPUs)");
#endif  // USE_CUDA
  }

  const ParamMap base_map = ParseCanonicalParamMap(cfg.base_parameters);
  ParamMap effective_base_map = base_map;
  auto it_dev = base_map.find("device_type");
  const bool effective_is_metal =
      (!effective_is_cuda && it_dev != base_map.end() && ToLowerCopy(it_dev->second) == "metal");
  if (!effective_is_cuda) {
    effective_base_map["device_type"] = effective_is_metal ? "metal" : "cpu";
  } else if (effective_base_map.find("device_type") == effective_base_map.end()) {
    effective_base_map["device_type"] = "cuda";
  }
  const std::string effective_base_str = SerializeParamMap(effective_base_map);

  Config base_cfg;
  base_cfg.Set(effective_base_map);
  const std::string base_obj = ToLowerCopy(base_cfg.objective);
  const bool any_tomek_family = std::any_of(families.begin(), families.end(),
                                            [](const auto& family) { return family.apply_base_row_mult; });
  if (IsSoftLabelObjectiveStr(base_obj) && (tomek_x != nullptr || (tomek_keep != nullptr && any_tomek_family))) {
    Log::Fatal("FLC_EnsembleTrainGroup: Tomek links need hard 0/1 labels, not objective=%s", base_obj.c_str());
  }
  const int expected_num_class =
      (cfg.use_fold_members || IsMulticlassObjectiveStr(base_obj)) ? std::max(1, base_cfg.num_class) : 1;
  if (cfg.num_class != expected_num_class) {
    Log::Fatal("FLC_EnsembleTrainGroup: num_class (%d) != base_parameters num_class (%d) for objective '%s'",
               cfg.num_class, expected_num_class, base_obj.c_str());
  }

  std::vector<ParamMap> fam_ov_maps(static_cast<size_t>(n_grp));
  std::vector<std::string> fam_boost_kinds(static_cast<size_t>(n_grp));
  for (int p = 0; p < n_grp; ++p) {
    fam_ov_maps[static_cast<size_t>(p)] = ParseCanonicalParamMap(families[static_cast<size_t>(p)].param_override);
    fam_boost_kinds[static_cast<size_t>(p)] = ResolveBoostingKind(base_map, fam_ov_maps[static_cast<size_t>(p)]);
  }
  if (!cfg.use_fold_members) {
    ValidateBatchedFamilyOverrides(base_map, base_cfg, fam_ov_maps);
  }

  const size_t oof_elems = CheckedEnsembleOOFElements(
      static_cast<data_size_t>(num_data), n_grp, cfg.num_class, "FLC_EnsembleTrainGroup");
  const size_t M = static_cast<size_t>(n_grp);
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double inv_n_repeats = 1.0 / static_cast<double>(cfg.n_repeats);

  GroupTrainResult result;
  result.family_models.resize(M);
  result.family_best_iterations.resize(M);
  result.family_member_trees_trained.resize(M);
  result.family_stats.resize(M);
  result.duan_params.resize(M);
  result.target_calibrations.resize(M);
  result.oof_predictions.assign(oof_elems, 0.0);

  const bool has_group_deadline = (cfg.time_limit_sec > 0.0);
  const auto t_grp_start = DeadlineNow();
  const auto grp_deadline =
      t_grp_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(std::min(cfg.time_limit_sec, 1e9)));

  std::vector<double> col_z_buf;
  std::vector<double> col_inv_buf;
  // Both map each family's OOF column back to original target units, one repeat at a time.
  const bool invert_oof = cfg.apply_duan_smearing || calibrate_target;
  std::vector<int> valid_reps(M, 0);
  if (invert_oof) {
    col_z_buf.resize(static_cast<size_t>(num_data));
    col_inv_buf.resize(static_cast<size_t>(num_data));
  }

  std::vector<uint8_t> lazy_tomek_keep;
  std::vector<uint8_t> lazy_tomek_exempt;
  std::vector<uint8_t> cached_rep0_keep;
  std::vector<uint8_t> cached_rep0_exempt;
  const uint8_t* fids_0 = repeated_fold_ids;
  const int eff_tomek_dev = (tomek_device_type == 2 && !effective_is_cuda) ? 1 : tomek_device_type;

  for (int rep_idx = 0; rep_idx < cfg.n_repeats; ++rep_idx) {
    if (has_group_deadline) {
      const double rem = std::chrono::duration<double>(grp_deadline - DeadlineNow()).count();
      if (rep_idx > 0 && rem < cfg.min_repeat_remaining_sec) {
        result.time_limit_reached = true;
        break;
      }
    }

    const uint8_t* fids_r = repeated_fold_ids + static_cast<size_t>(rep_idx) * static_cast<size_t>(num_data);
    const bool use_nested_r = !nested_fold_datasets.empty() &&
                              (repeat_use_nested.empty() || repeat_use_nested[static_cast<size_t>(rep_idx)] != 0u);
    const bool same_fids_as_rep0 =
        (rep_idx == 0) || (std::memcmp(fids_r, fids_0, static_cast<size_t>(num_data)) == 0);

    // Resolve Tomek masks lazily (only after the repeat deadline check passed).
    const uint8_t* tomek_keep_r = nullptr;
    const uint8_t* tomek_exempt_r = nullptr;
    if (!cfg.use_fold_members && any_family_wants_tomek) {
      if (tomek_keep != nullptr && num_tomek_masks == cfg.n_repeats) {
        tomek_keep_r = tomek_keep + static_cast<size_t>(rep_idx) * static_cast<size_t>(num_data);
        if (tomek_exempt != nullptr) {
          tomek_exempt_r = tomek_exempt + static_cast<size_t>(rep_idx) * static_cast<size_t>(num_data);
        }
      } else if (tomek_keep != nullptr && num_tomek_masks == 1 && (same_fids_as_rep0 || tomek_x == nullptr)) {
        tomek_keep_r = tomek_keep;
        tomek_exempt_r = tomek_exempt;
      } else if (tomek_x != nullptr) {
        if (same_fids_as_rep0 && !cached_rep0_keep.empty()) {
          tomek_keep_r = cached_rep0_keep.data();
          tomek_exempt_r = cached_rep0_exempt.data();
        } else {
          lazy_tomek_keep.resize(static_cast<size_t>(num_data));
          lazy_tomek_exempt.resize(static_cast<size_t>(num_data));
          int32_t num_links = 0;
          double elapsed_ms = 0.0;
          FindTomekLinks(tomek_x, train_data->metadata().label(), static_cast<int32_t>(num_data),
                         tomek_num_features, /*standardize=*/1, /*remove_mode=*/0, eff_tomek_dev,
                         lazy_tomek_keep.data(), &num_links, &elapsed_ms, fids_r, lazy_tomek_exempt.data());
          if (rep_idx == 0) {
            cached_rep0_keep = lazy_tomek_keep;
            cached_rep0_exempt = lazy_tomek_exempt;
            tomek_keep_r = cached_rep0_keep.data();
            tomek_exempt_r = cached_rep0_exempt.data();
          } else {
            tomek_keep_r = lazy_tomek_keep.data();
            tomek_exempt_r = lazy_tomek_exempt.data();
          }
        }
      }
    }

    double rep_tl = 0.0;
    if (has_group_deadline) {
      const double rem = std::chrono::duration<double>(grp_deadline - DeadlineNow()).count();
      if (rep_idx > 0 && rem <= 0.0) {
        result.time_limit_reached = true;
        break;
      }
      rep_tl = std::max(1e-3, rem);
    }

    SingleRepeatOutput rep =
        cfg.use_fold_members
            ? RunSingleRepeatFoldMembers(train_data, nested_fold_datasets, use_nested_r, effective_base_str,
                                         families, fam_ov_maps, fids_r, num_data, rep_idx, cfg, rep_tl)
            : RunSingleRepeatBatched(train_data, nested_fold_datasets, use_nested_r, effective_base_str,
                                     effective_base_map, base_cfg, families, fam_ov_maps, fam_boost_kinds,
                                     fids_r, num_data, tomek_keep_r, tomek_exempt_r, rep_idx, cfg,
                                     effective_is_cuda, effective_is_metal, rep_tl);
    if (rep.time_limit_reached) {
      result.time_limit_reached = true;
    }

    // Abort incomplete repeat when rep_idx > 0 (discarding partial boosters cleanly via RAII).
    if (rep_idx > 0) {
      bool all_complete = true;
      for (int pos = 0; pos < n_grp; ++pos) {
        if (!IsFamilyRepeatComplete(rep, pos, cfg.nfold, num_data, n_grp, cfg.num_class)) {
          all_complete = false;
          break;
        }
      }
      if (!all_complete) {
        if (has_group_deadline || rep.time_limit_reached) {
          result.time_limit_reached = true;
        }
        break;
      }
    }

    if (invert_oof) {
      bool any_valid = false;
      for (int pos = 0; pos < n_grp; ++pos) {
        const size_t p = static_cast<size_t>(pos);
        if (!IsFamilyRepeatComplete(rep, pos, cfg.nfold, num_data, n_grp, 1)) {
          for (int64_t i = 0; i < num_data; ++i) {
            result.oof_predictions[static_cast<size_t>(i) * M + p] = kNaN;
          }
          continue;
        }
        for (int64_t i = 0; i < num_data; ++i) {
          col_z_buf[static_cast<size_t>(i)] = rep.oof_predictions[static_cast<size_t>(i) * M + p];
        }
        if (calibrate_target) {
          if (constant_target) {
            std::fill(col_z_buf.begin(), col_z_buf.end(), 0.0);
          }
          const TargetCalibration calib =
              CalibrateTransformedOOF(cfg.calibration_target, col_z_buf.data(), train_data->metadata().weights(),
                                      fids_r, num_data, cfg.nfold, col_inv_buf.data());
          for (auto& model : rep.family_models[p]) {
            auto* gbdt = dynamic_cast<GBDT*>(model.get());
            if (gbdt == nullptr) {
              Log::Fatal("FLC_EnsembleTrainGroupEx: a target transform needs GBDT models");
            }
            gbdt->ApplyAffineToOutput(calib.slope, calib.intercept);
          }
          result.target_calibrations[p].push_back(calib);
        } else {
          DuanSmearingEntry duan;
          ComputeDuanSmearingCV(y_log, col_z_buf.data(), fids_r, num_data, cfg.nfold,
                                &duan.global_smearing, col_inv_buf.data(),
                                &duan.z_min_clamp, &duan.z_max_clamp);
          result.duan_params[p].push_back(duan);
        }
        ++valid_reps[p];
        for (size_t k = 0; k < rep.family_models[p].size(); ++k) {
          result.family_models[p].push_back(std::move(rep.family_models[p][k]));
          result.family_best_iterations[p].push_back(rep.family_best_iterations[p][k]);
          result.family_member_trees_trained[p].push_back(rep.family_member_trees_trained[p][k]);
        }
        for (int64_t i = 0; i < num_data; ++i) {
          result.oof_predictions[static_cast<size_t>(i) * M + p] += col_inv_buf[static_cast<size_t>(i)] * inv_n_repeats;
        }
        auto& dst_st = result.family_stats[p];
        const auto& src_st = rep.family_stats[p];
        dst_st.train_s += src_st.train_s;
        dst_st.trees_trained += src_st.trees_trained;
        dst_st.effective_trees += src_st.effective_trees;
        dst_st.peak_vram_mb = std::max(dst_st.peak_vram_mb, src_st.peak_vram_mb);
        any_valid = true;
      }
      if (any_valid) {
        result.batch_wall_s += rep.batch_wall_s;
        ++result.completed_reps;
      }
    } else {
      bool any_complete = false;
      for (int pos = 0; pos < n_grp; ++pos) {
        if (IsFamilyRepeatComplete(rep, pos, cfg.nfold, num_data, n_grp, cfg.num_class)) {
          any_complete = true;
          break;
        }
      }
      for (int pos = 0; pos < n_grp; ++pos) {
        const size_t p = static_cast<size_t>(pos);
        for (size_t k = 0; k < rep.family_models[p].size(); ++k) {
          result.family_models[p].push_back(std::move(rep.family_models[p][k]));
          result.family_best_iterations[p].push_back(rep.family_best_iterations[p][k]);
          result.family_member_trees_trained[p].push_back(rep.family_member_trees_trained[p][k]);
        }
        auto& dst_st = result.family_stats[p];
        const auto& src_st = rep.family_stats[p];
        dst_st.train_s += src_st.train_s;
        dst_st.trees_trained += src_st.trees_trained;
        dst_st.effective_trees += src_st.effective_trees;
        dst_st.peak_vram_mb = std::max(dst_st.peak_vram_mb, src_st.peak_vram_mb);
      }
      for (size_t idx = 0; idx < oof_elems; ++idx) {
        result.oof_predictions[idx] += rep.oof_predictions[idx] * inv_n_repeats;
      }
      result.batch_wall_s += rep.batch_wall_s;
      if (any_complete) {
        ++result.completed_reps;
      }
    }
  }

  // Rescale OOF exactly when repeats were truncated early (matching Python bit-for-bit).
  if (invert_oof) {
    for (int pos = 0; pos < n_grp; ++pos) {
      const size_t p = static_cast<size_t>(pos);
      const size_t cnt = static_cast<size_t>(valid_reps[p]);
      if (cnt == 0) {
        for (int64_t i = 0; i < num_data; ++i) {
          result.oof_predictions[static_cast<size_t>(i) * M + p] = kNaN;
        }
      } else if (static_cast<int>(cnt) < cfg.n_repeats) {
        const double rescale = static_cast<double>(cfg.n_repeats) / static_cast<double>(cnt);
        for (int64_t i = 0; i < num_data; ++i) {
          result.oof_predictions[static_cast<size_t>(i) * M + p] *= rescale;
        }
      }
    }
  } else if (result.completed_reps == 0) {
    std::fill(result.oof_predictions.begin(), result.oof_predictions.end(), kNaN);
  } else if (result.completed_reps < cfg.n_repeats) {
    const double rescale = static_cast<double>(cfg.n_repeats) / static_cast<double>(result.completed_reps);
    for (size_t idx = 0; idx < oof_elems; ++idx) {
      result.oof_predictions[idx] *= rescale;
    }
  }
  return result;
}

namespace {

/*! \brief Holds transformed labels in a set of Datasets and puts the original labels back. */
class ScopedTransformedLabels {
 public:
  explicit ScopedTransformedLabels(std::vector<Dataset*> datasets) : datasets_(std::move(datasets)) {
    for (const Dataset* ds : datasets_) {
      const Metadata& meta = ds->metadata();
      if (meta.label_size() != static_cast<size_t>(ds->num_data())) {
        Log::Fatal("A target transform needs one label per row, got %zu labels for %d rows",
                   meta.label_size(), ds->num_data());
      }
      if (meta.has_non_finite_label()) {
        Log::Fatal("A target transform needs finite labels");
      }
      if (meta.has_non_finite_weight()) {
        Log::Fatal("A target transform needs finite weights");
      }
      original_.emplace_back(meta.label(), meta.label() + meta.label_size());
    }
  }

  ScopedTransformedLabels(const ScopedTransformedLabels&) = delete;
  ScopedTransformedLabels& operator=(const ScopedTransformedLabels&) = delete;

  ~ScopedTransformedLabels() {
    try {
      Restore();
    } catch (const std::exception& ex) {
      Log::Warning("Could not restore the labels after training on a transformed target: %s", ex.what());
    }
  }

  void Apply(const EnsembleTargetTransform& transform) {
    std::vector<label_t> transformed;
    for (size_t k = 0; k < datasets_.size(); ++k) {
      const std::vector<double> y(original_[k].begin(), original_[k].end());
      transformed.resize(y.size());
      TransformEnsembleTarget(transform, y.data(), static_cast<int64_t>(y.size()), transformed.data());
      double largest_y = 0.0;
      for (const double v : y) largest_y = std::max(largest_y, std::fabs(v));
      const double largest = std::fabs(transform.Apply(largest_y));  // asinh is odd and increasing
      if (transform.kind == EnsembleTargetTransform::Kind::kAsinh && largest_y > 0.0 && largest < 1e-10) {
        // trainers drop values this close to zero, and the fitted slope would scale the loss up
        Log::Fatal("Target transform 'asinh': scale %g is too large for these targets, the largest transformed value is %g",
                   transform.scale, largest);
      }
      changed_ = true;
      datasets_[k]->mutable_metadata()->SetLabel(transformed.data(), datasets_[k]->num_data());
    }
  }

  void Restore() {
    if (!changed_) return;
    for (size_t k = 0; k < datasets_.size(); ++k) {
      datasets_[k]->mutable_metadata()->SetLabel(original_[k].data(), datasets_[k]->num_data());
    }
    changed_ = false;
  }

  const std::vector<label_t>& original() const { return original_.front(); }

 private:
  std::vector<Dataset*> datasets_;
  std::vector<std::vector<label_t>> original_;
  bool changed_ = false;
};

/*!
 * \brief Train families on the clipped target and on the excess, and return one summed model per repeat and fold.
 *
 * Each repeat trains both parts before the next one starts, so a time limit never leaves half a pair.
 */
GroupTrainResult TrainClipExcessGroup(
    ScopedTransformedLabels* labels,
    const EnsembleTargetTransform& transform,
    const Dataset* train_data,
    const std::vector<const Dataset*>& nested,
    const std::vector<uint8_t>& repeat_use_nested,
    const std::vector<GroupFamilySpec>& families,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    const GroupTrainConfig& cfg) {
  if (cfg.num_class != 1) {
    Log::Fatal("FLC_EnsembleTrainGroupEx: a target transform needs num_class == 1");
  }
  CHECK_NOTNULL(repeated_fold_ids);
  // each call below checks one repeat only, and a time limit can skip the later ones
  ValidateFoldIds(repeated_fold_ids, cfg.n_repeats, num_data, cfg.nfold);
  if (const label_t* weights = train_data->metadata().weights()) {
    // the same rules as for calibrated transforms
    for (int rep = 0; rep < cfg.n_repeats; ++rep) {
      const uint8_t* fold_ids = repeated_fold_ids + static_cast<size_t>(rep) * static_cast<size_t>(num_data);
      std::vector<uint8_t> has_weight(256, 0u);
      for (int64_t i = 0; i < num_data; ++i) {
        if (weights[i] < 0.0f) {
          Log::Fatal("Target transform 'clip_excess' needs weights >= 0, got %g at row %" PRId64,
                     static_cast<double>(weights[i]), i);
        }
        if (weights[i] > 0.0f) has_weight[fold_ids[i]] = 1u;
      }
      const auto num_weighted = std::count(has_weight.begin(), has_weight.end(), 1u);
      for (int f = 0; f < cfg.nfold; ++f) {
        if (num_weighted - has_weight[static_cast<size_t>(f)] == 0) {
          Log::Fatal("Target transform 'clip_excess': the rows outside fold %d have zero total weight", f);
        }
      }
    }
  }
  const auto t_start = std::chrono::steady_clock::now();
  auto remaining = [&]() {
    return cfg.time_limit_sec - std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  };
  const bool has_limit = cfg.time_limit_sec > 0.0;
  const size_t M = families.size();
  const size_t n = static_cast<size_t>(num_data);
  const size_t nfold = static_cast<size_t>(cfg.nfold);

  GroupTrainResult result;
  result.family_models.resize(M);
  result.family_best_iterations.resize(M);
  result.family_member_trees_trained.resize(M);
  result.family_stats.resize(M);
  result.duan_params.resize(M);
  result.target_calibrations.resize(M);
  result.oof_predictions.assign(n * M, 0.0);
  std::vector<uint8_t> usable(M, 1u);  // families whose pairs are complete so far

  GroupTrainConfig part_cfg = cfg;
  part_cfg.n_repeats = 1;
  for (int rep = 0; rep < cfg.n_repeats; ++rep) {
    if (has_limit && rep > 0 && remaining() < cfg.min_repeat_remaining_sec) {
      result.time_limit_reached = true;
      break;
    }
    std::vector<uint8_t> use_nested;
    if (!nested.empty() && !repeat_use_nested.empty()) {
      use_nested.push_back(repeat_use_nested[static_cast<size_t>(rep)]);
    }
    // the offset ComputeMemberSeed gives a repeat; seeds are cut to 32 bits there too
    part_cfg.base_seed_offset = static_cast<int>(static_cast<int64_t>(cfg.base_seed_offset) + rep * 10007LL);
    GroupTrainResult parts[2];
    std::vector<GroupFamilyStats> stats(M);
    std::vector<uint8_t> complete(M, 1u);
    auto count = [](const std::vector<uint8_t>& flags) { return std::count(flags.begin(), flags.end(), 1u); };
    for (int k = 0; k < 2 && count(complete) > 0; ++k) {
      labels->Apply(transform.ClipExcessPart(/*excess=*/k == 1));
      if (has_limit) {
        part_cfg.time_limit_sec = std::max(1e-3, remaining() / static_cast<double>(2 - k));
      }
      parts[k] = TrainEnsembleGroup(
          train_data, nested, use_nested, families, repeated_fold_ids + static_cast<size_t>(rep) * n, num_data,
          /*tomek_keep=*/nullptr, /*tomek_exempt=*/nullptr, /*num_tomek_masks=*/0, /*tomek_x=*/nullptr,
          /*tomek_num_features=*/0, /*tomek_device_type=*/0, /*y_log=*/nullptr, part_cfg);
      result.time_limit_reached = result.time_limit_reached || parts[k].time_limit_reached;
      for (size_t p = 0; p < M; ++p) {
        GroupFamilyStats& dst = stats[p];
        const GroupFamilyStats& src = parts[k].family_stats[p];
        dst.train_s += src.train_s;
        dst.peak_vram_mb = std::max(dst.peak_vram_mb, src.peak_vram_mb);
        const auto& models = parts[k].family_models[p];
        int64_t num_trees = 0;
        for (const auto& m : models) num_trees += (m != nullptr) ? m->NumberOfTotalModel() : 0;
        dst.trees_trained += std::max(src.trees_trained, num_trees);  // the batched trainer leaves out constant trees
        bool ok = models.size() == nfold &&
                  std::all_of(models.begin(), models.end(), [](const std::unique_ptr<Boosting>& m) {
                    return m != nullptr && m->NumberOfTotalModel() > 0;
                  });
        for (size_t i = 0; ok && i < n; ++i) ok = std::isfinite(parts[k].oof_predictions[i * M + p]);
        if (!ok) complete[p] = 0u;
      }
    }
    // As for other groups, the first repeat keeps the families it finished; a later one counts for all of them or none.
    if (rep == 0) {
      usable = complete;
    } else if (complete != usable) {
      break;
    }
    if (count(usable) == 0) {
      break;
    }
    result.batch_wall_s += parts[0].batch_wall_s + parts[1].batch_wall_s;
    for (size_t p = 0; p < M; ++p) {
      if (usable[p] == 0u) continue;
      result.family_stats[p].train_s += stats[p].train_s;
      result.family_stats[p].trees_trained += stats[p].trees_trained;
      result.family_stats[p].peak_vram_mb = std::max(result.family_stats[p].peak_vram_mb, stats[p].peak_vram_mb);
      for (size_t f = 0; f < nfold; ++f) {
        std::vector<const GBDT*> pair;
        std::vector<int> best;
        std::vector<int> used;
        for (const GroupTrainResult& part : parts) {
          pair.push_back(dynamic_cast<const GBDT*>(part.family_models[p][f].get()));
          if (pair.back() == nullptr) {
            Log::Fatal("FLC_EnsembleTrainGroupEx: a target transform needs GBDT models");
          }
          const int total = pair.back()->NumberOfTotalModel();
          const int best_iter = part.family_best_iterations[p][f];
          best.push_back(best_iter > 0 ? std::min(best_iter, total) : total);
          // the mean of a forest depends on the number of trees, so only its best ones can enter a sum
          used.push_back(pair.back()->average_output() ? best.back() : total);
        }
        std::unique_ptr<GBDT> sum = GBDT::BuildMergedEnsemble(pair, {1.0, 1.0}, /*strided_members=*/false, used,
                                                              /*intercept=*/0.0);
        // Like any other fold model, the sum keeps the trees after its best iteration, here those of both models.
        sum->RotateIterations(best[0], used[0], used[0] + best[1]);
        result.family_stats[p].effective_trees += best[0] + best[1];
        result.family_best_iterations[p].push_back(best[0] + best[1]);
        result.family_member_trees_trained[p].push_back(
            parts[0].family_member_trees_trained[p][f] + parts[1].family_member_trees_trained[p][f]);
        result.family_models[p].push_back(std::move(sum));
      }
      result.target_calibrations[p].push_back(TargetCalibration{1.0, 0.0});
      for (size_t i = p; i < n * M; i += M) {
        result.oof_predictions[i] += parts[0].oof_predictions[i] + parts[1].oof_predictions[i];
      }
    }
    ++result.completed_reps;
  }
  for (size_t i = 0; i < n * M; ++i) {
    result.oof_predictions[i] = (result.completed_reps > 0 && usable[i % M] != 0u)
                                    ? result.oof_predictions[i] / static_cast<double>(result.completed_reps)
                                    : std::numeric_limits<double>::quiet_NaN();
  }
  return result;
}

}  // namespace

GroupTrainResult TrainTransformedEnsembleGroup(
    Dataset* train_data,
    const std::vector<Dataset*>& nested_fold_datasets,
    const std::vector<uint8_t>& repeat_use_nested,
    const std::vector<GroupFamilySpec>& families,
    const std::vector<EnsembleTargetTransform>& transforms,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    const GroupTrainConfig& cfg) {
  // The time limit covers the whole call, including the copies and transforms of the labels.
  const auto t_start = std::chrono::steady_clock::now();
  CHECK_NOTNULL(train_data);
  CHECK_EQ(families.size(), transforms.size());
  const size_t M = families.size();
  if (M == 0) {
    Log::Fatal("FLC_EnsembleTrainGroupEx: num_families must be > 0, got 0");
  }
  if (num_data != static_cast<int64_t>(train_data->num_data())) {
    Log::Fatal("FLC_EnsembleTrainGroupEx: num_data (%" PRId64 ") != train_data num_data (%d)",
               num_data, train_data->num_data());
  }
  const ParamMap base_map = ParseCanonicalParamMap(cfg.base_parameters);
  std::vector<std::vector<size_t>> parts;
  bool any_transform = false;
  for (size_t p = 0; p < M; ++p) {
    if (transforms[p].kind != EnsembleTargetTransform::Kind::kNone) {
      ParamMap merged = base_map;
      for (const auto& kv : ParseCanonicalParamMap(families[p].param_override)) {
        merged[kv.first] = kv.second;
      }
      Config fam_cfg;
      fam_cfg.Set(merged);
      if (fam_cfg.objective != "regression" || fam_cfg.reg_sqrt || fam_cfg.linear_tree) {
        Log::Fatal("FLC_EnsembleTrainGroupEx: family %zu has a target transform, which needs objective=regression "
                   "without reg_sqrt or linear_tree (got objective=%s)", p, fam_cfg.objective.c_str());
      }
      if (fam_cfg.model_shrink_rate > 0.0 || fam_cfg.nesterov) {
        // These rescale earlier trees after their out-of-fold scores were taken, so a line fitted to the scores
        // would not fit the model.
        Log::Fatal("FLC_EnsembleTrainGroupEx: family %zu has a target transform, which does not support "
                   "model_shrink_rate or nesterov", p);
      }
      any_transform = true;
    }
    auto it = std::find_if(parts.begin(), parts.end(), [&](const std::vector<size_t>& part) {
      return transforms[part.front()] == transforms[p];
    });
    if (it == parts.end()) {
      parts.push_back({p});
    } else {
      it->push_back(p);
    }
  }

  std::vector<Dataset*> all_datasets{train_data};
  for (Dataset* ds : nested_fold_datasets) {
    CHECK_NOTNULL(ds);
    all_datasets.push_back(ds);
  }
  for (const Dataset* ds : all_datasets) {
    if (any_transform && ds->metadata().init_score() != nullptr) {
      Log::Fatal("FLC_EnsembleTrainGroupEx: target transforms do not support init_score");
    }
  }
  ScopedTransformedLabels labels(std::move(all_datasets));
  const std::vector<double> y_original(labels.original().begin(), labels.original().end());
  const std::vector<const Dataset*> nested(nested_fold_datasets.begin(), nested_fold_datasets.end());

  GroupTrainResult result;
  result.family_models.resize(M);
  result.family_best_iterations.resize(M);
  result.family_member_trees_trained.resize(M);
  result.family_stats.resize(M);
  result.duan_params.resize(M);
  result.target_calibrations.resize(M);
  result.oof_predictions.assign(
      CheckedEnsembleOOFElements(static_cast<data_size_t>(num_data), static_cast<int>(M), cfg.num_class,
                                 "FLC_EnsembleTrainGroupEx"),
      std::numeric_limits<double>::quiet_NaN());
  result.completed_reps = cfg.n_repeats;
  double single_family_wall_s = 0.0;
  auto remaining = [&]() {
    return cfg.time_limit_sec - std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  };
  auto stop = [&]() {
    // Families that were not started stay without models.
    result.completed_reps = 0;
    result.time_limit_reached = true;
  };

  for (size_t g = 0; g < parts.size(); ++g) {
    if (cfg.time_limit_sec > 0.0 && g > 0 && remaining() <= 0.0) {
      stop();
      break;
    }
    const std::vector<size_t>& part = parts[g];
    const EnsembleTargetTransform& transform = transforms[part.front()];
    std::vector<GroupFamilySpec> part_families;
    for (size_t p : part) part_families.push_back(families[p]);
    GroupTrainConfig part_cfg = cfg;
    if (transform.kind == EnsembleTargetTransform::Kind::kNone) {
      labels.Restore();
    } else {
      if (transform.kind != EnsembleTargetTransform::Kind::kClipExcess) {
        labels.Apply(transform);
        part_cfg.calibration_target = y_original.data();
      }
      // All of these families use L2; one spelling keeps the trainer from seeing a changed objective.
      ParamMap part_base = base_map;
      part_base["objective"] = "regression";
      part_cfg.base_parameters = SerializeParamMap(part_base);
      for (GroupFamilySpec& fam : part_families) {
        ParamMap override_map = ParseCanonicalParamMap(fam.param_override);
        override_map.erase("objective");
        fam.param_override = SerializeParamMap(override_map);
      }
    }
    if (cfg.time_limit_sec > 0.0) {
      if (g > 0 && remaining() <= 0.0) {
        stop();
        break;
      }
      part_cfg.time_limit_sec = std::max(1e-3, remaining() / static_cast<double>(parts.size() - g));
    }
    GroupTrainResult sub =
        transform.kind == EnsembleTargetTransform::Kind::kClipExcess
            ? TrainClipExcessGroup(&labels, transform, train_data, nested, repeat_use_nested, part_families,
                                   repeated_fold_ids, num_data, part_cfg)
            : TrainEnsembleGroup(
                  train_data, nested, repeat_use_nested, part_families, repeated_fold_ids, num_data,
                  /*tomek_keep=*/nullptr, /*tomek_exempt=*/nullptr, /*num_tomek_masks=*/0, /*tomek_x=*/nullptr,
                  /*tomek_num_features=*/0, /*tomek_device_type=*/0, /*y_log=*/nullptr, part_cfg);
    const size_t C = static_cast<size_t>(std::max(1, cfg.num_class));
    for (size_t k = 0; k < part.size(); ++k) {
      const size_t p = part[k];
      result.family_models[p] = std::move(sub.family_models[k]);
      result.family_best_iterations[p] = std::move(sub.family_best_iterations[k]);
      result.family_member_trees_trained[p] = std::move(sub.family_member_trees_trained[k]);
      result.family_stats[p] = sub.family_stats[k];
      result.target_calibrations[p] = std::move(sub.target_calibrations[k]);
      for (size_t i = 0; i < static_cast<size_t>(num_data); ++i) {
        for (size_t c = 0; c < C; ++c) {
          result.oof_predictions[(i * M + p) * C + c] = sub.oof_predictions[(i * part.size() + k) * C + c];
        }
      }
    }
    result.completed_reps = std::min(result.completed_reps, sub.completed_reps);
    result.time_limit_reached = result.time_limit_reached || sub.time_limit_reached;
    if (part.size() == 1 && sub.batch_wall_s <= 0.0) {
      single_family_wall_s += sub.family_stats.front().train_s;
    }
    result.batch_wall_s += sub.batch_wall_s;
  }
  if (result.batch_wall_s > 0.0) {
    // Throughput is reported per call: trees of all partitions over the time of all partitions.
    result.batch_wall_s += single_family_wall_s;
  }
  labels.Restore();
  return result;
}

Stage1HalvingResult RunEnsembleStage1Halving(
    const Dataset* train_data,
    const std::vector<const Dataset*>& nested_fold_datasets,
    const std::vector<GroupFamilySpec>& families,
    const uint8_t* fold_ids,
    int64_t num_data,
    const double* y_true,
    const uint8_t* tomek_keep,
    const uint8_t* tomek_exempt,
    const Stage1HalvingConfig& cfg) {
  CHECK_NOTNULL(train_data);
  CHECK_NOTNULL(fold_ids);
  CHECK_NOTNULL(y_true);
  const int n_grp = static_cast<int>(families.size());
  if (n_grp <= 0) {
    Log::Fatal("FLC_EnsembleRunStage1Halving: num_families must be > 0, got %d", n_grp);
  }
  if (cfg.stage1_rounds <= 0) {
    Log::Fatal("FLC_EnsembleRunStage1Halving: stage1_rounds (%d) must be > 0", cfg.stage1_rounds);
  }
  if (cfg.stage1_early_stopping < 0) {
    Log::Fatal("FLC_EnsembleRunStage1Halving: stage1_early_stopping (%d) must be >= 0", cfg.stage1_early_stopping);
  }
  if (cfg.top_k < 1) {
    Log::Fatal("FLC_EnsembleRunStage1Halving: top_k (%d) must be >= 1", cfg.top_k);
  }
  if (cfg.min_per_archetype < 0) {
    Log::Fatal("FLC_EnsembleRunStage1Halving: min_per_archetype (%d) must be >= 0", cfg.min_per_archetype);
  }

  const auto t_start = std::chrono::steady_clock::now();

  const ParamMap base_map = ParseCanonicalParamMap(cfg.train_cfg.base_parameters);
  std::vector<GroupFamilySpec> s1_families = families;
  for (int p = 0; p < n_grp; ++p) {
    auto& fam = s1_families[static_cast<size_t>(p)];
    const ParamMap ov_map = ParseCanonicalParamMap(fam.param_override);
    const std::string kind = ResolveBoostingKind(base_map, ov_map);
    const int sp_r = (fam.num_iterations > 0) ? fam.num_iterations : cfg.train_cfg.default_num_iterations;
    const int sp_es =
        (fam.early_stopping_rounds >= 0) ? fam.early_stopping_rounds : cfg.train_cfg.default_early_stopping_rounds;
    if (IsRFOrDart(kind)) {
      fam.num_iterations = std::min({sp_r, cfg.stage1_rounds, std::max(50, cfg.stage1_rounds / 2)});
      fam.early_stopping_rounds = 0;
    } else {
      bool is_asl = false;
      auto it_asl = ov_map.find("asl_gamma_neg");
      if (it_asl != ov_map.end()) {
        double v = 0.0;
        if (TryParseDouble(it_asl->second, &v) && v > 0.0) {
          is_asl = true;
        }
      }
      const int s1_cap = (is_asl && cfg.stage1_rounds == 200) ? 350 : cfg.stage1_rounds;
      fam.num_iterations = std::min(sp_r, s1_cap);
      fam.early_stopping_rounds =
          (sp_es > 0 && cfg.stage1_early_stopping > 0) ? std::min(sp_es, cfg.stage1_early_stopping) : 0;
    }
    if (tomek_keep == nullptr) {
      fam.apply_base_row_mult = false;
    }
  }

  GroupTrainConfig s1_train_cfg = cfg.train_cfg;
  s1_train_cfg.n_repeats = 1;
  s1_train_cfg.apply_duan_smearing = false;
  s1_train_cfg.default_num_iterations = std::min(cfg.train_cfg.default_num_iterations, cfg.stage1_rounds);
  s1_train_cfg.default_early_stopping_rounds =
      (cfg.train_cfg.default_early_stopping_rounds > 0 && cfg.stage1_early_stopping > 0)
          ? std::min(cfg.train_cfg.default_early_stopping_rounds, cfg.stage1_early_stopping)
          : 0;

  std::vector<uint8_t> repeat_use_nested;
  const int num_tomek_masks = (tomek_keep != nullptr) ? 1 : 0;
  GroupTrainResult train_res = TrainEnsembleGroup(
      train_data, nested_fold_datasets, repeat_use_nested, s1_families, fold_ids, num_data,
      tomek_keep, tomek_exempt, num_tomek_masks, /*tomek_x=*/nullptr, 0, 0,
      /*y_log=*/nullptr, s1_train_cfg);

  Stage1HalvingResult out;
  out.pilot_losses.resize(static_cast<size_t>(n_grp), std::numeric_limits<double>::infinity());
  out.time_limit_reached = train_res.time_limit_reached;

  ScoreStage1OOF(train_res.oof_predictions.data(), y_true, /*sample_weight=*/nullptr, num_data, n_grp,
                 s1_train_cfg.num_class, cfg.stage1_metric_kind, cfg.sigmoid, cfg.num_threads,
                 out.pilot_losses.data());

  if (s1_train_cfg.time_limit_sec > 0.0) {
    for (int p = 0; p < n_grp; ++p) {
      const auto& fms = train_res.family_models[static_cast<size_t>(p)];
      bool incomplete = fms.empty() || static_cast<int>(fms.size()) < s1_train_cfg.nfold;
      if (!incomplete) {
        for (const auto& m : fms) {
          if (m == nullptr || m->NumberOfTotalModel() <= 0) {
            incomplete = true;
            break;
          }
        }
      }
      if (incomplete) {
        out.pilot_losses[static_cast<size_t>(p)] = std::numeric_limits<double>::infinity();
      }
    }
  }

  bool any_finite = false;
  for (double l : out.pilot_losses) {
    if (std::isfinite(l)) {
      any_finite = true;
      break;
    }
  }
  if (any_finite) {
    std::vector<int32_t> arch_ids(static_cast<size_t>(n_grp));
    for (int p = 0; p < n_grp; ++p) {
      arch_ids[static_cast<size_t>(p)] = families[static_cast<size_t>(p)].archetype_id;
    }
    const int eff_k = std::min(cfg.top_k, n_grp);
    out.selected_indices.resize(static_cast<size_t>(eff_k));
    int num_selected = 0;
    SelectDiverseTopKFamilies(n_grp, out.pilot_losses.data(), arch_ids.data(), eff_k,
                              cfg.min_per_archetype, out.selected_indices.data(), &num_selected);
    out.selected_indices.resize(static_cast<size_t>(num_selected));
  }

  out.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  return out;
}

void PruneIncompleteEnsembleFamilies(
    const double* oof_raw,
    int64_t n_rows,
    int n_families,
    int num_classes,
    int nfold,
    const uint8_t* is_non_tree,
    const int* family_booster_offsets,
    const int* booster_tree_counts,
    double min_median_ratio,
    int num_threads,
    int32_t* out_kept_indices,
    int* out_num_kept,
    double* out_oof_compacted) {
  CHECK_NOTNULL(out_num_kept);
  if (n_rows < 0 || n_families < 0 || num_classes < 1 || nfold < 1) {
    Log::Fatal("FLC_EnsemblePruneIncompleteFamilies: invalid dims n_rows=%" PRId64
               ", n_families=%d, num_classes=%d, nfold=%d",
               n_rows, n_families, num_classes, nfold);
  }
  if (!std::isfinite(min_median_ratio) || min_median_ratio < 0.0 || min_median_ratio > 1.0) {
    Log::Fatal("FLC_EnsemblePruneIncompleteFamilies: min_median_ratio (%g) must be finite and in [0, 1]",
               min_median_ratio);
  }
  if (n_families == 0) {
    *out_num_kept = 0;
    return;
  }
  CHECK_NOTNULL(out_kept_indices);
  if (n_rows > 0) {
    CHECK_NOTNULL(oof_raw);
    const size_t max_elems =
        std::min<size_t>(static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                         std::numeric_limits<size_t>::max() / sizeof(double));
    const size_t N = static_cast<size_t>(n_rows);
    const size_t M = static_cast<size_t>(n_families);
    const size_t C = static_cast<size_t>(num_classes);
    if (N > max_elems / M || (N * M) > max_elems / C) {
      Log::Fatal("FLC_EnsemblePruneIncompleteFamilies: OOF dimensions (%" PRId64 " x %d x %d) overflow",
                 n_rows, n_families, num_classes);
    }
  }

  bool any_tree_family = false;
  for (int si = 0; si < n_families; ++si) {
    if (is_non_tree == nullptr || is_non_tree[si] == 0u) {
      any_tree_family = true;
      break;
    }
  }
  if (any_tree_family) {
    CHECK_NOTNULL(family_booster_offsets);
    if (family_booster_offsets[0] != 0) {
      Log::Fatal("FLC_EnsemblePruneIncompleteFamilies: family_booster_offsets[0] must be 0, got %d",
                 family_booster_offsets[0]);
    }
    for (int si = 0; si < n_families; ++si) {
      if (family_booster_offsets[si + 1] < family_booster_offsets[si]) {
        Log::Fatal("FLC_EnsemblePruneIncompleteFamilies: non-monotonic family_booster_offsets at %d (%d > %d)",
                   si, family_booster_offsets[si], family_booster_offsets[si + 1]);
      }
    }
    const int total_bsts = family_booster_offsets[n_families];
    if (total_bsts > 0) {
      CHECK_NOTNULL(booster_tree_counts);
      for (int k = 0; k < total_bsts; ++k) {
        if (booster_tree_counts[k] < 0) {
          Log::Fatal("FLC_EnsemblePruneIncompleteFamilies: negative booster_tree_counts[%d]=%d",
                     k, booster_tree_counts[k]);
        }
      }
    }
  }

  const size_t M = static_cast<size_t>(n_families);
  const size_t C = static_cast<size_t>(num_classes);
  std::vector<uint8_t> oof_finite(M, 1u);

  if (n_rows > 0) {
    [[maybe_unused]] const int nthreads =
        std::max(1, std::min<int>(detail::EffectiveSelectorThreads(num_threads), n_families));
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_rows >= 256)
    for (int si = 0; si < n_families; ++si) {
      OMP_LOOP_EX_BEGIN();
      const size_t s = static_cast<size_t>(si);
      bool ok = true;
      for (int64_t i = 0; i < n_rows; ++i) {
        const double* row = oof_raw + (static_cast<size_t>(i) * M + s) * C;
        for (size_t c = 0; c < C; ++c) {
          if (!std::isfinite(row[c])) {
            ok = false;
            break;
          }
        }
        if (!ok) break;
      }
      oof_finite[s] = ok ? 1u : 0u;
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
  }

  std::vector<int32_t> complete_specs;
  std::vector<int32_t> balanced_specs;
  complete_specs.reserve(M);
  balanced_specs.reserve(M);
  std::vector<int> tree_cnts;

  for (int si = 0; si < n_families; ++si) {
    if (oof_finite[static_cast<size_t>(si)] == 0u) {
      continue;
    }
    if (is_non_tree != nullptr && is_non_tree[si] != 0u) {
      complete_specs.push_back(static_cast<int32_t>(si));
      balanced_specs.push_back(static_cast<int32_t>(si));
      continue;
    }
    const int off_lo = family_booster_offsets[si];
    const int off_hi = family_booster_offsets[si + 1];
    const int cnt = off_hi - off_lo;
    if (cnt < nfold) {
      continue;
    }
    bool all_pos = true;
    for (int k = off_lo; k < off_hi; ++k) {
      if (booster_tree_counts[k] <= 0) {
        all_pos = false;
        break;
      }
    }
    if (!all_pos) {
      continue;
    }
    complete_specs.push_back(static_cast<int32_t>(si));
    tree_cnts.assign(booster_tree_counts + off_lo, booster_tree_counts + off_hi);
    std::sort(tree_cnts.begin(), tree_cnts.end());
    const int min_trees = tree_cnts.front();
    const double med_trees =
        (cnt % 2 == 1)
            ? static_cast<double>(tree_cnts[static_cast<size_t>(cnt / 2)])
            : 0.5 * (static_cast<double>(tree_cnts[static_cast<size_t>(cnt / 2 - 1)]) +
                     static_cast<double>(tree_cnts[static_cast<size_t>(cnt / 2)]));
    const int min_req = std::max(1, static_cast<int>(min_median_ratio * med_trees));
    if (min_trees >= min_req) {
      balanced_specs.push_back(static_cast<int32_t>(si));
    }
  }

  const std::vector<int32_t>& valid_specs = balanced_specs.empty() ? complete_specs : balanced_specs;
  const int n_kept = static_cast<int>(valid_specs.size());
  *out_num_kept = n_kept;
  for (int j = 0; j < n_kept; ++j) {
    out_kept_indices[j] = valid_specs[static_cast<size_t>(j)];
  }

  if (out_oof_compacted != nullptr && n_rows > 0 && n_kept > 0) {
    const size_t K = static_cast<size_t>(n_kept);
    if (n_kept == n_families) {
      if (out_oof_compacted != oof_raw) {
        std::memcpy(out_oof_compacted, oof_raw,
                    static_cast<size_t>(n_rows) * M * C * sizeof(double));
      }
      return;
    }
    if (out_oof_compacted == oof_raw) {
      // Strictly in-place safe: for every row i and kept slot j, dest offset <= src offset.
      for (int64_t i = 0; i < n_rows; ++i) {
        const size_t src_row = static_cast<size_t>(i) * M * C;
        const size_t dst_row = static_cast<size_t>(i) * K * C;
        for (size_t j = 0; j < K; ++j) {
          const size_t src_col = static_cast<size_t>(valid_specs[j]);
          const size_t dst_off = dst_row + j * C;
          const size_t src_off = src_row + src_col * C;
          if (dst_off != src_off) {
            std::memmove(out_oof_compacted + dst_off, oof_raw + src_off, C * sizeof(double));
          }
        }
      }
    } else {
      [[maybe_unused]] const int nthreads =
          std::max(1, detail::EffectiveSelectorThreads(num_threads));
      OMP_INIT_EX();
      #pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_rows >= 1024)
      for (int64_t i = 0; i < n_rows; ++i) {
        OMP_LOOP_EX_BEGIN();
        const size_t src_row = static_cast<size_t>(i) * M * C;
        const size_t dst_row = static_cast<size_t>(i) * K * C;
        for (size_t j = 0; j < K; ++j) {
          const size_t src_col = static_cast<size_t>(valid_specs[j]);
          std::memcpy(out_oof_compacted + dst_row + j * C, oof_raw + src_row + src_col * C,
                      C * sizeof(double));
        }
        OMP_LOOP_EX_END();
      }
      OMP_THROW_EX();
    }
  }
}

}  // namespace Falcata
