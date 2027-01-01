/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_ensemble_trainer.hpp"

#include <Falcata/cuda/cuda_row_mult.hpp>
#include <Falcata/cuda/cuda_tree.hpp>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>
#include <Falcata/metric.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/deadline_clock.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_device_sm.hpp>

#include "../quantized_rare_class.hpp"
#include "../../boosting/ensemble_imbalance.hpp"
#include "../../objective/binary_objective.hpp"
#include "../../objective/cuda/cuda_rank_objective.hpp"

namespace Falcata {

namespace {

// These quantities overlap on UMA. Never sum them or use them to estimate headroom.
void LogMemorySnapshot(const char* phase, size_t cuda_free) {
#if defined(__linux__)
  if (Log::CurrentLevel() != LogLevel::Debug) {
    return;
  }
  const auto read_kib = [](const char* path, const std::string& key) -> int64_t {
    std::ifstream input(path);
    std::string field;
    std::string rest;
    while (input >> field) {
      if (field == key) {
        int64_t value = 0;
        return (input >> value) ? value : -1;
      }
      std::getline(input, rest);
    }
    return -1;
  };
  const auto available = read_kib("/proc/meminfo", "MemAvailable:");
  const auto rss = read_kib("/proc/self/status", "VmRSS:");
  Log::Debug("ensemble memory phase=%s available_kib=%.0f rss_kib=%.0f registered_bytes=%zu cuda_free_bytes=%zu",
             phase, static_cast<double>(available), static_cast<double>(rss), CUDARegisteredHostBytes(), cuda_free);
#else
  (void)phase;
  (void)cuda_free;
#endif
}

bool IsRegressionL2Objective(const std::string& obj) {
  return obj == "regression" || obj == "regression_l2" || obj == "l2" ||
         obj == "mean_squared_error" || obj == "mse" ||
         obj == "l2_root" || obj == "root_mean_squared_error" || obj == "rmse";
}

bool IsBinaryObjective(const std::string& obj) {
  return obj == "binary" || obj == "binary_logloss";
}

bool IsSoftLabelObjective(const std::string& obj) {
  return obj == "cross_entropy" || obj == "xentropy";
}

bool IsMulticlassObjective(const std::string& obj) {
  return obj == "multiclass" || obj == "softmax";
}

bool IsRankingObjective(const std::string& obj) {
  return obj == "lambdarank" || obj == "rank_xendcg" || obj == "xe_ndcg" ||
         obj == "xe_ndcg_mart" || obj == "xendcg" || obj == "xendcg_mart" ||
         obj == "query_softmax" || obj == "querysmax" || obj == "query_smax" || obj == "listnet" ||
         obj == "yetirank" || obj == "yeti_rank";
}

bool IsHigherBetterMetric(const EnsembleValidMetricKind kind) {
  return kind == EnsembleValidMetricKind::kNDCG ||
         kind == EnsembleValidMetricKind::kBinaryAveragePrecision ||
         kind == EnsembleValidMetricKind::kBinaryAUC;
}

double FinalizeEnsembleMetricValue(const EnsembleValidMetricKind kind,
                                   const double raw_metric,
                                   const double valid_wsum) {
  if (kind == EnsembleValidMetricKind::kBinaryAveragePrecision ||
      kind == EnsembleValidMetricKind::kBinaryAUC) {
    return raw_metric;
  }
  if (valid_wsum <= 0.0) {
    return 0.0;
  }
  const double mean_loss = raw_metric / valid_wsum;
  return (kind == EnsembleValidMetricKind::kRMSE) ? std::sqrt(std::max(0.0, mean_loss)) : mean_loss;
}

bool MemberNeedsSerialMulticlass(const Config& cfg) {
  const bool has_cegb = !(cfg.cegb_tradeoff >= 1.0f && cfg.cegb_penalty_split <= 0.0f &&
                          cfg.cegb_penalty_feature_coupled.empty() &&
                          cfg.cegb_penalty_feature_lazy.empty());
  const bool has_nonquant_oblivious_bynode =
      (cfg.tree_growth == std::string("oblivious") && !cfg.use_quantized_grad &&
       cfg.feature_fraction_bynode < 1.0 - kEpsilon);
  const bool has_sparse_oblique_bynode =
      (cfg.split_axis == std::string("sparse_oblique") &&
       cfg.feature_fraction_bynode < 1.0 - kEpsilon);
  const bool has_unkeyed_leafwise_bynode =
      (cfg.tree_growth != std::string("oblivious") && cfg.feature_fraction_bynode < 1.0 &&
       (!cfg.interaction_constraints_vector.empty() || !FalcataPlan::FromConfig(cfg).level_bynode_masks));
  return has_cegb || has_nonquant_oblivious_bynode || has_sparse_oblique_bynode || has_unkeyed_leafwise_bynode;
}

bool IsValidMetricKindForObjective(const int vmk, const int obj_kind_int, const bool soft_labels) {
  if (soft_labels) {
    return vmk == static_cast<int>(EnsembleValidMetricKind::kCrossEntropy);
  }
  if (obj_kind_int == 0) {  // kRegressionL2
    return vmk == static_cast<int>(EnsembleValidMetricKind::kL2) ||
           vmk == static_cast<int>(EnsembleValidMetricKind::kRMSE);
  }
  if (obj_kind_int == 1) {  // kBinary
    return (vmk >= static_cast<int>(EnsembleValidMetricKind::kBinaryLogloss) &&
            vmk <= static_cast<int>(EnsembleValidMetricKind::kBinaryFocalCalibrated)) ||
           vmk == static_cast<int>(EnsembleValidMetricKind::kBinaryAveragePrecision) ||
           vmk == static_cast<int>(EnsembleValidMetricKind::kBinaryAUC);
  }
  if (obj_kind_int == 2) {  // kMulticlass
    return vmk == static_cast<int>(EnsembleValidMetricKind::kMultiLogloss) ||
           vmk == static_cast<int>(EnsembleValidMetricKind::kMultiError);
  }
  if (obj_kind_int == 3) {  // kRanking
    return vmk == static_cast<int>(EnsembleValidMetricKind::kNDCG);
  }
  return false;
}

struct CUDAEventGuard {
  cudaEvent_t ev = nullptr;
  ~CUDAEventGuard() {
    if (ev != nullptr) {
      cudaEventDestroy(ev);
    }
  }
  cudaEvent_t release() {
    cudaEvent_t tmp = ev;
    ev = nullptr;
    return tmp;
  }
};

size_t TotalFeatureBins(const Dataset* ds) {
  size_t total = 0;
  const int nf = ds->num_features();
  for (int f = 0; f < nf; ++f) {
    total += static_cast<size_t>(std::max<int>(1, ds->FeatureNumBin(f)));
  }
  return std::max<size_t>(1, total);
}

// Note: HasHighCardCatBins, ComputeGiantSlotLimit, and ComputeGiantHeadroomBytes are static members
// of CUDAEnsembleTrainer so deterministic C++ unit tests can exercise all VRAM budgeting rules.

bool IsLikelyCUDAMemoryExhaustion(const std::exception& ex) {
  if (dynamic_cast<const std::bad_alloc*>(&ex) != nullptr) {
    return true;
  }
  const std::string msg(ex.what());
  return msg.find("out of memory") != std::string::npos ||
         msg.find("Out of memory") != std::string::npos ||
         msg.find("cudaErrorMemoryAllocation") != std::string::npos;
}

bool HasSplit(const std::vector<std::unique_ptr<Tree>>& trees) {
  return std::any_of(trees.begin(), trees.end(),
                     [](const std::unique_ptr<Tree>& tree) { return tree->num_leaves() > 1; });
}

/*! \brief One warning per training, without member numbers: the caller may have reordered the members. */
void WarnSplitlessMembers(const EnsembleTrainResult& result) {
  if (result.splitless_warned == 0) {
    return;
  }
  Log::Warning("At least %d of %d ensemble members have no split. Fixed-point quantized training "
               "(quant_mode=fixedpoint, also chosen by deterministic=true) charges every split a safety term, which "
               "under very unequal class weights can be more than any split gains. In the returned models, the trees "
               "of such a member have a single leaf. quant_mode=none trains without the term",
               result.splitless_warned, static_cast<int>(result.models.size()));
}

/*!
 * \brief Build a fail-closed canonical key for every parameter that CUDASingleGPUTreeLearner or its
 *        subcomponents could depend on. Only explicitly verified boosting-wrapper-only or
 *        RebindSameShapeConfig-refreshed keys are excluded, so any newly added tree-learner parameter
 *        automatically fails closed to a full ResetConfig when two members differ.
 */
std::string BuildTreeLearnerConfigKey(const std::unordered_map<std::string, std::string>& merged_map,
                                      const Config& cfg, const size_t member_idx) {
  auto canon = merged_map;
  ParameterAlias::KeyAliasTransform(&canon);
  static const char* const kReboundOrWrapperKeys[] = {
      "learning_rate",       "num_iterations",      "bagging_seed",        "drop_seed",
      "feature_fraction_seed", "focal_gamma",       "focal_alpha",         "asl_gamma_neg",
      "binary_pos_margin",     "is_unbalance",
      "scale_pos_weight",    "sigmoid",             "objective",           "rf_breiman_leaves",
      "rf_leaf_smoothing",   "trees_per_gradient",  "drop_rate",           "max_drop",
      "skip_drop",           "uniform_drop",        "xgboost_dart_mode",   "data_random_seed",
  };
  for (const char* k : kReboundOrWrapperKeys) {
    canon.erase(k);
  }
  const bool uses_tree_seed = cfg.extra_trees || cfg.cat_random_search > 0 || cfg.honest ||
                              cfg.split_axis == "sparse_oblique" ||
                              cfg.missing_value_policy == "random_local_imputation";
  if (!uses_tree_seed) {
    canon.erase("seed");
  }
  std::vector<std::pair<std::string, std::string>> items(canon.begin(), canon.end());
  std::sort(items.begin(), items.end());
  std::string key;
  for (const auto& kv : items) {
    key.append(kv.first);
    key.push_back('=');
    key.append(kv.second);
    key.push_back('\n');
  }
  if (uses_tree_seed) {
    key.append("__es=" + std::to_string(cfg.extra_seed) +
               ";hs=" + std::to_string(cfg.honest_seed) +
               ";os=" + std::to_string(cfg.sparse_oblique_seed) +
               ";ms=" + std::to_string(cfg.missing_imputation_seed) + "\n");
  }
  // CEGB tracks per-model used features across trees in CUDABestSplitFinder; always do full ResetConfig.
  if (cfg.cegb_tradeoff < 1.0 || cfg.cegb_penalty_split > 0.0 ||
      !cfg.cegb_penalty_feature_coupled.empty() || !cfg.cegb_penalty_feature_lazy.empty()) {
    key.append("__cegb_member=" + std::to_string(member_idx) + "\n");
  }
  return key;
}

}  // namespace

bool CUDAEnsembleTrainer::HasHighCardCatBins(const Dataset* ds) {
  if (ds == nullptr) {
    return false;
  }
  const int nf = ds->num_features();
  for (int f = 0; f < nf; ++f) {
    const BinMapper* bm = ds->FeatureBinMapper(f);
    if (bm != nullptr && bm->bin_type() == BinType::CategoricalBin) {
      const int num_bin_hist = bm->num_bin() - (bm->GetMostFreqBin() == 0 ? 1 : 0);
      if (num_bin_hist > NUM_THREADS_PER_BLOCK_BEST_SPLIT_FINDER) {
        return true;
      }
    }
  }
  return false;
}

int CUDAEnsembleTrainer::ComputeGiantSlotLimit(const int total_slots, const size_t avail_vram,
                                               const size_t total_bins, const int max_giant_leaves,
                                               const bool has_hc_cat) {
  if (total_slots <= 1 || max_giant_leaves <= 256) {
    return std::max(1, total_slots);
  }
  const size_t b_cnt = std::max<size_t>(1, total_bins);
  const size_t b_stride = has_hc_cat ? 48ULL : 32ULL;
  const size_t giant_est = std::max<size_t>(
      1ULL << 20, static_cast<size_t>(max_giant_leaves) * b_cnt * b_stride);
  if (has_hc_cat) {
    const int by_vram = static_cast<int>(avail_vram / giant_est);
    const int soft_cap = (giant_est > (400ULL << 20)) ? 1 : 3;
    return std::max(1, std::min({total_slots, soft_cap, std::max(1, by_vram)}));
  }
  // Numerical SMEM path: keep half of available VRAM free for transient CUDAVector::Resize()
  // growth and scratch. Narrow giant tables (<= 400 MiB) scale freely up to VRAM; wide giant
  // tables (> 400 MiB) cap at 3 concurrent giant slots.
  const int safe_by_vram = std::max(1, static_cast<int>((avail_vram / 2) / giant_est));
  const int soft_cap = (giant_est > (400ULL << 20)) ? 3 : total_slots;
  return std::max(1, std::min({total_slots, soft_cap, safe_by_vram}));
}

size_t CUDAEnsembleTrainer::ComputeGiantHeadroomBytes(const size_t total_vram, const size_t total_bins,
                                                      const int max_giant_leaves, const bool has_hc_cat) {
  if (max_giant_leaves <= 256) {
    return 0ULL;
  }
  const size_t b_cnt = std::max<size_t>(1, total_bins);
  const size_t b_stride = has_hc_cat ? 48ULL : 32ULL;
  const size_t raw_giant_bytes = static_cast<size_t>(max_giant_leaves) * b_cnt * b_stride;
  // Gate headroom directly on estimated giant-slot bytes (no bin-count cliff) and allow up to half
  // of total VRAM so large giant-leaf slots on 8-12 GiB GPUs remain feasible without over-reserving.
  if (!has_hc_cat && raw_giant_bytes < (128ULL << 20)) {
    return 0ULL;
  }
  return std::min(raw_giant_bytes, total_vram / 2);
}

CUDAEnsembleTrainer::CUDAEnsembleTrainer(const Dataset* train_data, const std::string& base_params,
                                         const std::vector<EnsembleMemberSpec>& members,
                                         const uint8_t* fold_ids,
                                         const uint8_t* base_row_mult,
                                         const bool shared_feature_sampling,
                                         const uint8_t* base_exempt_fold,
                                         const bool is_multigpu_shard,
                                         const int force_constant_hessian,
                                         const bool is_shared_gpu_shard,
                                         const bool quant_ridge_off)
    : train_data_(train_data),
      base_params_(base_params),
      shared_feature_sampling_(shared_feature_sampling),
      quant_ridge_off_(quant_ridge_off),
      has_fold_masks_(fold_ids != nullptr),
      has_base_row_mult_(base_row_mult != nullptr),
      has_base_exempt_fold_(base_row_mult != nullptr && fold_ids != nullptr && base_exempt_fold != nullptr),
      is_multigpu_shard_(is_multigpu_shard),
      is_shared_gpu_shard_(is_shared_gpu_shard),
      force_constant_hessian_(force_constant_hessian) {
  CHECK_NOTNULL(train_data_);
  if (members.empty()) {
    Log::Fatal("CUDAEnsembleTrainer requires at least one member.");
  }
  num_data_ = train_data_->num_data();
  CHECK_GT(num_data_, 0);

  auto base_map = Config::Str2Map(base_params_.c_str());
  base_config_.Set(base_map);
  if (base_config_.num_gpu > 1) {
    Log::Fatal("CUDAEnsembleTrainer currently supports single-GPU training (num_gpu <= 1); got num_gpu=%d.",
               base_config_.num_gpu);
  }
  if (base_config_.linear_tree) {
    Log::Fatal("CUDAEnsembleTrainer does not support linear_tree=true.");
  }
  if (base_config_.bagging_by_query) {
    Log::Fatal("CUDAEnsembleTrainer does not support bagging_by_query=true.");
  }
  if (base_config_.boosting != "gbdt" && base_config_.boosting != "dart" && base_config_.boosting != "rf") {
    Log::Fatal("CUDAEnsembleTrainer requires boosting=gbdt, dart, or rf; got '%s'.", base_config_.boosting.c_str());
  }
  if (base_config_.data_sample_strategy != "bagging") {
    Log::Fatal("CUDAEnsembleTrainer requires data_sample_strategy=bagging; got '%s'.",
               base_config_.data_sample_strategy.c_str());
  }
  if (std::fabs(base_config_.pos_bagging_fraction - 1.0) > kEpsilon ||
      std::fabs(base_config_.neg_bagging_fraction - 1.0) > kEpsilon) {
    Log::Fatal("CUDAEnsembleTrainer does not support pos_bagging_fraction / neg_bagging_fraction != 1.0 "
               "(use BalancedRUS / BalancedROS row policies instead).");
  }
  if (base_config_.reg_sqrt) {
    Log::Fatal("CUDAEnsembleTrainer does not support reg_sqrt=true.");
  }
  if (base_config_.tree_mode == std::string("vector_leaf")) {
    Log::Fatal("CUDAEnsembleTrainer does not support tree_mode=vector_leaf.");
  }
  if (base_config_.era_split_mode != std::string("none")) {
    Log::Fatal("CUDAEnsembleTrainer does not support era_split_mode=%s.", base_config_.era_split_mode.c_str());
  }
  if (base_config_.nesterov) {
    Log::Fatal("CUDAEnsembleTrainer does not support nesterov=true.");
  }
  if (base_config_.pgbm_leaf_variance) {
    Log::Fatal("CUDAEnsembleTrainer does not support pgbm_leaf_variance=true.");
  }
  if (base_config_.feature_neutral_lambda > 0.0) {
    Log::Fatal("CUDAEnsembleTrainer does not support feature_neutral_lambda > 0.");
  }
  if (!base_config_.forcedsplits_filename.empty()) {
    Log::Fatal("CUDAEnsembleTrainer does not support forcedsplits_filename.");
  }
  if (train_data_->metadata().init_score() != nullptr) {
    Log::Fatal("CUDAEnsembleTrainer does not support Dataset init_score.");
  }

  gpu_device_id_ = base_config_.gpu_device_id >= 0 ? base_config_.gpu_device_id : 0;
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  if (GetCUDAHardware(gpu_device_id_).integrated) {
    int sm_count = 0;
    if (FalcataTryDeviceSMCount(gpu_device_id_, kSMSiteEnsembleSlots, &sm_count)) {
      max_slots_ = ComputeMaxSlotsForSMCount(sm_count, /*integrated=*/true);
    } else {
      Log::Warning("CUDAEnsembleTrainer: failed to query SM count on integrated device %d; using %d max slots",
                   gpu_device_id_, kMaxConcurrentSlots);
    }
  }

  if (IsRegressionL2Objective(base_config_.objective)) {
    obj_kind_ = ObjKind::kRegressionL2;
    num_class_ = 1;
  } else if (IsBinaryObjective(base_config_.objective)) {
    obj_kind_ = ObjKind::kBinary;
    num_class_ = 1;
  } else if (IsSoftLabelObjective(base_config_.objective)) {
    obj_kind_ = ObjKind::kBinary;
    soft_labels_ = true;
    num_class_ = 1;
  } else if (IsMulticlassObjective(base_config_.objective)) {
    obj_kind_ = ObjKind::kMulticlass;
    num_class_ = base_config_.num_class;
    if (num_class_ < 2) {
      Log::Fatal("CUDAEnsembleTrainer: multiclass objective requires num_class >= 2; got %d.", num_class_);
    }
  } else if (IsRankingObjective(base_config_.objective)) {
    obj_kind_ = ObjKind::kRanking;
    num_class_ = 1;
    if (train_data_->metadata().query_boundaries() == nullptr || train_data_->metadata().num_queries() <= 0) {
      Log::Fatal("CUDAEnsembleTrainer: ranking objective '%s' requires Dataset query group metadata.",
                 base_config_.objective.c_str());
    }
    if (train_data_->metadata().positions() != nullptr && train_data_->metadata().num_position_ids() > 0) {
      Log::Fatal("CUDAEnsembleTrainer: ranking objective with position debiasing is not supported in batched CUDA CV.");
    }
  } else {
    Log::Fatal("CUDAEnsembleTrainer currently supports regression (L2), binary, focal, cross_entropy, multiclass, "
               "and ranking objectives; got '%s'.",
               base_config_.objective.c_str());
  }

  if (soft_labels_) {
    CheckSoftLabels(train_data_->metadata(), num_data_, fold_ids, members, "CUDAEnsembleTrainer");
  }
  template_objective_.reset(ObjectiveFunction::CreateObjectiveFunction(base_config_.objective, base_config_));
  if (template_objective_ != nullptr) {
    template_objective_->Init(train_data_->metadata(), num_data_);
  }

  const label_t* host_labels = train_data_->metadata().label();
  CHECK_NOTNULL(host_labels);
  cuda_labels_.Resize(static_cast<size_t>(num_data_));
  CopyFromHostToCUDADevice<label_t>(cuda_labels_.RawData(), host_labels, static_cast<size_t>(num_data_),
                                    __FILE__, __LINE__);

  const label_t* host_weights = train_data_->metadata().weights();
  has_dataset_weights_ = (host_weights != nullptr);
  if (has_dataset_weights_) {
    cuda_weights_.Resize(static_cast<size_t>(num_data_));
    CopyFromHostToCUDADevice<label_t>(cuda_weights_.RawData(), host_weights, static_cast<size_t>(num_data_),
                                      __FILE__, __LINE__);
  }

  if (has_fold_masks_) {
    cuda_fold_ids_.Resize(static_cast<size_t>(num_data_));
    CopyFromHostToCUDADevice<uint8_t>(cuda_fold_ids_.RawData(), fold_ids, static_cast<size_t>(num_data_),
                                      __FILE__, __LINE__);
  }

  if (has_base_row_mult_) {
    cuda_base_row_mult_.Resize(static_cast<size_t>(num_data_));
    CopyFromHostToCUDADevice<uint8_t>(cuda_base_row_mult_.RawData(), base_row_mult, static_cast<size_t>(num_data_),
                                      __FILE__, __LINE__);
  }
  if (has_base_exempt_fold_) {
    cuda_base_exempt_fold_.Resize(static_cast<size_t>(num_data_));
    CopyFromHostToCUDADevice<uint8_t>(cuda_base_exempt_fold_.RawData(), base_exempt_fold, static_cast<size_t>(num_data_),
                                      __FILE__, __LINE__);
  }

  // Parse per-member configs & validate shared invariants.
  members_.reserve(members.size());
  for (size_t k = 0; k < members.size(); ++k) {
    auto m_ptr = std::unique_ptr<MemberState>(new MemberState());
    MemberState& ms = *m_ptr;
    auto m_map = base_map;
    bool overrides_bagging_seed = false;
    if (!members[k].param_overrides.empty()) {
      auto ov = Config::Str2Map(members[k].param_overrides.c_str());
      const auto bs_it = ov.find("bagging_seed");
      overrides_bagging_seed = (bs_it != ov.end() && !Common::Trim(bs_it->second).empty());
      for (const auto& kv : ov) {
        if (kv.first == "bagging_seed" && Common::Trim(kv.second).empty()) {
          continue;
        }
        m_map[kv.first] = kv.second;
      }
    }
    ms.spec = members[k];
    ms.config.Set(m_map);
    // Static row policies use explicit member_seed when supplied (keeping static row_mult independent of per-iter
    // bagging_seed), and otherwise fall back to config.bagging_seed (matching CPU/Metal when member_seeds is null).
    const bool has_explicit_member_seed = ms.spec.has_member_seed || ms.spec.member_seed != 0u;
    ms.row_mult_seed = (ms.spec.has_member_seed || (!overrides_bagging_seed && ms.spec.member_seed != 0u))
                           ? ms.spec.member_seed
                           : static_cast<uint32_t>(ms.config.bagging_seed);
    // A bagging_seed in the base parameters is shared by all members, which must still draw different rows.
    ms.dynamic_rus_seed = (!overrides_bagging_seed && has_explicit_member_seed)
                              ? static_cast<int>(ms.spec.member_seed)
                              : ms.config.bagging_seed;
    ms.needs_serial_multiclass = MemberNeedsSerialMulticlass(ms.config);
    ms.tree_learner_config_key = BuildTreeLearnerConfigKey(m_map, ms.config, k);
    // as GBDT::SetRidgeFree: without the term the automatic step limit of non-quantized training applies
    if (quant_ridge_off_ && ms.config.max_delta_step_from_auto) {
      ms.config.max_delta_step = ms.config.AutoStepLimit();
      ms.tree_learner_config_key += "\x1f" "max_delta_step=" + std::to_string(ms.config.max_delta_step);
    }
    if (ms.config.use_quantized_grad != base_config_.use_quantized_grad ||
        ms.config.quant_mode != base_config_.quant_mode ||
        ms.config.num_grad_quant_bins != base_config_.num_grad_quant_bins ||
        ms.config.stochastic_rounding != base_config_.stochastic_rounding ||
        ms.config.quant_train_renew_leaf != base_config_.quant_train_renew_leaf ||
        ms.config.deterministic != base_config_.deterministic ||
        ms.config.cuda_precision != base_config_.cuda_precision ||
        ms.config.objective != base_config_.objective) {
      Log::Fatal("CUDAEnsembleTrainer: member %zu differs from base on immutable parameter "
                 "(objective/use_quantized_grad/quant_mode/num_grad_quant_bins/"
                 "stochastic_rounding/quant_train_renew_leaf/deterministic/cuda_precision).",
                 k);
    }
    if (ms.config.boosting != "gbdt" && ms.config.boosting != "dart" && ms.config.boosting != "rf") {
      Log::Fatal("CUDAEnsembleTrainer: member %zu requires boosting=gbdt, dart, or rf; got '%s'.",
                 k, ms.config.boosting.c_str());
    }
    if ((obj_kind_ == ObjKind::kMulticlass || obj_kind_ == ObjKind::kRanking) && ms.config.boosting != "gbdt") {
      Log::Fatal("CUDAEnsembleTrainer: member %zu requires boosting=gbdt for %s objectives; got '%s'.",
                 k, obj_kind_ == ObjKind::kMulticlass ? "multiclass" : "ranking", ms.config.boosting.c_str());
    }
    if (obj_kind_ == ObjKind::kMulticlass && ms.config.num_class != num_class_) {
      Log::Fatal("CUDAEnsembleTrainer: member %zu num_class=%d differs from base num_class=%d.",
                 k, ms.config.num_class, num_class_);
    }
    if (obj_kind_ == ObjKind::kMulticlass && ms.config.multi_error_top_k != 1 &&
        ms.spec.valid_metric_kind == static_cast<int>(EnsembleValidMetricKind::kMultiError)) {
      Log::Fatal("CUDAEnsembleTrainer: member %zu multi_error_top_k=%d != 1 is not supported.",
                 k, ms.config.multi_error_top_k);
    }
    if (ms.config.boosting == "rf") {
      ms.is_rf = true;
      if (ms.config.rf_breiman_leaves) {
        if (ms.config.honest) {
          Log::Fatal("CUDAEnsembleTrainer: member %zu sets rf_breiman_leaves=true with unsupported honest=true.", k);
        }
        if (ms.config.linear_tree) {
          Log::Fatal(
              "CUDAEnsembleTrainer: member %zu sets rf_breiman_leaves=true with unsupported linear_tree=true.", k);
        }
        for (const int8_t mc : ms.config.monotone_constraints) {
          if (mc != 0) {
            Log::Fatal(
                "CUDAEnsembleTrainer: member %zu sets rf_breiman_leaves=true with unsupported monotone_constraints.", k);
          }
        }
      }
    }
    if (ms.config.boosting == "dart") {
      ms.is_dart = true;
      ms.dart_rng = Random(ms.config.drop_seed);
      ms.dart_sum_weight = 0.0;
      ms.dart_shrinkage_rate = ms.config.learning_rate;
    }
    if (ms.config.linear_tree || ms.config.bagging_by_query || ms.config.num_gpu > 1 ||
        ms.config.data_sample_strategy != "bagging" || ms.config.reg_sqrt ||
        ms.config.tree_mode == "vector_leaf" || ms.config.era_split_mode != "none" ||
        ms.config.nesterov || ms.config.pgbm_leaf_variance || ms.config.langevin ||
        ms.config.feature_neutral_lambda > 0.0 ||
        ms.config.model_shrink_rate > 0.0 ||
        !ms.config.forcedsplits_filename.empty() ||
        std::fabs(ms.config.pos_bagging_fraction - 1.0) > kEpsilon ||
        std::fabs(ms.config.neg_bagging_fraction - 1.0) > kEpsilon) {
      Log::Fatal("CUDAEnsembleTrainer: member %zu sets an unsupported override "
                 "(linear_tree/vector_leaf/era_split/nesterov/pgbm_leaf_variance/bagging_by_query/num_gpu>1/goss/mvs/langevin/model_shrink_rate/reg_sqrt/pos_or_neg_bagging_fraction/forcedsplits).",
                 k);
    }
    if (soft_labels_) {
      CheckSoftLabelMemberConfig(ms.config, "CUDAEnsembleTrainer", static_cast<int>(k));
    } else if (obj_kind_ == ObjKind::kBinary) {
      if (!(ms.config.sigmoid > 0.0)) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu sigmoid %g must be > 0.", k, ms.config.sigmoid);
      }
      if (!std::isfinite(ms.config.focal_gamma) || ms.config.focal_gamma < 0.0 || ms.config.focal_gamma > 50.0) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu focal_gamma %g must be finite and in [0, 50].",
                   k, ms.config.focal_gamma);
      }
      if (!std::isfinite(ms.config.asl_gamma_neg) || ms.config.asl_gamma_neg < 0.0 || ms.config.asl_gamma_neg > 50.0) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu asl_gamma_neg %g must be finite and in [0, 50].",
                   k, ms.config.asl_gamma_neg);
      }
      if (!std::isfinite(ms.config.binary_pos_margin) || ms.config.binary_pos_margin < 0.0 ||
          ms.config.binary_pos_margin > 50.0) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu binary_pos_margin %g must be finite and in [0, 50].",
                   k, ms.config.binary_pos_margin);
      }
      if (ms.config.focal_alpha >= 0.0 && (ms.config.focal_alpha <= 0.0 || ms.config.focal_alpha >= 1.0)) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu focal_alpha %g must be in (0, 1) or negative.",
                   k, ms.config.focal_alpha);
      }
      if (ms.config.is_unbalance && std::fabs(ms.config.scale_pos_weight - 1.0) > 1e-6) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu cannot set is_unbalance and scale_pos_weight together.", k);
      }
      if (ms.config.focal_alpha >= 0.0 &&
          (ms.config.is_unbalance || std::fabs(ms.config.scale_pos_weight - 1.0) > 1e-6)) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu cannot set focal_alpha with is_unbalance or scale_pos_weight.", k);
      }
    }
    if (members[k].fold_id < -1 || members[k].fold_id > 255 || (members[k].fold_id >= 0 && !has_fold_masks_)) {
      Log::Fatal("CUDAEnsembleTrainer: member %zu fold_id %d must be -1, or in [0, 255] with fold_ids given.", k,
                 members[k].fold_id);
    }
    if (members[k].train_start >= 0 || members[k].train_end >= 0) {
      if (members[k].train_start < 0 || members[k].train_end <= members[k].train_start ||
          members[k].train_end > num_data_) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu invalid explicit train range [%d, %d) for num_data=%d.",
                   k, members[k].train_start, members[k].train_end, num_data_);
      }
      if (members[k].row_policy != RowMultPolicy::kFoldMask) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu explicit train range [%d, %d) requires row_policy=kFoldMask.",
                   k, members[k].train_start, members[k].train_end);
      }
    }
    switch (members[k].row_policy) {
      case RowMultPolicy::kAll:
      case RowMultPolicy::kBootstrap:
        break;
      case RowMultPolicy::kSubsample:
        if (!(members[k].row_param > 0.0 && members[k].row_param <= 1.0)) {
          Log::Fatal("CUDAEnsembleTrainer: member %zu Subsample fraction must be in (0, 1], got %g.",
                     k, members[k].row_param);
        }
        break;
      case RowMultPolicy::kFoldMask:
        if (!has_fold_masks_ || members[k].fold_id < 0 || members[k].fold_id > 255) {
          Log::Fatal("CUDAEnsembleTrainer: member %zu kFoldMask requires fold_ids and fold_id in [0, 255].", k);
        }
        break;
      case RowMultPolicy::kBalancedRUS:
      case RowMultPolicy::kBalancedROS:
      case RowMultPolicy::kBalancedRUSDynamic:
        if (obj_kind_ != ObjKind::kBinary || soft_labels_) {
          Log::Fatal("CUDAEnsembleTrainer: BalancedRUS / BalancedROS require binary or focal objective.");
        }
        if (!std::isfinite(members[k].row_param)) {
          Log::Fatal("CUDAEnsembleTrainer: member %zu BalancedRUS/ROS ratio must be finite (<= 0 for auto), got %g.",
                     k, members[k].row_param);
        }
        break;
      default:
        Log::Fatal("CUDAEnsembleTrainer: unknown RowMultPolicy %d for member %zu.",
                   static_cast<int>(members[k].row_policy), k);
    }
    if (members[k].valid_metric_kind >= 0) {
      if (members[k].valid_metric_kind < static_cast<int>(EnsembleValidMetricKind::kL2) ||
          members[k].valid_metric_kind > static_cast<int>(EnsembleValidMetricKind::kCrossEntropy)) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu invalid valid_metric_kind %d.", k, members[k].valid_metric_kind);
      }
      if (!IsValidMetricKindForObjective(members[k].valid_metric_kind, static_cast<int>(obj_kind_), soft_labels_)) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu valid_metric_kind %d incompatible with ensemble objective.",
                   k, members[k].valid_metric_kind);
      }
    }
    GBDT::CheckTreesPerGradient(ms.config);
    if (ms.config.oob_early_stopping_window > 0) {
      Log::Fatal("CUDAEnsembleTrainer: member %zu: oob_early_stopping_window > 0 is not supported in ensemble training", k);
    }
    ms.learning_rate = ms.is_rf ? 1.0 : BatchedShrinkage(ms.config.learning_rate, ms.config.trees_per_gradient);
    members_.push_back(std::move(m_ptr));
  }

  size_t num_dart_members = 0;
  for (const auto& m : members_) {
    if (m->is_dart) {
      ++num_dart_members;
    }
  }
  if (num_dart_members > 0) {
    size_t avail_vram_now = 0, raw_vram_now = 0, total_vram_now = 0;
    CUDASUCCESS_OR_FATAL(QueryAvailableGPUMemory(&avail_vram_now, &total_vram_now, &raw_vram_now));
    LogMemorySnapshot("dart", raw_vram_now);
    const size_t dart_pool_cap = std::min<size_t>(512ULL << 20, avail_vram_now / 8);
    const size_t dart_budget = std::min<size_t>(256ULL << 20, dart_pool_cap / num_dart_members);
    for (auto& m : members_) {
      if (m->is_dart) {
        m->dart_cache.reset(new CUDADartLeafCache());
        m->dart_cache->Init(num_data_, dart_budget);
      }
    }
  }

  InitMembers(fold_ids, base_row_mult, base_exempt_fold);

  bool any_mult_gt1 = false;
  for (const auto& m : members_) {
    if (m->has_mult_gt1) {
      any_mult_gt1 = true;
      break;
    }
  }
  is_constant_hessian_ = (force_constant_hessian_ >= 0)
                             ? (force_constant_hessian_ != 0)
                             : ((obj_kind_ == ObjKind::kRegressionL2) && !has_dataset_weights_ && !any_mult_gt1);

  for (size_t k = 0; k < members_.size(); ++k) {
    if (!members_[k]->spec.allowed_features.empty()) {
      any_member_has_mask_ = true;
      break;
    }
  }
  if (shared_feature_sampling_) {
    bool same_allowed_mask = true;
    const auto& first_mask = members_[0]->spec.allowed_features;
    for (size_t k = 1; k < members_.size(); ++k) {
      if (members_[k]->spec.allowed_features != first_mask) {
        same_allowed_mask = false;
        break;
      }
    }
    if (!same_allowed_mask) {
      Log::Warning("CUDAEnsembleTrainer: disabling shared_feature_sampling because members use heterogeneous feature masks.");
      shared_feature_sampling_ = false;
    } else {
      shared_col_sampler_.reset(new ColSampler(&base_config_));
      shared_col_sampler_->SetTrainingData(train_data_);
      if (!first_mask.empty()) {
        shared_col_sampler_->SetAllowedFeatures(first_mask);
      }
    }
  }

  // Pinned buffers for bag metadata ([2*w] = active_cnt, [2*w+1] = first_active) and metric reductions.
  CUDASUCCESS_OR_FATAL(AllocatePinnedHost(reinterpret_cast<void**>(&pinned_bag_meta_),
                                     sizeof(data_size_t) * 2 * static_cast<size_t>(kMaxConcurrentSlots),
                                     cudaHostAllocMapped));
  CUDASUCCESS_OR_FATAL(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped_bag_meta_dev_),
                                                pinned_bag_meta_, 0));
  cuda_metric_buf_.Resize(members_.size());
  cuda_loss_block_sums_.Resize(static_cast<size_t>(kMaxConcurrentSlots) * kEnsembleSumBlocks);
  CUDASUCCESS_OR_FATAL(AllocatePinnedHost(reinterpret_cast<void**>(&pinned_metric_sums_),
                                     sizeof(double) * members_.size()));
}

CUDAEnsembleTrainer::~CUDAEnsembleTrainer() {
  // Never throw from a destructor: stack unwinding after an earlier CUDA error must not terminate.
  (void)cudaSetDevice(gpu_device_id_);
  (void)SynchronizeCUDADeviceNoThrow();
  for (auto& staging : slot_score_staging_) {
    staging.Release();
  }
  for (CUDASingleGPUTreeLearner* slot : slots_) {
    if (slot != nullptr) {
      slot->DisableMulticlassStreamNoThrow();
    }
  }
  for (cudaEvent_t ev : slot_bag_done_events_) {
    if (ev != nullptr) {
      (void)cudaEventDestroy(ev);
    }
  }
  for (cudaEvent_t ev : slot_metric_done_events_) {
    if (ev != nullptr) {
      (void)cudaEventDestroy(ev);
    }
  }
  for (cudaEvent_t ev : slot_mc_done_events_) {
    if (ev != nullptr) {
      (void)cudaEventDestroy(ev);
    }
  }
  for (cudaEvent_t ev : mc_grad_ready_events_) {
    if (ev != nullptr) {
      (void)cudaEventDestroy(ev);
    }
  }
  for (cudaEvent_t ev : mc_member_done_events_) {
    if (ev != nullptr) {
      (void)cudaEventDestroy(ev);
    }
  }
  if (pinned_bag_meta_ != nullptr) {
    (void)FreePinnedHost(pinned_bag_meta_);
  }
  if (pinned_metric_sums_ != nullptr) {
    (void)FreePinnedHost(pinned_metric_sums_);
  }
}

void CUDAEnsembleTrainer::FinalizeMemberStatsAndInitScore(MemberState* m,
                                                          const EnsembleMemberInitStats& st) const {
  m->has_mult_gt1 = (st.has_gt1 != 0u);

  if (soft_labels_) {
    // CrossEntropy::BoostFromScore on the member's rows; no classes, so no label weights and no prior shift.
    if (!(st.sum_w > 0.0)) {
      Log::Fatal("CUDAEnsembleTrainer: the training rows of a member have a zero sum of weights");
    }
    m->need_train = true;
    double pavg = st.sum_l / st.sum_w;
    pavg = std::min(pavg, 1.0 - static_cast<double>(kEpsilon));
    pavg = std::max(pavg, static_cast<double>(kEpsilon));
    m->train_prior = pavg;
    m->val_score_offset = 0.0;
    m->auto_init_score = std::log(pavg / (1.0 - pavg));
    m->init_score = m->config.boost_from_average ? m->auto_init_score : 0.0;
    return;
  }

  if (obj_kind_ == ObjKind::kBinary) {
    const data_size_t cnt_pos = static_cast<data_size_t>(st.cnt_pos);
    const data_size_t cnt_neg = static_cast<data_size_t>(st.cnt_neg);
    m->need_train = (cnt_pos > 0 && cnt_neg > 0);
    const int64_t pos_wpos = static_cast<int64_t>(st.cnt_pos_wpos);
    const int64_t tot_wpos = pos_wpos + static_cast<int64_t>(st.cnt_neg_wpos);
    m->rare_binary_labels = IsRareBinaryClassFromCounts(pos_wpos, tot_wpos) ? 1 : 0;
    ComputeBinaryLabelWeights(
        m->config.is_unbalance, static_cast<double>(m->config.scale_pos_weight),
        static_cast<double>(m->config.focal_alpha), cnt_pos, cnt_neg,
        &m->label_w_pos, &m->label_w_neg);

    if (st.sum_w <= 0.0) {
      m->train_prior = 0.5;
      m->init_score = 0.0;
      m->val_score_offset = 0.0;
      return;
    }
    double pavg = m->is_dynamic_rus ? m->rus_expected_prior : (st.sum_l / st.sum_w);
    pavg = std::min(pavg, 1.0 - static_cast<double>(kEpsilon));
    pavg = std::max(pavg, static_cast<double>(kEpsilon));
    m->train_prior = pavg;

    // Effective positive prior induced by both resampling (RUS/ROS) and class weighting (is_unbalance/scale_pos_weight).
    double eff_prior = pavg;
    if (m->config.focal_alpha < 0.0 && (m->label_w_pos != 1.0 || m->label_w_neg != 1.0)) {
      const double wp = m->label_w_pos * pavg;
      const double wn = m->label_w_neg * (1.0 - pavg);
      if (wp + wn > 0.0) {
        eff_prior = wp / (wp + wn);
      }
    }
    const double true_prior = (m->unresampled_train_prior > 0.0 && m->unresampled_train_prior < 1.0)
                                  ? m->unresampled_train_prior
                                  : pavg;
    const double sig = static_cast<double>(m->config.sigmoid);
    const bool has_asym = (m->config.asl_gamma_neg > 0.0 || m->config.binary_pos_margin > 0.0);
    if (has_asym) {
      const double u_asym = BinaryLogloss::SolveAsymmetricInitScore(
          pavg, 1.0 - pavg, m->label_w_pos, m->label_w_neg, sig,
          static_cast<double>(m->config.focal_gamma),
          static_cast<double>(m->config.asl_gamma_neg),
          static_cast<double>(m->config.binary_pos_margin));
      const double pt_clamped = std::min(1.0 - static_cast<double>(kEpsilon),
                                         std::max(static_cast<double>(kEpsilon), true_prior));
      const double u_true = std::log(pt_clamped / (1.0 - pt_clamped)) / sig;
      m->val_score_offset = u_true - u_asym;
      m->init_score = m->config.boost_from_average ? u_asym : 0.0;
    } else {
      m->val_score_offset = ComputePriorOddsOffset(true_prior, eff_prior, sig);
      if (!m->config.boost_from_average) {
        m->init_score = 0.0;
      } else if (m->config.focal_gamma > 0.0 || m->config.focal_alpha >= 0.0) {
        m->init_score = BinaryLogloss::SolveFocalInitScore(
            pavg, 1.0 - pavg, m->label_w_pos, m->label_w_neg,
            sig, static_cast<double>(m->config.focal_gamma));
      } else {
        m->init_score = std::log(pavg / (1.0 - pavg)) / sig;
      }
    }
    return;
  }

  if (obj_kind_ == ObjKind::kMulticlass || obj_kind_ == ObjKind::kRanking) {
    m->need_train = true;
    m->train_prior = 0.0;
    m->val_score_offset = 0.0;
    m->init_score = 0.0;
    return;
  }

  m->need_train = true;
  m->train_prior = 0.0;
  m->val_score_offset = 0.0;
  if (!m->config.boost_from_average || st.sum_w <= 0.0) {
    m->init_score = 0.0;
  } else {
    m->init_score = st.sum_l / st.sum_w;
  }
}

double CUDAEnsembleTrainer::ComputeMemberRankingNDCGSum(const MemberState& m,
                                                        const int slot_idx,
                                                        cudaStream_t stream) {
  if (!IsCVMember(m) || m.valid_cnt <= 0 || m.valid_indices_ptr == nullptr) {
    return 0.0;
  }
  const size_t fid = static_cast<size_t>(m.spec.fold_id);
  if (fid >= fold_valid_queries_.size() || fold_valid_queries_[fid].empty()) {
    return 0.0;
  }
  const size_t n_val = static_cast<size_t>(m.valid_cnt);
  if (slot_valid_scores_dev_[slot_idx].Size() < n_val) {
    slot_valid_scores_dev_[slot_idx].ResizeDiscard(n_val);
  }
  if (slot_valid_scores_host_[slot_idx].size() < n_val) {
    slot_valid_scores_host_[slot_idx].resize(n_val);
  }
  EnsembleLaunchGatherDouble(m.cuda_scores.RawDataReadOnly(), m.valid_indices_ptr,
                             m.valid_cnt, slot_valid_scores_dev_[slot_idx].RawData(), stream);
  CopyFromCUDADeviceToHostAsync<double>(
      slot_valid_scores_host_[slot_idx].data(), slot_valid_scores_dev_[slot_idx].RawDataReadOnly(),
      n_val, stream, __FILE__, __LINE__);
  SynchronizeCUDAStream(stream, __FILE__, __LINE__);

  const label_t* host_labels = train_data_->metadata().label();
  const data_size_t* q_bounds = train_data_->metadata().query_boundaries();
  const label_t* q_weights = train_data_->metadata().query_weights();
  const double* h_scores = slot_valid_scores_host_[slot_idx].data();
  const std::vector<data_size_t> eval_vec = {static_cast<data_size_t>(ranking_eval_at_)};
  std::vector<DCGCalculator::ScoreIndex> dcg_ws;
  double ndcg_sum = 0.0;
  size_t off = 0;
  for (const data_size_t q : fold_valid_queries_[fid]) {
    const data_size_t q_start = q_bounds[q];
    const data_size_t q_cnt = q_bounds[q + 1] - q_start;
    const double qw = (q_weights != nullptr) ? static_cast<double>(q_weights[q]) : 1.0;
    const double inv_max = ranking_inv_max_dcgs_[static_cast<size_t>(q)];
    if (inv_max <= 0.0) {
      ndcg_sum += qw;
    } else if (q_cnt > 0) {
      double dcg = 0.0;
      DCGCalculator::CalDCG(eval_vec, host_labels + q_start, h_scores + off, q_cnt, &dcg, &dcg_ws,
                            &ranking_label_gain_);
      ndcg_sum += (dcg * inv_max) * qw;
    }
    off += static_cast<size_t>(q_cnt);
  }
  CHECK_EQ(off, n_val);
  return ndcg_sum;
}

double CUDAEnsembleTrainer::ComputeMemberBinaryRankingMetric(const MemberState& m,
                                                             const int slot_idx,
                                                             cudaStream_t stream,
                                                             const bool compute_ap) {
  if (!IsCVMember(m) || m.valid_cnt <= 0 || m.valid_indices_ptr == nullptr) {
    return compute_ap ? 0.0 : 1.0;
  }
  const size_t fid = static_cast<size_t>(m.spec.fold_id);
  if (fid >= host_fold_valid_rows_.size() || host_fold_valid_rows_[fid].empty()) {
    return compute_ap ? 0.0 : 1.0;
  }
  const label_t* d_w = has_dataset_weights_ ? cuda_weights_.RawDataReadOnly() : nullptr;
  bool had_nonfinite = false;
  const double gpu_val = slot_binary_rank_ws_[static_cast<size_t>(slot_idx)]->EvalBinary(
      m.cuda_scores.RawDataReadOnly(), cuda_labels_.RawDataReadOnly(), d_w,
      m.valid_indices_ptr, /*scores_indexed=*/true,
      m.valid_cnt, fold_valid_wsums_[fid], compute_ap, stream, &had_nonfinite,
      /*zero_pos_is_zero=*/compute_ap, /*reject_nonfinite=*/true, /*clamp_perfect_ap=*/compute_ap);
  if (!had_nonfinite) {
    return gpu_val;
  }
  // Any non-finite score (NaN or +/-Inf) returns NaN, matching ComputeBinaryAveragePrecision / ComputeBinaryAUC.
  return std::numeric_limits<double>::quiet_NaN();
}

void CUDAEnsembleTrainer::InitMembers(const uint8_t* fold_ids,
                                      const uint8_t* base_row_mult,
                                      const uint8_t* base_exempt_fold) {
  // 1. Build deduplicated held-out fold validation index lists & weight sums ONCE per unique fold_id.
  host_fold_valid_rows_.clear();
  cuda_fold_valid_indices_.clear();
  fold_valid_wsums_.clear();
  fold_valid_queries_.clear();
  cuda_fold_valid_query_meta_.clear();
  cuda_ranking_label_gain_.Clear();
  cuda_ranking_discount_.Clear();
  max_valid_q_cnt_ = 0;
  max_fold_valid_cnt_ = 0;
  max_fold_queries_ = 0;
  use_gpu_ranking_ndcg_ = false;
  est_ranking_obj_bytes_ = 0;
  if (has_fold_masks_) {
    std::array<bool, 256> fold_used{};
    int max_fid = -1;
    for (size_t k = 0; k < members_.size(); ++k) {
      if (IsCVMember(*members_[k])) {
        const int fid = members_[k]->spec.fold_id;
        fold_used[static_cast<size_t>(fid)] = true;
        max_fid = std::max(max_fid, fid);
      }
    }
    if (max_fid >= 0) {
      const size_t n_fids = static_cast<size_t>(max_fid + 1);
      host_fold_valid_rows_.resize(n_fids);
      cuda_fold_valid_indices_.resize(n_fids);
      fold_valid_wsums_.assign(n_fids, 0.0);
      const label_t* dweights = train_data_->metadata().weights();
      for (data_size_t i = 0; i < num_data_; ++i) {
        const uint8_t f = fold_ids[i];
        if (f <= static_cast<uint8_t>(max_fid) && fold_used[f]) {
          host_fold_valid_rows_[f].push_back(i);
          fold_valid_wsums_[f] += (dweights != nullptr) ? static_cast<double>(dweights[i]) : 1.0;
        }
      }
      for (size_t f = 0; f < n_fids; ++f) {
        if (!host_fold_valid_rows_[f].empty()) {
          cuda_fold_valid_indices_[f].Resize(host_fold_valid_rows_[f].size());
          CopyFromHostToCUDADevice<data_size_t>(
              cuda_fold_valid_indices_[f].RawData(), host_fold_valid_rows_[f].data(),
              host_fold_valid_rows_[f].size(), __FILE__, __LINE__);
        }
      }
    }
  }

  // Validate explicit train ranges against fold validation rows (zero leakage) and ranking query integrity.
  for (size_t k = 0; k < members_.size(); ++k) {
    const MemberState& m = *members_[k];
    if (HasExplicitTrainRange(m) && IsCVMember(m)) {
      const size_t fid = static_cast<size_t>(m.spec.fold_id);
      if (fid < host_fold_valid_rows_.size()) {
        for (const data_size_t vr : host_fold_valid_rows_[fid]) {
          if (vr >= m.spec.train_start && vr < m.spec.train_end) {
            Log::Fatal("CUDAEnsembleTrainer: member %zu validation row %d overlaps explicit train range [%d, %d).",
                       k, vr, m.spec.train_start, m.spec.train_end);
          }
        }
      }
    }
  }

  if (obj_kind_ == ObjKind::kRanking) {
    const Metadata& meta = train_data_->metadata();
    const data_size_t num_queries = meta.num_queries();
    const data_size_t* q_bounds = meta.query_boundaries();
    const label_t* q_weights = meta.query_weights();
    const label_t* h_labels = meta.label();
    std::vector<data_size_t> eval_at = base_config_.eval_at;
    std::vector<double> label_gain = base_config_.label_gain;
    if (has_fold_masks_ && eval_at.size() != 1) {
      Log::Fatal("CUDAEnsembleTrainer: ranking CV requires a single eval_at cutoff (got %zu).", eval_at.size());
    }
    DCGCalculator::DefaultEvalAt(&eval_at);
    DCGCalculator::DefaultLabelGain(&label_gain);
    for (size_t k = 0; k < members_.size(); ++k) {
      const MemberState& m = *members_[k];
      std::vector<data_size_t> m_eval_at = m.config.eval_at;
      std::vector<double> m_label_gain = m.config.label_gain;
      DCGCalculator::DefaultEvalAt(&m_eval_at);
      DCGCalculator::DefaultLabelGain(&m_label_gain);
      if (m_eval_at != eval_at) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu eval_at must match base eval_at for ranking.", k);
      }
      if (m_label_gain != label_gain) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu label_gain must match base label_gain for ranking.", k);
      }
    }
    if (has_fold_masks_ && !host_fold_valid_rows_.empty()) {
      DCGCalculator::Init(label_gain);
      DCGCalculator::CheckMetadata(meta, num_queries);
      DCGCalculator::CheckLabel(h_labels, num_data_, &label_gain);
      ranking_label_gain_ = label_gain;
      ranking_eval_at_ = static_cast<int>(eval_at[0]);
      const std::vector<data_size_t> single_eval = {static_cast<data_size_t>(ranking_eval_at_)};

      ranking_inv_max_dcgs_.assign(static_cast<size_t>(num_queries), 0.0);
      std::vector<double> tmp_max_dcg(1, 0.0);
      for (data_size_t q = 0; q < num_queries; ++q) {
        const data_size_t q_start = q_bounds[q];
        const data_size_t q_cnt = q_bounds[q + 1] - q_start;
        DCGCalculator::CalMaxDCG(single_eval, h_labels + q_start, q_cnt, &tmp_max_dcg, &label_gain);
        ranking_inv_max_dcgs_[static_cast<size_t>(q)] = (tmp_max_dcg[0] > 0.0) ? (1.0 / tmp_max_dcg[0]) : -1.0;
      }

      const size_t n_fids = host_fold_valid_rows_.size();
      fold_valid_queries_.resize(n_fids);
      cuda_fold_valid_query_meta_.resize(n_fids);
      fold_valid_wsums_.assign(n_fids, 0.0);
      for (data_size_t q = 0; q < num_queries; ++q) {
        const data_size_t q_start = q_bounds[q];
        const data_size_t q_end = q_bounds[q + 1];
        if (q_end <= q_start) {
          continue;
        }
        const uint8_t q_fid = fold_ids[q_start];
        for (data_size_t r = q_start + 1; r < q_end; ++r) {
          if (fold_ids[r] != q_fid) {
            Log::Fatal("CUDAEnsembleTrainer: ranking fold_ids split query %d across multiple folds "
                       "(use query-grouped folds such as GroupKFold or query-aligned TimeSeriesSplit).", q);
          }
        }
        if (static_cast<size_t>(q_fid) < n_fids && !host_fold_valid_rows_[q_fid].empty()) {
          fold_valid_queries_[q_fid].push_back(q);
          fold_valid_wsums_[q_fid] += (q_weights != nullptr) ? static_cast<double>(q_weights[q]) : 1.0;
          max_valid_q_cnt_ = std::max(max_valid_q_cnt_, q_end - q_start);
        }
      }
      for (size_t f = 0; f < n_fids; ++f) {
        max_fold_valid_cnt_ = std::max(max_fold_valid_cnt_, static_cast<data_size_t>(host_fold_valid_rows_[f].size()));
        max_fold_queries_ = std::max(max_fold_queries_, static_cast<data_size_t>(fold_valid_queries_[f].size()));
      }
      // Upload deduplicated per-fold validation query metadata and DCG lookup tables ONCE for GPU-native NDCG.
      constexpr data_size_t kMaxDiscountPos = 10000;
      const data_size_t discount_len = std::min<data_size_t>(
          static_cast<data_size_t>(ranking_eval_at_), std::min(max_valid_q_cnt_, kMaxDiscountPos));
      if (max_valid_q_cnt_ > 0 && discount_len > 0 &&
          (max_valid_q_cnt_ <= 2048 || ranking_eval_at_ <= 64) &&
          ranking_eval_at_ <= static_cast<int>(kMaxDiscountPos)) {
        use_gpu_ranking_ndcg_ = true;
        cuda_ranking_label_gain_.Resize(label_gain.size());
        CopyFromHostToCUDADevice<double>(
            cuda_ranking_label_gain_.RawData(), label_gain.data(), label_gain.size(), __FILE__, __LINE__);
        std::vector<double> h_discount(static_cast<size_t>(discount_len), 0.0);
        for (data_size_t p = 0; p < discount_len; ++p) {
          h_discount[static_cast<size_t>(p)] = DCGCalculator::GetDiscount(p);
        }
        cuda_ranking_discount_.Resize(h_discount.size());
        CopyFromHostToCUDADevice<double>(
            cuda_ranking_discount_.RawData(), h_discount.data(), h_discount.size(), __FILE__, __LINE__);
        for (size_t f = 0; f < n_fids; ++f) {
          const auto& fq = fold_valid_queries_[f];
          if (fq.empty()) {
            continue;
          }
          std::vector<RankingValidQueryMeta> h_meta(fq.size());
          for (size_t qi = 0; qi < fq.size(); ++qi) {
            const data_size_t q = fq[qi];
            h_meta[qi].start = q_bounds[q];
            h_meta[qi].count = q_bounds[q + 1] - q_bounds[q];
            h_meta[qi].weight = (q_weights != nullptr) ? static_cast<double>(q_weights[q]) : 1.0;
            h_meta[qi].inv_max_dcg = ranking_inv_max_dcgs_[static_cast<size_t>(q)];
          }
          cuda_fold_valid_query_meta_[f].Resize(h_meta.size());
          CopyFromHostToCUDADevice<RankingValidQueryMeta>(
              cuda_fold_valid_query_meta_[f].RawData(), h_meta.data(), h_meta.size(), __FILE__, __LINE__);
        }
      }
    }
    // Validate explicit training ranges align with query boundaries (unconditionally, even without fold_ids):
    // any query overlapping [train_start, train_end) must be wholly contained within it.
    data_size_t max_train_q_cnt = 0;
    for (data_size_t q = 0; q < num_queries; ++q) {
      max_train_q_cnt = std::max(max_train_q_cnt, q_bounds[q + 1] - q_bounds[q]);
    }
    for (size_t k = 0; k < members_.size(); ++k) {
      const MemberState& m = *members_[k];
      if (!HasExplicitTrainRange(m)) {
        continue;
      }
      for (data_size_t q = 0; q < num_queries; ++q) {
        const data_size_t q_start = q_bounds[q];
        const data_size_t q_end = q_bounds[q + 1];
        if (q_end <= q_start) continue;
        const bool overlaps = (q_start < m.spec.train_end && q_end > m.spec.train_start);
        const bool contained = (q_start >= m.spec.train_start && q_end <= m.spec.train_end);
        if (overlaps && !contained) {
          Log::Fatal("CUDAEnsembleTrainer: member %zu explicit train range [%d, %d) splits ranking query %d [%d, %d).",
                     k, m.spec.train_start, m.spec.train_end, q, q_start, q_end);
        }
      }
    }
    // Estimate per-member ranking objective VRAM so EnsureSlots() accounts for it in VRAM budgeting
    // before choosing S; validate member objective type up front and defer GPU allocation until Train().
    const size_t large_q_idx_bytes = (max_train_q_cnt > 2048) ? static_cast<size_t>(num_data_) * sizeof(int) : 0ULL;
    const size_t pos_bytes = (meta.positions() != nullptr) ? static_cast<size_t>(num_data_) * sizeof(double) : 0ULL;
    for (size_t k = 0; k < members_.size(); ++k) {
      const MemberState& m = *members_[k];
      size_t obj_bytes = 0ULL;
      if (m.config.objective == std::string("lambdarank")) {
        // sigmoid table (1M doubles = 8 MiB) + inverse_max_dcgs + discount table + optional >2048 sort indices + positions
        obj_bytes = large_q_idx_bytes + pos_bytes +
                    (size_t{8} << 20) + static_cast<size_t>(num_queries) * sizeof(double) + (80ULL << 10);
      } else if (m.config.objective == std::string("rank_xendcg") || m.config.objective == std::string("xe_ndcg") ||
                 m.config.objective == std::string("xe_ndcg_mart") || m.config.objective == std::string("xendcg")) {
        // CUDARankXENDCG allocates cuda_params_buffer_ (num_data doubles) only when max query length > 2048.
        const size_t xendcg_params_bytes =
            (max_train_q_cnt > 2048) ? static_cast<size_t>(num_data_) * sizeof(double) : 0ULL;
        obj_bytes = xendcg_params_bytes + static_cast<size_t>(num_queries) * sizeof(uint32_t);
      } else if (m.config.objective == std::string("query_softmax") || m.config.objective == std::string("querysmax") ||
                 m.config.objective == std::string("query_smax") || m.config.objective == std::string("listnet")) {
        const size_t qsm_exp_bytes =
            (max_train_q_cnt > 2048) ? static_cast<size_t>(num_data_) * sizeof(double) : 0ULL;
        obj_bytes = qsm_exp_bytes;
      } else if (m.config.objective == std::string("yetirank") || m.config.objective == std::string("yeti_rank")) {
        const size_t yr_acc_bytes =
            (max_train_q_cnt > 1024) ? 2ULL * static_cast<size_t>(num_data_) * sizeof(double) : 0ULL;
        const size_t yr_pert_bytes =
            (max_train_q_cnt > 2048) ? (static_cast<size_t>(num_data_) * sizeof(double) +
                                        static_cast<size_t>(num_queries) * sizeof(uint8_t)) : 0ULL;
        obj_bytes = large_q_idx_bytes + yr_acc_bytes + yr_pert_bytes +
                    static_cast<size_t>(num_queries) * sizeof(uint32_t) +
                    static_cast<size_t>(std::max<data_size_t>(1, max_train_q_cnt)) * sizeof(double);
      } else {
        Log::Fatal("CUDAEnsembleTrainer: unsupported ranking objective '%s'.", m.config.objective.c_str());
      }
      est_ranking_obj_bytes_ = std::max(est_ranking_obj_bytes_, obj_bytes);
    }
  }

  // 2. Per-fold binary class counts in ONE OpenMP O(N) pass (both unmasked and base_row_mult-masked,
  //    respecting CV-clean base_exempt_fold). Used for RUS/ROS/DynamicRUS rates and calibrated ES offsets.
  bool need_class_counts = false;
  if (obj_kind_ == ObjKind::kBinary && !soft_labels_) {
    for (size_t k = 0; k < members_.size(); ++k) {
      const auto pol = members_[k]->spec.row_policy;
      if (pol == RowMultPolicy::kBalancedRUS || pol == RowMultPolicy::kBalancedROS ||
          pol == RowMultPolicy::kBalancedRUSDynamic || IsCVMember(*members_[k])) {
        need_class_counts = true;
        break;
      }
    }
  }
  std::unique_ptr<FoldClassCounts> class_counts;
  if (need_class_counts) {
    class_counts.reset(new FoldClassCounts(
        train_data_->metadata().label(), num_data_, base_row_mult,
        has_fold_masks_ ? fold_ids : nullptr,
        has_base_exempt_fold_ ? base_exempt_fold : nullptr,
        train_data_->metadata().weights()));
  }

  // Deduplicated static fold-mask buffers & single-sync batched compaction/stats reduction.
  fold_row_mult_.clear();
  fold_static_indices_.clear();
  fold_base_row_mult_.clear();
  fold_base_static_indices_.clear();
  base_all_static_indices_.Clear();

  const size_t n_fids_alloc = host_fold_valid_rows_.size();
  std::vector<int> fold_plain_slot(n_fids_alloc, -1);
  std::vector<int> fold_base_slot(n_fids_alloc, -1);
  if (n_fids_alloc > 0) {
    fold_row_mult_.resize(n_fids_alloc);
    fold_static_indices_.resize(n_fids_alloc);
    fold_base_row_mult_.resize(n_fids_alloc);
    fold_base_static_indices_.resize(n_fids_alloc);
  }
  int all_plain_slot = -1;
  int all_base_slot = -1;

  // Assign every member a stat/compaction slot index (shared for identical fold/base masks, unique otherwise).
  const size_t K = members_.size();
  std::vector<int> member_stat_slot(K, -1);
  std::vector<bool> member_is_unique(K, false);
  int num_stat_slots = 0;

  for (size_t k = 0; k < K; ++k) {
    MemberState& m = *members_[k];
    const bool use_base = has_base_row_mult_ && m.spec.apply_base_row_mult;
    const bool is_cv = IsCVMember(m);
    const auto pol = m.spec.row_policy;
    if (HasExplicitTrainRange(m)) {
      member_is_unique[k] = true;
      member_stat_slot[k] = num_stat_slots++;
    } else if ((pol == RowMultPolicy::kFoldMask || pol == RowMultPolicy::kBalancedRUSDynamic) && is_cv) {
      const size_t fid = static_cast<size_t>(m.spec.fold_id);
      int& slot_ref = use_base ? fold_base_slot[fid] : fold_plain_slot[fid];
      if (slot_ref < 0) {
        slot_ref = num_stat_slots++;
      }
      member_stat_slot[k] = slot_ref;
    } else if ((pol == RowMultPolicy::kAll || pol == RowMultPolicy::kBalancedRUSDynamic) && !is_cv) {
      int& slot_ref = use_base ? all_base_slot : all_plain_slot;
      if (slot_ref < 0) {
        slot_ref = num_stat_slots++;
      }
      member_stat_slot[k] = slot_ref;
    } else {
      member_is_unique[k] = true;
      member_stat_slot[k] = num_stat_slots++;
    }
  }

  // Validate ALL multiclass dataset labels up front BEFORE launching GPU class-weight reductions.
  if (obj_kind_ == ObjKind::kMulticlass) {
    const label_t* host_labels = train_data_->metadata().label();
    for (data_size_t i = 0; i < num_data_; ++i) {
      const label_t lv = host_labels[i];
      if (!std::isfinite(static_cast<double>(lv)) || lv < 0.0f || lv >= static_cast<label_t>(num_class_)) {
        Log::Fatal("CUDAEnsembleTrainer: multiclass label must be in [0, %d), got %g.",
                   num_class_, static_cast<double>(lv));
      }
      const int lbl = static_cast<int>(lv);
      if (lbl < 0 || lbl >= num_class_) {
        Log::Fatal("CUDAEnsembleTrainer: multiclass label must be in [0, %d), got %g.",
                   num_class_, static_cast<double>(lv));
      }
    }
  }

  // Reusable device scratch for static row_mult compaction and batched GPU member-stats reduction.
  CUDAVector<data_size_t> init_scratch;
  CUDAVector<data_size_t> init_block_buf;
  CUDAVector<data_size_t> d_compact_meta;
  d_compact_meta.Resize(static_cast<size_t>(num_stat_slots) * 2);
  SetCUDAMemory<data_size_t>(d_compact_meta.RawData(), 0, static_cast<size_t>(num_stat_slots) * 2,
                             __FILE__, __LINE__);
  CUDAVector<EnsembleMemberInitStats> d_init_stats;
  d_init_stats.Resize(static_cast<size_t>(num_stat_slots));
  CUDAVector<double> d_class_weights;
  if (obj_kind_ == ObjKind::kMulticlass) {
    d_class_weights.Resize(static_cast<size_t>(num_stat_slots) * static_cast<size_t>(num_class_));
  }
  const label_t* d_weights_ptr = has_dataset_weights_ ? cuda_weights_.RawDataReadOnly() : nullptr;
  // Order-free exact accumulators reused across the sequential default-stream launches below.
  CUDAVector<ExactDoubleAccum> d_exact_sums;
  d_exact_sums.Resize(2);
  CUDAVector<ExactSumDigit> d_class_digits;
  if (obj_kind_ == ObjKind::kMulticlass) {
    d_class_digits.Resize(static_cast<size_t>(num_class_) * kExactSumDigits);
  }

  // Build shared masks ONCE per unique fold (plain & base-composed) and for kAll, zero intermediate host syncs!
  if (all_plain_slot >= 0) {
    EnsembleLaunchMemberRowMultStats(
        cuda_labels_.RawDataReadOnly(), d_weights_ptr, nullptr,
        num_data_, obj_kind_ == ObjKind::kBinary && !soft_labels_, d_exact_sums.RawData(),
          d_init_stats.RawData() + all_plain_slot, nullptr);
    if (obj_kind_ == ObjKind::kMulticlass) {
      EnsembleLaunchMulticlassClassWeights(
          cuda_labels_.RawDataReadOnly(), d_weights_ptr, nullptr, num_data_, num_class_,
          d_class_digits.RawData(),
          d_class_weights.RawData() + static_cast<size_t>(all_plain_slot) * static_cast<size_t>(num_class_), nullptr);
    }
  }
  if (all_base_slot >= 0) {
    base_all_static_indices_.Resize(static_cast<size_t>(num_data_));
    CUDACompactRowMultAsync(
        cuda_base_row_mult_.RawDataReadOnly(), num_data_, &init_scratch, &init_block_buf,
        base_all_static_indices_.RawData(), d_compact_meta.RawData() + 2 * all_base_slot, nullptr);
    EnsembleLaunchMemberRowMultStats(
        cuda_labels_.RawDataReadOnly(), d_weights_ptr, cuda_base_row_mult_.RawDataReadOnly(),
        num_data_, obj_kind_ == ObjKind::kBinary && !soft_labels_, d_exact_sums.RawData(),
          d_init_stats.RawData() + all_base_slot, nullptr);
    if (obj_kind_ == ObjKind::kMulticlass) {
      EnsembleLaunchMulticlassClassWeights(
          cuda_labels_.RawDataReadOnly(), d_weights_ptr, cuda_base_row_mult_.RawDataReadOnly(), num_data_, num_class_,
          d_class_digits.RawData(),
          d_class_weights.RawData() + static_cast<size_t>(all_base_slot) * static_cast<size_t>(num_class_), nullptr);
    }
  }
  for (size_t fid = 0; fid < n_fids_alloc; ++fid) {
    if (fold_plain_slot[fid] >= 0) {
      const int s_id = fold_plain_slot[fid];
      fold_row_mult_[fid].Resize(static_cast<size_t>(num_data_));
      fold_static_indices_[fid].Resize(static_cast<size_t>(num_data_));
      CUDAGenerateRowMultFoldMask(fold_row_mult_[fid].RawData(), cuda_fold_ids_.RawDataReadOnly(),
                                  num_data_, static_cast<uint8_t>(fid), nullptr);
      CUDACompactRowMultAsync(
          fold_row_mult_[fid].RawDataReadOnly(), num_data_, &init_scratch, &init_block_buf,
          fold_static_indices_[fid].RawData(), d_compact_meta.RawData() + 2 * s_id, nullptr);
      EnsembleLaunchMemberRowMultStats(
          cuda_labels_.RawDataReadOnly(), d_weights_ptr, fold_row_mult_[fid].RawDataReadOnly(),
          num_data_, obj_kind_ == ObjKind::kBinary && !soft_labels_, d_exact_sums.RawData(),
          d_init_stats.RawData() + s_id, nullptr);
      if (obj_kind_ == ObjKind::kMulticlass) {
        EnsembleLaunchMulticlassClassWeights(
            cuda_labels_.RawDataReadOnly(), d_weights_ptr, fold_row_mult_[fid].RawDataReadOnly(), num_data_, num_class_,
          d_class_digits.RawData(),
            d_class_weights.RawData() + static_cast<size_t>(s_id) * static_cast<size_t>(num_class_), nullptr);
      }
    }
    if (fold_base_slot[fid] >= 0) {
      const int s_id = fold_base_slot[fid];
      fold_base_row_mult_[fid].Resize(static_cast<size_t>(num_data_));
      fold_base_static_indices_[fid].Resize(static_cast<size_t>(num_data_));
      CUDAGenerateRowMultFoldMask(fold_base_row_mult_[fid].RawData(), cuda_fold_ids_.RawDataReadOnly(),
                                  num_data_, static_cast<uint8_t>(fid), nullptr);
      CUDAApplyFoldAndBaseRowMultInPlace(
          fold_base_row_mult_[fid].RawData(), nullptr, static_cast<int>(fid),
          cuda_base_row_mult_.RawDataReadOnly(),
          has_base_exempt_fold_ ? cuda_base_exempt_fold_.RawDataReadOnly() : nullptr,
          num_data_, nullptr);
      CUDACompactRowMultAsync(
          fold_base_row_mult_[fid].RawDataReadOnly(), num_data_, &init_scratch, &init_block_buf,
          fold_base_static_indices_[fid].RawData(), d_compact_meta.RawData() + 2 * s_id, nullptr);
      EnsembleLaunchMemberRowMultStats(
          cuda_labels_.RawDataReadOnly(), d_weights_ptr, fold_base_row_mult_[fid].RawDataReadOnly(),
          num_data_, obj_kind_ == ObjKind::kBinary && !soft_labels_, d_exact_sums.RawData(),
          d_init_stats.RawData() + s_id, nullptr);
      if (obj_kind_ == ObjKind::kMulticlass) {
        EnsembleLaunchMulticlassClassWeights(
            cuda_labels_.RawDataReadOnly(), d_weights_ptr, fold_base_row_mult_[fid].RawDataReadOnly(),
            num_data_, num_class_,
          d_class_digits.RawData(),
            d_class_weights.RawData() + static_cast<size_t>(s_id) * static_cast<size_t>(num_class_), nullptr);
      }
    }
  }

  for (size_t k = 0; k < K; ++k) {
    MemberState& m = *members_[k];
    m.col_sampler.reset(new ColSampler(&m.config));
    m.col_sampler->SetTrainingData(train_data_);
    m.saved_col_sampler_random = m.col_sampler->GetRandom();
    if (!m.spec.allowed_features.empty()) {
      const size_t expected_feats = static_cast<size_t>(train_data_->num_total_features());
      if (m.spec.allowed_features.size() != expected_feats) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu allowed_features length (%zu) != num_total_features (%zu).",
                   k, m.spec.allowed_features.size(), expected_feats);
      }
      m.col_sampler->SetAllowedFeatures(m.spec.allowed_features);
      if (m.col_sampler->valid_feature_indices().empty()) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu allowed_features excludes all valid dataset features.", k);
      }
    }

    const bool use_base = has_base_row_mult_ && m.spec.apply_base_row_mult;
    if (class_counts != nullptr) {
      if (HasExplicitTrainRange(m)) {
        const label_t* h_labels = train_data_->metadata().label();
        const label_t* h_weights = has_dataset_weights_ ? train_data_->metadata().weights() : nullptr;
        double rw_pos = 0.0;
        double rw_tot = 0.0;
        for (data_size_t row = m.spec.train_start; row < m.spec.train_end; ++row) {
          const double w = (h_weights != nullptr) ? static_cast<double>(h_weights[row]) : 1.0;
          rw_tot += w;
          if (h_labels[row] > 0.0f) {
            rw_pos += w;
          }
        }
        m.unresampled_train_prior = (rw_tot > 0.0) ? (rw_pos / rw_tot) : 0.0;
      } else {
        m.unresampled_train_prior = class_counts->UnresampledTrainingPrior(IsCVMember(m) ? m.spec.fold_id : -1);
      }
    }
    m.has_member_row_mult = (m.spec.row_policy != RowMultPolicy::kAll) || use_base || IsCVMember(m) || HasExplicitTrainRange(m);
    if (m.has_member_row_mult && m.config.trees_per_gradient > 1) {
      Log::Fatal("CUDAEnsembleTrainer: member %zu: trees_per_gradient > 1 is not supported with per-row multiplicities "
                 "(folds, member row sampling or a base row_mult).", k);
    }

    if (m.spec.row_policy == RowMultPolicy::kBalancedRUSDynamic) {
      const BinaryClassCounts cc = class_counts->TrainingCounts(IsCVMember(m) ? m.spec.fold_id : -1, use_base);
      if (cc.n_pos <= 0.0 || cc.n_neg <= 0.0) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu BalancedRUS / BalancedROS need both binary classes in its "
                   "training rows.", k);
      }
      const double ratio = ResolveBalanceRatio(m.spec.row_param, cc);
      const double n_min = cc.minority();
      const double n_maj = cc.majority();
      m.is_dynamic_rus = true;
      m.rus_pos_is_minority = cc.pos_is_minority();
      m.rus_p_maj = static_cast<float>(std::min(1.0, (n_min / ratio) / n_maj));
      const double exp_min = n_min;
      const double exp_maj = n_maj * static_cast<double>(m.rus_p_maj);
      const double exp_pos = m.rus_pos_is_minority ? exp_min : exp_maj;
      m.rus_expected_prior = (exp_min + exp_maj > 0.0) ? (exp_pos / (exp_min + exp_maj)) : 0.5;
    }

    if (!member_is_unique[k]) {
      if (IsCVMember(m)) {
        const size_t fid = static_cast<size_t>(m.spec.fold_id);
        m.row_mult_ptr = use_base ? fold_base_row_mult_[fid].RawDataReadOnly()
                                  : fold_row_mult_[fid].RawDataReadOnly();
        m.static_indices_ptr = use_base ? fold_base_static_indices_[fid].RawDataReadOnly()
                                        : fold_static_indices_[fid].RawDataReadOnly();
      } else if (use_base) {
        m.row_mult_ptr = cuda_base_row_mult_.RawDataReadOnly();
        m.static_indices_ptr = base_all_static_indices_.RawDataReadOnly();
      } else {
        m.row_mult_ptr = nullptr;
        m.static_indices_ptr = nullptr;
      }
    } else {
      const int s_id = member_stat_slot[k];
      m.d_row_mult.Resize(static_cast<size_t>(num_data_));
      if (HasExplicitTrainRange(m)) {
        EnsembleLaunchRangeRowMult(m.d_row_mult.RawData(), num_data_,
                                   m.spec.train_start, m.spec.train_end, nullptr);
        if (use_base) {
          CUDAApplyFoldAndBaseRowMultInPlace(
              m.d_row_mult.RawData(), nullptr, IsCVMember(m) ? m.spec.fold_id : -1,
              cuda_base_row_mult_.RawDataReadOnly(),
              has_base_exempt_fold_ ? cuda_base_exempt_fold_.RawDataReadOnly() : nullptr,
              num_data_, nullptr);
        }
      } else {
        switch (m.spec.row_policy) {
          case RowMultPolicy::kAll:
            CUDAGenerateRowMultAll(m.d_row_mult.RawData(), num_data_, nullptr);
            break;
          case RowMultPolicy::kSubsample:
            CUDAGenerateRowMultSubsample(m.d_row_mult.RawData(), num_data_,
                                         static_cast<float>(m.spec.row_param),
                                         m.row_mult_seed, 0u, nullptr);
            break;
          case RowMultPolicy::kBootstrap:
            CUDAGenerateRowMultBootstrap(m.d_row_mult.RawData(), num_data_,
                                         m.row_mult_seed, 0u, nullptr);
            break;
          case RowMultPolicy::kBalancedRUS:
          case RowMultPolicy::kBalancedROS: {
            const BinaryClassCounts cc = class_counts->TrainingCounts(IsCVMember(m) ? m.spec.fold_id : -1, use_base);
            if (cc.n_pos <= 0.0 || cc.n_neg <= 0.0) {
              Log::Fatal("CUDAEnsembleTrainer: member %zu BalancedRUS / BalancedROS need both binary classes in its "
                         "training rows.", k);
            }
            const double ratio = ResolveBalanceRatio(m.spec.row_param, cc);
            const double n_min = cc.minority();
            const double n_maj = cc.majority();
            if (m.spec.row_policy == RowMultPolicy::kBalancedRUS) {
              const float p_maj = static_cast<float>(std::min(1.0, (n_min / ratio) / n_maj));
              CUDAGenerateRowMultBalancedRUS(m.d_row_mult.RawData(), cuda_labels_.RawDataReadOnly(), num_data_,
                                             cc.pos_is_minority(), p_maj, m.row_mult_seed, 0u, nullptr);
            } else {
              const double target_mult = std::min(255.0, std::max(1.0, (n_maj * ratio) / n_min));
              CUDAGenerateRowMultBalancedROS(m.d_row_mult.RawData(), cuda_labels_.RawDataReadOnly(), num_data_,
                                             cc.pos_is_minority(), target_mult, m.spec.row_stochastic,
                                             m.row_mult_seed, 0u, nullptr);
            }
            break;
          }
          default:
            Log::Fatal("CUDAEnsembleTrainer: unexpected unique RowMultPolicy %d for member %zu.",
                       static_cast<int>(m.spec.row_policy), k);
        }

        if (IsCVMember(m) || use_base) {
          CUDAApplyFoldAndBaseRowMultInPlace(
              m.d_row_mult.RawData(),
              IsCVMember(m) ? cuda_fold_ids_.RawDataReadOnly() : nullptr,
              IsCVMember(m) ? m.spec.fold_id : -1,
              use_base ? cuda_base_row_mult_.RawDataReadOnly() : nullptr,
              (use_base && has_base_exempt_fold_) ? cuda_base_exempt_fold_.RawDataReadOnly() : nullptr,
              num_data_, nullptr);
        }
      }
      CUDASUCCESS_OR_FATAL(cudaGetLastError());

      m.row_mult_ptr = m.d_row_mult.RawDataReadOnly();
      m.static_indices.Resize(static_cast<size_t>(num_data_));
      m.static_indices_ptr = m.static_indices.RawDataReadOnly();
      CUDACompactRowMultAsync(
          m.row_mult_ptr, num_data_, &init_scratch, &init_block_buf,
          m.static_indices.RawData(), d_compact_meta.RawData() + 2 * s_id, nullptr);
      EnsembleLaunchMemberRowMultStats(
          cuda_labels_.RawDataReadOnly(), d_weights_ptr, m.row_mult_ptr,
          num_data_, obj_kind_ == ObjKind::kBinary && !soft_labels_, d_exact_sums.RawData(),
          d_init_stats.RawData() + s_id, nullptr);
      if (obj_kind_ == ObjKind::kMulticlass) {
        EnsembleLaunchMulticlassClassWeights(
            cuda_labels_.RawDataReadOnly(), d_weights_ptr, m.row_mult_ptr, num_data_, num_class_,
          d_class_digits.RawData(),
            d_class_weights.RawData() + static_cast<size_t>(s_id) * static_cast<size_t>(num_class_), nullptr);
      }
    }

    // Bind deduplicated per-fold validation indices (zero duplicate VRAM or H2D copies).
    if (IsCVMember(m)) {
      const size_t fid = static_cast<size_t>(m.spec.fold_id);
      m.valid_cnt = static_cast<data_size_t>(host_fold_valid_rows_[fid].size());
      m.valid_indices_ptr = (m.valid_cnt > 0) ? cuda_fold_valid_indices_[fid].RawDataReadOnly() : nullptr;
    }

    if (m.is_dynamic_rus || (m.config.bagging_fraction < 1.0 - kEpsilon && m.config.bagging_freq > 0)) {
      m.d_eff_row_mult.Resize(static_cast<size_t>(num_data_));
      m.dyn_bag_indices.Resize(static_cast<size_t>(num_data_));
    }
  }

  // ONE single small D2H readback of all deduplicated compaction metadata + init stats (+ multiclass weights).
  std::vector<data_size_t> h_compact_meta(static_cast<size_t>(num_stat_slots) * 2, 0);
  CopyFromCUDADeviceToHost<data_size_t>(
      h_compact_meta.data(), d_compact_meta.RawDataReadOnly(), h_compact_meta.size(), __FILE__, __LINE__);
  std::vector<EnsembleMemberInitStats> h_init_stats(static_cast<size_t>(num_stat_slots));
  CopyFromCUDADeviceToHost<EnsembleMemberInitStats>(
      h_init_stats.data(), d_init_stats.RawDataReadOnly(), h_init_stats.size(), __FILE__, __LINE__);
  std::vector<double> h_class_weights;
  if (obj_kind_ == ObjKind::kMulticlass) {
    h_class_weights.resize(static_cast<size_t>(num_stat_slots) * static_cast<size_t>(num_class_), 0.0);
    CopyFromCUDADeviceToHost<double>(
        h_class_weights.data(), d_class_weights.RawDataReadOnly(), h_class_weights.size(), __FILE__, __LINE__);
  }

  for (size_t k = 0; k < K; ++k) {
    MemberState& m = *members_[k];
    const int s_id = member_stat_slot[k];
    if (m.static_indices_ptr != nullptr) {
      m.static_train_cnt = h_compact_meta[static_cast<size_t>(2 * s_id)];
      m.first_active_row = (m.static_train_cnt > 0) ? h_compact_meta[static_cast<size_t>(2 * s_id + 1)] : 0;
      if (m.static_train_cnt <= 0) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu has zero active training rows after row_mult composition.", k);
      }
    } else {
      m.static_train_cnt = num_data_;
      m.first_active_row = 0;
    }
    FinalizeMemberStatsAndInitScore(&m, h_init_stats[static_cast<size_t>(s_id)]);
    if (m.rare_binary_labels >= 0) {
      m.tree_learner_config_key += "\x1f" "rare_bin=" + std::to_string(static_cast<int>(m.rare_binary_labels));
    }
    if (obj_kind_ == ObjKind::kMulticlass) {
      const double* cw = h_class_weights.data() + static_cast<size_t>(s_id) * static_cast<size_t>(num_class_);
      double sum_w = 0.0;
      for (int c = 0; c < num_class_; ++c) {
        sum_w += cw[c];
      }
      m.init_scores.assign(static_cast<size_t>(num_class_), 0.0);
      m.auto_init_scores.assign(static_cast<size_t>(num_class_), 0.0);
      m.class_need_train.assign(static_cast<size_t>(num_class_), 1u);
      m.trained_classes_before.assign(static_cast<size_t>(num_class_) + 1, 0);
      for (int c = 0; c < num_class_; ++c) {
        const double prob = (sum_w > 0.0) ? (cw[c] / sum_w) : 0.0;
        m.class_need_train[static_cast<size_t>(c)] =
            (std::fabs(prob) <= kEpsilon || std::fabs(prob) >= 1.0 - kEpsilon) ? 0u : 1u;
        m.trained_classes_before[static_cast<size_t>(c) + 1] =
            m.trained_classes_before[static_cast<size_t>(c)] + m.class_need_train[static_cast<size_t>(c)];
        const double auto_init = std::log(std::max<double>(kEpsilon, prob));
        m.auto_init_scores[static_cast<size_t>(c)] = auto_init;
        m.init_scores[static_cast<size_t>(c)] = m.config.boost_from_average ? auto_init : 0.0;
      }
      m.cuda_scores.Resize(static_cast<size_t>(num_data_) * static_cast<size_t>(num_class_));
      for (int c = 0; c < num_class_; ++c) {
        EnsembleLaunchFillDouble(
            m.cuda_scores.RawData() + static_cast<size_t>(c) * static_cast<size_t>(num_data_),
            m.init_scores[static_cast<size_t>(c)], num_data_, nullptr);
      }
    } else {
      m.cuda_scores.Resize(static_cast<size_t>(num_data_));
      EnsembleLaunchFillDouble(m.cuda_scores.RawData(), m.init_score, num_data_, nullptr);
    }
  }
  SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
}

size_t CUDAEnsembleTrainer::Reserve(const size_t total) const {
  return std::max({size_t{1} << 30, total / 8, 2 * slot_tree_bytes_});
}

int CUDAEnsembleTrainer::EnsureSlots(const int wanted, const int max_slots_cap) {
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
  const int effective_cap =
      (max_slots_cap > 0) ? std::min(max_slots_cap, kMaxConcurrentSlots) : max_slots_;
  const int capped = std::min(wanted, effective_cap);

  // Prefer initializing slots with a normal (<= 256 leaves) member config when one exists so
  // EnsureSlots() never allocates idle giant-leaf histograms on slots >= max_large_slots.
  int first_normal_member = -1;
  for (size_t k = 0; k < members_.size(); ++k) {
    if (members_[k]->config.num_leaves <= 256) {
      first_normal_member = static_cast<int>(k);
      break;
    }
  }
  const int slot0_owner = (first_normal_member >= 0) ? first_normal_member : 0;

  // Always create slot 0 first (owns shared CUDARowData, uses private CUDAColumnData view so
  // train_data_->cuda_column_data() stays 100% immutable for concurrent per-stream OOB/OOF scoring).
  if (slots_.empty()) {
    std::unique_ptr<TreeLearner> created(
        TreeLearner::CreateTreeLearner(members_[slot0_owner]->config.tree_learner,
                                       members_[slot0_owner]->config.device_type,
                                       &members_[slot0_owner]->config, /*boosting_on_gpu=*/true));
    CUDASingleGPUTreeLearner* slot0 = dynamic_cast<CUDASingleGPUTreeLearner*>(created.get());
    CHECK_NOTNULL(slot0);
    slot0->EnableEnsembleSlot(/*private_column_view=*/true, /*source=*/nullptr);
    slot0->SetMultiGPUEnsembleShard(is_multigpu_shard_, is_shared_gpu_shard_);
    slot0->SetQuantRareClassOverride(members_[slot0_owner]->rare_binary_labels);
    slot0->SetQuantHessianRidgeOff(quant_ridge_off_);
    slot0->Init(train_data_, is_constant_hessian_);
    slot0->PresizeLevelBuffers();
    slot0->EnableMulticlassStream();
    slot0->DisableCountHistCache();
    if (!members_[slot0_owner]->spec.allowed_features.empty()) {
      slot0->SetAllowedFeatures(members_[slot0_owner]->spec.allowed_features);
    }

    // Pre-reserve parallel vectors for slot 0 and create all events with RAII before committing.
    CUDAEventGuard ev_bag;
    CUDAEventGuard ev_metric;
    CUDAEventGuard ev_mc;
    CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev_bag.ev, cudaEventDisableTiming));
    CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev_metric.ev, cudaEventDisableTiming));
    CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev_mc.ev, cudaEventDisableTiming));

    slots_.reserve(static_cast<size_t>(capped));
    owned_slots_.reserve(static_cast<size_t>(capped));
    slot_config_owner_.reserve(static_cast<size_t>(capped));
    slot_trained_.reserve(static_cast<size_t>(capped));
    slot_valid_scores_host_.reserve(static_cast<size_t>(capped));
    slot_ap_buf_.reserve(static_cast<size_t>(capped));
    slot_bag_done_events_.reserve(static_cast<size_t>(capped));
    slot_metric_done_events_.reserve(static_cast<size_t>(capped));
    slot_mc_done_events_.reserve(static_cast<size_t>(capped));

    CUDAVector<score_t> grads0;
    CUDAVector<score_t> hess0;
    if (obj_kind_ != ObjKind::kMulticlass) {
      const size_t gh_elems = static_cast<size_t>(num_data_);
      grads0.Resize(gh_elems);
      hess0.Resize(gh_elems);
      if (is_constant_hessian_) {
        EnsembleLaunchFillScore(hess0.RawData(), static_cast<score_t>(1.0f), num_data_, nullptr);
      }
    }
    CUDAVector<double> ndcg_qbuf0;
    if (obj_kind_ == ObjKind::kRanking && use_gpu_ranking_ndcg_ && max_fold_queries_ > 0) {
      ndcg_qbuf0.Resize(static_cast<size_t>(max_fold_queries_));
    }
    CUDAVector<double> valid_scores_dev0;
    std::vector<double> valid_scores_host0;
    std::vector<BinaryAPRow> ap_buf0;
    const size_t slot_valid_cap0 =
        (obj_kind_ == ObjKind::kRanking && !use_gpu_ranking_ndcg_ && max_fold_valid_cnt_ > 0)
            ? static_cast<size_t>(max_fold_valid_cnt_)
            : size_t{0};
    if (slot_valid_cap0 > 0) {
      valid_scores_dev0.Resize(slot_valid_cap0);
      valid_scores_host0.resize(slot_valid_cap0);
    }
    if (requested_ap_valid_cnt_ > 0) {
      ap_buf0.reserve(requested_ap_valid_cnt_);
    }

    // For multiclass, allocate per-member device EF residual buffers once (when quant_ef is active)
    // and per-member completion events so class-parallel slots share exact per-class EF slices
    // across waves/migrations with zero host-device copies and strict stream ordering.
    if (obj_kind_ == ObjKind::kMulticlass) {
      const size_t ef_size = slot0->DiscretizerErrorFeedbackSize();
      if (ef_size > 0) {
        for (auto& mp : members_) {
          if (mp->member_ef_residuals.Size() != ef_size) {
            mp->member_ef_residuals.Resize(ef_size);
            SetCUDAMemory<int8_t>(mp->member_ef_residuals.RawData(), 0, ef_size, __FILE__, __LINE__);
          }
        }
        slot0->BindDiscretizerErrorFeedbackView(members_[slot0_owner]->member_ef_residuals.RawData(), ef_size);
      }
      if (mc_member_done_events_.empty()) {
        mc_member_done_events_.reserve(members_.size());
        for (size_t k = 0; k < members_.size(); ++k) {
          CUDAEventGuard ev_m;
          CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev_m.ev, cudaEventDisableTiming));
          mc_member_done_events_.push_back(ev_m.release());
        }
      }
    }

    std::unique_ptr<CUDABinaryRankingWorkspace> rank_ws0(new CUDABinaryRankingWorkspace());
    if (requested_ap_valid_cnt_ > 0) {
      rank_ws0->Reserve(static_cast<data_size_t>(requested_ap_valid_cnt_));
    }

    slots_.push_back(slot0);
    owned_slots_.push_back(std::move(created));
    slot_config_owner_.push_back(slot0_owner);
    slot_trained_.push_back(0u);
    slot_grads_.emplace_back();
    slot_grads_.back().Swap(&grads0);
    slot_hess_.emplace_back();
    slot_hess_.back().Swap(&hess0);
    slot_bag_scratch_.emplace_back();
    slot_bag_block_buf_.emplace_back();
    slot_score_staging_.emplace_back();
    slot_rf_leaf_buf_.emplace_back();
    slot_rf_leaf_map_buf_.emplace_back();
    slot_ndcg_query_buf_.emplace_back();
    slot_ndcg_query_buf_.back().Swap(&ndcg_qbuf0);
    slot_valid_scores_dev_.emplace_back();
    slot_valid_scores_dev_.back().Swap(&valid_scores_dev0);
    slot_valid_scores_host_.push_back(std::move(valid_scores_host0));
    slot_ap_buf_.push_back(std::move(ap_buf0));
    slot_binary_rank_ws_.push_back(std::move(rank_ws0));
    slot_bag_done_events_.push_back(ev_bag.release());
    slot_metric_done_events_.push_back(ev_metric.release());
    slot_mc_done_events_.push_back(ev_mc.release());
  }

  const size_t est_slot_bytes = slots_[0]->EstimateMulticlassSlotBytes();
  const size_t mc_ef_size = (obj_kind_ == ObjKind::kMulticlass) ? slots_[0]->DiscretizerErrorFeedbackSize() : 0ULL;
  const size_t mc_gh_elems =
      (obj_kind_ == ObjKind::kMulticlass) ? (static_cast<size_t>(num_data_) * static_cast<size_t>(num_class_)) : 0ULL;
  // only members without trees_per_gradient > 1 use the shared gradient pool
  const int pool_users = static_cast<int>(std::count_if(
      members_.begin(), members_.end(), [](const auto& mp) { return mp->config.trees_per_gradient <= 1; }));
  const size_t mc_one_grad_buf_bytes = (obj_kind_ == ObjKind::kMulticlass && mc_grad_bufs_.empty() && pool_users > 0)
                                           ? (mc_gh_elems * 2 * sizeof(score_t))
                                           : 0ULL;
  // the gradients a multiclass member keeps under trees_per_gradient > 1, allocated in its first iteration
  size_t pending_batch_grad_bytes = 0;
  if (obj_kind_ == ObjKind::kMulticlass) {
    for (const auto& mp : members_) {
      if (mp->config.trees_per_gradient > 1 && mp->batch_grads.Size() < mc_gh_elems) {
        pending_batch_grad_bytes += mc_gh_elems * 2 * sizeof(score_t);
      }
    }
  }
  // Account for leaf-count growth across normal (<= 256 leaves) heterogeneous members so EnsureSlots()
  // does not underestimate per-slot VRAM when members_[0] is a tiny 31-leaf shallow config. Giant-leaf
  // (> 256 leaves) families are restricted to a bounded subset of slots in the scheduler below.
  int max_normal_leaves = members_[slot0_owner]->config.num_leaves;
  int max_giant_leaves_init = 0;
  for (const auto& mp : members_) {
    if (mp->config.num_leaves <= 256) {
      max_normal_leaves = std::max(max_normal_leaves, mp->config.num_leaves);
    } else {
      max_giant_leaves_init = std::max(max_giant_leaves_init, mp->config.num_leaves);
    }
  }
  const size_t bin_count = TotalFeatureBins(train_data_);
  const bool has_high_card_cat_bins = HasHighCardCatBins(train_data_);
  const size_t bytes_per_bin_leaf = has_high_card_cat_bins ? 48ULL : 32ULL;
  const size_t normal_leaf_extra =
      (first_normal_member >= 0)
          ? ((max_normal_leaves > members_[slot0_owner]->config.num_leaves)
                 ? static_cast<size_t>(max_normal_leaves - members_[slot0_owner]->config.num_leaves) * bin_count *
                       bytes_per_bin_leaf
                 : 0ULL)
          : ((max_giant_leaves_init > members_[slot0_owner]->config.num_leaves)
                 ? static_cast<size_t>(max_giant_leaves_init - members_[slot0_owner]->config.num_leaves) * bin_count *
                       bytes_per_bin_leaf
                 : 0ULL);
  // Account for any deferred per-member ranking objective VRAM not yet initialized.
  size_t pending_ranking_obj_bytes = 0;
  if (obj_kind_ == ObjKind::kRanking && est_ranking_obj_bytes_ > 0) {
    for (const auto& mp : members_) {
      if (mp->member_rank_obj == nullptr) {
        pending_ranking_obj_bytes += est_ranking_obj_bytes_;
      }
    }
  }
  const size_t ndcg_query_buf_bytes =
      (obj_kind_ == ObjKind::kRanking && use_gpu_ranking_ndcg_ && max_fold_queries_ > 0)
          ? static_cast<size_t>(max_fold_queries_) * sizeof(double)
          : 0ULL;
  const size_t slot_valid_cap =
      (obj_kind_ == ObjKind::kRanking && !use_gpu_ranking_ndcg_ && max_fold_valid_cnt_ > 0)
          ? static_cast<size_t>(max_fold_valid_cnt_)
          : size_t{0};
  const size_t binary_rank_ws_bytes =
      CUDABinaryRankingWorkspace::EstimateWorkspaceBytes(static_cast<data_size_t>(requested_ap_valid_cnt_));
  const size_t fallback_valid_scores_bytes = slot_valid_cap * sizeof(double) + binary_rank_ws_bytes;
  // When giant-leaf (> 256) members are present, reserve VRAM headroom for at least one giant-leaf
  // slot (gated smoothly on bytes, not a bin-count cliff). When ALL members are giant, also cap the
  // initial slot pool directly via ComputeGiantSlotLimit so no idle giant slots are ever created.
  int slot_cap = capped;
  if (first_normal_member < 0 && max_giant_leaves_init > 256 && slot_cap > 1) {
    size_t f_init = 0, t_init = 0;
    CUDASUCCESS_OR_FATAL(QueryAvailableGPUMemory(&f_init, &t_init));
    const size_t res_init = Reserve(t_init);
    const size_t avail_init = (f_init > res_init) ? (f_init - res_init) : 0ULL;
    const int giant_pool_cap =
        ComputeGiantSlotLimit(slot_cap, avail_init, bin_count, max_giant_leaves_init, has_high_card_cat_bins);
    slot_cap = std::min(slot_cap, giant_pool_cap);
  }
  // Soft VRAM budget for global-memory high-cardinality categorical tables: once at least 4 slots
  // are allocated, avoid expanding to 16 full histogram slots when estimated VRAM exceeds 2.5 GiB.
  // Numerical wide-bin tables (e.g. auto_max_bin=511) use SMEM and scale freely up to real VRAM.
  constexpr size_t kWideSoftSlotBudget = 2560ULL << 20;
  while (static_cast<int>(slots_.size()) < slot_cap && !memory_bound_) {
    size_t avail_before = 0, free_before = 0, total = 0;
    CUDASUCCESS_OR_FATAL(QueryAvailableGPUMemory(&avail_before, &total, &free_before));
    LogMemorySnapshot("slot_before", free_before);
    const size_t high_card_giant_headroom =
        (first_normal_member >= 0)
            ? ComputeGiantHeadroomBytes(total, bin_count, max_giant_leaves_init, has_high_card_cat_bins)
            : 0ULL;
    const size_t reserve = Reserve(total) + high_card_giant_headroom;
    const size_t init_est = (slot_init_bytes_ > 0 ? slot_init_bytes_ : est_slot_bytes) + normal_leaf_extra;
    const size_t tree_bytes = slot_tree_bytes_ > 0 ? slot_tree_bytes_ : init_est / 2;
    if (has_high_card_cat_bins && slots_.size() >= 4 &&
        (slots_.size() + 1) * (init_est + tree_bytes) + high_card_giant_headroom > kWideSoftSlotBudget) {
      break;
    }
    size_t pending = pending_ranking_obj_bytes + mc_one_grad_buf_bytes + pending_batch_grad_bytes;
    for (const uint8_t trained : slot_trained_) {
      pending += (trained != 0u) ? 0 : tree_bytes;
    }
    const size_t gh_elems = (obj_kind_ == ObjKind::kMulticlass) ? 0ULL : static_cast<size_t>(num_data_);
    const size_t extra_gh = gh_elems * 2 * sizeof(score_t) + ndcg_query_buf_bytes + fallback_valid_scores_bytes;
    if (avail_before < reserve + pending + init_est + tree_bytes + extra_gh) {
      memory_bound_ = true;
      break;
    }
    const int s_idx = static_cast<int>(slots_.size());
    const int raw_owner = std::min(s_idx, static_cast<int>(members_.size()) - 1);
    const int owner =
        (members_[raw_owner]->config.num_leaves > 256 && first_normal_member >= 0) ? first_normal_member : raw_owner;
    // Reserve host container capacity up front so committing after GPU init cannot throw std::bad_alloc.
    const size_t next_cap = slots_.size() + 1;
    slots_.reserve(next_cap);
    owned_slots_.reserve(next_cap);
    slot_config_owner_.reserve(next_cap);
    slot_trained_.reserve(next_cap);
    slot_valid_scores_host_.reserve(next_cap);
    slot_ap_buf_.reserve(next_cap);
    slot_binary_rank_ws_.reserve(next_cap);
    slot_bag_done_events_.reserve(next_cap);
    slot_metric_done_events_.reserve(next_cap);
    slot_mc_done_events_.reserve(next_cap);
    try {
      // Transactional allocation: construct every per-slot resource before committing to member vectors
      // so any CUDA OOM rolls back cleanly without leaving parallel vectors out of sync.
      std::unique_ptr<TreeLearner> created(
          TreeLearner::CreateTreeLearner(members_[owner]->config.tree_learner, members_[owner]->config.device_type,
                                         &members_[owner]->config, /*boosting_on_gpu=*/true));
      CUDASingleGPUTreeLearner* slot = dynamic_cast<CUDASingleGPUTreeLearner*>(created.get());
      CHECK_NOTNULL(slot);
      slot->EnableEnsembleSlot(/*private_column_view=*/true, slots_[0]);
      slot->SetMultiGPUEnsembleShard(is_multigpu_shard_, is_shared_gpu_shard_);
      slot->SetQuantRareClassOverride(members_[owner]->rare_binary_labels);
      slot->SetQuantHessianRidgeOff(quant_ridge_off_);
      slot->Init(train_data_, is_constant_hessian_);
      slot->PresizeLevelBuffers();
      slot->EnableMulticlassStream();
      slot->DisableCountHistCache();
      if (!members_[owner]->spec.allowed_features.empty()) {
        slot->SetAllowedFeatures(members_[owner]->spec.allowed_features);
      }
      if (obj_kind_ == ObjKind::kMulticlass && mc_ef_size > 0 &&
          members_[owner]->member_ef_residuals.Size() == mc_ef_size) {
        slot->BindDiscretizerErrorFeedbackView(members_[owner]->member_ef_residuals.RawData(), mc_ef_size);
      }

      CUDAVector<score_t> grads;
      CUDAVector<score_t> hess;
      if (gh_elems > 0) {
        grads.Resize(gh_elems);
        hess.Resize(gh_elems);
        if (is_constant_hessian_) {
          CopyFromCUDADeviceToCUDADevice<score_t>(hess.RawData(), slot_hess_[0].RawData(),
                                                  static_cast<size_t>(num_data_), __FILE__, __LINE__);
        }
      }
      CUDAVector<double> ndcg_qbuf;
      if (ndcg_query_buf_bytes > 0) {
        ndcg_qbuf.Resize(static_cast<size_t>(max_fold_queries_));
      }
      CUDAVector<double> valid_scores_dev;
      std::vector<double> valid_scores_host;
      std::vector<BinaryAPRow> ap_buf;
      if (slot_valid_cap > 0) {
        valid_scores_dev.Resize(slot_valid_cap);
        valid_scores_host.resize(slot_valid_cap);
      }
      if (requested_ap_valid_cnt_ > 0) {
        ap_buf.reserve(requested_ap_valid_cnt_);
      }

      std::unique_ptr<CUDABinaryRankingWorkspace> rank_ws(new CUDABinaryRankingWorkspace());
      if (requested_ap_valid_cnt_ > 0) {
        rank_ws->Reserve(static_cast<data_size_t>(requested_ap_valid_cnt_));
      }

      CUDAEventGuard ev_bag;
      CUDAEventGuard ev_metric;
      CUDAEventGuard ev_mc;
      CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev_bag.ev, cudaEventDisableTiming));
      CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev_metric.ev, cudaEventDisableTiming));
      CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev_mc.ev, cudaEventDisableTiming));

      size_t free_after = 0;
      CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_after, &total));
      LogMemorySnapshot("slot_after", free_after);
      const size_t init_bytes = free_before > free_after ? free_before - free_after : size_t{0};
      slot_init_bytes_ = std::max(slot_init_bytes_, init_bytes);

      // All GPU allocations succeeded; commit atomically (Swap transfers CUDAVector ownership without shallow copy).
      slots_.push_back(slot);
      owned_slots_.push_back(std::move(created));
      slot_config_owner_.push_back(owner);
      slot_trained_.push_back(0u);
      slot_grads_.emplace_back();
      slot_grads_.back().Swap(&grads);
      slot_hess_.emplace_back();
      slot_hess_.back().Swap(&hess);
      slot_bag_scratch_.emplace_back();
      slot_bag_block_buf_.emplace_back();
      slot_score_staging_.emplace_back();
      slot_rf_leaf_buf_.emplace_back();
      slot_rf_leaf_map_buf_.emplace_back();
      slot_ndcg_query_buf_.emplace_back();
      slot_ndcg_query_buf_.back().Swap(&ndcg_qbuf);
      slot_valid_scores_dev_.emplace_back();
      slot_valid_scores_dev_.back().Swap(&valid_scores_dev);
      slot_valid_scores_host_.push_back(std::move(valid_scores_host));
      slot_ap_buf_.push_back(std::move(ap_buf));
      slot_binary_rank_ws_.push_back(std::move(rank_ws));
      slot_bag_done_events_.push_back(ev_bag.release());
      slot_metric_done_events_.push_back(ev_metric.release());
      slot_mc_done_events_.push_back(ev_mc.release());
    } catch (const std::exception& ex) {
      const cudaError_t last_err = cudaGetLastError();
      if (last_err == cudaErrorMemoryAllocation || IsLikelyCUDAMemoryExhaustion(ex)) {
        memory_bound_ = true;
        break;
      }
      throw;
    }
  }

  // Allocate multiclass member-batch gradient/hessian pool AFTER final S is known (bounded by min(K, S)
  // and at most 1/8 of total VRAM, always guaranteeing >= 1 buffer with OOM-safe fallback for extra buffers).
  if (obj_kind_ == ObjKind::kMulticlass && mc_grad_bufs_.empty()) {
    const int final_s = static_cast<int>(slots_.size());
    const int max_desired = std::min<int>(static_cast<int>(members_.size()), final_s);
    const size_t per_buf_bytes = mc_gh_elems * 2 * sizeof(score_t);
    size_t f_mc = 0, t_mc = 0;
    CUDASUCCESS_OR_FATAL(QueryAvailableGPUMemory(&f_mc, &t_mc));
    const size_t taken = Reserve(t_mc) + pending_batch_grad_bytes;
    const size_t grad_budget = std::min<size_t>(t_mc / 8, f_mc > taken ? (f_mc - taken) / 2 : size_t{0});
    // one batch position each; a position needs no storage when no member uses the pool
    const int target_bufs =
        (pool_users == 0) ? std::max(1, max_desired)
                          : std::max(1, std::min(max_desired, per_buf_bytes > 0
                                                                  ? static_cast<int>(grad_budget / per_buf_bytes)
                                                                  : max_desired));
    mc_grad_ready_events_.reserve(static_cast<size_t>(target_bufs));
    for (int g = 0; g < target_bufs; ++g) {
      try {
        CUDAVector<score_t> gb;
        CUDAVector<score_t> hb;
        if (g < pool_users) {
          gb.Resize(mc_gh_elems);
          hb.Resize(mc_gh_elems);
        }
        CUDAEventGuard ev_gr;
        CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev_gr.ev, cudaEventDisableTiming));
        mc_grad_bufs_.emplace_back();
        mc_grad_bufs_.back().Swap(&gb);
        mc_hess_bufs_.emplace_back();
        mc_hess_bufs_.back().Swap(&hb);
        mc_grad_ready_events_.push_back(ev_gr.release());
      } catch (const std::exception& ex) {
        const cudaError_t last_err = cudaGetLastError();
        if (g >= 1 && (last_err == cudaErrorMemoryAllocation || IsLikelyCUDAMemoryExhaustion(ex))) {
          break;
        }
        throw;
      }
    }
  }
  return static_cast<int>(slots_.size());
}

void CUDAEnsembleTrainer::ConfigureSlotForMember(const int slot_idx, const int member_idx, cudaStream_t stream) {
  const int prev_k = slot_config_owner_[slot_idx];
  if (prev_k == member_idx) {
    return;
  }
  CUDASingleGPUTreeLearner* const slot = slots_[slot_idx];
  MemberState& m = *members_[member_idx];
  const bool prev_had_prefetch =
      (prev_k >= 0 && prev_k < static_cast<int>(members_.size()) && members_[prev_k]->prefetched_bag_iter >= 0);
  if (slot_trained_[slot_idx] != 0u || prev_had_prefetch) {
    SynchronizeCUDAStream(stream, __FILE__, __LINE__);
  }
  if (prev_had_prefetch) {
    members_[prev_k]->prefetched_bag_iter = -1;
  }
  if (prev_k >= 0 && prev_k < static_cast<int>(members_.size())) {
    MemberState& prev_m = *members_[prev_k];
    if (slot_trained_[slot_idx] != 0u &&
        (obj_kind_ != ObjKind::kMulticlass || prev_m.needs_serial_multiclass)) {
      prev_m.saved_col_sampler_random = slot->mutable_col_sampler()->GetRandom();
    }
    if (slot->HasCEGBState()) {
      if (prev_m.need_train && !prev_m.finished && prev_m.trained_iters < prev_m.max_iters) {
        slot->SaveCEGBHistory(&prev_m.saved_cegb_history, stream);
      } else {
        prev_m.saved_cegb_history = CUDASingleGPUTreeLearner::CEGBHistorySnapshot{};
      }
    }
  }
  const bool use_member_ef_view = (obj_kind_ == ObjKind::kMulticlass && m.member_ef_residuals.Size() > 0);
  if (!use_member_ef_view) {
    slot->RestoreDiscretizerErrorFeedback(m.saved_ef_residuals, stream);
  }
  slot->SetQuantRareClassOverride(m.rare_binary_labels);
  const bool config_matches =
      (prev_k >= 0 && prev_k < static_cast<int>(members_.size()) &&
       members_[prev_k]->tree_learner_config_key == m.tree_learner_config_key);
  if (config_matches) {
    // Keep captured CUDA graphs and histogram/partition allocations hot across same-family folds!
    slot->RebindSameShapeConfig(&m.config);
    if (any_member_has_mask_ && members_[prev_k]->spec.allowed_features != m.spec.allowed_features) {
      slot->SetAllowedFeatures(m.spec.allowed_features);
    }
  } else {
    slot->ResetConfig(&m.config);
    if (any_member_has_mask_) {
      slot->SetAllowedFeatures(m.spec.allowed_features);
    }
  }
  if (obj_kind_ != ObjKind::kMulticlass || m.needs_serial_multiclass) {
    slot->mutable_col_sampler()->SetRandom(m.saved_col_sampler_random);
  }
  if (slot->HasCEGBState()) {
    if (m.saved_cegb_history.valid) {
      slot->RestoreCEGBHistory(m.saved_cegb_history, stream);
    } else {
      slot->ClearCEGBHistory(stream);
    }
  }
  if (use_member_ef_view) {
    slot->BindDiscretizerErrorFeedbackView(m.member_ef_residuals.RawData(), m.member_ef_residuals.Size());
  }
  slot->SetDiscretizerRandomSeed(m.config.seed);
  slot_config_owner_[slot_idx] = member_idx;
}

void CUDAEnsembleTrainer::StartDynamicBagOnStreamAsync(MemberState* m, const int iter, const int slot_idx,
                                                       cudaStream_t stream) {
  if (m->is_dynamic_rus) {
    const double bf = (m->config.bagging_freq > 0 && m->config.bagging_fraction < 1.0 - kEpsilon)
                          ? m->config.bagging_fraction
                          : 1.0;
    CUDACompactRowMultWithDynamicRUSAsync(
        m->row_mult_ptr, cuda_labels_.RawDataReadOnly(), num_data_,
        m->rus_pos_is_minority, m->rus_p_maj, bf, iter, m->dynamic_rus_seed, m->d_eff_row_mult.RawData(),
        &slot_bag_scratch_[slot_idx], &slot_bag_block_buf_[slot_idx],
        m->dyn_bag_indices.RawData(),
        pinned_bag_meta_ + 2 * slot_idx, mapped_bag_meta_dev_ + 2 * slot_idx,
        stream);
    return;
  }
  CUDACompactRowMultWithBaggingAsync(
      m->row_mult_ptr, num_data_, m->config.bagging_fraction, iter,
      m->config.bagging_seed, m->d_eff_row_mult.RawData(),
      &slot_bag_scratch_[slot_idx], &slot_bag_block_buf_[slot_idx],
      m->dyn_bag_indices.RawData(),
      pinned_bag_meta_ + 2 * slot_idx, mapped_bag_meta_dev_ + 2 * slot_idx,
      stream);
}

EnsembleTrainResult CUDAEnsembleTrainer::Train(const int num_iterations,
                                               const int early_stopping_rounds,
                                               const EnsembleEarlyStoppingMode es_mode,
                                               const bool return_oof,
                                               const bool oof_raw_score,
                                               const EnsembleValidMetricKind valid_metric_kind,
                                               const int num_oof_groups,
                                               const bool need_valid_metrics,
                                               const double time_limit_sec,
                                               MultiGPUValidMeanBarrier* mean_es_barrier,
                                               const int barrier_max_iters,
                                               const std::vector<int>* shard_orig_member_ids,
                                               const bool has_external_deadline,
                                               const std::chrono::steady_clock::time_point external_deadline) {
  if (!std::isfinite(time_limit_sec) || time_limit_sec < 0.0) {
    Log::Fatal("CUDAEnsembleTrainer::Train requires finite time_limit_sec >= 0, got %g.", time_limit_sec);
  }
  const auto t_deadline_start = DeadlineNow();
  const bool has_deadline = has_external_deadline || (time_limit_sec > 0.0);
  const double clamped_limit_sec = std::min(time_limit_sec, 1e9);
  const auto train_deadline =
      has_external_deadline
          ? external_deadline
          : (t_deadline_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                    std::chrono::duration<double>(clamped_limit_sec)));
  std::atomic<bool> time_limit_hit{false};
  // Pure clock predicate: never short-circuits on time_limit_hit so Phase-1's 85% soft cutoff
  // never starves Phase-2 oblivious workers.
  const auto is_global_deadline_hit = [&]() -> bool {
    return has_deadline && (DeadlineNow() >= train_deadline);
  };
  const auto check_and_mark_deadline = [&]() -> bool {
    if (is_global_deadline_hit()) {
      time_limit_hit.store(true, std::memory_order_relaxed);
      return true;
    }
    return false;
  };
  if (num_iterations <= 0) {
    Log::Fatal("CUDAEnsembleTrainer::Train requires num_iterations > 0, got %d.", num_iterations);
  }
  if (early_stopping_rounds < 0) {
    Log::Fatal("CUDAEnsembleTrainer::Train requires early_stopping_rounds >= 0, got %d.", early_stopping_rounds);
  }
  const int es_int = static_cast<int>(es_mode);
  if (es_int < static_cast<int>(EnsembleEarlyStoppingMode::kNone) ||
      es_int > static_cast<int>(EnsembleEarlyStoppingMode::kPerFold)) {
    Log::Fatal("CUDAEnsembleTrainer::Train invalid early_stopping_mode %d.", es_int);
  }
  if (!IsValidMetricKindForObjective(static_cast<int>(valid_metric_kind), static_cast<int>(obj_kind_), soft_labels_)) {
    Log::Fatal("CUDAEnsembleTrainer::Train valid_metric_kind=%d is incompatible with objective '%s'.",
               static_cast<int>(valid_metric_kind), base_config_.objective.c_str());
  }
  const int eff_oof_groups = std::max(1, num_oof_groups);
  const int K = static_cast<int>(members_.size());
  bool any_member_es = false;
  for (int k = 0; k < K; ++k) {
    MemberState& m = *members_[k];
    if (es_mode == EnsembleEarlyStoppingMode::kMeanAcrossFolds &&
        m.spec.early_stopping_rounds >= 0 && m.spec.early_stopping_rounds != early_stopping_rounds) {
      Log::Fatal("CUDAEnsembleTrainer::Train member %d sets per-member early_stopping_rounds=%d, which is "
                 "incompatible with early_stopping_mode=mean (global early_stopping_rounds=%d); use per_fold mode.",
                 k, m.spec.early_stopping_rounds, early_stopping_rounds);
    }
    m.eff_es_rounds = (m.spec.early_stopping_rounds >= 0) ? m.spec.early_stopping_rounds : early_stopping_rounds;
    m.eff_valid_metric_kind = (m.spec.valid_metric_kind >= 0)
                                  ? static_cast<EnsembleValidMetricKind>(m.spec.valid_metric_kind)
                                  : valid_metric_kind;
    if (es_mode == EnsembleEarlyStoppingMode::kMeanAcrossFolds &&
        IsHigherBetterMetric(m.eff_valid_metric_kind) != IsHigherBetterMetric(valid_metric_kind)) {
      Log::Fatal("CUDAEnsembleTrainer::Train member %d valid_metric_kind=%d has opposite optimization direction "
                 "from global valid_metric_kind=%d under early_stopping_mode=mean; use per_fold mode.",
                 k, static_cast<int>(m.eff_valid_metric_kind), static_cast<int>(valid_metric_kind));
    }
    if (es_mode == EnsembleEarlyStoppingMode::kMeanAcrossFolds &&
        m.config.early_stopping_min_delta != base_config_.early_stopping_min_delta) {
      Log::Fatal("CUDAEnsembleTrainer::Train member %d sets per-member early_stopping_min_delta=%g, which is "
                 "incompatible with early_stopping_mode=mean (global early_stopping_min_delta=%g); use per_fold mode.",
                 k, m.config.early_stopping_min_delta, base_config_.early_stopping_min_delta);
    }
    if (m.eff_valid_metric_kind == EnsembleValidMetricKind::kMultiError && m.config.multi_error_top_k != 1) {
      Log::Fatal("CUDAEnsembleTrainer::Train member %d sets multi_error_top_k=%d != 1, which is not supported.",
                 k, m.config.multi_error_top_k);
    }
    m.best_metric = IsHigherBetterMetric(m.eff_valid_metric_kind) ? -1e300 : 1e300;
    if (m.eff_es_rounds > 0) {
      any_member_es = true;
    }
  }
  if (has_fold_masks_ && return_oof) {
    for (int k = 0; k < K; ++k) {
      if (IsCVMember(*members_[k])) {
        const int g = members_[k]->spec.oof_group;
        if (g < 0 || g >= eff_oof_groups) {
          Log::Fatal("CUDAEnsembleTrainer::Train member %d oof_group (%d) out of range [0, %d).",
                     k, g, eff_oof_groups);
        }
      }
    }
  }

  const auto t_init_start = std::chrono::steady_clock::now();
  const bool use_mean_es = has_fold_masks_ && any_member_es &&
                           (es_mode == EnsembleEarlyStoppingMode::kMeanAcrossFolds);
  const bool use_per_fold_es = has_fold_masks_ && any_member_es &&
                               (es_mode == EnsembleEarlyStoppingMode::kPerFold);
  // Keep full kMaxConcurrentSlots for scalar mean-ES CV when K <= 16 so common 5/10-fold CV stays on the
  // single-wave path without per-iteration slot eviction (which resets CUDA graphs and copies EF residuals).
  const int effective_max_slots =
      (obj_kind_ != ObjKind::kMulticlass && use_mean_es && K <= kMaxConcurrentSlots)
          ? kMaxConcurrentSlots
          : max_slots_;
  const bool may_need_lockstep = (K > effective_max_slots) && use_mean_es;
  bool heterogeneous_duration = use_per_fold_es;
  if (!heterogeneous_duration && K > 1) {
    const int mi0 = (members_[0]->spec.max_iterations > 0) ? members_[0]->spec.max_iterations : num_iterations;
    const int nl0 = members_[0]->config.num_leaves;
    const int md0 = members_[0]->config.max_depth;
    const std::string& b0 = members_[0]->config.boosting;
    const int es0 = members_[0]->eff_es_rounds;
    for (int k = 1; k < K; ++k) {
      const int mik = (members_[k]->spec.max_iterations > 0) ? members_[k]->spec.max_iterations : num_iterations;
      if (mik != mi0 || members_[k]->config.num_leaves != nl0 || members_[k]->config.max_depth != md0 ||
          members_[k]->config.boosting != b0 || members_[k]->eff_es_rounds != es0) {
        heterogeneous_duration = true;
        break;
      }
    }
  }
  // Dynamic work-stealing saturates all min(K, effective_max_slots) slots for heterogeneous runs
  // (per-fold ES or mixed depths/iterations), class-parallel multiclass saturates min(K * C, max_slots_)
  // slots, while homogeneous fixed-round scalar runs use balanced waves (e.g. K=20 -> 2 waves of 10 or 4 of 5).
  const int min_waves = (K + effective_max_slots - 1) / effective_max_slots;
  int wanted_slots = (!may_need_lockstep && heterogeneous_duration)
                         ? std::min(K, effective_max_slots)
                         : ((K + min_waves - 1) / min_waves);
  if (obj_kind_ == ObjKind::kMulticlass) {
    int64_t total_mc_slots = 0;
    for (int k = 0; k < K; ++k) {
      total_mc_slots += members_[k]->needs_serial_multiclass ? 1 : num_class_;
    }
    wanted_slots = static_cast<int>(std::min<int64_t>(total_mc_slots, effective_max_slots));
  }
  // Compute AP evaluation requirements BEFORE EnsureSlots() so per-slot gather buffers participate
  // in VRAM budgeting and OOM rollback, and stay unallocated when no member evaluates AP.
  bool any_ap_metric = false;
  size_t max_ap_valid_cnt = 0;
  for (int k = 0; k < K; ++k) {
    const MemberState& m = *members_[k];
    const bool member_needs_valid_eval =
        need_valid_metrics || use_mean_es || (use_per_fold_es && m.eff_es_rounds > 0);
    if ((m.eff_valid_metric_kind == EnsembleValidMetricKind::kBinaryAveragePrecision ||
         m.eff_valid_metric_kind == EnsembleValidMetricKind::kBinaryAUC) &&
        IsCVMember(m) && m.valid_cnt > 0 && member_needs_valid_eval) {
      any_ap_metric = true;
      max_ap_valid_cnt = std::max(max_ap_valid_cnt, static_cast<size_t>(m.valid_cnt));
    }
  }
  requested_ap_valid_cnt_ = max_ap_valid_cnt;
  if (any_ap_metric && has_dataset_weights_) {
    // Match ComputeBinaryAveragePrecision / ComputeBinaryAUC input validation up front.
    const label_t* host_weights = train_data_->metadata().weights();
    if (host_weights != nullptr) {
      for (int k = 0; k < K; ++k) {
        const MemberState& m = *members_[k];
        if ((m.eff_valid_metric_kind == EnsembleValidMetricKind::kBinaryAveragePrecision ||
             m.eff_valid_metric_kind == EnsembleValidMetricKind::kBinaryAUC) &&
            IsCVMember(m)) {
          const size_t fid = static_cast<size_t>(m.spec.fold_id);
          if (fid < host_fold_valid_rows_.size()) {
            for (const data_size_t row : host_fold_valid_rows_[fid]) {
              const double w = static_cast<double>(host_weights[row]);
              if (!std::isfinite(w) || w < 0.0) {
                Log::Fatal("CUDAEnsembleTrainer: weights[%d] must be finite and >= 0, got %g",
                           static_cast<int>(row), w);
              }
            }
          }
        }
      }
    }
  }
  const int S = EnsureSlots(wanted_slots, effective_max_slots);
  if (requested_ap_valid_cnt_ > 0) {
    for (int s = 0; s < S; ++s) {
      slot_binary_rank_ws_[static_cast<size_t>(s)]->Reserve(static_cast<data_size_t>(requested_ap_valid_cnt_));
    }
  }
  if (obj_kind_ == ObjKind::kRanking) {
    const Metadata& meta = train_data_->metadata();
    for (int k = 0; k < K; ++k) {
      MemberState& m = *members_[k];
      if (m.member_rank_obj == nullptr) {
        m.member_rank_obj.reset(ObjectiveFunction::CreateObjectiveFunction(m.config.objective, m.config));
        CHECK_NOTNULL(m.member_rank_obj.get());
        m.member_rank_obj->Init(meta, num_data_);
      }
    }
  }
  // the slots' constant Hessians and the ranking objectives' uploads are written on the default stream, for which the
  // slots' own streams do not wait
  SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
  const auto t_train_start = std::chrono::steady_clock::now();

  EnsembleTrainResult result;
  result.stats.num_members = K;
  result.stats.slots_allocated = S;
  result.stats.num_waves_initial = (K + S - 1) / S;
  result.stats.shared_feature_sampling = shared_feature_sampling_;
  result.stats.slot_init_ms =
      std::chrono::duration<double, std::milli>(t_train_start - t_init_start).count();

  // Deduplicated valid weight sums per CV member (computed once per unique fold in InitMembers, zero D2H!).
  std::vector<double> fold_valid_wsum(K, 0.0);
  if (has_fold_masks_) {
    for (int k = 0; k < K; ++k) {
      if (!IsCVMember(*members_[k])) {
        continue;
      }
      const size_t fid = static_cast<size_t>(members_[k]->spec.fold_id);
      if (fid < fold_valid_wsums_.size()) {
        fold_valid_wsum[k] = fold_valid_wsums_[fid];
      }
    }
  }

  // Pre-allocate best-iteration OOF snapshot buffers only for CV members that actually use early stopping.
  const bool track_best_oof = has_fold_masks_ && return_oof && (use_per_fold_es || use_mean_es);
  if (track_best_oof) {
    for (int k = 0; k < K; ++k) {
      MemberState& m = *members_[k];
      const bool member_needs_snap = use_mean_es || (use_per_fold_es && m.eff_es_rounds > 0);
      if (member_needs_snap && IsCVMember(m) && m.valid_cnt > 0) {
        m.best_oof_scores.Resize(static_cast<size_t>(m.valid_cnt) * static_cast<size_t>(num_class_));
      }
    }
  }

  int max_global_iters = std::max(num_iterations, barrier_max_iters);
  for (int k = 0; k < K; ++k) {
    members_[k]->max_iters =
        (members_[k]->spec.max_iterations > 0) ? members_[k]->spec.max_iterations : num_iterations;
    max_global_iters = std::max(max_global_iters, members_[k]->max_iters);
    members_[k]->trees.reserve(static_cast<size_t>(members_[k]->max_iters) * static_cast<size_t>(num_class_));
  }

  // Track peak VRAM during training.
  size_t free_now = 0, total_vram = 0;
  CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_now, &total_vram));
  LogMemorySnapshot("train_start", free_now);
  size_t min_free_vram = free_now;

  // Defer per-iteration valid-loss D2H & host sync whenever no member needs early stopping
  // and no member uses a host-evaluated validation metric (ranking fallback or binary AP).
  const bool defer_valid_loss_d2h =
      has_fold_masks_ &&
      !any_ap_metric &&
      (obj_kind_ != ObjKind::kRanking || use_gpu_ranking_ndcg_) &&
      (!any_member_es || es_mode == EnsembleEarlyStoppingMode::kNone);
  if (defer_valid_loss_d2h && need_valid_metrics) {
    const size_t hist_elems = static_cast<size_t>(max_global_iters) * static_cast<size_t>(K);
    cuda_valid_loss_history_.Resize(hist_elems);
    SetCUDAMemory<double>(cuda_valid_loss_history_.RawData(), 0, hist_elems, __FILE__, __LINE__);
  }

  // Mean-across-folds early stopping state.
  const bool global_higher_better = IsHigherBetterMetric(valid_metric_kind);
  double global_best_metric = global_higher_better ? -1e300 : 1e300;
  int global_best_iter = 0;
  int global_no_improve = 0;

  const auto snapshot_member_oof = [&](MemberState& m, cudaStream_t stream) {
    const size_t need_oof = static_cast<size_t>(m.valid_cnt) * static_cast<size_t>(num_class_);
    if (track_best_oof && IsCVMember(m) && m.valid_cnt > 0 && m.best_oof_scores.Size() >= need_oof) {
      if (obj_kind_ == ObjKind::kMulticlass) {
        EnsembleLaunchGatherMulticlassDouble(m.cuda_scores.RawDataReadOnly(), m.valid_indices_ptr,
                                             m.valid_cnt, num_class_, num_data_,
                                             m.best_oof_scores.RawData(), stream);
      } else {
        EnsembleLaunchGatherDouble(m.cuda_scores.RawDataReadOnly(), m.valid_indices_ptr,
                                   m.valid_cnt, m.best_oof_scores.RawData(), stream);
      }
      m.best_oof_snapshotted = true;
    }
    if (m.is_dart) {
      m.best_dart_cum_scale = m.dart_cum_scale;
    }
  };

  // Pre-size per-slot leaf arena, RF Breiman buffers, and dynamic bagging scratch ONCE before the
  // training loop so zero mid-training cudaMalloc calls occur while concurrent streams are in flight.
  {
    size_t max_leaves_all = 1;
    bool any_rf_breiman = false;
    bool any_rf_post_prune = false;
    bool any_dyn_bag_all = false;
    for (int k = 0; k < K; ++k) {
      const MemberState& m = *members_[k];
      max_leaves_all = std::max(max_leaves_all, static_cast<size_t>(std::max(1, m.config.num_leaves)));
      if (m.is_rf && m.config.rf_breiman_leaves && obj_kind_ == ObjKind::kBinary &&
          m.config.focal_gamma <= 0.0 && m.config.focal_alpha < 0.0 &&
          m.config.asl_gamma_neg <= 0.0 && m.config.binary_pos_margin <= 0.0) {
        any_rf_breiman = true;
        if (m.config.post_prune_gamma > 0.0) {
          any_rf_post_prune = true;
        }
      }
      if (m.is_dynamic_rus || (m.config.bagging_fraction < 1.0 - kEpsilon && m.config.bagging_freq > 0)) {
        any_dyn_bag_all = true;
      }
    }
    for (int w = 0; w < S; ++w) {
      slots_[w]->EnsureLeafArenaCapacity(max_leaves_all);
      if (any_rf_breiman) {
        // Two exact sums a leaf, and for a constant tree its value behind those of one leaf.
        const size_t need_rf_buf = std::max<size_t>(1, max_leaves_all) * 2 * kExactSumDigits + 1;
        if (slot_rf_leaf_buf_[w].Size() < need_rf_buf) {
          slot_rf_leaf_buf_[w].Resize(need_rf_buf);
        }
        if (any_rf_post_prune && slot_rf_leaf_map_buf_[w].Size() < static_cast<size_t>(num_data_)) {
          slot_rf_leaf_map_buf_[w].Resize(static_cast<size_t>(num_data_));
        }
      }
      if (any_dyn_bag_all) {
        CUDAPresizeRowMultScratch(num_data_, &slot_bag_scratch_[w], &slot_bag_block_buf_[w]);
      }
      if (max_ap_valid_cnt > 0) {
        if (slot_valid_scores_dev_[w].Size() < max_ap_valid_cnt) {
          slot_valid_scores_dev_[w].Resize(max_ap_valid_cnt);
        }
        if (slot_valid_scores_host_[w].size() < max_ap_valid_cnt) {
          slot_valid_scores_host_[w].resize(max_ap_valid_cnt);
        }
        slot_ap_buf_[w].reserve(max_ap_valid_cnt);
      }
    }
  }

  // Shared helper: launch gradient computation + StartTrainAsync on slot w's stream for member k.
  std::atomic<int64_t> atomic_trees_trained{0};
  std::mutex legacy_stream0_mu;

  const auto launch_grad_and_start_tree = [&](const int k, const int w, const bool need_dyn_bag,
                                              const std::vector<int>& col_sample,
                                              CUDASingleGPUTreeLearner::AsyncTrainState* state,
                                              bool* out_active_step) {
    MemberState& m = *members_[k];
    CUDASingleGPUTreeLearner* const slot = slots_[w];
    cudaStream_t exec_stream = slot->multiclass_exec_stream();
    MaybeStallCUDAStream(nullptr, &FalcataDebug().memberstall_us);  // FALCATA_DEBUG=memberstall=N

    if (need_dyn_bag) {
      slot->SetBaggingData(nullptr, m.dyn_bag_indices.RawDataReadOnly(), m.dyn_bag_cnt);
    } else if (m.has_member_row_mult && m.static_indices_ptr != nullptr && m.static_train_cnt < num_data_) {
      slot->SetBaggingData(nullptr, m.static_indices_ptr, m.static_train_cnt);
    } else {
      slot->SetBaggingData(nullptr, nullptr, num_data_);
    }

    const label_t* d_w = has_dataset_weights_ ? cuda_weights_.RawDataReadOnly() : nullptr;
    const uint8_t* d_rm = nullptr;
    data_size_t first_active = 0;
    if (m.has_member_row_mult) {
      d_rm = need_dyn_bag ? m.d_eff_row_mult.RawDataReadOnly() : m.row_mult_ptr;
      first_active = need_dyn_bag ? m.dyn_first_active_row : m.first_active_row;
    }

    if (m.is_dart) {
      DartDropForMember(&m, exec_stream);
    }

    // trees_per_gradient > 1: the member keeps the gradients of its batch's first iteration (its own buffers: a
    // member may change slots between iterations).
    const int batch_size = m.config.trees_per_gradient;
    if (batch_size > 1 && m.batch_grads.Size() < static_cast<size_t>(num_data_)) {
      m.batch_grads.Resize(static_cast<size_t>(num_data_));
      m.batch_hess.Resize(static_cast<size_t>(num_data_));
      if (is_constant_hessian_) {
        // on the slot's stream: it does not wait for the default one, and a device copy returns before it is done
        CopyFromCUDADeviceToCUDADeviceAsync<score_t>(m.batch_hess.RawData(), slot_hess_[w].RawData(),
                                                     static_cast<size_t>(num_data_), exec_stream, __FILE__, __LINE__);
      }
    }
    CUDAVector<score_t>& grads = batch_size > 1 ? m.batch_grads : slot_grads_[w];
    CUDAVector<score_t>& hess = batch_size > 1 ? m.batch_hess : slot_hess_[w];
    const double* grad_scores = m.is_rf ? nullptr : m.cuda_scores.RawDataReadOnly();
    if (m.ReuseBatchGradients(1)) {
      // nothing to compute
    } else if (obj_kind_ == ObjKind::kRegressionL2) {
      EnsembleLaunchRegressionL2Gradients(
          grad_scores, cuda_labels_.RawDataReadOnly(), d_w, d_rm,
          first_active, num_data_, grads.RawData(), hess.RawData(),
          !is_constant_hessian_, exec_stream, m.init_score);
    } else if (soft_labels_) {
      EnsembleLaunchCrossEntropyGradients(
          grad_scores, cuda_labels_.RawDataReadOnly(), d_w, d_rm,
          first_active, num_data_, grads.RawData(), hess.RawData(), exec_stream, m.init_score);
    } else if (obj_kind_ == ObjKind::kBinary) {
      EnsembleLaunchBinaryGradients(
          grad_scores, cuda_labels_.RawDataReadOnly(), d_w, d_rm,
          first_active, static_cast<double>(m.config.sigmoid), m.label_w_neg, m.label_w_pos,
          static_cast<double>(m.config.focal_gamma), static_cast<double>(m.config.asl_gamma_neg),
          static_cast<double>(m.config.binary_pos_margin), num_data_,
          grads.RawData(), hess.RawData(), exec_stream, m.init_score);
    } else if (obj_kind_ == ObjKind::kRanking) {
      if (const auto* lr_obj = dynamic_cast<const CUDALambdarankNDCG*>(m.member_rank_obj.get())) {
        lr_obj->LaunchGetGradientsOnStream(grad_scores, grads.RawData(), hess.RawData(), exec_stream);
      } else if (const auto* xe_obj = dynamic_cast<const CUDARankXENDCG*>(m.member_rank_obj.get())) {
        xe_obj->LaunchGetGradientsOnStream(grad_scores, grads.RawData(), hess.RawData(), exec_stream);
      } else if (const auto* qsm_obj = dynamic_cast<const CUDAQuerySoftMax*>(m.member_rank_obj.get())) {
        qsm_obj->LaunchGetGradientsOnStream(grad_scores, grads.RawData(), hess.RawData(), exec_stream);
      } else if (const auto* yr_obj = dynamic_cast<const CUDAYetiRank*>(m.member_rank_obj.get())) {
        yr_obj->LaunchGetGradientsOnStream(grad_scores, grads.RawData(), hess.RawData(), exec_stream);
      } else {
        Log::Fatal("CUDAEnsembleTrainer: unsupported ranking objective '%s'.", m.config.objective.c_str());
      }
      if (d_rm != nullptr) {
        EnsembleLaunchMaskRowMultGrad(grads.RawData(), hess.RawData(), d_rm, first_active,
                                      num_data_, m.has_mult_gt1, exec_stream);
      }
    }

    CUDASingleGPUTreeLearner::TreeCounters tc;
    tc.trees = static_cast<uint64_t>(m.grown_iters);
    tc.bynode = static_cast<uint64_t>(m.trained_iters);
    tc.discretizer = m.trained_iters;
    tc.extra_trees = static_cast<uint32_t>(m.trained_iters);
    tc.oblivious = static_cast<uint64_t>(m.trained_iters);
    tc.honest = static_cast<uint64_t>(m.trained_iters);
    tc.sparse_oblique = static_cast<uint64_t>(m.trained_iters);
    slot->SetTreeCounters(tc);

    if (!col_sample.empty()) {
      slot->SetNextTreeSample(col_sample);
    }

    const bool is_first_tree = m.trees.empty();
    if (slot->SlotWillUseLegacyStream0()) {
      std::lock_guard<std::mutex> lk(legacy_stream0_mu);
      slot->StartTrainAsync(grads.RawDataReadOnly(), hess.RawDataReadOnly(),
                            is_first_tree, /*retained_leaf_buf=*/nullptr, /*retained_leaf_size=*/0,
                            state);
    } else {
      slot->StartTrainAsync(grads.RawDataReadOnly(), hess.RawDataReadOnly(),
                            is_first_tree, /*retained_leaf_buf=*/nullptr, /*retained_leaf_size=*/0,
                            state);
    }
    *out_active_step =
        (state->phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kWholeDeviceTree &&
         state->phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kWholeDeviceOblivious &&
         state->phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kDoneSync &&
         state->phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kSelectiveReadyFinalize);
  };

  // Shared helper: finalize one finished tree on slot w for member k, update scores & enqueue valid loss.
  const auto finalize_member_tree = [&](const int k, const int w, const bool skip_this,
                                        CUDASingleGPUTreeLearner::AsyncTrainState* state,
                                        bool* out_has_metric_event) {
    MemberState& m = *members_[k];
    CUDASingleGPUTreeLearner* const slot = slots_[w];
    cudaStream_t exec_stream = slot->multiclass_exec_stream();
    const bool is_first_tree = m.trees.empty();
    if (out_has_metric_event != nullptr) {
      *out_has_metric_event = false;
    }

    std::unique_ptr<Tree> tree;
    if (!skip_this) {
      tree.reset(slot->FinalizeTrainAsync(state));
    }

    const int prev_trees = static_cast<int>(m.trees.size());
    const bool use_breiman_rf = m.is_rf && m.config.rf_breiman_leaves && obj_kind_ == ObjKind::kBinary &&
                                m.config.focal_gamma <= 0.0 && m.config.focal_alpha < 0.0 &&
                                m.config.asl_gamma_neg <= 0.0 && m.config.binary_pos_margin <= 0.0;
    if (tree != nullptr && tree->num_leaves() > 1 && tree->is_cuda_tree()) {
      CUDATree* cuda_tree = static_cast<CUDATree*>(tree.get());
      if (m.is_rf) {
        if (use_breiman_rf) {
          const data_size_t* rf_bag_idx = nullptr;
          data_size_t rf_bag_cnt = num_data_;
          const uint8_t* rf_rm = nullptr;
          if (m.has_dyn_bag) {
            rf_bag_idx = m.dyn_bag_indices.RawDataReadOnly();
            rf_bag_cnt = m.dyn_bag_cnt;
            if (m.has_member_row_mult) {
              rf_rm = m.d_eff_row_mult.RawDataReadOnly();
            }
          } else if (m.has_member_row_mult) {
            if (m.static_indices_ptr != nullptr && m.static_train_cnt < num_data_) {
              rf_bag_idx = m.static_indices_ptr;
              rf_bag_cnt = m.static_train_cnt;
            }
            rf_rm = m.row_mult_ptr;
          }
          const int* leaf_map = slot->CUDATrainingLeafMap();
          if (leaf_map == nullptr && rf_bag_cnt > 0) {
            std::lock_guard<std::mutex> lk(legacy_stream0_mu);
            if (slot_rf_leaf_map_buf_[w].Size() < static_cast<size_t>(num_data_)) {
              slot_rf_leaf_map_buf_[w].Resize(static_cast<size_t>(num_data_));
            }
            SynchronizeCUDAStream(exec_stream, __FILE__, __LINE__);
            cuda_tree->LeafIndexOnDevice(train_data_, nullptr, num_data_, slot_rf_leaf_map_buf_[w].RawData());
            SynchronizeCUDADevice(__FILE__, __LINE__);
            leaf_map = slot_rf_leaf_map_buf_[w].RawDataReadOnly();
          }
          const label_t* d_w = has_dataset_weights_ ? cuda_weights_.RawDataReadOnly() : nullptr;
          const double wp_num = m.label_w_pos * m.train_prior;
          const double wp_den = wp_num + m.label_w_neg * (1.0 - m.train_prior);
          const double breiman_prior = (wp_den > 0.0) ? (wp_num / wp_den) : 0.5;
          EnsembleLaunchBreimanBinaryRFLeaves(
              leaf_map, rf_bag_idx, rf_bag_cnt, cuda_labels_.RawDataReadOnly(), d_w, rf_rm,
              breiman_prior, m.config.rf_leaf_smoothing, static_cast<double>(m.config.sigmoid),
              m.label_w_neg, m.label_w_pos, cuda_tree->num_leaves(),
              reinterpret_cast<ExactSumDigit*>(slot_rf_leaf_buf_[w].RawData()),
              cuda_tree->cuda_leaf_value_ref(), exec_stream);
          cuda_tree->SyncLeafValuesToHostOnStream(exec_stream);
        } else if (std::fabs(m.init_score) > kEpsilon) {
          cuda_tree->AddBiasOnStream(m.init_score, exec_stream);
        }
        EnsembleLaunchScaleDouble(m.cuda_scores.RawData(), static_cast<double>(prev_trees), num_data_, exec_stream);
      } else {
        const double lr_use = m.is_dart ? m.dart_shrinkage_rate : m.learning_rate;
        cuda_tree->ShrinkageOnStream(lr_use, exec_stream);
      }
      slot->AddPredictionToScore(cuda_tree, m.cuda_scores.RawData());

      const data_size_t* dart_bag_idx = nullptr;
      data_size_t dart_bag_cnt = num_data_;
      if (m.has_dyn_bag) {
        dart_bag_idx = m.dyn_bag_indices.RawDataReadOnly();
        dart_bag_cnt = m.dyn_bag_cnt;
        if (m.dyn_bag_cnt < num_data_) {
          const data_size_t inactive_cnt = num_data_ - m.dyn_bag_cnt;
          cuda_tree->AddPredictionToScoreOnStream(
              train_data_, m.dyn_bag_indices.RawDataReadOnly() + m.dyn_bag_cnt,
              inactive_cnt, m.cuda_scores.RawData(), exec_stream, &slot_score_staging_[w]);
        }
      } else if (m.has_member_row_mult && m.static_indices_ptr != nullptr && m.static_train_cnt < num_data_) {
        dart_bag_idx = m.static_indices_ptr;
        dart_bag_cnt = m.static_train_cnt;
        const data_size_t inactive_cnt = num_data_ - m.static_train_cnt;
        cuda_tree->AddPredictionToScoreOnStream(
            train_data_, m.static_indices_ptr + m.static_train_cnt,
            inactive_cnt, m.cuda_scores.RawData(), exec_stream, &slot_score_staging_[w]);
      }
      if (m.is_rf) {
        EnsembleLaunchScaleDouble(
            m.cuda_scores.RawData(), 1.0 / static_cast<double>(prev_trees + 1), num_data_, exec_stream);
      }
      if (m.is_dart && m.dart_cache != nullptr) {
        const int new_tree_idx = static_cast<int>(m.trees.size());
        const int* in_bag_map = slot->CUDATrainingLeafMap();
        m.dart_cache->CaptureFromTrainingTree(
            new_tree_idx, cuda_tree, train_data_, in_bag_map, dart_bag_idx, dart_bag_cnt, exec_stream);
      }

      if (!m.is_rf && is_first_tree && std::fabs(m.init_score) > kEpsilon) {
        const double prev_shrink = cuda_tree->shrinkage();
        cuda_tree->AddBiasOnStream(m.init_score, exec_stream);
        if (m.is_dart) {
          cuda_tree->SetShrinkage(prev_shrink);
          m.dart_tree0_bias = m.init_score;
        }
      }
      slot_trained_[w] = 1u;
      m.trees.push_back(std::move(tree));
      if (m.is_dart) {
        DartNormalizeForMember(&m, exec_stream);
      }
    } else {
      double rf_root_residual = 0.0;
      if (tree == nullptr) {
        tree.reset(new Tree(2, false, false));
      } else {
        if (tree->is_cuda_tree()) {
          SynchronizeCUDAStream(exec_stream, __FILE__, __LINE__);
        }
        if (m.is_rf && !use_breiman_rf && !skip_this && tree->num_leaves() >= 1) {
          const double leaf0 = tree->LeafOutput(0);
          if (std::isfinite(leaf0)) {
            rf_root_residual = leaf0;
          }
        }
      }
      double const_val = is_first_tree ? m.init_score : 0.0;
      if (soft_labels_ && is_first_tree && !m.is_rf && !m.config.boost_from_average) {
        // a first tree without a split predicts the mean label, as in GBDT::TrainOneIter
        const_val = m.auto_init_score;
        EnsembleLaunchAddScalarDouble(m.cuda_scores.RawData(), const_val, num_data_, exec_stream);
      }
      if (m.is_rf) {
        if (use_breiman_rf) {
          const double wp_num = m.label_w_pos * m.train_prior;
          const double wp_den = wp_num + m.label_w_neg * (1.0 - m.train_prior);
          const double breiman_prior = (wp_den > 0.0) ? (wp_num / wp_den) : 0.5;
          if (!skip_this) {
            const data_size_t* rf_bag_idx = nullptr;
            data_size_t rf_bag_cnt = num_data_;
            const uint8_t* rf_rm = nullptr;
            if (m.has_dyn_bag) {
              rf_bag_idx = m.dyn_bag_indices.RawDataReadOnly();
              rf_bag_cnt = m.dyn_bag_cnt;
              if (m.has_member_row_mult) {
                rf_rm = m.d_eff_row_mult.RawDataReadOnly();
              }
            } else if (m.has_member_row_mult) {
              if (m.static_indices_ptr != nullptr && m.static_train_cnt < num_data_) {
                rf_bag_idx = m.static_indices_ptr;
                rf_bag_cnt = m.static_train_cnt;
              }
              rf_rm = m.row_mult_ptr;
            }
            const label_t* d_w = has_dataset_weights_ ? cuda_weights_.RawDataReadOnly() : nullptr;
            EnsembleLaunchBreimanBinaryRFLeaves(
                nullptr, rf_bag_idx, rf_bag_cnt, cuda_labels_.RawDataReadOnly(), d_w, rf_rm,
                breiman_prior, m.config.rf_leaf_smoothing, static_cast<double>(m.config.sigmoid),
                m.label_w_neg, m.label_w_pos, 1,
                reinterpret_cast<ExactSumDigit*>(slot_rf_leaf_buf_[w].RawData()),
                slot_rf_leaf_buf_[w].RawData() + 2 * kExactSumDigits, exec_stream);
            CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
                &const_val, slot_rf_leaf_buf_[w].RawDataReadOnly() + 2 * kExactSumDigits, sizeof(double),
                cudaMemcpyDeviceToHost, exec_stream));
            SynchronizeCUDAStream(exec_stream, __FILE__, __LINE__);
          } else {
            const double bp = std::min(1.0 - 1e-6, std::max(1e-6, breiman_prior));
            const double inv_sig = (std::fabs(m.config.sigmoid) > kEpsilon) ? (1.0 / m.config.sigmoid) : 1.0;
            const_val = std::log(bp / (1.0 - bp)) * inv_sig;
          }
        } else {
          const_val = m.init_score + rf_root_residual;
        }
      }
      if (!m.is_rf && is_first_tree && std::fabs(const_val) > kEpsilon) {
        m.dart_tree0_bias = const_val;
      }
      tree->AsConstantTree(const_val, num_data_);
      if (m.is_rf) {
        EnsembleLaunchScaleDouble(m.cuda_scores.RawData(), static_cast<double>(prev_trees), num_data_, exec_stream);
        EnsembleLaunchAddScalarDouble(m.cuda_scores.RawData(), const_val, num_data_, exec_stream);
        EnsembleLaunchScaleDouble(
            m.cuda_scores.RawData(), 1.0 / static_cast<double>(prev_trees + 1), num_data_, exec_stream);
      }
      if (!skip_this) {
        slot_trained_[w] = 1u;
      }
      m.trees.push_back(std::move(tree));
      if (m.is_dart) {
        DartRestoreDroppedForMember(&m, exec_stream);
        m.dart_cum_scale.push_back(1.0);
        if (!m.config.uniform_drop && static_cast<int>(m.dart_tree_weight.size()) < static_cast<int>(m.trees.size())) {
          m.dart_tree_weight.push_back(m.dart_shrinkage_rate);
          m.dart_sum_weight += m.dart_shrinkage_rate;
        }
      }
    }

    if (IsCVMember(m) && m.valid_cnt > 0) {
      const bool member_needs_valid_eval =
          need_valid_metrics || use_mean_es || (use_per_fold_es && m.eff_es_rounds > 0);
      if (member_needs_valid_eval) {
        if (obj_kind_ == ObjKind::kRanking) {
          if (use_gpu_ranking_ndcg_) {
            const size_t fid = static_cast<size_t>(m.spec.fold_id);
            const data_size_t num_q = (fid < cuda_fold_valid_query_meta_.size())
                                          ? static_cast<data_size_t>(cuda_fold_valid_query_meta_[fid].Size())
                                          : 0;
            const RankingValidQueryMeta* d_qm =
                (num_q > 0) ? cuda_fold_valid_query_meta_[fid].RawDataReadOnly() : nullptr;
            const int num_lg = static_cast<int>(cuda_ranking_label_gain_.Size());
            if (defer_valid_loss_d2h) {
              double* out_slot = cuda_valid_loss_history_.RawData() +
                                 static_cast<size_t>(m.trained_iters) * static_cast<size_t>(K) + static_cast<size_t>(k);
              EnsembleLaunchRankingNDCGSum(
                  m.cuda_scores.RawDataReadOnly(), cuda_labels_.RawDataReadOnly(),
                  d_qm, num_q, cuda_ranking_label_gain_.RawDataReadOnly(), num_lg,
                  cuda_ranking_discount_.RawDataReadOnly(), ranking_eval_at_, max_valid_q_cnt_,
                  slot_ndcg_query_buf_[w].RawData(), out_slot, exec_stream);
            } else {
              EnsembleLaunchRankingNDCGSum(
                  m.cuda_scores.RawDataReadOnly(), cuda_labels_.RawDataReadOnly(),
                  d_qm, num_q, cuda_ranking_label_gain_.RawDataReadOnly(), num_lg,
                  cuda_ranking_discount_.RawDataReadOnly(), ranking_eval_at_, max_valid_q_cnt_,
                  slot_ndcg_query_buf_[w].RawData(), cuda_metric_buf_.RawData() + k, exec_stream);
              CopyFromCUDADeviceToHostAsync<double>(
                  pinned_metric_sums_ + k, cuda_metric_buf_.RawDataReadOnly() + k,
                  1, exec_stream, __FILE__, __LINE__);
              CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_metric_done_events_[w], exec_stream));
              if (out_has_metric_event != nullptr) {
                *out_has_metric_event = true;
              }
            }
          } else {
            pinned_metric_sums_[k] = ComputeMemberRankingNDCGSum(m, w, exec_stream);
            CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_metric_done_events_[w], exec_stream));
            if (out_has_metric_event != nullptr) {
              *out_has_metric_event = true;
            }
          }
        } else if (m.eff_valid_metric_kind == EnsembleValidMetricKind::kBinaryAveragePrecision ||
                   m.eff_valid_metric_kind == EnsembleValidMetricKind::kBinaryAUC) {
          pinned_metric_sums_[k] = ComputeMemberBinaryRankingMetric(
              m, w, exec_stream,
              m.eff_valid_metric_kind == EnsembleValidMetricKind::kBinaryAveragePrecision);
          CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_metric_done_events_[w], exec_stream));
          if (out_has_metric_event != nullptr) {
            *out_has_metric_event = true;
          }
        } else {
          const label_t* d_w = has_dataset_weights_ ? cuda_weights_.RawDataReadOnly() : nullptr;
          if (defer_valid_loss_d2h) {
            double* out_slot = cuda_valid_loss_history_.RawData() +
                               static_cast<size_t>(m.trained_iters) * static_cast<size_t>(K) + static_cast<size_t>(k);
            EnsembleLaunchValidLossSum(
                m.cuda_scores.RawDataReadOnly(), cuda_labels_.RawDataReadOnly(), d_w,
                m.valid_indices_ptr, m.valid_cnt,
                m.eff_valid_metric_kind, static_cast<double>(m.config.sigmoid),
                static_cast<double>(m.config.focal_gamma), static_cast<double>(m.config.focal_alpha),
                m.val_score_offset, LossBlockSums(w), out_slot, exec_stream, /*zero_output=*/false);
          } else {
            EnsembleLaunchValidLossSum(
                m.cuda_scores.RawDataReadOnly(), cuda_labels_.RawDataReadOnly(), d_w,
                m.valid_indices_ptr, m.valid_cnt,
                m.eff_valid_metric_kind, static_cast<double>(m.config.sigmoid),
                static_cast<double>(m.config.focal_gamma), static_cast<double>(m.config.focal_alpha),
                m.val_score_offset, LossBlockSums(w), cuda_metric_buf_.RawData() + k, exec_stream,
                /*zero_output=*/true);
            CopyFromCUDADeviceToHostAsync<double>(
                pinned_metric_sums_ + k, cuda_metric_buf_.RawDataReadOnly() + k,
                1, exec_stream, __FILE__, __LINE__);
            CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_metric_done_events_[w], exec_stream));
            if (out_has_metric_event != nullptr) {
              *out_has_metric_event = true;
            }
          }
        }
      }
    }
    ++m.trained_iters;
    m.grown_iters += (skip_this || (m.has_dyn_bag && m.dyn_bag_cnt <= 0)) ? 0 : 1;
    atomic_trees_trained.fetch_add(1, std::memory_order_relaxed);
  };

  // Helper: execute one lockstep iteration for a wave of active (slot_idx, member_idx) pairs (used for mean-ES).
  const auto run_batch_step = [&](const std::vector<int>& active_members,
                                  const std::vector<int>& slot_map,
                                  const std::vector<std::vector<int>>& per_member_samples,
                                  std::vector<bool>* slot_has_metric_event) {
    const int wave_len = static_cast<int>(active_members.size());
    std::vector<bool> skip_train(static_cast<size_t>(wave_len), false);
    std::vector<bool> need_dyn_bag_vec(static_cast<size_t>(wave_len), false);

    for (int i = 0; i < wave_len; ++i) {
      const int k = active_members[i];
      MemberState& m = *members_[k];
      if (!m.need_train) {
        skip_train[static_cast<size_t>(i)] = true;
        continue;
      }
      need_dyn_bag_vec[static_cast<size_t>(i)] =
          m.is_dynamic_rus || (m.config.bagging_fraction < 1.0 - kEpsilon && m.config.bagging_freq > 0);
    }

    std::vector<CUDASingleGPUTreeLearner::AsyncTrainState> states(static_cast<size_t>(wave_len));
    std::vector<bool> active_step(static_cast<size_t>(wave_len), false);

    // 0. Before switching any slot owner, save discretizer error-feedback residuals for any slot
    // whose current owner is being evicted or moved to a different slot so lockstep multi-wave
    // fixed-point training preserves exact per-member residuals independent of slot count / VRAM.
    const int num_slots = static_cast<int>(slots_.size());
    std::vector<int> incoming_slot_for_member(members_.size(), -1);
    std::vector<int> incoming_member_for_slot(static_cast<size_t>(num_slots), -1);
    for (int i = 0; i < wave_len; ++i) {
      if (skip_train[static_cast<size_t>(i)]) {
        continue;
      }
      incoming_slot_for_member[static_cast<size_t>(active_members[i])] = slot_map[i];
      incoming_member_for_slot[static_cast<size_t>(slot_map[i])] = active_members[i];
    }
    for (int s = 0; s < num_slots; ++s) {
      const int prev_k = slot_config_owner_[s];
      if (slot_trained_[s] == 0u || prev_k < 0 || prev_k >= static_cast<int>(members_.size())) {
        continue;
      }
      const int next_on_s = incoming_member_for_slot[static_cast<size_t>(s)];
      const int target_slot_for_prev = incoming_slot_for_member[static_cast<size_t>(prev_k)];
      const bool evicted = (next_on_s >= 0 && next_on_s != prev_k);
      const bool moved = (target_slot_for_prev >= 0 && target_slot_for_prev != s);
      if (!evicted && !moved) {
        continue;
      }
      cudaStream_t prev_stream = slots_[s]->multiclass_exec_stream();
      SynchronizeCUDAStream(prev_stream, __FILE__, __LINE__);
      MemberState& prev_m = *members_[prev_k];
      prev_m.saved_col_sampler_random = slots_[s]->mutable_col_sampler()->GetRandom();
      if (prev_m.need_train && !prev_m.finished && prev_m.trained_iters < prev_m.max_iters) {
        slots_[s]->SaveDiscretizerErrorFeedback(&prev_m.saved_ef_residuals, prev_stream);
        if (slots_[s]->HasCEGBState()) {
          slots_[s]->SaveCEGBHistory(&prev_m.saved_cegb_history, prev_stream);
        }
      } else {
        prev_m.saved_ef_residuals.clear();
        prev_m.saved_cegb_history = CUDASingleGPUTreeLearner::CEGBHistorySnapshot{};
      }
      slot_config_owner_[s] = -1;
    }

    // 1a. Switch slot configs (if needed) and enqueue dynamic bagging kernels concurrently.
    std::vector<bool> launched_dyn_bag(static_cast<size_t>(wave_len), false);
    bool any_dyn_bag = false;
    for (int i = 0; i < wave_len; ++i) {
      if (skip_train[static_cast<size_t>(i)]) {
        continue;
      }
      const int k = active_members[i];
      const int w = slot_map[i];
      MemberState& m = *members_[k];
      cudaStream_t exec_stream = slots_[w]->multiclass_exec_stream();

      ConfigureSlotForMember(w, k, exec_stream);

      const int m_it = m.trained_iters;
      const int eff_bag_freq = (m.config.bagging_freq > 0) ? m.config.bagging_freq : 1;
      if (need_dyn_bag_vec[static_cast<size_t>(i)] && (m_it % eff_bag_freq == 0 || !m.has_dyn_bag)) {
        StartDynamicBagOnStreamAsync(&m, m_it, w, exec_stream);
        CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_bag_done_events_[w], exec_stream));
        launched_dyn_bag[static_cast<size_t>(i)] = true;
        any_dyn_bag = true;
      }
    }

    // 1b. Launch gradient computation + StartTrainAsync on each slot's stream.
    const auto launch_train_one = [&](const int i) {
      const int k = active_members[i];
      const int w = slot_map[i];
      MemberState& m = *members_[k];
      const bool need_dyn_bag = need_dyn_bag_vec[static_cast<size_t>(i)];

      if (need_dyn_bag) {
        if (launched_dyn_bag[static_cast<size_t>(i)]) {
          CUDASUCCESS_OR_FATAL(cudaEventSynchronize(slot_bag_done_events_[w]));
          m.dyn_bag_cnt = pinned_bag_meta_[2 * w];
          m.dyn_first_active_row = (m.dyn_bag_cnt > 0) ? pinned_bag_meta_[2 * w + 1] : 0;
          m.has_dyn_bag = true;
        }
        if (m.dyn_bag_cnt <= 0) {
          skip_train[static_cast<size_t>(i)] = true;
          return;
        }
      }
      // with by-level sampling the tree's sample stays with its level key: a member draws it here, after an empty bag
      // was ruled out
      const std::vector<int>* col_sample = &per_member_samples[static_cast<size_t>(i)];
      if (col_sample->empty() && !shared_feature_sampling_ && m.config.feature_fraction_bylevel < 1.0 &&
          m.col_sampler->need_reset_bytree()) {
        m.col_sampler->ResetByTree();
        col_sample = &m.col_sampler->used_feature_indices();
      }
      bool act = false;
      launch_grad_and_start_tree(k, w, need_dyn_bag, *col_sample,
                                 &states[static_cast<size_t>(i)], &act);
      active_step[static_cast<size_t>(i)] = act;
    };

    if (!any_dyn_bag) {
      for (int i = 0; i < wave_len; ++i) {
        if (!skip_train[static_cast<size_t>(i)]) {
          launch_train_one(i);
        }
      }
    } else {
      std::vector<bool> launched_train(static_cast<size_t>(wave_len), false);
      int to_launch = 0;
      for (int i = 0; i < wave_len; ++i) {
        if (skip_train[static_cast<size_t>(i)]) {
          launched_train[static_cast<size_t>(i)] = true;
        } else if (!launched_dyn_bag[static_cast<size_t>(i)]) {
          launch_train_one(i);
          launched_train[static_cast<size_t>(i)] = true;
        } else {
          ++to_launch;
        }
      }
      while (to_launch > 0) {
        bool progressed = false;
        for (int i = 0; i < wave_len; ++i) {
          if (launched_train[static_cast<size_t>(i)]) {
            continue;
          }
          const cudaError_t q = cudaEventQuery(slot_bag_done_events_[slot_map[i]]);
          if (q == cudaSuccess) {
            launch_train_one(i);
            launched_train[static_cast<size_t>(i)] = true;
            --to_launch;
            progressed = true;
          } else if (q != cudaErrorNotReady) {
            CUDASUCCESS_OR_FATAL(q);
          }
        }
        if (!progressed) {
          for (int i = 0; i < wave_len; ++i) {
            if (!launched_train[static_cast<size_t>(i)]) {
              launch_train_one(i);
              launched_train[static_cast<size_t>(i)] = true;
              --to_launch;
              break;
            }
          }
        }
      }
    }

    // 2. Step any selective trees in lockstep across the wave.
    bool any_stepping = true;
    while (any_stepping) {
      any_stepping = false;
      for (int i = 0; i < wave_len; ++i) {
        if (!active_step[static_cast<size_t>(i)]) {
          continue;
        }
        active_step[static_cast<size_t>(i)] =
            slots_[slot_map[i]]->StepTrainAsync(&states[static_cast<size_t>(i)]);
        if (active_step[static_cast<size_t>(i)]) {
          any_stepping = true;
        }
      }
    }

    // 3. Finalize finished trees.
    std::vector<bool> finalized(static_cast<size_t>(wave_len), false);
    int remaining = wave_len;
    const auto finalize_one = [&](const int i) {
      bool has_ev = false;
      finalize_member_tree(active_members[i], slot_map[i], skip_train[static_cast<size_t>(i)],
                           &states[static_cast<size_t>(i)], &has_ev);
      if (has_ev && slot_has_metric_event != nullptr) {
        (*slot_has_metric_event)[static_cast<size_t>(slot_map[i])] = true;
      }
      finalized[static_cast<size_t>(i)] = true;
      --remaining;
    };

    while (remaining > 0) {
      bool progressed = false;
      for (int i = 0; i < wave_len; ++i) {
        if (finalized[static_cast<size_t>(i)]) {
          continue;
        }
        if (skip_train[static_cast<size_t>(i)]) {
          finalize_one(i);
          progressed = true;
          continue;
        }
        const auto phase = states[static_cast<size_t>(i)].phase;
        if (phase == CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kDoneSync ||
            phase == CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kSelectiveReadyFinalize) {
          finalize_one(i);
          progressed = true;
          continue;
        }
        const cudaError_t q = cudaEventQuery(slots_[slot_map[i]]->multiclass_done_event());
        if (q == cudaSuccess) {
          finalize_one(i);
          progressed = true;
        } else if (q != cudaErrorNotReady) {
          CUDASUCCESS_OR_FATAL(q);
        }
      }
      if (!progressed) {
        for (int i = 0; i < wave_len; ++i) {
          if (!finalized[static_cast<size_t>(i)]) {
            finalize_one(i);
            break;
          }
        }
      }
    }

    if (atomic_trees_trained.load(std::memory_order_relaxed) <= static_cast<int64_t>(2 * S)) {
      size_t f_cur = 0, t_cur = 0;
      CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&f_cur, &t_cur));
      LogMemorySnapshot("training", f_cur);
      min_free_vram = std::min(min_free_vram, f_cur);
    }
  };

  // Snapshot pre-growth available VRAM once before any giant-leaf (>256) slot expands, so every
  // scheduler path (multiclass, Phase 1, Phase 2 oblivious, and lockstep mean-ES) uses a single
  // consistent, non-oscillating giant concurrency limit. When all members are giant, EnsureSlots()
  // already sized the pool S to the giant limit so all S slots remain usable.
  constexpr int kTrainGiantLeafThreshold = 256;
  bool any_normal_member_train = false;
  int max_giant_leaves_any = 0;
  int total_giant_members = 0;
  for (int k = 0; k < K; ++k) {
    if (members_[k]->config.num_leaves <= kTrainGiantLeafThreshold) {
      any_normal_member_train = true;
    } else {
      ++total_giant_members;
      max_giant_leaves_any = std::max(max_giant_leaves_any, members_[k]->config.num_leaves);
    }
  }
  size_t train_avail_vram = 0;
  if (total_giant_members > 0 && S > 1 && any_normal_member_train) {
    size_t f_tr = 0, t_tr = 0;
    CUDASUCCESS_OR_FATAL(QueryAvailableGPUMemory(&f_tr, &t_tr));
    const size_t res_tr = Reserve(t_tr);
    train_avail_vram = (f_tr > res_tr) ? (f_tr - res_tr) : 0ULL;
  }
  const size_t train_total_bins = TotalFeatureBins(train_data_);
  const bool train_has_hc_cat = HasHighCardCatBins(train_data_);
  const auto resolve_giant_cap = [&](const int max_gl) -> int {
    if (max_gl <= kTrainGiantLeafThreshold || S <= 1 || !any_normal_member_train) {
      return S;
    }
    return ComputeGiantSlotLimit(S, train_avail_vram, train_total_bins, max_gl, train_has_hc_cat);
  };
  const int train_giant_cap = resolve_giant_cap(max_giant_leaves_any);

  // Use wave-outer scheduling whenever members do not need cross-wave mean-ES synchronization.
  // Keeping each member pinned to one slot for all its iterations avoids ResetConfig / CUDA graph
  // teardown thrashing across waves when K > S. Also route mean-ES through lockstep waves whenever
  // giant-leaf (>256 leaves) members exceed the VRAM-safe concurrent giant slot cap.
  const bool mean_es_needs_giant_waves =
      use_mean_es && obj_kind_ != ObjKind::kMulticlass && total_giant_members > train_giant_cap;
  const bool need_lockstep_waves =
      (((K > S) || mean_es_needs_giant_waves) && use_mean_es) ||
      (mean_es_barrier != nullptr && obj_kind_ != ObjKind::kMulticlass);

  int completed_iters = 0;

  if (obj_kind_ == ObjKind::kMulticlass) {
    // Class-parallel event-driven multi-stream multiclass execution across S = min(K * C, effective_max_slots)
    // slots (supports K <= S and K > S, both mean and per-fold ES, deferred valid-loss D2H when ES is off,
    // dynamic bagging, oblivious & leaf-wise trees, and TimeSeriesSplit).
    const bool use_shared_col =
        shared_feature_sampling_ && shared_col_sampler_ != nullptr && shared_col_sampler_->need_reset_bytree();
    std::vector<std::vector<int>> shared_samples_mc;
    if (use_shared_col) {
      const size_t total_mc_trees = static_cast<size_t>(max_global_iters) * static_cast<size_t>(num_class_);
      shared_samples_mc.resize(total_mc_trees);
      for (size_t t_idx = 0; t_idx < total_mc_trees; ++t_idx) {
        shared_col_sampler_->ResetByTree();
        shared_samples_mc[t_idx] = shared_col_sampler_->used_feature_indices();
      }
    }
    std::vector<double> last_member_metric(static_cast<size_t>(K), 0.0);
    std::vector<int> member_last_eval_iter(static_cast<size_t>(K), 0);
    std::vector<uint8_t> member_mc_done_recorded(static_cast<size_t>(K), 0u);
    std::vector<int> mc_grad_buf_last_member(mc_grad_bufs_.size(), -1);
    if (has_fold_masks_ && need_valid_metrics && !defer_valid_loss_d2h) {
      result.valid_metrics.reserve(static_cast<size_t>(max_global_iters) * static_cast<size_t>(K));
    }
    const label_t* d_w = has_dataset_weights_ ? cuda_weights_.RawDataReadOnly() : nullptr;
    const int max_mc_batch = std::max(1, std::min<int>(S, static_cast<int>(mc_grad_bufs_.size())));

    enum class McSlotPhase : uint8_t { kIdle = 0, kStep = 1, kWait = 2, kDone = 3 };

    for (int it = 0; it < max_global_iters; ++it) {
      std::vector<int> active;
      active.reserve(static_cast<size_t>(K));
      for (int k = 0; k < K; ++k) {
        if (!members_[k]->finished && it < members_[k]->max_iters) {
          active.push_back(k);
        } else {
          ++result.stats.idle_member_steps;
        }
      }
      if (mean_es_barrier != nullptr) {
        bool any_dl = false;
        if (mean_es_barrier->PreStep(active.empty(), check_and_mark_deadline(), &any_dl)) {
          if (any_dl) {
            time_limit_hit.store(true, std::memory_order_relaxed);
          }
          break;
        }
      } else if (active.empty() || check_and_mark_deadline()) {
        break;
      }

      std::vector<bool> member_evaluated(static_cast<size_t>(K), false);
      std::vector<int> member_last_slot(static_cast<size_t>(K), -1);
      const int num_active = static_cast<int>(active.size());

      // Partition active members into giant (>256 leaves) and normal batches when train_giant_cap < S
      // so giant multiclass members occupy at most train_giant_cap slots (strictly slots [0, cap))
      // and never expand slots >= train_giant_cap into giant histograms.
      std::vector<std::vector<int>> mc_batches;
      if (train_giant_cap < S && total_giant_members > 0) {
        std::vector<int> mc_giants;
        std::vector<int> mc_normals;
        for (const int k : active) {
          if (members_[k]->config.num_leaves > kTrainGiantLeafThreshold) {
            mc_giants.push_back(k);
          } else {
            mc_normals.push_back(k);
          }
        }
        size_t gp = 0;
        size_t np = 0;
        while (gp < mc_giants.size() || np < mc_normals.size()) {
          std::vector<int> batch;
          int g_in_batch = 0;
          while (g_in_batch < train_giant_cap && gp < mc_giants.size() &&
                 static_cast<int>(batch.size()) < max_mc_batch) {
            batch.push_back(mc_giants[gp++]);
            ++g_in_batch;
          }
          const int max_n_slots = S - ((g_in_batch > 0) ? train_giant_cap : 0);
          int n_in_batch = 0;
          while (n_in_batch < max_n_slots && np < mc_normals.size() &&
                 static_cast<int>(batch.size()) < max_mc_batch) {
            batch.push_back(mc_normals[np++]);
            ++n_in_batch;
          }
          mc_batches.push_back(std::move(batch));
        }
      } else {
        for (int batch_start = 0; batch_start < num_active; batch_start += max_mc_batch) {
          const int B = std::min(max_mc_batch, num_active - batch_start);
          mc_batches.emplace_back(active.begin() + batch_start, active.begin() + batch_start + B);
        }
      }

      for (const std::vector<int>& batch_members : mc_batches) {
        const int B = static_cast<int>(batch_members.size());

        // 1. Deterministically partition S slots contiguously across the B active members in this batch.
        //    Members requiring sequential per-class execution (stateful CEGB or non-quantized oblivious
        //    with feature_fraction_bynode < 1) are capped at 1 slot so model-wide state & RNG stay exact.
        //    Giant (>256 leaves) members are placed first in batch_members and collectively capped at
        //    train_giant_cap slots so only slots [0, train_giant_cap) ever hold giant histograms.
        std::vector<int> slot_count(static_cast<size_t>(B), 1);
        std::vector<int> member_slot_cap(static_cast<size_t>(B), num_class_);
        int giant_slots_used = 0;
        for (int b = 0; b < B; ++b) {
          const auto& mb = *members_[batch_members[static_cast<size_t>(b)]];
          const auto& cfg_b = mb.config;
          if (mb.needs_serial_multiclass) {
            member_slot_cap[static_cast<size_t>(b)] = 1;
          }
          if (cfg_b.num_leaves > kTrainGiantLeafThreshold) {
            member_slot_cap[static_cast<size_t>(b)] =
                std::min(member_slot_cap[static_cast<size_t>(b)], train_giant_cap);
            ++giant_slots_used;
          }
        }
        int extra_slots = S - B;
        while (extra_slots > 0) {
          bool added_any = false;
          for (int b = 0; b < B && extra_slots > 0; ++b) {
            const bool is_giant_b =
                members_[batch_members[static_cast<size_t>(b)]]->config.num_leaves > kTrainGiantLeafThreshold;
            if (is_giant_b && giant_slots_used >= train_giant_cap) {
              continue;
            }
            if (slot_count[static_cast<size_t>(b)] < member_slot_cap[static_cast<size_t>(b)]) {
              ++slot_count[static_cast<size_t>(b)];
              if (is_giant_b) {
                ++giant_slots_used;
              }
              --extra_slots;
              added_any = true;
            }
          }
          if (!added_any) {
            break;
          }
        }
        std::vector<int> slot_begin(static_cast<size_t>(B), 0);
        int used_slots = 0;
        for (int b = 0; b < B; ++b) {
          slot_begin[static_cast<size_t>(b)] = used_slots;
          used_slots += slot_count[static_cast<size_t>(b)];
        }
        std::vector<int> slot_to_batch(static_cast<size_t>(used_slots), -1);
        std::vector<int> slot_to_member(static_cast<size_t>(used_slots), -1);
        std::vector<int> slot_rel(static_cast<size_t>(used_slots), 0);
        for (int b = 0; b < B; ++b) {
          const int s0 = slot_begin[static_cast<size_t>(b)];
          const int ns = slot_count[static_cast<size_t>(b)];
          for (int r = 0; r < ns; ++r) {
            slot_to_batch[static_cast<size_t>(s0 + r)] = b;
            slot_to_member[static_cast<size_t>(s0 + r)] = batch_members[static_cast<size_t>(b)];
            slot_rel[static_cast<size_t>(s0 + r)] = r;
          }
        }

        // 2. Save CEGB history and serial ColSampler RNG state for any slot whose active member is being evicted or
        //    moved to a different slot, then configure all used slots (preserving slot_config_owner_ across same-shape
        //    non-serial switches so ConfigureSlotForMember keeps captured CUDA graphs hot via RebindSameShapeConfig,
        //    while per-member member_ef_residuals views keep exact per-class EF residuals with zero copies).
        {
          const int num_slots_mc = static_cast<int>(slots_.size());
          std::vector<int> incoming_slot_mc(members_.size(), -1);
          for (int w = 0; w < used_slots; ++w) {
            const int k = slot_to_member[static_cast<size_t>(w)];
            if (incoming_slot_mc[static_cast<size_t>(k)] < 0) {
              incoming_slot_mc[static_cast<size_t>(k)] = w;
            }
          }
          for (int s = 0; s < num_slots_mc; ++s) {
            const int prev_k = slot_config_owner_[s];
            if (prev_k < 0 || prev_k >= static_cast<int>(members_.size())) {
              continue;
            }
            MemberState& prev_m = *members_[prev_k];
            const bool serial = prev_m.needs_serial_multiclass;
            const bool has_cegb = slots_[s]->HasCEGBState();
            if (!serial && !has_cegb) {
              continue;
            }
            const int next_on_s = (s < used_slots) ? slot_to_member[static_cast<size_t>(s)] : -1;
            const int target_slot = incoming_slot_mc[static_cast<size_t>(prev_k)];
            const bool evicted = (next_on_s >= 0 && next_on_s != prev_k);
            const bool moved = (target_slot >= 0 && target_slot != s);
            if (!evicted && !moved) {
              continue;
            }
            cudaStream_t prev_stream = slots_[s]->multiclass_exec_stream();
            SynchronizeCUDAStream(prev_stream, __FILE__, __LINE__);
            if (serial && slot_trained_[s] != 0u) {
              prev_m.saved_col_sampler_random = slots_[s]->mutable_col_sampler()->GetRandom();
            }
            if (has_cegb) {
              if (prev_m.need_train && !prev_m.finished && prev_m.trained_iters < prev_m.max_iters) {
                slots_[s]->SaveCEGBHistory(&prev_m.saved_cegb_history, prev_stream);
              } else {
                prev_m.saved_cegb_history = CUDASingleGPUTreeLearner::CEGBHistorySnapshot{};
              }
            }
            slot_config_owner_[s] = -1;
          }
        }
        for (int w = 0; w < used_slots; ++w) {
          const int k = slot_to_member[static_cast<size_t>(w)];
          ConfigureSlotForMember(w, k, slots_[w]->multiclass_exec_stream());
        }

        // 3. Enforce strict cross-iteration stream dependency on each member's previous completion event
        //    (safe even when a member moves to a new lead slot s0 after per-fold ES or multi-batch rotation),
        //    run dynamic bagging FIRST, then draw per-member col_samples ONLY for non-skipped members,
        //    and launch multiclass softmax gradients into mc_grad_bufs_[b] (or the member's batch buffers).
        std::vector<bool> need_dyn_bag(static_cast<size_t>(B), false);
        std::vector<bool> launched_dyn_bag(static_cast<size_t>(B), false);
        std::vector<bool> skip_member(static_cast<size_t>(B), false);
        // what each member's trees read: the batch position's buffers, or the member's own under trees_per_gradient > 1
        std::vector<const score_t*> member_grads(static_cast<size_t>(B), nullptr);
        std::vector<const score_t*> member_hess(static_cast<size_t>(B), nullptr);
        std::vector<int> pool_index(static_cast<size_t>(B), -1);
        int pool_used = 0;
        for (int b = 0; b < B; ++b) {
          const int k = batch_members[static_cast<size_t>(b)];
          const int s0 = slot_begin[static_cast<size_t>(b)];
          MemberState& m = *members_[k];
          cudaStream_t grad_stream = slots_[s0]->multiclass_exec_stream();
          if (member_mc_done_recorded[static_cast<size_t>(k)] != 0u) {
            CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(grad_stream, mc_member_done_events_[k], 0));
          }
          const bool pooled = m.config.trees_per_gradient <= 1;
          if (pooled) {
            pool_index[static_cast<size_t>(b)] = pool_used++;
          }
          const int prev_buf_owner =
              pooled ? mc_grad_buf_last_member[static_cast<size_t>(pool_index[static_cast<size_t>(b)])] : -1;
          if (prev_buf_owner >= 0 && prev_buf_owner != k &&
              member_mc_done_recorded[static_cast<size_t>(prev_buf_owner)] != 0u) {
            CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(grad_stream, mc_member_done_events_[prev_buf_owner], 0));
          }
          need_dyn_bag[static_cast<size_t>(b)] =
              (m.config.bagging_fraction < 1.0 - kEpsilon && m.config.bagging_freq > 0);
          const int eff_bag_freq = (m.config.bagging_freq > 0) ? m.config.bagging_freq : 1;
          if (need_dyn_bag[static_cast<size_t>(b)] && (m.trained_iters % eff_bag_freq == 0 || !m.has_dyn_bag)) {
            StartDynamicBagOnStreamAsync(&m, m.trained_iters, s0, grad_stream);
            CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_bag_done_events_[s0], grad_stream));
            launched_dyn_bag[static_cast<size_t>(b)] = true;
          }
        }

        std::vector<std::vector<std::vector<int>>> member_col_samples(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
          const int k = batch_members[static_cast<size_t>(b)];
          const int s0 = slot_begin[static_cast<size_t>(b)];
          const int ns = slot_count[static_cast<size_t>(b)];
          MemberState& m = *members_[k];
          cudaStream_t grad_stream = slots_[s0]->multiclass_exec_stream();
          if (launched_dyn_bag[static_cast<size_t>(b)]) {
            CUDASUCCESS_OR_FATAL(cudaEventSynchronize(slot_bag_done_events_[s0]));
            m.dyn_bag_cnt = pinned_bag_meta_[2 * s0];
            m.dyn_first_active_row = (m.dyn_bag_cnt > 0) ? pinned_bag_meta_[2 * s0 + 1] : 0;
            m.has_dyn_bag = true;
          }
          if (need_dyn_bag[static_cast<size_t>(b)] && m.dyn_bag_cnt <= 0) {
            skip_member[static_cast<size_t>(b)] = true;
            continue;
          }
          if (!use_shared_col && !shared_feature_sampling_ && m.col_sampler->need_reset_bytree()) {
            member_col_samples[static_cast<size_t>(b)].resize(static_cast<size_t>(num_class_));
            for (int c = 0; c < num_class_; ++c) {
              if (m.class_need_train[static_cast<size_t>(c)] != 0u) {
                m.col_sampler->ResetByTree();
                member_col_samples[static_cast<size_t>(b)][static_cast<size_t>(c)] =
                    m.col_sampler->used_feature_indices();
              }
            }
          }
          for (int r = 0; r < ns; ++r) {
            const int w = s0 + r;
            if (need_dyn_bag[static_cast<size_t>(b)]) {
              slots_[w]->SetBaggingData(nullptr, m.dyn_bag_indices.RawDataReadOnly(), m.dyn_bag_cnt);
            } else if (m.has_member_row_mult && m.static_indices_ptr != nullptr && m.static_train_cnt < num_data_) {
              slots_[w]->SetBaggingData(nullptr, m.static_indices_ptr, m.static_train_cnt);
            } else {
              slots_[w]->SetBaggingData(nullptr, nullptr, num_data_);
            }
          }
          const uint8_t* d_rm = nullptr;
          data_size_t first_active = 0;
          if (m.has_member_row_mult) {
            d_rm = need_dyn_bag[static_cast<size_t>(b)] ? m.d_eff_row_mult.RawDataReadOnly() : m.row_mult_ptr;
            first_active = need_dyn_bag[static_cast<size_t>(b)] ? m.dyn_first_active_row : m.first_active_row;
          }
          const bool batched = m.config.trees_per_gradient > 1;
          const size_t gh_elems = static_cast<size_t>(num_data_) * static_cast<size_t>(num_class_);
          if (batched && m.batch_grads.Size() < gh_elems) {
            m.batch_grads.Resize(gh_elems);
            m.batch_hess.Resize(gh_elems);
          }
          const int pb = pool_index[static_cast<size_t>(b)];
          CUDAVector<score_t>& grads = batched ? m.batch_grads : mc_grad_bufs_[pb];
          CUDAVector<score_t>& hess = batched ? m.batch_hess : mc_hess_bufs_[pb];
          member_grads[static_cast<size_t>(b)] = grads.RawData();
          member_hess[static_cast<size_t>(b)] = hess.RawData();
          if (!m.ReuseBatchGradients(num_class_)) {
            EnsembleLaunchMulticlassGradients(
                m.cuda_scores.RawDataReadOnly(), cuda_labels_.RawDataReadOnly(), d_w, d_rm,
                first_active, num_class_, num_data_, grads.RawData(), hess.RawData(), grad_stream);
          }
          if (ns > 1) {
            CUDASUCCESS_OR_FATAL(cudaEventRecord(mc_grad_ready_events_[b], grad_stream));
            for (int r = 1; r < ns; ++r) {
              CUDASUCCESS_OR_FATAL(
                  cudaStreamWaitEvent(slots_[s0 + r]->multiclass_exec_stream(), mc_grad_ready_events_[b], 0));
            }
          }
        }

        // 4. Unified event-driven class-parallel execution across all used_slots (up to 16 concurrent trees).
        std::vector<std::vector<std::unique_ptr<Tree>>> batch_trees(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
          batch_trees[static_cast<size_t>(b)].resize(static_cast<size_t>(num_class_));
        }
        std::vector<CUDASingleGPUTreeLearner::AsyncTrainState> states(static_cast<size_t>(used_slots));
        std::vector<McSlotPhase> slot_phase(static_cast<size_t>(used_slots), McSlotPhase::kIdle);
        std::vector<int> slot_next_c(static_cast<size_t>(used_slots), 0);
        std::vector<int> slot_cur_c(static_cast<size_t>(used_slots), -1);
        int active_mc_slots = used_slots;

        const auto launch_next_class_on_slot = [&](const int w) {
          const int b = slot_to_batch[static_cast<size_t>(w)];
          const int k = slot_to_member[static_cast<size_t>(w)];
          const int ns = slot_count[static_cast<size_t>(b)];
          MemberState& m = *members_[k];
          cudaStream_t exec_stream = slots_[w]->multiclass_exec_stream();
          const bool is_first_tree = (m.trained_iters == 0);

          while (slot_next_c[static_cast<size_t>(w)] < num_class_) {
            const int c = slot_next_c[static_cast<size_t>(w)];
            slot_next_c[static_cast<size_t>(w)] += ns;
            const size_t plane_off = static_cast<size_t>(c) * static_cast<size_t>(num_data_);
            if (skip_member[static_cast<size_t>(b)] || m.class_need_train[static_cast<size_t>(c)] == 0u) {
              std::unique_ptr<Tree> ctree(new Tree(2, false, false));
              double const_val = 0.0;
              if (is_first_tree) {
                if (!m.config.boost_from_average) {
                  const_val = m.auto_init_scores[static_cast<size_t>(c)];
                  EnsembleLaunchAddScalarDouble(m.cuda_scores.RawData() + plane_off, const_val, num_data_, exec_stream);
                } else {
                  const_val = m.init_scores[static_cast<size_t>(c)];
                }
              }
              ctree->AsConstantTree(const_val, num_data_);
              batch_trees[static_cast<size_t>(b)][static_cast<size_t>(c)] = std::move(ctree);
              atomic_trees_trained.fetch_add(1, std::memory_order_relaxed);
              continue;
            }

            const int tree_idx = m.trained_iters * num_class_ + c;
            CUDASingleGPUTreeLearner::TreeCounters tc;
            // the trees a booster of this member alone would have grown before: a class without rows of its own or of
            // the others grows none
            tc.trees = static_cast<uint64_t>(m.grown_iters) * m.trained_classes_before.back() +
                m.trained_classes_before[static_cast<size_t>(c)];
            tc.bynode = static_cast<uint64_t>(tree_idx);
            tc.discretizer = tree_idx;
            tc.extra_trees = static_cast<uint32_t>(tree_idx);
            tc.oblivious = static_cast<uint64_t>(tree_idx);
            tc.honest = static_cast<uint64_t>(tree_idx);
            tc.sparse_oblique = static_cast<uint64_t>(tree_idx);
            slots_[w]->SetTreeCounters(tc);

            if (use_shared_col) {
              slots_[w]->SetNextTreeSample(shared_samples_mc[static_cast<size_t>(tree_idx)]);
            } else if (!member_col_samples[static_cast<size_t>(b)].empty()) {
              slots_[w]->SetNextTreeSample(member_col_samples[static_cast<size_t>(b)][static_cast<size_t>(c)]);
            }

            if (slots_[w]->SlotWillUseLegacyStream0()) {
              std::lock_guard<std::mutex> lk(legacy_stream0_mu);
              slots_[w]->StartTrainAsync(member_grads[static_cast<size_t>(b)] + plane_off,
                                         member_hess[static_cast<size_t>(b)] + plane_off,
                                         is_first_tree, nullptr, 0, &states[static_cast<size_t>(w)]);
            } else {
              slots_[w]->StartTrainAsync(member_grads[static_cast<size_t>(b)] + plane_off,
                                         member_hess[static_cast<size_t>(b)] + plane_off,
                                         is_first_tree, nullptr, 0, &states[static_cast<size_t>(w)]);
            }
            slot_cur_c[static_cast<size_t>(w)] = c;
            const auto st_phase = states[static_cast<size_t>(w)].phase;
            const bool need_step =
                (st_phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kWholeDeviceTree &&
                 st_phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kWholeDeviceOblivious &&
                 st_phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kDoneSync &&
                 st_phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kSelectiveReadyFinalize);
            slot_phase[static_cast<size_t>(w)] = need_step ? McSlotPhase::kStep : McSlotPhase::kWait;
            return;
          }

          CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_mc_done_events_[w], exec_stream));
          slot_cur_c[static_cast<size_t>(w)] = -1;
          slot_phase[static_cast<size_t>(w)] = McSlotPhase::kDone;
          --active_mc_slots;
        };

        const auto finalize_class_on_slot = [&](const int w) {
          const int b = slot_to_batch[static_cast<size_t>(w)];
          const int k = slot_to_member[static_cast<size_t>(w)];
          const int c = slot_cur_c[static_cast<size_t>(w)];
          MemberState& m = *members_[k];
          cudaStream_t exec_stream = slots_[w]->multiclass_exec_stream();
          const bool is_first_tree = (m.trained_iters == 0);
          const size_t plane_off = static_cast<size_t>(c) * static_cast<size_t>(num_data_);
          std::unique_ptr<Tree> tree(slots_[w]->FinalizeTrainAsync(&states[static_cast<size_t>(w)]));
          double* score_plane = m.cuda_scores.RawData() + plane_off;
          if (tree != nullptr && tree->num_leaves() > 1 && tree->is_cuda_tree()) {
            CUDATree* cuda_tree = static_cast<CUDATree*>(tree.get());
            cuda_tree->ShrinkageOnStream(m.learning_rate, exec_stream);
            slots_[w]->AddPredictionToScore(cuda_tree, score_plane);
            if (m.has_dyn_bag && m.dyn_bag_cnt < num_data_) {
              const data_size_t inactive_cnt = num_data_ - m.dyn_bag_cnt;
              cuda_tree->AddPredictionToScoreOnStream(
                  train_data_, m.dyn_bag_indices.RawDataReadOnly() + m.dyn_bag_cnt,
                  inactive_cnt, score_plane, exec_stream, &slot_score_staging_[w]);
            } else if (m.has_member_row_mult && m.static_indices_ptr != nullptr && m.static_train_cnt < num_data_) {
              const data_size_t inactive_cnt = num_data_ - m.static_train_cnt;
              cuda_tree->AddPredictionToScoreOnStream(
                  train_data_, m.static_indices_ptr + m.static_train_cnt,
                  inactive_cnt, score_plane, exec_stream, &slot_score_staging_[w]);
            }
            if (is_first_tree && std::fabs(m.init_scores[static_cast<size_t>(c)]) > kEpsilon) {
              cuda_tree->AddBiasOnStream(m.init_scores[static_cast<size_t>(c)], exec_stream);
            }
            slot_trained_[w] = 1u;
          } else {
            if (tree == nullptr) {
              tree.reset(new Tree(2, false, false));
            } else if (tree->is_cuda_tree()) {
              SynchronizeCUDAStream(exec_stream, __FILE__, __LINE__);
            }
            double const_val = 0.0;
            if (is_first_tree) {
              if (!m.config.boost_from_average) {
                const_val = m.auto_init_scores[static_cast<size_t>(c)];
                EnsembleLaunchAddScalarDouble(score_plane, const_val, num_data_, exec_stream);
              } else {
                const_val = m.init_scores[static_cast<size_t>(c)];
              }
            }
            tree->AsConstantTree(const_val, num_data_);
            slot_trained_[w] = 1u;
          }
          batch_trees[static_cast<size_t>(b)][static_cast<size_t>(c)] = std::move(tree);
          atomic_trees_trained.fetch_add(1, std::memory_order_relaxed);
          launch_next_class_on_slot(w);
        };

        for (int w = 0; w < used_slots; ++w) {
          slot_next_c[static_cast<size_t>(w)] = slot_rel[static_cast<size_t>(w)];
          launch_next_class_on_slot(w);
        }

        int idle_spins = 0;
        while (active_mc_slots > 0) {
          bool progressed = false;
          for (int w = 0; w < used_slots; ++w) {
            const McSlotPhase ph = slot_phase[static_cast<size_t>(w)];
            if (ph == McSlotPhase::kDone || ph == McSlotPhase::kIdle) {
              continue;
            }
            if (ph == McSlotPhase::kStep) {
              const cudaError_t q = cudaEventQuery(slots_[w]->multiclass_done_event());
              if (q == cudaSuccess) {
                if (!slots_[w]->StepTrainAsync(&states[static_cast<size_t>(w)])) {
                  slot_phase[static_cast<size_t>(w)] = McSlotPhase::kWait;
                }
                progressed = true;
              } else if (q != cudaErrorNotReady) {
                CUDASUCCESS_OR_FATAL(q);
              }
            } else {
              const auto st_phase = states[static_cast<size_t>(w)].phase;
              bool ready = (st_phase == CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kDoneSync ||
                            st_phase == CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kSelectiveReadyFinalize);
              if (!ready) {
                const cudaError_t q = cudaEventQuery(slots_[w]->multiclass_done_event());
                if (q == cudaSuccess) {
                  ready = true;
                } else if (q != cudaErrorNotReady) {
                  CUDASUCCESS_OR_FATAL(q);
                }
              }
              if (ready) {
                finalize_class_on_slot(w);
                progressed = true;
              }
            }
          }
          if (progressed) {
            idle_spins = 0;
          } else if (++idle_spins >= 8) {
            for (int w = 0; w < used_slots; ++w) {
              if (slot_phase[static_cast<size_t>(w)] == McSlotPhase::kStep ||
                  slot_phase[static_cast<size_t>(w)] == McSlotPhase::kWait) {
                CUDASUCCESS_OR_FATAL(cudaEventSynchronize(slots_[w]->multiclass_done_event()));
                break;
              }
            }
            idle_spins = 0;
          }
        }

        // Append iteration's trees to each member in exact class order 0..C-1.
        for (int b = 0; b < B; ++b) {
          MemberState& m = *members_[batch_members[static_cast<size_t>(b)]];
          for (int c = 0; c < num_class_; ++c) {
            m.trees.push_back(std::move(batch_trees[static_cast<size_t>(b)][static_cast<size_t>(c)]));
          }
        }

        // 5. Join sibling slots onto member's lead stream s0 (strictly ordering all C score updates and
        //    gradient reads before valid-loss evaluation and next-iter gradients).
        std::vector<bool> batch_has_metric(static_cast<size_t>(B), false);
        for (int b = 0; b < B; ++b) {
          const int k = batch_members[static_cast<size_t>(b)];
          const int s0 = slot_begin[static_cast<size_t>(b)];
          const int ns = slot_count[static_cast<size_t>(b)];
          MemberState& m = *members_[k];
          cudaStream_t eval_stream = slots_[s0]->multiclass_exec_stream();
          for (int r = 1; r < ns; ++r) {
            CUDASUCCESS_OR_FATAL(cudaStreamWaitEvent(eval_stream, slot_mc_done_events_[s0 + r], 0));
          }
          const int eval_iter_idx = m.trained_iters;
          ++m.trained_iters;
          m.grown_iters += skip_member[static_cast<size_t>(b)] ? 0 : 1;
          member_last_slot[static_cast<size_t>(k)] = s0;
          member_last_eval_iter[static_cast<size_t>(k)] = m.trained_iters;
          if (IsCVMember(m) && m.valid_cnt > 0 &&
              (need_valid_metrics || use_mean_es || (use_per_fold_es && m.eff_es_rounds > 0))) {
            if (defer_valid_loss_d2h) {
              double* out_slot = cuda_valid_loss_history_.RawData() +
                                 static_cast<size_t>(eval_iter_idx) * static_cast<size_t>(K) + static_cast<size_t>(k);
              EnsembleLaunchMulticlassValidLossSum(
                  m.cuda_scores.RawDataReadOnly(), cuda_labels_.RawDataReadOnly(), d_w,
                  m.valid_indices_ptr, m.valid_cnt, num_class_, num_data_,
                  m.eff_valid_metric_kind, LossBlockSums(s0), out_slot, eval_stream, /*zero_output=*/false);
            } else {
              EnsembleLaunchMulticlassValidLossSum(
                  m.cuda_scores.RawDataReadOnly(), cuda_labels_.RawDataReadOnly(), d_w,
                  m.valid_indices_ptr, m.valid_cnt, num_class_, num_data_,
                  m.eff_valid_metric_kind, LossBlockSums(s0), cuda_metric_buf_.RawData() + k, eval_stream,
                  /*zero_output=*/true);
              CopyFromCUDADeviceToHostAsync<double>(
                  pinned_metric_sums_ + k, cuda_metric_buf_.RawDataReadOnly() + k,
                  1, eval_stream, __FILE__, __LINE__);
              CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_metric_done_events_[s0], eval_stream));
              batch_has_metric[static_cast<size_t>(b)] = true;
            }
            member_evaluated[static_cast<size_t>(k)] = true;
          }
          // Record per-member completion AFTER sibling joins + valid-loss launch so any future
          // lead-slot change or multi-batch rotation strictly orders next-iter reads after this iter.
          CUDASUCCESS_OR_FATAL(cudaEventRecord(mc_member_done_events_[k], eval_stream));
          member_mc_done_recorded[static_cast<size_t>(k)] = 1u;
          if (pool_index[static_cast<size_t>(b)] >= 0) {
            mc_grad_buf_last_member[static_cast<size_t>(pool_index[static_cast<size_t>(b)])] = k;
          }
        }
        if (!defer_valid_loss_d2h) {
          for (int b = 0; b < B; ++b) {
            if (batch_has_metric[static_cast<size_t>(b)]) {
              CUDASUCCESS_OR_FATAL(cudaEventSynchronize(slot_metric_done_events_[slot_begin[static_cast<size_t>(b)]]));
            }
          }
        }
        if (it == 0) {
          size_t f_cur = 0, t_cur = 0;
          CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&f_cur, &t_cur));
          LogMemorySnapshot("training", f_cur);
          min_free_vram = std::min(min_free_vram, f_cur);
        }
      }

      if (has_fold_masks_ && !defer_valid_loss_d2h && (need_valid_metrics || use_mean_es || use_per_fold_es)) {
        double sum_fold_metrics = 0.0;
        int n_fold_metrics = 0;
        bool any_per_fold_snap = false;
        for (int k = 0; k < K; ++k) {
          MemberState& m = *members_[k];
          double metric_val = 0.0;
          if (fold_valid_wsum[k] > 0.0) {
            metric_val = member_evaluated[static_cast<size_t>(k)]
                             ? (pinned_metric_sums_[k] / fold_valid_wsum[k])
                             : last_member_metric[static_cast<size_t>(k)];
            sum_fold_metrics += metric_val;
            ++n_fold_metrics;
          }
          last_member_metric[static_cast<size_t>(k)] = metric_val;
          if (need_valid_metrics) {
            result.valid_metrics.push_back(metric_val);
          }
          if (use_per_fold_es && member_evaluated[static_cast<size_t>(k)] && m.eff_es_rounds > 0 && !m.finished) {
            const double es_delta = m.config.early_stopping_min_delta;
            const bool improved = std::isfinite(metric_val) &&
                                  (m.best_iter == 0 || (metric_val < m.best_metric - es_delta));
            if (improved) {
              m.best_metric = metric_val;
              m.best_iter = m.trained_iters;
              m.no_improve = 0;
              const int snap_slot = (member_last_slot[static_cast<size_t>(k)] >= 0)
                                        ? member_last_slot[static_cast<size_t>(k)]
                                        : (k % S);
              snapshot_member_oof(m, slots_[snap_slot]->multiclass_exec_stream());
              if (track_best_oof) {
                any_per_fold_snap = true;
              }
            } else {
              ++m.no_improve;
              if (m.no_improve >= m.eff_es_rounds) {
                m.finished = true;
              }
            }
          }
        }
        if (any_per_fold_snap) {
          for (int w = 0; w < S; ++w) {
            SynchronizeCUDAStream(slots_[w]->multiclass_exec_stream(), __FILE__, __LINE__);
          }
        }
        if (use_mean_es && (mean_es_barrier != nullptr || n_fold_metrics > 0)) {
          bool mean_improved = false;
          bool mean_stop = false;
          if (mean_es_barrier != nullptr) {
            std::vector<int> local_orig_ids(static_cast<size_t>(K));
            std::vector<double> local_vals(static_cast<size_t>(K), 0.0);
            std::vector<uint8_t> local_has(static_cast<size_t>(K), 0);
            std::vector<uint8_t> local_active(static_cast<size_t>(K), 0);
            for (int k = 0; k < K; ++k) {
              local_orig_ids[static_cast<size_t>(k)] =
                  (shard_orig_member_ids != nullptr && static_cast<size_t>(k) < shard_orig_member_ids->size())
                      ? (*shard_orig_member_ids)[static_cast<size_t>(k)]
                      : k;
              local_vals[static_cast<size_t>(k)] = last_member_metric[static_cast<size_t>(k)];
              if (fold_valid_wsum[k] > 0.0) {
                local_has[static_cast<size_t>(k)] = 1;
                if (member_evaluated[static_cast<size_t>(k)]) {
                  local_active[static_cast<size_t>(k)] = 1;
                }
              }
            }
            const MultiGPUValidMeanStep step =
                mean_es_barrier->Exchange(it + 1, local_orig_ids, local_vals, local_has, local_active);
            global_best_iter = step.global_best_iter;
            mean_improved = step.is_new_best;
            mean_stop = step.should_stop;
          } else {
            const double mean_metric = sum_fold_metrics / static_cast<double>(n_fold_metrics);
            const double es_delta = base_config_.early_stopping_min_delta;
            mean_improved = std::isfinite(mean_metric) &&
                            (global_best_iter == 0 || (mean_metric < global_best_metric - es_delta));
            if (mean_improved) {
              global_best_metric = mean_metric;
              global_best_iter = it + 1;
              global_no_improve = 0;
            } else {
              ++global_no_improve;
              mean_stop = (global_no_improve >= early_stopping_rounds);
            }
          }
          if (mean_improved) {
            for (int k = 0; k < K; ++k) {
              const int snap_slot = (member_last_slot[static_cast<size_t>(k)] >= 0)
                                        ? member_last_slot[static_cast<size_t>(k)]
                                        : (k % S);
              snapshot_member_oof(*members_[k], slots_[snap_slot]->multiclass_exec_stream());
            }
            if (track_best_oof) {
              for (int w = 0; w < S; ++w) {
                SynchronizeCUDAStream(slots_[w]->multiclass_exec_stream(), __FILE__, __LINE__);
              }
            }
          } else if (mean_stop) {
            for (int k = 0; k < K; ++k) {
              members_[k]->best_iter = std::min(global_best_iter, members_[k]->trained_iters);
              members_[k]->finished = true;
            }
            completed_iters = it + 1;
            break;
          }
        }
      }
      completed_iters = it + 1;
    }
    // Ensure all non-blocking slot streams finish updating cuda_scores & valid_loss_history before unpack/OOF.
    for (int w = 0; w < S; ++w) {
      SynchronizeCUDAStream(slots_[w]->multiclass_exec_stream(), __FILE__, __LINE__);
    }
    if (defer_valid_loss_d2h && need_valid_metrics && completed_iters > 0) {
      const size_t total_evals = static_cast<size_t>(completed_iters) * static_cast<size_t>(K);
      std::vector<double> host_loss_sums(total_evals, 0.0);
      CopyFromCUDADeviceToHost<double>(
          host_loss_sums.data(), cuda_valid_loss_history_.RawDataReadOnly(), total_evals, __FILE__, __LINE__);
      result.valid_metrics.assign(total_evals, 0.0);
      for (int k = 0; k < K; ++k) {
        const int last_it = std::min(member_last_eval_iter[static_cast<size_t>(k)], completed_iters);
        double last_val = 0.0;
        for (int it = 0; it < last_it; ++it) {
          const size_t idx = static_cast<size_t>(it) * static_cast<size_t>(K) + static_cast<size_t>(k);
          const double metric_val = (fold_valid_wsum[k] > 0.0) ? (host_loss_sums[idx] / fold_valid_wsum[k]) : 0.0;
          result.valid_metrics[idx] = metric_val;
          last_val = metric_val;
        }
        for (int it = last_it; it < completed_iters; ++it) {
          result.valid_metrics[static_cast<size_t>(it) * static_cast<size_t>(K) + static_cast<size_t>(k)] = last_val;
        }
      }
    }
  } else if (!need_lockstep_waves) {
    // Pre-draw shared feature samples once so every wave sees the identical sequence.
    std::vector<std::vector<int>> shared_samples_all;
    const bool use_shared_col =
        shared_feature_sampling_ && shared_col_sampler_ != nullptr && shared_col_sampler_->need_reset_bytree();
    if (use_shared_col) {
      shared_samples_all.resize(static_cast<size_t>(max_global_iters));
      for (int it = 0; it < max_global_iters; ++it) {
        shared_col_sampler_->ResetByTree();
        shared_samples_all[static_cast<size_t>(it)] = shared_col_sampler_->used_feature_indices();
      }
    }

    std::vector<double> valid_metrics_grid;
    std::vector<double> last_member_metric(static_cast<size_t>(K), 0.0);
    std::vector<int> member_last_eval_iter(static_cast<size_t>(K), 0);
    if (has_fold_masks_ && need_valid_metrics) {
      valid_metrics_grid.assign(static_cast<size_t>(max_global_iters) * static_cast<size_t>(K), 0.0);
    }

    const int initial_active = std::min(K, S);
    const bool single_wave_mean_es = (K <= S) && use_mean_es;

    if (!single_wave_mean_es) {
      // Phase 1: Single-threaded event-driven async scheduler with config-affinity work-stealing,
      // event-gated kStepTree (never stalls on SelectiveDeviceTree), and giant-leaf (>256 leaves)
      // VRAM slot capping (prevents wide 200+ col tables from expanding all 16 slots to 2048 leaves).
      // Phase 2: Dedicated multi-threaded parallel batch for oblivious-tree members (which never use
      // CUDA graph capture or stream-0 syncs), running all oblivious folds concurrently across slots.
      constexpr int kGiantLeafThreshold = 256;
      int max_giant_leaves = 0;
      std::vector<int> oblivious_members;
      for (int k = 0; k < K; ++k) {
        if (members_[k]->config.tree_growth == std::string("oblivious")) {
          oblivious_members.push_back(k);
        } else if (members_[k]->config.num_leaves > kGiantLeafThreshold) {
          max_giant_leaves = std::max(max_giant_leaves, members_[k]->config.num_leaves);
        }
      }
      const int max_large_slots = resolve_giant_cap(max_giant_leaves);

      enum class SlotPhase { kEmpty, kWaitBag, kStepTree, kWaitTree, kWaitMetric };
      std::vector<int> slot_member(static_cast<size_t>(S), -1);
      std::vector<SlotPhase> slot_phase(static_cast<size_t>(S), SlotPhase::kEmpty);
      std::vector<CUDASingleGPUTreeLearner::AsyncTrainState> slot_state(static_cast<size_t>(S));
      std::vector<uint8_t> slot_skip_train(static_cast<size_t>(S), 0u);
      std::vector<uint8_t> slot_need_dyn_bag(static_cast<size_t>(S), 0u);
      std::vector<uint8_t> member_claimed(static_cast<size_t>(K), 0u);
      // Defer oblivious members to Phase 2 so they neither stall async slots nor collide with graph capture.
      for (int ok : oblivious_members) {
        member_claimed[static_cast<size_t>(ok)] = 1u;
      }
      int active_slots = 0;
      bool sampled_mid_vram = false;

      const auto claim_next_member = [&](const int w) -> int {
        const bool can_take_giant = (w < max_large_slots);
        const int prev_k = slot_config_owner_[w];
        const bool prev_is_giant =
            (prev_k >= 0 && prev_k < K && members_[prev_k]->config.num_leaves > kGiantLeafThreshold);
        // On giant-capable slots, launch unclaimed giant members first unless this slot already holds
        // a giant config (which can pick a same-family giant via affinity first). This keeps the
        // longest giant jobs running from iteration 0 instead of stranding them at the tail.
        if (can_take_giant && !prev_is_giant && max_giant_leaves > kGiantLeafThreshold) {
          for (int j = 0; j < K; ++j) {
            if (member_claimed[static_cast<size_t>(j)] == 0u &&
                members_[j]->config.num_leaves > kGiantLeafThreshold) {
              member_claimed[static_cast<size_t>(j)] = 1u;
              return j;
            }
          }
        }
        if (prev_k >= 0 && prev_k < K) {
          for (int j = 0; j < K; ++j) {
            if (member_claimed[static_cast<size_t>(j)] != 0u) {
              continue;
            }
            if (!can_take_giant && members_[j]->config.num_leaves > kGiantLeafThreshold) {
              continue;
            }
            if (members_[prev_k]->tree_learner_config_key == members_[j]->tree_learner_config_key &&
                (!any_member_has_mask_ ||
                 members_[prev_k]->spec.allowed_features == members_[j]->spec.allowed_features)) {
              member_claimed[static_cast<size_t>(j)] = 1u;
              return j;
            }
          }
        }
        if (can_take_giant && max_giant_leaves > kGiantLeafThreshold) {
          for (int j = 0; j < K; ++j) {
            if (member_claimed[static_cast<size_t>(j)] == 0u &&
                members_[j]->config.num_leaves > kGiantLeafThreshold) {
              member_claimed[static_cast<size_t>(j)] = 1u;
              return j;
            }
          }
        }
        for (int j = 0; j < K; ++j) {
          if (member_claimed[static_cast<size_t>(j)] != 0u) {
            continue;
          }
          if (!can_take_giant && members_[j]->config.num_leaves > kGiantLeafThreshold) {
            continue;
          }
          member_claimed[static_cast<size_t>(j)] = 1u;
          return j;
        }
        return -1;
      };

      const auto draw_col_sample = [&](MemberState& m) -> std::vector<int> {
        if (use_shared_col) {
          return shared_samples_all[static_cast<size_t>(m.trained_iters)];
        }
        if (!shared_feature_sampling_ && m.col_sampler->need_reset_bytree() &&
            !(m.config.feature_fraction_bylevel < 1.0 && m.has_dyn_bag && m.dyn_bag_cnt <= 0)) {
          m.col_sampler->ResetByTree();
          return m.col_sampler->used_feature_indices();
        }
        return std::vector<int>();
      };

      // Reserve 15% of the wall-clock budget for Phase 2 oblivious members when both Phase 1 and Phase 2 exist.
      const bool reserve_phase2 = has_deadline && !oblivious_members.empty() &&
                                  (static_cast<int>(oblivious_members.size()) < K);
      // an external deadline can leave less than the full limit (a shard, a second training of members)
      const double budget_sec =
          std::min(clamped_limit_sec, std::chrono::duration<double>(train_deadline - t_deadline_start).count());
      const auto phase1_deadline =
          reserve_phase2
              ? (t_deadline_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                        std::chrono::duration<double>(budget_sec * 0.85)))
              : train_deadline;
      auto is_phase1_deadline_hit = [&]() -> bool {
        if (!has_deadline) return false;
        if (DeadlineNow() >= phase1_deadline) {
          time_limit_hit.store(true, std::memory_order_relaxed);
          return true;
        }
        return false;
      };

      const auto start_next_iter_on_slot = [&](const int w) {
        int k = slot_member[static_cast<size_t>(w)];
        cudaStream_t exec_stream = slots_[w]->multiclass_exec_stream();
        if (has_deadline && DeadlineNow() >= phase1_deadline) {
          bool any_remaining = (k >= 0 && !members_[k]->finished && members_[k]->trained_iters < members_[k]->max_iters);
          if (!any_remaining) {
            for (int j = 0; j < K; ++j) {
              if (member_claimed[static_cast<size_t>(j)] == 0u) {
                any_remaining = true;
                break;
              }
            }
          }
          if (any_remaining) {
            time_limit_hit.store(true, std::memory_order_relaxed);
          }
          if (k >= 0) {
            members_[k]->finished = true;
          }
          slot_member[static_cast<size_t>(w)] = -1;
          slot_phase[static_cast<size_t>(w)] = SlotPhase::kEmpty;
          --active_slots;
          return;
        }
        while (k >= 0 && (members_[k]->finished || members_[k]->trained_iters >= members_[k]->max_iters)) {
          members_[k]->finished = true;
          const int nxt = claim_next_member(w);
          slot_member[static_cast<size_t>(w)] = nxt;
          k = nxt;
          if (k < 0) {
            slot_phase[static_cast<size_t>(w)] = SlotPhase::kEmpty;
            --active_slots;
            return;
          }
          ConfigureSlotForMember(w, k, exec_stream);
        }
        if (k < 0) {
          slot_phase[static_cast<size_t>(w)] = SlotPhase::kEmpty;
          return;
        }
        MemberState& m = *members_[k];
        if (!m.need_train) {
          slot_skip_train[static_cast<size_t>(w)] = 1u;
          slot_need_dyn_bag[static_cast<size_t>(w)] = 0u;
          slot_phase[static_cast<size_t>(w)] = SlotPhase::kWaitTree;
          return;
        }
        const bool need_dyn_bag =
            m.is_dynamic_rus || (m.config.bagging_fraction < 1.0 - kEpsilon && m.config.bagging_freq > 0);
        slot_need_dyn_bag[static_cast<size_t>(w)] = need_dyn_bag ? 1u : 0u;
        slot_skip_train[static_cast<size_t>(w)] = 0u;
        const int eff_bag_freq = (m.config.bagging_freq > 0) ? m.config.bagging_freq : 1;
        if (need_dyn_bag && (m.trained_iters % eff_bag_freq == 0 || !m.has_dyn_bag)) {
          if (m.prefetched_bag_iter != m.trained_iters) {
            StartDynamicBagOnStreamAsync(&m, m.trained_iters, w, exec_stream);
            CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_bag_done_events_[w], exec_stream));
            m.prefetched_bag_iter = m.trained_iters;
          }
          slot_phase[static_cast<size_t>(w)] = SlotPhase::kWaitBag;
          return;
        }
        const std::vector<int> col_sample = draw_col_sample(m);
        bool act = false;
        launch_grad_and_start_tree(k, w, need_dyn_bag, col_sample, &slot_state[static_cast<size_t>(w)], &act);
        slot_phase[static_cast<size_t>(w)] = act ? SlotPhase::kStepTree : SlotPhase::kWaitTree;
      };

      // Seed Phase 1 slots using claim_next_member (honoring giant-leaf cap & skipping oblivious members).
      for (int w = 0; w < S; ++w) {
        const int k = claim_next_member(w);
        if (k < 0) {
          continue;
        }
        if (is_phase1_deadline_hit()) {
          members_[k]->finished = true;
          break;
        }
        slot_member[static_cast<size_t>(w)] = k;
        ++active_slots;
        ConfigureSlotForMember(w, k, slots_[w]->multiclass_exec_stream());
        start_next_iter_on_slot(w);
      }

      int idle_spins = 0;
      while (active_slots > 0) {
        bool progressed = false;
        for (int w = 0; w < S; ++w) {
          const SlotPhase ph = slot_phase[static_cast<size_t>(w)];
          if (ph == SlotPhase::kEmpty) {
            continue;
          }
          const int k = slot_member[static_cast<size_t>(w)];
          MemberState& m = *members_[k];
          cudaStream_t exec_stream = slots_[w]->multiclass_exec_stream();

          if (ph == SlotPhase::kWaitBag) {
            const cudaError_t q = cudaEventQuery(slot_bag_done_events_[w]);
            if (q == cudaSuccess) {
              m.dyn_bag_cnt = pinned_bag_meta_[2 * w];
              m.dyn_first_active_row = (m.dyn_bag_cnt > 0) ? pinned_bag_meta_[2 * w + 1] : 0;
              m.has_dyn_bag = true;
              m.prefetched_bag_iter = -1;
              if (m.dyn_bag_cnt <= 0) {
                slot_skip_train[static_cast<size_t>(w)] = 1u;
                slot_phase[static_cast<size_t>(w)] = SlotPhase::kWaitTree;
              } else {
                const std::vector<int> col_sample = draw_col_sample(m);
                bool act = false;
                launch_grad_and_start_tree(k, w, true, col_sample, &slot_state[static_cast<size_t>(w)], &act);
                slot_phase[static_cast<size_t>(w)] = act ? SlotPhase::kStepTree : SlotPhase::kWaitTree;
              }
              progressed = true;
            } else if (q != cudaErrorNotReady) {
              CUDASUCCESS_OR_FATAL(q);
            }
          } else if (ph == SlotPhase::kStepTree) {
            // Event-gate StepTrainAsync so SelectiveDeviceTree slots never stall the host driver loop
            // inside cudaStreamSynchronize while other concurrent slots are ready to advance.
            const cudaError_t q = cudaEventQuery(slots_[w]->multiclass_done_event());
            if (q == cudaSuccess) {
              if (!slots_[w]->StepTrainAsync(&slot_state[static_cast<size_t>(w)])) {
                slot_phase[static_cast<size_t>(w)] = SlotPhase::kWaitTree;
              }
              progressed = true;
            } else if (q != cudaErrorNotReady) {
              CUDASUCCESS_OR_FATAL(q);
            }
          } else if (ph == SlotPhase::kWaitTree) {
            bool ready = (slot_skip_train[static_cast<size_t>(w)] != 0u) ||
                         slot_state[static_cast<size_t>(w)].phase ==
                             CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kDoneSync ||
                         slot_state[static_cast<size_t>(w)].phase ==
                             CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kSelectiveReadyFinalize;
            if (!ready) {
              const cudaError_t q = cudaEventQuery(slots_[w]->multiclass_done_event());
              if (q == cudaSuccess) {
                ready = true;
              } else if (q != cudaErrorNotReady) {
                CUDASUCCESS_OR_FATAL(q);
              }
            }
            if (ready) {
              bool has_metric_ev = false;
              finalize_member_tree(k, w, slot_skip_train[static_cast<size_t>(w)] != 0u,
                                   &slot_state[static_cast<size_t>(w)], &has_metric_ev);
              if (!sampled_mid_vram &&
                  atomic_trees_trained.load(std::memory_order_relaxed) >= static_cast<int64_t>(2 * S)) {
                size_t f_cur = 0, t_cur = 0;
                CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&f_cur, &t_cur));
                LogMemorySnapshot("training", f_cur);
                min_free_vram = std::min(min_free_vram, f_cur);
                sampled_mid_vram = true;
              }
              if (has_metric_ev && !m.finished && m.need_train && m.trained_iters < m.max_iters &&
                  slot_need_dyn_bag[static_cast<size_t>(w)] != 0u) {
                const int eff_bag_freq = (m.config.bagging_freq > 0) ? m.config.bagging_freq : 1;
                if (m.trained_iters % eff_bag_freq == 0) {
                  StartDynamicBagOnStreamAsync(&m, m.trained_iters, w, exec_stream);
                  CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_bag_done_events_[w], exec_stream));
                  m.prefetched_bag_iter = m.trained_iters;
                }
              }
              if (has_metric_ev) {
                slot_phase[static_cast<size_t>(w)] = SlotPhase::kWaitMetric;
              } else {
                const int m_iter = m.trained_iters;
                if (has_fold_masks_ && !defer_valid_loss_d2h && need_valid_metrics) {
                  valid_metrics_grid[static_cast<size_t>(m_iter - 1) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                      last_member_metric[static_cast<size_t>(k)];
                }
                member_last_eval_iter[static_cast<size_t>(k)] = m_iter;
                completed_iters = std::max(completed_iters, m_iter);
                if (active_slots < S) {
                  result.stats.idle_member_steps += (S - active_slots);
                }
                start_next_iter_on_slot(w);
              }
              progressed = true;
            }
          } else if (ph == SlotPhase::kWaitMetric) {
            const cudaError_t q = cudaEventQuery(slot_metric_done_events_[w]);
            if (q == cudaSuccess) {
              const int m_iter = m.trained_iters;
              const double metric_val = FinalizeEnsembleMetricValue(
                  m.eff_valid_metric_kind, pinned_metric_sums_[k], fold_valid_wsum[k]);
              if (need_valid_metrics) {
                valid_metrics_grid[static_cast<size_t>(m_iter - 1) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                    metric_val;
              }
              last_member_metric[static_cast<size_t>(k)] = metric_val;
              member_last_eval_iter[static_cast<size_t>(k)] = m_iter;
              completed_iters = std::max(completed_iters, m_iter);

              if (use_per_fold_es && m.eff_es_rounds > 0 && !m.finished) {
                const double es_delta = m.config.early_stopping_min_delta;
                const bool improved = std::isfinite(metric_val) &&
                                      (m.best_iter == 0 ||
                                       (IsHigherBetterMetric(m.eff_valid_metric_kind)
                                            ? (metric_val > m.best_metric + es_delta)
                                            : (metric_val < m.best_metric - es_delta)));
                if (improved) {
                  m.best_metric = metric_val;
                  m.best_iter = m_iter;
                  m.no_improve = 0;
                  snapshot_member_oof(m, exec_stream);
                } else {
                  ++m.no_improve;
                  if (m.no_improve >= m.eff_es_rounds) {
                    m.finished = true;
                  }
                }
              }
              if (active_slots < S) {
                result.stats.idle_member_steps += (S - active_slots);
              }
              start_next_iter_on_slot(w);
              progressed = true;
            } else if (q != cudaErrorNotReady) {
              CUDASUCCESS_OR_FATAL(q);
            }
          }
        }
        if (progressed) {
          idle_spins = 0;
        } else if (++idle_spins >= 8) {
          cudaEvent_t sync_ev = nullptr;
          for (int w = 0; w < S && sync_ev == nullptr; ++w) {
            if (slot_phase[static_cast<size_t>(w)] == SlotPhase::kWaitMetric) {
              sync_ev = slot_metric_done_events_[w];
            } else if (slot_phase[static_cast<size_t>(w)] == SlotPhase::kWaitBag) {
              sync_ev = slot_bag_done_events_[w];
            }
          }
          if (sync_ev == nullptr) {
            int best_w = -1;
            int best_cost = std::numeric_limits<int>::max();
            for (int w = 0; w < S; ++w) {
              if (slot_phase[static_cast<size_t>(w)] == SlotPhase::kWaitTree ||
                  slot_phase[static_cast<size_t>(w)] == SlotPhase::kStepTree) {
                const MemberState& mw = *members_[slot_member[static_cast<size_t>(w)]];
                const int cost = (mw.is_dart ? 100000 : 0) + mw.config.num_leaves;
                if (cost < best_cost) {
                  best_cost = cost;
                  best_w = w;
                }
              }
            }
            if (best_w >= 0) {
              sync_ev = slots_[best_w]->multiclass_done_event();
            }
          }
          if (sync_ev != nullptr) {
            CUDASUCCESS_OR_FATAL(cudaEventSynchronize(sync_ev));
          } else {
            std::this_thread::yield();
          }
          idle_spins = 0;
        }
      }

      // Phase 2: Execute oblivious-tree members in parallel across dedicated per-slot host threads.
      // Because Phase 1 has drained completely, zero CUDA graph captures are in flight and every
      // oblivious slot runs lock-free on its own non-blocking multiclass_exec_stream_.
      if (!oblivious_members.empty()) {
        for (int w = 0; w < S; ++w) {
          SynchronizeCUDAStream(slots_[w]->multiclass_exec_stream(), __FILE__, __LINE__);
          slot_config_owner_[static_cast<size_t>(w)] = -1;
        }
        for (int k = 0; k < K; ++k) {
          members_[k]->prefetched_bag_iter = -1;
        }
        int max_ob_giant_leaves = 0;
        for (const int ok : oblivious_members) {
          if (members_[ok]->config.num_leaves > kGiantLeafThreshold) {
            max_ob_giant_leaves = std::max(max_ob_giant_leaves, members_[ok]->config.num_leaves);
          }
        }
        const int ob_max_large_slots = resolve_giant_cap(max_ob_giant_leaves);
        std::vector<uint8_t> ob_claimed(oblivious_members.size(), 0u);
        std::atomic<int> ob_completed_iters{completed_iters};
        std::mutex ob_cfg_mu;
        const int ob_workers = std::min<int>(S, static_cast<int>(oblivious_members.size()));
        const LogLevel log_level = Log::CurrentLevel();
        const Log::Callback log_callback = Log::CurrentCallBack();
        std::vector<std::exception_ptr> ob_errors(static_cast<size_t>(ob_workers));

        const auto run_ob_worker = [&](const int w) {
          Log::ResetLogLevel(log_level);
          Log::ResetCallBack(log_callback);
          try {
            SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
            cudaStream_t exec_stream = slots_[w]->multiclass_exec_stream();
            CUDASingleGPUTreeLearner::AsyncTrainState st;
            const bool can_take_giant = (w < ob_max_large_slots);
            while (true) {
              int k = -1;
              {
                std::lock_guard<std::mutex> lk(ob_cfg_mu);
                size_t chosen_oi = oblivious_members.size();
                if (can_take_giant && max_ob_giant_leaves > kGiantLeafThreshold) {
                  for (size_t oi = 0; oi < oblivious_members.size(); ++oi) {
                    if (ob_claimed[oi] == 0u &&
                        members_[oblivious_members[oi]]->config.num_leaves > kGiantLeafThreshold) {
                      chosen_oi = oi;
                      break;
                    }
                  }
                }
                if (chosen_oi == oblivious_members.size()) {
                  for (size_t oi = 0; oi < oblivious_members.size(); ++oi) {
                    if (ob_claimed[oi] != 0u) {
                      continue;
                    }
                    const int cand = oblivious_members[oi];
                    if (!can_take_giant && members_[cand]->config.num_leaves > kGiantLeafThreshold) {
                      continue;
                    }
                    chosen_oi = oi;
                    break;
                  }
                }
                if (chosen_oi < oblivious_members.size() && !check_and_mark_deadline()) {
                  ob_claimed[chosen_oi] = 1u;
                  k = oblivious_members[chosen_oi];
                  ConfigureSlotForMember(w, k, exec_stream);
                }
              }
              if (k < 0) {
                break;
              }
              MemberState& m = *members_[k];
              while (!m.finished && m.trained_iters < m.max_iters) {
                if (check_and_mark_deadline()) {
                  break;
                }
                bool skip_this = !m.need_train;
                const bool need_dyn_bag =
                    !skip_this &&
                    (m.is_dynamic_rus || (m.config.bagging_fraction < 1.0 - kEpsilon && m.config.bagging_freq > 0));
                if (need_dyn_bag) {
                  const int eff_bag_freq = (m.config.bagging_freq > 0) ? m.config.bagging_freq : 1;
                  if (m.trained_iters % eff_bag_freq == 0 || !m.has_dyn_bag) {
                    if (m.prefetched_bag_iter != m.trained_iters) {
                      StartDynamicBagOnStreamAsync(&m, m.trained_iters, w, exec_stream);
                      CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_bag_done_events_[w], exec_stream));
                      m.prefetched_bag_iter = m.trained_iters;
                    }
                    CUDASUCCESS_OR_FATAL(cudaEventSynchronize(slot_bag_done_events_[w]));
                    m.dyn_bag_cnt = pinned_bag_meta_[2 * w];
                    m.dyn_first_active_row = (m.dyn_bag_cnt > 0) ? pinned_bag_meta_[2 * w + 1] : 0;
                    m.has_dyn_bag = true;
                    m.prefetched_bag_iter = -1;
                    if (m.dyn_bag_cnt <= 0) {
                      skip_this = true;
                    }
                  }
                }
                if (!skip_this) {
                  const std::vector<int> col_sample = draw_col_sample(m);
                  bool step_active = false;
                  launch_grad_and_start_tree(k, w, need_dyn_bag, col_sample, &st, &step_active);
                  (void)step_active;
                }
                bool has_metric_ev = false;
                finalize_member_tree(k, w, skip_this, &st, &has_metric_ev);
                if (has_metric_ev && !m.finished && m.need_train && m.trained_iters < m.max_iters && need_dyn_bag) {
                  const int eff_bag_freq = (m.config.bagging_freq > 0) ? m.config.bagging_freq : 1;
                  if (m.trained_iters % eff_bag_freq == 0) {
                    StartDynamicBagOnStreamAsync(&m, m.trained_iters, w, exec_stream);
                    CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_bag_done_events_[w], exec_stream));
                    m.prefetched_bag_iter = m.trained_iters;
                  }
                }
                const int m_iter = m.trained_iters;
                if (has_metric_ev) {
                  CUDASUCCESS_OR_FATAL(cudaEventSynchronize(slot_metric_done_events_[w]));
                  const double metric_val = FinalizeEnsembleMetricValue(
                      m.eff_valid_metric_kind, pinned_metric_sums_[k], fold_valid_wsum[k]);
                  if (need_valid_metrics) {
                    valid_metrics_grid[static_cast<size_t>(m_iter - 1) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                        metric_val;
                  }
                  last_member_metric[static_cast<size_t>(k)] = metric_val;
                  member_last_eval_iter[static_cast<size_t>(k)] = m_iter;
                  if (use_per_fold_es && m.eff_es_rounds > 0 && !m.finished) {
                    const double es_delta = m.config.early_stopping_min_delta;
                    const bool improved = std::isfinite(metric_val) &&
                                          (m.best_iter == 0 ||
                                           (IsHigherBetterMetric(m.eff_valid_metric_kind)
                                                ? (metric_val > m.best_metric + es_delta)
                                                : (metric_val < m.best_metric - es_delta)));
                    if (improved) {
                      m.best_metric = metric_val;
                      m.best_iter = m_iter;
                      m.no_improve = 0;
                      snapshot_member_oof(m, exec_stream);
                    } else {
                      ++m.no_improve;
                      if (m.no_improve >= m.eff_es_rounds) {
                        m.finished = true;
                      }
                    }
                  }
                } else {
                  if (has_fold_masks_ && !defer_valid_loss_d2h && need_valid_metrics) {
                    valid_metrics_grid[static_cast<size_t>(m_iter - 1) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                        last_member_metric[static_cast<size_t>(k)];
                  }
                  member_last_eval_iter[static_cast<size_t>(k)] = m_iter;
                }
                int cur_max = ob_completed_iters.load(std::memory_order_relaxed);
                while (m_iter > cur_max &&
                       !ob_completed_iters.compare_exchange_weak(cur_max, m_iter, std::memory_order_relaxed)) {
                }
              }
              m.finished = true;
            }
          } catch (...) {
            ob_errors[static_cast<size_t>(w)] = std::current_exception();
          }
        };

        if (ob_workers <= 1) {
          run_ob_worker(0);
        } else {
          const int saved_omp_threads = OMP_NUM_THREADS();
          std::vector<std::thread> workers;
          workers.reserve(static_cast<size_t>(ob_workers - 1));
          for (int w = 1; w < ob_workers; ++w) {
            workers.emplace_back([&, w, saved_omp_threads]() {
              const ScopedOmpNumThreads omp_guard(saved_omp_threads);
              run_ob_worker(w);
            });
          }
          run_ob_worker(0);
          for (auto& th : workers) {
            th.join();
          }
        }
        SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);
        for (int w = 0; w < ob_workers; ++w) {
          if (ob_errors[static_cast<size_t>(w)]) {
            std::rethrow_exception(ob_errors[static_cast<size_t>(w)]);
          }
        }
        completed_iters = std::max(completed_iters, ob_completed_iters.load(std::memory_order_relaxed));
      }
    } else {
      // Single-wave mean-across-folds early stopping (K <= S): lockstep across all K members.
      std::vector<int> slot_member(static_cast<size_t>(S), -1);
      for (int w = 0; w < initial_active; ++w) {
        slot_member[static_cast<size_t>(w)] = w;
      }
      while (true) {
        std::vector<int> active_members;
        std::vector<int> slot_map;
        active_members.reserve(static_cast<size_t>(S));
        slot_map.reserve(static_cast<size_t>(S));
        int idle_slots_this_step = 0;
        for (int w = 0; w < S; ++w) {
          const int k = slot_member[static_cast<size_t>(w)];
          if (k >= 0 && !members_[k]->finished && members_[k]->trained_iters < members_[k]->max_iters) {
            active_members.push_back(k);
            slot_map.push_back(w);
          } else {
            slot_member[static_cast<size_t>(w)] = -1;
            ++idle_slots_this_step;
          }
        }
        if (active_members.empty() || check_and_mark_deadline()) {
          break;
        }
        result.stats.idle_member_steps += idle_slots_this_step;

        const int num_active = static_cast<int>(active_members.size());
        std::vector<std::vector<int>> per_member_samples(static_cast<size_t>(num_active));
        for (int i = 0; i < num_active; ++i) {
          MemberState& m = *members_[active_members[i]];
          if (use_shared_col) {
            per_member_samples[static_cast<size_t>(i)] = shared_samples_all[static_cast<size_t>(m.trained_iters)];
          } else if (!shared_feature_sampling_ && m.col_sampler->need_reset_bytree() &&
                     m.config.feature_fraction_bylevel >= 1.0) {
            m.col_sampler->ResetByTree();
            per_member_samples[static_cast<size_t>(i)] = m.col_sampler->used_feature_indices();
          }
        }

        std::vector<bool> slot_has_metric_event(static_cast<size_t>(S), false);
        run_batch_step(active_members, slot_map, per_member_samples,
                       (has_fold_masks_ && !defer_valid_loss_d2h) ? &slot_has_metric_event : nullptr);

        for (int i = 0; i < num_active; ++i) {
          const int w = slot_map[i];
          if (slot_has_metric_event[static_cast<size_t>(w)]) {
            CUDASUCCESS_OR_FATAL(cudaEventSynchronize(slot_metric_done_events_[w]));
          }
        }

        double sum_fold_metrics = 0.0;
        int n_fold_metrics = 0;
        int step_iter_for_mean_es = 0;
        for (int i = 0; i < num_active; ++i) {
          const int k = active_members[i];
          const int w = slot_map[i];
          MemberState& m = *members_[k];
          const int m_iter = m.trained_iters;
          step_iter_for_mean_es = m_iter;
          double metric_val = 0.0;
          if (fold_valid_wsum[k] > 0.0) {
            if (slot_has_metric_event[static_cast<size_t>(w)]) {
              metric_val = FinalizeEnsembleMetricValue(
                  m.eff_valid_metric_kind, pinned_metric_sums_[k], fold_valid_wsum[k]);
            } else {
              metric_val = last_member_metric[static_cast<size_t>(k)];
            }
            sum_fold_metrics += metric_val;
            ++n_fold_metrics;
          }
          if (need_valid_metrics) {
            valid_metrics_grid[static_cast<size_t>(m_iter - 1) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                metric_val;
          }
          last_member_metric[static_cast<size_t>(k)] = metric_val;
          member_last_eval_iter[static_cast<size_t>(k)] = m_iter;
          completed_iters = std::max(completed_iters, m_iter);
        }

        if (n_fold_metrics > 0) {
          for (int k = 0; k < K; ++k) {
            if (member_last_eval_iter[static_cast<size_t>(k)] < step_iter_for_mean_es && fold_valid_wsum[k] > 0.0) {
              sum_fold_metrics += last_member_metric[static_cast<size_t>(k)];
              ++n_fold_metrics;
            }
          }
          const double mean_metric = sum_fold_metrics / static_cast<double>(n_fold_metrics);
          const double es_delta = base_config_.early_stopping_min_delta;
          const bool improved = std::isfinite(mean_metric) &&
                                (global_best_iter == 0 ||
                                 (global_higher_better ? (mean_metric > global_best_metric + es_delta)
                                                       : (mean_metric < global_best_metric - es_delta)));
          if (improved) {
            global_best_metric = mean_metric;
            global_best_iter = step_iter_for_mean_es;
            global_no_improve = 0;
            for (int k = 0; k < K; ++k) {
              snapshot_member_oof(*members_[k], slots_[k]->multiclass_exec_stream());
            }
          } else {
            ++global_no_improve;
            if (global_no_improve >= early_stopping_rounds) {
              for (int k = 0; k < K; ++k) {
                members_[k]->best_iter = std::min(global_best_iter, members_[k]->trained_iters);
                members_[k]->finished = true;
              }
              break;
            }
          }
        }
      }
    }

    result.stats.total_trees_trained = atomic_trees_trained.load(std::memory_order_relaxed);
    if (defer_valid_loss_d2h && need_valid_metrics && completed_iters > 0) {
      for (int w = 0; w < S; ++w) {
        SynchronizeCUDAStream(slots_[w]->multiclass_exec_stream(), __FILE__, __LINE__);
      }
      const size_t total_evals = static_cast<size_t>(completed_iters) * static_cast<size_t>(K);
      std::vector<double> host_loss_sums(total_evals, 0.0);
      CopyFromCUDADeviceToHost<double>(host_loss_sums.data(),
                                       cuda_valid_loss_history_.RawDataReadOnly(),
                                       total_evals, __FILE__, __LINE__);
      for (int k = 0; k < K; ++k) {
        const int last_it = std::min(member_last_eval_iter[static_cast<size_t>(k)], completed_iters);
        double last_val = 0.0;
        for (int it = 0; it < last_it; ++it) {
          const size_t idx = static_cast<size_t>(it) * static_cast<size_t>(K) + static_cast<size_t>(k);
          double metric_val = 0.0;
          if (fold_valid_wsum[k] > 0.0) {
            const double mean_loss = host_loss_sums[idx] / fold_valid_wsum[k];
            metric_val = (members_[k]->eff_valid_metric_kind == EnsembleValidMetricKind::kRMSE)
                             ? std::sqrt(std::max(0.0, mean_loss))
                             : mean_loss;
          }
          valid_metrics_grid[idx] = metric_val;
          last_val = metric_val;
        }
        last_member_metric[static_cast<size_t>(k)] = last_val;
      }
    }

    if (has_fold_masks_ && need_valid_metrics && completed_iters > 0) {
      // Back-fill frozen metrics for any wave/member that finished early.
      for (int k = 0; k < K; ++k) {
        for (int it = member_last_eval_iter[static_cast<size_t>(k)]; it < completed_iters; ++it) {
          valid_metrics_grid[static_cast<size_t>(it) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
              last_member_metric[static_cast<size_t>(k)];
        }
      }
      result.valid_metrics.assign(
          valid_metrics_grid.begin(),
          valid_metrics_grid.begin() + static_cast<size_t>(completed_iters) * static_cast<size_t>(K));
    }
  } else {
    // Multi-wave lockstep path: only needed when K > S AND mean-across-folds early stopping is enabled.
    std::vector<double> last_member_metric(static_cast<size_t>(K), 0.0);
    if (has_fold_masks_) {
      result.valid_metrics.reserve(static_cast<size_t>(max_global_iters) * static_cast<size_t>(K));
    }
    for (int it = 0; it < max_global_iters; ++it) {
      std::vector<int> active;
      active.reserve(static_cast<size_t>(K));
      for (int k = 0; k < K; ++k) {
        if (!members_[k]->finished && it < members_[k]->max_iters) {
          active.push_back(k);
        } else {
          ++result.stats.idle_member_steps;
        }
      }
      if (mean_es_barrier != nullptr) {
        bool any_dl = false;
        if (mean_es_barrier->PreStep(active.empty(), check_and_mark_deadline(), &any_dl)) {
          if (any_dl) {
            time_limit_hit.store(true, std::memory_order_relaxed);
          }
          break;
        }
      } else if (active.empty() || check_and_mark_deadline()) {
        break;
      }

      const int num_active = static_cast<int>(active.size());
      std::vector<int> shared_sample;
      bool has_shared_sample = false;
      if (shared_feature_sampling_ && shared_col_sampler_ != nullptr && shared_col_sampler_->need_reset_bytree()) {
        shared_col_sampler_->ResetByTree();
        shared_sample = shared_col_sampler_->used_feature_indices();
        has_shared_sample = true;
      }

      std::vector<bool> slot_has_metric_event(static_cast<size_t>(S), false);
      std::vector<bool> member_evaluated(static_cast<size_t>(K), false);
      constexpr int kLockstepGiantThreshold = 256;
      const int lockstep_max_large_slots = train_giant_cap;

      // Pack waves so giant-leaf (>256 leaves) members run exclusively on slots [0, lockstep_max_large_slots)
      // and never expand slots >= lockstep_max_large_slots into giant histograms.
      std::vector<int> active_giants;
      std::vector<int> active_normals;
      if (lockstep_max_large_slots < S) {
        for (const int k : active) {
          if (members_[k]->config.num_leaves > kLockstepGiantThreshold) {
            active_giants.push_back(k);
          } else {
            active_normals.push_back(k);
          }
        }
      }
      size_t g_pos = 0;
      size_t n_pos = 0;
      int flat_pos = 0;
      while ((lockstep_max_large_slots < S)
                 ? (g_pos < active_giants.size() || n_pos < active_normals.size())
                 : (flat_pos < num_active)) {
        std::vector<int> wave_members;
        std::vector<int> slot_map;
        if (lockstep_max_large_slots < S) {
          int next_slot = 0;
          while (next_slot < lockstep_max_large_slots && g_pos < active_giants.size()) {
            wave_members.push_back(active_giants[g_pos++]);
            slot_map.push_back(next_slot++);
          }
          while (next_slot < S && n_pos < active_normals.size()) {
            wave_members.push_back(active_normals[n_pos++]);
            slot_map.push_back(next_slot++);
          }
        } else {
          const int wave_len = std::min(S, num_active - flat_pos);
          wave_members.assign(active.begin() + flat_pos, active.begin() + flat_pos + wave_len);
          slot_map.resize(static_cast<size_t>(wave_len));
          for (int w = 0; w < wave_len; ++w) {
            slot_map[static_cast<size_t>(w)] = w;
          }
          flat_pos += wave_len;
        }
        const int wave_len = static_cast<int>(wave_members.size());
        std::vector<std::vector<int>> per_member_samples(static_cast<size_t>(wave_len));
        for (int w = 0; w < wave_len; ++w) {
          member_evaluated[static_cast<size_t>(wave_members[w])] = true;
          if (has_shared_sample) {
            per_member_samples[static_cast<size_t>(w)] = shared_sample;
          } else if (!shared_feature_sampling_) {
            MemberState& m = *members_[wave_members[w]];
            if (m.col_sampler->need_reset_bytree() && m.config.feature_fraction_bylevel >= 1.0) {
              m.col_sampler->ResetByTree();
              per_member_samples[static_cast<size_t>(w)] = m.col_sampler->used_feature_indices();
            }
          }
        }
        run_batch_step(wave_members, slot_map, per_member_samples,
                       has_fold_masks_ ? &slot_has_metric_event : nullptr);
      }

      if (has_fold_masks_) {
        for (int w = 0; w < S; ++w) {
          if (slot_has_metric_event[static_cast<size_t>(w)]) {
            CUDASUCCESS_OR_FATAL(cudaEventSynchronize(slot_metric_done_events_[w]));
          }
        }

        double sum_fold_metrics = 0.0;
        int n_fold_metrics = 0;
        for (int k = 0; k < K; ++k) {
          double metric_val = 0.0;
          if (fold_valid_wsum[k] > 0.0) {
            if (member_evaluated[static_cast<size_t>(k)]) {
              metric_val = FinalizeEnsembleMetricValue(
                  members_[k]->eff_valid_metric_kind, pinned_metric_sums_[k], fold_valid_wsum[k]);
            } else {
              metric_val = last_member_metric[static_cast<size_t>(k)];
            }
            sum_fold_metrics += metric_val;
            ++n_fold_metrics;
          }
          last_member_metric[static_cast<size_t>(k)] = metric_val;
          result.valid_metrics.push_back(metric_val);
        }

        if (use_mean_es && (mean_es_barrier != nullptr || n_fold_metrics > 0)) {
          bool improved = false;
          bool mean_stop = false;
          if (mean_es_barrier != nullptr) {
            std::vector<int> local_orig_ids(static_cast<size_t>(K));
            std::vector<double> local_vals(static_cast<size_t>(K), 0.0);
            std::vector<uint8_t> local_has(static_cast<size_t>(K), 0);
            std::vector<uint8_t> local_active(static_cast<size_t>(K), 0);
            for (int k = 0; k < K; ++k) {
              local_orig_ids[static_cast<size_t>(k)] =
                  (shard_orig_member_ids != nullptr && static_cast<size_t>(k) < shard_orig_member_ids->size())
                      ? (*shard_orig_member_ids)[static_cast<size_t>(k)]
                      : k;
              local_vals[static_cast<size_t>(k)] = last_member_metric[static_cast<size_t>(k)];
              if (fold_valid_wsum[k] > 0.0) {
                local_has[static_cast<size_t>(k)] = 1;
                if (member_evaluated[static_cast<size_t>(k)]) {
                  local_active[static_cast<size_t>(k)] = 1;
                }
              }
            }
            const MultiGPUValidMeanStep step =
                mean_es_barrier->Exchange(it + 1, local_orig_ids, local_vals, local_has, local_active);
            global_best_iter = step.global_best_iter;
            improved = step.is_new_best;
            mean_stop = step.should_stop;
          } else {
            const double mean_metric = sum_fold_metrics / static_cast<double>(n_fold_metrics);
            const double es_delta = base_config_.early_stopping_min_delta;
            improved = std::isfinite(mean_metric) &&
                       (global_best_iter == 0 ||
                        (global_higher_better ? (mean_metric > global_best_metric + es_delta)
                                              : (mean_metric < global_best_metric - es_delta)));
            if (improved) {
              global_best_metric = mean_metric;
              global_best_iter = it + 1;
              global_no_improve = 0;
            } else {
              ++global_no_improve;
              mean_stop = (global_no_improve >= early_stopping_rounds);
            }
          }
          if (improved) {
            for (int k = 0; k < K; ++k) {
              snapshot_member_oof(*members_[k], slots_[k % S]->multiclass_exec_stream());
            }
            if (track_best_oof) {
              for (int w = 0; w < S; ++w) {
                SynchronizeCUDAStream(slots_[w]->multiclass_exec_stream(), __FILE__, __LINE__);
              }
            }
          } else if (mean_stop) {
            for (int k = 0; k < K; ++k) {
              members_[k]->best_iter = std::min(global_best_iter, members_[k]->trained_iters);
              members_[k]->finished = true;
            }
            completed_iters = it + 1;
            break;
          }
        }
      }

      completed_iters = it + 1;
    }
  }

  // Ensure best_iter is populated even if mean-ES never hit patience before max_global_iters.
  if (has_fold_masks_ && early_stopping_rounds > 0 &&
      es_mode == EnsembleEarlyStoppingMode::kMeanAcrossFolds && global_best_iter > 0) {
    for (int k = 0; k < K; ++k) {
      members_[k]->best_iter = std::min(global_best_iter, members_[k]->trained_iters);
    }
  }

  // Ensure all slot streams finish before extracting models / OOF predictions.
  for (int w = 0; w < S; ++w) {
    SynchronizeCUDAStream(slots_[w]->multiclass_exec_stream(), __FILE__, __LINE__);
  }
  SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);

  {
    size_t f_end = 0, t_end = 0;
    CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&f_end, &t_end));
    LogMemorySnapshot("train_end", f_end);
    min_free_vram = std::min(min_free_vram, f_end);
  }

  const auto t_train_end = std::chrono::steady_clock::now();
  result.stats.total_trees_trained = atomic_trees_trained.load(std::memory_order_relaxed);
  result.stats.completed_iterations = completed_iters;
  result.stats.train_ms =
      std::chrono::duration<double, std::milli>(t_train_end - t_train_start).count();
  result.stats.time_limit_reached = time_limit_hit.load(std::memory_order_relaxed);
  result.deadline = train_deadline;
  result.stats.peak_vram_mb = static_cast<double>(total_vram > min_free_vram ? total_vram - min_free_vram : 0) /
                              (1024.0 * 1024.0);

  // Assemble 1-D (num_data), 2-D (num_oof_groups, num_data), or multiclass (num_oof_groups, num_data, num_class)
  // OOF predictions directly on GPU and transfer back to host in ONE single D2H copy.
  // When some rows do not belong to any validation fold (e.g. TimeSeriesSplit burn-in/gap rows),
  // pre-fill with NaN so callers can distinguish unvalidated rows from zero predictions.
  if (has_fold_masks_ && return_oof) {
    const size_t group_elems = static_cast<size_t>(num_data_) * static_cast<size_t>(num_class_);
    const size_t total_oof = static_cast<size_t>(eff_oof_groups) * group_elems;
    result.oof_predictions.resize(total_oof);
    CUDAVector<double> d_oof_all;
    d_oof_all.Resize(total_oof);
    // Initialize each OOF group independently: fill with NaN when that group has rows never assigned to any
    // validation fold (e.g. TimeSeriesSplit burn-in/gap rows or partial fold coverage), and zero otherwise.
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    const size_t max_chunk = static_cast<size_t>(std::numeric_limits<data_size_t>::max());
    for (int g = 0; g < eff_oof_groups; ++g) {
      std::array<bool, 256> group_fids{};
      size_t group_valid_rows = 0;
      for (int k = 0; k < K; ++k) {
        const MemberState& m = *members_[k];
        if (!IsCVMember(m) || m.spec.oof_group != g || m.valid_cnt <= 0) {
          continue;
        }
        const size_t fid = static_cast<size_t>(m.spec.fold_id);
        if (!group_fids[fid]) {
          group_fids[fid] = true;
          group_valid_rows += static_cast<size_t>(m.valid_cnt);
        }
      }
      double* group_ptr = d_oof_all.RawData() + static_cast<size_t>(g) * group_elems;
      if (group_valid_rows < static_cast<size_t>(num_data_)) {
        for (size_t off = 0; off < group_elems; off += max_chunk) {
          const data_size_t cnt = static_cast<data_size_t>(std::min(max_chunk, group_elems - off));
          EnsembleLaunchFillDouble(group_ptr + off, nan_val, cnt, nullptr);
        }
      } else {
        SetCUDAMemory<double>(group_ptr, 0, group_elems, __FILE__, __LINE__);
      }
    }
    if (obj_kind_ == ObjKind::kMulticlass) {
      const bool apply_softmax = !oof_raw_score;
      for (int k = 0; k < K; ++k) {
        MemberState& m = *members_[k];
        if (!IsCVMember(m) || m.valid_cnt <= 0 || m.trees.empty()) {
          continue;
        }
        const size_t group_offset =
            static_cast<size_t>(m.spec.oof_group) * static_cast<size_t>(num_data_) * static_cast<size_t>(num_class_);
        const double* src_ptr = m.best_oof_snapshotted ? m.best_oof_scores.RawDataReadOnly()
                                                       : m.cuda_scores.RawDataReadOnly();
        EnsembleLaunchScatterMulticlassOOF(src_ptr, m.valid_indices_ptr, m.valid_cnt, num_class_, num_data_,
                                           m.best_oof_snapshotted, apply_softmax,
                                           d_oof_all.RawData() + group_offset, nullptr);
      }
    } else {
      const bool apply_sig = (!oof_raw_score && obj_kind_ == ObjKind::kBinary);
      for (int k = 0; k < K; ++k) {
        MemberState& m = *members_[k];
        if (!IsCVMember(m) || m.valid_cnt <= 0 || m.trees.empty()) {
          continue;
        }
        const size_t group_offset = static_cast<size_t>(m.spec.oof_group) * static_cast<size_t>(num_data_);
        const double sig = static_cast<double>(m.config.sigmoid);
        const double* src_ptr = m.best_oof_snapshotted ? m.best_oof_scores.RawDataReadOnly()
                                                       : m.cuda_scores.RawDataReadOnly();
        EnsembleLaunchScatterOOF(src_ptr, m.valid_indices_ptr, m.valid_cnt, m.best_oof_snapshotted,
                                 apply_sig, sig, d_oof_all.RawData() + group_offset, nullptr);
      }
    }
    CopyFromCUDADeviceToHost<double>(result.oof_predictions.data(), d_oof_all.RawDataReadOnly(),
                                     total_oof, __FILE__, __LINE__);
    // The rows of a fold are those of its last member with trees in the group. Without one they are NaN rather than
    // init_score/0.0, so OOF never disagrees with an empty exported booster or silently corrupts downstream selectors.
    std::set<std::pair<int, int>> filled;
    for (int k = 0; k < K; ++k) {
      const MemberState& m = *members_[k];
      if (IsCVMember(m) && !m.trees.empty()) {
        filled.insert({m.spec.oof_group, m.spec.fold_id});
      }
    }
    const double kNan = std::numeric_limits<double>::quiet_NaN();
    for (int k = 0; k < K; ++k) {
      MemberState& m = *members_[k];
      if (!IsCVMember(m) || m.valid_cnt <= 0 || filled.count({m.spec.oof_group, m.spec.fold_id}) > 0) {
        continue;
      }
      const auto& v_rows = host_fold_valid_rows_[static_cast<size_t>(m.spec.fold_id)];
      if (obj_kind_ == ObjKind::kMulticlass) {
        const size_t group_offset =
            static_cast<size_t>(m.spec.oof_group) * static_cast<size_t>(num_data_) * static_cast<size_t>(num_class_);
        for (const data_size_t row : v_rows) {
          double* dst = result.oof_predictions.data() + group_offset +
                        static_cast<size_t>(row) * static_cast<size_t>(num_class_);
          for (int c = 0; c < num_class_; ++c) {
            dst[c] = kNan;
          }
        }
      } else {
        const size_t group_offset = static_cast<size_t>(m.spec.oof_group) * static_cast<size_t>(num_data_);
        for (const data_size_t row : v_rows) {
          result.oof_predictions[group_offset + static_cast<size_t>(row)] = kNan;
        }
      }
    }
  }

  // Package each member's trained trees into a standalone detached GBDT model.
  result.models.resize(static_cast<size_t>(K));
  result.best_iterations.resize(static_cast<size_t>(K), 0);
  result.member_train_priors.resize(static_cast<size_t>(K), 0.0);
  result.member_has_split.resize(static_cast<size_t>(K), false);
  result.global_best_iteration = global_best_iter;
  for (int k = 0; k < K; ++k) {
    MemberState& m = *members_[k];
    result.best_iterations[static_cast<size_t>(k)] = m.best_iter;
    result.member_train_priors[static_cast<size_t>(k)] = m.train_prior;
    const ObjectiveFunction* member_obj = template_objective_.get();
    std::unique_ptr<ObjectiveFunction> custom_obj;
    if (obj_kind_ == ObjKind::kBinary && m.config.sigmoid != base_config_.sigmoid) {
      custom_obj.reset(ObjectiveFunction::CreateObjectiveFunction(m.config.objective, m.config));
      member_obj = custom_obj.get();
    } else if (obj_kind_ == ObjKind::kRanking && m.member_rank_obj != nullptr) {
      member_obj = m.member_rank_obj.get();
    }
    if (m.is_dart && (use_mean_es || m.eff_es_rounds > 0) && m.best_iter > 0 && !m.best_dart_cum_scale.empty()) {
      const size_t n_restore = std::min<size_t>(
          static_cast<size_t>(m.best_iter), std::min(m.best_dart_cum_scale.size(), m.trees.size()));
      for (size_t idx = 0; idx < n_restore; ++idx) {
        if (idx < m.dart_cum_scale.size() && m.dart_cum_scale[idx] > 0.0) {
          const double ratio = m.best_dart_cum_scale[idx] / m.dart_cum_scale[idx];
          if (std::fabs(ratio - 1.0) > 1e-15) {
            m.trees[idx]->Shrinkage(ratio);
            if (idx == 0 && std::fabs(m.dart_tree0_bias) > kEpsilon) {
              const double prev_shrink = m.trees[idx]->shrinkage();
              m.trees[idx]->AddBias(m.dart_tree0_bias * (1.0 - ratio));
              m.trees[idx]->SetShrinkage(prev_shrink);
            }
          }
        }
      }
      m.trees.resize(n_restore);
    }
    result.member_has_split[static_cast<size_t>(k)] = HasSplit(m.trees);
    // the counterpart of GBDT::TrainTreeRidgeFallback for members, see TrainRetryingSplitless
    const bool has_labels_to_split =
        obj_kind_ == ObjKind::kBinary ? m.need_train
                                      : obj_kind_ == ObjKind::kMulticlass &&
                                            std::count(m.class_need_train.begin(), m.class_need_train.end(), 1) > 1;
    if (!quant_ridge_off_ && has_labels_to_split && m.config.ResolvedQuantMode() == QuantMode::kFixedPoint &&
        !m.trees.empty() && !result.member_has_split[static_cast<size_t>(k)]) {
      // mean early stopping shares one best round between all members, so one of them is not trained again
      if (obj_kind_ == ObjKind::kBinary && !soft_labels_ && !use_mean_es &&
          FalcataPlan::FromConfig(m.config).ridge_retries > 0) {
        result.splitless_retry_members.push_back(k);
      } else {
        ++result.splitless_warned;
      }
    }
    if (m.is_rf && m.config.rf_breiman_leaves && obj_kind_ == ObjKind::kBinary && !soft_labels_ &&
        m.config.focal_gamma <= 0.0 && m.config.focal_alpha < 0.0 &&
        m.config.asl_gamma_neg <= 0.0 && m.config.binary_pos_margin <= 0.0) {
      for (auto& tree : m.trees) {
        if (tree != nullptr) {
          tree->RecomputeInternalValuesFromLeaves();
        }
      }
    }
    result.models[static_cast<size_t>(k)] = GBDT::BuildFromTrainedTrees(
        m.config, *train_data_, member_obj, std::move(m.trees), /*num_tree_per_iteration=*/num_class_);
  }

  return result;
}

void CUDAEnsembleTrainer::DartDropForMember(MemberState* m, cudaStream_t stream) {
  m->dart_drop_index.clear();
  const int cur_iter = static_cast<int>(m->trees.size());
  const bool is_skip = m->dart_rng.NextFloat() < m->config.skip_drop;
  if (!is_skip && cur_iter > 0) {
    double drop_rate = m->config.drop_rate;
    if (!m->config.uniform_drop) {
      const double inv_avg = static_cast<double>(m->dart_tree_weight.size()) / m->dart_sum_weight;
      if (m->config.max_drop > 0) {
        drop_rate = std::min(drop_rate, m->config.max_drop * inv_avg / m->dart_sum_weight);
      }
      for (int i = 0; i < cur_iter; ++i) {
        if (m->dart_rng.NextFloat() < drop_rate * m->dart_tree_weight[static_cast<size_t>(i)] * inv_avg) {
          m->dart_drop_index.push_back(i);
          if (m->config.max_drop > 0 && static_cast<int>(m->dart_drop_index.size()) >= m->config.max_drop) {
            break;
          }
        }
      }
    } else {
      if (m->config.max_drop > 0) {
        drop_rate = std::min(drop_rate, m->config.max_drop / static_cast<double>(cur_iter));
      }
      for (int i = 0; i < cur_iter; ++i) {
        if (m->dart_rng.NextFloat() < drop_rate) {
          m->dart_drop_index.push_back(i);
          if (m->config.max_drop > 0 && static_cast<int>(m->dart_drop_index.size()) >= m->config.max_drop) {
            break;
          }
        }
      }
    }
  }
  if (!m->dart_drop_index.empty()) {
    std::vector<int> cached_idx;
    std::vector<const Tree*> cached_trees;
    cached_idx.reserve(m->dart_drop_index.size());
    cached_trees.reserve(m->dart_drop_index.size());
    for (int idx : m->dart_drop_index) {
      Tree* t = m->trees[static_cast<size_t>(idx)].get();
      if (idx == 0 && std::fabs(m->dart_tree0_bias) > kEpsilon) {
        const double prev_shrink = t->shrinkage();
        if (t->is_cuda_tree()) {
          static_cast<CUDATree*>(t)->AddBiasOnStream(-m->dart_tree0_bias, stream);
        } else {
          t->AddBias(-m->dart_tree0_bias);
        }
        t->SetShrinkage(prev_shrink);
      }
      if (t->is_cuda_tree()) {
        static_cast<CUDATree*>(t)->ShrinkageOnStream(-1.0, stream);
      } else {
        t->Shrinkage(-1.0);
      }
      if (m->dart_cache != nullptr && m->dart_cache->IsCached(idx, t->num_leaves())) {
        cached_idx.push_back(idx);
        cached_trees.push_back(t);
      } else if (t->is_cuda_tree()) {
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
        static_cast<CUDATree*>(t)->AddPredictionToScore(train_data_, num_data_, m->cuda_scores.RawData());
        SynchronizeCUDADevice(__FILE__, __LINE__);
      } else if (t->num_leaves() <= 1) {
        EnsembleLaunchAddScalarDouble(m->cuda_scores.RawData(), t->LeafOutput(0), num_data_, stream);
      }
    }
    if (!cached_idx.empty()) {
      m->dart_cache->ApplyFusedScoreDelta(cached_idx, cached_trees, m->cuda_scores.RawData(), stream);
    }
  }
  if (!m->config.xgboost_dart_mode) {
    m->dart_shrinkage_rate = m->learning_rate / (1.0 + static_cast<double>(m->dart_drop_index.size()));
  } else {
    if (m->dart_drop_index.empty()) {
      m->dart_shrinkage_rate = m->learning_rate;
    } else {
      m->dart_shrinkage_rate = m->learning_rate / (m->learning_rate + static_cast<double>(m->dart_drop_index.size()));
    }
  }
}

void CUDAEnsembleTrainer::DartRestoreDroppedForMember(MemberState* m, cudaStream_t stream) {
  if (m->dart_drop_index.empty()) {
    return;
  }
  std::vector<int> cached_idx;
  std::vector<const Tree*> cached_trees;
  cached_idx.reserve(m->dart_drop_index.size());
  cached_trees.reserve(m->dart_drop_index.size());
  for (int idx : m->dart_drop_index) {
    Tree* t = m->trees[static_cast<size_t>(idx)].get();
    if (t->is_cuda_tree()) {
      static_cast<CUDATree*>(t)->ShrinkageOnStream(-1.0, stream);
    } else {
      t->Shrinkage(-1.0);
    }
    if (m->dart_cache != nullptr && m->dart_cache->IsCached(idx, t->num_leaves())) {
      cached_idx.push_back(idx);
      cached_trees.push_back(t);
    } else if (t->is_cuda_tree()) {
      SynchronizeCUDAStream(stream, __FILE__, __LINE__);
      static_cast<CUDATree*>(t)->AddPredictionToScore(train_data_, num_data_, m->cuda_scores.RawData());
      SynchronizeCUDADevice(__FILE__, __LINE__);
    } else if (t->num_leaves() <= 1) {
      EnsembleLaunchAddScalarDouble(m->cuda_scores.RawData(), t->LeafOutput(0), num_data_, stream);
    }
  }
  if (!cached_idx.empty()) {
    m->dart_cache->ApplyFusedScoreDelta(cached_idx, cached_trees, m->cuda_scores.RawData(), stream);
  }
  for (int idx : m->dart_drop_index) {
    if (idx == 0 && std::fabs(m->dart_tree0_bias) > kEpsilon) {
      Tree* t = m->trees[0].get();
      const double prev_shrink = t->shrinkage();
      if (t->is_cuda_tree()) {
        static_cast<CUDATree*>(t)->AddBiasOnStream(m->dart_tree0_bias, stream);
      } else {
        t->AddBias(m->dart_tree0_bias);
      }
      t->SetShrinkage(prev_shrink);
    }
  }
  m->dart_drop_index.clear();
}

void CUDAEnsembleTrainer::DartNormalizeForMember(MemberState* m, cudaStream_t stream) {
  const double k = static_cast<double>(m->dart_drop_index.size());
  if (!m->dart_drop_index.empty()) {
    const double shrink_factor = !m->config.xgboost_dart_mode
        ? (-k / (k + 1.0))
        : (-k / (k + m->learning_rate));
    const double wt_drop_denom = !m->config.xgboost_dart_mode
        ? (k + 1.0)
        : (k + m->learning_rate);
    std::vector<int> cached_idx;
    std::vector<const Tree*> cached_trees;
    cached_idx.reserve(m->dart_drop_index.size());
    cached_trees.reserve(m->dart_drop_index.size());
    for (int idx : m->dart_drop_index) {
      Tree* t = m->trees[static_cast<size_t>(idx)].get();
      if (t->is_cuda_tree()) {
        static_cast<CUDATree*>(t)->ShrinkageOnStream(shrink_factor, stream);
      } else {
        t->Shrinkage(shrink_factor);
      }
      if (m->dart_cache != nullptr && m->dart_cache->IsCached(idx, t->num_leaves())) {
        cached_idx.push_back(idx);
        cached_trees.push_back(t);
      } else if (t->is_cuda_tree()) {
        SynchronizeCUDAStream(stream, __FILE__, __LINE__);
        static_cast<CUDATree*>(t)->AddPredictionToScore(train_data_, num_data_, m->cuda_scores.RawData());
        SynchronizeCUDADevice(__FILE__, __LINE__);
      } else if (t->num_leaves() <= 1) {
        EnsembleLaunchAddScalarDouble(m->cuda_scores.RawData(), t->LeafOutput(0), num_data_, stream);
      }
      if (!m->config.uniform_drop) {
        m->dart_sum_weight -= m->dart_tree_weight[static_cast<size_t>(idx)] / wt_drop_denom;
        m->dart_tree_weight[static_cast<size_t>(idx)] *= (k / wt_drop_denom);
      }
      m->dart_cum_scale[static_cast<size_t>(idx)] *= (k / wt_drop_denom);
    }
    if (!cached_idx.empty()) {
      m->dart_cache->ApplyFusedScoreDelta(cached_idx, cached_trees, m->cuda_scores.RawData(), stream);
    }
    for (int idx : m->dart_drop_index) {
      if (idx == 0 && std::fabs(m->dart_tree0_bias) > kEpsilon) {
        Tree* t = m->trees[0].get();
        const double prev_shrink = t->shrinkage();
        if (t->is_cuda_tree()) {
          static_cast<CUDATree*>(t)->AddBiasOnStream(m->dart_tree0_bias, stream);
        } else {
          t->AddBias(m->dart_tree0_bias);
        }
        t->SetShrinkage(prev_shrink);
      }
    }
  }
  m->dart_cum_scale.push_back(1.0);
  if (!m->config.uniform_drop) {
    m->dart_tree_weight.push_back(m->dart_shrinkage_rate);
    m->dart_sum_weight += m->dart_shrinkage_rate;
  }
  m->dart_drop_index.clear();
}

std::vector<int> CUDAEnsembleTrainer::ResolveGPUList(const int num_gpu,
                                                     const std::string& gpu_device_id_list,
                                                     const int default_gpu_id,
                                                     const int device_count_override) {
  int max_num_gpu = device_count_override;
  if (max_num_gpu < 0) {
    max_num_gpu = 0;
    const cudaError_t err = cudaGetDeviceCount(&max_num_gpu);
    if (err != cudaSuccess || max_num_gpu <= 0) {
      max_num_gpu = 1;
    }
  }
  std::vector<int> gpu_list;
  if (!gpu_device_id_list.empty()) {
    std::vector<std::string> tokens = Common::Split(gpu_device_id_list.c_str(), ',');
    std::vector<int> seen(static_cast<size_t>(max_num_gpu), 0);
    for (const std::string& tok : tokens) {
      int gpu_id = -1;
      if (Common::AtoiAndCheck(tok.c_str(), &gpu_id) && gpu_id >= 0 && gpu_id < max_num_gpu) {
        if (!seen[static_cast<size_t>(gpu_id)]) {
          seen[static_cast<size_t>(gpu_id)] = 1;
          gpu_list.push_back(gpu_id);
        }
      } else {
        Log::Warning("CUDAEnsembleTrainer: ignoring invalid GPU ID '%s' in gpu_device_id_list (max=%d).",
                     tok.c_str(), max_num_gpu);
      }
    }
    if (num_gpu > 0 && static_cast<int>(gpu_list.size()) > num_gpu) {
      gpu_list.resize(static_cast<size_t>(num_gpu));
    }
  }
  if (gpu_list.empty()) {
    if (num_gpu <= 1) {
      const int dev = (default_gpu_id >= 0 && default_gpu_id < max_num_gpu) ? default_gpu_id : 0;
      gpu_list.push_back(dev);
    } else {
      const int count = std::min(num_gpu, max_num_gpu);
      gpu_list.reserve(static_cast<size_t>(count));
      for (int i = 0; i < count; ++i) {
        gpu_list.push_back(i);
      }
    }
  }
  return gpu_list;
}

std::vector<std::vector<int>> CUDAEnsembleTrainer::PlanMultiGPUShards(
    const std::vector<EnsembleMemberSpec>& members,
    const std::string& base_params,
    const int num_iterations,
    const int num_gpus) {
  const int K = static_cast<int>(members.size());
  const int G = std::max(1, std::min(num_gpus, K));
  std::vector<std::vector<int>> shards(static_cast<size_t>(G));
  if (G == 1) {
    shards[0].resize(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) shards[0][static_cast<size_t>(k)] = k;
    return shards;
  }
  auto base_map = Config::Str2Map(base_params.c_str());
  base_map["num_gpu"] = "1";
  Config base_cfg;
  base_cfg.Set(base_map);

  std::vector<std::pair<double, int>> weighted_members;
  weighted_members.reserve(static_cast<size_t>(K));
  for (int k = 0; k < K; ++k) {
    auto m_map = base_map;
    if (!members[static_cast<size_t>(k)].param_overrides.empty()) {
      auto ov_map = Config::Str2Map(members[static_cast<size_t>(k)].param_overrides.c_str());
      for (const auto& kv : ov_map) {
        m_map[kv.first] = kv.second;
      }
    }
    m_map["num_gpu"] = "1";
    Config m_cfg;
    m_cfg.Set(m_map);
    const int eff_iters =
        (members[static_cast<size_t>(k)].max_iterations > 0) ? members[static_cast<size_t>(k)].max_iterations : num_iterations;
    const double cost = static_cast<double>(std::max(1, eff_iters)) *
                        static_cast<double>(std::max(2, m_cfg.num_leaves));
    weighted_members.emplace_back(cost, k);
  }
  // Stable LPT: heaviest members first; ties preserve original member index for round-robin balance.
  std::stable_sort(weighted_members.begin(), weighted_members.end(),
                   [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                     return a.first > b.first;
                   });
  std::vector<double> shard_loads(static_cast<size_t>(G), 0.0);
  for (const auto& item : weighted_members) {
    int best_g = 0;
    for (int g = 1; g < G; ++g) {
      if (shard_loads[static_cast<size_t>(g)] < shard_loads[static_cast<size_t>(best_g)]) {
        best_g = g;
      }
    }
    shards[static_cast<size_t>(best_g)].push_back(item.second);
    shard_loads[static_cast<size_t>(best_g)] += item.first;
  }
  // Sort indices inside each shard ascending so member ordering within a GPU is deterministic.
  for (auto& s : shards) {
    std::sort(s.begin(), s.end());
  }
  return shards;
}

namespace {

std::string RewriteBaseParamsForSingleGPU(const std::string& base_params, const int gpu_device_id) {
  auto m = Config::Str2Map(base_params.c_str());
  ParameterAlias::KeyAliasTransform(&m);
  m["num_gpu"] = "1";
  m["gpu_device_id"] = std::to_string(gpu_device_id);
  m.erase("gpu_device_id_list");
  std::string out;
  out.reserve(base_params.size() + 64);
  for (const auto& kv : m) {
    if (!out.empty()) out.push_back(' ');
    out += kv.first;
    out.push_back('=');
    out += kv.second;
  }
  return out;
}

/*! \brief What one trainer is built from, apart from its members. */
struct EnsembleTrainerInputs {
  const Dataset* train_data;
  const std::string& base_params;
  const uint8_t* fold_ids;
  const uint8_t* base_row_mult;
  const uint8_t* base_exempt_fold;
  bool is_multigpu_shard;
  int force_constant_hessian;
  bool is_shared_gpu_shard;
};

/*! \brief Replace member `k` of `out` by member `j` of `retry`, with its validation metrics and OOF rows. */
void TakeRetriedMember(EnsembleTrainResult* out, EnsembleTrainResult* retry, const size_t k, const size_t j,
                       const bool owns_oof_fold, const EnsembleMemberSpec& spec, const uint8_t* fold_ids,
                       const data_size_t num_data) {
  out->models[k] = std::move(retry->models[j]);
  out->member_has_split[k] = true;
  out->best_iterations[k] = retry->best_iterations[j];
  if (!out->valid_metrics.empty() && !retry->valid_metrics.empty()) {
    const size_t num_members = out->models.size();
    const size_t num_retried = retry->models.size();
    const size_t rows = out->valid_metrics.size() / num_members;
    const size_t retry_rows = retry->valid_metrics.size() / num_retried;
    // a member that stopped earlier keeps its last value
    for (size_t it = rows; it < retry_rows; ++it) {
      for (size_t m = 0; m < num_members; ++m) {
        const double last = out->valid_metrics[(it - 1) * num_members + m];
        out->valid_metrics.push_back(last);
      }
    }
    for (size_t it = 0; it < std::max(rows, retry_rows); ++it) {
      out->valid_metrics[it * num_members + k] =
          retry->valid_metrics[std::min(it, retry_rows - 1) * num_retried + j];
    }
  }
  if (owns_oof_fold && !out->oof_predictions.empty() && !retry->oof_predictions.empty()) {
    const size_t offset = static_cast<size_t>(spec.oof_group) * static_cast<size_t>(num_data);
    for (data_size_t row = 0; row < num_data; ++row) {
      if (fold_ids[row] == spec.fold_id) {
        out->oof_predictions[offset + static_cast<size_t>(row)] =
            retry->oof_predictions[offset + static_cast<size_t>(row)];
      }
    }
  }
}

/*!
 * \brief CUDAEnsembleTrainer::Train, followed by one more training of the binary fixed-point members that
 *        came out without a split, without the mode's safety term (as GBDT::TrainTreeRidgeFallback does for
 *        a single model). The members keep their folds, rows, sampling and seeds; one that still has no split
 *        keeps its first model.
 */
EnsembleTrainResult TrainRetryingSplitless(
    const EnsembleTrainerInputs& in, const std::vector<EnsembleMemberSpec>& members,
    const bool shared_feature_sampling, const int num_iterations, const int early_stopping_rounds,
    const EnsembleEarlyStoppingMode es_mode, const bool return_oof, const bool oof_raw_score,
    const EnsembleValidMetricKind valid_metric_kind, const int num_oof_groups, const bool need_valid_metrics,
    const double time_limit_sec, CUDAEnsembleTrainer::MultiGPUValidMeanBarrier* mean_es_barrier,
    const int barrier_max_iters,
    const std::vector<int>* shard_orig_member_ids, const bool has_external_deadline,
    const std::chrono::steady_clock::time_point external_deadline) {
  const auto train = [&](const std::vector<EnsembleMemberSpec>& specs, const bool shared_sampling,
                         const bool ridge_off, const bool external,
                         const std::chrono::steady_clock::time_point deadline) {
    CUDAEnsembleTrainer trainer(in.train_data, in.base_params, specs, in.fold_ids, in.base_row_mult,
                                shared_sampling, in.base_exempt_fold, in.is_multigpu_shard,
                                in.force_constant_hessian, in.is_shared_gpu_shard, ridge_off);
    return trainer.Train(num_iterations, early_stopping_rounds, es_mode, return_oof, oof_raw_score,
                         valid_metric_kind, num_oof_groups, need_valid_metrics, time_limit_sec,
                         mean_es_barrier, barrier_max_iters, shard_orig_member_ids, external, deadline);
  };
  EnsembleTrainResult out =
      train(members, shared_feature_sampling, /*ridge_off=*/false, has_external_deadline, external_deadline);
  const std::vector<int> splitless = std::move(out.splitless_retry_members);
  if (splitless.empty()) {
    return out;
  }
  // the second training ends where the first one's time limit ends
  const bool has_deadline = has_external_deadline || time_limit_sec > 0.0;
  if (out.stats.time_limit_reached || (has_deadline && DeadlineNow() >= out.deadline)) {
    out.stats.time_limit_reached = true;
    out.splitless_warned += static_cast<int>(splitless.size());
    return out;
  }
  std::vector<EnsembleMemberSpec> specs;
  specs.reserve(splitless.size());
  for (const int k : splitless) {
    specs.push_back(members[static_cast<size_t>(k)]);
  }
  EnsembleTrainResult retry =
      train(specs, out.stats.shared_feature_sampling, /*ridge_off=*/true, has_deadline, out.deadline);

  // the OOF rows of a (group, fold) are those of its last member with trees
  std::vector<bool> owns_oof_fold(members.size(), false);
  std::set<std::pair<int, int>> owned;
  for (size_t k = members.size(); k-- > 0;) {
    if (members[k].fold_id >= 0 && out.models[k]->NumberOfTotalModel() > 0) {
      owns_oof_fold[k] = owned.insert({members[k].oof_group, members[k].fold_id}).second;
    }
  }
  int repaired = 0;
  for (size_t j = 0; j < splitless.size(); ++j) {
    const size_t k = static_cast<size_t>(splitless[j]);
    if (!retry.member_has_split[j]) {
      if (retry.stats.time_limit_reached) {
        ++out.splitless_warned;
      }
      continue;
    }
    TakeRetriedMember(&out, &retry, k, j, owns_oof_fold[k], members[k], in.fold_ids, in.train_data->num_data());
    ++repaired;
  }
  if (repaired > 0) {
    Log::Info("%d ensemble member(s) had no split worth more than the safety term of fixed-point quantized "
              "training; they are grown without the term", repaired);
  }
  out.stats.completed_iterations = std::max(out.stats.completed_iterations, retry.stats.completed_iterations);
  out.stats.total_trees_trained += retry.stats.total_trees_trained;
  out.stats.idle_member_steps += retry.stats.idle_member_steps;
  out.stats.peak_vram_mb = std::max(out.stats.peak_vram_mb, retry.stats.peak_vram_mb);
  out.stats.slot_init_ms += retry.stats.slot_init_ms;
  out.stats.train_ms += retry.stats.train_ms;
  out.stats.time_limit_reached = retry.stats.time_limit_reached;
  return out;
}

struct ScopedCUDADeviceRestore {
  int prev_dev = -1;
  bool active = false;
  ScopedCUDADeviceRestore() { active = (cudaGetDevice(&prev_dev) == cudaSuccess); }
  ~ScopedCUDADeviceRestore() {
    if (active) {
      (void)cudaSetDevice(prev_dev);
    }
  }
};

void ValidateMultiGPUMemberOverrides(const std::vector<EnsembleMemberSpec>& members,
                                     const Config& base_cfg) {
  for (size_t k = 0; k < members.size(); ++k) {
    if (members[k].param_overrides.empty()) continue;
    auto ov = Config::Str2Map(members[k].param_overrides.c_str());
    ParameterAlias::KeyAliasTransform(&ov);
    if (ov.count("gpu_device_id") > 0 || ov.count("gpu_device_id_list") > 0) {
      Log::Fatal("CUDAEnsembleTrainer::TrainMultiGPU: member %zu must not override gpu_device_id or "
                 "gpu_device_id_list (device placement is managed by multi-GPU sharding).", k);
    }
    int m_num_gpu = 1;
    if (Config::GetInt(ov, "num_gpu", &m_num_gpu) && m_num_gpu > 1) {
      Log::Fatal("CUDAEnsembleTrainer::TrainMultiGPU: member %zu must not override num_gpu=%d (> 1).",
                 k, m_num_gpu);
    }
    std::string m_dev_type;
    if (Config::GetString(ov, "device_type", &m_dev_type) && m_dev_type != "cuda") {
      Log::Fatal("CUDAEnsembleTrainer::TrainMultiGPU: member %zu must not override device_type='%s'.",
                 k, m_dev_type.c_str());
    }
    std::string m_plan;
    if (Config::GetString(ov, "cuda_plan", &m_plan) && m_plan != base_cfg.cuda_plan) {
      Log::Fatal("CUDAEnsembleTrainer::TrainMultiGPU: member %zu differs from base cuda_plan "
                 "(heterogeneous cuda_plan overrides are not supported across multi-GPU shards).", k);
    }
    if (ov.count("label_gain") > 0) {
      Log::Fatal("CUDAEnsembleTrainer::TrainMultiGPU: member %zu must not override label_gain "
                 "(set label_gain in base_params so ranking DCG tables are shared safely).", k);
    }
  }
}

EnsembleTrainResult RunSingleGPUWithDeviceIsolation(
    const Dataset* train_data,
    const std::string& single_params,
    const int dev,
    const std::vector<EnsembleMemberSpec>& members,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const bool shared_feature_sampling,
    const uint8_t* base_exempt_fold,
    const int num_iterations,
    const int early_stopping_rounds,
    const EnsembleEarlyStoppingMode es_mode,
    const bool return_oof,
    const bool oof_raw_score,
    const EnsembleValidMetricKind valid_metric_kind,
    const int num_oof_groups,
    const bool need_valid_metrics,
    const double time_limit_sec) {
  CUDAEnsembleTrainer::ValidateSingleGPUMemberDevices(members, dev);
  ScopedCUDADeviceRestore dev_guard;
  SetCUDADevice(dev, __FILE__, __LINE__);
  const int parent_dev = train_data->gpu_device_id();
  std::unique_ptr<Dataset> owned_ds;
  const Dataset* target_ds = train_data;
  if (parent_dev >= 0 && parent_dev != dev) {
    const data_size_t num_data = train_data->num_data();
    std::vector<data_size_t> all_rows(static_cast<size_t>(num_data));
    for (data_size_t i = 0; i < num_data; ++i) {
      all_rows[static_cast<size_t>(i)] = i;
    }
    owned_ds.reset(new Dataset(num_data));
    owned_ds->ReSize(num_data);
    owned_ds->CopyFeatureMapperFrom(train_data);
    owned_ds->CopySubrowToDevice(train_data, all_rows.data(), num_data, true, dev);
    target_ds = owned_ds.get();
  }
  const EnsembleTrainerInputs inputs{target_ds, single_params, fold_ids, base_row_mult, base_exempt_fold,
                                     /*is_multigpu_shard=*/false, /*force_constant_hessian=*/-1,
                                     /*is_shared_gpu_shard=*/false};
  EnsembleTrainResult out = TrainRetryingSplitless(
      inputs, members, shared_feature_sampling, num_iterations, early_stopping_rounds, es_mode, return_oof,
      oof_raw_score, valid_metric_kind, num_oof_groups, need_valid_metrics, time_limit_sec,
      /*mean_es_barrier=*/nullptr, /*barrier_max_iters=*/0, /*shard_orig_member_ids=*/nullptr,
      /*has_external_deadline=*/false, std::chrono::steady_clock::time_point());
  WarnSplitlessMembers(out);
  return out;
}

}  // namespace

void CUDAEnsembleTrainer::ValidateSingleGPUMemberDevices(const std::vector<EnsembleMemberSpec>& members,
                                                         const int dev) {
  for (size_t k = 0; k < members.size(); ++k) {
    if (members[k].param_overrides.empty()) continue;
    auto ov = Config::Str2Map(members[k].param_overrides.c_str());
    ParameterAlias::KeyAliasTransform(&ov);
    const auto id = ov.find("gpu_device_id");
    if (id != ov.end()) {
      // an empty value leaves the member's config at the default, which like any negative id means card 0
      int member_dev = -1;
      (void)Config::GetInt(ov, "gpu_device_id", &member_dev);
      if (std::max(0, member_dev) != dev) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu (in training order) sets gpu_device_id=%s, but the ensemble "
                   "trains on device %d.", k, id->second.c_str(), dev);
      }
    }
    const auto list = ov.find("gpu_device_id_list");
    if (list == ov.end()) continue;
    for (const std::string& token : Common::Split(list->second.c_str(), ',')) {
      int listed = -1;
      if (!Common::AtoiAndCheck(token.c_str(), &listed) || listed != dev) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu (in training order) sets gpu_device_id_list=%s, but the "
                   "ensemble trains on device %d.", k, list->second.c_str(), dev);
      }
    }
  }
}

EnsembleTrainResult CUDAEnsembleTrainer::TrainMultiGPU(
    const Dataset* train_data,
    const std::string& base_params,
    const std::vector<EnsembleMemberSpec>& members,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const bool shared_feature_sampling,
    const uint8_t* base_exempt_fold,
    const int num_iterations,
    const int early_stopping_rounds,
    const EnsembleEarlyStoppingMode es_mode,
    const bool return_oof,
    const bool oof_raw_score,
    const EnsembleValidMetricKind valid_metric_kind,
    const int num_oof_groups,
    const bool need_valid_metrics,
    const double time_limit_sec) {
  // Extract GPU routing keys BEFORE Config::Set so single-GPU-compatible ensemble configs
  // (oblivious, sparse_oblique, lazy CEGB, rf_breiman_leaves) are never rejected by NCCL checks.
  auto base_map = Config::Str2Map(base_params.c_str());
  ParameterAlias::KeyAliasTransform(&base_map);
  int req_num_gpu = 1;
  (void)Config::GetInt(base_map, "num_gpu", &req_num_gpu);
  std::string req_gpu_list;
  (void)Config::GetString(base_map, "gpu_device_id_list", &req_gpu_list);
  int req_gpu_id = -1;
  (void)Config::GetInt(base_map, "gpu_device_id", &req_gpu_id);

  const std::vector<int> gpu_ids = ResolveGPUList(req_num_gpu, req_gpu_list, req_gpu_id);
  if (gpu_ids.size() <= 1 || members.size() <= 1) {
    const int dev = gpu_ids.empty() ? (req_gpu_id >= 0 ? req_gpu_id : 0) : gpu_ids[0];
    const std::string single_params =
        (req_num_gpu > 1 || !req_gpu_list.empty()) ? RewriteBaseParamsForSingleGPU(base_params, dev) : base_params;
    return RunSingleGPUWithDeviceIsolation(
        train_data, single_params, dev, members, fold_ids, base_row_mult, shared_feature_sampling,
        base_exempt_fold, num_iterations, early_stopping_rounds, es_mode, return_oof, oof_raw_score,
        valid_metric_kind, num_oof_groups, need_valid_metrics, time_limit_sec);
  }
  return TrainMultiGPUOnDevices(train_data, base_params, members, fold_ids, base_row_mult,
                                shared_feature_sampling, base_exempt_fold,
                                num_iterations, early_stopping_rounds, es_mode, return_oof, oof_raw_score,
                                valid_metric_kind, num_oof_groups, need_valid_metrics, time_limit_sec,
                                gpu_ids);
}

EnsembleTrainResult CUDAEnsembleTrainer::TrainMultiGPUOnDevices(
    const Dataset* train_data,
    const std::string& base_params,
    const std::vector<EnsembleMemberSpec>& members,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const bool shared_feature_sampling,
    const uint8_t* base_exempt_fold,
    const int num_iterations,
    const int early_stopping_rounds,
    const EnsembleEarlyStoppingMode es_mode,
    const bool return_oof,
    const bool oof_raw_score,
    const EnsembleValidMetricKind valid_metric_kind,
    const int num_oof_groups,
    const bool need_valid_metrics,
    const double time_limit_sec,
    const std::vector<int>& gpu_ids) {
  CHECK_NOTNULL(train_data);
  const int K = static_cast<int>(members.size());
  CHECK_GT(K, 0);
  if (!std::isfinite(time_limit_sec) || time_limit_sec < 0.0) {
    Log::Fatal("CUDAEnsembleTrainer::TrainMultiGPU requires finite time_limit_sec >= 0, got %g.", time_limit_sec);
  }
  if (gpu_ids.size() <= 1 || K <= 1) {
    const int dev = gpu_ids.empty() ? 0 : gpu_ids[0];
    const std::string single_params = RewriteBaseParamsForSingleGPU(base_params, dev);
    return RunSingleGPUWithDeviceIsolation(
        train_data, single_params, dev, members, fold_ids, base_row_mult, shared_feature_sampling,
        base_exempt_fold, num_iterations, early_stopping_rounds, es_mode, return_oof, oof_raw_score,
        valid_metric_kind, num_oof_groups, need_valid_metrics, time_limit_sec);
  }

  ScopedCUDADeviceRestore caller_dev_guard;
  const auto t_wall_start = std::chrono::steady_clock::now();
  const auto t_deadline_start = DeadlineNow();
  const bool has_deadline = (time_limit_sec > 0.0);
  const double clamped_limit_sec = std::min(time_limit_sec, 1e9);
  const auto shared_deadline =
      t_deadline_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                             std::chrono::duration<double>(clamped_limit_sec));

  auto base_map = Config::Str2Map(base_params.c_str());
  ParameterAlias::KeyAliasTransform(&base_map);
  base_map["num_gpu"] = "1";
  base_map.erase("gpu_device_id_list");
  Config base_cfg;
  base_cfg.Set(base_map);
  ValidateMultiGPUMemberOverrides(members, base_cfg);

  const int G = std::min<int>(static_cast<int>(gpu_ids.size()), K);
  const std::vector<std::vector<int>> shards = PlanMultiGPUShards(members, base_params, num_iterations, G);

  const int num_class = IsMulticlassObjective(base_cfg.objective) ? std::max(2, base_cfg.num_class) : 1;
  const int eff_oof_groups = std::max(1, num_oof_groups);
  const data_size_t num_data = train_data->num_data();
  const bool has_fold_masks = (fold_ids != nullptr);

  // Resolve global invariants ONCE across ALL K members before sharding so single-GPU and
  // multi-GPU always agree on shared_feature_sampling and is_constant_hessian_.
  bool eff_shared_feature_sampling = shared_feature_sampling;
  if (eff_shared_feature_sampling && K > 1) {
    const auto& first_mask = members[0].allowed_features;
    for (int k = 1; k < K; ++k) {
      if (members[static_cast<size_t>(k)].allowed_features != first_mask) {
        Log::Warning("CUDAEnsembleTrainer: disabling shared_feature_sampling because members use "
                     "heterogeneous feature masks.");
        eff_shared_feature_sampling = false;
        break;
      }
    }
  }
  bool any_mult_gt1 = false;
  if (base_row_mult != nullptr) {
    for (data_size_t i = 0; i < num_data; ++i) {
      if (base_row_mult[i] > 1u) {
        any_mult_gt1 = true;
        break;
      }
    }
  }
  if (!any_mult_gt1) {
    for (int k = 0; k < K; ++k) {
      const auto rp = members[static_cast<size_t>(k)].row_policy;
      if (rp == RowMultPolicy::kBootstrap || rp == RowMultPolicy::kBalancedROS) {
        any_mult_gt1 = true;
        break;
      }
    }
  }
  const bool global_is_const_hess =
      IsRegressionL2Objective(base_cfg.objective) &&
      (train_data->metadata().weights() == nullptr) && !any_mult_gt1;

  // Initialize process-global CUDA plan, saturation floor, current_device, and
  // ranking DCG tables ONCE on the caller thread before launching concurrent GPU workers.
  if (FLC_config_::current_device != lgbm_device_cuda) {
    FLC_config_::current_device = lgbm_device_cuda;
  }
  FalcataPlan::ResolveFromConfig(base_cfg);
  {
    int min_sm = std::numeric_limits<int>::max();
    for (int g = 0; g < G; ++g) {
      const int dev_id = gpu_ids[static_cast<size_t>(g)];
      int sm = 0;
      if (FalcataTryDeviceSMCount(dev_id < 0 ? 0 : dev_id, kSMSiteSaturationFloor, &sm) && sm > 0) {
        min_sm = std::min(min_sm, sm);
      }
    }
    if (min_sm < std::numeric_limits<int>::max()) {
      FalcataPlan::Mutable().batch_construct_saturation_floor =
          std::max(10, std::min(5120, static_cast<int>(160.0 * min_sm / 170.0 + 0.5)));
    }
  }
  if (IsRankingObjective(base_cfg.objective)) {
    std::vector<double> lg = base_cfg.label_gain;
    if (lg.empty()) {
      DCGCalculator::DefaultLabelGain(&lg);
    }
    DCGCalculator::Init(lg);
  }

  int global_max_iters = num_iterations;
  bool any_cv_member = false;
  bool any_es = false;
  for (int k = 0; k < K; ++k) {
    const int mi = (members[static_cast<size_t>(k)].max_iterations > 0)
                       ? members[static_cast<size_t>(k)].max_iterations
                       : num_iterations;
    global_max_iters = std::max(global_max_iters, mi);
    if (has_fold_masks && members[static_cast<size_t>(k)].fold_id >= 0) {
      any_cv_member = true;
    }
    const int eff_es = (members[static_cast<size_t>(k)].early_stopping_rounds >= 0)
                           ? members[static_cast<size_t>(k)].early_stopping_rounds
                           : early_stopping_rounds;
    if (eff_es > 0) {
      any_es = true;
    }
  }
  const bool use_mean_barrier =
      (es_mode == EnsembleEarlyStoppingMode::kMeanAcrossFolds) && any_cv_member && any_es;
  std::unique_ptr<MultiGPUValidMeanBarrier> mean_barrier;
  if (use_mean_barrier) {
    mean_barrier.reset(new MultiGPUValidMeanBarrier(
        G, K, early_stopping_rounds, IsHigherBetterMetric(valid_metric_kind),
        base_cfg.early_stopping_min_delta, has_deadline, shared_deadline));
  }

  // Non-materializing parent GPU discovery (never uploads train_data onto an excluded GPU).
  const int parent_dev = train_data->gpu_device_id();
  std::vector<int> dev_use_count(static_cast<size_t>(G), 0);
  for (int g = 0; g < G; ++g) {
    for (int j = 0; j < G; ++j) {
      if (gpu_ids[static_cast<size_t>(j)] == gpu_ids[static_cast<size_t>(g)]) {
        ++dev_use_count[static_cast<size_t>(g)];
      }
    }
  }

  // Prepare contiguous [0..num_data) row index vector once (read-only across secondary GPU threads).
  std::vector<data_size_t> all_rows(static_cast<size_t>(num_data));
  for (data_size_t i = 0; i < num_data; ++i) {
    all_rows[static_cast<size_t>(i)] = i;
  }

  std::vector<EnsembleTrainResult> shard_results(static_cast<size_t>(G));
  std::mutex err_mutex;
  std::exception_ptr first_origin_error;
  std::exception_ptr first_any_error;
  const LogLevel saved_log_level = Log::CurrentLevel();
  const Log::Callback saved_log_cb = Log::CurrentCallBack();
  const int saved_omp_threads = OMP_NUM_THREADS();

  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(G));
  // Exception-safe worker lifetime guard: if emplace_back throws, abort barrier and join started threads.
  struct WorkerJoinGuard {
    std::vector<std::thread>* worker_threads;
    MultiGPUValidMeanBarrier* barrier;
    bool joined = false;
    ~WorkerJoinGuard() {
      if (!joined) {
        if (barrier != nullptr) barrier->Abort();
        for (auto& th : *worker_threads) {
          if (th.joinable()) th.join();
        }
      }
    }
  } join_guard{&workers, mean_barrier.get(), false};

  for (int g = 0; g < G; ++g) {
    workers.emplace_back([&, g]() {
      Log::ResetLogLevel(saved_log_level);
      Log::ResetCallBack(saved_log_cb);
      const ScopedOmpNumThreads omp_guard(saved_omp_threads);
      try {
        const int dev = gpu_ids[static_cast<size_t>(g)];
        SetCUDADevice(dev, __FILE__, __LINE__);
        std::unique_ptr<Dataset> owned_ds;
        const Dataset* shard_ds = train_data;
        const bool can_reuse_parent = (dev == parent_dev && dev_use_count[static_cast<size_t>(g)] == 1);
        if (!can_reuse_parent) {
          owned_ds.reset(new Dataset(num_data));
          owned_ds->ReSize(num_data);
          owned_ds->CopyFeatureMapperFrom(train_data);
          owned_ds->CopySubrowToDevice(train_data, all_rows.data(), num_data, true, dev);
          shard_ds = owned_ds.get();
        }
        std::vector<EnsembleMemberSpec> shard_specs;
        shard_specs.reserve(shards[static_cast<size_t>(g)].size());
        for (const int orig_k : shards[static_cast<size_t>(g)]) {
          shard_specs.push_back(members[static_cast<size_t>(orig_k)]);
        }
        const std::string shard_params = RewriteBaseParamsForSingleGPU(base_params, dev);
        const bool is_shared_gpu = (dev_use_count[static_cast<size_t>(g)] > 1);
        const EnsembleTrainerInputs inputs{shard_ds, shard_params, fold_ids, base_row_mult, base_exempt_fold,
                                           /*is_multigpu_shard=*/true,
                                           /*force_constant_hessian=*/global_is_const_hess ? 1 : 0, is_shared_gpu};
        shard_results[static_cast<size_t>(g)] = TrainRetryingSplitless(
            inputs, shard_specs, eff_shared_feature_sampling, num_iterations, early_stopping_rounds, es_mode,
            return_oof, oof_raw_score, valid_metric_kind, eff_oof_groups, need_valid_metrics, time_limit_sec,
            mean_barrier.get(), use_mean_barrier ? global_max_iters : 0,
            &shards[static_cast<size_t>(g)], has_deadline, shared_deadline);
      } catch (const MultiGPUValidMeanBarrierAborted&) {
        std::lock_guard<std::mutex> lock(err_mutex);
        if (!first_any_error) {
          first_any_error = std::current_exception();
        }
      } catch (...) {
        {
          std::lock_guard<std::mutex> lock(err_mutex);
          if (!first_origin_error) {
            first_origin_error = std::current_exception();
          }
          if (!first_any_error) {
            first_any_error = first_origin_error;
          }
        }
        if (mean_barrier != nullptr) {
          mean_barrier->Abort();
        }
      }
    });
  }
  for (auto& th : workers) {
    th.join();
  }
  join_guard.joined = true;

  if (first_origin_error) {
    std::rethrow_exception(first_origin_error);
  }
  if (first_any_error) {
    std::rethrow_exception(first_any_error);
  }

  // Reassemble all outputs in exact [0..K-1] member order.
  EnsembleTrainResult merged;
  merged.models.resize(static_cast<size_t>(K));
  merged.best_iterations.assign(static_cast<size_t>(K), 0);
  merged.member_train_priors.assign(static_cast<size_t>(K), 0.0);
  merged.member_has_split.assign(static_cast<size_t>(K), false);
  merged.global_best_iteration = use_mean_barrier ? mean_barrier->best_iter() : shard_results[0].global_best_iteration;

  int max_completed_iters = 0;
  int total_slots = 0;
  int max_shard_waves = 0;
  int64_t total_trees = 0;
  int64_t total_idle = 0;
  double max_vram_mb = 0.0;
  double max_slot_init_ms = 0.0;
  bool any_timeout = false;
  std::vector<std::pair<int, int>> member_loc(static_cast<size_t>(K), {-1, -1});
  for (int g = 0; g < G; ++g) {
    const auto& sr = shard_results[static_cast<size_t>(g)];
    max_completed_iters = std::max(max_completed_iters, sr.stats.completed_iterations);
    total_slots += sr.stats.slots_allocated;
    max_shard_waves = std::max(max_shard_waves, sr.stats.num_waves_initial);
    total_trees += sr.stats.total_trees_trained;
    total_idle += sr.stats.idle_member_steps;
    max_vram_mb = std::max(max_vram_mb, sr.stats.peak_vram_mb);
    max_slot_init_ms = std::max(max_slot_init_ms, sr.stats.slot_init_ms);
    any_timeout = any_timeout || sr.stats.time_limit_reached;
    const auto& orig_list = shards[static_cast<size_t>(g)];
    for (int j = 0; j < static_cast<int>(orig_list.size()); ++j) {
      member_loc[static_cast<size_t>(orig_list[static_cast<size_t>(j)])] = {g, j};
    }
  }

  // Preserve single-GPU contract: allocate valid_metrics (zeros) and oof_predictions (NaNs)
  // whenever fold_ids != nullptr, even if all members have fold_id == -1.
  if (need_valid_metrics && has_fold_masks && max_completed_iters > 0) {
    merged.valid_metrics.assign(static_cast<size_t>(max_completed_iters) * static_cast<size_t>(K), 0.0);
  }
  const size_t group_elems = static_cast<size_t>(num_data) * static_cast<size_t>(num_class);
  const bool assemble_oof = return_oof && has_fold_masks;
  if (assemble_oof) {
    merged.oof_predictions.assign(static_cast<size_t>(eff_oof_groups) * group_elems,
                                  std::numeric_limits<double>::quiet_NaN());
  }

  // First pass: move models, best_iterations, priors, and valid_metrics in original member order.
  // Also resolve final (oof_group, fold_id) owner in ascending member order so duplicate folds
  // match single-GPU semantics (last trained member owns the fold's OOF rows) in O(N * groups).
  std::vector<std::array<int, 256>> fold_owner(static_cast<size_t>(eff_oof_groups));
  for (auto& arr : fold_owner) arr.fill(-1);

  for (int orig_k = 0; orig_k < K; ++orig_k) {
    const int g = member_loc[static_cast<size_t>(orig_k)].first;
    const int j = member_loc[static_cast<size_t>(orig_k)].second;
    auto& sr = shard_results[static_cast<size_t>(g)];
    const int shard_k = static_cast<int>(shards[static_cast<size_t>(g)].size());
    const int shard_iters = sr.stats.completed_iterations;

    merged.models[static_cast<size_t>(orig_k)] = std::move(sr.models[static_cast<size_t>(j)]);
    merged.best_iterations[static_cast<size_t>(orig_k)] = sr.best_iterations[static_cast<size_t>(j)];
    merged.member_train_priors[static_cast<size_t>(orig_k)] = sr.member_train_priors[static_cast<size_t>(j)];
    merged.member_has_split[static_cast<size_t>(orig_k)] = sr.member_has_split[static_cast<size_t>(j)];

    if (!merged.valid_metrics.empty() && !sr.valid_metrics.empty() && shard_iters > 0) {
      double last_val = 0.0;
      for (int it = 0; it < shard_iters; ++it) {
        last_val = sr.valid_metrics[static_cast<size_t>(it) * static_cast<size_t>(shard_k) + static_cast<size_t>(j)];
        merged.valid_metrics[static_cast<size_t>(it) * static_cast<size_t>(K) + static_cast<size_t>(orig_k)] =
            last_val;
      }
      for (int it = shard_iters; it < max_completed_iters; ++it) {
        merged.valid_metrics[static_cast<size_t>(it) * static_cast<size_t>(K) + static_cast<size_t>(orig_k)] =
            last_val;
      }
    }

    if (assemble_oof && !sr.oof_predictions.empty() &&
        merged.models[static_cast<size_t>(orig_k)] != nullptr &&
        merged.models[static_cast<size_t>(orig_k)]->NumberOfTotalModel() > 0) {
      const int fid = members[static_cast<size_t>(orig_k)].fold_id;
      const int grp = members[static_cast<size_t>(orig_k)].oof_group;
      if (fid >= 0 && fid < 256 && grp >= 0 && grp < eff_oof_groups) {
        fold_owner[static_cast<size_t>(grp)][static_cast<size_t>(fid)] = orig_k;
      }
    }
  }

  if (assemble_oof) {
    for (int grp = 0; grp < eff_oof_groups; ++grp) {
      const size_t grp_off = static_cast<size_t>(grp) * group_elems;
      const auto& owners = fold_owner[static_cast<size_t>(grp)];
      for (data_size_t row = 0; row < num_data; ++row) {
        const int owner_k = owners[fold_ids[row]];
        if (owner_k < 0) continue;
        const int g = member_loc[static_cast<size_t>(owner_k)].first;
        const auto& sr = shard_results[static_cast<size_t>(g)];
        if (sr.oof_predictions.empty()) continue;
        if (num_class == 1) {
          merged.oof_predictions[grp_off + static_cast<size_t>(row)] =
              sr.oof_predictions[grp_off + static_cast<size_t>(row)];
        } else {
          const size_t row_off = grp_off + static_cast<size_t>(row) * static_cast<size_t>(num_class);
          for (int c = 0; c < num_class; ++c) {
            merged.oof_predictions[row_off + static_cast<size_t>(c)] =
                sr.oof_predictions[row_off + static_cast<size_t>(c)];
          }
        }
      }
    }
  }

  const auto t_wall_end = std::chrono::steady_clock::now();
  merged.stats.num_members = K;
  merged.stats.slots_allocated = total_slots;
  merged.stats.num_waves_initial = max_shard_waves;
  merged.stats.completed_iterations = max_completed_iters;
  merged.stats.total_trees_trained = total_trees;
  merged.stats.idle_member_steps = total_idle;
  merged.stats.shared_feature_sampling = eff_shared_feature_sampling;
  merged.stats.peak_vram_mb = max_vram_mb;
  merged.stats.slot_init_ms = max_slot_init_ms;
  merged.stats.train_ms = std::chrono::duration<double, std::milli>(t_wall_end - t_wall_start).count();
  merged.stats.time_limit_reached = any_timeout;
  for (const EnsembleTrainResult& sr : shard_results) {
    merged.splitless_warned += sr.splitless_warned;
  }
  WarnSplitlessMembers(merged);
  return merged;
}

}  // namespace Falcata

#endif  // USE_CUDA
