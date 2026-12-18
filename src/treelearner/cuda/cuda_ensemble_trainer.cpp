/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_ensemble_trainer.hpp"

#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Falcata/cuda/cuda_row_mult.hpp>
#include <Falcata/cuda/cuda_tree.hpp>

#include "../../boosting/ensemble_imbalance.hpp"
#include "../../objective/binary_objective.hpp"

namespace Falcata {

namespace {

bool IsRegressionL2Objective(const std::string& obj) {
  return obj == "regression" || obj == "regression_l2" || obj == "l2" ||
         obj == "mean_squared_error" || obj == "mse" ||
         obj == "l2_root" || obj == "root_mean_squared_error" || obj == "rmse";
}

bool IsBinaryObjective(const std::string& obj) {
  return obj == "binary" || obj == "binary_logloss";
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

bool IsLikelyCUDAMemoryExhaustion(const std::exception& ex) {
  if (dynamic_cast<const std::bad_alloc*>(&ex) != nullptr) {
    return true;
  }
  const std::string msg(ex.what());
  return msg.find("out of memory") != std::string::npos ||
         msg.find("Out of memory") != std::string::npos ||
         msg.find("cudaErrorMemoryAllocation") != std::string::npos;
}

}  // namespace

CUDAEnsembleTrainer::CUDAEnsembleTrainer(const Dataset* train_data, const std::string& base_params,
                                         const std::vector<EnsembleMemberSpec>& members,
                                         const uint8_t* fold_ids,
                                         const uint8_t* base_row_mult,
                                         const bool shared_feature_sampling,
                                         const uint8_t* base_exempt_fold)
    : train_data_(train_data),
      base_params_(base_params),
      shared_feature_sampling_(shared_feature_sampling),
      has_fold_masks_(fold_ids != nullptr),
      has_base_row_mult_(base_row_mult != nullptr),
      has_base_exempt_fold_(base_row_mult != nullptr && fold_ids != nullptr && base_exempt_fold != nullptr) {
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
  if (!base_config_.forcedsplits_filename.empty()) {
    Log::Fatal("CUDAEnsembleTrainer does not support forcedsplits_filename.");
  }
  if (train_data_->metadata().init_score() != nullptr) {
    Log::Fatal("CUDAEnsembleTrainer does not support Dataset init_score.");
  }

  gpu_device_id_ = base_config_.gpu_device_id >= 0 ? base_config_.gpu_device_id : 0;
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);

  if (IsRegressionL2Objective(base_config_.objective)) {
    obj_kind_ = ObjKind::kRegressionL2;
  } else if (IsBinaryObjective(base_config_.objective)) {
    obj_kind_ = ObjKind::kBinary;
  } else {
    Log::Fatal("CUDAEnsembleTrainer currently supports regression (L2), binary, and focal objectives; got '%s'.",
               base_config_.objective.c_str());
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
    if (!members[k].param_overrides.empty()) {
      auto ov = Config::Str2Map(members[k].param_overrides.c_str());
      for (const auto& kv : ov) {
        m_map[kv.first] = kv.second;
      }
    }
    ms.spec = members[k];
    ms.config.Set(m_map);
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
      ms.dart_cache.reset(new CUDADartLeafCache());
      const size_t member_budget =
          std::min<size_t>(256ULL << 20, (512ULL << 20) / std::max<size_t>(1, members_.size()));
      ms.dart_cache->Init(num_data_, member_budget);
    }
    if (ms.config.linear_tree || ms.config.bagging_by_query || ms.config.num_gpu > 1 ||
        ms.config.data_sample_strategy != "bagging" || ms.config.reg_sqrt ||
        !ms.config.forcedsplits_filename.empty() ||
        std::fabs(ms.config.pos_bagging_fraction - 1.0) > kEpsilon ||
        std::fabs(ms.config.neg_bagging_fraction - 1.0) > kEpsilon) {
      Log::Fatal("CUDAEnsembleTrainer: member %zu sets an unsupported override "
                 "(linear_tree/bagging_by_query/num_gpu>1/goss/reg_sqrt/pos_or_neg_bagging_fraction/forcedsplits).",
                 k);
    }
    if (obj_kind_ == ObjKind::kBinary) {
      if (!(ms.config.sigmoid > 0.0)) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu sigmoid %g must be > 0.", k, ms.config.sigmoid);
      }
      if (ms.config.focal_gamma < 0.0) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu focal_gamma %g must be >= 0.", k, ms.config.focal_gamma);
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
        if (obj_kind_ != ObjKind::kBinary) {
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
          members[k].valid_metric_kind > static_cast<int>(EnsembleValidMetricKind::kBinaryFocalCalibrated)) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu invalid valid_metric_kind %d.", k, members[k].valid_metric_kind);
      }
      const bool vmk_is_reg = (members[k].valid_metric_kind <= static_cast<int>(EnsembleValidMetricKind::kRMSE));
      if (vmk_is_reg != (obj_kind_ == ObjKind::kRegressionL2)) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu valid_metric_kind %d incompatible with ensemble objective.",
                   k, members[k].valid_metric_kind);
      }
    }
    GBDT::CheckTreesPerGradient(ms.config);
    ms.learning_rate = ms.is_rf ? 1.0 : BatchedShrinkage(ms.config.learning_rate, ms.config.trees_per_gradient);
    members_.push_back(std::move(m_ptr));
  }

  InitMembers(fold_ids, base_row_mult, base_exempt_fold);

  bool any_mult_gt1 = false;
  for (const auto& m : members_) {
    if (m->has_mult_gt1) {
      any_mult_gt1 = true;
      break;
    }
  }
  is_constant_hessian_ = (obj_kind_ == ObjKind::kRegressionL2) && !has_dataset_weights_ && !any_mult_gt1;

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
  CUDASUCCESS_OR_FATAL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_bag_meta_),
                                     sizeof(data_size_t) * 2 * static_cast<size_t>(kMaxConcurrentSlots),
                                     cudaHostAllocMapped));
  CUDASUCCESS_OR_FATAL(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped_bag_meta_dev_),
                                                pinned_bag_meta_, 0));
  cuda_metric_buf_.Resize(members_.size());
  CUDASUCCESS_OR_FATAL(cudaHostAlloc(reinterpret_cast<void**>(&pinned_metric_sums_),
                                     sizeof(double) * members_.size(), cudaHostAllocDefault));
}

CUDAEnsembleTrainer::~CUDAEnsembleTrainer() {
  // Never throw from a destructor: stack unwinding after an earlier CUDA error must not terminate.
  (void)cudaSetDevice(gpu_device_id_);
  (void)cudaDeviceSynchronize();
  for (auto& staging : slot_score_staging_) {
    staging.Release();
  }
  for (CUDASingleGPUTreeLearner* slot : slots_) {
    if (slot != nullptr) {
      slot->DisableMulticlassStream();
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
  if (pinned_bag_meta_ != nullptr) {
    (void)cudaFreeHost(pinned_bag_meta_);
  }
  if (pinned_metric_sums_ != nullptr) {
    (void)cudaFreeHost(pinned_metric_sums_);
  }
}

void CUDAEnsembleTrainer::FinalizeMemberStatsAndInitScore(MemberState* m,
                                                          const EnsembleMemberInitStats& st) const {
  m->has_mult_gt1 = (st.has_gt1 != 0u);

  if (obj_kind_ == ObjKind::kBinary) {
    const data_size_t cnt_pos = static_cast<data_size_t>(st.cnt_pos);
    const data_size_t cnt_neg = static_cast<data_size_t>(st.cnt_neg);
    m->need_train = (cnt_pos > 0 && cnt_neg > 0);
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
    m->val_score_offset = ComputePriorOddsOffset(true_prior, eff_prior, static_cast<double>(m->config.sigmoid));

    if (!m->config.boost_from_average) {
      m->init_score = 0.0;
    } else if (m->config.focal_gamma > 0.0 || m->config.focal_alpha >= 0.0) {
      m->init_score = BinaryLogloss::SolveFocalInitScore(
          pavg, 1.0 - pavg, m->label_w_pos, m->label_w_neg,
          static_cast<double>(m->config.sigmoid), static_cast<double>(m->config.focal_gamma));
    } else {
      m->init_score = std::log(pavg / (1.0 - pavg)) / static_cast<double>(m->config.sigmoid);
    }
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

void CUDAEnsembleTrainer::InitMembers(const uint8_t* fold_ids,
                                      const uint8_t* base_row_mult,
                                      const uint8_t* base_exempt_fold) {
  // 1. Build deduplicated held-out fold validation index lists & weight sums ONCE per unique fold_id.
  host_fold_valid_rows_.clear();
  cuda_fold_valid_indices_.clear();
  fold_valid_wsums_.clear();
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

  // 2. Per-fold binary class counts in ONE OpenMP O(N) pass (both unmasked and base_row_mult-masked,
  //    respecting CV-clean base_exempt_fold). Used for RUS/ROS/DynamicRUS rates and calibrated ES offsets.
  bool need_class_counts = false;
  if (obj_kind_ == ObjKind::kBinary) {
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

  // Reusable device scratch for static row_mult compaction and batched GPU member-stats reduction.
  CUDAVector<data_size_t> init_scratch;
  CUDAVector<data_size_t> init_block_buf;
  CUDAVector<EnsembleMemberInitStats> d_init_stats;
  d_init_stats.Resize(members_.size());
  const label_t* d_weights_ptr = has_dataset_weights_ ? cuda_weights_.RawDataReadOnly() : nullptr;

  for (size_t k = 0; k < members_.size(); ++k) {
    MemberState& m = *members_[k];
    m.col_sampler.reset(new ColSampler(&m.config));
    m.col_sampler->SetTrainingData(train_data_);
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
      m.unresampled_train_prior = class_counts->UnresampledTrainingPrior(IsCVMember(m) ? m.spec.fold_id : -1);
    }

    m.d_row_mult.Resize(static_cast<size_t>(num_data_));
    switch (m.spec.row_policy) {
      case RowMultPolicy::kAll:
        CUDAGenerateRowMultAll(m.d_row_mult.RawData(), num_data_, nullptr);
        break;
      case RowMultPolicy::kSubsample:
        CUDAGenerateRowMultSubsample(m.d_row_mult.RawData(), num_data_,
                                     static_cast<float>(m.spec.row_param),
                                     m.spec.member_seed, 0u, nullptr);
        break;
      case RowMultPolicy::kBootstrap:
        CUDAGenerateRowMultBootstrap(m.d_row_mult.RawData(), num_data_,
                                     m.spec.member_seed, 0u, nullptr);
        break;
      case RowMultPolicy::kFoldMask:
        CUDAGenerateRowMultFoldMask(m.d_row_mult.RawData(), cuda_fold_ids_.RawDataReadOnly(),
                                    num_data_, static_cast<uint8_t>(m.spec.fold_id), nullptr);
        break;
      case RowMultPolicy::kBalancedRUS:
      case RowMultPolicy::kBalancedROS:
      case RowMultPolicy::kBalancedRUSDynamic: {
        const BinaryClassCounts cc = class_counts->TrainingCounts(IsCVMember(m) ? m.spec.fold_id : -1, use_base);
        if (cc.n_pos <= 0.0 || cc.n_neg <= 0.0) {
          Log::Fatal("CUDAEnsembleTrainer: member %zu BalancedRUS / BalancedROS need both binary classes in its "
                     "training rows.", k);
        }
        const double ratio = ResolveBalanceRatio(m.spec.row_param, cc);
        const double n_min = cc.minority();
        const double n_maj = cc.majority();
        if (m.spec.row_policy == RowMultPolicy::kBalancedRUSDynamic) {
          m.is_dynamic_rus = true;
          m.rus_pos_is_minority = cc.pos_is_minority();
          m.rus_p_maj = static_cast<float>(std::min(1.0, (n_min / ratio) / n_maj));
          const double exp_min = n_min;
          const double exp_maj = n_maj * static_cast<double>(m.rus_p_maj);
          const double exp_pos = m.rus_pos_is_minority ? exp_min : exp_maj;
          m.rus_expected_prior = (exp_min + exp_maj > 0.0) ? (exp_pos / (exp_min + exp_maj)) : 0.5;
          if (IsCVMember(m)) {
            CUDAGenerateRowMultFoldMask(m.d_row_mult.RawData(), cuda_fold_ids_.RawDataReadOnly(),
                                        num_data_, static_cast<uint8_t>(m.spec.fold_id), nullptr);
          } else {
            CUDAGenerateRowMultAll(m.d_row_mult.RawData(), num_data_, nullptr);
          }
        } else if (m.spec.row_policy == RowMultPolicy::kBalancedRUS) {
          const float p_maj = static_cast<float>(std::min(1.0, (n_min / ratio) / n_maj));
          CUDAGenerateRowMultBalancedRUS(m.d_row_mult.RawData(), cuda_labels_.RawDataReadOnly(), num_data_,
                                         cc.pos_is_minority(), p_maj, m.spec.member_seed, 0u, nullptr);
        } else {
          const double target_mult = std::min(255.0, std::max(1.0, (n_maj * ratio) / n_min));
          CUDAGenerateRowMultBalancedROS(m.d_row_mult.RawData(), cuda_labels_.RawDataReadOnly(), num_data_,
                                         cc.pos_is_minority(), target_mult, m.spec.row_stochastic,
                                         m.spec.member_seed, 0u, nullptr);
        }
        break;
      }
    }

    // Fused single-kernel in-place composition of held-out CV fold mask and optional base_row_mult (zero scratch!).
    const bool need_fold_compose =
        IsCVMember(m) && m.spec.row_policy != RowMultPolicy::kFoldMask &&
        m.spec.row_policy != RowMultPolicy::kBalancedRUSDynamic;
    if (need_fold_compose || use_base) {
      CUDAApplyFoldAndBaseRowMultInPlace(
          m.d_row_mult.RawData(),
          need_fold_compose ? cuda_fold_ids_.RawDataReadOnly() : nullptr,
          IsCVMember(m) ? m.spec.fold_id : -1,
          use_base ? cuda_base_row_mult_.RawDataReadOnly() : nullptr,
          (use_base && has_base_exempt_fold_) ? cuda_base_exempt_fold_.RawDataReadOnly() : nullptr,
          num_data_, nullptr);
    }
    CUDASUCCESS_OR_FATAL(cudaGetLastError());

    m.has_member_row_mult = (m.spec.row_policy != RowMultPolicy::kAll) || use_base || IsCVMember(m);
    if (m.has_member_row_mult && m.config.trees_per_gradient > 1) {
      Log::Fatal("CUDAEnsembleTrainer: member %zu: trees_per_gradient > 1 is not supported with per-row multiplicities "
                 "(folds, member row sampling or a base row_mult).", k);
    }

    if (m.has_member_row_mult) {
      m.static_indices.Resize(static_cast<size_t>(num_data_));
      m.static_train_cnt = CUDACompactRowMult(
          m.d_row_mult.RawDataReadOnly(), num_data_, &init_scratch, &init_block_buf,
          m.static_indices.RawData(), nullptr, nullptr, &m.first_active_row, nullptr);
      if (m.static_train_cnt <= 0) {
        Log::Fatal("CUDAEnsembleTrainer: member %zu has zero active training rows after row_mult composition.", k);
      }
      EnsembleLaunchMemberRowMultStats(
          cuda_labels_.RawDataReadOnly(), d_weights_ptr, m.d_row_mult.RawDataReadOnly(),
          num_data_, obj_kind_ == ObjKind::kBinary, d_init_stats.RawData() + k, nullptr);
    } else {
      m.static_train_cnt = num_data_;
      m.first_active_row = 0;
      EnsembleLaunchMemberRowMultStats(
          cuda_labels_.RawDataReadOnly(), d_weights_ptr, nullptr,
          num_data_, obj_kind_ == ObjKind::kBinary, d_init_stats.RawData() + k, nullptr);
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

  // ONE single small D2H readback of all K member init stats (replaces K full-N D2H copies of d_row_mult).
  std::vector<EnsembleMemberInitStats> h_init_stats(members_.size());
  CopyFromCUDADeviceToHost<EnsembleMemberInitStats>(
      h_init_stats.data(), d_init_stats.RawDataReadOnly(), members_.size(), __FILE__, __LINE__);

  for (size_t k = 0; k < members_.size(); ++k) {
    MemberState& m = *members_[k];
    FinalizeMemberStatsAndInitScore(&m, h_init_stats[k]);
    m.cuda_scores.Resize(static_cast<size_t>(num_data_));
    EnsembleLaunchFillDouble(m.cuda_scores.RawData(), m.init_score, num_data_, nullptr);
  }
  SynchronizeCUDAStream(nullptr, __FILE__, __LINE__);
}

size_t CUDAEnsembleTrainer::Reserve(const size_t total) const {
  return std::max({size_t{1} << 30, total / 8, 2 * slot_tree_bytes_});
}

int CUDAEnsembleTrainer::EnsureSlots(const int wanted) {
  const int capped = std::min(wanted, kMaxConcurrentSlots);
  SetCUDADevice(gpu_device_id_, __FILE__, __LINE__);

  // Always create slot 0 first (owns shared CUDARowData, uses private CUDAColumnData view so
  // train_data_->cuda_column_data() stays 100% immutable for concurrent per-stream OOB/OOF scoring).
  if (slots_.empty()) {
    std::unique_ptr<TreeLearner> created(
        TreeLearner::CreateTreeLearner(members_[0]->config.tree_learner, members_[0]->config.device_type,
                                       &members_[0]->config, /*boosting_on_gpu=*/true));
    CUDASingleGPUTreeLearner* slot0 = dynamic_cast<CUDASingleGPUTreeLearner*>(created.get());
    CHECK_NOTNULL(slot0);
    slot0->EnableEnsembleSlot(/*private_column_view=*/true, /*source=*/nullptr);
    slot0->Init(train_data_, is_constant_hessian_);
    slot0->PresizeLevelBuffers();
    slot0->EnableMulticlassStream();
    slot0->DisableCountHistCache();
    if (!members_[0]->spec.allowed_features.empty()) {
      slot0->SetAllowedFeatures(members_[0]->spec.allowed_features);
    }

    slots_.push_back(slot0);
    owned_slots_.push_back(std::move(created));
    slot_config_owner_.push_back(0);
    slot_trained_.push_back(false);

    slot_grads_.emplace_back();
    slot_grads_.back().Resize(static_cast<size_t>(num_data_));
    slot_hess_.emplace_back();
    slot_hess_.back().Resize(static_cast<size_t>(num_data_));
    if (is_constant_hessian_) {
      std::vector<score_t> ones(static_cast<size_t>(num_data_), 1.0f);
      CopyFromHostToCUDADevice<score_t>(slot_hess_.back().RawData(), ones.data(), ones.size(), __FILE__, __LINE__);
    }
    slot_bag_scratch_.emplace_back();
    slot_bag_block_buf_.emplace_back();
    slot_score_staging_.emplace_back();
    slot_rf_leaf_buf_.emplace_back();
    slot_rf_leaf_map_buf_.emplace_back();

    cudaEvent_t ev_bag = nullptr, ev_metric = nullptr;
    CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev_bag, cudaEventDisableTiming));
    CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev_metric, cudaEventDisableTiming));
    slot_bag_done_events_.push_back(ev_bag);
    slot_metric_done_events_.push_back(ev_metric);
  }

  const size_t est_slot_bytes = slots_[0]->EstimateMulticlassSlotBytes();
  while (static_cast<int>(slots_.size()) < capped && !memory_bound_) {
    size_t free_before = 0, total = 0;
    CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_before, &total));
    const size_t reserve = Reserve(total);
    const size_t init_est = slot_init_bytes_ > 0 ? slot_init_bytes_ : est_slot_bytes;
    const size_t tree_bytes = slot_tree_bytes_ > 0 ? slot_tree_bytes_ : init_est / 2;
    size_t pending = 0;
    for (const bool trained : slot_trained_) {
      pending += trained ? 0 : tree_bytes;
    }
    const size_t extra_gh = static_cast<size_t>(num_data_) * 2 * sizeof(score_t);
    if (free_before < reserve + pending + init_est + tree_bytes + extra_gh) {
      memory_bound_ = true;
      break;
    }
    const int s_idx = static_cast<int>(slots_.size());
    const int owner = std::min(s_idx, static_cast<int>(members_.size()) - 1);
    try {
      // Transactional allocation: construct every per-slot resource before committing to member vectors
      // so any OOM rolls back cleanly without leaving parallel vectors out of sync.
      std::unique_ptr<TreeLearner> created(
          TreeLearner::CreateTreeLearner(members_[owner]->config.tree_learner, members_[owner]->config.device_type,
                                         &members_[owner]->config, /*boosting_on_gpu=*/true));
      CUDASingleGPUTreeLearner* slot = dynamic_cast<CUDASingleGPUTreeLearner*>(created.get());
      CHECK_NOTNULL(slot);
      slot->EnableEnsembleSlot(/*private_column_view=*/true, slots_[0]);
      slot->Init(train_data_, is_constant_hessian_);
      slot->PresizeLevelBuffers();
      slot->EnableMulticlassStream();
      slot->DisableCountHistCache();
      if (!members_[owner]->spec.allowed_features.empty()) {
        slot->SetAllowedFeatures(members_[owner]->spec.allowed_features);
      }

      CUDAVector<score_t> grads;
      grads.Resize(static_cast<size_t>(num_data_));
      CUDAVector<score_t> hess;
      hess.Resize(static_cast<size_t>(num_data_));
      if (is_constant_hessian_) {
        CopyFromCUDADeviceToCUDADevice<score_t>(hess.RawData(), slot_hess_[0].RawData(),
                                                static_cast<size_t>(num_data_), __FILE__, __LINE__);
      }

      CUDAEventGuard ev_bag;
      CUDAEventGuard ev_metric;
      CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev_bag.ev, cudaEventDisableTiming));
      CUDASUCCESS_OR_FATAL(cudaEventCreateWithFlags(&ev_metric.ev, cudaEventDisableTiming));

      size_t free_after = 0;
      CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_after, &total));
      const size_t init_bytes = free_before > free_after ? free_before - free_after : size_t{0};
      slot_init_bytes_ = std::max(slot_init_bytes_, init_bytes);

      // All GPU allocations succeeded; commit atomically (Swap transfers CUDAVector ownership without shallow copy).
      slots_.push_back(slot);
      owned_slots_.push_back(std::move(created));
      slot_config_owner_.push_back(owner);
      slot_trained_.push_back(false);
      slot_grads_.emplace_back();
      slot_grads_.back().Swap(&grads);
      slot_hess_.emplace_back();
      slot_hess_.back().Swap(&hess);
      slot_bag_scratch_.emplace_back();
      slot_bag_block_buf_.emplace_back();
      slot_score_staging_.emplace_back();
      slot_rf_leaf_buf_.emplace_back();
      slot_rf_leaf_map_buf_.emplace_back();
      slot_bag_done_events_.push_back(ev_bag.release());
      slot_metric_done_events_.push_back(ev_metric.release());
    } catch (const std::exception& ex) {
      const cudaError_t last_err = cudaGetLastError();
      if (last_err == cudaErrorMemoryAllocation || IsLikelyCUDAMemoryExhaustion(ex)) {
        memory_bound_ = true;
        break;
      }
      throw;
    }
  }
  return static_cast<int>(slots_.size());
}

void CUDAEnsembleTrainer::StartDynamicBagOnStreamAsync(MemberState* m, const int iter, const int slot_idx,
                                                       cudaStream_t stream) {
  if (m->is_dynamic_rus) {
    const double bf = (m->config.bagging_freq > 0 && m->config.bagging_fraction < 1.0 - kEpsilon)
                          ? m->config.bagging_fraction
                          : 1.0;
    const int seed = (m->spec.member_seed != 0u) ? static_cast<int>(m->spec.member_seed) : m->config.bagging_seed;
    CUDACompactRowMultWithDynamicRUSAsync(
        m->d_row_mult.RawDataReadOnly(), cuda_labels_.RawDataReadOnly(), num_data_,
        m->rus_pos_is_minority, m->rus_p_maj, bf, iter, seed, m->d_eff_row_mult.RawData(),
        &slot_bag_scratch_[slot_idx], &slot_bag_block_buf_[slot_idx],
        m->dyn_bag_indices.RawData(),
        pinned_bag_meta_ + 2 * slot_idx, mapped_bag_meta_dev_ + 2 * slot_idx,
        stream);
    return;
  }
  CUDACompactRowMultWithBaggingAsync(
      m->d_row_mult.RawDataReadOnly(), num_data_, m->config.bagging_fraction, iter,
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
                                               const bool need_valid_metrics) {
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
  const bool may_need_lockstep = (K > kMaxConcurrentSlots) && use_mean_es;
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
  // Dynamic work-stealing saturates all min(K, kMaxConcurrentSlots) slots for heterogeneous runs
  // (per-fold ES or mixed depths/iterations), while homogeneous fixed-round runs use balanced
  // waves (e.g. K=20 -> 2 full waves of 10) to avoid unnecessary slot VRAM/init overhead.
  const int min_waves = (K + kMaxConcurrentSlots - 1) / kMaxConcurrentSlots;
  const int wanted_slots = (!may_need_lockstep && heterogeneous_duration)
                               ? std::min(K, kMaxConcurrentSlots)
                               : ((K + min_waves - 1) / min_waves);
  const int S = EnsureSlots(wanted_slots);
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
        m.best_oof_scores.Resize(static_cast<size_t>(m.valid_cnt));
      }
    }
  }

  int max_global_iters = num_iterations;
  for (int k = 0; k < K; ++k) {
    members_[k]->max_iters =
        (members_[k]->spec.max_iterations > 0) ? members_[k]->spec.max_iterations : num_iterations;
    max_global_iters = std::max(max_global_iters, members_[k]->max_iters);
    members_[k]->trees.reserve(static_cast<size_t>(members_[k]->max_iters));
  }

  // Track peak VRAM during training.
  size_t free_now = 0, total_vram = 0;
  CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&free_now, &total_vram));
  size_t min_free_vram = free_now;

  // Defer per-iteration valid-loss D2H & host sync when no member needs early stopping,
  // or skip valid-loss kernels completely for non-ES members when caller did not request valid_metrics.
  const bool defer_valid_loss_d2h = has_fold_masks_ && (!any_member_es || es_mode == EnsembleEarlyStoppingMode::kNone);
  if (defer_valid_loss_d2h && need_valid_metrics) {
    const size_t hist_elems = static_cast<size_t>(max_global_iters) * static_cast<size_t>(K);
    cuda_valid_loss_history_.Resize(hist_elems);
    SetCUDAMemory<double>(cuda_valid_loss_history_.RawData(), 0, hist_elems, __FILE__, __LINE__);
  }

  // Mean-across-folds early stopping state.
  double global_best_metric = 1e300;
  int global_best_iter = 0;
  int global_no_improve = 0;

  const auto snapshot_member_oof = [&](MemberState& m, cudaStream_t stream) {
    if (track_best_oof && IsCVMember(m) && m.valid_cnt > 0 && m.best_oof_scores.Size() >= static_cast<size_t>(m.valid_cnt)) {
      EnsembleLaunchGatherDouble(m.cuda_scores.RawDataReadOnly(), m.valid_indices_ptr,
                                 m.valid_cnt, m.best_oof_scores.RawData(), stream);
      m.best_oof_snapshotted = true;
    }
    if (m.is_dart) {
      m.best_dart_cum_scale = m.dart_cum_scale;
    }
  };

  // Helper: execute one iteration (each member's own trained_iters) for a batch of active (slot_idx, member_idx) pairs.
  // slot_map[i] is the slot index w in [0, S) bound to active_members[i].
  const auto run_batch_step = [&](const std::vector<int>& active_members,
                                  const std::vector<int>& slot_map,
                                  const std::vector<std::vector<int>>& per_member_samples,
                                  std::vector<bool>* slot_has_metric_event) {
    const int wave_len = static_cast<int>(active_members.size());
    std::vector<bool> skip_train(static_cast<size_t>(wave_len), false);
    std::vector<bool> need_dyn_bag_vec(static_cast<size_t>(wave_len), false);

    for (int i = 0; i < wave_len; ++i) {
      const int k = active_members[i];
      const int w = slot_map[i];
      MemberState& m = *members_[k];
      if (!m.need_train) {
        skip_train[static_cast<size_t>(i)] = true;
        continue;
      }
      // Pre-ensure chunked leaf-value arena capacity & bagging scratch before launching streams
      // so StartTrainAsync / FinalizeTrainAsync perform zero cudaMalloc calls during the wave.
      const size_t max_leaves_sz = static_cast<size_t>(std::max(1, m.config.num_leaves));
      slots_[w]->EnsureLeafArenaCapacity(max_leaves_sz);
      if (m.is_rf && m.config.rf_breiman_leaves && obj_kind_ == ObjKind::kBinary &&
          m.config.focal_gamma <= 0.0 && m.config.focal_alpha < 0.0) {
        const size_t need_rf_buf = std::max<size_t>(3, 2 * max_leaves_sz);
        if (slot_rf_leaf_buf_[w].Size() < need_rf_buf) {
          slot_rf_leaf_buf_[w].Resize(need_rf_buf);
        }
        if (m.config.post_prune_gamma > 0.0 && slot_rf_leaf_map_buf_[w].Size() < static_cast<size_t>(num_data_)) {
          slot_rf_leaf_map_buf_[w].Resize(static_cast<size_t>(num_data_));
        }
      }
      const bool need_dyn_bag =
          m.is_dynamic_rus || (m.config.bagging_fraction < 1.0 - kEpsilon && m.config.bagging_freq > 0);
      need_dyn_bag_vec[static_cast<size_t>(i)] = need_dyn_bag;
      const int m_it = m.trained_iters;
      const int eff_bag_freq = (m.config.bagging_freq > 0) ? m.config.bagging_freq : 1;
      if (need_dyn_bag && (m_it % eff_bag_freq == 0 || !m.has_dyn_bag)) {
        CUDAPresizeRowMultScratch(num_data_, &slot_bag_scratch_[w], &slot_bag_block_buf_[w]);
      }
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
      if (!slot_trained_[s] || prev_k < 0 || prev_k >= static_cast<int>(members_.size())) {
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
      if (prev_m.need_train && !prev_m.finished && prev_m.trained_iters < prev_m.max_iters) {
        slots_[s]->SaveDiscretizerErrorFeedback(&prev_m.saved_ef_residuals, prev_stream);
      } else {
        prev_m.saved_ef_residuals.clear();
      }
      slot_config_owner_[s] = -1;
    }

    // 1a. Switch slot configs (if needed) and enqueue dynamic bagging kernels concurrently across
    // all wave slots BEFORE waiting on any slot's bagging metadata readback.
    std::vector<bool> launched_dyn_bag(static_cast<size_t>(wave_len), false);
    bool any_dyn_bag = false;
    for (int i = 0; i < wave_len; ++i) {
      if (skip_train[static_cast<size_t>(i)]) {
        continue;
      }
      const int k = active_members[i];
      const int w = slot_map[i];
      MemberState& m = *members_[k];
      CUDASingleGPUTreeLearner* const slot = slots_[w];
      cudaStream_t exec_stream = slot->multiclass_exec_stream();

      if (slot_config_owner_[w] != k) {
        if (slot_trained_[w]) {
          SynchronizeCUDAStream(exec_stream, __FILE__, __LINE__);
        }
        slot->RestoreDiscretizerErrorFeedback(m.saved_ef_residuals, exec_stream);
        slot->ResetConfig(&m.config);
        if (any_member_has_mask_) {
          slot->SetAllowedFeatures(m.spec.allowed_features);
        }
        slot->SetDiscretizerRandomSeed(m.config.seed);
        slot_config_owner_[w] = k;
      }

      const int m_it = m.trained_iters;
      const int eff_bag_freq = (m.config.bagging_freq > 0) ? m.config.bagging_freq : 1;
      if (need_dyn_bag_vec[static_cast<size_t>(i)] && (m_it % eff_bag_freq == 0 || !m.has_dyn_bag)) {
        StartDynamicBagOnStreamAsync(&m, m_it, w, exec_stream);
        CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_bag_done_events_[w], exec_stream));
        launched_dyn_bag[static_cast<size_t>(i)] = true;
        any_dyn_bag = true;
      }
    }

    // 1b. Launch gradient computation + StartTrainAsync on each slot's stream as soon as its
    // bagging metadata (if any) is ready.
    const auto launch_train_one = [&](const int i) {
      const int k = active_members[i];
      const int w = slot_map[i];
      MemberState& m = *members_[k];
      CUDASingleGPUTreeLearner* const slot = slots_[w];
      cudaStream_t exec_stream = slot->multiclass_exec_stream();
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
        slot->SetBaggingData(nullptr, m.dyn_bag_indices.RawDataReadOnly(), m.dyn_bag_cnt);
      } else if (m.has_member_row_mult && m.static_train_cnt < num_data_) {
        slot->SetBaggingData(nullptr, m.static_indices.RawDataReadOnly(), m.static_train_cnt);
      } else {
        slot->SetBaggingData(nullptr, nullptr, num_data_);
      }

      // Compute member k's masked/scaled gradients directly on exec_stream.
      // When has_member_row_mult == false, pass nullptr so gradients keep all rows [0, num_data)
      // (bit-identical to standalone flc.train() even under bagging_fraction < 1.0).
      // When has_member_row_mult == true, pass effective row_mult (bit-identical to standalone
      // flc.train(..., row_mult=...) with zero held-out leakage into quantization min/max).
      const label_t* d_w = has_dataset_weights_ ? cuda_weights_.RawDataReadOnly() : nullptr;
      const uint8_t* d_rm = nullptr;
      data_size_t first_active = 0;
      if (m.has_member_row_mult) {
        d_rm = need_dyn_bag ? m.d_eff_row_mult.RawDataReadOnly() : m.d_row_mult.RawDataReadOnly();
        first_active = need_dyn_bag ? m.dyn_first_active_row : m.first_active_row;
      }

      if (m.is_dart) {
        DartDropForMember(&m, exec_stream);
      }

      // trees_per_gradient > 1: the member keeps the gradients of its batch's first iteration (its own buffers: a
      // member may change slots between iterations)
      const int batch_size = m.config.trees_per_gradient;
      if (batch_size > 1 && m.batch_grads.Size() < static_cast<size_t>(num_data_)) {
        m.batch_grads.Resize(static_cast<size_t>(num_data_));
        m.batch_hess.Resize(static_cast<size_t>(num_data_));
        if (is_constant_hessian_) {
          // the gradient kernel leaves a constant hessian alone: the slot's buffer of ones
          CopyFromCUDADeviceToCUDADevice<score_t>(m.batch_hess.RawData(), slot_hess_[w].RawData(),
                                                  static_cast<size_t>(num_data_), __FILE__, __LINE__);
        }
      }
      CUDAVector<score_t>& grads = batch_size > 1 ? m.batch_grads : slot_grads_[w];
      CUDAVector<score_t>& hess = batch_size > 1 ? m.batch_hess : slot_hess_[w];
      const double* grad_scores = m.is_rf ? nullptr : m.cuda_scores.RawDataReadOnly();
      const bool reuse_gradients = batch_size > 1 && m.gradient_batch == m.trained_iters / batch_size;
      m.gradient_batch = m.trained_iters / batch_size;
      if (reuse_gradients) {
        // nothing to compute
      } else if (obj_kind_ == ObjKind::kRegressionL2) {
        EnsembleLaunchRegressionL2Gradients(
            grad_scores, cuda_labels_.RawDataReadOnly(), d_w, d_rm,
            first_active, num_data_, grads.RawData(), hess.RawData(),
            !is_constant_hessian_, exec_stream, m.init_score);
      } else {
        EnsembleLaunchBinaryGradients(
            grad_scores, cuda_labels_.RawDataReadOnly(), d_w, d_rm,
            first_active, static_cast<double>(m.config.sigmoid), m.label_w_neg, m.label_w_pos,
            static_cast<double>(m.config.focal_gamma), num_data_,
            grads.RawData(), hess.RawData(), exec_stream, m.init_score);
      }

      // Set exact standalone per-member TreeCounters & column sample.
      CUDASingleGPUTreeLearner::TreeCounters tc;
      tc.bynode = static_cast<uint64_t>(m.trained_iters);
      tc.discretizer = m.trained_iters;
      tc.extra_trees = static_cast<uint32_t>(m.trained_iters);
      tc.honest = static_cast<uint64_t>(m.trained_iters);
      tc.sparse_oblique = static_cast<uint64_t>(m.trained_iters);
      slot->SetTreeCounters(tc);

      if (!per_member_samples[static_cast<size_t>(i)].empty()) {
        slot->SetNextTreeSample(per_member_samples[static_cast<size_t>(i)]);
      }

      const bool is_first_tree = m.trees.empty();
      slot->StartTrainAsync(grads.RawDataReadOnly(), hess.RawDataReadOnly(),
                            is_first_tree, /*retained_leaf_buf=*/nullptr, /*retained_leaf_size=*/0,
                            &states[static_cast<size_t>(i)]);
      active_step[static_cast<size_t>(i)] =
          (states[static_cast<size_t>(i)].phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kWholeDeviceTree &&
           states[static_cast<size_t>(i)].phase != CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kDoneSync &&
           states[static_cast<size_t>(i)].phase !=
               CUDASingleGPUTreeLearner::AsyncTrainState::Phase::kSelectiveReadyFinalize);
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

    // 3. Finalize finished trees, shrink, update in-bag & OOB/OOF scores, apply iter-0 bias,
    //    and enqueue held-out CV validation loss directly on each slot's own exec_stream.
    std::vector<bool> finalized(static_cast<size_t>(wave_len), false);
    int remaining = wave_len;
    const auto finalize_one = [&](const int i) {
      const int k = active_members[i];
      const int w = slot_map[i];
      MemberState& m = *members_[k];
      CUDASingleGPUTreeLearner* const slot = slots_[w];
      cudaStream_t exec_stream = slot->multiclass_exec_stream();
      const bool is_first_tree = m.trees.empty();

      std::unique_ptr<Tree> tree;
      if (!skip_train[static_cast<size_t>(i)]) {
        tree.reset(slot->FinalizeTrainAsync(&states[static_cast<size_t>(i)]));
      }

      const int prev_trees = static_cast<int>(m.trees.size());
      const bool use_breiman_rf = m.is_rf && m.config.rf_breiman_leaves && obj_kind_ == ObjKind::kBinary &&
                                  m.config.focal_gamma <= 0.0 && m.config.focal_alpha < 0.0;
      if (tree != nullptr && tree->num_leaves() > 1 && tree->is_cuda_tree()) {
        CUDATree* cuda_tree = static_cast<CUDATree*>(tree.get());
        if (m.is_rf) {
          if (use_breiman_rf) {
            // Prior-smoothed Breiman empirical log-odds directly replace the 1-step Newton RF leaves
            // (and already incorporate the class prior, so no AddBiasOnStream is needed).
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
              if (m.static_train_cnt < num_data_) {
                rf_bag_idx = m.static_indices.RawDataReadOnly();
                rf_bag_cnt = m.static_train_cnt;
              }
              rf_rm = m.d_row_mult.RawDataReadOnly();
            }
            const int* leaf_map = slot->CUDATrainingLeafMap();
            if (leaf_map == nullptr && rf_bag_cnt > 0) {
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
                slot_rf_leaf_buf_[w].RawData(), cuda_tree->cuda_leaf_value_ref(), exec_stream);
            cuda_tree->SyncLeafValuesToHostOnStream(exec_stream);
          } else if (std::fabs(m.init_score) > kEpsilon) {
            // Standard Newton RF: add init_score bias to EVERY tree BEFORE scoring.
            cuda_tree->AddBiasOnStream(m.init_score, exec_stream);
          }
          EnsembleLaunchScaleDouble(m.cuda_scores.RawData(), static_cast<double>(prev_trees), num_data_, exec_stream);
        } else {
          const double lr_use = m.is_dart ? m.dart_shrinkage_rate : m.learning_rate;
          cuda_tree->ShrinkageOnStream(lr_use, exec_stream);
        }
        // Score in-bag / active rows on exec_stream via the slot's partition leaf map.
        slot->AddPredictionToScore(cuda_tree, m.cuda_scores.RawData());

        // Score out-of-bag and/or statically excluded rows (including held-out CV rows) concurrently
        // on exec_stream (reading immutable train_data_ columns with per-slot staging). Both
        // dyn_bag_indices and static_indices are complete permutations partitioned as [active | inactive],
        // so every row in [0, num_data) is scored once.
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
        } else if (m.has_member_row_mult && m.static_train_cnt < num_data_) {
          dart_bag_idx = m.static_indices.RawDataReadOnly();
          dart_bag_cnt = m.static_train_cnt;
          const data_size_t inactive_cnt = num_data_ - m.static_train_cnt;
          cuda_tree->AddPredictionToScoreOnStream(
              train_data_, m.static_indices.RawDataReadOnly() + m.static_train_cnt,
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
          cuda_tree->AddBiasOnStream(m.init_score, exec_stream);
        }
        slot_trained_[w] = true;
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
            // Ensure ShrinkHostVectorsAndReleaseDevice's async D2D finishes before reading/writing leaf 0.
            SynchronizeCUDAStream(exec_stream, __FILE__, __LINE__);
          }
          if (m.is_rf && !use_breiman_rf && !skip_train[static_cast<size_t>(i)] && tree->num_leaves() >= 1) {
            const double leaf0 = tree->LeafOutput(0);
            if (std::isfinite(leaf0)) {
              rf_root_residual = leaf0;
            }
          }
        }
        double const_val = is_first_tree ? m.init_score : 0.0;
        if (m.is_rf) {
          if (use_breiman_rf) {
            const double wp_num = m.label_w_pos * m.train_prior;
            const double wp_den = wp_num + m.label_w_neg * (1.0 - m.train_prior);
            const double breiman_prior = (wp_den > 0.0) ? (wp_num / wp_den) : 0.5;
            if (!skip_train[static_cast<size_t>(i)]) {
              // Estimate an unsplit 1-leaf root from its in-bag observations (matching multi-leaf Breiman semantics).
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
                if (m.static_train_cnt < num_data_) {
                  rf_bag_idx = m.static_indices.RawDataReadOnly();
                  rf_bag_cnt = m.static_train_cnt;
                }
                rf_rm = m.d_row_mult.RawDataReadOnly();
              }
              const label_t* d_w = has_dataset_weights_ ? cuda_weights_.RawDataReadOnly() : nullptr;
              EnsembleLaunchBreimanBinaryRFLeaves(
                  nullptr, rf_bag_idx, rf_bag_cnt, cuda_labels_.RawDataReadOnly(), d_w, rf_rm,
                  breiman_prior, m.config.rf_leaf_smoothing, static_cast<double>(m.config.sigmoid),
                  m.label_w_neg, m.label_w_pos, 1,
                  slot_rf_leaf_buf_[w].RawData(), slot_rf_leaf_buf_[w].RawData() + 2, exec_stream);
              CUDASUCCESS_OR_FATAL(cudaMemcpyAsync(
                  &const_val, slot_rf_leaf_buf_[w].RawDataReadOnly() + 2, sizeof(double),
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
        tree->AsConstantTree(const_val, num_data_);
        if (m.is_rf) {
          EnsembleLaunchScaleDouble(m.cuda_scores.RawData(), static_cast<double>(prev_trees), num_data_, exec_stream);
          EnsembleLaunchAddScalarDouble(m.cuda_scores.RawData(), const_val, num_data_, exec_stream);
          EnsembleLaunchScaleDouble(
              m.cuda_scores.RawData(), 1.0 / static_cast<double>(prev_trees + 1), num_data_, exec_stream);
        }
        if (!skip_train[static_cast<size_t>(i)]) {
          slot_trained_[w] = true;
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
          const label_t* d_w = has_dataset_weights_ ? cuda_weights_.RawDataReadOnly() : nullptr;
          if (defer_valid_loss_d2h) {
            double* out_slot = cuda_valid_loss_history_.RawData() +
                               static_cast<size_t>(m.trained_iters) * static_cast<size_t>(K) + static_cast<size_t>(k);
            EnsembleLaunchValidLossSum(
                m.cuda_scores.RawDataReadOnly(), cuda_labels_.RawDataReadOnly(), d_w,
                m.valid_indices_ptr, m.valid_cnt,
                m.eff_valid_metric_kind, static_cast<double>(m.config.sigmoid),
                static_cast<double>(m.config.focal_gamma), static_cast<double>(m.config.focal_alpha),
                m.val_score_offset, out_slot, exec_stream, /*zero_output=*/false);
          } else {
            EnsembleLaunchValidLossSum(
                m.cuda_scores.RawDataReadOnly(), cuda_labels_.RawDataReadOnly(), d_w,
                m.valid_indices_ptr, m.valid_cnt,
                m.eff_valid_metric_kind, static_cast<double>(m.config.sigmoid),
                static_cast<double>(m.config.focal_gamma), static_cast<double>(m.config.focal_alpha),
                m.val_score_offset, cuda_metric_buf_.RawData() + k, exec_stream, /*zero_output=*/true);
            CopyFromCUDADeviceToHostAsync<double>(
                pinned_metric_sums_ + k, cuda_metric_buf_.RawDataReadOnly() + k,
                1, exec_stream, __FILE__, __LINE__);
            CUDASUCCESS_OR_FATAL(cudaEventRecord(slot_metric_done_events_[w], exec_stream));
            if (slot_has_metric_event != nullptr) {
              (*slot_has_metric_event)[static_cast<size_t>(w)] = true;
            }
          }
        }
      }
      ++m.trained_iters;
      ++result.stats.total_trees_trained;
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

    if (result.stats.total_trees_trained <= static_cast<int64_t>(2 * S)) {
      size_t f_cur = 0, t_cur = 0;
      CUDASUCCESS_OR_FATAL(cudaMemGetInfo(&f_cur, &t_cur));
      min_free_vram = std::min(min_free_vram, f_cur);
    }
  };

  // Use wave-outer scheduling whenever members do not need cross-wave mean-ES synchronization.
  // Keeping each member pinned to one slot for all its iterations avoids ResetConfig / CUDA graph
  // teardown thrashing across waves when K > S.
  const bool need_lockstep_waves = (K > S) && use_mean_es;

  int completed_iters = 0;

  if (!need_lockstep_waves) {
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

    // Dynamic slot-level work-stealing scheduler:
    // Each of the S concurrent GPU slots owns one active member at a time. As soon as a member
    // reaches max_iters or stops via kPerFold early stopping, its slot immediately pulls the next
    // queued member without waiting for slower stragglers on other slots.
    const int initial_active = std::min(K, S);
    std::vector<int> slot_member(static_cast<size_t>(S), -1);
    for (int w = 0; w < initial_active; ++w) {
      slot_member[static_cast<size_t>(w)] = w;
    }
    int next_pending = initial_active;
    const bool single_wave_mean_es = (K <= S) && use_mean_es;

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
        } else if (k >= 0) {
          // Member finished before entering step; hand off immediately if work remains.
          if (next_pending < K) {
            const int nxt = next_pending++;
            slot_member[static_cast<size_t>(w)] = nxt;
            if (!members_[nxt]->finished && members_[nxt]->trained_iters < members_[nxt]->max_iters) {
              active_members.push_back(nxt);
              slot_map.push_back(w);
            }
          } else {
            slot_member[static_cast<size_t>(w)] = -1;
            ++idle_slots_this_step;
          }
        } else {
          ++idle_slots_this_step;
        }
      }
      if (active_members.empty()) {
        break;
      }
      result.stats.idle_member_steps += idle_slots_this_step;

      const int num_active = static_cast<int>(active_members.size());
      std::vector<std::vector<int>> per_member_samples(static_cast<size_t>(num_active));
      for (int i = 0; i < num_active; ++i) {
        MemberState& m = *members_[active_members[i]];
        if (use_shared_col) {
          per_member_samples[static_cast<size_t>(i)] = shared_samples_all[static_cast<size_t>(m.trained_iters)];
        } else if (!shared_feature_sampling_ && m.col_sampler->need_reset_bytree()) {
          m.col_sampler->ResetByTree();
          per_member_samples[static_cast<size_t>(i)] = m.col_sampler->used_feature_indices();
        }
      }

      std::vector<bool> slot_has_metric_event(static_cast<size_t>(S), false);
      run_batch_step(active_members, slot_map, per_member_samples,
                     (has_fold_masks_ && !defer_valid_loss_d2h) ? &slot_has_metric_event : nullptr);

      if (defer_valid_loss_d2h) {
        for (const int k : active_members) {
          const int m_iter = members_[k]->trained_iters;
          member_last_eval_iter[static_cast<size_t>(k)] = m_iter;
          completed_iters = std::max(completed_iters, m_iter);
        }
      } else if (has_fold_masks_) {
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
          const int m_iter = m.trained_iters;  // 1-based after run_batch_step incremented trained_iters
          step_iter_for_mean_es = m_iter;
          double metric_val = 0.0;
          if (fold_valid_wsum[k] > 0.0) {
            if (slot_has_metric_event[static_cast<size_t>(w)]) {
              const double mean_loss = pinned_metric_sums_[k] / fold_valid_wsum[k];
              metric_val = (m.eff_valid_metric_kind == EnsembleValidMetricKind::kRMSE)
                               ? std::sqrt(std::max(0.0, mean_loss))
                               : mean_loss;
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

          if (use_per_fold_es && m.eff_es_rounds > 0 && !m.finished &&
              slot_has_metric_event[static_cast<size_t>(w)]) {
            if (metric_val < m.best_metric) {
              m.best_metric = metric_val;
              m.best_iter = m_iter;
              m.no_improve = 0;
              snapshot_member_oof(m, slots_[w]->multiclass_exec_stream());
            } else {
              ++m.no_improve;
              if (m.no_improve >= m.eff_es_rounds) {
                m.finished = true;
              }
            }
          }
        }

        // Single-wave mean-across-folds early stopping (K <= S): include frozen metrics from any already-capped member.
        if (single_wave_mean_es && n_fold_metrics > 0) {
          for (int k = 0; k < K; ++k) {
            if (member_last_eval_iter[static_cast<size_t>(k)] < step_iter_for_mean_es && fold_valid_wsum[k] > 0.0) {
              sum_fold_metrics += last_member_metric[static_cast<size_t>(k)];
              ++n_fold_metrics;
            }
          }
          const double mean_metric = sum_fold_metrics / static_cast<double>(n_fold_metrics);
          if (mean_metric < global_best_metric) {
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
                members_[k]->best_iter = global_best_iter;
                members_[k]->finished = true;
              }
              break;
            }
          }
        }
      } else {
        for (const int k : active_members) {
          completed_iters = std::max(completed_iters, members_[k]->trained_iters);
        }
      }

      // Immediately reassign any slot whose member finished or reached max_iters.
      for (int i = 0; i < num_active; ++i) {
        const int k = active_members[i];
        const int w = slot_map[i];
        if (members_[k]->finished || members_[k]->trained_iters >= members_[k]->max_iters) {
          members_[k]->finished = true;
          slot_member[static_cast<size_t>(w)] = (next_pending < K) ? next_pending++ : -1;
        }
      }
    }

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
      if (active.empty()) {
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
      for (int wave_start = 0; wave_start < num_active; wave_start += S) {
        const int wave_len = std::min(S, num_active - wave_start);
        std::vector<int> wave_members(active.begin() + wave_start, active.begin() + wave_start + wave_len);
        std::vector<int> slot_map(static_cast<size_t>(wave_len));
        std::vector<std::vector<int>> per_member_samples(static_cast<size_t>(wave_len));
        for (int w = 0; w < wave_len; ++w) {
          slot_map[static_cast<size_t>(w)] = w;
          member_evaluated[static_cast<size_t>(wave_members[w])] = true;
          if (has_shared_sample) {
            per_member_samples[static_cast<size_t>(w)] = shared_sample;
          } else if (!shared_feature_sampling_) {
            MemberState& m = *members_[wave_members[w]];
            if (m.col_sampler->need_reset_bytree()) {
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
              const double mean_loss = pinned_metric_sums_[k] / fold_valid_wsum[k];
              metric_val = (members_[k]->eff_valid_metric_kind == EnsembleValidMetricKind::kRMSE)
                               ? std::sqrt(std::max(0.0, mean_loss))
                               : mean_loss;
            } else {
              metric_val = last_member_metric[static_cast<size_t>(k)];
            }
            sum_fold_metrics += metric_val;
            ++n_fold_metrics;
          }
          last_member_metric[static_cast<size_t>(k)] = metric_val;
          result.valid_metrics.push_back(metric_val);
        }

        if (n_fold_metrics > 0) {
          const double mean_metric = sum_fold_metrics / static_cast<double>(n_fold_metrics);
          if (mean_metric < global_best_metric) {
            global_best_metric = mean_metric;
            global_best_iter = it + 1;
            global_no_improve = 0;
            for (int k = 0; k < K; ++k) {
              snapshot_member_oof(*members_[k], slots_[k % S]->multiclass_exec_stream());
            }
            if (track_best_oof) {
              for (int w = 0; w < S; ++w) {
                SynchronizeCUDAStream(slots_[w]->multiclass_exec_stream(), __FILE__, __LINE__);
              }
            }
          } else {
            ++global_no_improve;
            if (global_no_improve >= early_stopping_rounds) {
              for (int k = 0; k < K; ++k) {
                members_[k]->best_iter = global_best_iter;
                members_[k]->finished = true;
              }
              completed_iters = it + 1;
              break;
            }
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
      members_[k]->best_iter = global_best_iter;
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
    min_free_vram = std::min(min_free_vram, f_end);
  }

  const auto t_train_end = std::chrono::steady_clock::now();
  result.stats.completed_iterations = completed_iters;
  result.stats.train_ms =
      std::chrono::duration<double, std::milli>(t_train_end - t_train_start).count();
  result.stats.peak_vram_mb = static_cast<double>(total_vram > min_free_vram ? total_vram - min_free_vram : 0) /
                              (1024.0 * 1024.0);

  // Assemble 1-D (num_data) or 2-D row-major (num_oof_groups, num_data) OOF predictions
  // using exact best-iteration snapshots when early stopping was active, and gathering only
  // valid_cnt entries on GPU to avoid full-dataset D2H transfers per member.
  if (has_fold_masks_ && return_oof) {
    result.oof_predictions.assign(static_cast<size_t>(eff_oof_groups) * static_cast<size_t>(num_data_), 0.0);
    std::vector<double> host_scores;
    CUDAVector<double> gather_oof_buf;
    for (int k = 0; k < K; ++k) {
      MemberState& m = *members_[k];
      if (!IsCVMember(m) || m.valid_cnt <= 0) {
        continue;
      }
      const size_t group_offset = static_cast<size_t>(m.spec.oof_group) * static_cast<size_t>(num_data_);
      const auto& host_valid = host_fold_valid_rows_[static_cast<size_t>(m.spec.fold_id)];
      const double sig = static_cast<double>(m.config.sigmoid);
      host_scores.resize(static_cast<size_t>(m.valid_cnt));
      if (m.best_oof_snapshotted) {
        CopyFromCUDADeviceToHost<double>(host_scores.data(), m.best_oof_scores.RawDataReadOnly(),
                                         host_scores.size(), __FILE__, __LINE__);
      } else {
        if (gather_oof_buf.Size() < static_cast<size_t>(m.valid_cnt)) {
          gather_oof_buf.Resize(static_cast<size_t>(m.valid_cnt));
        }
        EnsembleLaunchGatherDouble(m.cuda_scores.RawDataReadOnly(), m.valid_indices_ptr,
                                   m.valid_cnt, gather_oof_buf.RawData(), nullptr);
        CopyFromCUDADeviceToHost<double>(host_scores.data(), gather_oof_buf.RawDataReadOnly(),
                                         host_scores.size(), __FILE__, __LINE__);
      }
      for (size_t pos = 0; pos < host_valid.size(); ++pos) {
        double s = host_scores[pos];
        if (!oof_raw_score && obj_kind_ == ObjKind::kBinary) {
          s = 1.0 / (1.0 + std::exp(-sig * s));
        }
        result.oof_predictions[group_offset + static_cast<size_t>(host_valid[pos])] = s;
      }
    }
  }

  // Package each member's trained trees into a standalone detached GBDT model.
  result.models.resize(static_cast<size_t>(K));
  result.best_iterations.resize(static_cast<size_t>(K), 0);
  result.member_train_priors.resize(static_cast<size_t>(K), 0.0);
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
    }
    if (m.is_dart && (use_mean_es || m.eff_es_rounds > 0) && m.best_iter > 0 && !m.best_dart_cum_scale.empty()) {
      const size_t n_restore = std::min<size_t>(
          static_cast<size_t>(m.best_iter), std::min(m.best_dart_cum_scale.size(), m.trees.size()));
      for (size_t idx = 0; idx < n_restore; ++idx) {
        if (idx < m.dart_cum_scale.size() && m.dart_cum_scale[idx] > 0.0) {
          const double ratio = m.best_dart_cum_scale[idx] / m.dart_cum_scale[idx];
          if (std::fabs(ratio - 1.0) > 1e-15) {
            m.trees[idx]->Shrinkage(ratio);
          }
        }
      }
      m.trees.resize(n_restore);
    }
    result.models[static_cast<size_t>(k)] = GBDT::BuildFromTrainedTrees(
        m.config, *train_data_, member_obj, std::move(m.trees), /*num_tree_per_iteration=*/1);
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
  }
  m->dart_cum_scale.push_back(1.0);
  if (!m->config.uniform_drop) {
    m->dart_tree_weight.push_back(m->dart_shrinkage_rate);
    m->dart_sum_weight += m->dart_shrinkage_rate;
  }
  m->dart_drop_index.clear();
}

}  // namespace Falcata

#endif  // USE_CUDA
