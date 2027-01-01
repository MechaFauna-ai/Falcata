/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CUDA_CUDA_ENSEMBLE_TRAINER_HPP_
#define FALCATA_SRC_TREELEARNER_CUDA_CUDA_ENSEMBLE_TRAINER_HPP_

#ifdef USE_CUDA

#include <Falcata/config.h>
#include <Falcata/cuda/cuda_exact_sum.hu>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>
#include <Falcata/objective_function.h>
#include <Falcata/tree.h>
#include <Falcata/utils/deadline_clock.h>
#include <Falcata/utils/exact_sum.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Falcata/cuda/cuda_column_data.hpp>
#include <Falcata/utils/row_mult.hpp>

#include "../../boosting/cuda/cuda_dart.hpp"
#include "../../boosting/ensemble_imbalance.hpp"
#include "../../boosting/gbdt.h"
#include "../../metric/cuda/cuda_ranking_binary_metric.hpp"
#include "../col_sampler.hpp"
#include "cuda_single_gpu_tree_learner.hpp"

namespace Falcata {

/*! \brief Specification of one member in a batched GPU ensemble / CV run. */
struct EnsembleMemberSpec {
  std::string param_overrides;                     // LightGBM-style param overrides merged onto base_params
  RowMultPolicy row_policy = RowMultPolicy::kAll;  // unified 1-byte-per-row uint8 multiplicity policy
  // Holdout CV fold (0..255) or -1. A member with fold_id >= 0 is a CV member whatever its row_policy:
  // kFoldMask trains on every non-held-out row, and any other policy (e.g. kBalancedRUS) is applied to the
  // member's training rows only (composed with the fold mask), so held-out rows stay unresampled for OOF.
  int fold_id = -1;
  // Fraction (kSubsample) or target minority:majority ratio (kBalancedRUS/kBalancedROS; <= 0 = auto,
  // resolved per member from the class counts of its own training rows).
  double row_param = 1.0;
  bool row_stochastic = true;                      // stochastic Poisson draw when row_policy == kBalancedROS
  uint32_t member_seed = 0;                        // seed for member-level Philox row_mult generation
  bool has_member_seed = false;                    // true when member_seed was explicitly supplied by caller
  int max_iterations = -1;                         // <= 0 uses global num_iterations
  std::vector<uint8_t> allowed_features;           // optional length num_total_features (1 = allowed, 0 = excluded)
  int oof_group = 0;                               // row index in 2-D OOF output [0..num_oof_groups-1]
  bool apply_base_row_mult = true;                 // false ignores trainer's base_row_mult (e.g. non-Tomek members)
  int early_stopping_rounds = -1;                  // < 0 inherits global; 0 disables ES for this member (e.g. RF/DART)
  int valid_metric_kind = -1;                      // < 0 inherits global EnsembleValidMetricKind
  // Optional contiguous training row range [train_start, train_end) (for TimeSeriesSplit expanding/rolling
  // windows). When train_start >= 0 && train_end > train_start, training rows are strictly [train_start, train_end)
  // instead of (fold_ids != fold_id), while held-out validation rows remain (fold_ids == fold_id).
  data_size_t train_start = -1;
  data_size_t train_end = -1;
};

/*! \brief Early stopping policy for batched CV runs. */
enum class EnsembleEarlyStoppingMode : int {
  kNone = 0,
  kMeanAcrossFolds = 1,  // standard LightGBM falcata.cv() semantics
  kPerFold = 2,          // each fold stops independently and drops out of subsequent rounds
};

/*! \brief Validation loss metric computed in-pass on held-out CV folds. */
enum class EnsembleValidMetricKind : int {
  kL2 = 0,
  kRMSE = 1,
  kBinaryLogloss = 2,
  kBinaryFocal = 3,
  kBinaryLoglossCalibrated = 4,  // applies member's analytical prior-odds offset before logloss
  kBinaryFocalCalibrated = 5,    // applies member's analytical prior-odds offset before focal loss
  kMultiLogloss = 6,
  kMultiError = 7,
  kNDCG = 8,
  kBinaryAveragePrecision = 9,   // exact tie-aware weighted Average Precision (PR-AUC), higher is better
  kBinaryAUC = 10,               // exact tie-aware weighted ROC-AUC on GPU, higher is better
  kCrossEntropy = 11,            // cross-entropy against soft labels in [0, 1] (objective=cross_entropy only)
};

/*! \brief Device-reduced per-member row_mult summary stats (avoids K x N D2H copies in InitMembers). */
struct EnsembleMemberInitStats {
  double sum_l = 0.0;
  double sum_w = 0.0;
  uint32_t cnt_pos = 0u;
  uint32_t cnt_neg = 0u;
  uint32_t has_gt1 = 0u;
  uint32_t cnt_pos_wpos = 0u;
  uint32_t cnt_neg_wpos = 0u;
  uint32_t pad = 0u;
};

/*! \brief Per-query validation metadata uploaded once for GPU-native batched NDCG. */
struct RankingValidQueryMeta {
  data_size_t start = 0;
  data_size_t count = 0;
  double weight = 1.0;
  double inv_max_dcg = -1.0;
};

/*! \brief Execution & cost diagnostics returned for Ensemble.cost_report(). */
struct EnsembleRunStats {
  int num_members = 0;
  int slots_allocated = 0;
  int num_waves_initial = 0;
  int completed_iterations = 0;
  int64_t total_trees_trained = 0;
  int64_t idle_member_steps = 0;  // member-steps skipped after early stopping / max_iterations
  bool shared_feature_sampling = false;
  double peak_vram_mb = 0.0;
  double slot_init_ms = 0.0;
  double train_ms = 0.0;
  bool time_limit_reached = false;
};

/*! \brief Output of CUDAEnsembleTrainer::Train. */
struct EnsembleTrainResult {
  std::vector<std::unique_ptr<GBDT>> models;      // length K
  std::vector<int> best_iterations;               // length K (1-based; 0 if no ES)
  std::vector<double> valid_metrics;              // [completed_iters * K], row-major by iter
  std::vector<double> oof_predictions;            // length num_data when CV + return_oof
  std::vector<double> member_train_priors;        // length K (effective positive rate for binary/focal; 0 otherwise)
  int global_best_iteration = 0;                  // 1-based when kMeanAcrossFolds
  /*! \brief Binary fixed-point members without a split, to be trained once without the safety term */
  std::vector<int> splitless_retry_members;
  std::vector<bool> member_has_split;             // length K, of the returned models
  /*! \brief Members without a split that the caller is to be warned about */
  int splitless_warned = 0;
  /*! \brief Where the time limit of this call ended (meaningful only with one) */
  std::chrono::steady_clock::time_point deadline;
  EnsembleRunStats stats;
};

/*! \brief Binary exponent of the lowest bit a weight can have. */
constexpr int kExactSumMinExponent = ExactSumTraits<label_t>::kMinExponent;

/*! \brief Digits from there to the largest weight times 255, and the carries of 2^31 rows. */
constexpr int kExactSumDigits = ExactSumTraits<label_t>::kDigits;

/*! \brief Most blocks an order-fixed reduction uses, and so the partial sums one launch writes. */
constexpr int kEnsembleSumBlocks = 512;

/*!
 * \brief Batched single-GPU ensemble & all-folds-at-once CV trainer.
 *
 * Shares ONE immutable GPU Dataset (CUDARowData + base CUDAColumnData) across K independent
 * boosting chains, executing active members concurrently on per-slot non-blocking CUDA streams
 * (following CUDAMulticlassTrainer) with device_tree / device_level_graph preserved, unified
 * 1-byte-per-row uint8 row_mult policies (shared with cuda_row_mult.cu), per-member Config
 * overrides, Focal Loss support, leakage-free masked gradients, and in-pass OOF scoring &
 * validation metrics with exact best-iteration OOF snapshots.
 */
class CUDAEnsembleTrainer {
 public:
  static constexpr int kMaxConcurrentSlots = 16;

  /*! \brief Scale the concurrent slot ceiling on integrated GPUs by SM count (`clamp(sm_count / 4, 4, 16)`).
   *  Discrete GPUs and devices with >= 64 SMs keep all 16 slots; 20-SM integrated GPUs (Jetson Thor) cap at 5 slots
   *  for wave-scheduled ensembles and multiclass runs to reduce per-slot memory and contention overhead. */
  static int ComputeMaxSlotsForSMCount(int sm_count, bool integrated) {
    if (!integrated || sm_count <= 0) {
      return kMaxConcurrentSlots;
    }
    return std::max(4, std::min(kMaxConcurrentSlots, sm_count / 4));
  }

  CUDAEnsembleTrainer(const Dataset* train_data, const std::string& base_params,
                      const std::vector<EnsembleMemberSpec>& members,
                      const uint8_t* fold_ids,
                      const uint8_t* base_row_mult,
                      bool shared_feature_sampling,
                      const uint8_t* base_exempt_fold = nullptr,
                      bool is_multigpu_shard = false,
                      int force_constant_hessian = -1,
                      bool is_shared_gpu_shard = false,
                      bool quant_ridge_off = false);
  ~CUDAEnsembleTrainer();

  /*! \brief True only when a categorical feature exceeds the 256-bin SMEM split-finder limit
   *         (matching CUDABestSplitFinder::use_global_memory_). */
  static bool HasHighCardCatBins(const Dataset* ds);

  /*! \brief Compute VRAM-safe concurrent giant-leaf (>256 leaves) slot cap across all scheduler paths. */
  static int ComputeGiantSlotLimit(int total_slots, size_t avail_vram, size_t total_bins,
                                   int max_giant_leaves, bool has_hc_cat);

  /*! \brief Compute VRAM headroom reserved during EnsureSlots() for at least one giant-leaf slot. */
  static size_t ComputeGiantHeadroomBytes(size_t total_vram, size_t total_bins,
                                          int max_giant_leaves, bool has_hc_cat);

/*! \brief Result of one global lockstep mean-across-folds early-stopping round across GPUs. */
struct MultiGPUValidMeanStep {
  bool is_new_best = false;
  bool should_stop = false;
  int global_best_iter = 0;
};

/*! \brief Distinct exception thrown when a waiting shard wakes from sibling Abort(),
 *  so the parent dispatcher never masks the originating GPU error with an abort message. */
class MultiGPUValidMeanBarrierAborted : public std::runtime_error {
 public:
  MultiGPUValidMeanBarrierAborted()
      : std::runtime_error("MultiGPUValidMeanBarrier aborted due to sibling GPU error") {}
};

/*! \brief Reusable sense-reversing host barrier synchronizing lockstep mean-across-folds
 *  early stopping across G GPU worker threads. Exchanges per-member validation metrics and
 *  sums them in exact ascending original member order [0..K-1] for bit-exact parity. */
class MultiGPUValidMeanBarrier {
 public:
  MultiGPUValidMeanBarrier(int num_shards, int total_members, int early_stopping_rounds,
                           bool higher_better, double min_delta,
                           bool has_deadline = false,
                           std::chrono::steady_clock::time_point deadline =
                               std::chrono::steady_clock::time_point())
      : num_shards_(num_shards),
        total_members_(std::max(1, total_members)),
        es_rounds_(early_stopping_rounds),
        higher_better_(higher_better),
        min_delta_(min_delta),
        has_deadline_(has_deadline),
        deadline_(deadline),
        best_metric_(higher_better ? -1e300 : 1e300),
        member_metrics_(static_cast<size_t>(std::max(1, total_members)), 0.0),
        member_has_metric_(static_cast<size_t>(std::max(1, total_members)), 0),
        member_active_contrib_(static_cast<size_t>(std::max(1, total_members)), 0) {}

  void Abort() {
    std::lock_guard<std::mutex> lock(mutex_);
    aborted_ = true;
    cv_.notify_all();
  }

  int arrived_count_for_test() {
    std::lock_guard<std::mutex> lock(mutex_);
    return arrived_;
  }

  /*! \brief Pre-iteration liveness & deadline consensus. Returns true when all shards should stop
   *  (either every shard has no active members left, or any shard/shared clock reached deadline). */
  bool PreStep(bool local_done, bool local_deadline, bool* out_any_deadline = nullptr) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (aborted_) {
      throw MultiGPUValidMeanBarrierAborted();
    }
    const bool my_sense = sense_;
    if (arrived_ == 0) {
      all_done_acc_ = true;
      any_deadline_acc_ = false;
    }
    all_done_acc_ = all_done_acc_ && local_done;
    any_deadline_acc_ = any_deadline_acc_ || local_deadline;
    if (++arrived_ == num_shards_) {
      // Recheck shared absolute deadline at the consensus point so no shard launches past budget.
      if (has_deadline_ && DeadlineNow() >= deadline_) {
        any_deadline_acc_ = true;
      }
      last_pre_stop_ = all_done_acc_ || any_deadline_acc_;
      last_pre_deadline_ = any_deadline_acc_;
      arrived_ = 0;
      sense_ = !sense_;
      cv_.notify_all();
    } else {
      cv_.wait(lock, [this, my_sense] { return aborted_ || sense_ != my_sense; });
      if (aborted_) {
        throw MultiGPUValidMeanBarrierAborted();
      }
    }
    if (out_any_deadline != nullptr) {
      *out_any_deadline = last_pre_deadline_;
    }
    return last_pre_stop_;
  }

  /*! \brief Post-iteration deterministic member-order global mean metric evaluation across G shards. */
  MultiGPUValidMeanStep Exchange(int iter_1based,
                                 const std::vector<int>& orig_member_ids,
                                 const std::vector<double>& local_metrics,
                                 const std::vector<uint8_t>& local_has_metric,
                                 const std::vector<uint8_t>& local_active_contrib) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (aborted_) {
      throw MultiGPUValidMeanBarrierAborted();
    }
    const bool my_sense = sense_;
    if (arrived_ == 0) {
      std::fill(member_has_metric_.begin(), member_has_metric_.end(), static_cast<uint8_t>(0));
      std::fill(member_active_contrib_.begin(), member_active_contrib_.end(), static_cast<uint8_t>(0));
    }
    const size_t n = orig_member_ids.size();
    for (size_t j = 0; j < n; ++j) {
      const int orig_k = orig_member_ids[j];
      if (orig_k >= 0 && orig_k < total_members_) {
        member_metrics_[static_cast<size_t>(orig_k)] = local_metrics[j];
        member_has_metric_[static_cast<size_t>(orig_k)] = local_has_metric[j];
        member_active_contrib_[static_cast<size_t>(orig_k)] = local_active_contrib[j];
      }
    }
    if (++arrived_ == num_shards_) {
      MultiGPUValidMeanStep step;
      bool any_active_contrib = false;
      double sum_metrics = 0.0;
      int cnt_metrics = 0;
      for (int k = 0; k < total_members_; ++k) {
        if (member_active_contrib_[static_cast<size_t>(k)] != 0) {
          any_active_contrib = true;
        }
        if (member_has_metric_[static_cast<size_t>(k)] != 0) {
          sum_metrics += member_metrics_[static_cast<size_t>(k)];
          ++cnt_metrics;
        }
      }
      if (any_active_contrib && cnt_metrics > 0) {
        const double mean_metric = sum_metrics / static_cast<double>(cnt_metrics);
        const bool improved = std::isfinite(mean_metric) &&
                              (best_iter_ == 0 ||
                               (higher_better_ ? (mean_metric > best_metric_ + min_delta_)
                                               : (mean_metric < best_metric_ - min_delta_)));
        if (improved) {
          best_metric_ = mean_metric;
          best_iter_ = iter_1based;
          no_improve_ = 0;
          step.is_new_best = true;
        } else {
          ++no_improve_;
          if (es_rounds_ > 0 && no_improve_ >= es_rounds_) {
            step.should_stop = true;
          }
        }
      }
      step.global_best_iter = best_iter_;
      last_step_ = step;
      arrived_ = 0;
      sense_ = !sense_;
      cv_.notify_all();
    } else {
      cv_.wait(lock, [this, my_sense] { return aborted_ || sense_ != my_sense; });
      if (aborted_) {
        throw MultiGPUValidMeanBarrierAborted();
      }
    }
    return last_step_;
  }

  int best_iter() const { return best_iter_; }

 private:
  const int num_shards_;
  const int total_members_;
  const int es_rounds_;
  const bool higher_better_;
  const double min_delta_;
  const bool has_deadline_;
  const std::chrono::steady_clock::time_point deadline_;
  double best_metric_;
  int best_iter_ = 0;
  int no_improve_ = 0;

  std::mutex mutex_;
  std::condition_variable cv_;
  int arrived_ = 0;
  bool sense_ = false;
  bool aborted_ = false;
  bool all_done_acc_ = true;
  bool any_deadline_acc_ = false;
  bool last_pre_stop_ = false;
  bool last_pre_deadline_ = false;
  std::vector<double> member_metrics_;
  std::vector<uint8_t> member_has_metric_;
  std::vector<uint8_t> member_active_contrib_;
  MultiGPUValidMeanStep last_step_;
};

/*! \brief Train all K members concurrently up to num_iterations (with dynamic slot work-stealing when K > S). */
  EnsembleTrainResult Train(int num_iterations,
                            int early_stopping_rounds,
                            EnsembleEarlyStoppingMode es_mode,
                            bool return_oof,
                            bool oof_raw_score,
                            EnsembleValidMetricKind valid_metric_kind = EnsembleValidMetricKind::kL2,
                            int num_oof_groups = 1,
                            bool need_valid_metrics = true,
                            double time_limit_sec = 0.0,
                            MultiGPUValidMeanBarrier* mean_es_barrier = nullptr,
                            int barrier_max_iters = 0,
                            const std::vector<int>* shard_orig_member_ids = nullptr,
                            bool has_external_deadline = false,
                            std::chrono::steady_clock::time_point external_deadline =
                                std::chrono::steady_clock::time_point());

  /*! \brief Resolve valid GPU device IDs from num_gpu / gpu_device_id_list / default_gpu_id. */
  static std::vector<int> ResolveGPUList(int num_gpu, const std::string& gpu_device_id_list,
                                         int default_gpu_id, int device_count_override = -1);

  /*! \brief Refuses a member that names another card than `dev`, which holds the data of an ensemble on one card.
   *  `members` is in training order. */
  static void ValidateSingleGPUMemberDevices(const std::vector<EnsembleMemberSpec>& members, int dev);

  /*! \brief LPT cost-balanced assignment of K members across G GPU shards. */
  static std::vector<std::vector<int>> PlanMultiGPUShards(const std::vector<EnsembleMemberSpec>& members,
                                                          const std::string& base_params,
                                                          int num_iterations,
                                                          int num_gpus);

  /*! \brief Train K members across 1..G GPUs (num_gpu > 1 shards folds/members across GPUs with
   *  bit-exact parity to single-GPU training, including lockstep kMeanAcrossFolds early stopping). */
  static EnsembleTrainResult TrainMultiGPU(const Dataset* train_data,
                                           const std::string& base_params,
                                           const std::vector<EnsembleMemberSpec>& members,
                                           const uint8_t* fold_ids,
                                           const uint8_t* base_row_mult,
                                           bool shared_feature_sampling,
                                           const uint8_t* base_exempt_fold,
                                           int num_iterations,
                                           int early_stopping_rounds,
                                           EnsembleEarlyStoppingMode es_mode,
                                           bool return_oof,
                                           bool oof_raw_score,
                                           EnsembleValidMetricKind valid_metric_kind = EnsembleValidMetricKind::kL2,
                                           int num_oof_groups = 1,
                                           bool need_valid_metrics = true,
                                           double time_limit_sec = 0.0);

  /*! \brief Internal/test entry point executing multi-shard training over an explicit GPU ID list
   *  (allows deterministic multi-shard parity testing with {0, 0} on single-GPU hardware). */
  static EnsembleTrainResult TrainMultiGPUOnDevices(const Dataset* train_data,
                                                    const std::string& base_params,
                                                    const std::vector<EnsembleMemberSpec>& members,
                                                    const uint8_t* fold_ids,
                                                    const uint8_t* base_row_mult,
                                                    bool shared_feature_sampling,
                                                    const uint8_t* base_exempt_fold,
                                                    int num_iterations,
                                                    int early_stopping_rounds,
                                                    EnsembleEarlyStoppingMode es_mode,
                                                    bool return_oof,
                                                    bool oof_raw_score,
                                                    EnsembleValidMetricKind valid_metric_kind,
                                                    int num_oof_groups,
                                                    bool need_valid_metrics,
                                                    double time_limit_sec,
                                                    const std::vector<int>& gpu_ids);

 private:
  // kBinary also serves objective=cross_entropy (soft_labels_), whose labels are probabilities, not classes.
  enum class ObjKind { kRegressionL2, kBinary, kMulticlass, kRanking };

  struct MemberState {
    Config config;
    std::string tree_learner_config_key;
    EnsembleMemberSpec spec;
    std::unique_ptr<ColSampler> col_sampler;
    double init_score = 0.0;
    double auto_init_score = 0.0;  // soft labels: the logit of the mean label, also when boost_from_average=false
    std::vector<double> init_scores;        // length num_class_ for kMulticlass (0 when boost_from_average=false)
    std::vector<double> auto_init_scores;   // length num_class_ for kMulticlass (always log(max(eps, prob)))
    std::vector<uint8_t> class_need_train;  // length num_class_ for kMulticlass
    std::vector<uint64_t> trained_classes_before;  // per class, the classes before it that grow trees; last: all
    std::unique_ptr<ObjectiveFunction> member_rank_obj;  // per-member ranking objective (stream-safe RNG & scratch)
    double train_prior = 0.0;
    double unresampled_train_prior = 0.0;
    double val_score_offset = 0.0;
    double learning_rate = 0.1;
    double label_w_neg = 1.0;
    double label_w_pos = 1.0;
    bool need_train = true;
    int max_iters = 0;
    int eff_es_rounds = 0;
    EnsembleValidMetricKind eff_valid_metric_kind = EnsembleValidMetricKind::kL2;
    bool finished = false;
    int best_iter = 0;
    double best_metric = 1e300;
    int no_improve = 0;
    int trained_iters = 0;
    int grown_iters = 0;  // of trained_iters, those with rows in the bag: a booster alone grows no tree on an empty bag

    // Unified 1-byte-per-row uint8 multiplicity vector on device (length num_data).
    // row_mult_ptr points either into a shared per-fold buffer or into this member's private d_row_mult.
    // has_member_row_mult is true whenever row_policy != kAll, CV fold is active, or base_row_mult applies.
    CUDAVector<uint8_t> d_row_mult;
    const uint8_t* row_mult_ptr = nullptr;
    bool has_member_row_mult = false;
    bool has_mult_gt1 = false;

    // Dynamic per-iteration BalancedRUS state (when row_policy == kBalancedRUSDynamic).
    bool is_dynamic_rus = false;
    uint32_t row_mult_seed = 0;  // member's own bagging_seed if its overrides have one, else its member_seed
    int dynamic_rus_seed = 0;  // the member's own bagging_seed if its overrides have one, else its member_seed
    bool rus_pos_is_minority = true;
    float rus_p_maj = 1.0f;
    double rus_expected_prior = 0.5;

    // Static member-level compacted indices [active | inactive] on device (when has_member_row_mult).
    // static_indices_ptr points either into a shared per-fold buffer or into this member's private static_indices.
    CUDAVector<data_size_t> static_indices;
    const data_size_t* static_indices_ptr = nullptr;
    data_size_t static_train_cnt = 0;
    data_size_t first_active_row = 0;

    // Non-owning pointer into deduplicated per-fold held-out validation indices (CV members, see IsCVMember).
    const data_size_t* valid_indices_ptr = nullptr;
    data_size_t valid_cnt = 0;

    // Best-iteration OOF score snapshot (length valid_cnt) when CV + return_oof + early stopping.
    CUDAVector<double> best_oof_scores;
    bool best_oof_snapshotted = false;

    // Saved per-member fixed-point quantization error-feedback residuals across lockstep waves
    // (scalar/ranking) and member-owned device EF residuals shared across class-parallel slots (multiclass).
    std::vector<int8_t> saved_ef_residuals;
    CUDAVector<int8_t> member_ef_residuals;
    // Saved per-member CEGB coupled/lazy usage state so shared slots never leak penalty history across members.
    CUDASingleGPUTreeLearner::CEGBHistorySnapshot saved_cegb_history;
    // Saved per-member ColSampler RNG state so stateful bynode sampling (e.g. non-quantized oblivious trees)
    // stays isolated across slot reassignments and wave switches even when members share feature_fraction_seed.
    Random saved_col_sampler_random{0};
    // Cached MemberNeedsSerialMulticlass(config) resolved via FalcataPlan::FromConfig(config).
    bool needs_serial_multiclass = false;
    // Per-member binary rare-class flag (minority class <= 10% of active rows with weight > 0; -1 for non-binary).
    int8_t rare_binary_labels = -1;

    // Dynamic per-iteration bagging buffers (when config.bagging_fraction < 1.0 && bagging_freq > 0).
    CUDAVector<uint8_t> d_eff_row_mult;
    /*! \brief trees_per_gradient > 1: the gradients of the member's current batch and the rounds it still serves */
    CUDAVector<score_t> batch_grads;
    CUDAVector<score_t> batch_hess;
    int gradient_batch_left = 0;
    /*! \brief Counts the coming round against the batch and tells whether the member's gradients are still valid.
     *  As in GBDT, a round in which none of its `trees_per_round` trees split (an empty bag too) ends the batch. */
    bool ReuseBatchGradients(const int trees_per_round) {
      bool reuse = false;
      if (gradient_batch_left > 0) {
        for (size_t t = trees.size() - static_cast<size_t>(trees_per_round); t < trees.size(); ++t) {
          reuse = reuse || trees[t]->num_leaves() > 1;
        }
      }
      gradient_batch_left = (reuse ? gradient_batch_left : config.trees_per_gradient) - 1;
      return reuse;
    }
    CUDAVector<data_size_t> dyn_bag_indices;
    data_size_t dyn_bag_cnt = 0;
    data_size_t dyn_first_active_row = 0;
    bool has_dyn_bag = false;
    int prefetched_bag_iter = -1;

    // Per-member training + OOB/OOF score array on device (length num_data).
    CUDAVector<double> cuda_scores;

    // Member's trained trees.
    std::vector<std::unique_ptr<Tree>> trees;

    // Per-member GPU DART state (active when config.boosting == "dart").
    bool is_dart = false;
    bool is_rf = false;
    Random dart_rng;
    std::vector<double> dart_tree_weight;
    std::vector<double> dart_cum_scale;
    std::vector<double> best_dart_cum_scale;
    double dart_tree0_bias = 0.0;
    double dart_sum_weight = 0.0;
    std::vector<int> dart_drop_index;
    double dart_shrinkage_rate = 0.1;
    std::unique_ptr<CUDADartLeafCache> dart_cache;
  };

  int EnsureSlots(int wanted, int max_slots_cap = -1);
  size_t Reserve(size_t total) const;
  void InitMembers(const uint8_t* fold_ids, const uint8_t* base_row_mult, const uint8_t* base_exempt_fold);
  /*! \brief True for CV members (fold_ids given and spec.fold_id in [0, 255]), whatever their row policy. */
  bool IsCVMember(const MemberState& m) const { return has_fold_masks_ && m.spec.fold_id >= 0; }
  bool HasExplicitTrainRange(const MemberState& m) const {
    return m.spec.train_start >= 0 && m.spec.train_end > m.spec.train_start;
  }
  double ComputeMemberRankingNDCGSum(const MemberState& m, int slot_idx, cudaStream_t stream);
  double ComputeMemberBinaryRankingMetric(const MemberState& m, int slot_idx, cudaStream_t stream,
                                          bool compute_ap);
  void FinalizeMemberStatsAndInitScore(MemberState* m, const EnsembleMemberInitStats& st) const;
  void ConfigureSlotForMember(int slot_idx, int member_idx, cudaStream_t stream);
  void StartDynamicBagOnStreamAsync(MemberState* m, int iter, int slot_idx, cudaStream_t stream);
  void DartDropForMember(MemberState* m, cudaStream_t stream);
  void DartRestoreDroppedForMember(MemberState* m, cudaStream_t stream);
  void DartNormalizeForMember(MemberState* m, cudaStream_t stream);

  const Dataset* train_data_;
  data_size_t num_data_ = 0;
  int gpu_device_id_ = 0;
  int max_slots_ = kMaxConcurrentSlots;
  std::string base_params_;
  Config base_config_;
  ObjKind obj_kind_ = ObjKind::kRegressionL2;
  bool soft_labels_ = false;
  int num_class_ = 1;
  bool is_constant_hessian_ = false;
  bool shared_feature_sampling_ = false;
  /*! \brief grow every member without the safety term of fixed-point quantized training */
  const bool quant_ridge_off_;
  bool has_fold_masks_ = false;
  bool has_base_row_mult_ = false;
  bool has_base_exempt_fold_ = false;
  bool has_dataset_weights_ = false;
  bool any_member_has_mask_ = false;
  bool is_multigpu_shard_ = false;
  bool is_shared_gpu_shard_ = false;
  int force_constant_hessian_ = -1;

  // Ranking NDCG validation metadata (populated when obj_kind_ == ObjKind::kRanking).
  int ranking_eval_at_ = 5;
  data_size_t max_valid_q_cnt_ = 0;
  data_size_t max_fold_valid_cnt_ = 0;
  data_size_t max_fold_queries_ = 0;
  bool use_gpu_ranking_ndcg_ = false;
  size_t est_ranking_obj_bytes_ = 0;
  std::vector<double> ranking_inv_max_dcgs_;
  std::vector<std::vector<data_size_t>> fold_valid_queries_;
  std::deque<CUDAVector<RankingValidQueryMeta>> cuda_fold_valid_query_meta_;
  CUDAVector<double> cuda_ranking_label_gain_;
  std::vector<double> ranking_label_gain_;  // host copy: the table in DCGCalculator is process-wide
  CUDAVector<double> cuda_ranking_discount_;
  std::deque<CUDAVector<double>> slot_ndcg_query_buf_;
  std::deque<CUDAVector<double>> slot_valid_scores_dev_;
  std::vector<std::vector<double>> slot_valid_scores_host_;
  std::vector<std::vector<BinaryAPRow>> slot_ap_buf_;
  std::vector<std::unique_ptr<CUDABinaryRankingWorkspace>> slot_binary_rank_ws_;
  size_t requested_ap_valid_cnt_ = 0;

  std::unique_ptr<ObjectiveFunction> template_objective_;

  // Device copies of dataset labels, optional weights, optional fold_ids, optional base_row_mult.
  CUDAVector<label_t> cuda_labels_;
  CUDAVector<label_t> cuda_weights_;
  CUDAVector<uint8_t> cuda_fold_ids_;
  CUDAVector<uint8_t> cuda_base_row_mult_;
  CUDAVector<uint8_t> cuda_base_exempt_fold_;

  // Deduplicated per-fold held-out validation rows, weight sums, and static fold masks (indexed by fold_id).
  std::vector<std::vector<data_size_t>> host_fold_valid_rows_;
  std::deque<CUDAVector<data_size_t>> cuda_fold_valid_indices_;
  std::vector<double> fold_valid_wsums_;
  std::deque<CUDAVector<uint8_t>> fold_row_mult_;
  std::deque<CUDAVector<data_size_t>> fold_static_indices_;
  std::deque<CUDAVector<uint8_t>> fold_base_row_mult_;
  std::deque<CUDAVector<data_size_t>> fold_base_static_indices_;
  CUDAVector<data_size_t> base_all_static_indices_;

  std::vector<std::unique_ptr<MemberState>> members_;
  std::unique_ptr<ColSampler> shared_col_sampler_;

  // Concurrent learner slots (each owns its own CUDASingleGPUTreeLearner with private CUDAColumnData view).
  std::vector<std::unique_ptr<TreeLearner>> owned_slots_;
  std::vector<CUDASingleGPUTreeLearner*> slots_;
  std::vector<int> slot_config_owner_;  // member index whose Config is currently loaded in slot w
  std::vector<uint8_t> slot_trained_;
  size_t slot_init_bytes_ = 0;
  size_t slot_tree_bytes_ = 0;
  bool memory_bound_ = false;

  // Per-slot gradient/hessian, bagging scratch, and OOB score-node staging
  // (std::deque never relocates elements).
  std::deque<CUDAVector<score_t>> slot_grads_;
  std::deque<CUDAVector<score_t>> slot_hess_;
  std::deque<CUDAVector<data_size_t>> slot_bag_scratch_;
  std::deque<CUDAVector<data_size_t>> slot_bag_block_buf_;
  std::deque<CUDAColumnData::ScoreNodeStaging> slot_score_staging_;
  std::deque<CUDAVector<double>> slot_rf_leaf_buf_;
  std::deque<CUDAVector<int>> slot_rf_leaf_map_buf_;
  // 2 data_size_t entries per slot: [2*w] = active_cnt, [2*w + 1] = first_active.
  data_size_t* pinned_bag_meta_ = nullptr;
  data_size_t* mapped_bag_meta_dev_ = nullptr;

  // Per-slot synchronization events (async dynamic bagging, early-stopping valid-loss D2H & class-parallel multiclass).
  std::vector<cudaEvent_t> slot_bag_done_events_;
  std::vector<cudaEvent_t> slot_metric_done_events_;
  std::vector<cudaEvent_t> slot_mc_done_events_;

  // Multiclass member-batch gradient/hessian pool (sized by active member batch rather than S slots,
  // enabling class-parallel execution across all min(K * C, kMaxConcurrentSlots) slots without S * N * C VRAM)
  // plus per-member completion events enforcing strict cross-iteration ordering across lead-slot changes.
  std::deque<CUDAVector<score_t>> mc_grad_bufs_;
  std::deque<CUDAVector<score_t>> mc_hess_bufs_;
  std::vector<cudaEvent_t> mc_grad_ready_events_;
  std::vector<cudaEvent_t> mc_member_done_events_;

  // Metric reduction buffers (pinned host + device partial buffer + deferred valid-loss history).
  CUDAVector<double> cuda_metric_buf_;
  /*! \brief kEnsembleSumBlocks doubles per slot: a loss reduction's partial sums. */
  CUDAVector<double> cuda_loss_block_sums_;
  double* LossBlockSums(int slot) {
    return cuda_loss_block_sums_.RawData() + static_cast<size_t>(slot) * kEnsembleSumBlocks;
  }
  CUDAVector<double> cuda_valid_loss_history_;
  double* pinned_metric_sums_ = nullptr;
};

// CUDA kernel launchers defined in cuda_ensemble_trainer.cu
void EnsembleLaunchFillDouble(double* out, double val, data_size_t n, cudaStream_t stream);
void EnsembleLaunchFillScore(score_t* out, score_t val, data_size_t n, cudaStream_t stream);
void EnsembleLaunchAddScalarDouble(double* out, double delta, data_size_t n, cudaStream_t stream);
void EnsembleLaunchScaleDouble(double* out, double scale, data_size_t n, cudaStream_t stream);

void EnsembleLaunchGatherDouble(const double* src, const data_size_t* indices, data_size_t n,
                                double* out, cudaStream_t stream);

void EnsembleLaunchScatterOOF(const double* src, const data_size_t* indices, data_size_t n,
                              bool src_is_packed, bool apply_sigmoid, double sigmoid,
                              double* dst_group, cudaStream_t stream);

void EnsembleLaunchRegressionL2Gradients(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const uint8_t* row_mult, data_size_t first_active_row, data_size_t num_data,
    score_t* out_grads, score_t* out_hess, bool write_hess, cudaStream_t stream,
    double const_score = 0.0);

void EnsembleLaunchBinaryGradients(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const uint8_t* row_mult, data_size_t first_active_row,
    double sigmoid, double label_w_neg, double label_w_pos, double focal_gamma,
    double asl_gamma_neg, double binary_pos_margin,
    data_size_t num_data, score_t* out_grads, score_t* out_hess, cudaStream_t stream,
    double const_score = 0.0);

// Gradients of CrossEntropy (soft labels in [0, 1]), the formulas of CUDACrossEntropy.
void EnsembleLaunchCrossEntropyGradients(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const uint8_t* row_mult, data_size_t first_active_row,
    data_size_t num_data, score_t* out_grads, score_t* out_hess, cudaStream_t stream,
    double const_score = 0.0);

void EnsembleLaunchValidLossSum(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const data_size_t* valid_indices, data_size_t num_valid,
    EnsembleValidMetricKind metric_kind, double sigmoid, double focal_gamma, double focal_alpha,
    double score_offset, double* block_sums, double* out_sum_loss, cudaStream_t stream, bool zero_output = true);

void EnsembleLaunchMemberRowMultStats(
    const label_t* labels, const label_t* data_weights, const uint8_t* row_mult,
    data_size_t num_data, bool is_binary, ExactDoubleAccum* exact_sums, EnsembleMemberInitStats* out_stats,
    cudaStream_t stream);

void EnsembleLaunchMulticlassClassWeights(
    const label_t* labels, const label_t* data_weights, const uint8_t* row_mult,
    data_size_t num_data, int num_class, ExactSumDigit* digits,
    double* out_class_weights, cudaStream_t stream);

void EnsembleLaunchRankingNDCGSum(
    const double* scores, const label_t* labels,
    const RankingValidQueryMeta* queries, data_size_t num_queries,
    const double* label_gain, int num_label_gain,
    const double* discount, int eval_at, data_size_t max_query_len,
    double* query_ndcg_scratch, double* out_sum_ndcg, cudaStream_t stream);

void EnsembleLaunchBreimanBinaryRFLeaves(
    const int* row_to_leaf, const data_size_t* bag_indices, data_size_t bag_cnt,
    const label_t* labels, const label_t* data_weights, const uint8_t* row_mult,
    double prior, double alpha, double sigmoid, double label_w_neg, double label_w_pos,
    int num_leaves, ExactSumDigit* digits,
    double* out_leaf_values, cudaStream_t stream);

void EnsembleLaunchRangeRowMult(
    uint8_t* out, data_size_t num_data, data_size_t train_start, data_size_t train_end,
    cudaStream_t stream);

void EnsembleLaunchMaskRowMultGrad(
    score_t* grads, score_t* hess, const uint8_t* row_mult, data_size_t first_active_row,
    data_size_t num_data, bool has_mult_gt1, cudaStream_t stream);

void EnsembleLaunchMulticlassGradients(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const uint8_t* row_mult, data_size_t first_active_row,
    int num_class, data_size_t num_data,
    score_t* out_grads, score_t* out_hess, cudaStream_t stream);

void EnsembleLaunchMulticlassValidLossSum(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const data_size_t* valid_indices, data_size_t num_valid,
    int num_class, data_size_t num_data, EnsembleValidMetricKind metric_kind,
    double* block_sums, double* out_sum_loss, cudaStream_t stream, bool zero_output = true);

void EnsembleLaunchGatherMulticlassDouble(
    const double* src, const data_size_t* indices, data_size_t num_valid,
    int num_class, data_size_t num_data, double* out_packed, cudaStream_t stream);

void EnsembleLaunchScatterMulticlassOOF(
    const double* src, const data_size_t* indices, data_size_t num_valid,
    int num_class, data_size_t num_data, bool src_is_packed, bool apply_softmax,
    double* dst_group, cudaStream_t stream);

}  // namespace Falcata

#endif  // USE_CUDA
#endif  // FALCATA_SRC_TREELEARNER_CUDA_CUDA_ENSEMBLE_TRAINER_HPP_
