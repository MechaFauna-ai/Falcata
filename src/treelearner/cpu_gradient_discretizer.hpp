/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CPU_GRADIENT_DISCRETIZER_HPP_
#define FALCATA_SRC_TREELEARNER_CPU_GRADIENT_DISCRETIZER_HPP_

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/falcata_plan.h>
#include <Falcata/network.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "quantized_rare_class.hpp"

namespace Falcata {

/*!
 * \brief CPU gradient & hessian discretizer mirroring CUDAGradientDiscretizer
 *        (Philox4x32-10 stochastic rounding, gap-gated log2-magnitude outlier-robust
 *        scale + clamping, and per-slot in-bag error feedback with subtractive Philox
 *        dither for quant_mode=fixedpoint).
 *
 * Outputs dequantized host buffers (q * grad_scale, qh * hess_scale) so SerialTreeLearner
 * can run its FP64 histogram & split-finding pipeline without packed-integer overflow while
 * preserving full CPU feature compatibility (categoricals, missing values, sparse/dense/
 * multi-val, oblivious, vector_leaf, monotone constraints, CEGB).
 */
class CpuGradientDiscretizer {
 public:
  static constexpr int kNumMagBuckets = 2048;
  static constexpr float kMagBucketsPerOctave = 128.0f;
  static constexpr int kMinGapBuckets = 128;
  static constexpr double kMaxOutlierFraction = 0.05;

  struct Uint4 {
    uint32_t x, y, z, w;
  };
  struct Uint2 {
    uint32_t x, y;
  };

  static inline Uint4 Philox4x32Round(const Uint4 ctr, const Uint2 key) {
    const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * static_cast<uint64_t>(ctr.x);
    const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * static_cast<uint64_t>(ctr.z);
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1);
    return {hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0};
  }

  static inline Uint4 Philox4x32_10(Uint4 ctr, Uint2 key) {
    for (int r = 0; r < 10; ++r) {
      ctr = Philox4x32Round(ctr, key);
      key.x += 0x9E3779B9u;
      key.y += 0xBB67AE85u;
    }
    return ctr;
  }

  static inline float PhiloxUniform(const uint32_t x) {
    return static_cast<float>(x >> 8) * 5.9604644775390625e-08f;  // 2^-24
  }

  static inline int ResolveEffectiveQuantBins(const Config* config,
                                              const Dataset* train_data,
                                              data_size_t num_data,
                                              bool is_constant_hessian,
                                              bool rare_binary_fixedpoint,
                                              const Metadata* label_meta = nullptr,
                                              data_size_t label_num_data = -1,
                                              const uint8_t* row_mult = nullptr,
                                              data_size_t row_mult_len = 0,
                                              bool* out_rare_bins_override = nullptr) {
    if (out_rare_bins_override != nullptr) {
      *out_rare_bins_override = false;
    }
    int eff_bins = config->num_grad_quant_bins;
    const bool fixedpoint = (config->ResolvedQuantMode() == QuantMode::kFixedPoint);
    if (!config->use_quantized_grad) {
      return eff_bins;
    }
    if (rare_binary_fixedpoint && config->quant_bins_from_auto && eff_bins < kRareClassQuantBins) {
      eff_bins = kRareClassQuantBins;
      if (out_rare_bins_override != nullptr) {
        *out_rare_bins_override = true;
      }
      Log::Info("rare binary class (<=10%% of rows with weight > 0): quant_mode=fixedpoint "
                "auto-raised quant_bins to %d (set quant_bins explicitly to override).",
                eff_bins);
    }
    if (!fixedpoint && config->quant_bins_from_auto) {
      const int64_t depth_leaf_cap = (config->max_depth > 0 && config->max_depth < 31)
                                         ? (1LL << config->max_depth)
                                         : std::numeric_limits<int64_t>::max();
      const int64_t effective_leaves = std::min<int64_t>(config->num_leaves, depth_leaf_cap);
      const Metadata* meta = (label_meta != nullptr)
                                 ? label_meta
                                 : (train_data != nullptr ? &train_data->metadata() : nullptr);
      const data_size_t count_num = (label_num_data >= 0) ? label_num_data : num_data;
      const bool use_row_mult = (row_mult != nullptr && row_mult_len == count_num);
      data_size_t effective_rows = num_data;
      if (use_row_mult && count_num == num_data) {
        data_size_t active_rows = 0;
        for (data_size_t i = 0; i < count_num; ++i) {
          active_rows += (row_mult[i] != 0u);
        }
        effective_rows = active_rows;
      }
      const data_size_t rows_per_leaf = static_cast<data_size_t>(
          effective_rows / std::max<int64_t>(1, effective_leaves));
      constexpr data_size_t kSmallLeafRows = 4096;
      constexpr data_size_t kMinRowsForRaise = 100000;
      bool extreme_imbalance = false;
      if (config->objective == std::string("binary") && meta != nullptr &&
          meta->label() != nullptr) {
        const label_t* labels = meta->label();
        data_size_t pos = 0;
        data_size_t total = 0;
        for (data_size_t i = 0; i < count_num; ++i) {
          if (use_row_mult && row_mult[i] == 0u) continue;
          pos += (labels[i] > 0);
          ++total;
        }
        const data_size_t minority = std::min(pos, total - pos);
        extreme_imbalance = (minority == 0) ||
                            (static_cast<int64_t>(total - minority) >= 50LL * minority);
      }
      const bool multiclass = (config->num_class > 1);
      if (effective_rows >= kMinRowsForRaise && rows_per_leaf < kSmallLeafRows &&
          !extreme_imbalance && !multiclass) {
        const int target = is_constant_hessian ? 64 : 16;
        if (target > eff_bins) {
          eff_bins = target;
          Log::Info("stochastic quant_bins auto-raised to %d: ~%d rows/leaf is too "
                    "small for the 4-bin default (test quality would degrade "
                    "mid-training); set quant_bins explicitly to override.",
                    eff_bins, rows_per_leaf);
        }
      }
    }
    // Mirror CUDA's non-constant-hessian safety clamp & deterministic auto-bin policy
    // (cuda_single_gpu_tree_learner.cpp).
    if (eff_bins > 256 && !is_constant_hessian) {
      Log::Warning("quant_bins=%d clamped to 256 for this objective: larger "
                   "values with non-constant hessians are capped for CPU/CUDA parity; "
                   "constant-hessian regression objectives are unaffected.", eff_bins);
      eff_bins = 256;
    }
    if (config->deterministic && fixedpoint && config->quant_bins_from_auto) {
      const int safe_cap = is_constant_hessian ? 2048 : 256;
      if (safe_cap > eff_bins) {
        eff_bins = safe_cap;
        Log::Info("deterministic=true: quant_bins auto-raised to %d (near-lossless "
                  "fixedpoint resolution for this dataset)", eff_bins);
      }
    }
    if (eff_bins < 2) {
      Log::Fatal("quant_bins=%d is invalid (at least 2 quantization bins are required).", eff_bins);
    }
    return eff_bins;
  }

  void InvalidateRareBinaryCache() {
    rare_binary_labels_ = -1;
    logged_rare_distributed_ = false;
  }

  void Configure(const Config* config,
                 const Dataset* train_data,
                 data_size_t num_data,
                 bool is_constant_hessian,
                 int num_ef_slots,
                 bool disable_ef = false,
                 bool preserve_state = false,
                 bool rescan_labels = true,
                 const Dataset* full_train_data = nullptr,
                 data_size_t full_num_data = -1,
                 const Metadata* label_meta = nullptr,
                 const uint8_t* row_mult = nullptr,
                 data_size_t row_mult_len = 0) {
    const bool new_fixedpoint = (config->ResolvedQuantMode() == QuantMode::kFixedPoint);
    const bool new_stochastic = new_fixedpoint ? false : config->stochastic_rounding;
    if (rescan_labels || !configured_) {
      rare_binary_labels_ = -1;
      logged_rare_distributed_ = false;
    }
    const bool is_binary_single =
        (config->num_class <= 1 && config->objective == std::string("binary"));
    const bool is_distributed = (Network::num_machines() > 1) || (config->num_machines > 1);
    const Dataset* count_data = (full_train_data != nullptr) ? full_train_data : train_data;
    const data_size_t count_num = (full_train_data != nullptr)
                                      ? ((full_num_data >= 0) ? full_num_data : full_train_data->num_data())
                                      : num_data;
    const Metadata* count_meta = (label_meta != nullptr)
                                     ? label_meta
                                     : (count_data != nullptr ? &count_data->metadata() : nullptr);
    if (new_fixedpoint && is_binary_single && rare_binary_labels_ < 0) {
      rare_binary_labels_ =
          (count_meta != nullptr && IsRareBinaryLabels(*count_meta, count_num, row_mult, row_mult_len)) ? 1 : 0;
    }
    if (new_fixedpoint && is_binary_single && is_distributed && rare_binary_labels_ == 1 &&
        !logged_rare_distributed_) {
      Log::Info("rare binary class detected in distributed training (num_machines=%d): "
                "automatic rare-class fixedpoint override is disabled; set "
                "quant_bins=256, quant_train_renew_leaf=true, and robust_scale:off "
                "explicitly if needed.",
                std::max(Network::num_machines(), config->num_machines));
      logged_rare_distributed_ = true;
    }
    const bool rare_binary_fixedpoint =
        new_fixedpoint && is_binary_single && !is_distributed && (rare_binary_labels_ == 1);
    bool rare_bins_override = false;
    const int new_bins = ResolveEffectiveQuantBins(
        config, train_data, num_data, is_constant_hessian, rare_binary_fixedpoint,
        count_meta, count_num, row_mult, row_mult_len, &rare_bins_override);
    const FalcataPlan plan = FalcataPlan::FromConfig(*config);
    constexpr int kRobustScaleMaxBins = 256;
    // Match CUDA's robust-scale gate: only coarse fixedpoint on single-output objectives
    // (multiclass softmax gradients are bounded & bimodal, so clipping drops informative signal).
    // On rare binary data (minority class <= 10% of rows with weight > 0), disable robust_scale
    // and enable leaf renewal unless those settings were passed explicitly.
    const bool auto_disable_robust_scale = rare_binary_fixedpoint && !plan.robust_scale_explicit;
    const bool rare_robust_override = auto_disable_robust_scale && plan.robust_scale &&
                                      new_bins <= kRobustScaleMaxBins && config->num_class <= 1;
    const bool new_robust_scale = new_fixedpoint && plan.robust_scale && !auto_disable_robust_scale &&
                                  new_bins <= kRobustScaleMaxBins && config->num_class <= 1;
    const bool rare_renew_override = rare_binary_fixedpoint && config->quant_train_renew_leaf_from_auto;
    const bool new_renew_leaf = config->quant_train_renew_leaf || rare_renew_override;
    rare_override_active_ = rare_bins_override || rare_robust_override || rare_renew_override;
    const uint32_t new_seed = static_cast<uint32_t>(config->seed);
    const bool new_ef = new_fixedpoint && plan.quant_ef && !disable_ef;
    const int new_slots = std::max(1, num_ef_slots);
    const size_t needed = static_cast<size_t>(new_slots) * static_cast<size_t>(num_data) * 2;
    const bool state_compatible = preserve_state &&
                                  configured_ &&
                                  (fixedpoint_ == new_fixedpoint) &&
                                  (robust_scale_ == new_robust_scale) &&
                                  (num_grad_quant_bins_ == new_bins) &&
                                  (num_data_ == num_data) &&
                                  (ef_num_slots_ == new_slots) &&
                                  (error_feedback_ == new_ef) &&
                                  (!new_ef || ef_residuals_.size() == needed);
    fixedpoint_ = new_fixedpoint;
    stochastic_rounding_ = new_stochastic;
    robust_scale_ = new_robust_scale;
    renew_leaf_ = new_renew_leaf;
    num_grad_quant_bins_ = new_bins;
    random_seed_ = new_seed;
    error_feedback_ = new_ef;
    ef_num_slots_ = new_slots;
    num_data_ = num_data;
    configured_ = true;
    if (!preserve_state) {
      iter_ = 0;
    }
    if (error_feedback_) {
      if (!state_compatible) {
        ef_residuals_.assign(needed, static_cast<int8_t>(0));
      }
    } else {
      ef_residuals_.clear();
    }
  }

  void ResetForNewData(const Config* config,
                       const Dataset* train_data,
                       data_size_t num_data,
                       bool is_constant_hessian,
                       int num_ef_slots,
                       bool disable_ef = false) {
    Configure(config, train_data, num_data, is_constant_hessian, num_ef_slots, disable_ef,
              /*preserve_state=*/false);
  }

  /*!
   * \brief Discretize one (gradients, hessians) plane of length num_data and write
   *        dequantized values to out_grad and (unless copy_hess) out_hess.
   *        Advances iter_ by 1 (matching CUDAGradientDiscretizer::DiscretizeGradientsForPlane).
   *        When ef_slot_id >= 0, error-feedback residuals are indexed by ef_slot_id % ef_num_slots_
   *        instead of iter_ % ef_num_slots_ so skipped multiclass classes never mix slots.
   */
  void DiscretizePlane(data_size_t num_data,
                       const score_t* input_gradients,
                       const score_t* input_hessians,
                       const data_size_t* inbag_indices,
                       data_size_t inbag_count,
                       bool const_hess,
                       bool copy_hess,
                       score_t* out_grad,
                       score_t* out_hess,
                       int ef_slot_id = -1,
                       bool dequantize_hess = true) {
    last_hess_dequant_ = 0.0;
    if (num_data <= 0) {
      ++iter_;
      return;
    }
    const int num_threads = OMP_NUM_THREADS();
    // When inbag_indices != nullptr and inbag_count == 0 (empty bag), active_subset is true
    // so ef_inbag_mask_ is all-zero and no row updates error-feedback state (matching CUDA).
    const bool active_subset = (inbag_indices != nullptr && inbag_count < num_data);
    const int bins = num_grad_quant_bins_;
    const int half_bins = std::max(1, bins / 2);

    // 1. Reduce global min/max across all num_data rows (matching ReduceMinMaxKernel + ReduceBlockMinMaxKernel).
    // Use per-thread scratch instead of OpenMP 3.1 min/max reduction clauses for MSVC OpenMP 2.0 compatibility.
    score_t grad_min = kMaxScore;
    score_t grad_max = kMinScore;
    score_t hess_min = kMaxScore;
    score_t hess_max = kMinScore;
    bool has_nonfinite = false;
    if (const_hess) {
      const score_t h0 = input_hessians[0];
      if (!std::isfinite(static_cast<double>(h0))) {
        has_nonfinite = true;
      }
      hess_min = h0;
      hess_max = h0;
      if (num_threads <= 1 || num_data < 4096) {
        for (data_size_t i = 0; i < num_data; ++i) {
          const score_t g = input_gradients[i];
          if (!std::isfinite(static_cast<double>(g))) {
            has_nonfinite = true;
          }
          if (g < grad_min) grad_min = g;
          if (g > grad_max) grad_max = g;
        }
      } else {
        std::vector<score_t> t_gmin(static_cast<size_t>(num_threads), kMaxScore);
        std::vector<score_t> t_gmax(static_cast<size_t>(num_threads), kMinScore);
        std::vector<uint8_t> t_nf(static_cast<size_t>(num_threads), 0u);
#pragma omp parallel num_threads(num_threads)
        {
          const int tid = omp_get_thread_num();
          score_t lgmin = kMaxScore;
          score_t lgmax = kMinScore;
          uint8_t lnf = 0u;
#pragma omp for schedule(static)
          for (data_size_t i = 0; i < num_data; ++i) {
            const score_t g = input_gradients[i];
            if (!std::isfinite(static_cast<double>(g))) {
              lnf = 1u;
            }
            if (g < lgmin) lgmin = g;
            if (g > lgmax) lgmax = g;
          }
          t_gmin[static_cast<size_t>(tid)] = lgmin;
          t_gmax[static_cast<size_t>(tid)] = lgmax;
          t_nf[static_cast<size_t>(tid)] = lnf;
        }
        for (int t = 0; t < num_threads; ++t) {
          if (t_gmin[static_cast<size_t>(t)] < grad_min) grad_min = t_gmin[static_cast<size_t>(t)];
          if (t_gmax[static_cast<size_t>(t)] > grad_max) grad_max = t_gmax[static_cast<size_t>(t)];
          if (t_nf[static_cast<size_t>(t)] != 0u) has_nonfinite = true;
        }
      }
    } else {
      if (num_threads <= 1 || num_data < 4096) {
        for (data_size_t i = 0; i < num_data; ++i) {
          const score_t g = input_gradients[i];
          const score_t h = input_hessians[i];
          if (!std::isfinite(static_cast<double>(g)) || !std::isfinite(static_cast<double>(h))) {
            has_nonfinite = true;
          }
          if (g < grad_min) grad_min = g;
          if (g > grad_max) grad_max = g;
          if (h < hess_min) hess_min = h;
          if (h > hess_max) hess_max = h;
        }
      } else {
        std::vector<score_t> t_gmin(static_cast<size_t>(num_threads), kMaxScore);
        std::vector<score_t> t_gmax(static_cast<size_t>(num_threads), kMinScore);
        std::vector<score_t> t_hmin(static_cast<size_t>(num_threads), kMaxScore);
        std::vector<score_t> t_hmax(static_cast<size_t>(num_threads), kMinScore);
        std::vector<uint8_t> t_nf(static_cast<size_t>(num_threads), 0u);
#pragma omp parallel num_threads(num_threads)
        {
          const int tid = omp_get_thread_num();
          score_t lgmin = kMaxScore;
          score_t lgmax = kMinScore;
          score_t lhmin = kMaxScore;
          score_t lhmax = kMinScore;
          uint8_t lnf = 0u;
#pragma omp for schedule(static)
          for (data_size_t i = 0; i < num_data; ++i) {
            const score_t g = input_gradients[i];
            const score_t h = input_hessians[i];
            if (!std::isfinite(static_cast<double>(g)) || !std::isfinite(static_cast<double>(h))) {
              lnf = 1u;
            }
            if (g < lgmin) lgmin = g;
            if (g > lgmax) lgmax = g;
            if (h < lhmin) lhmin = h;
            if (h > lhmax) lhmax = h;
          }
          t_gmin[static_cast<size_t>(tid)] = lgmin;
          t_gmax[static_cast<size_t>(tid)] = lgmax;
          t_hmin[static_cast<size_t>(tid)] = lhmin;
          t_hmax[static_cast<size_t>(tid)] = lhmax;
          t_nf[static_cast<size_t>(tid)] = lnf;
        }
        for (int t = 0; t < num_threads; ++t) {
          if (t_gmin[static_cast<size_t>(t)] < grad_min) grad_min = t_gmin[static_cast<size_t>(t)];
          if (t_gmax[static_cast<size_t>(t)] > grad_max) grad_max = t_gmax[static_cast<size_t>(t)];
          if (t_hmin[static_cast<size_t>(t)] < hess_min) hess_min = t_hmin[static_cast<size_t>(t)];
          if (t_hmax[static_cast<size_t>(t)] > hess_max) hess_max = t_hmax[static_cast<size_t>(t)];
          if (t_nf[static_cast<size_t>(t)] != 0u) has_nonfinite = true;
        }
      }
    }
    if (has_nonfinite) {
      Log::Fatal("CPU quantized gradient training encountered non-finite (NaN/Inf) gradients or hessians.");
    }

    const score_t grad_abs_max = std::max(std::fabs(grad_min), std::fabs(grad_max));
    const score_t hess_abs_max = std::max(std::fabs(hess_min), std::fabs(hess_max));
    score_t grad_dequant = grad_abs_max / static_cast<score_t>(half_bins);
    score_t grad_scale = (grad_dequant == static_cast<score_t>(0.0f))
                             ? static_cast<score_t>(0.0f)
                             : (static_cast<score_t>(1.0f) / grad_dequant);
    score_t hess_dequant = hess_abs_max / static_cast<score_t>(bins);
    score_t hess_scale = (hess_dequant == static_cast<score_t>(0.0f))
                             ? static_cast<score_t>(0.0f)
                             : (static_cast<score_t>(1.0f) / hess_dequant);
    if (!std::isfinite(static_cast<double>(grad_scale)) || !std::isfinite(static_cast<double>(hess_scale))) {
      Log::Fatal("CPU quantized gradient training produced non-finite quantization scale "
                 "(grad_abs_max=%g, hess_abs_max=%g).",
                 static_cast<double>(grad_abs_max), static_cast<double>(hess_abs_max));
    }

    // 2. Gap-gated outlier-robust gradient scale (fixedpoint mode, mirroring CUDA).
    if (robust_scale_ && grad_abs_max > static_cast<score_t>(0.0f)) {
      const score_t recovered_abs_max = grad_dequant * static_cast<score_t>(half_bins);
      const data_size_t robust_n = active_subset ? inbag_count : num_data;
      std::vector<uint32_t> mag_hist(static_cast<size_t>(kNumMagBuckets), 0u);
      if (recovered_abs_max > static_cast<score_t>(0.0f) && robust_n > 0) {
        if (num_threads <= 1 || robust_n < 8192) {
          for (data_size_t pos = 0; pos < robust_n; ++pos) {
            const data_size_t idx = active_subset ? inbag_indices[pos] : pos;
            const score_t g = std::fabs(input_gradients[idx]);
            if (g > static_cast<score_t>(0.0f)) {
              const float frac = static_cast<float>(g / recovered_abs_max);
              int bucket = kNumMagBuckets - 1;
              if (frac > 0.0f && std::isfinite(frac)) {
                const float raw_b = std::floor(-std::log2(frac) * kMagBucketsPerOctave);
                if (raw_b <= 0.0f) {
                  bucket = 0;
                } else if (raw_b < static_cast<float>(kNumMagBuckets)) {
                  bucket = static_cast<int>(raw_b);
                }
              }
              ++mag_hist[static_cast<size_t>(bucket)];
            }
          }
        } else {
          std::vector<std::vector<uint32_t>> thread_hists(
              static_cast<size_t>(num_threads), std::vector<uint32_t>(static_cast<size_t>(kNumMagBuckets), 0u));
#pragma omp parallel num_threads(num_threads)
          {
            const int tid = omp_get_thread_num();
            uint32_t* local = thread_hists[static_cast<size_t>(tid)].data();
#pragma omp for schedule(static)
            for (data_size_t pos = 0; pos < robust_n; ++pos) {
              const data_size_t idx = active_subset ? inbag_indices[pos] : pos;
              const score_t g = std::fabs(input_gradients[idx]);
              if (g > static_cast<score_t>(0.0f)) {
                const float frac = static_cast<float>(g / recovered_abs_max);
                int bucket = kNumMagBuckets - 1;
                if (frac > 0.0f && std::isfinite(frac)) {
                  const float raw_b = std::floor(-std::log2(frac) * kMagBucketsPerOctave);
                  if (raw_b <= 0.0f) {
                    bucket = 0;
                  } else if (raw_b < static_cast<float>(kNumMagBuckets)) {
                    bucket = static_cast<int>(raw_b);
                  }
                }
                ++local[bucket];
              }
            }
          }
          for (int t = 0; t < num_threads; ++t) {
            const auto& th = thread_hists[static_cast<size_t>(t)];
            for (int b = 0; b < kNumMagBuckets; ++b) {
              mag_hist[static_cast<size_t>(b)] += th[static_cast<size_t>(b)];
            }
          }
        }
        const uint32_t max_outliers =
            static_cast<uint32_t>(kMaxOutlierFraction * static_cast<double>(robust_n));
        uint32_t outlier_cum = 0u;
        bool seen_nonempty = false;
        int gap_run = 0;
        int bulk_top_bucket = -1;
        for (int b = 0; b < kNumMagBuckets; ++b) {
          const uint32_t c = mag_hist[static_cast<size_t>(b)];
          if (c == 0u) {
            if (seen_nonempty) {
              ++gap_run;
            }
          } else {
            if (seen_nonempty && gap_run >= kMinGapBuckets && outlier_cum <= max_outliers) {
              bulk_top_bucket = b;
              break;
            }
            seen_nonempty = true;
            gap_run = 0;
            outlier_cum += c;
            if (outlier_cum > max_outliers) {
              break;
            }
          }
        }
        if (bulk_top_bucket >= 0) {
          const score_t anchor = recovered_abs_max *
              static_cast<score_t>(std::exp2(-static_cast<float>(bulk_top_bucket) / kMagBucketsPerOctave));
          if (anchor > static_cast<score_t>(0.0f) && anchor <= recovered_abs_max) {
            const score_t cand_dequant = anchor / static_cast<score_t>(half_bins);
            const score_t cand_scale = static_cast<score_t>(1.0f) / cand_dequant;
            if (std::isfinite(static_cast<double>(cand_scale))) {
              grad_dequant = cand_dequant;
              grad_scale = cand_scale;
            }
          }
        }
      }
    }

    last_hess_dequant_ = static_cast<double>(hess_dequant);

    // 3. Prepare error-feedback slot & in-bag mask.
    int8_t* ef_slot = nullptr;
    const uint8_t* ef_mask = nullptr;
    if (error_feedback_) {
      const size_t needed = static_cast<size_t>(ef_num_slots_) * static_cast<size_t>(num_data) * 2;
      if (ef_residuals_.size() != needed) {
        ef_residuals_.assign(needed, static_cast<int8_t>(0));
      }
      const size_t slot_idx = (ef_slot_id >= 0)
                                  ? (static_cast<size_t>(ef_slot_id) % static_cast<size_t>(ef_num_slots_))
                                  : (static_cast<size_t>(iter_) % static_cast<size_t>(ef_num_slots_));
      ef_slot = ef_residuals_.data() + slot_idx * static_cast<size_t>(num_data) * 2;
      if (active_subset) {
        ef_inbag_mask_.assign(static_cast<size_t>(num_data), static_cast<uint8_t>(0u));
        for (data_size_t pos = 0; pos < inbag_count; ++pos) {
          ef_inbag_mask_[static_cast<size_t>(inbag_indices[pos])] = static_cast<uint8_t>(1u);
        }
        ef_mask = ef_inbag_mask_.data();
      }
    }

    // 4. Per-row quantization + dequantization.
    const int16_t clamp_max = static_cast<int16_t>(half_bins);
    const uint32_t cur_iter = static_cast<uint32_t>(iter_);
    const uint32_t seed = random_seed_;
    const bool do_stochastic = stochastic_rounding_;
    const bool do_clamp = robust_scale_;
    const score_t const_hess_val = const_hess ? input_hessians[0] : static_cast<score_t>(0.0f);

#pragma omp parallel for num_threads(num_threads) schedule(static, 512) if (num_data >= 4096)
    for (data_size_t i = 0; i < num_data; ++i) {
      const size_t ui = static_cast<size_t>(i);
      const size_t ef_off = ui * 2;
      int16_t q = 0;
      int16_t qh = 0;
      const score_t g = input_gradients[ui];
      const score_t h = const_hess ? const_hess_val : input_hessians[ui];
      if (do_stochastic) {
        const Uint4 rnd = Philox4x32_10(
            {static_cast<uint32_t>(i), cur_iter, 0x9E3779B9u, 0xBB67AE85u},
            {seed, seed ^ 0x85EBCA6Bu});
        const float g_rnd = PhiloxUniform(rnd.x);
        const float h_rnd = PhiloxUniform(rnd.y);
        const float q_f = (g > static_cast<score_t>(0.0f))
                              ? std::fma(static_cast<float>(g), static_cast<float>(grad_scale), g_rnd)
                              : std::fma(static_cast<float>(g), static_cast<float>(grad_scale), -g_rnd);
        q = static_cast<int16_t>(std::fmin(std::fmax(q_f, -32767.0f), 32767.0f));
        if (!copy_hess) {
          const float qh_f = std::fma(static_cast<float>(h), static_cast<float>(hess_scale), h_rnd);
          qh = static_cast<int16_t>(std::fmin(std::fmax(qh_f, 0.0f), 32767.0f));
        }
      } else {
        const score_t gv = g * grad_scale;
        const score_t hv = h * hess_scale;
        const bool ef_active = (ef_slot != nullptr) && (ef_mask == nullptr || ef_mask[ui] != 0u);
        score_t ge = static_cast<score_t>(0.0f);
        score_t he = static_cast<score_t>(0.0f);
        score_t gphase = static_cast<score_t>(0.0f);
        score_t hphase = static_cast<score_t>(0.0f);
        if (ef_active) {
          he = static_cast<score_t>(ef_slot[ef_off]) * static_cast<score_t>(0.0078125f);
          ge = static_cast<score_t>(ef_slot[ef_off + 1]) * static_cast<score_t>(0.0078125f);
          const Uint4 ph = Philox4x32_10(
              {static_cast<uint32_t>(i), 0x243F6A88u, 0x85A308D3u, 0x13198A2Eu},
              {seed, seed ^ 0xC2B2AE35u});
          gphase = static_cast<score_t>(PhiloxUniform(ph.x) - 0.5f);
          hphase = static_cast<score_t>(PhiloxUniform(ph.y) - 0.5f);
        }
        const score_t gx = gv + ge + gphase;
        const double q_d = (gx > static_cast<score_t>(0.0f)) ? (static_cast<double>(gx) + 0.5)
                                                            : (static_cast<double>(gx) - 0.5);
        q = static_cast<int16_t>(std::fmin(std::fmax(q_d, -32767.0), 32767.0));
        if (!copy_hess) {
          const score_t hx = hv + he + hphase;
          qh = (hx > static_cast<score_t>(0.0f))
                   ? static_cast<int16_t>(std::fmin(static_cast<double>(hx) + 0.5, 32767.0))
                   : static_cast<int16_t>(0);
        }
        if (ef_active) {
          const float fg = static_cast<float>((gv + ge) - static_cast<score_t>(q)) * 128.0f;
          int rg = static_cast<int>(std::lrintf(std::fmin(std::fmax(fg, -127.0f), 127.0f)));
          rg = std::max(-127, std::min(127, rg));
          if (!copy_hess) {
            const float fh = static_cast<float>((hv + he) - static_cast<score_t>(qh)) * 128.0f;
            int rh = static_cast<int>(std::lrintf(std::fmin(std::fmax(fh, -127.0f), 127.0f)));
            rh = std::max(-127, std::min(127, rh));
            ef_slot[ef_off] = static_cast<int8_t>(rh);
          }
          ef_slot[ef_off + 1] = static_cast<int8_t>(rg);
        }
        if (do_clamp) {
          if (q > clamp_max) {
            q = clamp_max;
          } else if (q < static_cast<int16_t>(-clamp_max)) {
            q = static_cast<int16_t>(-clamp_max);
          }
        }
      }
      out_grad[ui] = static_cast<score_t>(static_cast<double>(q) * static_cast<double>(grad_dequant));
      if (!copy_hess && out_hess != nullptr) {
        out_hess[ui] = dequantize_hess
            ? static_cast<score_t>(static_cast<double>(qh) * static_cast<double>(hess_dequant))
            : static_cast<score_t>(qh);
      }
    }

    ++iter_;
  }

  int effective_quant_bins() const { return num_grad_quant_bins_; }
  bool is_fixedpoint() const { return fixedpoint_; }
  int num_ef_slots() const { return ef_num_slots_; }
  bool robust_scale() const { return robust_scale_; }
  bool renew_leaf() const { return renew_leaf_; }
  bool rare_override_active() const { return rare_override_active_; }
  bool rare_binary_cache_invalid() const { return rare_binary_labels_ < 0; }
  double last_hess_dequant() const { return last_hess_dequant_; }

 private:
  bool configured_ = false;
  bool fixedpoint_ = false;
  bool stochastic_rounding_ = true;
  bool robust_scale_ = false;
  bool renew_leaf_ = false;
  bool rare_override_active_ = false;
  // Lazy cache of label/weight rarity only (-1 = unknown/invalidated, 0 = not rare, 1 = rare).
  int8_t rare_binary_labels_ = -1;
  bool logged_rare_distributed_ = false;
  bool error_feedback_ = false;
  int num_grad_quant_bins_ = 4;
  int ef_num_slots_ = 1;
  uint32_t random_seed_ = 0;
  data_size_t num_data_ = 0;
  int iter_ = 0;
  double last_hess_dequant_ = 0.0;
  std::vector<int8_t> ef_residuals_;
  std::vector<uint8_t> ef_inbag_mask_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_CPU_GRADIENT_DISCRETIZER_HPP_
