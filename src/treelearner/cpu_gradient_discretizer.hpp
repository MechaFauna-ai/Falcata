/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_CPU_GRADIENT_DISCRETIZER_HPP_
#define FALCATA_SRC_TREELEARNER_CPU_GRADIENT_DISCRETIZER_HPP_

#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/falcata_plan.h>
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

namespace Falcata {

/*!
 * \brief CPU gradient & hessian discretizer mirroring CUDAGradientDiscretizer
 *        (Philox4x32-10 stochastic rounding, gap-gated log2-magnitude outlier-robust
 *        scale + clamping, and per-slot in-bag error feedback with subtractive Philox
 *        dither for quant_mode=fixedpoint).
 *
 * Outputs dequantized host buffers (q * grad_scale, qh * hess_scale) so SerialTreeLearner
 * can run its exact FP64 histogram & split-finding pipeline with exact row counts, zero
 * packed-integer overflow, and full feature compatibility (categoricals, missing values,
 * sparse/dense/multi-val, oblivious, vector_leaf, monotone constraints, CEGB).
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
                                              bool is_constant_hessian) {
    int eff_bins = config->num_grad_quant_bins;
    const bool fixedpoint = (config->ResolvedQuantMode() == QuantMode::kFixedPoint);
    if (!config->use_quantized_grad || fixedpoint || !config->quant_bins_from_auto) {
      return eff_bins;
    }
    const int64_t depth_leaf_cap = (config->max_depth > 0 && config->max_depth < 31)
                                       ? (1LL << config->max_depth)
                                       : std::numeric_limits<int64_t>::max();
    const int64_t effective_leaves = std::min<int64_t>(config->num_leaves, depth_leaf_cap);
    const data_size_t rows_per_leaf = static_cast<data_size_t>(
        num_data / std::max<int64_t>(1, effective_leaves));
    constexpr data_size_t kSmallLeafRows = 4096;
    constexpr data_size_t kMinRowsForRaise = 100000;
    bool extreme_imbalance = false;
    if (config->objective == std::string("binary") && train_data != nullptr &&
        train_data->metadata().label() != nullptr) {
      const label_t* labels = train_data->metadata().label();
      data_size_t pos = 0;
      for (data_size_t i = 0; i < num_data; ++i) {
        pos += (labels[i] > 0);
      }
      const data_size_t minority = std::min(pos, num_data - pos);
      extreme_imbalance = (minority == 0) ||
                          (static_cast<int64_t>(num_data - minority) >= 50LL * minority);
    }
    const bool multiclass = (config->num_class > 1);
    if (num_data >= kMinRowsForRaise && rows_per_leaf < kSmallLeafRows &&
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
    return eff_bins;
  }

  void Configure(const Config* config,
                 const Dataset* train_data,
                 data_size_t num_data,
                 bool is_constant_hessian,
                 int num_ef_slots,
                 bool disable_ef = false) {
    fixedpoint_ = (config->ResolvedQuantMode() == QuantMode::kFixedPoint);
    stochastic_rounding_ = fixedpoint_ ? false : config->stochastic_rounding;
    robust_scale_ = fixedpoint_;
    num_grad_quant_bins_ = ResolveEffectiveQuantBins(config, train_data, num_data, is_constant_hessian);
    random_seed_ = static_cast<uint32_t>(config->seed);
    error_feedback_ = fixedpoint_ && FalcataPlan::Get().quant_ef && !disable_ef;
    ef_num_slots_ = std::max(1, num_ef_slots);
    num_data_ = num_data;
    iter_ = 0;
    if (error_feedback_) {
      ef_residuals_.assign(static_cast<size_t>(ef_num_slots_) * static_cast<size_t>(num_data_) * 2,
                           static_cast<int8_t>(0));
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
    Configure(config, train_data, num_data, is_constant_hessian, num_ef_slots, disable_ef);
  }

  /*!
   * \brief Discretize one (gradients, hessians) plane of length num_data and write
   *        dequantized values to out_grad and (unless copy_hess) out_hess.
   *        Advances iter_ by 1 (matching CUDAGradientDiscretizer::DiscretizeGradientsForPlane).
   */
  void DiscretizePlane(data_size_t num_data,
                       const score_t* input_gradients,
                       const score_t* input_hessians,
                       const data_size_t* inbag_indices,
                       data_size_t inbag_count,
                       bool const_hess,
                       bool copy_hess,
                       score_t* out_grad,
                       score_t* out_hess) {
    if (num_data <= 0) {
      ++iter_;
      return;
    }
    const int num_threads = OMP_NUM_THREADS();
    const bool active_subset = (inbag_indices != nullptr && inbag_count > 0 && inbag_count < num_data);
    const int bins = num_grad_quant_bins_;
    const int half_bins = std::max(1, bins / 2);

    // 1. Reduce global min/max across all num_data rows (matching ReduceMinMaxKernel + ReduceBlockMinMaxKernel).
    score_t grad_min = kMaxScore;
    score_t grad_max = kMinScore;
    score_t hess_min = kMaxScore;
    score_t hess_max = kMinScore;
    if (const_hess) {
      const score_t h0 = input_hessians[0];
      hess_min = h0;
      hess_max = h0;
#pragma omp parallel for num_threads(num_threads) schedule(static) reduction(min:grad_min) reduction(max:grad_max) if (num_data >= 4096)
      for (data_size_t i = 0; i < num_data; ++i) {
        const score_t g = input_gradients[i];
        if (g < grad_min) grad_min = g;
        if (g > grad_max) grad_max = g;
      }
    } else {
#pragma omp parallel for num_threads(num_threads) schedule(static) reduction(min:grad_min, hess_min) reduction(max:grad_max, hess_max) if (num_data >= 4096)
      for (data_size_t i = 0; i < num_data; ++i) {
        const score_t g = input_gradients[i];
        const score_t h = input_hessians[i];
        if (g < grad_min) grad_min = g;
        if (g > grad_max) grad_max = g;
        if (h < hess_min) hess_min = h;
        if (h > hess_max) hess_max = h;
      }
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

    // 2. Gap-gated outlier-robust gradient scale (fixedpoint mode, bit-identical to CUDA).
    if (robust_scale_ && grad_abs_max > static_cast<score_t>(0.0f)) {
      const score_t recovered_abs_max = grad_dequant * static_cast<score_t>(half_bins);
      const data_size_t robust_n = active_subset ? inbag_count : num_data;
      std::vector<uint32_t> mag_hist(static_cast<size_t>(kNumMagBuckets), 0u);
      if (recovered_abs_max > static_cast<score_t>(0.0f)) {
        if (num_threads <= 1 || robust_n < 8192) {
          for (data_size_t pos = 0; pos < robust_n; ++pos) {
            const data_size_t idx = active_subset ? inbag_indices[pos] : pos;
            const score_t g = std::fabs(input_gradients[idx]);
            if (g > static_cast<score_t>(0.0f)) {
              const float frac = static_cast<float>(g / recovered_abs_max);
              int bucket = static_cast<int>(std::floor(-std::log2(frac) * kMagBucketsPerOctave));
              if (bucket < 0) bucket = 0;
              if (bucket >= kNumMagBuckets) bucket = kNumMagBuckets - 1;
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
                int bucket = static_cast<int>(std::floor(-std::log2(frac) * kMagBucketsPerOctave));
                if (bucket < 0) bucket = 0;
                if (bucket >= kNumMagBuckets) bucket = kNumMagBuckets - 1;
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
            grad_dequant = anchor / static_cast<score_t>(half_bins);
            grad_scale = static_cast<score_t>(1.0f) / grad_dequant;
          }
        }
      }
    }

    // 3. Prepare error-feedback slot & in-bag mask.
    int8_t* ef_slot = nullptr;
    const uint8_t* ef_mask = nullptr;
    if (error_feedback_) {
      const size_t needed = static_cast<size_t>(ef_num_slots_) * static_cast<size_t>(num_data) * 2;
      if (ef_residuals_.size() != needed) {
        ef_residuals_.assign(needed, static_cast<int8_t>(0));
      }
      ef_slot = ef_residuals_.data() +
                static_cast<size_t>(iter_ % ef_num_slots_) * static_cast<size_t>(num_data) * 2;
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
      int16_t q = 0;
      int16_t qh = 0;
      const score_t g = input_gradients[i];
      const score_t h = const_hess ? const_hess_val : input_hessians[i];
      if (do_stochastic) {
        const Uint4 rnd = Philox4x32_10(
            {static_cast<uint32_t>(i), cur_iter, 0x9E3779B9u, 0xBB67AE85u},
            {seed, seed ^ 0x85EBCA6Bu});
        const float g_rnd = PhiloxUniform(rnd.x);
        const float h_rnd = PhiloxUniform(rnd.y);
        const float q_f = (g > static_cast<score_t>(0.0f))
                              ? std::fma(static_cast<float>(g), static_cast<float>(grad_scale), g_rnd)
                              : std::fma(static_cast<float>(g), static_cast<float>(grad_scale), -g_rnd);
        q = static_cast<int16_t>(std::min(std::max(q_f, -32767.0f), 32767.0f));
        if (!copy_hess) {
          const float qh_f = std::fma(static_cast<float>(h), static_cast<float>(hess_scale), h_rnd);
          qh = static_cast<int16_t>(std::min(std::max(qh_f, 0.0f), 32767.0f));
        }
      } else {
        const score_t gv = g * grad_scale;
        const score_t hv = h * hess_scale;
        const bool ef_active = (ef_slot != nullptr) && (ef_mask == nullptr || ef_mask[i] != 0u);
        score_t ge = static_cast<score_t>(0.0f);
        score_t he = static_cast<score_t>(0.0f);
        score_t gphase = static_cast<score_t>(0.0f);
        score_t hphase = static_cast<score_t>(0.0f);
        if (ef_active) {
          he = static_cast<score_t>(ef_slot[2 * i]) * static_cast<score_t>(0.0078125f);
          ge = static_cast<score_t>(ef_slot[2 * i + 1]) * static_cast<score_t>(0.0078125f);
          const Uint4 ph = Philox4x32_10(
              {static_cast<uint32_t>(i), 0x243F6A88u, 0x85A308D3u, 0x13198A2Eu},
              {seed, seed ^ 0xC2B2AE35u});
          gphase = static_cast<score_t>(PhiloxUniform(ph.x) - 0.5f);
          hphase = static_cast<score_t>(PhiloxUniform(ph.y) - 0.5f);
        }
        const score_t gx = gv + ge + gphase;
        const double q_d = (gx > static_cast<score_t>(0.0f)) ? (static_cast<double>(gx) + 0.5)
                                                            : (static_cast<double>(gx) - 0.5);
        q = static_cast<int16_t>(std::min(std::max(q_d, -32767.0), 32767.0));
        if (!copy_hess) {
          const score_t hx = hv + he + hphase;
          qh = (hx > static_cast<score_t>(0.0f))
                   ? static_cast<int16_t>(std::min(static_cast<double>(hx) + 0.5, 32767.0))
                   : static_cast<int16_t>(0);
        }
        if (ef_active) {
          int rg = static_cast<int>(std::lrintf(static_cast<float>((gv + ge) - static_cast<score_t>(q)) * 128.0f));
          rg = std::max(-127, std::min(127, rg));
          if (!copy_hess) {
            int rh = static_cast<int>(std::lrintf(static_cast<float>((hv + he) - static_cast<score_t>(qh)) * 128.0f));
            rh = std::max(-127, std::min(127, rh));
            ef_slot[2 * i] = static_cast<int8_t>(rh);
          }
          ef_slot[2 * i + 1] = static_cast<int8_t>(rg);
        }
        if (do_clamp) {
          if (q > clamp_max) {
            q = clamp_max;
          } else if (q < static_cast<int16_t>(-clamp_max)) {
            q = static_cast<int16_t>(-clamp_max);
          }
        }
      }
      out_grad[i] = static_cast<score_t>(static_cast<double>(q) * static_cast<double>(grad_dequant));
      if (!copy_hess && out_hess != nullptr) {
        out_hess[i] = static_cast<score_t>(static_cast<double>(qh) * static_cast<double>(hess_dequant));
      }
    }

    ++iter_;
  }

  int effective_quant_bins() const { return num_grad_quant_bins_; }
  bool is_fixedpoint() const { return fixedpoint_; }

 private:
  bool fixedpoint_ = false;
  bool stochastic_rounding_ = true;
  bool robust_scale_ = false;
  bool error_feedback_ = false;
  int num_grad_quant_bins_ = 4;
  int ef_num_slots_ = 1;
  uint32_t random_seed_ = 0;
  data_size_t num_data_ = 0;
  int iter_ = 0;
  std::vector<int8_t> ef_residuals_;
  std::vector<uint8_t> ef_inbag_mask_;
};

}  // namespace Falcata

#endif  // FALCATA_SRC_TREELEARNER_CPU_GRADIENT_DISCRETIZER_HPP_
