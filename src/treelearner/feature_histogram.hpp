/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef FALCATA_SRC_TREELEARNER_FEATURE_HISTOGRAM_HPP_
#define FALCATA_SRC_TREELEARNER_FEATURE_HISTOGRAM_HPP_

#include <Falcata/bin.h>
#include <Falcata/dataset.h>
#include <Falcata/tree_split_math.h>
#include <Falcata/utils/array_args.h>
#include <Falcata/utils/sse2_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#define FALCATA_FH_USE_SSE2 1
#elif defined(__SSE2__) || (defined(_M_X64) && !defined(_M_ARM64EC)) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define FALCATA_FH_USE_SSE2 1
#elif FALCATA_SSE2_NEON
#define FALCATA_FH_USE_SSE2 1
#else
#define FALCATA_FH_USE_SSE2 0
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#define FALCATA_FH_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define FALCATA_FH_RESTRICT __restrict__
#else
#define FALCATA_FH_RESTRICT
#endif

#include "monotone_constraints.hpp"
#include "split_info.hpp"

namespace Falcata {

class FeatureMetainfo {
 public:
  int num_bin;
  MissingType missing_type;
  int8_t offset = 0;
  uint32_t default_bin;
  int8_t monotone_type = 0;
  double penalty = 1.0;
  /*! \brief pointer of tree config */
  const Config* config;
  /*! \brief Additional L2 regularization ridge (e.g. CPU quantized Hessian ridge in quanta) */
  double extra_l2 = 0.0;
  inline double effective_l2() const { return config->lambda_l2 + extra_l2; }
  BinType bin_type;
  /*! \brief random number generator for extremely randomized trees */
  mutable Random rand;
};
/*!
 * \brief FeatureHistogram is used to construct and store a histogram for a
 * feature.
 */
class FeatureHistogram {
 public:
  FeatureHistogram() { data_ = nullptr; }

  ~FeatureHistogram() {}

  /*! \brief Disable copy */
  FeatureHistogram& operator=(const FeatureHistogram&) = delete;
  /*! \brief Disable copy */
  FeatureHistogram(const FeatureHistogram&) = delete;

  /*!
   * \brief Init the feature histogram
   * \param feature the feature data for this histogram
   * \param min_num_data_one_leaf minimal number of data in one leaf
   */
  void Init(hist_t* data, int16_t* /*data_int16*/, const FeatureMetainfo* meta) {
    meta_ = meta;
    data_ = data;
    ResetFunc();
  }

  /*!
   * \brief Init the feature histogram
   * \param feature the feature data for this histogram
   * \param min_num_data_one_leaf minimal number of data in one leaf
   */
  void Init(hist_t* data, const FeatureMetainfo* meta) {
    meta_ = meta;
    data_ = data;
    ResetFunc();
  }

  /*! \brief Init for FindBestThresholdOccupied only: leaves the full-scan function unset */
  void InitOccupied(hist_t* data, const FeatureMetainfo* meta) {
    meta_ = meta;
    data_ = data;
  }

  void ResetFunc() {
    if (meta_->bin_type == BinType::NumericalBin) {
      FuncForNumrical();
    } else {
      FuncForCategorical();
    }
  }

  hist_t* RawData() { return data_; }
  /*! \brief Move the histogram to other memory; its contents are then undefined */
  void SetRawData(hist_t* data) { data_ = data; }
  const hist_t* RawData() const { return data_; }
  const FeatureMetainfo* meta() const { return meta_; }

  /*!
   * \brief Subtract current histograms with other
   * \param other The histogram that want to subtract
   */
  void Subtract(const FeatureHistogram& other) {
    const int n = (meta_->num_bin - meta_->offset) * 2;
    if (n <= 0) {
      return;
    }
    if (data_ == other.data_) {
      for (int i = 0; i < n; ++i) {
        data_[i] -= other.data_[i];
      }
      return;
    }
    hist_t* FALCATA_FH_RESTRICT dst = data_;
    const hist_t* FALCATA_FH_RESTRICT src = other.data_;
    if constexpr (std::is_same<hist_t, double>::value) {
#if defined(__AVX512F__)
      int i = 0;
      for (; i <= n - 16; i += 16) {
        _mm512_storeu_pd(dst + i, _mm512_sub_pd(_mm512_loadu_pd(dst + i), _mm512_loadu_pd(src + i)));
        _mm512_storeu_pd(dst + i + 8, _mm512_sub_pd(_mm512_loadu_pd(dst + i + 8), _mm512_loadu_pd(src + i + 8)));
      }
      for (; i <= n - 8; i += 8) {
        _mm512_storeu_pd(dst + i, _mm512_sub_pd(_mm512_loadu_pd(dst + i), _mm512_loadu_pd(src + i)));
      }
      for (; i <= n - 4; i += 4) {
        _mm256_storeu_pd(dst + i, _mm256_sub_pd(_mm256_loadu_pd(dst + i), _mm256_loadu_pd(src + i)));
      }
      for (; i <= n - 2; i += 2) {
        _mm_storeu_pd(dst + i, _mm_sub_pd(_mm_loadu_pd(dst + i), _mm_loadu_pd(src + i)));
      }
      for (; i < n; ++i) {
        dst[i] -= src[i];
      }
#elif defined(__AVX2__)
      int i = 0;
      for (; i <= n - 8; i += 8) {
        _mm256_storeu_pd(dst + i, _mm256_sub_pd(_mm256_loadu_pd(dst + i), _mm256_loadu_pd(src + i)));
        _mm256_storeu_pd(dst + i + 4, _mm256_sub_pd(_mm256_loadu_pd(dst + i + 4), _mm256_loadu_pd(src + i + 4)));
      }
      for (; i <= n - 4; i += 4) {
        _mm256_storeu_pd(dst + i, _mm256_sub_pd(_mm256_loadu_pd(dst + i), _mm256_loadu_pd(src + i)));
      }
      for (; i <= n - 2; i += 2) {
        _mm_storeu_pd(dst + i, _mm_sub_pd(_mm_loadu_pd(dst + i), _mm_loadu_pd(src + i)));
      }
      for (; i < n; ++i) {
        dst[i] -= src[i];
      }
#elif FALCATA_FH_USE_SSE2
      int i = 0;
      for (; i <= n - 4; i += 4) {
        _mm_storeu_pd(dst + i, _mm_sub_pd(_mm_loadu_pd(dst + i), _mm_loadu_pd(src + i)));
        _mm_storeu_pd(dst + i + 2, _mm_sub_pd(_mm_loadu_pd(dst + i + 2), _mm_loadu_pd(src + i + 2)));
      }
      for (; i <= n - 2; i += 2) {
        _mm_storeu_pd(dst + i, _mm_sub_pd(_mm_loadu_pd(dst + i), _mm_loadu_pd(src + i)));
      }
      for (; i < n; ++i) {
        dst[i] -= src[i];
      }
#else
      for (int i = 0; i < n; ++i) {
        dst[i] -= src[i];
      }
#endif
    } else {
      for (int i = 0; i < n; ++i) {
        dst[i] -= src[i];
      }
    }
  }

  void FindBestThreshold(double sum_gradient, double sum_hessian,
                         data_size_t num_data,
                         const FeatureConstraint* constraints,
                         double parent_output,
                         SplitInfo* output) {
    output->default_left = true;
    output->gain = kMinScore;
    find_best_threshold_fun_(this, sum_gradient, sum_hessian + 2 * kEpsilon,
                             num_data, constraints, parent_output, output);
    output->gain *= meta_->penalty;
  }

  /*!
   * \brief FindBestThreshold for a numerical feature, visiting only occupied bins (without extra_trees and monotone
   *        constraints). Same result as FindBestThreshold when the skipped bins are zero and min_data_in_leaf >= 1.
   * \param occupied One bit per bin (not shifted by the offset), set where the histogram may be nonzero
   * \param only_splittable Stop at the first admissible split: sets is_splittable() but not the best split
   */
  void FindBestThresholdOccupied(double sum_gradient, double sum_hessian, data_size_t num_data, double parent_output,
                                 const uint64_t* occupied, bool only_splittable, SplitInfo* output);

  /*! \brief Index of the lowest set bit; bits must not be 0 */
  static int LowestBit(uint64_t bits) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long index;  // NOLINT(runtime/int)
    _BitScanForward64(&index, bits);
    return static_cast<int>(index);
#elif defined(_MSC_VER)
    int index = 0;
    for (; (bits & 1) == 0; bits >>= 1) {
      ++index;
    }
    return index;
#else
    return __builtin_ctzll(bits);
#endif
  }

  /*! \brief Index of the highest set bit; bits must not be 0 */
  static int HighestBit(uint64_t bits) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long index;  // NOLINT(runtime/int)
    _BitScanReverse64(&index, bits);
    return static_cast<int>(index);
#elif defined(_MSC_VER)
    int index = 0;
    while ((bits >>= 1) != 0) {
      ++index;
    }
    return index;
#else
    return 63 - __builtin_clzll(bits);
#endif
  }

  void FindBestThresholdLocalImputation(double sum_gradient, double sum_hessian,
                                        data_size_t num_data,
                                        const FeatureConstraint* constraints,
                                        double parent_output,
                                        uint64_t tree_id,
                                        int leaf_id,
                                        int feature_id,
                                        SplitInfo* output) {
    if (meta_->missing_type == MissingType::None ||
        meta_->bin_type != BinType::NumericalBin) {
      FindBestThreshold(sum_gradient, sum_hessian, num_data, constraints, parent_output, output);
      return;
    }
    output->default_left = true;
    output->gain = kMinScore;
    output->monotone_type = meta_->monotone_type;
    is_splittable_ = false;
    if (meta_->num_bin <= 2) {
      return;
    }

    const int num_bin = meta_->num_bin;
    const int offset = meta_->offset;
    const int mbin = (meta_->missing_type == MissingType::Zero)
                         ? static_cast<int>(meta_->default_bin)
                         : (num_bin - 1);
    const double total_g = sum_gradient;
    const double total_h_raw = sum_hessian;
    const double total_h = sum_hessian + 2 * kEpsilon;

    // Reconstruct per-bin (g, h) accounting for omitted bin 0 when offset == 1.
    std::vector<double> bin_g(static_cast<size_t>(num_bin), 0.0);
    std::vector<double> bin_h(static_cast<size_t>(num_bin), 0.0);
    double stored_g = 0.0;
    double stored_h = 0.0;
    for (int b = offset; b < num_bin; ++b) {
      const double g = GET_GRAD(data_, b - offset);
      const double h = GET_HESS(data_, b - offset);
      bin_g[static_cast<size_t>(b)] = g;
      bin_h[static_cast<size_t>(b)] = h;
      stored_g += g;
      stored_h += h;
    }
    if (offset == 1) {
      bin_g[0] = total_g - stored_g;
      bin_h[0] = std::max(0.0, total_h_raw - stored_h);
    }

    const double empty_h = std::max(static_cast<double>(kEpsilon), total_h_raw * 1e-11);
    const double mg = bin_g[static_cast<size_t>(mbin)];
    const double mh = bin_h[static_cast<size_t>(mbin)];
    double obs_h = 0.0;
    double weighted_bin_sum = 0.0;
    int first_obs_bin = -1;
    int last_obs_bin = -1;
    for (int b = 0; b < num_bin; ++b) {
      if (b == mbin) continue;
      const double hb = bin_h[static_cast<size_t>(b)];
      if (hb > empty_h) {
        if (first_obs_bin < 0) first_obs_bin = b;
        last_obs_bin = b;
        obs_h += hb;
        weighted_bin_sum += static_cast<double>(b) * hb;
      }
    }
    if (!(obs_h > empty_h)) {
      return;
    }

    double imp_bin = 0.0;
    const bool is_random = (meta_->config->missing_value_policy == std::string("random_local_imputation"));
    if (!is_random) {
      imp_bin = weighted_bin_sum / obs_h;
    } else {
      (void)leaf_id;
      const uint64_t node_sig =
          (static_cast<uint64_t>(static_cast<uint32_t>(num_data)) << 20) ^
          (static_cast<uint64_t>(static_cast<uint32_t>(first_obs_bin + 1)) << 10) ^
          static_cast<uint64_t>(static_cast<uint32_t>(last_obs_bin + 1));
      uint64_t x = (static_cast<uint64_t>(static_cast<uint32_t>(meta_->config->missing_imputation_seed)) << 32) ^
                   (tree_id * 0x9e3779b97f4a7c15ULL) ^
                   (node_sig * 0x517cc1b727220a95ULL) ^
                   static_cast<uint64_t>(static_cast<uint32_t>(feature_id));
      x += 0x9e3779b97f4a7c15ULL;
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
      x ^= (x >> 31);
      const double u = static_cast<double>((x >> 11) & ((1ULL << 53) - 1)) * (1.0 / static_cast<double>(1ULL << 53));
      const double target = u * obs_h;
      double cdf = 0.0;
      int chosen = first_obs_bin;
      for (int b = first_obs_bin; b <= last_obs_bin; ++b) {
        if (b == mbin) continue;
        const double hb = bin_h[static_cast<size_t>(b)];
        if (!(hb > empty_h)) continue;
        cdf += hb;
        chosen = b;
        if (cdf >= target) {
          break;
        }
      }
      imp_bin = static_cast<double>(chosen);
    }

    const double l1 = meta_->config->lambda_l1;
    const double l2 = meta_->effective_l2();
    const double max_delta = meta_->config->max_delta_step;
    const double ps = meta_->config->path_smooth;
    const bool use_max_out = (max_delta > 0.0);
    const bool use_smooth = (ps > kEpsilon);
    auto calc_output = [&](double g, double h, data_size_t cnt) -> double {
      if (use_max_out) {
        if (use_smooth) {
          return CalculateSplittedLeafOutput<true, true, true>(g, h, l1, l2, max_delta, ps, cnt, parent_output);
        }
        return CalculateSplittedLeafOutput<true, true, false>(g, h, l1, l2, max_delta, ps, cnt, parent_output);
      }
      if (use_smooth) {
        return CalculateSplittedLeafOutput<true, false, true>(g, h, l1, l2, max_delta, ps, cnt, parent_output);
      }
      return CalculateSplittedLeafOutput<true, false, false>(g, h, l1, l2, max_delta, ps, cnt, parent_output);
    };
    const double min_hess = meta_->config->min_sum_hessian_in_leaf;
    const data_size_t min_data = meta_->config->min_data_in_leaf;
    const double cnt_denom = CountDenominator(total_h);
    const double cnt_factor = num_data / cnt_denom;
    const double parent_out_eval = calc_output(total_g, total_h, num_data);
    const double parent_gain = GetLeafGainGivenOutput<true>(total_g, total_h, l1, l2, parent_out_eval);
    const double min_gain_shift = parent_gain + meta_->config->min_gain_to_split;

    double best_gain = min_gain_shift;
    int best_thr = -1;
    bool best_default_left = true;
    double best_lg = 0.0, best_lh = 0.0, best_rg = 0.0, best_rh = 0.0;
    data_size_t best_lc = 0, best_rc = 0;
    double best_lout = 0.0, best_rout = 0.0;

    const int last_thr = (meta_->missing_type == MissingType::NaN) ? (num_bin - 3) : (num_bin - 2);
    if (last_thr < 0) {
      return;
    }
    const bool use_rand = meta_->config->extra_trees;
    int rand_thr = 0;
    if (use_rand && last_thr > 0) {
      rand_thr = meta_->rand.NextInt(0, last_thr + 1);
    }

    // Precompute forward prefix sums so FP accumulation matches the CUDA
    // forward sweep while letting us iterate thresholds in descending order
    // (required by AdvancedFeatureConstraints / CumulativeFeatureConstraint).
    std::vector<double> prefix_obs_g(static_cast<size_t>(last_thr + 1), 0.0);
    std::vector<double> prefix_obs_h(static_cast<size_t>(last_thr + 1), 0.0);
    std::vector<double> prefix_occ_h(static_cast<size_t>(last_thr + 1), 0.0);
    double run_g = 0.0;
    double run_h = 0.0;
    double run_occ_h = 0.0;
    for (int t = 0; t <= last_thr; ++t) {
      if (t != mbin) {
        const double ht = bin_h[static_cast<size_t>(t)];
        run_g += bin_g[static_cast<size_t>(t)];
        run_h += ht;
        if (ht > empty_h) {
          run_occ_h += ht;
        }
      }
      prefix_obs_g[static_cast<size_t>(t)] = run_g;
      prefix_obs_h[static_cast<size_t>(t)] = run_h;
      prefix_occ_h[static_cast<size_t>(t)] = run_occ_h;
    }

    const bool use_mc =
        (constraints != nullptr && (meta_->monotone_type != 0 || !meta_->config->monotone_constraints.empty()));
    const bool constraint_update_necessary = use_mc && constraints->ConstraintDifferentDependingOnThreshold();
    if (use_mc) {
      constraints->InitCumulativeConstraints(true);
    }

    for (int t = last_thr; t >= 0; --t) {
      if (use_rand && t != rand_thr) {
        continue;
      }
      const double obs_lg = prefix_obs_g[static_cast<size_t>(t)];
      const double obs_lh = prefix_obs_h[static_cast<size_t>(t)];
      const double occ_lh = prefix_occ_h[static_cast<size_t>(t)];
      const double occ_rh = obs_h - occ_lh;
      if (!(occ_lh > empty_h) || !(occ_rh > empty_h)) {
        continue;
      }
      const bool go_left = (static_cast<double>(t) >= imp_bin);
      const double lg = go_left ? (obs_lg + mg) : obs_lg;
      const double lh_raw = go_left ? (obs_lh + mh) : obs_lh;
      const double lh = lh_raw + kEpsilon;
      const double rg = total_g - lg;
      const double rh = total_h - lh;
      const data_size_t lc = static_cast<data_size_t>(Common::RoundInt(lh_raw * cnt_factor));
      const data_size_t rc = num_data - lc;
      if (lc < min_data || rc < min_data || lh < min_hess || rh < min_hess) {
        continue;
      }
      if (constraint_update_necessary) {
        constraints->Update(t + 1);
      }
      double lout = calc_output(lg, lh, lc);
      double rout = calc_output(rg, rh, rc);
      if (use_mc) {
        constraints->SetMissingDirection(
            (meta_->missing_type != MissingType::None) ? (go_left ? -1 : 1) : 0);
        const BasicConstraint lcons = constraints->LeftToBasicConstraint();
        const BasicConstraint rcons = constraints->RightToBasicConstraint();
        if (lcons.min > lcons.max || rcons.min > rcons.max) {
          continue;
        }
        if (lout < lcons.min) lout = lcons.min;
        if (lout > lcons.max) lout = lcons.max;
        if (rout < rcons.min) rout = rcons.min;
        if (rout > rcons.max) rout = rcons.max;
        if ((meta_->monotone_type > 0 && lout > rout) || (meta_->monotone_type < 0 && lout < rout)) {
          continue;
        }
      }
      const double gain = GetLeafGainGivenOutput<true>(lg, lh, l1, l2, lout) +
                          GetLeafGainGivenOutput<true>(rg, rh, l1, l2, rout);
      if (gain > best_gain || (best_thr >= 0 && gain == best_gain && t < best_thr)) {
        best_gain = gain;
        best_thr = t;
        best_default_left = go_left;
        best_lg = lg;
        best_lh = lh;
        best_rg = rg;
        best_rh = rh;
        best_lc = lc;
        best_rc = rc;
        best_lout = lout;
        best_rout = rout;
      }
    }
    if (best_thr >= 0) {
      is_splittable_ = true;
      output->threshold = static_cast<uint32_t>(best_thr);
      output->default_left = best_default_left;
      output->gain = (best_gain - min_gain_shift) * meta_->penalty;
      output->left_sum_gradient = best_lg;
      output->left_sum_hessian = best_lh - kEpsilon;
      output->left_count = best_lc;
      output->left_output = best_lout;
      output->right_sum_gradient = best_rg;
      output->right_sum_hessian = best_rh - kEpsilon;
      output->right_count = best_rc;
      output->right_output = best_rout;
    }
  }

  template <bool USE_RAND, bool USE_L1, bool USE_MAX_OUTPUT, bool USE_SMOOTHING>
  double BeforeNumerical(double sum_gradient, double sum_hessian, double parent_output, data_size_t num_data,
                        SplitInfo* output, int* rand_threshold) {
    is_splittable_ = false;
    output->monotone_type = meta_->monotone_type;

    double gain_shift = GetLeafGain<USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
        sum_gradient, sum_hessian, meta_->config->lambda_l1, meta_->effective_l2(),
        meta_->config->max_delta_step, meta_->config->path_smooth, num_data, parent_output);
    *rand_threshold = 0;
    if (USE_RAND) {
      if (meta_->num_bin - 2 > 0) {
        *rand_threshold = meta_->rand.NextInt(0, meta_->num_bin - 2);
      }
    }
    return gain_shift + meta_->config->min_gain_to_split;
  }

  // Defined in feature_histogram_numerical.cpp; only FuncForNumrical() may call the templates.
  void FuncForNumrical();

  template <bool USE_RAND, bool USE_MC>
  void FuncForNumricalL1();

  template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT>
  void FuncForNumricalL2();

  template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT, bool USE_SMOOTHING>
  void FuncForNumricalL3();

  void FuncForCategorical();

  template <bool USE_RAND, bool USE_MC>
  void FuncForCategoricalL1();

  template <bool USE_RAND, bool USE_MC, bool USE_SMOOTHING>
  void FuncForCategoricalL2();

  template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT, bool USE_SMOOTHING>
  void FindBestThresholdCategoricalInner(double sum_gradient,
                                         double sum_hessian,
                                         data_size_t num_data,
                                         const FeatureConstraint* constraints,
                                         double parent_output,
                                         SplitInfo* output);

  /*!
  * \brief Add to a split-side data count. Counts are estimated from hessians
  *        (hess * num_data / sum_hessian): with negative or extreme weights the estimate is
  *        meaningless and RoundInt saturates, so int sums could overflow (undefined
  *        behaviour). Saturate at the data_size_t range instead; normal counts are unchanged.
  */
  static inline data_size_t SaturatingCount(data_size_t count, int64_t delta) {
    const int64_t sum = static_cast<int64_t>(count) + delta;
    return static_cast<data_size_t>(std::max<int64_t>(std::numeric_limits<data_size_t>::min(),
                                                      std::min<int64_t>(std::numeric_limits<data_size_t>::max(), sum)));
  }

  void GatherInfoForThreshold(double sum_gradient, double sum_hessian,
                              uint32_t threshold, data_size_t num_data,
                              double parent_output, SplitInfo* output,
                              const FeatureConstraint* constraints = nullptr) {
    if (meta_->bin_type == BinType::NumericalBin) {
      GatherInfoForThresholdNumerical(sum_gradient, sum_hessian, threshold,
                                      num_data, parent_output, output, constraints);
    } else {
      GatherInfoForThresholdCategorical(sum_gradient, sum_hessian, threshold,
                                        num_data, parent_output, output, constraints);
    }
  }

  void GatherInfoForThresholdNumerical(double sum_gradient, double sum_hessian,
                                       uint32_t threshold, data_size_t num_data,
                                       double parent_output, SplitInfo* output,
                                       const FeatureConstraint* constraints = nullptr) {
    bool use_smoothing = meta_->config->path_smooth > kEpsilon;
    if (use_smoothing) {
      GatherInfoForThresholdNumericalInner<true>(sum_gradient, sum_hessian,
                                                 threshold, num_data,
                                                 parent_output, output, constraints);
    } else {
      GatherInfoForThresholdNumericalInner<false>(sum_gradient, sum_hessian,
                                                  threshold, num_data,
                                                  parent_output, output, constraints);
    }
  }

  template<bool USE_SMOOTHING>
  void GatherInfoForThresholdNumericalInner(double sum_gradient, double sum_hessian,
                                            uint32_t threshold, data_size_t num_data,
                                            double parent_output, SplitInfo* output,
                                            const FeatureConstraint* constraints = nullptr) {
    double gain_shift = GetLeafGainGivenOutput<true>(
        sum_gradient, sum_hessian, meta_->config->lambda_l1,
        meta_->effective_l2(), parent_output);
    double min_gain_shift = gain_shift + meta_->config->min_gain_to_split;

    // do stuff here
    const int8_t offset = meta_->offset;

    double sum_right_gradient = 0.0f;
    double sum_right_hessian_raw = 0.0;
    data_size_t right_count = 0;

    // set values
    bool use_na_as_missing = false;
    bool skip_default_bin = false;
    if (meta_->missing_type == MissingType::Zero) {
      skip_default_bin = true;
    } else if (meta_->missing_type == MissingType::NaN) {
      use_na_as_missing = true;
    }

    int t = meta_->num_bin - 1 - offset - use_na_as_missing;
    const int t_end = 1 - offset;
    // GatherInfoForThreshold receives the raw (unpadded) parent Hessian from ForceSplits.
    const double cnt_factor = num_data / sum_hessian;
    // from right to left, and we don't need data in bin0
    for (; t >= t_end; --t) {
      if (static_cast<uint32_t>(t + offset) <= threshold) {
        break;
      }

      // need to skip default bin
      if (skip_default_bin &&
          (t + offset) == static_cast<int>(meta_->default_bin)) {
        continue;
      }
      const auto grad = GET_GRAD(data_, t);
      const auto hess = GET_HESS(data_, t);
      sum_right_gradient += grad;
      sum_right_hessian_raw += hess;
    }
    const double sum_right_hessian = sum_right_hessian_raw + kEpsilon;
    right_count = static_cast<data_size_t>(
        Common::RoundInt(sum_right_hessian_raw * cnt_factor));
    double sum_left_gradient = sum_gradient - sum_right_gradient;
    double sum_left_hessian = sum_hessian - sum_right_hessian;
    data_size_t left_count = SaturatingCount(num_data, -static_cast<int64_t>(right_count));
    double left_output = CalculateSplittedLeafOutput<true, true, USE_SMOOTHING>(
        sum_left_gradient, sum_left_hessian, meta_->config->lambda_l1,
        meta_->effective_l2(), meta_->config->max_delta_step,
        meta_->config->path_smooth, left_count, parent_output);
    double right_output = CalculateSplittedLeafOutput<true, true, USE_SMOOTHING>(
        sum_right_gradient, sum_right_hessian, meta_->config->lambda_l1,
        meta_->effective_l2(), meta_->config->max_delta_step,
        meta_->config->path_smooth, right_count, parent_output);
    int8_t monotone_type = 0;
    if (constraints != nullptr) {
      const int forced_missing_dir = (meta_->missing_type != MissingType::None) ? -1 : 0;
      constraints->InitCumulativeConstraints(true, forced_missing_dir);
      if (constraints->ConstraintDifferentDependingOnThreshold() && meta_->num_bin >= 2) {
        const uint32_t clamped_thr =
            std::min<uint32_t>(threshold, static_cast<uint32_t>(meta_->num_bin - 2));
        constraints->Update(static_cast<int>(clamped_thr) + 1);
      }
      const BasicConstraint left_b = constraints->LeftToBasicConstraint();
      const BasicConstraint right_b = constraints->RightToBasicConstraint();
      if (left_b.min > left_b.max || right_b.min > right_b.max) {
        output->gain = kMinScore;
        Log::Warning(
            "'Forced Split' will be ignored due to infeasible monotone bounds.");
        return;
      }
      if (left_output < left_b.min) {
        left_output = left_b.min;
      } else if (left_output > left_b.max) {
        left_output = left_b.max;
      }
      if (right_output < right_b.min) {
        right_output = right_b.min;
      } else if (right_output > right_b.max) {
        right_output = right_b.max;
      }
      monotone_type = meta_->monotone_type;
      if ((monotone_type > 0 && left_output > right_output) ||
          (monotone_type < 0 && left_output < right_output)) {
        output->gain = kMinScore;
        Log::Warning(
            "'Forced Split' will be ignored since it violates monotone constraints.");
        return;
      }
    }
    double current_gain =
        GetLeafGainGivenOutput<true>(
            sum_left_gradient, sum_left_hessian, meta_->config->lambda_l1,
            meta_->effective_l2(), left_output) +
        GetLeafGainGivenOutput<true>(
            sum_right_gradient, sum_right_hessian, meta_->config->lambda_l1,
            meta_->effective_l2(), right_output);

    // gain with split is worse than without split
    if (std::isnan(current_gain) || current_gain <= min_gain_shift) {
      output->gain = kMinScore;
      Log::Warning(
          "'Forced Split' will be ignored since the gain getting worse.");
      return;
    }

    // update split information
    output->threshold = threshold;
    output->monotone_type = monotone_type;
    output->left_output = left_output;
    output->left_count = left_count;
    output->left_sum_gradient = sum_left_gradient;
    output->left_sum_hessian = sum_left_hessian - kEpsilon;
    output->right_output = right_output;
    output->right_count = SaturatingCount(num_data, -static_cast<int64_t>(left_count));
    output->right_sum_gradient = sum_gradient - sum_left_gradient;
    output->right_sum_hessian = sum_hessian - sum_left_hessian - kEpsilon;
    output->gain = current_gain - min_gain_shift;
    output->default_left = true;
  }

  void GatherInfoForThresholdCategorical(double sum_gradient,  double sum_hessian,
                                         uint32_t threshold, data_size_t num_data,
                                         double parent_output, SplitInfo* output,
                                         const FeatureConstraint* constraints = nullptr) {
    bool use_smoothing = meta_->config->path_smooth > kEpsilon;
    if (use_smoothing) {
      GatherInfoForThresholdCategoricalInner<true>(sum_gradient, sum_hessian, threshold,
                                                   num_data, parent_output, output, constraints);
    } else {
      GatherInfoForThresholdCategoricalInner<false>(sum_gradient, sum_hessian, threshold,
                                                    num_data, parent_output, output, constraints);
    }
  }

  template<bool USE_SMOOTHING>
  void GatherInfoForThresholdCategoricalInner(double sum_gradient,
                                              double sum_hessian, uint32_t threshold,
                                              data_size_t num_data, double parent_output,
                                              SplitInfo* output,
                                              const FeatureConstraint* constraints = nullptr) {
    // get SplitInfo for a given one-hot categorical split.
    output->default_left = false;
    double gain_shift = GetLeafGainGivenOutput<true>(
        sum_gradient, sum_hessian, meta_->config->lambda_l1, meta_->effective_l2(), parent_output);
    double min_gain_shift = gain_shift + meta_->config->min_gain_to_split;
    if (threshold >= static_cast<uint32_t>(meta_->num_bin) || threshold == 0) {
      output->gain = kMinScore;
      Log::Warning("Invalid categorical threshold split");
      return;
    }
    // GatherInfoForThreshold receives the raw (unpadded) parent Hessian from ForceSplits.
    const double cnt_factor = num_data / sum_hessian;
    const auto grad = GET_GRAD(data_, threshold - meta_->offset);
    const auto hess = GET_HESS(data_, threshold - meta_->offset);
    data_size_t cnt =
        static_cast<data_size_t>(Common::RoundInt(hess * cnt_factor));

    double l2 = meta_->effective_l2();
    data_size_t left_count = cnt;
    data_size_t right_count = SaturatingCount(num_data, -static_cast<int64_t>(left_count));
    double sum_left_hessian = hess + kEpsilon;
    double sum_right_hessian = sum_hessian - sum_left_hessian;
    double sum_left_gradient = grad;
    double sum_right_gradient = sum_gradient - sum_left_gradient;
    double left_output = CalculateSplittedLeafOutput<true, true, USE_SMOOTHING>(
        sum_left_gradient, sum_left_hessian, meta_->config->lambda_l1, l2,
        meta_->config->max_delta_step, meta_->config->path_smooth, left_count,
        parent_output);
    double right_output = CalculateSplittedLeafOutput<true, true, USE_SMOOTHING>(
        sum_right_gradient, sum_right_hessian, meta_->config->lambda_l1, l2,
        meta_->config->max_delta_step, meta_->config->path_smooth, right_count,
        parent_output);
    if (constraints != nullptr) {
      const int forced_missing_dir = (meta_->missing_type != MissingType::None) ? -1 : 0;
      constraints->InitCumulativeConstraints(true, forced_missing_dir);
      const BasicConstraint left_b = constraints->LeftToBasicConstraint();
      const BasicConstraint right_b = constraints->RightToBasicConstraint();
      if (left_b.min > left_b.max || right_b.min > right_b.max) {
        output->gain = kMinScore;
        Log::Warning(
            "'Forced Split' will be ignored due to infeasible monotone bounds.");
        return;
      }
      if (left_output < left_b.min) {
        left_output = left_b.min;
      } else if (left_output > left_b.max) {
        left_output = left_b.max;
      }
      if (right_output < right_b.min) {
        right_output = right_b.min;
      } else if (right_output > right_b.max) {
        right_output = right_b.max;
      }
    }
    // current split gain
    double current_gain =
        GetLeafGainGivenOutput<true>(sum_right_gradient, sum_right_hessian,
                                     meta_->config->lambda_l1, l2, right_output) +
        GetLeafGainGivenOutput<true>(sum_left_gradient, sum_left_hessian,
                                     meta_->config->lambda_l1, l2, left_output);
    if (std::isnan(current_gain) || current_gain <= min_gain_shift) {
      output->gain = kMinScore;
      Log::Warning(
          "'Forced Split' will be ignored since the gain getting worse.");
      return;
    }
    output->monotone_type = 0;
    output->left_output = left_output;
    output->left_count = left_count;
    output->left_sum_gradient = sum_left_gradient;
    output->left_sum_hessian = sum_left_hessian - kEpsilon;
    output->right_output = right_output;
    output->right_count = right_count;
    output->right_sum_gradient = sum_gradient - sum_left_gradient;
    output->right_sum_hessian = sum_right_hessian - kEpsilon;
    output->gain = current_gain - min_gain_shift;
    output->num_cat_threshold = 1;
    output->cat_threshold.assign(1, threshold);
  }

  /*!
   * \brief Binary size of this histogram
   */
  int SizeOfHistogram() const {
    return (meta_->num_bin - meta_->offset) * kHistEntrySize;
  }

  /*!
   * \brief Restore histogram from memory
   */
  void FromMemory(char* memory_data) {
    std::memcpy(data_, memory_data,
                (meta_->num_bin - meta_->offset) * kHistEntrySize);
  }

  /*!
   * \brief True if this histogram can be splitted
   */
  bool is_splittable() const { return is_splittable_; }

  /*!
   * \brief Set splittable to this histogram
   */
  void set_is_splittable(bool val) { is_splittable_ = val; }

  /*!
   * \brief True if a descendant leaf could possibly split on this feature under varying Hessians.
   *
   * When is_splittable() is false under varying Hessians, estimated counts N_C * H_C(L) / H_C can
   * rise in a child C <= P after high-Hessian rows leave. However, if all rows in P have
   * h_i >= leaf_min_hessian >= 0, then H_C(side) <= H_P(side) and N_C / H_C <= 1 / leaf_min_hessian,
   * so no descendant can ever reach min_data_in_leaf or min_sum_hessian_in_leaf if no bin partition
   * in P puts >= safe_side_hess on both sides.
   */
  bool is_child_splittable() const { return is_child_splittable_; }

  /*!
   * \brief Set child-splittable flag on this histogram
   */
  void set_is_child_splittable(bool val) { is_child_splittable_ = val; }

  /*!
   * \brief Update is_child_splittable_ after FindBestThreshold under varying Hessians.
   */
  void UpdateChildSplittable(double sum_hessian, double leaf_min_hessian) {
    if (is_splittable_) {
      is_child_splittable_ = true;
      return;
    }
    if (leaf_min_hessian < 0.0 || !std::isfinite(sum_hessian) || sum_hessian < 0.0) {
      is_child_splittable_ = true;
      return;
    }
    const data_size_t min_data = meta_->config->min_data_in_leaf;
    const double min_hess = meta_->config->min_sum_hessian_in_leaf;
    const double data_bound =
        (leaf_min_hessian > 0.0 && min_data >= 1)
            ? (static_cast<double>(min_data) - 0.75) * leaf_min_hessian
            : 0.0;
    const double hess_bound = (min_hess > kEpsilon) ? (min_hess - kEpsilon) : 0.0;
    const double raw_bound = std::max(data_bound, hess_bound);
    const double total_h = sum_hessian;
    const double safe_side_hess = raw_bound * (1.0 - 1e-5) - 16.0 * kEpsilon - 1e-9 * total_h;
    if (!(safe_side_hess > 0.0)) {
      is_child_splittable_ = true;
      return;
    }
    const int num_bin = meta_->num_bin;
    const int offset = meta_->offset;
    double stored_h = 0.0;
    double max_bin_h = 0.0;
    for (int i = 0; i < num_bin - offset; ++i) {
      const double h = std::max(0.0, static_cast<double>(GET_HESS(data_, i)));
      stored_h += h;
      if (h > max_bin_h) {
        max_bin_h = h;
      }
    }
    const double bin0_h = (offset == 1) ? std::max(0.0, total_h - stored_h) : 0.0;
    if (offset == 1 && bin0_h > max_bin_h) {
      max_bin_h = bin0_h;
    }
    const double eff_total_h = (offset == 1) ? (stored_h + bin0_h) : stored_h;
    if (eff_total_h - max_bin_h < safe_side_hess) {
      is_child_splittable_ = false;
      return;
    }
    if (meta_->bin_type != BinType::NumericalBin) {
      is_child_splittable_ = true;
      return;
    }
    int mbin = -1;
    if (meta_->missing_type == MissingType::NaN) {
      mbin = num_bin - 1;
    } else if (meta_->missing_type == MissingType::Zero) {
      mbin = static_cast<int>(meta_->default_bin);
    }
    auto bin_hess = [&](int b) -> double {
      if (b == 0 && offset == 1) {
        return bin0_h;
      }
      return std::max(0.0, static_cast<double>(GET_HESS(data_, b - offset)));
    };
    const double mh = (mbin >= 0 && mbin < num_bin) ? bin_hess(mbin) : 0.0;
    const double obs_h = std::max(0.0, eff_total_h - mh);
    if (mh >= safe_side_hess && obs_h >= safe_side_hess) {
      is_child_splittable_ = true;
      return;
    }
    double pref_h = 0.0;
    for (int b = 0; b < num_bin; ++b) {
      if (b == mbin) {
        continue;
      }
      pref_h += bin_hess(b);
      const double rem_h = obs_h - pref_h;
      if ((pref_h + mh >= safe_side_hess && rem_h >= safe_side_hess) ||
          (pref_h >= safe_side_hess && rem_h + mh >= safe_side_hess)) {
        is_child_splittable_ = true;
        return;
      }
    }
    is_child_splittable_ = false;
  }

  // Delegates to the shared SplitGainMath core (tree_split_math.h) so CPU and
  // CUDA never diverge on these formulas.
  static double ThresholdL1(double s, double l1) {
    return SplitGainMath::ThresholdL1(s, l1);
  }

  template <bool USE_L1, bool USE_MAX_OUTPUT, bool USE_SMOOTHING>
  static double CalculateSplittedLeafOutput(double sum_gradients,
                                            double sum_hessians, double l1,
                                            double l2, double max_delta_step,
                                            double smoothing, data_size_t num_data,
                                            double parent_output) {
    return SplitGainMath::CalculateLeafOutput<USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
        sum_gradients, sum_hessians, l1, l2, max_delta_step, smoothing, num_data, parent_output);
  }

  template <bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT, bool USE_SMOOTHING>
  static double CalculateSplittedLeafOutput(
      double sum_gradients, double sum_hessians, double l1, double l2,
      double max_delta_step, const BasicConstraint& constraints,
      double smoothing, data_size_t num_data, double parent_output) {
    double ret = CalculateSplittedLeafOutput<USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
        sum_gradients, sum_hessians, l1, l2, max_delta_step, smoothing, num_data, parent_output);
    if (USE_MC) {
      if (ret < constraints.min) {
        ret = constraints.min;
      } else if (ret > constraints.max) {
        ret = constraints.max;
      }
    }
    return ret;
  }

 private:
  template <bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT, bool USE_SMOOTHING>
  static double GetSplitGains(double sum_left_gradients,
                              double sum_left_hessians,
                              double sum_right_gradients,
                              double sum_right_hessians, double l1, double l2,
                              double max_delta_step,
                              const FeatureConstraint* constraints,
                              int8_t monotone_constraint,
                              double smoothing,
                              data_size_t left_count,
                              data_size_t right_count,
                              double parent_output) {
    if (!USE_MC) {
      return GetLeafGain<USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(sum_left_gradients,
                                                                sum_left_hessians, l1, l2,
                                                                max_delta_step, smoothing,
                                                                left_count, parent_output) +
             GetLeafGain<USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(sum_right_gradients,
                                                                sum_right_hessians, l1, l2,
                                                                max_delta_step, smoothing,
                                                                right_count, parent_output);
    } else {
      double left_output =
          CalculateSplittedLeafOutput<USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
              sum_left_gradients, sum_left_hessians, l1, l2, max_delta_step,
              constraints->LeftToBasicConstraint(), smoothing, left_count, parent_output);
      double right_output =
          CalculateSplittedLeafOutput<USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
              sum_right_gradients, sum_right_hessians, l1, l2, max_delta_step,
              constraints->RightToBasicConstraint(), smoothing, right_count, parent_output);
      // A split that breaks the monotone order must never be taken. Returning 0 here (LightGBM's sentinel) is not
      // enough: with path_smooth the parent's gain at its smoothed output can be negative, so min_gain_shift < 0
      // and a gain of 0 passed the `current_gain <= min_gain_shift` test and the violating split was kept.
      if (((monotone_constraint > 0) && (left_output > right_output)) ||
          ((monotone_constraint < 0) && (left_output < right_output))) {
        return -std::numeric_limits<double>::infinity();
      }
      return GetLeafGainGivenOutput<USE_L1>(
                 sum_left_gradients, sum_left_hessians, l1, l2, left_output) +
             GetLeafGainGivenOutput<USE_L1>(
                 sum_right_gradients, sum_right_hessians, l1, l2, right_output);
    }
  }

  template <bool USE_L1, bool USE_MAX_OUTPUT, bool USE_SMOOTHING>
  static double GetLeafGain(double sum_gradients, double sum_hessians,
                            double l1, double l2, double max_delta_step,
                            double smoothing, data_size_t num_data, double parent_output) {
    if (!USE_MAX_OUTPUT && !USE_SMOOTHING) {
      if (USE_L1) {
        const double sg_l1 = ThresholdL1(sum_gradients, l1);
        return (sg_l1 * sg_l1) / (sum_hessians + l2);
      } else {
        return (sum_gradients * sum_gradients) / (sum_hessians + l2);
      }
    } else {
      double output = CalculateSplittedLeafOutput<USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
          sum_gradients, sum_hessians, l1, l2, max_delta_step, smoothing, num_data, parent_output);
      return GetLeafGainGivenOutput<USE_L1>(sum_gradients, sum_hessians, l1, l2, output);
    }
  }

  template <bool USE_L1>
  static double GetLeafGainGivenOutput(double sum_gradients,
                                       double sum_hessians, double l1,
                                       double l2, double output) {
    return SplitGainMath::LeafGainGivenOutput<USE_L1>(
        sum_gradients, sum_hessians, l1, l2, output);
  }

  /*! \brief Which bins a threshold scan visits */
  enum class BinScan { kAll, kOccupied, kOccupiedUntilSplittable };

  /*! \brief The highest occupied bin <= bin, or -1 */
  static int PrevOccupiedBin(const uint64_t* occupied, int bin) {
    if (bin < 0) {
      return -1;
    }
    int word = bin >> 6;
    uint64_t bits = occupied[word] & (~uint64_t{0} >> (63 - (bin & 63)));
    while (bits == 0) {
      if (--word < 0) {
        return -1;
      }
      bits = occupied[word];
    }
    return word * 64 + HighestBit(bits);
  }

  /*! \brief The lowest occupied bin >= bin, or num_bin */
  static int NextOccupiedBin(const uint64_t* occupied, int bin, int num_bin) {
    if (bin >= num_bin) {
      return num_bin;
    }
    const int num_words = (num_bin + 63) >> 6;
    int word = bin >> 6;
    uint64_t bits = occupied[word] & (~uint64_t{0} << (bin & 63));
    while (bits == 0) {
      if (++word >= num_words) {
        return num_bin;
      }
      bits = occupied[word];
    }
    return word * 64 + LowestBit(bits);
  }

  template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT, bool USE_SMOOTHING,
            bool REVERSE, bool SKIP_DEFAULT_BIN, bool NA_AS_MISSING, BinScan SCAN = BinScan::kAll>
  void FindBestThresholdSequentially(double sum_gradient, double sum_hessian,
                                     data_size_t num_data,
                                     const FeatureConstraint* constraints,
                                     double min_gain_shift, SplitInfo* output,
                                     int rand_threshold, double parent_output,
                                     [[maybe_unused]] const uint64_t* occupied = nullptr) {
    const Config* config = meta_->config;
    const data_size_t min_data_in_leaf = config->min_data_in_leaf;
    const double min_sum_hessian_in_leaf = config->min_sum_hessian_in_leaf;
    const double lambda_l1 = config->lambda_l1;
    const double lambda_l2 = meta_->effective_l2();
    const double max_delta_step = config->max_delta_step;
    const double path_smooth = config->path_smooth;
    const int8_t monotone_type = meta_->monotone_type;
    const int default_bin = static_cast<int>(meta_->default_bin);
    const int num_bin = meta_->num_bin;
    const int8_t offset = meta_->offset;
    const hist_t* data = data_;

    double best_sum_left_gradient = NAN;
    double best_sum_left_hessian = NAN;
    double best_gain = kMinScore;
    data_size_t best_left_count = 0;
    uint32_t best_threshold = static_cast<uint32_t>(num_bin);
    const double cnt_denom = CountDenominator(sum_hessian);
    const double cnt_factor = num_data / cnt_denom;
    bool found_split = false;

    BasicConstraint best_right_constraints;
    BasicConstraint best_left_constraints;
    bool constraint_update_necessary =
        USE_MC && constraints->ConstraintDifferentDependingOnThreshold();

    if (USE_MC) {
      int missing_dir = 0;
      if (meta_->missing_type != MissingType::None) {
        const bool effective_default_left =
            (meta_->missing_type == MissingType::NaN && num_bin <= 2) ? false : REVERSE;
        missing_dir = effective_default_left ? -1 : 1;
      }
      constraints->InitCumulativeConstraints(REVERSE, missing_dir);
    }

    // the first position to visit at or after t, in scan order
    [[maybe_unused]] const auto visit = [&](int t) {
      if constexpr (SCAN == BinScan::kAll) {
        return t;
      } else if constexpr (REVERSE) {
        return PrevOccupiedBin(occupied, t + offset) - offset;
      } else {
        return NextOccupiedBin(occupied, t + offset, num_bin) - offset;
      }
    };

    if (REVERSE) {
      double sum_right_gradient = 0.0f;
      double sum_right_hessian = kEpsilon;
      double sum_right_hessian_raw = 0.0;

      int t = num_bin - 1 - offset - NA_AS_MISSING;
      const int t_end = 1 - offset;

      // from right to left, and we don't need data in bin0
      for (t = visit(t); t >= t_end; t = visit(t - 1)) {
        // need to skip default bin
        if (SKIP_DEFAULT_BIN) {
          if ((t + offset) == default_bin) {
            continue;
          }
        }
        const auto grad = GET_GRAD(data, t);
        const auto hess = GET_HESS(data, t);
        sum_right_gradient += grad;
        sum_right_hessian += hess;
        sum_right_hessian_raw += hess;
        const data_size_t right_count = static_cast<data_size_t>(
            Common::RoundInt(sum_right_hessian_raw * cnt_factor));
        // if data not enough, or sum hessian too small
        if (right_count < min_data_in_leaf ||
            sum_right_hessian < min_sum_hessian_in_leaf) {
          continue;
        }
        data_size_t left_count = SaturatingCount(num_data, -static_cast<int64_t>(right_count));
        // if data not enough
        if (left_count < min_data_in_leaf) {
          break;
        }

        double sum_left_hessian = sum_hessian - sum_right_hessian;
        // if sum hessian too small
        if (sum_left_hessian < min_sum_hessian_in_leaf) {
          break;
        }

        double sum_left_gradient = sum_gradient - sum_right_gradient;
        if (USE_RAND) {
          if (t - 1 + offset != rand_threshold) {
            continue;
          }
        }

        if (USE_MC && constraint_update_necessary) {
          constraints->Update(t + offset);
        }

        // current split gain
        double current_gain = GetSplitGains<USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
            sum_left_gradient, sum_left_hessian, sum_right_gradient,
            sum_right_hessian, lambda_l1, lambda_l2, max_delta_step,
            constraints, monotone_type, path_smooth,
            left_count, right_count, parent_output);
        // gain with split is worse than without split
        if (current_gain <= min_gain_shift) {
          continue;
        }

        // mark as able to be split
        if constexpr (SCAN == BinScan::kOccupiedUntilSplittable) {
          is_splittable_ = true;
          return;
        }
        found_split = true;
        // better split point
        if (current_gain > best_gain) {
          if (USE_MC) {
            best_right_constraints = constraints->RightToBasicConstraint();
            best_left_constraints = constraints->LeftToBasicConstraint();
            if (best_right_constraints.min > best_right_constraints.max ||
                best_left_constraints.min > best_left_constraints.max) {
              continue;
            }
          }
          best_left_count = left_count;
          best_sum_left_gradient = sum_left_gradient;
          best_sum_left_hessian = sum_left_hessian;
          // left is <= threshold, right is > threshold.  so this is t-1
          best_threshold = static_cast<uint32_t>(t - 1 + offset);
          best_gain = current_gain;
        }
      }
    } else {
      double sum_left_gradient = 0.0f;
      double sum_left_hessian = kEpsilon;
      double sum_left_hessian_raw = 0.0;

      int t = 0;
      const int t_end = num_bin - 2 - offset;

      if (NA_AS_MISSING) {
        if (offset == 1) {
          sum_left_gradient = sum_gradient;
          sum_left_hessian = sum_hessian - kEpsilon;
          sum_left_hessian_raw = UnpadParentHessian(sum_hessian);
          for (int i = visit(0); i < num_bin - offset; i = visit(i + 1)) {
            const auto grad = GET_GRAD(data, i);
            const auto hess = GET_HESS(data, i);
            sum_left_gradient -= grad;
            sum_left_hessian -= hess;
            sum_left_hessian_raw -= hess;
          }
          t = -1;
        }
      }

      // t = -1 is the threshold before the first stored bin
      for (t = t < 0 ? t : visit(t); t <= t_end; t = visit(t + 1)) {
        if (SKIP_DEFAULT_BIN) {
          if ((t + offset) == default_bin) {
            continue;
          }
        }
        if (t >= 0) {
          const auto grad = GET_GRAD(data, t);
          const auto hess = GET_HESS(data, t);
          sum_left_gradient += grad;
          sum_left_hessian += hess;
          sum_left_hessian_raw += hess;
        }
        const data_size_t left_count = static_cast<data_size_t>(
            Common::RoundInt(sum_left_hessian_raw * cnt_factor));
        // if data not enough, or sum hessian too small
        if (left_count < min_data_in_leaf ||
            sum_left_hessian < min_sum_hessian_in_leaf) {
          continue;
        }
        data_size_t right_count = SaturatingCount(num_data, -static_cast<int64_t>(left_count));
        // if data not enough
        if (right_count < min_data_in_leaf) {
          break;
        }

        double sum_right_hessian = sum_hessian - sum_left_hessian;
        // if sum Hessian too small
        if (sum_right_hessian < min_sum_hessian_in_leaf) {
          break;
        }

        double sum_right_gradient = sum_gradient - sum_left_gradient;
        if (USE_RAND) {
          if (t + offset != rand_threshold) {
            continue;
          }
        }
        if (USE_MC && constraint_update_necessary) {
          constraints->Update(t + offset + 1);
        }
        // current split gain
        double current_gain = GetSplitGains<USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
            sum_left_gradient, sum_left_hessian, sum_right_gradient,
            sum_right_hessian, lambda_l1, lambda_l2, max_delta_step,
            constraints, monotone_type, path_smooth, left_count,
            right_count, parent_output);
        // gain with split is worse than without split
        if (current_gain <= min_gain_shift) {
          continue;
        }

        // mark as able to be split
        if constexpr (SCAN == BinScan::kOccupiedUntilSplittable) {
          is_splittable_ = true;
          return;
        }
        found_split = true;
        // better split point
        if (current_gain > best_gain) {
          if (USE_MC) {
            best_right_constraints = constraints->RightToBasicConstraint();
            best_left_constraints = constraints->LeftToBasicConstraint();
            if (best_right_constraints.min > best_right_constraints.max ||
                best_left_constraints.min > best_left_constraints.max) {
              continue;
            }
          }
          best_left_count = left_count;
          best_sum_left_gradient = sum_left_gradient;
          best_sum_left_hessian = sum_left_hessian;
          best_threshold = static_cast<uint32_t>(t + offset);
          best_gain = current_gain;
        }
      }
    }

    if (found_split) {
      is_splittable_ = true;
    }
    if (is_splittable_ && best_gain > output->gain + min_gain_shift) {
      // update split information
      output->threshold = best_threshold;
      output->left_output =
          CalculateSplittedLeafOutput<USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
              best_sum_left_gradient, best_sum_left_hessian,
              lambda_l1, lambda_l2, max_delta_step, best_left_constraints, path_smooth,
              best_left_count, parent_output);
      output->left_count = best_left_count;
      output->left_sum_gradient = best_sum_left_gradient;
      output->left_sum_hessian = best_sum_left_hessian - kEpsilon;
      const data_size_t best_right_count =
          SaturatingCount(num_data, -static_cast<int64_t>(best_left_count));
      output->right_output =
          CalculateSplittedLeafOutput<USE_MC, USE_L1, USE_MAX_OUTPUT, USE_SMOOTHING>(
              sum_gradient - best_sum_left_gradient,
              sum_hessian - best_sum_left_hessian, lambda_l1,
              lambda_l2, max_delta_step, best_right_constraints, path_smooth,
              best_right_count, parent_output);
      output->right_count = best_right_count;
      output->right_sum_gradient = sum_gradient - best_sum_left_gradient;
      output->right_sum_hessian =
          sum_hessian - best_sum_left_hessian - kEpsilon;
      output->gain = best_gain - min_gain_shift;
      output->default_left = REVERSE;
    }
  }

  template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT,
            bool USE_SMOOTHING, int MISSING_MODE>
  static void FindBestThresholdNumericalDispatch(
      FeatureHistogram* self, double sum_gradient, double sum_hessian,
      data_size_t num_data, const FeatureConstraint* constraints,
      double parent_output, SplitInfo* output);

  template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT,
            bool USE_SMOOTHING, int MISSING_MODE, BinScan SCAN>
  void ScanNumerical(double sum_gradient, double sum_hessian,
                     data_size_t num_data, const FeatureConstraint* constraints,
                     double parent_output, const uint64_t* occupied,
                     SplitInfo* output);

  template <bool USE_L1, bool USE_MAX_OUTPUT, bool USE_SMOOTHING, BinScan SCAN>
  void ScanOccupied(double sum_gradient, double sum_hessian, data_size_t num_data, double parent_output,
                    const uint64_t* occupied, SplitInfo* output);

  template <bool USE_RAND, bool USE_MC, bool USE_L1, bool USE_MAX_OUTPUT,
            bool USE_SMOOTHING>
  static void FindBestThresholdCategoricalDispatch(
      FeatureHistogram* self, double sum_gradient, double sum_hessian,
      data_size_t num_data, const FeatureConstraint* constraints,
      double parent_output, SplitInfo* output);

  using FindBestThresholdFn = void (*)(FeatureHistogram*, double, double,
                                       data_size_t, const FeatureConstraint*,
                                       double, SplitInfo*);

  // Strip the 2 * kEpsilon padding added to sum_hessian only when it was not absorbed by
  // IEEE-754 rounding (so exact powers of 2 >= 32 do not drop 1 ULP).
  static inline double UnpadParentHessian(double padded_sum_hessian) {
    return ((padded_sum_hessian + 2 * kEpsilon) != padded_sum_hessian)
               ? (padded_sum_hessian - 2 * kEpsilon)
               : padded_sum_hessian;
  }

  // Denominator for round-once split count estimation: keep the 2 * kEpsilon floor when the
  // true parent Hessian is <= kEpsilon, otherwise use the unpadded parent Hessian.
  static inline double CountDenominator(double padded_sum_hessian) {
    return (padded_sum_hessian > 3 * kEpsilon) ? UnpadParentHessian(padded_sum_hessian)
                                               : padded_sum_hessian;
  }

  const FeatureMetainfo* meta_;
  /*! \brief sum of gradient of each bin */
  hist_t* data_;
  FindBestThresholdFn find_best_threshold_fun_ = nullptr;
  bool is_splittable_ = true;
  bool is_child_splittable_ = true;
};

/*!
 * \brief Histogram memory shared by the pools of learners that take turns training on one thread.
 *
 * A histogram lives no longer than the tree it was built for, so such learners need only one set of buffers, one
 * buffer per cache slot, each as large as the largest layout among them.
 */
struct HistogramStore {
  std::vector<std::vector<hist_t, Common::AlignmentAllocator<hist_t, kAlignedSize>>> buffers;
  /*! \brief Counts the reallocations; a pool holding pointers from an older count must take them again */
  uint64_t generation = 0;
};

class HistogramPool {
 public:
  /*!
   * \brief Constructor
   */
  HistogramPool() : store_(std::make_shared<HistogramStore>()) {
    cache_size_ = 0;
    total_size_ = 0;
  }

  /*!
   * \brief Destructor
   */
  ~HistogramPool() {}

  /*!
   * \brief Reset pool size
   * \param cache_size Max cache size
   * \param total_size Total size will be used
   */
  void Reset(int cache_size, int total_size) {
    cache_size_ = cache_size;
    // at least need 2 bucket to store smaller leaf and larger leaf
    CHECK_GE(cache_size_, 2);
    total_size_ = total_size;
    if (cache_size_ > total_size_) {
      cache_size_ = total_size_;
    }
    is_enough_ = (cache_size_ == total_size_);
    if (!is_enough_) {
      mapper_.resize(total_size_);
      inverse_mapper_.resize(cache_size_);
      last_used_time_.resize(cache_size_);
      ResetMap();
    }
  }

  /*!
   * \brief Reset mapper
   */
  void ResetMap() {
    if (!is_enough_) {
      cur_time_ = 0;
      std::fill(mapper_.begin(), mapper_.end(), -1);
      std::fill(inverse_mapper_.begin(), inverse_mapper_.end(), -1);
      std::fill(last_used_time_.begin(), last_used_time_.end(), 0);
    }
  }
  template <bool USE_DATA, bool USE_CONFIG>
  static void SetFeatureInfo(const Dataset* train_data, const Config* config,
                             std::vector<FeatureMetainfo>* feature_meta) {
    auto& ref_feature_meta = *feature_meta;
    const int num_feature = train_data->num_features();
    ref_feature_meta.resize(num_feature);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static, 512) if (num_feature >= 1024)
    for (int i = 0; i < num_feature; ++i) {
      if (USE_DATA) {
        ref_feature_meta[i].num_bin = train_data->FeatureNumBin(i);
        ref_feature_meta[i].default_bin =
            train_data->FeatureBinMapper(i)->GetDefaultBin();
        ref_feature_meta[i].missing_type =
            train_data->FeatureBinMapper(i)->missing_type();
        if (train_data->FeatureBinMapper(i)->GetMostFreqBin() == 0) {
          ref_feature_meta[i].offset = 1;
        } else {
          ref_feature_meta[i].offset = 0;
        }
        ref_feature_meta[i].bin_type =
            train_data->FeatureBinMapper(i)->bin_type();
      }
      if (USE_CONFIG) {
        const int real_fidx = train_data->RealFeatureIndex(i);
        if (!config->monotone_constraints.empty()) {
          ref_feature_meta[i].monotone_type =
              config->monotone_constraints[real_fidx];
        } else {
          ref_feature_meta[i].monotone_type = 0;
        }
        if (!config->feature_contri.empty()) {
          ref_feature_meta[i].penalty = config->feature_contri[real_fidx];
        } else {
          ref_feature_meta[i].penalty = 1.0;
        }
        ref_feature_meta[i].rand = Random(static_cast<int>(static_cast<uint32_t>(config->extra_seed) + static_cast<uint32_t>(i)));
        // not with the Dataset's fields alone: a learner may have set its own (voting: per-machine limits)
        ref_feature_meta[i].config = config;
      }
    }
  }

  /*!
   * \param on_demand Allocate an entry when Get first returns it rather than here, for learners that expect to use few
   *        of them (SmallNodeSearch). Only effective while every leaf has its own entry.
   */
  void DynamicChangeSize(const Dataset* train_data, int num_total_bin,
                        const std::vector<uint32_t>& offsets, const Config* config,
                        int cache_size, int total_size, bool on_demand = false) {
    if (feature_metas_.empty()) {
      SetFeatureInfo<true, true>(train_data, config, &feature_metas_);
      uint64_t bin_cnt_over_features = 0;
      for (int i = 0; i < train_data->num_features(); ++i) {
        bin_cnt_over_features +=
            static_cast<uint64_t>(feature_metas_[i].num_bin);
      }
      Log::Info("Total Bins %zu", static_cast<size_t>(bin_cnt_over_features));
    }
    int old_cache_size = static_cast<int>(pool_.size());
    Reset(cache_size, total_size);

    if (cache_size > old_cache_size) {
      pool_.resize(cache_size);
      buffer_slot_.resize(cache_size);
      for (int i = old_cache_size; i < cache_size; ++i) {
        buffer_slot_[i] = i;
      }
      if (!shared_) {
        store_->buffers.resize(cache_size);
      }
    }
    num_features_ = train_data->num_features();
    num_total_bin_ = num_total_bin;
    offsets_ = offsets;

    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int i = on_demand && is_enough_ ? cache_size : (is_enough_ ? old_cache_size : 0); i < cache_size; ++i) {
      OMP_LOOP_EX_BEGIN();
      if (pool_[i] == nullptr) {
        AllocateEntry(i, !shared_);
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    attached_ = false;
  }

  /*!
   * \brief Take the histogram memory from a store shared with other pools. Call before the first DynamicChangeSize.
   */
  void ShareStore(std::shared_ptr<HistogramStore> store) {
    CHECK(pool_.empty());
    store_ = std::move(store);
    shared_ = true;
  }

  /*!
   * \brief Make the histograms of a shared pool usable for the next tree. Their contents are then undefined, and
   *        stay this pool's until another pool of the same store calls Acquire().
   */
  void Acquire() {
    if (!shared_ || (attached_ && attached_generation_ == store_->generation)) {
      return;
    }
    const int cache_size = static_cast<int>(pool_.size());
    const size_t len = static_cast<size_t>(num_total_bin_) * 2;
    auto& buffers = store_->buffers;
    if (buffers.size() < pool_.size()) {
      buffers.resize(pool_.size());
    }
    bool grew = false;
    OMP_INIT_EX();
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static) reduction(|| : grew)
    for (int i = 0; i < cache_size; ++i) {
      OMP_LOOP_EX_BEGIN();
      if (pool_[i] != nullptr) {
        auto& buf = buffers[buffer_slot_[i]];
        if (buf.size() < len) {
          buf.clear();
          buf.resize(len);
          grew = true;
        }
      }
      OMP_LOOP_EX_END();
    }
    OMP_THROW_EX();
    if (grew) {
      ++store_->generation;
    }
    const int num_features = static_cast<int>(feature_metas_.size());
    #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (int i = 0; i < cache_size; ++i) {
      if (pool_[i] == nullptr) {
        continue;
      }
      hist_t* base = buffers[buffer_slot_[i]].data();
      for (int j = 0; j < num_features; ++j) {
        pool_[i][j].SetRawData(base + offsets_[j] * 2);
      }
    }
    attached_ = true;
    attached_generation_ = store_->generation;
  }

  /*!
   * \brief Lay every cached histogram out again for new training data (its total bins, per-feature offsets and
   *        the per-feature bin metadata), keeping the cache size. DynamicChangeSize allocates only the entries it
   *        adds and reads the Dataset's metadata only once, so entries kept from the old data would have its size,
   *        offsets and most frequent bins: histogram construction would write past them.
   */
  void ReLayout(const Dataset* train_data, int num_total_bin, const std::vector<uint32_t>& offsets,
                const Config* config, bool on_demand = false) {
    if (!feature_metas_.empty()) {
      SetFeatureInfo<true, false>(train_data, config, &feature_metas_);
    }
    const int cache_size = static_cast<int>(pool_.size());
    if (cache_size == 0) {
      return;
    }
    const int total_size = total_size_;
    pool_.clear();
    buffer_slot_.clear();
    if (!shared_) {
      store_->buffers.clear();
    }
    DynamicChangeSize(train_data, num_total_bin, offsets, config, cache_size, total_size, on_demand);
  }

  void ResetConfig(const Dataset* train_data, const Config* config) {
    if (train_data->num_features() == 0 || feature_metas_.empty()) {
      // nothing to re-point: a dataset without usable features has no histograms (training
      // makes constant trees), and a parameter reset must not fail on it; nor has a pool its learner never filled
      // (SerialTreeLearner::HostGrowthStateUnused)
      return;
    }
    const Config* old_config = feature_metas_[0].config;
    // SetFeatureInfo reseeds every feature's extra_trees generator; with an unchanged extra_seed, carry the streams
    // on, so a reset that changes nothing does not replay the thresholds the first trees drew
    std::vector<Random> rands;
    if (old_config->extra_seed == config->extra_seed) {
      rands.reserve(feature_metas_.size());
      for (const auto& meta : feature_metas_) {
        rands.push_back(meta.rand);
      }
    }
    SetFeatureInfo<false, true>(train_data, config, &feature_metas_);
    for (size_t i = 0; i < rands.size(); ++i) {
      feature_metas_[i].rand = rands[i];
    }
    // if need to reset the function pointers
    if (old_config->lambda_l1 != config->lambda_l1 ||
        old_config->monotone_constraints != config->monotone_constraints ||
        old_config->extra_trees != config->extra_trees ||
        old_config->max_delta_step != config->max_delta_step ||
        old_config->path_smooth != config->path_smooth) {
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
      // (also entries a smaller cache_size_ leaves unused for now: Get does not set them up again)
      for (int i = 0; i < static_cast<int>(pool_.size()); ++i) {
        for (int j = 0; pool_[i] != nullptr && j < train_data->num_features(); ++j) {
          pool_[i][j].ResetFunc();
        }
      }
    }
  }

  /*! \brief every feature's extra_trees generator, see TreeLearner::SaveDrawState */
  std::vector<Random> GetRands() const {
    std::vector<Random> rands;
    rands.reserve(feature_metas_.size());
    for (const auto& meta : feature_metas_) {
      rands.push_back(meta.rand);
    }
    return rands;
  }

  void SetRands(const std::vector<Random>& rands) {
    for (size_t i = 0; i < rands.size() && i < feature_metas_.size(); ++i) {
      feature_metas_[i].rand = rands[i];
    }
  }

  /*!
   * \brief Set additional per-tree L2 regularization ridge on every feature's metadata
   *        (used for CPU quantized Hessian ridge stabilization matching CUDA).
   */
  void SetExtraL2(double extra_l2) {
    for (auto& meta : feature_metas_) {
      meta.extra_l2 = extra_l2;
    }
  }

  /*!
   * \brief Get data for the specific index
   * \param idx which index want to get
   * \param out output data will store into this
   * \return True if this index is in the pool, False if this index is not in
   * the pool
   */
  bool Get(int idx, FeatureHistogram** out) {
    if (is_enough_) {
      if (pool_[idx] == nullptr) {
        AllocateEntry(idx, true);
      }
      *out = pool_[idx].get();
      return true;
    } else if (mapper_[idx] >= 0) {
      int slot = mapper_[idx];
      *out = pool_[slot].get();
      last_used_time_[slot] = ++cur_time_;
      return true;
    } else {
      // choose the least used slot
      int slot = static_cast<int>(ArrayArgs<int>::ArgMin(last_used_time_));
      *out = pool_[slot].get();
      last_used_time_[slot] = ++cur_time_;

      // reset previous mapper
      if (inverse_mapper_[slot] >= 0) mapper_[inverse_mapper_[slot]] = -1;

      // update current mapper
      mapper_[idx] = slot;
      inverse_mapper_[slot] = idx;
      return false;
    }
  }

  /*!
   * \brief Move data from one index to another index
   * \param src_idx
   * \param dst_idx
   */
  void Move(int src_idx, int dst_idx) {
    if (is_enough_) {
      if (src_idx == dst_idx) {
        return;
      }
      std::swap(pool_[src_idx], pool_[dst_idx]);
      std::swap(buffer_slot_[src_idx], buffer_slot_[dst_idx]);
      return;
    }
    if (mapper_[src_idx] < 0) {
      return;
    }
    if (src_idx == dst_idx) {
      return;
    }
    // Release the old destination slot before installing the source. Otherwise
    // its later eviction invalidates the destination's new mapping.
    const int old_dst_slot = mapper_[dst_idx];
    if (old_dst_slot >= 0) {
      inverse_mapper_[old_dst_slot] = -1;
      last_used_time_[old_dst_slot] = 0;
    }
    // get slot of src idx
    int slot = mapper_[src_idx];
    // reset src_idx
    mapper_[src_idx] = -1;

    // move to dst idx
    mapper_[dst_idx] = slot;
    last_used_time_[slot] = ++cur_time_;
    inverse_mapper_[slot] = dst_idx;
  }

  int cache_size() const { return cache_size_; }

  /*! \brief Whether every leaf keeps its own histograms, so a parent's are always available */
  bool caches_all_leaves() const { return is_enough_; }

  /*! \brief Per inner feature; empty before the first DynamicChangeSize */
  const std::vector<FeatureMetainfo>& feature_metas() const { return feature_metas_; }

 private:
  void AllocateEntry(int i, bool attach_buffer) {
    pool_[i].reset(new FeatureHistogram[num_features_]);
    hist_t* base = nullptr;
    if (attach_buffer) {
      const int slot = buffer_slot_[i];
      const size_t len = static_cast<size_t>(num_total_bin_) * 2;
      auto& buf = store_->buffers[slot];
      if (buf.size() < len) {
        buf.clear();
        buf.resize(len);
        if (shared_) {
          ++store_->generation;
          attached_generation_ = store_->generation;
        }
      }
      base = buf.data();
    }
    for (int j = 0; j < num_features_; ++j) {
      // a shared pool without attach_buffer points its histograms at the store in Acquire()
      pool_[i][j].Init(base != nullptr ? base + offsets_[j] * 2 : nullptr, &feature_metas_[j]);
    }
  }

  std::vector<std::unique_ptr<FeatureHistogram[]>> pool_;
  std::vector<int> buffer_slot_;
  std::shared_ptr<HistogramStore> store_;
  bool shared_ = false;
  bool attached_ = false;
  uint64_t attached_generation_ = 0;
  std::vector<FeatureMetainfo> feature_metas_;
  /*! \brief Layout of an entry */
  int num_features_ = 0;
  int num_total_bin_ = 0;
  std::vector<uint32_t> offsets_;
  int cache_size_;
  int total_size_;
  bool is_enough_ = false;
  std::vector<int> mapper_;
  std::vector<int> inverse_mapper_;
  std::vector<int> last_used_time_;
  int cur_time_ = 0;
};

}  // namespace Falcata
#endif  // FALCATA_SRC_TREELEARNER_FEATURE_HISTOGRAM_HPP_
