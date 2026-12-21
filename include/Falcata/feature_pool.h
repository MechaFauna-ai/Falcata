/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_FEATURE_POOL_H_
#define FALCATA_INCLUDE_FALCATA_FEATURE_POOL_H_

#include <Falcata/cat_ctr_pool.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace Falcata {

/*!
 * \brief Native C++/CUDA embedded feature-engineering pool ("Falcata-Prep" v2: pairwise numeric
 *        interactions + empirical-Bayes relative group-by aggregations with optional pseudo-categorical
 *        quantile binning) attached directly inside a Booster/GBDT.
 *
 * Pipeline order when composed with CatCTRPool and ObliquePool:
 *   raw[0..P) -> CatCTRPool -> FeaturePool -> ObliquePool -> Trees.
 *
 * Output layout appended after ``num_input_features``:
 *   1. ``num_interactions`` pairwise numeric features (``op`` in:
 *      0: a - b,
 *      1: a + b,
 *      2: a * b,
 *      3: a / (|b| + 1e-3),
 *      4: a / (b + (b < 0 ? -1e-3 : 1e-3)) [signed ratio, v2],
 *      5: (a - b) / (|a| + |b| + 1e-3) [normalized diff, v2],
 *      6: signed_log1p(a) - signed_log1p(b) [log-ratio, v2]),
 *      each clamped to [-1e15, 1e15] with NaN propagated cleanly.
 *   2. ``gb_features_per_spec * num_groupby`` empirical-Bayes group-by features per ``(cat_col, num_col)`` spec:
 *      - v1 (``gb_features_per_spec == 3``): ``[shrunk_mean, shrunk_std, z_score]``
 *      - v2 (``gb_features_per_spec == 5``): ``[shrunk_mean, shrunk_std, z_score, x - shrunk_mean, x / (|shrunk_mean| + shrunk_std + 1e-3)]``
 *      using sorted CSR lookup tables keyed on encoded category codes (or quantile bin codes when
 *      ``gb_bin_offsets[g] < gb_bin_offsets[g + 1]``, with half-open left-inclusive bins ``(-inf, e_0], (e_0, e_1], ...``).
 */
struct EmbeddedFeaturePool {
  static constexpr int kFormatVersionV1 = 1;
  static constexpr int kFormatVersionV2 = 2;
  static constexpr int kFormatVersionV3 = 3;
  static constexpr int kFormatVersion = 4;
  static constexpr int32_t kGroupByFeaturesV1 = 3;
  static constexpr int32_t kGroupByFeaturesV2 = 5;
  static constexpr int32_t kRowBinFeatures = 4;
  static constexpr int32_t kRowNumFeatures = 6;
  static constexpr int32_t kMaxSVDRank = 32;
  static constexpr int32_t kMaxSVDTerms = 4096;
  static constexpr double kRowZClamp = 1e6;
  static constexpr int32_t kOpDiff = 0;
  static constexpr int32_t kOpSum = 1;
  static constexpr int32_t kOpProd = 2;
  static constexpr int32_t kOpRatio = 3;
  static constexpr int32_t kOpSignedRatio = 4;
  static constexpr int32_t kOpNormDiff = 5;
  static constexpr int32_t kOpLogRatio = 6;
  static constexpr int32_t kOpMax = kOpLogRatio;
  static constexpr double kRatioEps = 1e-3;
  static constexpr double kZScoreEps = 1e-6;
  static constexpr double kMaxAbsValue = 1e15;

  int32_t format_version = kFormatVersionV2;
  int32_t gb_features_per_spec = kGroupByFeaturesV2;
  int32_t num_input_features = 0;
  int32_t num_generated_features = 0;

  // Pairwise numeric interactions: length == num_interactions
  int32_t num_interactions = 0;
  std::vector<int32_t> inter_col0;
  std::vector<int32_t> inter_col1;
  std::vector<int32_t> inter_op;

  // Group-by aggregations: length == num_groupby
  int32_t num_groupby = 0;
  double groupby_prior = 5.0;
  std::vector<int32_t> gb_cat_col;
  std::vector<int32_t> gb_num_col;
  std::vector<double> gb_global_mean;
  std::vector<double> gb_global_std;
  std::vector<int64_t> gb_table_offsets;  // [num_groupby + 1]
  std::vector<uint32_t> gb_table_keys;    // [total_entries], strictly ascending per spec
  std::vector<double> gb_table_mean;      // [total_entries], empirical-Bayes shrunk group mean
  std::vector<double> gb_table_std;       // [total_entries], empirical-Bayes shrunk group std (>= 0)

  // Optional quantile bin edges per group-by spec for pseudo-categorical numeric columns (v2+).
  // When gb_bin_offsets[g] == gb_bin_offsets[g + 1], gb_cat_col[g] is a true categorical/discrete column.
  // Otherwise, gb_bin_edges[lo..hi) holds strictly ascending split thresholds mapping finite values to
  // 1-based bin codes [1 .. (hi - lo + 1)], with non-finite values mapped to 0.
  std::vector<int64_t> gb_bin_offsets;  // [num_groupby + 1]
  std::vector<double> gb_bin_edges;     // [total_bin_edges]

  // Native frequency encoding specs (v3): sorted CSR lookup tables mapping encoded key -> log1p(cnt)/log1p(n_train).
  int32_t num_freq = 0;
  std::vector<int32_t> freq_col;      // [num_freq]
  std::vector<int64_t> freq_offsets;  // [num_freq + 1]
  std::vector<uint32_t> freq_keys;    // [total_freq_entries], strictly ascending per spec
  std::vector<double> freq_vals;      // [total_freq_entries], in [0, 1]

  // Native unsupervised row-wise summaries (v3):
  // - Binary 0/1 indicator block (emits 4 features when non-empty): sum, frac, idf_sum, idf_max.
  // - Continuous numeric block (emits 6 features when non-empty): z_mean, z_std, z_min, z_max, z_l2, nonzero_frac.
  std::vector<int32_t> row_bin_cols;
  std::vector<double> row_bin_idf;
  std::vector<int32_t> row_num_cols;
  std::vector<double> row_num_mean;
  std::vector<double> row_num_inv_std;
  int32_t num_row_stats = 0;

  // Native unsupervised sparse Truncated SVD over missingness + binary + top-K categorical one-hot indicators (v4).
  int32_t svd_rank = 0;
  int32_t svd_num_terms = 0;
  std::vector<int32_t> svd_na_cols;        // [n_na], term_id = 0..n_na-1
  std::vector<int32_t> svd_bin_cols;       // [n_bin], term_id = n_na..n_na+n_bin-1
  std::vector<int32_t> svd_cat_cols;       // [n_svd_cat]
  std::vector<int64_t> svd_cat_offsets;    // [n_svd_cat + 1]
  std::vector<uint32_t> svd_cat_keys;      // [total_cat_terms], strictly ascending per cat col
  std::vector<int32_t> svd_cat_term_ids;   // [total_cat_terms], in [0, svd_num_terms)
  std::vector<double> svd_weights;         // [svd_num_terms], IDF weights > 0
  std::vector<double> svd_V;               // [svd_num_terms * svd_rank], row-major right singular vectors

  // Sorted unique referenced input columns for sparse/dense validation.
  std::vector<int32_t> referenced_cols;

  int32_t TotalAugmentedFeatures() const {
    return num_input_features + num_generated_features;
  }

  int64_t TotalGroupbyEntries() const {
    return static_cast<int64_t>(gb_table_keys.size());
  }

  static inline double ClampAbs(double v) {
    if (std::isnan(v)) {
      return v;
    }
    if (v > kMaxAbsValue) return kMaxAbsValue;
    if (v < -kMaxAbsValue) return -kMaxAbsValue;
    return v;
  }

  static inline double SignedLog1p(double u) {
    return (u < 0.0) ? -std::log1p(-u) : std::log1p(u);
  }

  static inline double EvalInteractionOp(double a, double b, int32_t op) {
    if (!std::isfinite(a) || !std::isfinite(b)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    double val = 0.0;
    if (op == kOpDiff) {
      val = a - b;
    } else if (op == kOpSum) {
      val = a + b;
    } else if (op == kOpProd) {
      val = a * b;
    } else if (op == kOpSignedRatio) {
      const double denom = b + ((b < 0.0) ? -kRatioEps : kRatioEps);
      val = a / denom;
    } else if (op == kOpNormDiff) {
      val = (a - b) / (std::fabs(a) + std::fabs(b) + kRatioEps);
    } else if (op == kOpLogRatio) {
      val = SignedLog1p(a) - SignedLog1p(b);
    } else {
      // kOpRatio
      val = a / (std::fabs(b) + kRatioEps);
    }
    if (!std::isfinite(val)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return ClampAbs(val);
  }

  inline uint32_t EncodeGroupKey(int32_t g, double v) const {
    const int64_t blo = gb_bin_offsets[static_cast<size_t>(g)];
    const int64_t bhi = gb_bin_offsets[static_cast<size_t>(g + 1)];
    if (blo == bhi) {
      return EmbeddedCatCTRPool::EncodeCatCode(v);
    }
    if (!std::isfinite(v)) {
      return 0u;
    }
    // Quantize lookup value to float32 before comparing against float32-quantized bin edges so
    // float32 and float64 inputs produce identical bin assignments across CPU and CUDA.
    const double qv = static_cast<double>(static_cast<float>(v));
    if (!std::isfinite(qv)) {
      return 0u;
    }
    int64_t l = blo;
    int64_t r = bhi;
    while (l < r) {
      const int64_t mid = l + ((r - l) >> 1);
      if (gb_bin_edges[static_cast<size_t>(mid)] < qv) {
        l = mid + 1;
      } else {
        r = mid;
      }
    }
    return static_cast<uint32_t>(l - blo + 1);
  }

  inline uint32_t EncodeGroupKeyFloat(int32_t g, float v) const {
    const int64_t blo = gb_bin_offsets[static_cast<size_t>(g)];
    const int64_t bhi = gb_bin_offsets[static_cast<size_t>(g + 1)];
    if (blo == bhi) {
      return EmbeddedCatCTRPool::EncodeCatCodeFloat(v);
    }
    return EncodeGroupKey(g, static_cast<double>(v));
  }

  bool operator==(const EmbeddedFeaturePool& other) const {
    return format_version == other.format_version &&
           gb_features_per_spec == other.gb_features_per_spec &&
           num_input_features == other.num_input_features &&
           num_generated_features == other.num_generated_features &&
           num_interactions == other.num_interactions &&
           inter_col0 == other.inter_col0 &&
           inter_col1 == other.inter_col1 &&
           inter_op == other.inter_op &&
           num_groupby == other.num_groupby &&
           groupby_prior == other.groupby_prior &&
           gb_cat_col == other.gb_cat_col &&
           gb_num_col == other.gb_num_col &&
           gb_global_mean == other.gb_global_mean &&
           gb_global_std == other.gb_global_std &&
           gb_table_offsets == other.gb_table_offsets &&
           gb_table_keys == other.gb_table_keys &&
           gb_table_mean == other.gb_table_mean &&
           gb_table_std == other.gb_table_std &&
           gb_bin_offsets == other.gb_bin_offsets &&
           gb_bin_edges == other.gb_bin_edges &&
           num_freq == other.num_freq &&
           freq_col == other.freq_col &&
           freq_offsets == other.freq_offsets &&
           freq_keys == other.freq_keys &&
           freq_vals == other.freq_vals &&
           row_bin_cols == other.row_bin_cols &&
           row_bin_idf == other.row_bin_idf &&
           row_num_cols == other.row_num_cols &&
           row_num_mean == other.row_num_mean &&
           row_num_inv_std == other.row_num_inv_std &&
           num_row_stats == other.num_row_stats &&
           svd_rank == other.svd_rank &&
           svd_num_terms == other.svd_num_terms &&
           svd_na_cols == other.svd_na_cols &&
           svd_bin_cols == other.svd_bin_cols &&
           svd_cat_cols == other.svd_cat_cols &&
           svd_cat_offsets == other.svd_cat_offsets &&
           svd_cat_keys == other.svd_cat_keys &&
           svd_cat_term_ids == other.svd_cat_term_ids &&
           svd_weights == other.svd_weights &&
           svd_V == other.svd_V;
  }

  bool operator!=(const EmbeddedFeaturePool& other) const {
    return !(*this == other);
  }

  std::unique_ptr<EmbeddedFeaturePool> Clone() const {
    return std::unique_ptr<EmbeddedFeaturePool>(new EmbeddedFeaturePool(*this));
  }

  void ValidateAndPrepare(int32_t model_num_features_or_neg1) {
    if (format_version != kFormatVersionV1 && format_version != kFormatVersionV2 &&
        format_version != kFormatVersionV3 && format_version != kFormatVersion) {
      Log::Fatal("EmbeddedFeaturePool: unsupported format_version %d", format_version);
    }
    gb_features_per_spec = (format_version == kFormatVersionV1) ? kGroupByFeaturesV1 : kGroupByFeaturesV2;
    if (num_input_features < 1) {
      Log::Fatal("EmbeddedFeaturePool: num_input_features (%d) must be >= 1", num_input_features);
    }
    if (num_interactions < 0 || num_groupby < 0 || num_freq < 0 || svd_rank < 0 || svd_num_terms < 0) {
      Log::Fatal(
          "EmbeddedFeaturePool: num_interactions (%d), num_groupby (%d), num_freq (%d), svd_rank (%d), svd_num_terms "
          "(%d) must be >= 0",
          num_interactions, num_groupby, num_freq, svd_rank, svd_num_terms);
    }
    if (format_version < kFormatVersionV3) {
      if (num_freq > 0 || !freq_col.empty() || !freq_keys.empty() || !freq_vals.empty() ||
          !row_bin_cols.empty() || !row_bin_idf.empty() || !row_num_cols.empty() ||
          !row_num_mean.empty() || !row_num_inv_std.empty()) {
        Log::Fatal("EmbeddedFeaturePool: format version %d does not support v3 freq/row_stats fields", format_version);
      }
      if (freq_offsets.empty()) {
        freq_offsets.assign(1, 0);
      }
    }
    if (format_version < kFormatVersion) {
      if (svd_rank > 0 || svd_num_terms > 0 || !svd_na_cols.empty() || !svd_bin_cols.empty() ||
          !svd_cat_cols.empty() || !svd_cat_keys.empty() || !svd_cat_term_ids.empty() ||
          !svd_weights.empty() || !svd_V.empty()) {
        Log::Fatal("EmbeddedFeaturePool: format version %d does not support v4 sparse SVD fields", format_version);
      }
      if (svd_cat_offsets.empty()) {
        svd_cat_offsets.assign(1, 0);
      }
    }
    if (svd_rank > kMaxSVDRank) {
      Log::Fatal("EmbeddedFeaturePool: svd_rank (%d) exceeds max (%d)", svd_rank, kMaxSVDRank);
    }
    if (svd_num_terms > kMaxSVDTerms) {
      Log::Fatal("EmbeddedFeaturePool: svd_num_terms (%d) exceeds max (%d)", svd_num_terms, kMaxSVDTerms);
    }
    if (!row_bin_cols.empty() && row_bin_cols.size() != row_bin_idf.size()) {
      Log::Fatal("EmbeddedFeaturePool: row_bin_cols and row_bin_idf sizes must match");
    }
    if (row_bin_cols.empty() && !row_bin_idf.empty()) {
      Log::Fatal("EmbeddedFeaturePool: row_bin_idf must be empty when row_bin_cols is empty");
    }
    if (row_num_cols.size() != row_num_mean.size() || row_num_cols.size() != row_num_inv_std.size()) {
      Log::Fatal("EmbeddedFeaturePool: row_num_cols, row_num_mean, and row_num_inv_std sizes must match");
    }
    const int32_t n_row_bin = row_bin_cols.empty() ? 0 : kRowBinFeatures;
    const int32_t n_row_num = row_num_cols.empty() ? 0 : kRowNumFeatures;
    num_row_stats = n_row_bin + n_row_num;
    if (num_interactions == 0 && num_groupby == 0 && num_freq == 0 && num_row_stats == 0 && svd_rank == 0) {
      Log::Fatal("EmbeddedFeaturePool: pool must contain at least one generated feature");
    }
    if (!std::isfinite(groupby_prior) || groupby_prior <= 0.0) {
      Log::Fatal("EmbeddedFeaturePool: groupby_prior (%g) must be finite and > 0", groupby_prior);
    }
    const int64_t gen_i64 = static_cast<int64_t>(num_interactions) +
                            static_cast<int64_t>(num_groupby) * static_cast<int64_t>(gb_features_per_spec) +
                            static_cast<int64_t>(num_freq) + static_cast<int64_t>(num_row_stats) +
                            static_cast<int64_t>(svd_rank);
    if (gen_i64 <= 0 || gen_i64 > std::numeric_limits<int32_t>::max()) {
      Log::Fatal("EmbeddedFeaturePool: num_generated_features overflows int32");
    }
    num_generated_features = static_cast<int32_t>(gen_i64);
    const int64_t total_i64 =
        static_cast<int64_t>(num_input_features) + static_cast<int64_t>(num_generated_features);
    if (total_i64 > std::numeric_limits<int32_t>::max()) {
      Log::Fatal("EmbeddedFeaturePool: num_input_features + num_generated_features overflows int32");
    }
    if (model_num_features_or_neg1 >= 0 && total_i64 > static_cast<int64_t>(model_num_features_or_neg1)) {
      Log::Fatal("EmbeddedFeaturePool: augmented features (%d) exceeds model feature count (%d)",
                 static_cast<int32_t>(total_i64), model_num_features_or_neg1);
    }

    if (inter_col0.size() != static_cast<size_t>(num_interactions) ||
        inter_col1.size() != static_cast<size_t>(num_interactions) ||
        inter_op.size() != static_cast<size_t>(num_interactions)) {
      Log::Fatal("EmbeddedFeaturePool: interaction vector sizes must equal num_interactions (%d)", num_interactions);
    }
    const int32_t max_allowed_op = (format_version == kFormatVersionV1) ? kOpRatio : kOpMax;
    referenced_cols.clear();
    for (int32_t k = 0; k < num_interactions; ++k) {
      const int32_t c0 = inter_col0[static_cast<size_t>(k)];
      const int32_t c1 = inter_col1[static_cast<size_t>(k)];
      const int32_t op = inter_op[static_cast<size_t>(k)];
      if (c0 < 0 || c0 >= num_input_features || c1 < 0 || c1 >= num_input_features) {
        Log::Fatal("EmbeddedFeaturePool: interaction[%d] cols (%d, %d) out of range [0, %d)",
                   k, c0, c1, num_input_features);
      }
      if (op < kOpDiff || op > max_allowed_op) {
        Log::Fatal("EmbeddedFeaturePool: interaction[%d] invalid op %d for format version %d",
                   k, op, format_version);
      }
      referenced_cols.push_back(c0);
      referenced_cols.push_back(c1);
    }

    if (gb_cat_col.size() != static_cast<size_t>(num_groupby) ||
        gb_num_col.size() != static_cast<size_t>(num_groupby) ||
        gb_global_mean.size() != static_cast<size_t>(num_groupby) ||
        gb_global_std.size() != static_cast<size_t>(num_groupby)) {
      Log::Fatal("EmbeddedFeaturePool: group-by vector sizes must equal num_groupby (%d)", num_groupby);
    }
    if (gb_table_offsets.size() != static_cast<size_t>(num_groupby) + 1) {
      Log::Fatal("EmbeddedFeaturePool: gb_table_offsets size must equal num_groupby + 1");
    }
    if (gb_table_offsets[0] != 0) {
      Log::Fatal("EmbeddedFeaturePool: gb_table_offsets[0] must be 0");
    }
    if (format_version == kFormatVersionV1 && gb_bin_offsets.empty() && gb_bin_edges.empty()) {
      gb_bin_offsets.assign(static_cast<size_t>(num_groupby) + 1, 0);
    }
    if (gb_bin_offsets.size() != static_cast<size_t>(num_groupby) + 1) {
      Log::Fatal("EmbeddedFeaturePool: gb_bin_offsets size must equal num_groupby + 1");
    }
    if (gb_bin_offsets[0] != 0) {
      Log::Fatal("EmbeddedFeaturePool: gb_bin_offsets[0] must be 0");
    }
    for (int32_t g = 0; g < num_groupby; ++g) {
      const int32_t cc = gb_cat_col[static_cast<size_t>(g)];
      const int32_t nc = gb_num_col[static_cast<size_t>(g)];
      if (cc < 0 || cc >= num_input_features || nc < 0 || nc >= num_input_features) {
        Log::Fatal("EmbeddedFeaturePool: groupby[%d] cols (%d, %d) out of range [0, %d)",
                   g, cc, nc, num_input_features);
      }
      if (!std::isfinite(gb_global_mean[static_cast<size_t>(g)]) ||
          !std::isfinite(gb_global_std[static_cast<size_t>(g)]) ||
          gb_global_std[static_cast<size_t>(g)] < 0.0) {
        Log::Fatal("EmbeddedFeaturePool: groupby[%d] invalid global mean/std", g);
      }
      if (gb_table_offsets[static_cast<size_t>(g + 1)] < gb_table_offsets[static_cast<size_t>(g)]) {
        Log::Fatal("EmbeddedFeaturePool: gb_table_offsets must be non-decreasing");
      }
      if (gb_bin_offsets[static_cast<size_t>(g + 1)] < gb_bin_offsets[static_cast<size_t>(g)]) {
        Log::Fatal("EmbeddedFeaturePool: gb_bin_offsets must be non-decreasing");
      }
      referenced_cols.push_back(cc);
      referenced_cols.push_back(nc);
    }

    if (freq_col.size() != static_cast<size_t>(num_freq)) {
      Log::Fatal("EmbeddedFeaturePool: freq_col size must equal num_freq (%d)", num_freq);
    }
    if (freq_offsets.size() != static_cast<size_t>(num_freq) + 1) {
      Log::Fatal("EmbeddedFeaturePool: freq_offsets size must equal num_freq + 1");
    }
    if (freq_offsets[0] != 0) {
      Log::Fatal("EmbeddedFeaturePool: freq_offsets[0] must be 0");
    }
    for (int32_t f = 0; f < num_freq; ++f) {
      const int32_t fc = freq_col[static_cast<size_t>(f)];
      if (fc < 0 || fc >= num_input_features) {
        Log::Fatal("EmbeddedFeaturePool: freq_col[%d]=%d out of range [0, %d)", f, fc, num_input_features);
      }
      if (freq_offsets[static_cast<size_t>(f + 1)] < freq_offsets[static_cast<size_t>(f)]) {
        Log::Fatal("EmbeddedFeaturePool: freq_offsets must be non-decreasing");
      }
      referenced_cols.push_back(fc);
    }
    const int64_t total_freq = freq_offsets[static_cast<size_t>(num_freq)];
    if (total_freq < 0 ||
        freq_keys.size() != static_cast<size_t>(total_freq) ||
        freq_vals.size() != static_cast<size_t>(total_freq)) {
      Log::Fatal("EmbeddedFeaturePool: freq table lengths must equal freq_offsets[num_freq]");
    }
    for (int32_t f = 0; f < num_freq; ++f) {
      const int64_t lo = freq_offsets[static_cast<size_t>(f)];
      const int64_t hi = freq_offsets[static_cast<size_t>(f + 1)];
      for (int64_t p = lo; p < hi; ++p) {
        if (p > lo && freq_keys[static_cast<size_t>(p)] <= freq_keys[static_cast<size_t>(p - 1)]) {
          Log::Fatal("EmbeddedFeaturePool: freq_keys must be strictly ascending within spec %d", f);
        }
        if (!std::isfinite(freq_vals[static_cast<size_t>(p)]) ||
            freq_vals[static_cast<size_t>(p)] < 0.0 ||
            freq_vals[static_cast<size_t>(p)] > 1.0) {
          Log::Fatal("EmbeddedFeaturePool: invalid freq_vals entry at %" PRId64, p);
        }
      }
    }
    for (size_t j = 0; j < row_bin_cols.size(); ++j) {
      const int32_t c = row_bin_cols[j];
      if (c < 0 || c >= num_input_features) {
        Log::Fatal("EmbeddedFeaturePool: row_bin_cols[%zu]=%d out of range [0, %d)", j, c, num_input_features);
      }
      if (!std::isfinite(row_bin_idf[j]) || row_bin_idf[j] < 0.0) {
        Log::Fatal("EmbeddedFeaturePool: row_bin_idf[%zu] must be finite and >= 0", j);
      }
      referenced_cols.push_back(c);
    }
    for (size_t j = 0; j < row_num_cols.size(); ++j) {
      const int32_t c = row_num_cols[j];
      if (c < 0 || c >= num_input_features) {
        Log::Fatal("EmbeddedFeaturePool: row_num_cols[%zu]=%d out of range [0, %d)", j, c, num_input_features);
      }
      if (!std::isfinite(row_num_mean[j]) || !std::isfinite(row_num_inv_std[j]) || row_num_inv_std[j] <= 0.0) {
        Log::Fatal("EmbeddedFeaturePool: invalid row_num stats at %zu", j);
      }
      referenced_cols.push_back(c);
    }
    if (svd_rank > 0) {
      if (svd_num_terms <= 0 || svd_num_terms > kMaxSVDTerms) {
        Log::Fatal("EmbeddedFeaturePool: svd_num_terms (%d) must lie in [1, %d] when svd_rank > 0",
                   svd_num_terms, kMaxSVDTerms);
      }
      if (svd_cat_offsets.size() != svd_cat_cols.size() + 1 || svd_cat_offsets[0] != 0) {
        Log::Fatal("EmbeddedFeaturePool: invalid svd_cat_offsets");
      }
      const int64_t n_cat_keys = static_cast<int64_t>(svd_cat_keys.size());
      if (svd_cat_term_ids.size() != svd_cat_keys.size()) {
        Log::Fatal("EmbeddedFeaturePool: svd_cat_keys/term_ids length mismatch");
      }
      for (size_t ci = 0; ci < svd_cat_cols.size(); ++ci) {
        const int64_t lo = svd_cat_offsets[ci];
        const int64_t hi = svd_cat_offsets[ci + 1];
        if (lo < 0 || hi < lo || hi > n_cat_keys) {
          Log::Fatal("EmbeddedFeaturePool: svd_cat_offsets[%zu..%zu]=(%" PRId64 ", %" PRId64 ") out of bounds [0, %" PRId64 "]",
                     ci, ci + 1, lo, hi, n_cat_keys);
        }
      }
      if (svd_cat_offsets.back() != n_cat_keys) {
        Log::Fatal("EmbeddedFeaturePool: svd_cat_offsets.back() (%" PRId64 ") != svd_cat_keys.size() (%" PRId64 ")",
                   svd_cat_offsets.back(), n_cat_keys);
      }
      const size_t n_na_u = svd_na_cols.size();
      const size_t n_bin_u = svd_bin_cols.size();
      const size_t n_cat_u = svd_cat_keys.size();
      const size_t svd_num_terms_u = static_cast<size_t>(svd_num_terms);
      if (n_na_u > svd_num_terms_u || n_bin_u > svd_num_terms_u - n_na_u ||
          n_cat_u != svd_num_terms_u - n_na_u - n_bin_u) {
        Log::Fatal("EmbeddedFeaturePool: svd_num_terms (%d) != na(%zu)+bin(%zu)+cat(%zu)",
                   svd_num_terms, n_na_u, n_bin_u, n_cat_u);
      }
      if (svd_weights.size() != svd_num_terms_u ||
          svd_V.size() != svd_num_terms_u * static_cast<size_t>(svd_rank)) {
        Log::Fatal("EmbeddedFeaturePool: svd_weights/svd_V size mismatch");
      }
      for (int32_t c : svd_na_cols) {
        if (c < 0 || c >= num_input_features) Log::Fatal("EmbeddedFeaturePool: svd_na_cols out of range");
        referenced_cols.push_back(c);
      }
      for (int32_t c : svd_bin_cols) {
        if (c < 0 || c >= num_input_features) Log::Fatal("EmbeddedFeaturePool: svd_bin_cols out of range");
        referenced_cols.push_back(c);
      }
      const int32_t cat_tid_min = static_cast<int32_t>(n_na_u + n_bin_u);
      std::vector<uint8_t> term_seen(svd_num_terms_u, 0u);
      for (size_t ci = 0; ci < svd_cat_cols.size(); ++ci) {
        const int32_t c = svd_cat_cols[ci];
        if (c < 0 || c >= num_input_features) Log::Fatal("EmbeddedFeaturePool: svd_cat_cols out of range");
        const int64_t lo = svd_cat_offsets[ci];
        const int64_t hi = svd_cat_offsets[ci + 1];
        for (int64_t p = lo; p < hi; ++p) {
          if (p > lo && svd_cat_keys[static_cast<size_t>(p)] <= svd_cat_keys[static_cast<size_t>(p - 1)]) {
            Log::Fatal("EmbeddedFeaturePool: svd_cat_keys must be strictly ascending");
          }
          const int32_t tid = svd_cat_term_ids[static_cast<size_t>(p)];
          if (tid < cat_tid_min || tid >= svd_num_terms) {
            Log::Fatal("EmbeddedFeaturePool: svd_cat_term_ids[%d]=%d out of range [%d, %d)",
                       static_cast<int>(p), tid, cat_tid_min, svd_num_terms);
          }
          if (term_seen[static_cast<size_t>(tid)] != 0u) {
            Log::Fatal("EmbeddedFeaturePool: duplicate svd_cat_term_id %d", tid);
          }
          term_seen[static_cast<size_t>(tid)] = 1u;
        }
        referenced_cols.push_back(c);
      }
      for (double w : svd_weights) {
        if (!std::isfinite(w) || w <= 0.0 || w > 1e150) {
          Log::Fatal("EmbeddedFeaturePool: svd_weights must be finite in (0, 1e150]");
        }
      }
      for (double v : svd_V) {
        if (!std::isfinite(v)) Log::Fatal("EmbeddedFeaturePool: svd_V must be finite");
      }
    } else if (svd_num_terms > 0 || !svd_na_cols.empty() || !svd_bin_cols.empty() || !svd_cat_cols.empty() ||
               !svd_cat_keys.empty() || !svd_cat_term_ids.empty() || !svd_weights.empty() || !svd_V.empty() ||
               (!svd_cat_offsets.empty() && !(svd_cat_offsets.size() == 1 && svd_cat_offsets[0] == 0))) {
      Log::Fatal("EmbeddedFeaturePool: svd arrays must be empty when svd_rank == 0");
    } else if (svd_cat_offsets.empty()) {
      svd_cat_offsets.assign(1, 0);
    }
    std::sort(referenced_cols.begin(), referenced_cols.end());
    referenced_cols.erase(std::unique(referenced_cols.begin(), referenced_cols.end()), referenced_cols.end());

    const int64_t total_entries = gb_table_offsets[static_cast<size_t>(num_groupby)];
    if (total_entries < 0 ||
        gb_table_keys.size() != static_cast<size_t>(total_entries) ||
        gb_table_mean.size() != static_cast<size_t>(total_entries) ||
        gb_table_std.size() != static_cast<size_t>(total_entries)) {
      Log::Fatal("EmbeddedFeaturePool: group-by table lengths must equal gb_table_offsets[num_groupby]");
    }
    for (int32_t g = 0; g < num_groupby; ++g) {
      const int64_t lo = gb_table_offsets[static_cast<size_t>(g)];
      const int64_t hi = gb_table_offsets[static_cast<size_t>(g + 1)];
      for (int64_t p = lo; p < hi; ++p) {
        if (p > lo && gb_table_keys[static_cast<size_t>(p)] <= gb_table_keys[static_cast<size_t>(p - 1)]) {
          Log::Fatal("EmbeddedFeaturePool: gb_table_keys must be strictly ascending within spec %d", g);
        }
        if (!std::isfinite(gb_table_mean[static_cast<size_t>(p)]) ||
            !std::isfinite(gb_table_std[static_cast<size_t>(p)]) ||
            gb_table_std[static_cast<size_t>(p)] < 0.0) {
          Log::Fatal("EmbeddedFeaturePool: invalid group-by table entry at %" PRId64, p);
        }
      }
    }

    const int64_t total_bins = gb_bin_offsets[static_cast<size_t>(num_groupby)];
    if (total_bins < 0 || gb_bin_edges.size() != static_cast<size_t>(total_bins)) {
      Log::Fatal("EmbeddedFeaturePool: gb_bin_edges length must equal gb_bin_offsets[num_groupby]");
    }
    if (format_version == kFormatVersionV1 && total_bins > 0) {
      Log::Fatal("EmbeddedFeaturePool: format version 1 does not support gb_bin_edges");
    }
    for (int32_t g = 0; g < num_groupby; ++g) {
      const int64_t blo = gb_bin_offsets[static_cast<size_t>(g)];
      const int64_t bhi = gb_bin_offsets[static_cast<size_t>(g + 1)];
      for (int64_t p = blo; p < bhi; ++p) {
        if (!std::isfinite(gb_bin_edges[static_cast<size_t>(p)])) {
          Log::Fatal("EmbeddedFeaturePool: gb_bin_edges[%" PRId64 "] must be finite", p);
        }
        if (p > blo && gb_bin_edges[static_cast<size_t>(p)] <= gb_bin_edges[static_cast<size_t>(p - 1)]) {
          Log::Fatal("EmbeddedFeaturePool: gb_bin_edges must be strictly ascending within spec %d", g);
        }
      }
    }
  }

  inline int64_t LookupGroupKey(int32_t g, uint32_t key) const {
    const int64_t lo = gb_table_offsets[static_cast<size_t>(g)];
    const int64_t hi = gb_table_offsets[static_cast<size_t>(g + 1)];
    int64_t l = lo;
    int64_t r = hi;
    while (l < r) {
      const int64_t mid = l + ((r - l) >> 1);
      if (gb_table_keys[static_cast<size_t>(mid)] < key) {
        l = mid + 1;
      } else {
        r = mid;
      }
    }
    return (l < hi && gb_table_keys[static_cast<size_t>(l)] == key) ? l : -1;
  }

  inline int64_t LookupFreqKey(int32_t f, uint32_t key) const {
    const int64_t lo = freq_offsets[static_cast<size_t>(f)];
    const int64_t hi = freq_offsets[static_cast<size_t>(f + 1)];
    int64_t l = lo;
    int64_t r = hi;
    while (l < r) {
      const int64_t mid = l + ((r - l) >> 1);
      if (freq_keys[static_cast<size_t>(mid)] < key) {
        l = mid + 1;
      } else {
        r = mid;
      }
    }
    return (l < hi && freq_keys[static_cast<size_t>(l)] == key) ? l : -1;
  }

  inline int32_t LookupSVDCatTerm(size_t ci, uint32_t key) const {
    const int64_t lo = svd_cat_offsets[ci];
    const int64_t hi = svd_cat_offsets[ci + 1];
    int64_t l = lo;
    int64_t r = hi;
    while (l < r) {
      const int64_t mid = l + ((r - l) >> 1);
      if (svd_cat_keys[static_cast<size_t>(mid)] < key) {
        l = mid + 1;
      } else {
        r = mid;
      }
    }
    return (l < hi && svd_cat_keys[static_cast<size_t>(l)] == key) ? svd_cat_term_ids[static_cast<size_t>(l)] : -1;
  }

  inline void ComputeFeaturesRow(const double* in_row, double* out_row) const {
    int32_t out_idx = 0;
    for (int32_t k = 0; k < num_interactions; ++k) {
      const double a = in_row[inter_col0[static_cast<size_t>(k)]];
      const double b = in_row[inter_col1[static_cast<size_t>(k)]];
      out_row[out_idx++] =
          static_cast<double>(static_cast<float>(EvalInteractionOp(a, b, inter_op[static_cast<size_t>(k)])));
    }
    const bool emit_rel = (gb_features_per_spec == kGroupByFeaturesV2);
    for (int32_t g = 0; g < num_groupby; ++g) {
      const uint32_t key = EncodeGroupKey(g, in_row[gb_cat_col[static_cast<size_t>(g)]]);
      const double x = in_row[gb_num_col[static_cast<size_t>(g)]];
      const int64_t eidx = LookupGroupKey(g, key);
      const double mu =
          (eidx >= 0) ? gb_table_mean[static_cast<size_t>(eidx)] : gb_global_mean[static_cast<size_t>(g)];
      const double sd =
          (eidx >= 0) ? gb_table_std[static_cast<size_t>(eidx)] : gb_global_std[static_cast<size_t>(g)];
      const bool x_fin = std::isfinite(x);
      const double z = x_fin ? ClampAbs((x - mu) / (sd + kZScoreEps)) : std::numeric_limits<double>::quiet_NaN();
      out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(mu)));
      out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(sd)));
      out_row[out_idx++] = static_cast<double>(static_cast<float>(z));
      if (emit_rel) {
        const double rdiff = x_fin ? ClampAbs(x - mu) : std::numeric_limits<double>::quiet_NaN();
        const double rratio =
            x_fin ? ClampAbs(x / (std::fabs(mu) + sd + kRatioEps)) : std::numeric_limits<double>::quiet_NaN();
        out_row[out_idx++] = static_cast<double>(static_cast<float>(rdiff));
        out_row[out_idx++] = static_cast<double>(static_cast<float>(rratio));
      }
    }
    for (int32_t f = 0; f < num_freq; ++f) {
      const uint32_t key = EmbeddedCatCTRPool::EncodeCatCode(in_row[freq_col[static_cast<size_t>(f)]]);
      const int64_t eidx = LookupFreqKey(f, key);
      const double fv = (eidx >= 0) ? freq_vals[static_cast<size_t>(eidx)] : 0.0;
      out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(fv)));
    }
    if (!row_bin_cols.empty()) {
      int32_t n_fin = 0;
      int32_t n_pos = 0;
      double idf_sum = 0.0;
      double idf_max = 0.0;
      for (size_t j = 0; j < row_bin_cols.size(); ++j) {
        const double x = in_row[row_bin_cols[j]];
        if (std::isfinite(x)) {
          ++n_fin;
          if (x > 0.5) {
            ++n_pos;
            const double w = row_bin_idf[j];
            idf_sum += w;
            if (w > idf_max) idf_max = w;
          }
        }
      }
      if (n_fin > 0) {
        out_row[out_idx++] = static_cast<double>(static_cast<float>(static_cast<double>(n_pos)));
        out_row[out_idx++] =
            static_cast<double>(static_cast<float>(static_cast<double>(n_pos) / static_cast<double>(n_fin)));
        out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(idf_sum)));
        out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(idf_max)));
      } else {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        out_row[out_idx++] = qnan;
        out_row[out_idx++] = qnan;
        out_row[out_idx++] = qnan;
        out_row[out_idx++] = qnan;
      }
    }
    if (!row_num_cols.empty()) {
      int32_t n_fin = 0;
      int32_t n_nz = 0;
      double mean = 0.0;
      double m2 = 0.0;
      double sum_sq = 0.0;
      double z_min = std::numeric_limits<double>::infinity();
      double z_max = -std::numeric_limits<double>::infinity();
      for (size_t j = 0; j < row_num_cols.size(); ++j) {
        const double x = in_row[row_num_cols[j]];
        if (std::isfinite(x)) {
          if (x != 0.0) ++n_nz;
          double z = (x - row_num_mean[j]) * row_num_inv_std[j];
          if (z > kRowZClamp) z = kRowZClamp;
          if (z < -kRowZClamp) z = -kRowZClamp;
          ++n_fin;
          const double delta = z - mean;
          mean += delta / static_cast<double>(n_fin);
          m2 += delta * (z - mean);
          sum_sq += z * z;
          if (z < z_min) z_min = z;
          if (z > z_max) z_max = z;
        }
      }
      if (n_fin > 0) {
        const double dn = static_cast<double>(n_fin);
        out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(mean)));
        out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(std::sqrt(std::max(0.0, m2 / dn)))));
        out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(z_min)));
        out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(z_max)));
        out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(std::sqrt(std::max(0.0, sum_sq / dn)))));
        out_row[out_idx++] = static_cast<double>(static_cast<float>(static_cast<double>(n_nz) / dn));
      } else {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        for (int32_t k = 0; k < kRowNumFeatures; ++k) out_row[out_idx++] = qnan;
      }
    }
    if (svd_rank > 0) {
      double acc[kMaxSVDRank];
      for (int32_t r = 0; r < svd_rank; ++r) acc[r] = 0.0;
      double norm_sq = 0.0;
      const int32_t n_na = static_cast<int32_t>(svd_na_cols.size());
      for (int32_t j = 0; j < n_na; ++j) {
        const double x = in_row[svd_na_cols[static_cast<size_t>(j)]];
        if (!std::isfinite(x)) {
          const double w = svd_weights[static_cast<size_t>(j)];
          norm_sq += w * w;
          const double* vr = svd_V.data() + static_cast<size_t>(j) * static_cast<size_t>(svd_rank);
          for (int32_t r = 0; r < svd_rank; ++r) acc[r] += w * vr[r];
        }
      }
      const int32_t n_bin = static_cast<int32_t>(svd_bin_cols.size());
      for (int32_t j = 0; j < n_bin; ++j) {
        const double x = in_row[svd_bin_cols[static_cast<size_t>(j)]];
        if (std::isfinite(x) && x > 0.5) {
          const int32_t tid = n_na + j;
          const double w = svd_weights[static_cast<size_t>(tid)];
          norm_sq += w * w;
          const double* vr = svd_V.data() + static_cast<size_t>(tid) * static_cast<size_t>(svd_rank);
          for (int32_t r = 0; r < svd_rank; ++r) acc[r] += w * vr[r];
        }
      }
      for (size_t ci = 0; ci < svd_cat_cols.size(); ++ci) {
        const uint32_t key = EmbeddedCatCTRPool::EncodeCatCode(in_row[svd_cat_cols[ci]]);
        const int32_t tid = LookupSVDCatTerm(ci, key);
        if (tid >= 0) {
          const double w = svd_weights[static_cast<size_t>(tid)];
          norm_sq += w * w;
          const double* vr = svd_V.data() + static_cast<size_t>(tid) * static_cast<size_t>(svd_rank);
          for (int32_t r = 0; r < svd_rank; ++r) acc[r] += w * vr[r];
        }
      }
      const double inv_n = (norm_sq > 0.0) ? (1.0 / std::sqrt(norm_sq)) : 0.0;
      for (int32_t r = 0; r < svd_rank; ++r) {
        out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(acc[r] * inv_n)));
      }
    }
  }

  inline void ComputeFeaturesRowFloat(const float* in_row, float* out_row) const {
    int32_t out_idx = 0;
    for (int32_t k = 0; k < num_interactions; ++k) {
      const double a = static_cast<double>(in_row[inter_col0[static_cast<size_t>(k)]]);
      const double b = static_cast<double>(in_row[inter_col1[static_cast<size_t>(k)]]);
      out_row[out_idx++] = static_cast<float>(EvalInteractionOp(a, b, inter_op[static_cast<size_t>(k)]));
    }
    const bool emit_rel = (gb_features_per_spec == kGroupByFeaturesV2);
    for (int32_t g = 0; g < num_groupby; ++g) {
      const uint32_t key = EncodeGroupKeyFloat(g, in_row[gb_cat_col[static_cast<size_t>(g)]]);
      const double x = static_cast<double>(in_row[gb_num_col[static_cast<size_t>(g)]]);
      const int64_t eidx = LookupGroupKey(g, key);
      const double mu =
          (eidx >= 0) ? gb_table_mean[static_cast<size_t>(eidx)] : gb_global_mean[static_cast<size_t>(g)];
      const double sd =
          (eidx >= 0) ? gb_table_std[static_cast<size_t>(eidx)] : gb_global_std[static_cast<size_t>(g)];
      const bool x_fin = std::isfinite(x);
      const double z = x_fin ? ClampAbs((x - mu) / (sd + kZScoreEps)) : std::numeric_limits<double>::quiet_NaN();
      out_row[out_idx++] = static_cast<float>(ClampAbs(mu));
      out_row[out_idx++] = static_cast<float>(ClampAbs(sd));
      out_row[out_idx++] = static_cast<float>(z);
      if (emit_rel) {
        const double rdiff = x_fin ? ClampAbs(x - mu) : std::numeric_limits<double>::quiet_NaN();
        const double rratio =
            x_fin ? ClampAbs(x / (std::fabs(mu) + sd + kRatioEps)) : std::numeric_limits<double>::quiet_NaN();
        out_row[out_idx++] = static_cast<float>(rdiff);
        out_row[out_idx++] = static_cast<float>(rratio);
      }
    }
    for (int32_t f = 0; f < num_freq; ++f) {
      const uint32_t key = EmbeddedCatCTRPool::EncodeCatCodeFloat(in_row[freq_col[static_cast<size_t>(f)]]);
      const int64_t eidx = LookupFreqKey(f, key);
      const double fv = (eidx >= 0) ? freq_vals[static_cast<size_t>(eidx)] : 0.0;
      out_row[out_idx++] = static_cast<float>(ClampAbs(fv));
    }
    if (!row_bin_cols.empty()) {
      int32_t n_fin = 0;
      int32_t n_pos = 0;
      double idf_sum = 0.0;
      double idf_max = 0.0;
      for (size_t j = 0; j < row_bin_cols.size(); ++j) {
        const double x = static_cast<double>(in_row[row_bin_cols[j]]);
        if (std::isfinite(x)) {
          ++n_fin;
          if (x > 0.5) {
            ++n_pos;
            const double w = row_bin_idf[j];
            idf_sum += w;
            if (w > idf_max) idf_max = w;
          }
        }
      }
      if (n_fin > 0) {
        out_row[out_idx++] = static_cast<float>(static_cast<double>(n_pos));
        out_row[out_idx++] = static_cast<float>(static_cast<double>(n_pos) / static_cast<double>(n_fin));
        out_row[out_idx++] = static_cast<float>(ClampAbs(idf_sum));
        out_row[out_idx++] = static_cast<float>(ClampAbs(idf_max));
      } else {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        out_row[out_idx++] = qnan;
        out_row[out_idx++] = qnan;
        out_row[out_idx++] = qnan;
        out_row[out_idx++] = qnan;
      }
    }
    if (!row_num_cols.empty()) {
      int32_t n_fin = 0;
      int32_t n_nz = 0;
      double mean = 0.0;
      double m2 = 0.0;
      double sum_sq = 0.0;
      double z_min = std::numeric_limits<double>::infinity();
      double z_max = -std::numeric_limits<double>::infinity();
      for (size_t j = 0; j < row_num_cols.size(); ++j) {
        const double x = static_cast<double>(in_row[row_num_cols[j]]);
        if (std::isfinite(x)) {
          if (x != 0.0) ++n_nz;
          double z = (x - row_num_mean[j]) * row_num_inv_std[j];
          if (z > kRowZClamp) z = kRowZClamp;
          if (z < -kRowZClamp) z = -kRowZClamp;
          ++n_fin;
          const double delta = z - mean;
          mean += delta / static_cast<double>(n_fin);
          m2 += delta * (z - mean);
          sum_sq += z * z;
          if (z < z_min) z_min = z;
          if (z > z_max) z_max = z;
        }
      }
      if (n_fin > 0) {
        const double dn = static_cast<double>(n_fin);
        out_row[out_idx++] = static_cast<float>(ClampAbs(mean));
        out_row[out_idx++] = static_cast<float>(ClampAbs(std::sqrt(std::max(0.0, m2 / dn))));
        out_row[out_idx++] = static_cast<float>(ClampAbs(z_min));
        out_row[out_idx++] = static_cast<float>(ClampAbs(z_max));
        out_row[out_idx++] = static_cast<float>(ClampAbs(std::sqrt(std::max(0.0, sum_sq / dn))));
        out_row[out_idx++] = static_cast<float>(static_cast<double>(n_nz) / dn);
      } else {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (int32_t k = 0; k < kRowNumFeatures; ++k) out_row[out_idx++] = qnan;
      }
    }
    if (svd_rank > 0) {
      double acc[kMaxSVDRank];
      for (int32_t r = 0; r < svd_rank; ++r) acc[r] = 0.0;
      double norm_sq = 0.0;
      const int32_t n_na = static_cast<int32_t>(svd_na_cols.size());
      for (int32_t j = 0; j < n_na; ++j) {
        const double x = static_cast<double>(in_row[svd_na_cols[static_cast<size_t>(j)]]);
        if (!std::isfinite(x)) {
          const double w = svd_weights[static_cast<size_t>(j)];
          norm_sq += w * w;
          const double* vr = svd_V.data() + static_cast<size_t>(j) * static_cast<size_t>(svd_rank);
          for (int32_t r = 0; r < svd_rank; ++r) acc[r] += w * vr[r];
        }
      }
      const int32_t n_bin = static_cast<int32_t>(svd_bin_cols.size());
      for (int32_t j = 0; j < n_bin; ++j) {
        const double x = static_cast<double>(in_row[svd_bin_cols[static_cast<size_t>(j)]]);
        if (std::isfinite(x) && x > 0.5) {
          const int32_t tid = n_na + j;
          const double w = svd_weights[static_cast<size_t>(tid)];
          norm_sq += w * w;
          const double* vr = svd_V.data() + static_cast<size_t>(tid) * static_cast<size_t>(svd_rank);
          for (int32_t r = 0; r < svd_rank; ++r) acc[r] += w * vr[r];
        }
      }
      for (size_t ci = 0; ci < svd_cat_cols.size(); ++ci) {
        const uint32_t key = EmbeddedCatCTRPool::EncodeCatCodeFloat(in_row[svd_cat_cols[ci]]);
        const int32_t tid = LookupSVDCatTerm(ci, key);
        if (tid >= 0) {
          const double w = svd_weights[static_cast<size_t>(tid)];
          norm_sq += w * w;
          const double* vr = svd_V.data() + static_cast<size_t>(tid) * static_cast<size_t>(svd_rank);
          for (int32_t r = 0; r < svd_rank; ++r) acc[r] += w * vr[r];
        }
      }
      const double inv_n = (norm_sq > 0.0) ? (1.0 / std::sqrt(norm_sq)) : 0.0;
      for (int32_t r = 0; r < svd_rank; ++r) {
        out_row[out_idx++] = static_cast<float>(ClampAbs(acc[r] * inv_n));
      }
    }
  }

  void AppendToModelString(std::string* out) const {
    std::ostringstream ss;
    ss << std::setprecision(17);
    ss << "\nfeature_pool:\n";
    ss << "version=" << format_version << "\n";
    ss << "num_input_features=" << num_input_features << "\n";
    ss << "num_interactions=" << num_interactions << "\n";
    ss << "num_groupby=" << num_groupby << "\n";
    ss << "groupby_prior=" << groupby_prior << "\n";
    ss << "inter_col0=";
    for (size_t i = 0; i < inter_col0.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << inter_col0[i];
    }
    ss << "\ninter_col1=";
    for (size_t i = 0; i < inter_col1.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << inter_col1[i];
    }
    ss << "\ninter_op=";
    for (size_t i = 0; i < inter_op.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << inter_op[i];
    }
    ss << "\ngb_cat_col=";
    for (size_t i = 0; i < gb_cat_col.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << gb_cat_col[i];
    }
    ss << "\ngb_num_col=";
    for (size_t i = 0; i < gb_num_col.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << gb_num_col[i];
    }
    ss << "\ngb_global_mean=";
    for (size_t i = 0; i < gb_global_mean.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << gb_global_mean[i];
    }
    ss << "\ngb_global_std=";
    for (size_t i = 0; i < gb_global_std.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << gb_global_std[i];
    }
    ss << "\ngb_table_offsets=";
    for (size_t i = 0; i < gb_table_offsets.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << gb_table_offsets[i];
    }
    ss << "\ngb_table_keys=";
    for (size_t i = 0; i < gb_table_keys.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << gb_table_keys[i];
    }
    ss << "\ngb_table_mean=";
    for (size_t i = 0; i < gb_table_mean.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << gb_table_mean[i];
    }
    ss << "\ngb_table_std=";
    for (size_t i = 0; i < gb_table_std.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << gb_table_std[i];
    }
    if (format_version >= kFormatVersionV2) {
      ss << "\ngb_bin_offsets=";
      for (size_t i = 0; i < gb_bin_offsets.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << gb_bin_offsets[i];
      }
      ss << "\ngb_bin_edges=";
      for (size_t i = 0; i < gb_bin_edges.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << gb_bin_edges[i];
      }
    }
    if (format_version >= kFormatVersionV3) {
      ss << "\nnum_freq=" << num_freq;
      ss << "\nfreq_col=";
      for (size_t i = 0; i < freq_col.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << freq_col[i];
      }
      ss << "\nfreq_offsets=";
      for (size_t i = 0; i < freq_offsets.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << freq_offsets[i];
      }
      ss << "\nfreq_keys=";
      for (size_t i = 0; i < freq_keys.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << freq_keys[i];
      }
      ss << "\nfreq_vals=";
      for (size_t i = 0; i < freq_vals.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << freq_vals[i];
      }
      ss << "\nrow_bin_cols=";
      for (size_t i = 0; i < row_bin_cols.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << row_bin_cols[i];
      }
      ss << "\nrow_bin_idf=";
      for (size_t i = 0; i < row_bin_idf.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << row_bin_idf[i];
      }
      ss << "\nrow_num_cols=";
      for (size_t i = 0; i < row_num_cols.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << row_num_cols[i];
      }
      ss << "\nrow_num_mean=";
      for (size_t i = 0; i < row_num_mean.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << row_num_mean[i];
      }
      ss << "\nrow_num_inv_std=";
      for (size_t i = 0; i < row_num_inv_std.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << row_num_inv_std[i];
      }
    }
    if (format_version >= kFormatVersion) {
      ss << "\nsvd_rank=" << svd_rank;
      ss << "\nsvd_num_terms=" << svd_num_terms;
      ss << "\nsvd_na_cols=";
      for (size_t i = 0; i < svd_na_cols.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << svd_na_cols[i];
      }
      ss << "\nsvd_bin_cols=";
      for (size_t i = 0; i < svd_bin_cols.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << svd_bin_cols[i];
      }
      ss << "\nsvd_cat_cols=";
      for (size_t i = 0; i < svd_cat_cols.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << svd_cat_cols[i];
      }
      ss << "\nsvd_cat_offsets=";
      for (size_t i = 0; i < svd_cat_offsets.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << svd_cat_offsets[i];
      }
      ss << "\nsvd_cat_keys=";
      for (size_t i = 0; i < svd_cat_keys.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << svd_cat_keys[i];
      }
      ss << "\nsvd_cat_term_ids=";
      for (size_t i = 0; i < svd_cat_term_ids.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << svd_cat_term_ids[i];
      }
      ss << "\nsvd_weights=";
      for (size_t i = 0; i < svd_weights.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << svd_weights[i];
      }
      ss << "\nsvd_V=";
      for (size_t i = 0; i < svd_V.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << svd_V[i];
      }
    }
    ss << "\nend of feature_pool\n";
    out->append(ss.str());
  }

  static std::unique_ptr<EmbeddedFeaturePool> ParseFromLines(
      const std::vector<std::string>& lines, int32_t model_num_features) {
    auto pool = std::unique_ptr<EmbeddedFeaturePool>(new EmbeddedFeaturePool());
    int version = -1;
    bool has_in = false, has_ni = false, has_ng = false, has_pr = false;
    bool has_ic0 = false, has_ic1 = false, has_iop = false;
    bool has_gc = false, has_gn = false, has_gm = false, has_gs = false;
    bool has_off = false, has_keys = false, has_tm = false, has_ts = false;
    bool has_boff = false, has_bedg = false;
    bool has_nf = false, has_fc = false, has_foff = false, has_fk = false, has_fv = false;
    bool has_rbc = false, has_rbi = false, has_rnc = false, has_rnm = false, has_rns = false;
    bool has_sr = false, has_snt = false, has_sna = false, has_sbin = false, has_scat = false;
    bool has_soff = false, has_skeys = false, has_stids = false, has_sw = false, has_sv = false;
    for (const auto& line : lines) {
      if (line.empty()) continue;
      const size_t eq = line.find('=');
      if (eq == std::string::npos) {
        Log::Fatal("Model format error: invalid line in feature_pool section: %s", line.c_str());
      }
      const std::string key = line.substr(0, eq);
      const std::string val = line.substr(eq + 1);
      if (key == "version") {
        Common::Atoi(val.c_str(), &version);
      } else if (key == "num_input_features") {
        Common::Atoi(val.c_str(), &pool->num_input_features);
        has_in = true;
      } else if (key == "num_interactions") {
        Common::Atoi(val.c_str(), &pool->num_interactions);
        has_ni = true;
      } else if (key == "num_groupby") {
        Common::Atoi(val.c_str(), &pool->num_groupby);
        has_ng = true;
      } else if (key == "groupby_prior") {
        auto parsed = Common::StringToArray<double>(val, ' ');
        if (parsed.size() != 1) {
          Log::Fatal("Model format error: invalid groupby_prior '%s' in feature_pool section", val.c_str());
        }
        pool->groupby_prior = parsed[0];
        has_pr = true;
      } else if (key == "inter_col0") {
        pool->inter_col0 = Common::StringToArray<int32_t>(val, ' ');
        has_ic0 = true;
      } else if (key == "inter_col1") {
        pool->inter_col1 = Common::StringToArray<int32_t>(val, ' ');
        has_ic1 = true;
      } else if (key == "inter_op") {
        pool->inter_op = Common::StringToArray<int32_t>(val, ' ');
        has_iop = true;
      } else if (key == "gb_cat_col") {
        pool->gb_cat_col = Common::StringToArray<int32_t>(val, ' ');
        has_gc = true;
      } else if (key == "gb_num_col") {
        pool->gb_num_col = Common::StringToArray<int32_t>(val, ' ');
        has_gn = true;
      } else if (key == "gb_global_mean") {
        pool->gb_global_mean = Common::StringToArray<double>(val, ' ');
        has_gm = true;
      } else if (key == "gb_global_std") {
        pool->gb_global_std = Common::StringToArray<double>(val, ' ');
        has_gs = true;
      } else if (key == "gb_table_offsets") {
        pool->gb_table_offsets = Common::StringToArray<int64_t>(val, ' ');
        has_off = true;
      } else if (key == "gb_table_keys") {
        pool->gb_table_keys = Common::StringToArray<uint32_t>(val, ' ');
        has_keys = true;
      } else if (key == "gb_table_mean") {
        pool->gb_table_mean = Common::StringToArray<double>(val, ' ');
        has_tm = true;
      } else if (key == "gb_table_std") {
        pool->gb_table_std = Common::StringToArray<double>(val, ' ');
        has_ts = true;
      } else if (key == "gb_bin_offsets") {
        pool->gb_bin_offsets = Common::StringToArray<int64_t>(val, ' ');
        has_boff = true;
      } else if (key == "gb_bin_edges") {
        pool->gb_bin_edges = Common::StringToArray<double>(val, ' ');
        has_bedg = true;
      } else if (key == "num_freq") {
        Common::Atoi(val.c_str(), &pool->num_freq);
        has_nf = true;
      } else if (key == "freq_col") {
        pool->freq_col = Common::StringToArray<int32_t>(val, ' ');
        has_fc = true;
      } else if (key == "freq_offsets") {
        pool->freq_offsets = Common::StringToArray<int64_t>(val, ' ');
        has_foff = true;
      } else if (key == "freq_keys") {
        pool->freq_keys = Common::StringToArray<uint32_t>(val, ' ');
        has_fk = true;
      } else if (key == "freq_vals") {
        pool->freq_vals = Common::StringToArray<double>(val, ' ');
        has_fv = true;
      } else if (key == "row_bin_cols") {
        pool->row_bin_cols = Common::StringToArray<int32_t>(val, ' ');
        has_rbc = true;
      } else if (key == "row_bin_idf") {
        pool->row_bin_idf = Common::StringToArray<double>(val, ' ');
        has_rbi = true;
      } else if (key == "row_num_cols") {
        pool->row_num_cols = Common::StringToArray<int32_t>(val, ' ');
        has_rnc = true;
      } else if (key == "row_num_mean") {
        pool->row_num_mean = Common::StringToArray<double>(val, ' ');
        has_rnm = true;
      } else if (key == "row_num_inv_std") {
        pool->row_num_inv_std = Common::StringToArray<double>(val, ' ');
        has_rns = true;
      } else if (key == "svd_rank") {
        if (!Common::AtoiAndCheck(val.c_str(), &pool->svd_rank)) {
          Log::Fatal("EmbeddedFeaturePool: invalid svd_rank '%s'", val.c_str());
        }
        has_sr = true;
      } else if (key == "svd_num_terms") {
        if (!Common::AtoiAndCheck(val.c_str(), &pool->svd_num_terms)) {
          Log::Fatal("EmbeddedFeaturePool: invalid svd_num_terms '%s'", val.c_str());
        }
        has_snt = true;
      } else if (key == "svd_na_cols") {
        pool->svd_na_cols = Common::StringToArray<int32_t>(val, ' ');
        has_sna = true;
      } else if (key == "svd_bin_cols") {
        pool->svd_bin_cols = Common::StringToArray<int32_t>(val, ' ');
        has_sbin = true;
      } else if (key == "svd_cat_cols") {
        pool->svd_cat_cols = Common::StringToArray<int32_t>(val, ' ');
        has_scat = true;
      } else if (key == "svd_cat_offsets") {
        pool->svd_cat_offsets = Common::StringToArray<int64_t>(val, ' ');
        has_soff = true;
      } else if (key == "svd_cat_keys") {
        pool->svd_cat_keys = Common::StringToArray<uint32_t>(val, ' ');
        has_skeys = true;
      } else if (key == "svd_cat_term_ids") {
        pool->svd_cat_term_ids = Common::StringToArray<int32_t>(val, ' ');
        has_stids = true;
      } else if (key == "svd_weights") {
        pool->svd_weights = Common::StringToArray<double>(val, ' ');
        has_sw = true;
      } else if (key == "svd_V") {
        pool->svd_V = Common::StringToArray<double>(val, ' ');
        has_sv = true;
      } else {
        Log::Fatal("Model format error: unknown key '%s' in feature_pool section", key.c_str());
      }
    }
    if (version != kFormatVersionV1 && version != kFormatVersionV2 &&
        version != kFormatVersionV3 && version != kFormatVersion) {
      Log::Fatal("EmbeddedFeaturePool: unsupported format version %d (expected 1..%d)",
                 version, kFormatVersion);
    }
    if (!has_in || !has_ni || !has_ng || !has_pr || !has_ic0 || !has_ic1 || !has_iop ||
        !has_gc || !has_gn || !has_gm || !has_gs || !has_off || !has_keys || !has_tm || !has_ts) {
      Log::Fatal("EmbeddedFeaturePool: missing required field(s) in feature_pool section");
    }
    if (version >= kFormatVersionV2 && (!has_boff || !has_bedg)) {
      Log::Fatal("EmbeddedFeaturePool: version %d requires gb_bin_offsets and gb_bin_edges", version);
    }
    if (version == kFormatVersionV1 && (has_boff || has_bedg)) {
      Log::Fatal("EmbeddedFeaturePool: version 1 does not allow gb_bin_offsets or gb_bin_edges");
    }
    const bool any_v3 = has_nf || has_fc || has_foff || has_fk || has_fv ||
                        has_rbc || has_rbi || has_rnc || has_rnm || has_rns;
    const bool all_v3 = has_nf && has_fc && has_foff && has_fk && has_fv &&
                        has_rbc && has_rbi && has_rnc && has_rnm && has_rns;
    if (version >= kFormatVersionV3 && !all_v3) {
      Log::Fatal("EmbeddedFeaturePool: version %d requires all freq and row_stats fields", version);
    }
    if (version < kFormatVersionV3 && any_v3) {
      Log::Fatal("EmbeddedFeaturePool: version %d does not allow v3 freq/row_stats fields", version);
    }
    const bool any_v4 = has_sr || has_snt || has_sna || has_sbin || has_scat ||
                        has_soff || has_skeys || has_stids || has_sw || has_sv;
    const bool all_v4 = has_sr && has_snt && has_sna && has_sbin && has_scat &&
                        has_soff && has_skeys && has_stids && has_sw && has_sv;
    if (version >= kFormatVersion && !all_v4) {
      Log::Fatal("EmbeddedFeaturePool: version 4 requires all sparse SVD fields");
    }
    if (version < kFormatVersion && any_v4) {
      Log::Fatal("EmbeddedFeaturePool: version %d does not allow v4 sparse SVD fields", version);
    }
    pool->format_version = version;
    pool->gb_features_per_spec = (version == kFormatVersionV1) ? kGroupByFeaturesV1 : kGroupByFeaturesV2;
    pool->ValidateAndPrepare(model_num_features);
    return pool;
  }
};

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_FEATURE_POOL_H_
