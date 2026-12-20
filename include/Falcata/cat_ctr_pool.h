/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_CAT_CTR_POOL_H_
#define FALCATA_INCLUDE_FALCATA_CAT_CTR_POOL_H_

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
 * \brief CatBoost-style categorical CTR (Ordered/Out-of-Fold Target Statistics + Frequency)
 *        and pairwise categorical combination pool embedded inside a Booster/GBDT.
 *
 * When attached to a model trained on ``[raw_0..raw_{P-1}, ctr_0..ctr_{K-1}, (optional oblique...)]``,
 * callers supply only the ``P = num_raw_features`` raw input columns to CPU or CUDA prediction APIs;
 * the native engine evaluates all 1-way and 2-way categorical lookup tables on the fly without
 * Python or external sidecars.
 *
 * Each spec ``s`` emits ``1 + num_targets * num_priors`` float features:
 *   - ``log1p(count)`` (frequency / counter CTR)
 *   - For each target channel ``t in [0, num_targets)`` and each smoothing prior ``prior_p``:
 *     ``(sum_{t} + prior_p * global_priors[t]) / (count + prior_p)``
 * For scalar tasks (binary/regression), ``num_targets == 1`` (format v1). For multiclass tasks
 * with ``C`` classes, ``num_targets == C`` (format v2) and ``sum_t`` is the class-``t`` count.
 * Missing / NaN / negative category codes encode to bucket ``0`` (learning missing-value statistics
 * when present in training data). Unseen non-negative category codes (and missing codes absent from
 * training) fall back cleanly to ``count = 0, sum_t = 0`` (frequency 0.0, target statistics = ``global_priors``).
 */
struct EmbeddedCatCTRPool {
  static constexpr int kFormatVersion = 1;
  static constexpr int kMulticlassFormatVersion = 2;
  static constexpr int32_t kMaxTargets = 64;

  int32_t num_raw_features = 0;
  int32_t num_ctr_features = 0;
  int32_t num_targets = 1;
  double global_prior = 0.0;
  std::vector<double> global_priors;  // [num_targets]; for num_targets == 1 equals {global_prior}
  std::vector<double> priors;         // [num_priors], each > 0
  int32_t num_specs = 0;
  std::vector<int32_t> spec_col0;   // [num_specs], each in [0, num_raw_features)
  std::vector<int32_t> spec_col1;   // [num_specs], -1 for 1-way or in [0, num_raw_features) for 2-way
  std::vector<int64_t> table_offsets;  // [num_specs + 1]
  std::vector<uint64_t> table_keys;    // [total_entries], strictly ascending per spec
  std::vector<float> table_counts;     // [total_entries]
  std::vector<float> table_sums;       // [total_entries * num_targets], row-major [entry * num_targets + t]

  // Cached float32 copies and sorted unique referenced raw column indices for hot-path predict.
  std::vector<float> priors_f32;
  std::vector<float> global_priors_f32;
  float global_prior_f32 = 0.0f;
  std::vector<int32_t> referenced_cols;

  int32_t TotalAugmentedFeatures() const {
    return num_raw_features + num_ctr_features;
  }

  int32_t FeaturesPerSpec() const {
    return 1 + num_targets * static_cast<int32_t>(priors.size());
  }

  int64_t TotalEntries() const {
    return static_cast<int64_t>(table_keys.size());
  }

  static inline uint32_t EncodeCatCode(double v) {
    if (!std::isfinite(v) || v < 0.0) {
      return 0u;
    }
    const double r = std::floor(v + 0.5);
    if (r < 0.0 || r > 2147483646.0) {
      return 0u;
    }
    return static_cast<uint32_t>(static_cast<int64_t>(r)) + 1u;
  }

  static inline uint32_t EncodeCatCodeFloat(float v) {
    if (!std::isfinite(v) || v < 0.0f) {
      return 0u;
    }
    const double r = std::floor(static_cast<double>(v) + 0.5);
    if (r < 0.0 || r > 2147483646.0) {
      return 0u;
    }
    return static_cast<uint32_t>(static_cast<int64_t>(r)) + 1u;
  }

  static inline uint64_t PackKey(uint32_t k0, uint32_t k1, bool is_pair) {
    if (!is_pair) {
      return static_cast<uint64_t>(k0);
    }
    return (static_cast<uint64_t>(k0) << 32) | static_cast<uint64_t>(k1);
  }

  bool operator==(const EmbeddedCatCTRPool& other) const {
    return num_raw_features == other.num_raw_features &&
           num_ctr_features == other.num_ctr_features &&
           num_targets == other.num_targets &&
           global_prior == other.global_prior &&
           global_priors == other.global_priors &&
           priors == other.priors &&
           num_specs == other.num_specs &&
           spec_col0 == other.spec_col0 &&
           spec_col1 == other.spec_col1 &&
           table_offsets == other.table_offsets &&
           table_keys == other.table_keys &&
           table_counts == other.table_counts &&
           table_sums == other.table_sums;
  }

  bool operator!=(const EmbeddedCatCTRPool& other) const {
    return !(*this == other);
  }

  std::unique_ptr<EmbeddedCatCTRPool> Clone() const {
    return std::unique_ptr<EmbeddedCatCTRPool>(new EmbeddedCatCTRPool(*this));
  }

  void ValidateAndPrepare(int32_t model_num_features_or_neg1) {
    if (num_raw_features < 1) {
      Log::Fatal("EmbeddedCatCTRPool: num_raw_features (%d) must be >= 1", num_raw_features);
    }
    if (num_specs < 1) {
      Log::Fatal("EmbeddedCatCTRPool: num_specs (%d) must be >= 1", num_specs);
    }
    if (num_targets < 1 || num_targets > kMaxTargets) {
      Log::Fatal("EmbeddedCatCTRPool: num_targets (%d) must lie in [1, %d]", num_targets, kMaxTargets);
    }
    if (priors.empty()) {
      Log::Fatal("EmbeddedCatCTRPool: priors must be non-empty");
    }
    if (num_targets == 1 && global_priors.empty()) {
      global_priors.push_back(global_prior);
    }
    if (global_priors.size() != static_cast<size_t>(num_targets)) {
      Log::Fatal("EmbeddedCatCTRPool: global_priors size (%zu) must equal num_targets (%d)",
                 global_priors.size(), num_targets);
    }
    global_priors_f32.resize(static_cast<size_t>(num_targets));
    double gp_sum = 0.0;
    for (int32_t t = 0; t < num_targets; ++t) {
      if (!std::isfinite(global_priors[static_cast<size_t>(t)])) {
        Log::Fatal("EmbeddedCatCTRPool: global_priors[%d] must be finite", t);
      }
      if (num_targets > 1 && (global_priors[static_cast<size_t>(t)] < -1e-9 ||
                              global_priors[static_cast<size_t>(t)] > 1.0 + 1e-9)) {
        Log::Fatal("EmbeddedCatCTRPool: multiclass global_priors[%d]=%g must lie in [0, 1]",
                   t, global_priors[static_cast<size_t>(t)]);
      }
      gp_sum += global_priors[static_cast<size_t>(t)];
      global_priors_f32[static_cast<size_t>(t)] = static_cast<float>(global_priors[static_cast<size_t>(t)]);
    }
    if (num_targets > 1 && std::fabs(gp_sum - 1.0) > 1e-4) {
      Log::Fatal("EmbeddedCatCTRPool: multiclass global_priors must sum to 1.0 (got %g)", gp_sum);
    }
    global_prior = global_priors[0];
    global_prior_f32 = global_priors_f32[0];

    priors_f32.resize(priors.size());
    for (size_t i = 0; i < priors.size(); ++i) {
      if (!std::isfinite(priors[i]) || priors[i] <= 0.0) {
        Log::Fatal("EmbeddedCatCTRPool: priors[%zu] must be finite and > 0, got %g", i, priors[i]);
      }
      priors_f32[i] = static_cast<float>(priors[i]);
    }

    const int64_t n_priors_i64 = static_cast<int64_t>(priors.size());
    if (n_priors_i64 > (std::numeric_limits<int32_t>::max() - 1) / static_cast<int64_t>(num_targets)) {
      Log::Fatal("EmbeddedCatCTRPool: features per spec overflows int32");
    }
    const int64_t fps = 1 + static_cast<int64_t>(num_targets) * n_priors_i64;
    if (static_cast<int64_t>(num_specs) > std::numeric_limits<int32_t>::max() / fps) {
      Log::Fatal("EmbeddedCatCTRPool: num_ctr_features overflows int32");
    }
    const int64_t expected_ctr = static_cast<int64_t>(num_specs) * fps;
    if (expected_ctr <= 0 || expected_ctr > std::numeric_limits<int32_t>::max()) {
      Log::Fatal("EmbeddedCatCTRPool: num_ctr_features overflows int32");
    }
    num_ctr_features = static_cast<int32_t>(expected_ctr);

    const int64_t total_feats = static_cast<int64_t>(num_raw_features) + static_cast<int64_t>(num_ctr_features);
    if (total_feats > std::numeric_limits<int32_t>::max()) {
      Log::Fatal("EmbeddedCatCTRPool: num_raw_features + num_ctr_features overflows int32");
    }
    if (model_num_features_or_neg1 >= 0 && total_feats > static_cast<int64_t>(model_num_features_or_neg1)) {
      Log::Fatal("EmbeddedCatCTRPool: num_raw_features (%d) + num_ctr_features (%d) = %d exceeds model feature count (%d)",
                 num_raw_features, num_ctr_features, static_cast<int32_t>(total_feats), model_num_features_or_neg1);
    }

    if (spec_col0.size() != static_cast<size_t>(num_specs) ||
        spec_col1.size() != static_cast<size_t>(num_specs)) {
      Log::Fatal("EmbeddedCatCTRPool: spec_col0/spec_col1 size must equal num_specs (%d)", num_specs);
    }
    if (table_offsets.size() != static_cast<size_t>(num_specs) + 1) {
      Log::Fatal("EmbeddedCatCTRPool: table_offsets size must equal num_specs + 1");
    }
    if (table_offsets[0] != 0) {
      Log::Fatal("EmbeddedCatCTRPool: table_offsets[0] must be 0");
    }
    referenced_cols.clear();
    for (int32_t s = 0; s < num_specs; ++s) {
      const int32_t c0 = spec_col0[static_cast<size_t>(s)];
      const int32_t c1 = spec_col1[static_cast<size_t>(s)];
      if (c0 < 0 || c0 >= num_raw_features) {
        Log::Fatal("EmbeddedCatCTRPool: spec_col0[%d]=%d out of range [0, %d)", s, c0, num_raw_features);
      }
      referenced_cols.push_back(c0);
      if (c1 >= 0) {
        if (c1 >= num_raw_features) {
          Log::Fatal("EmbeddedCatCTRPool: spec_col1[%d]=%d out of range [0, %d)", s, c1, num_raw_features);
        }
        referenced_cols.push_back(c1);
      } else if (c1 != -1) {
        Log::Fatal("EmbeddedCatCTRPool: spec_col1[%d]=%d must be -1 or in [0, %d)", s, c1, num_raw_features);
      }
      if (table_offsets[static_cast<size_t>(s + 1)] < table_offsets[static_cast<size_t>(s)]) {
        Log::Fatal("EmbeddedCatCTRPool: table_offsets must be non-decreasing");
      }
    }
    std::sort(referenced_cols.begin(), referenced_cols.end());
    referenced_cols.erase(std::unique(referenced_cols.begin(), referenced_cols.end()), referenced_cols.end());

    const int64_t total_entries = table_offsets[static_cast<size_t>(num_specs)];
    if (total_entries < 0 ||
        static_cast<uint64_t>(total_entries) >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / static_cast<uint64_t>(num_targets)) {
      Log::Fatal("EmbeddedCatCTRPool: table_sums size overflows");
    }
    const size_t expected_sums = static_cast<size_t>(total_entries) * static_cast<size_t>(num_targets);
    if (table_keys.size() != static_cast<size_t>(total_entries) ||
        table_counts.size() != static_cast<size_t>(total_entries) ||
        table_sums.size() != expected_sums) {
      Log::Fatal("EmbeddedCatCTRPool: table_keys/counts/sums length mismatch with table_offsets[num_specs]");
    }
    for (int32_t s = 0; s < num_specs; ++s) {
      const int64_t lo = table_offsets[static_cast<size_t>(s)];
      const int64_t hi = table_offsets[static_cast<size_t>(s + 1)];
      for (int64_t p = lo; p < hi; ++p) {
        if (p > lo && table_keys[static_cast<size_t>(p)] <= table_keys[static_cast<size_t>(p - 1)]) {
          Log::Fatal("EmbeddedCatCTRPool: table_keys must be strictly ascending within spec %d", s);
        }
        if (!std::isfinite(table_counts[static_cast<size_t>(p)]) || table_counts[static_cast<size_t>(p)] < 0.0f) {
          Log::Fatal("EmbeddedCatCTRPool: table_counts[%" PRId64 "] must be finite and >= 0", p);
        }
        const size_t sum_base = static_cast<size_t>(p) * static_cast<size_t>(num_targets);
        double row_sum = 0.0;
        for (int32_t t = 0; t < num_targets; ++t) {
          const float sv = table_sums[sum_base + static_cast<size_t>(t)];
          if (!std::isfinite(sv)) {
            Log::Fatal("EmbeddedCatCTRPool: table_sums[%" PRId64 ", %d] must be finite", p, t);
          }
          if (num_targets > 1 && sv < 0.0f) {
            Log::Fatal("EmbeddedCatCTRPool: multiclass table_sums[%" PRId64 ", %d] must be >= 0 (got %g)", p, t, sv);
          }
          row_sum += static_cast<double>(sv);
        }
        if (num_targets > 1) {
          const double cnt = static_cast<double>(table_counts[static_cast<size_t>(p)]);
          const double tol = 1e-3 * std::max(1.0, cnt);
          if (std::fabs(row_sum - cnt) > tol) {
            Log::Fatal("EmbeddedCatCTRPool: multiclass table_sums[%" PRId64 "] sum (%g) != table_counts (%g)",
                       p, row_sum, cnt);
          }
        }
      }
    }
  }

  inline int64_t LookupSpecIndex(int32_t s, uint64_t key) const {
    const int64_t lo = table_offsets[static_cast<size_t>(s)];
    const int64_t hi = table_offsets[static_cast<size_t>(s + 1)];
    int64_t l = lo;
    int64_t r = hi;
    while (l < r) {
      const int64_t mid = l + ((r - l) >> 1);
      if (table_keys[static_cast<size_t>(mid)] < key) {
        l = mid + 1;
      } else {
        r = mid;
      }
    }
    return (l < hi && table_keys[static_cast<size_t>(l)] == key) ? l : -1;
  }

  inline void LookupSpec(int32_t s, uint64_t key, double* out_cnt, double* out_sum) const {
    if (num_targets != 1) {
      Log::Fatal("EmbeddedCatCTRPool::LookupSpec is only valid for scalar pools (num_targets == 1), got %d",
                 num_targets);
    }
    const int64_t idx = LookupSpecIndex(s, key);
    if (idx >= 0) {
      *out_cnt = static_cast<double>(table_counts[static_cast<size_t>(idx)]);
      *out_sum = static_cast<double>(table_sums[static_cast<size_t>(idx)]);
    } else {
      *out_cnt = 0.0;
      *out_sum = 0.0;
    }
  }

  inline void ComputeCTRRow(const double* raw_row, double* ctr_out) const {
    const size_t n_priors = priors.size();
    const int32_t nt = num_targets;
    int32_t out_idx = 0;
    for (int32_t s = 0; s < num_specs; ++s) {
      const int32_t c0 = spec_col0[static_cast<size_t>(s)];
      const int32_t c1 = spec_col1[static_cast<size_t>(s)];
      const uint32_t k0 = EncodeCatCode(raw_row[c0]);
      const uint32_t k1 = (c1 >= 0) ? EncodeCatCode(raw_row[c1]) : 0u;
      const uint64_t key = PackKey(k0, k1, c1 >= 0);
      const int64_t eidx = LookupSpecIndex(s, key);
      const double cnt = (eidx >= 0) ? static_cast<double>(table_counts[static_cast<size_t>(eidx)]) : 0.0;
      ctr_out[out_idx++] = static_cast<double>(static_cast<float>(std::log1p(cnt)));
      const size_t sum_base = (eidx >= 0) ? (static_cast<size_t>(eidx) * static_cast<size_t>(nt)) : 0u;
      for (int32_t t = 0; t < nt; ++t) {
        const double sum_y = (eidx >= 0) ? static_cast<double>(table_sums[sum_base + static_cast<size_t>(t)]) : 0.0;
        const double gp = global_priors[static_cast<size_t>(t)];
        for (size_t p = 0; p < n_priors; ++p) {
          const double a = priors[p];
          ctr_out[out_idx++] = static_cast<double>(static_cast<float>((sum_y + a * gp) / (cnt + a)));
        }
      }
    }
  }

  inline void ComputeCTRRowFloat(const float* raw_row, float* ctr_out) const {
    const size_t n_priors = priors.size();
    const int32_t nt = num_targets;
    int32_t out_idx = 0;
    for (int32_t s = 0; s < num_specs; ++s) {
      const int32_t c0 = spec_col0[static_cast<size_t>(s)];
      const int32_t c1 = spec_col1[static_cast<size_t>(s)];
      const uint32_t k0 = EncodeCatCodeFloat(raw_row[c0]);
      const uint32_t k1 = (c1 >= 0) ? EncodeCatCodeFloat(raw_row[c1]) : 0u;
      const uint64_t key = PackKey(k0, k1, c1 >= 0);
      const int64_t eidx = LookupSpecIndex(s, key);
      const double cnt = (eidx >= 0) ? static_cast<double>(table_counts[static_cast<size_t>(eidx)]) : 0.0;
      ctr_out[out_idx++] = static_cast<float>(std::log1p(cnt));
      const size_t sum_base = (eidx >= 0) ? (static_cast<size_t>(eidx) * static_cast<size_t>(nt)) : 0u;
      for (int32_t t = 0; t < nt; ++t) {
        const double sum_y = (eidx >= 0) ? static_cast<double>(table_sums[sum_base + static_cast<size_t>(t)]) : 0.0;
        const double gp = global_priors[static_cast<size_t>(t)];
        for (size_t p = 0; p < n_priors; ++p) {
          const double a = priors[p];
          ctr_out[out_idx++] = static_cast<float>((sum_y + a * gp) / (cnt + a));
        }
      }
    }
  }

  void AppendToModelString(std::string* out) const {
    std::ostringstream ss;
    ss << std::setprecision(17);
    ss << "\ncat_ctr_pool:\n";
    if (num_targets <= 1) {
      ss << "version=" << kFormatVersion << "\n";
      ss << "num_raw_features=" << num_raw_features << "\n";
      ss << "num_specs=" << num_specs << "\n";
      ss << "global_prior=" << global_prior << "\n";
    } else {
      ss << "version=" << kMulticlassFormatVersion << "\n";
      ss << "num_raw_features=" << num_raw_features << "\n";
      ss << "num_specs=" << num_specs << "\n";
      ss << "num_targets=" << num_targets << "\n";
      ss << "global_priors=";
      for (size_t i = 0; i < global_priors.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << global_priors[i];
      }
      ss << "\n";
    }
    ss << "priors=";
    for (size_t i = 0; i < priors.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << priors[i];
    }
    ss << "\nspec_col0=";
    for (size_t i = 0; i < spec_col0.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << spec_col0[i];
    }
    ss << "\nspec_col1=";
    for (size_t i = 0; i < spec_col1.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << spec_col1[i];
    }
    ss << "\ntable_offsets=";
    for (size_t i = 0; i < table_offsets.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << table_offsets[i];
    }
    ss << "\ntable_keys=";
    for (size_t i = 0; i < table_keys.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << table_keys[i];
    }
    ss << "\ntable_counts=";
    ss << std::setprecision(9);
    for (size_t i = 0; i < table_counts.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << table_counts[i];
    }
    ss << "\ntable_sums=";
    for (size_t i = 0; i < table_sums.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << table_sums[i];
    }
    ss << "\nend of cat_ctr_pool\n";
    out->append(ss.str());
  }

  static std::unique_ptr<EmbeddedCatCTRPool> ParseFromLines(
      const std::vector<std::string>& lines, int32_t model_num_features) {
    auto pool = std::unique_ptr<EmbeddedCatCTRPool>(new EmbeddedCatCTRPool());
    int version = -1;
    bool has_raw = false, has_specs = false, has_gp = false, has_gps = false, has_nt = false, has_priors = false;
    bool has_c0 = false, has_c1 = false, has_off = false, has_keys = false, has_cnt = false, has_sum = false;
    for (const auto& line : lines) {
      if (line.empty()) {
        continue;
      }
      const size_t eq = line.find('=');
      if (eq == std::string::npos) {
        Log::Fatal("Model format error: invalid line in cat_ctr_pool section: %s", line.c_str());
      }
      const std::string key = line.substr(0, eq);
      const std::string val = line.substr(eq + 1);
      if (key == "version") {
        Common::Atoi(val.c_str(), &version);
      } else if (key == "num_raw_features") {
        Common::Atoi(val.c_str(), &pool->num_raw_features);
        has_raw = true;
      } else if (key == "num_specs") {
        Common::Atoi(val.c_str(), &pool->num_specs);
        has_specs = true;
      } else if (key == "num_targets") {
        Common::Atoi(val.c_str(), &pool->num_targets);
        has_nt = true;
      } else if (key == "global_prior") {
        auto parsed_gp = Common::StringToArray<double>(val, ' ');
        if (parsed_gp.size() != 1) {
          Log::Fatal("Model format error: invalid global_prior value '%s' in cat_ctr_pool section", val.c_str());
        }
        pool->global_prior = parsed_gp[0];
        has_gp = true;
      } else if (key == "global_priors") {
        pool->global_priors = Common::StringToArray<double>(val, ' ');
        has_gps = true;
      } else if (key == "priors") {
        pool->priors = Common::StringToArray<double>(val, ' ');
        has_priors = true;
      } else if (key == "spec_col0") {
        pool->spec_col0 = Common::StringToArray<int32_t>(val, ' ');
        has_c0 = true;
      } else if (key == "spec_col1") {
        pool->spec_col1 = Common::StringToArray<int32_t>(val, ' ');
        has_c1 = true;
      } else if (key == "table_offsets") {
        pool->table_offsets = Common::StringToArray<int64_t>(val, ' ');
        has_off = true;
      } else if (key == "table_keys") {
        pool->table_keys = Common::StringToArray<uint64_t>(val, ' ');
        has_keys = true;
      } else if (key == "table_counts") {
        pool->table_counts = Common::StringToArray<float>(val, ' ');
        has_cnt = true;
      } else if (key == "table_sums") {
        pool->table_sums = Common::StringToArray<float>(val, ' ');
        has_sum = true;
      } else {
        Log::Fatal("Model format error: unknown key '%s' in cat_ctr_pool section", key.c_str());
      }
    }
    if (version != kFormatVersion && version != kMulticlassFormatVersion) {
      Log::Fatal("EmbeddedCatCTRPool: unsupported format version %d (expected %d or %d)",
                 version, kFormatVersion, kMulticlassFormatVersion);
    }
    if (version == kFormatVersion) {
      if (has_nt || has_gps) {
        Log::Fatal("EmbeddedCatCTRPool: v1 cat_ctr_pool section must not contain num_targets or global_priors");
      }
      pool->num_targets = 1;
      if (!has_gp) {
        Log::Fatal("EmbeddedCatCTRPool: missing global_prior in v1 cat_ctr_pool section");
      }
      pool->global_priors = {pool->global_prior};
    } else {
      if (has_gp) {
        Log::Fatal("EmbeddedCatCTRPool: v2 cat_ctr_pool section must not contain scalar global_prior");
      }
      if (!has_nt || !has_gps) {
        Log::Fatal("EmbeddedCatCTRPool: missing num_targets or global_priors in v2 cat_ctr_pool section");
      }
      if (pool->num_targets < 2) {
        Log::Fatal("EmbeddedCatCTRPool: v2 cat_ctr_pool section requires num_targets >= 2, got %d", pool->num_targets);
      }
    }
    if (!has_raw || !has_specs || !has_priors || !has_c0 || !has_c1 ||
        !has_off || !has_keys || !has_cnt || !has_sum) {
      Log::Fatal("EmbeddedCatCTRPool: missing required field(s) in cat_ctr_pool section");
    }
    pool->ValidateAndPrepare(model_num_features);
    return pool;
  }
};

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_CAT_CTR_POOL_H_
