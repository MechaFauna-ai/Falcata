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
 * \brief Native C++/CUDA embedded feature-engineering pool (pairwise numeric interactions +
 *        empirical-Bayes group-by aggregations) attached directly inside a Booster/GBDT.
 *
 * Pipeline order when composed with CatCTRPool and ObliquePool:
 *   raw[0..P) -> CatCTRPool -> FeaturePool -> ObliquePool -> Trees.
 *
 * Output layout appended after ``num_input_features``:
 *   1. ``num_interactions`` pairwise numeric features (``op`` in {0: a-b, 1: a+b, 2: a*b, 3: a/(|b|+1e-3)}),
 *      each clamped to [-1e15, 1e15] with NaN propagated cleanly.
 *   2. ``3 * num_groupby`` empirical-Bayes group-by features per ``(cat_col, num_col)`` spec:
 *      ``[shrunk_mean, shrunk_std, z_score]`` using sorted CSR lookup tables keyed on encoded category codes.
 */
struct EmbeddedFeaturePool {
  static constexpr int kFormatVersion = 1;
  static constexpr int32_t kOpDiff = 0;
  static constexpr int32_t kOpSum = 1;
  static constexpr int32_t kOpProd = 2;
  static constexpr int32_t kOpRatio = 3;
  static constexpr double kRatioEps = 1e-3;
  static constexpr double kZScoreEps = 1e-6;
  static constexpr double kMaxAbsValue = 1e15;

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
    } else {
      val = a / (std::fabs(b) + kRatioEps);
    }
    if (!std::isfinite(val)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return ClampAbs(val);
  }

  bool operator==(const EmbeddedFeaturePool& other) const {
    return num_input_features == other.num_input_features &&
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
           gb_table_std == other.gb_table_std;
  }

  bool operator!=(const EmbeddedFeaturePool& other) const {
    return !(*this == other);
  }

  std::unique_ptr<EmbeddedFeaturePool> Clone() const {
    return std::unique_ptr<EmbeddedFeaturePool>(new EmbeddedFeaturePool(*this));
  }

  void ValidateAndPrepare(int32_t model_num_features_or_neg1) {
    if (num_input_features < 1) {
      Log::Fatal("EmbeddedFeaturePool: num_input_features (%d) must be >= 1", num_input_features);
    }
    if (num_interactions < 0 || num_groupby < 0) {
      Log::Fatal("EmbeddedFeaturePool: num_interactions (%d) and num_groupby (%d) must be >= 0",
                 num_interactions, num_groupby);
    }
    if (num_interactions == 0 && num_groupby == 0) {
      Log::Fatal("EmbeddedFeaturePool: pool must contain at least one interaction or group-by spec");
    }
    if (!std::isfinite(groupby_prior) || groupby_prior <= 0.0) {
      Log::Fatal("EmbeddedFeaturePool: groupby_prior (%g) must be finite and > 0", groupby_prior);
    }
    const int64_t gen_i64 =
        static_cast<int64_t>(num_interactions) + static_cast<int64_t>(num_groupby) * 3;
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
    referenced_cols.clear();
    for (int32_t k = 0; k < num_interactions; ++k) {
      const int32_t c0 = inter_col0[static_cast<size_t>(k)];
      const int32_t c1 = inter_col1[static_cast<size_t>(k)];
      const int32_t op = inter_op[static_cast<size_t>(k)];
      if (c0 < 0 || c0 >= num_input_features || c1 < 0 || c1 >= num_input_features) {
        Log::Fatal("EmbeddedFeaturePool: interaction[%d] cols (%d, %d) out of range [0, %d)",
                   k, c0, c1, num_input_features);
      }
      if (op < kOpDiff || op > kOpRatio) {
        Log::Fatal("EmbeddedFeaturePool: interaction[%d] invalid op %d", k, op);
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
      referenced_cols.push_back(cc);
      referenced_cols.push_back(nc);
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

  inline void ComputeFeaturesRow(const double* in_row, double* out_row) const {
    int32_t out_idx = 0;
    for (int32_t k = 0; k < num_interactions; ++k) {
      const double a = in_row[inter_col0[static_cast<size_t>(k)]];
      const double b = in_row[inter_col1[static_cast<size_t>(k)]];
      out_row[out_idx++] = static_cast<double>(static_cast<float>(EvalInteractionOp(a, b, inter_op[static_cast<size_t>(k)])));
    }
    for (int32_t g = 0; g < num_groupby; ++g) {
      const uint32_t key = EmbeddedCatCTRPool::EncodeCatCode(in_row[gb_cat_col[static_cast<size_t>(g)]]);
      const double x = in_row[gb_num_col[static_cast<size_t>(g)]];
      const int64_t eidx = LookupGroupKey(g, key);
      const double mu =
          (eidx >= 0) ? gb_table_mean[static_cast<size_t>(eidx)] : gb_global_mean[static_cast<size_t>(g)];
      const double sd =
          (eidx >= 0) ? gb_table_std[static_cast<size_t>(eidx)] : gb_global_std[static_cast<size_t>(g)];
      const double z =
          std::isfinite(x) ? ClampAbs((x - mu) / (sd + kZScoreEps)) : std::numeric_limits<double>::quiet_NaN();
      out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(mu)));
      out_row[out_idx++] = static_cast<double>(static_cast<float>(ClampAbs(sd)));
      out_row[out_idx++] = static_cast<double>(static_cast<float>(z));
    }
  }

  inline void ComputeFeaturesRowFloat(const float* in_row, float* out_row) const {
    int32_t out_idx = 0;
    for (int32_t k = 0; k < num_interactions; ++k) {
      const double a = static_cast<double>(in_row[inter_col0[static_cast<size_t>(k)]]);
      const double b = static_cast<double>(in_row[inter_col1[static_cast<size_t>(k)]]);
      out_row[out_idx++] = static_cast<float>(EvalInteractionOp(a, b, inter_op[static_cast<size_t>(k)]));
    }
    for (int32_t g = 0; g < num_groupby; ++g) {
      const uint32_t key = EmbeddedCatCTRPool::EncodeCatCodeFloat(in_row[gb_cat_col[static_cast<size_t>(g)]]);
      const double x = static_cast<double>(in_row[gb_num_col[static_cast<size_t>(g)]]);
      const int64_t eidx = LookupGroupKey(g, key);
      const double mu =
          (eidx >= 0) ? gb_table_mean[static_cast<size_t>(eidx)] : gb_global_mean[static_cast<size_t>(g)];
      const double sd =
          (eidx >= 0) ? gb_table_std[static_cast<size_t>(eidx)] : gb_global_std[static_cast<size_t>(g)];
      const double z =
          std::isfinite(x) ? ClampAbs((x - mu) / (sd + kZScoreEps)) : std::numeric_limits<double>::quiet_NaN();
      out_row[out_idx++] = static_cast<float>(ClampAbs(mu));
      out_row[out_idx++] = static_cast<float>(ClampAbs(sd));
      out_row[out_idx++] = static_cast<float>(z);
    }
  }

  void AppendToModelString(std::string* out) const {
    std::ostringstream ss;
    ss << std::setprecision(17);
    ss << "\nfeature_pool:\n";
    ss << "version=" << kFormatVersion << "\n";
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
      } else {
        Log::Fatal("Model format error: unknown key '%s' in feature_pool section", key.c_str());
      }
    }
    if (version != kFormatVersion) {
      Log::Fatal("EmbeddedFeaturePool: unsupported format version %d (expected %d)", version, kFormatVersion);
    }
    if (!has_in || !has_ni || !has_ng || !has_pr || !has_ic0 || !has_ic1 || !has_iop ||
        !has_gc || !has_gn || !has_gm || !has_gs || !has_off || !has_keys || !has_tm || !has_ts) {
      Log::Fatal("EmbeddedFeaturePool: missing required field(s) in feature_pool section");
    }
    pool->ValidateAndPrepare(model_num_features);
    return pool;
  }
};

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_FEATURE_POOL_H_
