/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_OBLIQUE_POOL_H_
#define FALCATA_INCLUDE_FALCATA_OBLIQUE_POOL_H_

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
 * \brief Sparse random linear projection pool embedded inside a Booster/GBDT.
 *
 * When attached to a model trained on ``[raw_0..raw_{P-1}, oblique_0..oblique_{K-1}]``,
 * callers supply only the ``P = num_raw_features`` raw input columns to CPU or CUDA
 * prediction APIs; the native engine computes the ``K = num_proj`` projections on the
 * fly (in L1 cache on CPU or on-device in CUDA) without Python or external sidecars.
 *
 * Projection feature indices ``proj_cols`` are stored in raw input column coordinates
 * ``[0, num_raw_features)``, so both all-numeric matrices and mixed numeric+categorical
 * tables use the exact same zero-indirection representation.
 */
struct EmbeddedObliquePool {
  static constexpr int kFormatVersion = 1;
  static constexpr int kRankGaussFormatVersion = 2;
  static constexpr int32_t kMaxStackNormCols = 1024;
  static constexpr int32_t kMaxNaSummaryBlocks = 32;
  static constexpr int32_t kMaxRankGaussKnots = 64;

  int32_t num_raw_features = 0;
  int32_t num_proj = 0;
  int32_t na_summary_blocks = 0;  // 0 = disabled; B > 0 appends 1 + B counts [total_na, blk_0..blk_{B-1}]
  int32_t na_raw_limit = 0;       // leading raw cols scanned for NaN (0 => num_raw_features)
  std::vector<double> center;       // [num_raw_features]
  std::vector<double> scale;        // [num_raw_features]
  std::vector<int64_t> proj_offsets;  // [num_proj + 1]
  std::vector<int32_t> proj_cols;     // [total_terms], each in [0, num_raw_features)
  std::vector<double> proj_weights;   // [total_terms]

  // Optional v2 RankGauss monotone piecewise-linear quantile-normal tables (empty for v1 pools).
  // For column c with rg_offsets[c+1] - rg_offsets[c] >= 2, input raw values are mapped through
  // clamped piecewise-linear interpolation on (rg_knots_x[lo..hi), rg_knots_z[lo..hi)) in float32
  // (NaN -> 0.0f); columns with empty ranges fall back to (v - center[c]) / scale[c].
  std::vector<int64_t> rg_offsets;   // [num_raw_features + 1] when non-empty
  std::vector<double> rg_knots_x;    // [total_rg_knots], strictly ascending in float32 per col
  std::vector<double> rg_knots_z;    // [total_rg_knots], finite & non-decreasing per col

  // Cached float32 copies and sorted unique referenced raw column indices for hot-path predict.
  std::vector<float> center_f32;
  std::vector<float> scale_f32;
  std::vector<float> proj_weights_f32;
  std::vector<float> rg_knots_x_f32;
  std::vector<float> rg_knots_z_f32;
  std::vector<int32_t> referenced_cols;

  bool HasRankGauss() const {
    return !rg_knots_x.empty();
  }

  int64_t TotalRankGaussKnots() const {
    return static_cast<int64_t>(rg_knots_x.size());
  }

  int32_t NumNaFeatures() const {
    return (na_summary_blocks > 0) ? (1 + na_summary_blocks) : 0;
  }

  int32_t EffectiveNaRawLimit() const {
    return (na_raw_limit > 0) ? na_raw_limit : num_raw_features;
  }

  int32_t TotalAppendedFeatures() const {
    return num_proj + NumNaFeatures();
  }

  int32_t TotalAugmentedFeatures() const {
    return num_raw_features + TotalAppendedFeatures();
  }

  int64_t TotalTerms() const {
    return static_cast<int64_t>(proj_cols.size());
  }

  bool operator==(const EmbeddedObliquePool& other) const {
    return num_raw_features == other.num_raw_features &&
           num_proj == other.num_proj &&
           na_summary_blocks == other.na_summary_blocks &&
           na_raw_limit == other.na_raw_limit &&
           center == other.center &&
           scale == other.scale &&
           proj_offsets == other.proj_offsets &&
           proj_cols == other.proj_cols &&
           proj_weights == other.proj_weights &&
           rg_offsets == other.rg_offsets &&
           rg_knots_x == other.rg_knots_x &&
           rg_knots_z == other.rg_knots_z;
  }

  bool operator!=(const EmbeddedObliquePool& other) const {
    return !(*this == other);
  }

  std::unique_ptr<EmbeddedObliquePool> Clone() const {
    return std::unique_ptr<EmbeddedObliquePool>(new EmbeddedObliquePool(*this));
  }

  void ValidateAndPrepare(int32_t model_num_features) {
    if (num_raw_features < 1) {
      Log::Fatal("EmbeddedObliquePool: num_raw_features (%d) must be >= 1", num_raw_features);
    }
    if (num_proj < 0) {
      Log::Fatal("EmbeddedObliquePool: num_proj (%d) must be >= 0", num_proj);
    }
    if (num_proj > 0 && num_raw_features < 2) {
      Log::Fatal("EmbeddedObliquePool: num_raw_features (%d) must be >= 2 when num_proj > 0", num_raw_features);
    }
    if (na_summary_blocks < 0 || na_summary_blocks > kMaxNaSummaryBlocks) {
      Log::Fatal("EmbeddedObliquePool: na_summary_blocks (%d) must be in [0, %d]",
                 na_summary_blocks, kMaxNaSummaryBlocks);
    }
    if (na_raw_limit < 0 || na_raw_limit > num_raw_features) {
      Log::Fatal("EmbeddedObliquePool: na_raw_limit (%d) must be in [0, %d]",
                 na_raw_limit, num_raw_features);
    }
    if (na_summary_blocks == 0) {
      na_raw_limit = 0;
    }
    const int32_t appended_feats = TotalAppendedFeatures();
    if (appended_feats < 1) {
      Log::Fatal("EmbeddedObliquePool: must append at least 1 feature (num_proj=%d, na_summary_blocks=%d)",
                 num_proj, na_summary_blocks);
    }
    const int64_t total_feats = static_cast<int64_t>(num_raw_features) + static_cast<int64_t>(appended_feats);
    if (total_feats > std::numeric_limits<int32_t>::max()) {
      Log::Fatal("EmbeddedObliquePool: num_raw_features + appended features overflows int32");
    }
    if (model_num_features >= 0 && total_feats != static_cast<int64_t>(model_num_features)) {
      Log::Fatal("EmbeddedObliquePool: num_raw_features (%d) + num_proj (%d) + num_na (%d) = %d "
                 "does not match model feature count (%d)",
                 num_raw_features, num_proj, NumNaFeatures(),
                 static_cast<int32_t>(total_feats), model_num_features);
    }
    if (center.size() != static_cast<size_t>(num_raw_features) ||
        scale.size() != static_cast<size_t>(num_raw_features)) {
      Log::Fatal("EmbeddedObliquePool: center/scale length must match num_raw_features (%d)", num_raw_features);
    }
    if (proj_offsets.size() != static_cast<size_t>(num_proj) + 1) {
      Log::Fatal("EmbeddedObliquePool: proj_offsets length must be num_proj + 1 (%d)", num_proj + 1);
    }
    if (proj_offsets[0] != 0) {
      Log::Fatal("EmbeddedObliquePool: proj_offsets[0] must be 0");
    }
    for (int32_t j = 0; j < num_proj; ++j) {
      if (proj_offsets[static_cast<size_t>(j + 1)] < proj_offsets[static_cast<size_t>(j)]) {
        Log::Fatal("EmbeddedObliquePool: proj_offsets must be non-decreasing");
      }
    }
    const int64_t total_terms = proj_offsets[static_cast<size_t>(num_proj)];
    if (proj_cols.size() != static_cast<size_t>(total_terms) ||
        proj_weights.size() != static_cast<size_t>(total_terms)) {
      Log::Fatal("EmbeddedObliquePool: proj_cols and proj_weights length must equal proj_offsets[num_proj]");
    }

    center_f32.resize(static_cast<size_t>(num_raw_features));
    scale_f32.resize(static_cast<size_t>(num_raw_features));
    for (int32_t c = 0; c < num_raw_features; ++c) {
      const double ctr = center[static_cast<size_t>(c)];
      const double scl = scale[static_cast<size_t>(c)];
      if (!std::isfinite(ctr)) {
        Log::Fatal("EmbeddedObliquePool: center[%d] must be finite", c);
      }
      if (!std::isfinite(scl) || scl <= 0.0) {
        Log::Fatal("EmbeddedObliquePool: scale[%d] must be finite and positive", c);
      }
      const float ctr_f = static_cast<float>(ctr);
      const float scl_f = static_cast<float>(scl);
      if (!std::isfinite(ctr_f) || !std::isfinite(scl_f) || scl_f <= 0.0f) {
        Log::Fatal("EmbeddedObliquePool: center/scale[%d] out of float32 range", c);
      }
      center_f32[static_cast<size_t>(c)] = ctr_f;
      scale_f32[static_cast<size_t>(c)] = scl_f;
    }

    proj_weights_f32.resize(static_cast<size_t>(total_terms));
    std::vector<uint8_t> seen(static_cast<size_t>(num_raw_features), 0);
    for (int64_t t = 0; t < total_terms; ++t) {
      const int32_t col = proj_cols[static_cast<size_t>(t)];
      if (col < 0 || col >= num_raw_features) {
        Log::Fatal("EmbeddedObliquePool: proj_cols[%" PRId64 "] = %d out of range [0, %d)",
                   t, col, num_raw_features);
      }
      const double w = proj_weights[static_cast<size_t>(t)];
      const float wf = static_cast<float>(w);
      if (!std::isfinite(w) || !std::isfinite(wf)) {
        Log::Fatal("EmbeddedObliquePool: proj_weights[%" PRId64 "] must be finite", t);
      }
      proj_weights_f32[static_cast<size_t>(t)] = wf;
      seen[static_cast<size_t>(col)] = 1;
    }

    referenced_cols.clear();
    for (int32_t c = 0; c < num_raw_features; ++c) {
      if (seen[static_cast<size_t>(c)] != 0) {
        referenced_cols.push_back(c);
      }
    }

    rg_knots_x_f32.clear();
    rg_knots_z_f32.clear();
    const bool has_rg_meta = !rg_offsets.empty() || !rg_knots_x.empty() || !rg_knots_z.empty();
    if (has_rg_meta) {
      if (rg_offsets.size() != static_cast<size_t>(num_raw_features) + 1) {
        Log::Fatal("EmbeddedObliquePool: rg_offsets length (%zu) must equal num_raw_features + 1 (%d)",
                   rg_offsets.size(), num_raw_features + 1);
      }
      if (rg_offsets[0] != 0) {
        Log::Fatal("EmbeddedObliquePool: rg_offsets[0] must be 0");
      }
      for (int32_t c = 0; c < num_raw_features; ++c) {
        const int64_t lo = rg_offsets[static_cast<size_t>(c)];
        const int64_t hi = rg_offsets[static_cast<size_t>(c + 1)];
        if (hi < lo) {
          Log::Fatal("EmbeddedObliquePool: rg_offsets must be non-decreasing at col %d", c);
        }
        const int64_t k = hi - lo;
        if (k != 0 && (k < 2 || k > kMaxRankGaussKnots)) {
          Log::Fatal("EmbeddedObliquePool: col %d RankGauss knot count (%" PRId64 ") must be 0 or in [2, %d]",
                     c, k, kMaxRankGaussKnots);
        }
      }
      const int64_t total_rg = rg_offsets[static_cast<size_t>(num_raw_features)];
      if (total_rg <= 0 ||
          rg_knots_x.size() != static_cast<size_t>(total_rg) ||
          rg_knots_z.size() != static_cast<size_t>(total_rg)) {
        Log::Fatal("EmbeddedObliquePool: rg_knots_x/rg_knots_z must be non-empty and match rg_offsets[num_raw_features]");
      }
      rg_knots_x_f32.resize(static_cast<size_t>(total_rg));
      rg_knots_z_f32.resize(static_cast<size_t>(total_rg));
      for (int32_t c = 0; c < num_raw_features; ++c) {
        const int64_t lo = rg_offsets[static_cast<size_t>(c)];
        const int64_t hi = rg_offsets[static_cast<size_t>(c + 1)];
        for (int64_t p = lo; p < hi; ++p) {
          const double kx = rg_knots_x[static_cast<size_t>(p)];
          const double kz = rg_knots_z[static_cast<size_t>(p)];
          const float kxf = static_cast<float>(kx);
          const float kzf = static_cast<float>(kz);
          if (!std::isfinite(kx) || !std::isfinite(kxf) || !std::isfinite(kz) || !std::isfinite(kzf)) {
            Log::Fatal("EmbeddedObliquePool: RankGauss knot[%" PRId64 "] must be finite float32", p);
          }
          if (p > lo) {
            if (!(kxf > rg_knots_x_f32[static_cast<size_t>(p - 1)])) {
              Log::Fatal("EmbeddedObliquePool: rg_knots_x must be strictly ascending in float32 within col %d", c);
            }
            if (kzf < rg_knots_z_f32[static_cast<size_t>(p - 1)]) {
              Log::Fatal("EmbeddedObliquePool: rg_knots_z must be non-decreasing within col %d", c);
            }
          }
          rg_knots_x_f32[static_cast<size_t>(p)] = kxf;
          rg_knots_z_f32[static_cast<size_t>(p)] = kzf;
        }
      }
    }
  }

  template <typename InT>
  static inline float NormalizeScalar(InT raw, float ctr, float scl) {
    float v = static_cast<float>(raw);
    if (std::isnan(v)) {
      v = ctr;
    }
    return (v - ctr) / scl;
  }

  template <typename InT>
  static inline float NormalizeScalarRG(InT raw,
                                        int32_t col,
                                        float ctr,
                                        float scl,
                                        const int64_t* rg_off,
                                        const float* rg_x,
                                        const float* rg_z) {
    if (rg_off != nullptr) {
      const int64_t lo = rg_off[col];
      const int64_t hi = rg_off[col + 1];
      if (hi - lo >= 2) {
        const float v = static_cast<float>(raw);
        if (std::isnan(v)) {
          return 0.0f;
        }
        if (v <= rg_x[lo]) {
          return rg_z[lo];
        }
        if (v >= rg_x[hi - 1]) {
          return rg_z[hi - 1];
        }
        int64_t l = lo;
        int64_t r = hi - 1;
        while (l + 1 < r) {
          const int64_t mid = l + ((r - l) >> 1);
          if (rg_x[mid] <= v) {
            l = mid;
          } else {
            r = mid;
          }
        }
        const float dx = rg_x[l + 1] - rg_x[l];
        float t;
        if (std::isfinite(dx)) {
          t = (v - rg_x[l]) / dx;
        } else {
          const float half_dx = (rg_x[l + 1] * 0.5f) - (rg_x[l] * 0.5f);
          t = ((v * 0.5f) - (rg_x[l] * 0.5f)) / half_dx;
        }
        return rg_z[l] + t * (rg_z[l + 1] - rg_z[l]);
      }
    }
    return NormalizeScalar(raw, ctr, scl);
  }

  /*!
   * \brief Compute the K oblique projections from ``raw_row[0..num_raw_features-1]``
   *        and write them to ``out_proj[0..num_proj-1]`` (exact float32 match with FLC_ObliqueTransform).
   */
  template <typename InT, typename OutT>
  inline void ComputeProjectionsRow(const InT* raw_row, OutT* out_proj) const {
    const int64_t* offsets = proj_offsets.data();
    const int32_t* cols = proj_cols.data();
    const float* weights = proj_weights_f32.data();
    const float* ctr = center_f32.data();
    const float* scl = scale_f32.data();
    const int64_t* rg_off = HasRankGauss() ? rg_offsets.data() : nullptr;
    const float* rg_x = HasRankGauss() ? rg_knots_x_f32.data() : nullptr;
    const float* rg_z = HasRankGauss() ? rg_knots_z_f32.data() : nullptr;

    if (num_proj > 0) {
      if (num_raw_features <= kMaxStackNormCols &&
          static_cast<int64_t>(referenced_cols.size()) < static_cast<int64_t>(proj_cols.size())) {
        float norm_buf[kMaxStackNormCols];
        for (int32_t c : referenced_cols) {
          norm_buf[c] = NormalizeScalarRG(raw_row[c], c, ctr[c], scl[c], rg_off, rg_x, rg_z);
        }
        for (int32_t j = 0; j < num_proj; ++j) {
          const int64_t t_start = offsets[j];
          const int64_t t_end = offsets[j + 1];
          float acc = 0.0f;
          for (int64_t t = t_start; t < t_end; ++t) {
            acc += norm_buf[cols[t]] * weights[t];
          }
          out_proj[j] = static_cast<OutT>(acc);
        }
      } else {
        for (int32_t j = 0; j < num_proj; ++j) {
          const int64_t t_start = offsets[j];
          const int64_t t_end = offsets[j + 1];
          float acc = 0.0f;
          for (int64_t t = t_start; t < t_end; ++t) {
            const int32_t c = cols[t];
            acc += NormalizeScalarRG(raw_row[c], c, ctr[c], scl[c], rg_off, rg_x, rg_z) * weights[t];
          }
          out_proj[j] = static_cast<OutT>(acc);
        }
      }
    }
    if (na_summary_blocks > 0) {
      const int32_t limit = EffectiveNaRawLimit();
      const int32_t B = na_summary_blocks;
      int32_t block_counts[kMaxNaSummaryBlocks] = {};
      int32_t total_na = 0;
      for (int32_t c = 0; c < limit; ++c) {
        if (std::isnan(static_cast<double>(raw_row[c]))) {
          ++total_na;
          const int32_t b = static_cast<int32_t>((static_cast<int64_t>(c) * B) / limit);
          ++block_counts[b];
        }
      }
      out_proj[num_proj] = static_cast<OutT>(total_na);
      for (int32_t b = 0; b < B; ++b) {
        out_proj[num_proj + 1 + b] = static_cast<OutT>(block_counts[b]);
      }
    }
  }

  void AppendToModelString(std::string* out) const {
    std::stringstream ss;
    Common::C_stringstream(ss);
    ss << std::setprecision(17);
    const bool is_v2 = HasRankGauss();
    ss << "\noblique_pool:\n";
    ss << "version=" << (is_v2 ? kRankGaussFormatVersion : kFormatVersion) << "\n";
    ss << "num_raw_features=" << num_raw_features << "\n";
    ss << "num_proj=" << num_proj << "\n";
    if (na_summary_blocks > 0) {
      ss << "na_summary_blocks=" << na_summary_blocks << "\n";
      if (na_raw_limit > 0) {
        ss << "na_raw_limit=" << na_raw_limit << "\n";
      }
    }
    ss << "center=";
    for (size_t i = 0; i < center.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << center[i];
    }
    ss << "\nscale=";
    for (size_t i = 0; i < scale.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << scale[i];
    }
    ss << "\nproj_offsets=";
    for (size_t i = 0; i < proj_offsets.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << proj_offsets[i];
    }
    ss << "\nproj_cols=";
    for (size_t i = 0; i < proj_cols.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << proj_cols[i];
    }
    ss << "\nproj_weights=";
    for (size_t i = 0; i < proj_weights.size(); ++i) {
      if (i > 0) ss << ' ';
      ss << proj_weights[i];
    }
    if (is_v2) {
      ss << "\nrg_offsets=";
      for (size_t i = 0; i < rg_offsets.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << rg_offsets[i];
      }
      ss << "\nrg_knots_x=";
      for (size_t i = 0; i < rg_knots_x.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << rg_knots_x[i];
      }
      ss << "\nrg_knots_z=";
      for (size_t i = 0; i < rg_knots_z.size(); ++i) {
        if (i > 0) ss << ' ';
        ss << rg_knots_z[i];
      }
    }
    ss << "\nend of oblique_pool\n";
    out->append(ss.str());
  }

  static std::unique_ptr<EmbeddedObliquePool> ParseFromLines(const std::vector<std::string>& lines,
                                                             int32_t model_num_features) {
    std::unique_ptr<EmbeddedObliquePool> pool(new EmbeddedObliquePool());
    int version = -1;
    bool has_raw = false;
    bool has_proj = false;
    bool has_center = false;
    bool has_scale = false;
    bool has_offsets = false;
    bool has_cols = false;
    bool has_weights = false;
    bool has_rg_off = false;
    bool has_rg_x = false;
    bool has_rg_z = false;

    for (const std::string& line : lines) {
      if (line.empty()) {
        continue;
      }
      const size_t eq = line.find('=');
      if (eq == std::string::npos) {
        Log::Fatal("Model format error: invalid line in oblique_pool section: %s", line.c_str());
      }
      const std::string key = line.substr(0, eq);
      const std::string val = line.substr(eq + 1);
      if (key == "version") {
        Common::Atoi(val.c_str(), &version);
      } else if (key == "num_raw_features") {
        Common::Atoi(val.c_str(), &pool->num_raw_features);
        has_raw = true;
      } else if (key == "num_proj") {
        Common::Atoi(val.c_str(), &pool->num_proj);
        has_proj = true;
      } else if (key == "na_summary_blocks") {
        Common::Atoi(val.c_str(), &pool->na_summary_blocks);
      } else if (key == "na_raw_limit") {
        Common::Atoi(val.c_str(), &pool->na_raw_limit);
      } else if (key == "center") {
        pool->center = CommonC::StringToArray<double>(val.c_str(), ' ');
        has_center = true;
      } else if (key == "scale") {
        pool->scale = CommonC::StringToArray<double>(val.c_str(), ' ');
        has_scale = true;
      } else if (key == "proj_offsets") {
        pool->proj_offsets = CommonC::StringToArray<int64_t>(val.c_str(), ' ');
        has_offsets = true;
      } else if (key == "proj_cols") {
        pool->proj_cols = val.empty() ? std::vector<int32_t>() : CommonC::StringToArray<int32_t>(val.c_str(), ' ');
        has_cols = true;
      } else if (key == "proj_weights") {
        pool->proj_weights = val.empty() ? std::vector<double>() : CommonC::StringToArray<double>(val.c_str(), ' ');
        has_weights = true;
      } else if (key == "rg_offsets") {
        pool->rg_offsets = val.empty() ? std::vector<int64_t>() : CommonC::StringToArray<int64_t>(val.c_str(), ' ');
        has_rg_off = true;
      } else if (key == "rg_knots_x") {
        pool->rg_knots_x = val.empty() ? std::vector<double>() : CommonC::StringToArray<double>(val.c_str(), ' ');
        has_rg_x = true;
      } else if (key == "rg_knots_z") {
        pool->rg_knots_z = val.empty() ? std::vector<double>() : CommonC::StringToArray<double>(val.c_str(), ' ');
        has_rg_z = true;
      } else {
        Log::Fatal("Model format error: unknown key '%s' in oblique_pool section", key.c_str());
      }
    }

    if (version != kFormatVersion && version != kRankGaussFormatVersion) {
      Log::Fatal("Model format error: unsupported oblique_pool version %d (expected %d or %d)",
                 version, kFormatVersion, kRankGaussFormatVersion);
    }
    if (version == kFormatVersion) {
      if (has_rg_off || has_rg_x || has_rg_z) {
        Log::Fatal("Model format error: v1 oblique_pool section contains unsupported v2 RankGauss fields");
      }
    } else {
      if (!has_rg_off || !has_rg_x || !has_rg_z) {
        Log::Fatal("Model format error: incomplete v2 oblique_pool RankGauss section");
      }
      if (pool->rg_knots_x.empty()) {
        Log::Fatal("Model format error: v2 oblique_pool requires at least one RankGauss knot");
      }
    }
    if (!has_raw || !has_proj || !has_center || !has_scale || !has_offsets || !has_cols || !has_weights) {
      Log::Fatal("Model format error: incomplete oblique_pool section");
    }
    pool->ValidateAndPrepare(model_num_features);
    return pool;
  }
};

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_OBLIQUE_POOL_H_
