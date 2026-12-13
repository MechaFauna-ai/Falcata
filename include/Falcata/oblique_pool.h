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
  static constexpr int32_t kMaxStackNormCols = 4096;

  int32_t num_raw_features = 0;
  int32_t num_proj = 0;
  std::vector<double> center;       // [num_raw_features]
  std::vector<double> scale;        // [num_raw_features]
  std::vector<int64_t> proj_offsets;  // [num_proj + 1]
  std::vector<int32_t> proj_cols;     // [total_terms], each in [0, num_raw_features)
  std::vector<double> proj_weights;   // [total_terms]

  // Cached float32 copies and sorted unique referenced raw column indices for hot-path predict.
  std::vector<float> center_f32;
  std::vector<float> scale_f32;
  std::vector<float> proj_weights_f32;
  std::vector<int32_t> referenced_cols;

  int32_t TotalAugmentedFeatures() const {
    return num_raw_features + num_proj;
  }

  int64_t TotalTerms() const {
    return static_cast<int64_t>(proj_cols.size());
  }

  bool operator==(const EmbeddedObliquePool& other) const {
    return num_raw_features == other.num_raw_features &&
           num_proj == other.num_proj &&
           center == other.center &&
           scale == other.scale &&
           proj_offsets == other.proj_offsets &&
           proj_cols == other.proj_cols &&
           proj_weights == other.proj_weights;
  }

  bool operator!=(const EmbeddedObliquePool& other) const {
    return !(*this == other);
  }

  std::unique_ptr<EmbeddedObliquePool> Clone() const {
    return std::unique_ptr<EmbeddedObliquePool>(new EmbeddedObliquePool(*this));
  }

  void ValidateAndPrepare(int32_t model_num_features) {
    if (num_raw_features < 2) {
      Log::Fatal("EmbeddedObliquePool: num_raw_features (%d) must be >= 2", num_raw_features);
    }
    if (num_proj < 1) {
      Log::Fatal("EmbeddedObliquePool: num_proj (%d) must be >= 1", num_proj);
    }
    const int64_t total_feats = static_cast<int64_t>(num_raw_features) + static_cast<int64_t>(num_proj);
    if (total_feats > std::numeric_limits<int32_t>::max()) {
      Log::Fatal("EmbeddedObliquePool: num_raw_features + num_proj overflows int32");
    }
    if (model_num_features >= 0 && total_feats != static_cast<int64_t>(model_num_features)) {
      Log::Fatal("EmbeddedObliquePool: num_raw_features (%d) + num_proj (%d) = %d does not match model feature count (%d)",
                 num_raw_features, num_proj, static_cast<int32_t>(total_feats), model_num_features);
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
  }

  template <typename InT>
  static inline float NormalizeScalar(InT raw, float ctr, float scl) {
    float v = static_cast<float>(raw);
    if (std::isnan(v)) {
      v = ctr;
    }
    return (v - ctr) / scl;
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

    if (num_raw_features <= kMaxStackNormCols &&
        static_cast<int64_t>(referenced_cols.size()) <= static_cast<int64_t>(proj_cols.size())) {
      float norm_buf[kMaxStackNormCols];
      for (int32_t c : referenced_cols) {
        norm_buf[c] = NormalizeScalar(raw_row[c], ctr[c], scl[c]);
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
          acc += NormalizeScalar(raw_row[c], ctr[c], scl[c]) * weights[t];
        }
        out_proj[j] = static_cast<OutT>(acc);
      }
    }
  }

  void AppendToModelString(std::string* out) const {
    std::stringstream ss;
    Common::C_stringstream(ss);
    ss << std::setprecision(17);
    ss << "\noblique_pool:\n";
    ss << "version=" << kFormatVersion << "\n";
    ss << "num_raw_features=" << num_raw_features << "\n";
    ss << "num_proj=" << num_proj << "\n";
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
      } else {
        Log::Fatal("Model format error: unknown key '%s' in oblique_pool section", key.c_str());
      }
    }

    if (version != kFormatVersion) {
      Log::Fatal("Model format error: unsupported oblique_pool version %d (expected %d)", version, kFormatVersion);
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
