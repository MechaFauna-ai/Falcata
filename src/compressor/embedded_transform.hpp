/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 *
 * Shared embedded feature-transform helper (CatCTRPool + ObliquePool) for
 * standalone compressors (LosslessEncoding, QuickScorer/RapidScorer, FIL GPU)
 * so compressed Boosters accept raw feature matrices directly without needing
 * callers to pre-expand augmented features.
 */
#ifndef FALCATA_SRC_COMPRESSOR_EMBEDDED_TRANSFORM_HPP_
#define FALCATA_SRC_COMPRESSOR_EMBEDDED_TRANSFORM_HPP_

#include <Falcata/boosting.h>
#include <Falcata/cat_ctr_pool.h>
#include <Falcata/feature_pool.h>
#include <Falcata/oblique_pool.h>
#include <Falcata/utils/common.h>
#include <Falcata/utils/log.h>
#include <Falcata/utils/openmp_wrapper.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace Falcata {
namespace Compressor {

struct EmbeddedFeatureTransform {
  int32_t augmented_num_features = 0;
  std::unique_ptr<EmbeddedCatCTRPool> cat_ctr_pool;
  std::unique_ptr<EmbeddedFeaturePool> feature_pool;
  std::unique_ptr<EmbeddedObliquePool> oblique_pool;

  void InitFromBoosting(const Boosting& boosting, int32_t aug_features) {
    augmented_num_features = aug_features;
    cat_ctr_pool.reset();
    feature_pool.reset();
    oblique_pool.reset();
    if (const EmbeddedCatCTRPool* ctr = boosting.GetCatCTRPool()) {
      cat_ctr_pool.reset(new EmbeddedCatCTRPool(*ctr));
    }
    if (const EmbeddedFeaturePool* fp = boosting.GetFeaturePool()) {
      feature_pool.reset(new EmbeddedFeaturePool(*fp));
    }
    if (const EmbeddedObliquePool* obq = boosting.GetObliquePool()) {
      oblique_pool.reset(new EmbeddedObliquePool(*obq));
    }
  }

  bool HasTransform() const {
    return cat_ctr_pool != nullptr || feature_pool != nullptr || oblique_pool != nullptr;
  }

  int32_t ExpectedRawFeatures() const {
    if (cat_ctr_pool != nullptr) {
      return cat_ctr_pool->num_raw_features;
    }
    if (feature_pool != nullptr) {
      return feature_pool->num_input_features;
    }
    if (oblique_pool != nullptr) {
      return oblique_pool->num_raw_features;
    }
    return augmented_num_features;
  }

  // Returns true if input must be expanded from raw features -> augmented_num_features;
  // returns false if input already has at least augmented_num_features columns.
  bool ResolveAndValidate(int num_cols, const char* caller) const {
    if (!HasTransform()) {
      if (num_cols < augmented_num_features) {
        Log::Fatal("%s: input has %d columns, expected at least %d.",
                   caller, num_cols, augmented_num_features);
      }
      return false;
    }
    const int32_t raw_f = ExpectedRawFeatures();
    if (num_cols == raw_f) {
      return true;
    }
    if (num_cols >= augmented_num_features) {
      return false;
    }
    Log::Fatal("%s: input has %d columns, expected %d raw features (or at least %d augmented features).",
               caller, num_cols, raw_f, augmented_num_features);
    return false;
  }

  inline void ExpandRowFloat(const float* in_row, float* aug_row) const {
    const int32_t raw_f = ExpectedRawFeatures();
    std::memcpy(aug_row, in_row, static_cast<size_t>(raw_f) * sizeof(float));
    if (cat_ctr_pool != nullptr) {
      cat_ctr_pool->ComputeCTRRowFloat(aug_row, aug_row + cat_ctr_pool->num_raw_features);
    }
    if (feature_pool != nullptr) {
      feature_pool->ComputeFeaturesRowFloat(aug_row, aug_row + feature_pool->num_input_features);
    }
    if (oblique_pool != nullptr) {
      oblique_pool->ComputeProjectionsRow(aug_row, aug_row + oblique_pool->num_raw_features);
    }
  }

  inline void ExpandRowDouble(const double* in_row, double* aug_row) const {
    const int32_t raw_f = ExpectedRawFeatures();
    std::memcpy(aug_row, in_row, static_cast<size_t>(raw_f) * sizeof(double));
    if (cat_ctr_pool != nullptr) {
      cat_ctr_pool->ComputeCTRRow(aug_row, aug_row + cat_ctr_pool->num_raw_features);
    }
    if (feature_pool != nullptr) {
      feature_pool->ComputeFeaturesRow(aug_row, aug_row + feature_pool->num_input_features);
    }
    if (oblique_pool != nullptr) {
      oblique_pool->ComputeProjectionsRow(aug_row, aug_row + oblique_pool->num_raw_features);
    }
  }

  void ExpandMatrixFloat(const float* in_data,
                         int64_t num_rows,
                         int num_cols,
                         int num_threads,
                         std::vector<float>* out_aug) const {
    const int32_t aug_f = augmented_num_features;
    out_aug->resize(static_cast<size_t>(num_rows) * static_cast<size_t>(aug_f));
    float* dst = out_aug->data();
    const int n_threads = (num_rows >= 256) ? (num_threads > 0 ? num_threads : OMP_NUM_THREADS()) : 1;
    if (n_threads <= 1) {
      for (int64_t r = 0; r < num_rows; ++r) {
        ExpandRowFloat(in_data + r * static_cast<int64_t>(num_cols),
                       dst + r * static_cast<int64_t>(aug_f));
      }
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
    for (int64_t r = 0; r < num_rows; ++r) {
      ExpandRowFloat(in_data + r * static_cast<int64_t>(num_cols),
                     dst + r * static_cast<int64_t>(aug_f));
    }
  }

  void ExpandMatrixDouble(const double* in_data,
                          int64_t num_rows,
                          int num_cols,
                          int num_threads,
                          std::vector<double>* out_aug) const {
    const int32_t aug_f = augmented_num_features;
    out_aug->resize(static_cast<size_t>(num_rows) * static_cast<size_t>(aug_f));
    double* dst = out_aug->data();
    const int n_threads = (num_rows >= 256) ? (num_threads > 0 ? num_threads : OMP_NUM_THREADS()) : 1;
    if (n_threads <= 1) {
      for (int64_t r = 0; r < num_rows; ++r) {
        ExpandRowDouble(in_data + r * static_cast<int64_t>(num_cols),
                        dst + r * static_cast<int64_t>(aug_f));
      }
      return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
    for (int64_t r = 0; r < num_rows; ++r) {
      ExpandRowDouble(in_data + r * static_cast<int64_t>(num_cols),
                      dst + r * static_cast<int64_t>(aug_f));
    }
  }

  std::string SerializeTextSection() const {
    std::string out;
    if (cat_ctr_pool != nullptr) {
      cat_ctr_pool->AppendToModelString(&out);
    }
    if (feature_pool != nullptr) {
      feature_pool->AppendToModelString(&out);
    }
    if (oblique_pool != nullptr) {
      oblique_pool->AppendToModelString(&out);
    }
    return out;
  }

  static EmbeddedFeatureTransform DeserializeTextSection(const std::string& text,
                                                         int32_t aug_features) {
    EmbeddedFeatureTransform xform;
    xform.augmented_num_features = aug_features;
    enum { kNone = 0, kOblique = 1, kCatCTR = 2, kFeaturePool = 3 } section = kNone;
    bool saw_oblique = false, closed_oblique = false;
    bool saw_cat_ctr = false, closed_cat_ctr = false;
    bool saw_feature_pool = false, closed_feature_pool = false;
    std::vector<std::string> oblique_lines;
    std::vector<std::string> cat_ctr_lines;
    std::vector<std::string> feature_pool_lines;

    const char* p = text.data();
    const char* end = p + text.size();
    while (p < end) {
      auto line_len = Common::GetLine(p);
      if (line_len > 0) {
        std::string line(p, line_len);
        if (section == kNone) {
          if (line == "oblique_pool:") {
            if (saw_oblique) {
              Log::Fatal("EmbeddedFeatureTransform: duplicate oblique_pool section.");
            }
            saw_oblique = true;
            section = kOblique;
          } else if (line == "cat_ctr_pool:") {
            if (saw_cat_ctr) {
              Log::Fatal("EmbeddedFeatureTransform: duplicate cat_ctr_pool section.");
            }
            saw_cat_ctr = true;
            section = kCatCTR;
          } else if (line == "feature_pool:") {
            if (saw_feature_pool) {
              Log::Fatal("EmbeddedFeatureTransform: duplicate feature_pool section.");
            }
            saw_feature_pool = true;
            section = kFeaturePool;
          }
        } else if (section == kOblique) {
          if (line == "end of oblique_pool") {
            closed_oblique = true;
            section = kNone;
          } else {
            oblique_lines.push_back(std::move(line));
          }
        } else if (section == kCatCTR) {
          if (line == "end of cat_ctr_pool") {
            closed_cat_ctr = true;
            section = kNone;
          } else {
            cat_ctr_lines.push_back(std::move(line));
          }
        } else if (section == kFeaturePool) {
          if (line == "end of feature_pool") {
            closed_feature_pool = true;
            section = kNone;
          } else {
            feature_pool_lines.push_back(std::move(line));
          }
        }
      }
      p += line_len;
      p = Common::SkipNewLine(p);
    }

    if (saw_oblique) {
      if (!closed_oblique) {
        Log::Fatal("EmbeddedFeatureTransform: unterminated oblique_pool section.");
      }
      xform.oblique_pool = EmbeddedObliquePool::ParseFromLines(oblique_lines, aug_features);
    }
    if (saw_feature_pool) {
      if (!closed_feature_pool) {
        Log::Fatal("EmbeddedFeatureTransform: unterminated feature_pool section.");
      }
      const int32_t expected_fp_out =
          (xform.oblique_pool != nullptr) ? xform.oblique_pool->num_raw_features : aug_features;
      xform.feature_pool = EmbeddedFeaturePool::ParseFromLines(feature_pool_lines, expected_fp_out);
      if (xform.feature_pool->TotalAugmentedFeatures() != expected_fp_out) {
        Log::Fatal("EmbeddedFeatureTransform: feature_pool augmented features (%d) != expected (%d).",
                   xform.feature_pool->TotalAugmentedFeatures(), expected_fp_out);
      }
    }
    if (saw_cat_ctr) {
      if (!closed_cat_ctr) {
        Log::Fatal("EmbeddedFeatureTransform: unterminated cat_ctr_pool section.");
      }
      const int32_t expected_ctr_out =
          (xform.feature_pool != nullptr)
              ? xform.feature_pool->num_input_features
              : ((xform.oblique_pool != nullptr) ? xform.oblique_pool->num_raw_features : aug_features);
      xform.cat_ctr_pool = EmbeddedCatCTRPool::ParseFromLines(cat_ctr_lines, expected_ctr_out);
      if (xform.cat_ctr_pool->TotalAugmentedFeatures() != expected_ctr_out) {
        Log::Fatal("EmbeddedFeatureTransform: cat_ctr_pool augmented features (%d) != expected (%d).",
                   xform.cat_ctr_pool->TotalAugmentedFeatures(), expected_ctr_out);
      }
    }
    return xform;
  }
};

}  // namespace Compressor
}  // namespace Falcata

#endif  // FALCATA_SRC_COMPRESSOR_EMBEDDED_TRANSFORM_HPP_
