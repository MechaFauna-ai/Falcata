/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <Falcata/c_api.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../../src/boosting/flat_forest.hpp"

namespace {

std::string MakeSingleSplitModelString(double threshold, int decision_type, double left_val, double right_val) {
  std::ostringstream oss;
  oss << std::setprecision(17);
  oss << "tree\n"
      << "version=v4\n"
      << "num_class=1\n"
      << "num_tree_per_iteration=1\n"
      << "label_index=0\n"
      << "max_feature_idx=1\n"
      << "objective=regression\n"
      << "feature_names=f0 f1\n"
      << "feature_infos=none none\n"
      << "\n"
      << "Tree=0\n"
      << "num_leaves=2\n"
      << "num_cat=0\n"
      << "split_feature=0\n"
      << "split_gain=1\n"
      << "threshold=" << threshold << "\n"
      << "decision_type=" << decision_type << "\n"
      << "left_child=-1\n"
      << "right_child=-2\n"
      << "leaf_value=" << left_val << " " << right_val << "\n"
      << "leaf_weight=1 1\n"
      << "leaf_count=1 1\n"
      << "internal_value=0\n"
      << "internal_weight=2\n"
      << "internal_count=2\n"
      << "is_linear=0\n"
      << "shrinkage=1\n"
      << "\nend of trees\n";
  return oss.str();
}

void ExpectBitEqual(const std::vector<double>& a, const std::vector<double>& b, const char* label) {
  ASSERT_EQ(a.size(), b.size()) << label;
  for (size_t i = 0; i < a.size(); ++i) {
    uint64_t bits_a = 0, bits_b = 0;
    std::memcpy(&bits_a, &a[i], sizeof(double));
    std::memcpy(&bits_b, &b[i], sizeof(double));
    EXPECT_EQ(bits_a, bits_b) << label << " mismatch at index " << i << " (" << a[i] << " vs " << b[i] << ")";
  }
}

}  // namespace

TEST(FlatForestF32, FloatThresholdBelowExact) {
  const double d_inf = std::numeric_limits<double>::infinity();
  const float f_inf = std::numeric_limits<float>::infinity();
  const float f_max = std::numeric_limits<float>::max();
  const float f_min = std::numeric_limits<float>::min();
  const float f_denorm = std::numeric_limits<float>::denorm_min();
  const double d_fmax = static_cast<double>(f_max);

  const std::vector<double> thresholds = {
      -d_inf,
      -1e100,
      -d_fmax * 2.0,
      std::nextafter(-d_fmax, -d_inf),
      -d_fmax,
      std::nextafter(-d_fmax, d_inf),
      -1.234567890123456,
      -0.1,
      -static_cast<double>(f_min),
      -Falcata::kZeroThreshold * 2.0,
      std::nextafter(-Falcata::kZeroThreshold, -d_inf),
      -Falcata::kZeroThreshold,
      std::nextafter(-Falcata::kZeroThreshold, d_inf),
      -1e-36,
      -static_cast<double>(f_denorm),
      -static_cast<double>(f_denorm) * 0.5,
      -1e-100,
      -0.0,
      0.0,
      1e-100,
      static_cast<double>(f_denorm) * 0.5,
      static_cast<double>(f_denorm),
      1e-36,
      std::nextafter(Falcata::kZeroThreshold, -d_inf),
      Falcata::kZeroThreshold,
      std::nextafter(Falcata::kZeroThreshold, d_inf),
      Falcata::kZeroThreshold * 2.0,
      static_cast<double>(f_min),
      0.1,
      1.0 / 3.0,
      0.5 - 1e-12,
      0.5,
      0.5 + 1e-12,
      3.141592653589793,
      1e20 + 1e5,
      std::nextafter(d_fmax, -d_inf),
      d_fmax,
      std::nextafter(d_fmax, d_inf),
      d_fmax * 2.0,
      1e100,
      d_inf,
  };

  for (double t : thresholds) {
    const float thr = Falcata::TreeFlatPacker::FloatThresholdBelow(t);
    std::vector<float> xs = {
        -f_inf,
        -f_max,
        std::nextafter(-f_max, f_inf),
        -1.2345679f,
        -0.1f,
        -Falcata::kZeroThresholdF32,
        std::nextafter(-Falcata::kZeroThresholdF32, -f_inf),
        std::nextafter(-Falcata::kZeroThresholdF32, f_inf),
        -f_min,
        -f_denorm,
        -0.0f,
        0.0f,
        f_denorm,
        f_min,
        std::nextafter(Falcata::kZeroThresholdF32, -f_inf),
        Falcata::kZeroThresholdF32,
        std::nextafter(Falcata::kZeroThresholdF32, f_inf),
        0.1f,
        0.5f,
        std::nextafter(f_max, -f_inf),
        f_max,
        f_inf,
        thr,
        std::nextafter(thr, -f_inf),
        std::nextafter(thr, f_inf),
        std::nextafter(std::nextafter(thr, -f_inf), -f_inf),
        std::nextafter(std::nextafter(thr, f_inf), f_inf),
    };
    for (float x : xs) {
      const bool expected = (static_cast<double>(x) <= t);
      const bool got_le = (x <= thr);
      const bool got_not_gt = !(x > thr);
      EXPECT_EQ(got_le, expected) << "t=" << t << " thr=" << thr << " x=" << x;
      EXPECT_EQ(got_not_gt, expected) << "t=" << t << " thr=" << thr << " x=" << x;
    }
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(qnan <= thr);
    EXPECT_TRUE(!(qnan > thr));
  }
}

TEST(FlatForestF32, DecisionModesAndSanitizationBitIdentical) {
  const float f_inf = std::numeric_limits<float>::infinity();
  const float f_max = std::numeric_limits<float>::max();
  const float f_min = std::numeric_limits<float>::min();
  const float f_denorm = std::numeric_limits<float>::denorm_min();
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float zt = Falcata::kZeroThresholdF32;

  const std::vector<float> test_vals = {
      qnan,
      -qnan,
      -f_inf,
      -f_max,
      std::nextafter(-f_max, f_inf),
      -10.0f,
      -1.2345679f,
      std::nextafter(-1.2345679f, -f_inf),
      std::nextafter(-1.2345679f, f_inf),
      -0.1f,
      std::nextafter(-0.1f, -f_inf),
      std::nextafter(-0.1f, f_inf),
      -2.0e-35f,
      std::nextafter(-zt, -f_inf),
      -zt,
      std::nextafter(-zt, f_inf),
      -1.0e-36f,
      -f_min,
      -f_denorm,
      -0.0f,
      0.0f,
      f_denorm,
      f_min,
      1.0e-36f,
      std::nextafter(zt, -f_inf),
      zt,
      std::nextafter(zt, f_inf),
      2.0e-35f,
      std::nextafter(0.1f, -f_inf),
      0.1f,
      std::nextafter(0.1f, f_inf),
      10.0f,
      std::nextafter(f_max, -f_inf),
      f_max,
      f_inf,
  };

  const int32_t nrow = static_cast<int32_t>(test_vals.size());
  const int32_t ncol = 2;
  std::vector<float> X_f32_rm(static_cast<size_t>(nrow) * ncol, 0.0f);
  std::vector<float> X_f32_cm(static_cast<size_t>(nrow) * ncol, 0.0f);
  std::vector<double> X_f64_rm(static_cast<size_t>(nrow) * ncol, 0.0);
  for (int32_t r = 0; r < nrow; ++r) {
    X_f32_rm[r * ncol] = test_vals[r];
    X_f32_cm[r] = test_vals[r];
    X_f64_rm[r * ncol] = static_cast<double>(test_vals[r]);
  }

  // Test all 6 (MissingType x default_left) combinations:
  // MissingType::None=0 -> dt in {0, 2}; MissingType::Zero=1 -> dt in {4, 6}; MissingType::NaN=2 -> dt in {8, 10}
  const std::vector<int> decision_types = {0, 2, 4, 6, 8, 10};
  const std::vector<double> thresholds = {
      -std::numeric_limits<double>::infinity(),
      -1e100,
      -static_cast<double>(f_max),
      -1.234567890123456,
      -Falcata::kZeroThreshold * 2.0,
      -Falcata::kZeroThreshold,
      -1e-36,
      -0.0,
      0.0,
      1e-36,
      Falcata::kZeroThreshold,
      Falcata::kZeroThreshold * 2.0,
      0.1,
      static_cast<double>(f_max),
      1e100,
      std::numeric_limits<double>::infinity(),
  };

  for (int dt : decision_types) {
    for (double thr : thresholds) {
      const std::string model_str = MakeSingleSplitModelString(thr, dt, -1.25, 3.75);
      BoosterHandle booster = nullptr;
      int num_iter = 0;
      ASSERT_EQ(0, FLC_BoosterLoadModelFromString(model_str.c_str(), &num_iter, &booster));

      std::vector<double> out_f64(nrow, 0.0);
      std::vector<double> out_f32_rm(nrow, 0.0);
      std::vector<double> out_f32_cm(nrow, 0.0);
      std::vector<double> out_f32_sr(nrow, 0.0);
      std::vector<double> out_f32_fc(nrow, 0.0);
      std::vector<double> out_f32_mats(nrow, 0.0);
      int64_t out_len = 0;

      ASSERT_EQ(0, FLC_BoosterPredictForMat(
          booster, X_f64_rm.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
          C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &out_len, out_f64.data()));
      ASSERT_EQ(0, FLC_BoosterPredictForMat(
          booster, X_f32_rm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
          C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &out_len, out_f32_rm.data()));
      ASSERT_EQ(0, FLC_BoosterPredictForMat(
          booster, X_f32_cm.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 0,
          C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &out_len, out_f32_cm.data()));

      FastConfigHandle fc = nullptr;
      ASSERT_EQ(0, FLC_BoosterPredictForMatSingleRowFastInit(
          booster, C_API_PREDICT_NORMAL, 0, -1, C_API_DTYPE_FLOAT32, ncol, "num_threads=1", &fc));
      std::vector<const void*> row_ptrs(nrow);
      for (int32_t r = 0; r < nrow; ++r) {
        row_ptrs[r] = X_f32_rm.data() + static_cast<size_t>(r) * ncol;
        ASSERT_EQ(0, FLC_BoosterPredictForMatSingleRow(
            booster, row_ptrs[r], C_API_DTYPE_FLOAT32, ncol, 1,
            C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &out_len, &out_f32_sr[r]));
        ASSERT_EQ(0, FLC_BoosterPredictForMatSingleRowFast(
            fc, row_ptrs[r], &out_len, &out_f32_fc[r]));
      }
      ASSERT_EQ(0, FLC_FastConfigFree(fc));

      ASSERT_EQ(0, FLC_BoosterPredictForMats(
          booster, row_ptrs.data(), C_API_DTYPE_FLOAT32, nrow, ncol,
          C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &out_len, out_f32_mats.data()));

      ExpectBitEqual(out_f64, out_f32_rm, "f32_rm");
      ExpectBitEqual(out_f64, out_f32_cm, "f32_cm");
      ExpectBitEqual(out_f64, out_f32_sr, "f32_single_row");
      ExpectBitEqual(out_f64, out_f32_fc, "f32_fastconfig");
      ExpectBitEqual(out_f64, out_f32_mats, "f32_mats");

      ASSERT_EQ(0, FLC_BoosterFree(booster));
    }
  }
}

TEST(FlatForestF32, ConcurrentLazyInitAndLeafMutationInvalidation) {
  const std::string model_str = MakeSingleSplitModelString(0.1, 8, -2.5, 4.25);
  BoosterHandle booster = nullptr;
  int num_iter = 0;
  ASSERT_EQ(0, FLC_BoosterLoadModelFromString(model_str.c_str(), &num_iter, &booster));

  const int32_t nrow = 64;
  const int32_t ncol = 2;
  std::vector<float> X_f32(nrow * ncol, 0.0f);
  std::vector<double> X_f64(nrow * ncol, 0.0);
  for (int32_t r = 0; r < nrow; ++r) {
    float v = (r % 3 == 0) ? std::numeric_limits<float>::quiet_NaN()
                           : static_cast<float>(r - 32) * 0.05f;
    X_f32[r * ncol] = v;
    X_f64[r * ncol] = static_cast<double>(v);
  }

  std::vector<double> ref(nrow, 0.0);
  int64_t ref_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(
      booster, X_f64.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
      C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &ref_len, ref.data()));

  // Hammer lazy EnsureFlatForestF32() from multiple threads concurrently.
  std::vector<std::thread> threads;
  std::vector<std::vector<double>> outputs(8, std::vector<double>(nrow, 0.0));
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&, t]() {
      int64_t len = 0;
      ASSERT_EQ(0, FLC_BoosterPredictForMat(
          booster, X_f32.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
          C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &len, outputs[t].data()));
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  for (int t = 0; t < 8; ++t) {
    ExpectBitEqual(ref, outputs[t], "concurrent_f32");
  }

  // Mutate a leaf value and verify FlatForestF32 is invalidated and rebuilt.
  ASSERT_EQ(0, FLC_BoosterSetLeafValue(booster, 0, 0, 99.125));
  std::vector<double> ref_after(nrow, 0.0);
  std::vector<double> f32_after(nrow, 0.0);
  ASSERT_EQ(0, FLC_BoosterPredictForMat(
      booster, X_f64.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
      C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &ref_len, ref_after.data()));
  ASSERT_EQ(0, FLC_BoosterPredictForMat(
      booster, X_f32.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
      C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &ref_len, f32_after.data()));
  ExpectBitEqual(ref_after, f32_after, "after_leaf_mutation");

  ASSERT_EQ(0, FLC_BoosterFree(booster));
}

TEST(FlatForestF32, WideFeatureIndexAboveCompactLimit) {
  // Feature index 34000 > kMaxCompactFeature (32767) forces 12-byte FlatNodeF32 instead of 8-byte Compact.
  constexpr int kMaxFeatIdx = 35000;
  constexpr int kSplitFeat = 34000;
  std::ostringstream oss;
  oss << std::setprecision(17);
  oss << "tree\n"
      << "version=v4\n"
      << "num_class=1\n"
      << "num_tree_per_iteration=1\n"
      << "label_index=0\n"
      << "max_feature_idx=" << kMaxFeatIdx << "\n"
      << "objective=regression\n"
      << "feature_names=";
  for (int f = 0; f <= kMaxFeatIdx; ++f) {
    if (f > 0) oss << ' ';
    oss << 'f' << f;
  }
  oss << "\nfeature_infos=";
  for (int f = 0; f <= kMaxFeatIdx; ++f) {
    if (f > 0) oss << ' ';
    oss << "none";
  }
  oss << "\n\n";
  for (int t = 0; t < 5; ++t) {
    oss << "Tree=" << t << "\n"
        << "num_leaves=2\n"
        << "num_cat=0\n"
        << "split_feature=" << kSplitFeat << "\n"
        << "split_gain=1\n"
        << "threshold=" << (0.1 * (t + 1)) << "\n"
        << "decision_type=8\n"
        << "left_child=-1\n"
        << "right_child=-2\n"
        << "leaf_value=" << (-1.5 - t) << " " << (2.25 + t) << "\n"
        << "leaf_weight=1 1\n"
        << "leaf_count=1 1\n"
        << "internal_value=0\n"
        << "internal_weight=2\n"
        << "internal_count=2\n"
        << "is_linear=0\n"
        << "shrinkage=1\n\n";
  }
  oss << "end of trees\n";
  const std::string model_str = oss.str();

  BoosterHandle booster = nullptr;
  int num_iter = 0;
  ASSERT_EQ(0, FLC_BoosterLoadModelFromString(model_str.c_str(), &num_iter, &booster));

  const int32_t nrow = 8;
  const int32_t ncol = kMaxFeatIdx + 1;
  std::vector<float> X_f32(static_cast<size_t>(nrow) * ncol, 0.0f);
  std::vector<double> X_f64(static_cast<size_t>(nrow) * ncol, 0.0);
  const float vals[8] = {
      std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.1f, 0.25f, 0.35f, 0.45f, 0.55f, 1.0f};
  for (int32_t r = 0; r < nrow; ++r) {
    X_f32[static_cast<size_t>(r) * ncol + kSplitFeat] = vals[r];
    X_f64[static_cast<size_t>(r) * ncol + kSplitFeat] = static_cast<double>(vals[r]);
  }

  std::vector<double> out_f64(nrow, 0.0);
  std::vector<double> out_f32(nrow, 0.0);
  int64_t out_len = 0;
  ASSERT_EQ(0, FLC_BoosterPredictForMat(
      booster, X_f64.data(), C_API_DTYPE_FLOAT64, nrow, ncol, 1,
      C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &out_len, out_f64.data()));
  ASSERT_EQ(0, FLC_BoosterPredictForMat(
      booster, X_f32.data(), C_API_DTYPE_FLOAT32, nrow, ncol, 1,
      C_API_PREDICT_NORMAL, 0, -1, "num_threads=1", &out_len, out_f32.data()));
  ExpectBitEqual(out_f64, out_f32, "wide_feat_above_32767");

  ASSERT_EQ(0, FLC_BoosterFree(booster));
}
