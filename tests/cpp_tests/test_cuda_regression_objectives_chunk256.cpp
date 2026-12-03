/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>

#include <Falcata/config.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>
#include <Falcata/falcata_plan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../src/objective/cuda/cuda_regression_objective.hpp"
#include "../../src/objective/multi_regression_objective.hpp"
#include "../../src/objective/regression_objective.hpp"

namespace {

using Falcata::Config;
using Falcata::CUDABlockCount;
using Falcata::CUDAMultiRegressionL2;
using Falcata::CUDARegressionFairLoss;
using Falcata::CUDARegressionHuberLoss;
using Falcata::CUDARegressionL1loss;
using Falcata::CUDARegressionPoissonLoss;
using Falcata::CUDARegressionQuantileloss;
using Falcata::CUDAVector;
using Falcata::data_size_t;
using Falcata::FalcataPlan;
using Falcata::kMaxScore;
using Falcata::kMinScore;
using Falcata::label_t;
using Falcata::Metadata;
using Falcata::ObjectiveFunction;
using Falcata::RegressionFairLoss;
using Falcata::RegressionL1loss;
using Falcata::RegressionQuantileloss;
using Falcata::score_t;

struct ScopedPlan {
  FalcataPlan saved;
  ScopedPlan() : saved(FalcataPlan::Get()) {}
  ~ScopedPlan() { FalcataPlan::Mutable() = saved; }
};

uint32_t FloatBits(const float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

double ShiftDoubleUlps(const double v, const int64_t delta) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  bits = static_cast<uint64_t>(static_cast<int64_t>(bits) + delta);
  double out = 0.0;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Construct a double exactly halfway between float f and the next larger float (for normal positive f).
double FloatMidpointAbove(const float f) {
  uint32_t fbits = FloatBits(f);
  const double lo = static_cast<double>(f);
  fbits += 1;
  float next_f = 0.0f;
  std::memcpy(&next_f, &fbits, sizeof(next_f));
  return 0.5 * (lo + static_cast<double>(next_f));
}

void ExpectScoreArraysBitEqual(const std::vector<score_t>& actual,
                               const std::vector<score_t>& expected,
                               const char* tag) {
  ASSERT_EQ(actual.size(), expected.size()) << tag;
  for (size_t i = 0; i < actual.size(); ++i) {
    if (std::isnan(expected[i])) {
      EXPECT_TRUE(std::isnan(actual[i])) << tag << " idx=" << i;
    } else {
      EXPECT_EQ(FloatBits(static_cast<float>(actual[i])), FloatBits(static_cast<float>(expected[i])))
          << tag << " idx=" << i << " actual=" << actual[i] << " expected=" << expected[i];
    }
  }
}

// Verify precomputed 1024-row block min/max partials match the exact host min/max over each chunk.
void VerifyPrecomputedBlockMinMax(const ObjectiveFunction& obj,
                                  const int class_id,
                                  const score_t* d_grad,
                                  const score_t* d_hess,
                                  const std::vector<score_t>& h_grad,
                                  const std::vector<score_t>& h_hess,
                                  const data_size_t num_data,
                                  const char* tag) {
  constexpr int kBlock = ObjectiveFunction::CUDAPrecomputedGradMinMax::kBlockSize;
  const int num_blocks = CUDABlockCount(num_data, kBlock);
  ObjectiveFunction::CUDAPrecomputedGradMinMax mm;
  ASSERT_TRUE(obj.GetPrecomputedGradMinMax(class_id, &mm)) << tag << " class=" << class_id;
  EXPECT_EQ(mm.for_gradients, d_grad + static_cast<size_t>(class_id) * static_cast<size_t>(num_data)) << tag;
  EXPECT_EQ(mm.for_hessians, d_hess + static_cast<size_t>(class_id) * static_cast<size_t>(num_data)) << tag;
  EXPECT_EQ(mm.num_data, num_data) << tag;
  EXPECT_EQ(mm.num_blocks, num_blocks) << tag;

  std::vector<score_t> gmin(num_blocks), gmax(num_blocks), hmin(num_blocks), hmax(num_blocks);
  Falcata::CopyFromCUDADeviceToHost<score_t>(gmin.data(), mm.grad_min_blocks, num_blocks, __FILE__, __LINE__);
  Falcata::CopyFromCUDADeviceToHost<score_t>(gmax.data(), mm.grad_max_blocks, num_blocks, __FILE__, __LINE__);
  Falcata::CopyFromCUDADeviceToHost<score_t>(hmin.data(), mm.hess_min_blocks, num_blocks, __FILE__, __LINE__);
  Falcata::CopyFromCUDADeviceToHost<score_t>(hmax.data(), mm.hess_max_blocks, num_blocks, __FILE__, __LINE__);

  const size_t base = static_cast<size_t>(class_id) * static_cast<size_t>(num_data);
  for (int b = 0; b < num_blocks; ++b) {
    const data_size_t start = static_cast<data_size_t>(b) * kBlock;
    const data_size_t end = std::min(num_data, start + kBlock);
    score_t ref_gmin = kMaxScore;
    score_t ref_gmax = kMinScore;
    score_t ref_hmin = kMaxScore;
    score_t ref_hmax = kMinScore;
    for (data_size_t i = start; i < end; ++i) {
      const score_t g = h_grad[base + static_cast<size_t>(i)];
      const score_t h = h_hess[base + static_cast<size_t>(i)];
      if (g < ref_gmin) ref_gmin = g;
      if (g > ref_gmax) ref_gmax = g;
      if (h < ref_hmin) ref_hmin = h;
      if (h > ref_hmax) ref_hmax = h;
    }
    EXPECT_EQ(std::fabs(gmin[b]), std::fabs(ref_gmin)) << tag << " block=" << b << " gmin";
    EXPECT_EQ(std::fabs(gmax[b]), std::fabs(ref_gmax)) << tag << " block=" << b << " gmax";
    EXPECT_EQ(std::fabs(hmin[b]), std::fabs(ref_hmin)) << tag << " block=" << b << " hmin";
    EXPECT_EQ(std::fabs(hmax[b]), std::fabs(ref_hmax)) << tag << " block=" << b << " hmax";
    if (ref_gmin != 0.0f) {
      EXPECT_EQ(FloatBits(static_cast<float>(gmin[b])), FloatBits(static_cast<float>(ref_gmin)))
          << tag << " block=" << b << " gmin bits";
    }
    if (ref_gmax != 0.0f) {
      EXPECT_EQ(FloatBits(static_cast<float>(gmax[b])), FloatBits(static_cast<float>(ref_gmax)))
          << tag << " block=" << b << " gmax bits";
    }
    if (ref_hmin != 0.0f) {
      EXPECT_EQ(FloatBits(static_cast<float>(hmin[b])), FloatBits(static_cast<float>(ref_hmin)))
          << tag << " block=" << b << " hmin bits";
    }
    if (ref_hmax != 0.0f) {
      EXPECT_EQ(FloatBits(static_cast<float>(hmax[b])), FloatBits(static_cast<float>(ref_hmax)))
          << tag << " block=" << b << " hmax bits";
    }
  }
}

void RunFairCase(const double fair_c,
                 const std::vector<double>& scores,
                 const std::vector<label_t>& labels,
                 const std::vector<label_t>& weights,
                 const char* tag) {
  const data_size_t n = static_cast<data_size_t>(scores.size());
  Config config;
  std::unordered_map<std::string, std::string> params = {
      {"objective", "fair"},
      {"fair_c", std::to_string(fair_c)},
  };
  config.Set(params);
  // std::to_string may round extreme doubles like 1e-6 or 1e200; set config.fair_c directly.
  config.fair_c = fair_c;

  Metadata metadata;
  metadata.Init(n, -1, -1);
  metadata.SetLabel(labels.data(), n);
  if (!weights.empty()) {
    metadata.SetWeights(weights.data(), n);
  }
  metadata.CreateCUDAMetadata(0);

  CUDARegressionFairLoss cuda_obj(config);
  cuda_obj.Init(metadata, n);

  CUDAVector<double> d_scores(n);
  CUDAVector<score_t> d_grad_lean(n), d_hess_lean(n);
  CUDAVector<score_t> d_grad_exact(n), d_hess_exact(n);
  Falcata::CopyFromHostToCUDADevice<double>(d_scores.RawData(), scores.data(), n, __FILE__, __LINE__);

  ScopedPlan plan_guard;
  // Exact FP64 path (lean=off, fuse=off)
  FalcataPlan::Mutable().gradient_fp64_lean = false;
  FalcataPlan::Mutable().grad_minmax_fuse = false;
  FalcataPlan::Mutable().quant_training = false;
  cuda_obj.GetGradients(d_scores.RawData(), d_grad_exact.RawData(), d_hess_exact.RawData());
  Falcata::SynchronizeCUDADevice(__FILE__, __LINE__);

  // Lean + fused min/max path (lean=on, fuse=on, quant=true)
  FalcataPlan::Mutable().gradient_fp64_lean = true;
  FalcataPlan::Mutable().grad_minmax_fuse = true;
  FalcataPlan::Mutable().quant_training = true;
  cuda_obj.GetGradients(d_scores.RawData(), d_grad_lean.RawData(), d_hess_lean.RawData());
  Falcata::SynchronizeCUDADevice(__FILE__, __LINE__);

  std::vector<score_t> h_grad_exact(n), h_hess_exact(n), h_grad_lean(n), h_hess_lean(n);
  Falcata::CopyFromCUDADeviceToHost<score_t>(h_grad_exact.data(), d_grad_exact.RawData(), n, __FILE__, __LINE__);
  Falcata::CopyFromCUDADeviceToHost<score_t>(h_hess_exact.data(), d_hess_exact.RawData(), n, __FILE__, __LINE__);
  Falcata::CopyFromCUDADeviceToHost<score_t>(h_grad_lean.data(), d_grad_lean.RawData(), n, __FILE__, __LINE__);
  Falcata::CopyFromCUDADeviceToHost<score_t>(h_hess_lean.data(), d_hess_lean.RawData(), n, __FILE__, __LINE__);

  ExpectScoreArraysBitEqual(h_grad_lean, h_grad_exact, (std::string(tag) + " fair grad lean vs exact").c_str());
  ExpectScoreArraysBitEqual(h_hess_lean, h_hess_exact, (std::string(tag) + " fair hess lean vs exact").c_str());

  // Also check against CPU RegressionFairLoss and verify fused block min/max when inputs contain no NaNs.
  bool any_nan = false;
  for (double s : scores) {
    if (std::isnan(s)) any_nan = true;
  }
  for (size_t i = 0; i < h_grad_lean.size(); ++i) {
    if (std::isnan(h_grad_lean[i]) || std::isnan(h_hess_lean[i])) any_nan = true;
  }
  if (!any_nan) {
    RegressionFairLoss cpu_obj(config);
    cpu_obj.Init(metadata, n);
    std::vector<score_t> h_grad_cpu(n), h_hess_cpu(n);
    cpu_obj.GetGradients(scores.data(), h_grad_cpu.data(), h_hess_cpu.data());
    ExpectScoreArraysBitEqual(h_grad_lean, h_grad_cpu, (std::string(tag) + " fair grad lean vs cpu").c_str());
    ExpectScoreArraysBitEqual(h_hess_lean, h_hess_cpu, (std::string(tag) + " fair hess lean vs cpu").c_str());
    VerifyPrecomputedBlockMinMax(cuda_obj, 0, d_grad_lean.RawData(), d_hess_lean.RawData(),
                                 h_grad_lean, h_hess_lean, n, tag);
  }
}

}  // namespace

TEST(CUDARegressionObjectivesChunk256, FairLeanExactBitIdentityAndUlpBoundaries) {
  // 1. Construct adversarial ULP-boundary values sweeping directly across float rounding midpoints
  //    of BOTH g = c * diff / (|diff| + c) and h = c^2 / (|diff| + c)^2, plus extreme regimes.
  const std::vector<double> c_values = {1e-6, 0.1, 1.0, 2.5, 1e6, 1e38, 1e200};
  const int64_t ulp_deltas[] = {-1025, -1024, -513, -512, -275, -140, -10, -2, -1, 0,
                                1, 2, 10, 140, 275, 512, 513, 1024, 1025};

  for (const double c : c_values) {
    std::vector<double> scores;
    std::vector<label_t> labels;
    std::vector<label_t> weights;

    // Exact zero, signed zero, subnormal/tiny/huge finite diffs
    const double finite_specials[] = {
        0.0, -0.0, 1e-300, -1e-300, 1e-40, -1e-40, 1e-37, -1e-37,
        1e-12, -1e-12, 1e-6, -1e-6, 0.5, -0.5, 1.0, -1.0, c, -c,
        1e6, -1e6, 1e20, -1e20, 1e38, -1e38, 1e200, -1e200,
    };
    for (double s : finite_specials) {
      scores.push_back(s);
      labels.push_back(0.0f);
      weights.push_back(1.25f);
    }

    // Sweep ULP boundaries of g and h when c is normal
    if (c >= 1e-6 && c <= 1e6) {
      const float g_anchors[] = {1e-30f, 1e-6f, 0.125f, 0.33333334f, 0.5f, 0.75f, 0.999999f};
      for (float frac : g_anchors) {
        const float g_anchor = static_cast<float>(c) * frac;
        if (g_anchor > 0.0f && static_cast<double>(g_anchor) < 0.9999999 * c) {
          const double g_mid = FloatMidpointAbove(g_anchor);
          const double diff_star = c * g_mid / (c - g_mid);
          for (int64_t d : ulp_deltas) {
            const double diff_p = ShiftDoubleUlps(diff_star, d);
            scores.push_back(diff_p);
            labels.push_back(0.0f);
            weights.push_back(1.0f);
            scores.push_back(-diff_p);
            labels.push_back(0.0f);
            weights.push_back(1.75f);
          }
        }
      }
      const float h_anchors[] = {1e-30f, 1e-12f, 1e-6f, 0.01f, 0.25f, 0.5f, 0.75f, 0.999f};
      for (float h_anchor : h_anchors) {
        const double h_mid = FloatMidpointAbove(h_anchor);
        const double diff_star = c * (1.0 / std::sqrt(h_mid) - 1.0);
        if (std::isfinite(diff_star) && diff_star > 0.0) {
          for (int64_t d : ulp_deltas) {
            const double diff_p = ShiftDoubleUlps(diff_star, d);
            scores.push_back(diff_p);
            labels.push_back(0.0f);
            weights.push_back(0.75f);
          }
        }
      }
    }

    // Extreme weight edge cases (0, subnormal, negative, huge, tiny)
    const label_t extreme_weights[] = {0.0f, -0.0f, 1e-40f, 1e-37f, 1e-20f, 0.5f, 1.0f, 1e20f, 1e37f, -2.5f};
    for (label_t w : extreme_weights) {
      scores.push_back(1.23456789012345);
      labels.push_back(0.5f);
      weights.push_back(w);
    }

    // Subnormal and extreme labels
    scores.push_back(0.25);
    labels.push_back(1e-40f);
    weights.push_back(1.0f);
    scores.push_back(0.25);
    labels.push_back(-1e-40f);
    weights.push_back(1.0f);

    const std::string tag = "c=" + std::to_string(c);
    RunFairCase(c, scores, labels, {}, (tag + " unweighted").c_str());
    RunFairCase(c, scores, labels, weights, (tag + " weighted").c_str());

    // Separate non-finite (Inf/NaN) check so the finite ULP sweep above exercises CPU parity & VerifyPrecomputedBlockMinMax.
    const std::vector<double> nonfinite_scores = {
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN(),
        0.5,
    };
    const std::vector<label_t> nonfinite_labels = {0.0f, 0.0f, 0.0f, 0.25f};
    const std::vector<label_t> nonfinite_weights = {1.0f, 1.0f, 1.0f, 0.0f};
    RunFairCase(c, nonfinite_scores, nonfinite_labels, {}, (tag + " nonfinite u").c_str());
    RunFairCase(c, nonfinite_scores, nonfinite_labels, nonfinite_weights, (tag + " nonfinite w").c_str());
  }

  // 2. Non-1024-multiple sizes including 100,000 rows spanning wide score/label/weight distributions
  const data_size_t sizes[] = {1, 33, 1023, 1024, 1025, 100000};
  std::mt19937_64 rng(20261201ULL);
  std::normal_distribution<double> score_dist(0.0, 5.0);
  std::uniform_real_distribution<float> label_dist(-10.0f, 10.0f);
  std::uniform_real_distribution<float> weight_dist(0.1f, 5.0f);
  for (const data_size_t n : sizes) {
    std::vector<double> scores(n);
    std::vector<label_t> labels(n);
    std::vector<label_t> weights(n);
    for (data_size_t i = 0; i < n; ++i) {
      scores[i] = score_dist(rng);
      labels[i] = label_dist(rng);
      weights[i] = weight_dist(rng);
    }
    const std::string tag = "n=" + std::to_string(n);
    RunFairCase(1.0, scores, labels, {}, (tag + " unweighted").c_str());
    RunFairCase(1.0, scores, labels, weights, (tag + " weighted").c_str());
  }
}

TEST(CUDARegressionObjectivesChunk256, PoissonChunk256FusedMinMaxAndLeanExact) {
  const data_size_t sizes[] = {1, 33, 1023, 1024, 1025, 100000};
  std::mt19937_64 rng(20261202ULL);
  std::uniform_real_distribution<double> score_dist(-4.0, 4.0);
  std::uniform_real_distribution<float> weight_dist(0.25f, 3.0f);

  for (const bool weighted : {false, true}) {
    for (const data_size_t n : sizes) {
      std::vector<double> scores(n);
      std::vector<label_t> labels(n);
      std::vector<label_t> weights;
      if (weighted) weights.resize(n);
      for (data_size_t i = 0; i < n; ++i) {
        scores[i] = score_dist(rng);
        labels[i] = static_cast<label_t>((i % 15) + 1);
        if (weighted) weights[i] = weight_dist(rng);
      }
      // Exercise cancellation and |score| > 80 fallback on larger sizes
      if (n >= 33) {
        scores[0] = std::log(static_cast<double>(labels[0]));
        scores[1] = 85.0;
        scores[2] = -85.0;
        scores[3] = 60.0;
        scores[4] = -60.0;
        if (weighted) {
          weights[5] = 1e-40f;  // subnormal weight
          weights[6] = 0.0f;
        }
      }

      Config config;
      config.Set({{"objective", "poisson"}, {"poisson_max_delta_step", "0.7"}});
      Metadata metadata;
      metadata.Init(n, -1, -1);
      metadata.SetLabel(labels.data(), n);
      if (weighted) metadata.SetWeights(weights.data(), n);
      metadata.CreateCUDAMetadata(0);

      CUDARegressionPoissonLoss cuda_obj(config);
      cuda_obj.Init(metadata, n);

      CUDAVector<double> d_scores(n);
      CUDAVector<score_t> d_grad_exact(n), d_hess_exact(n), d_grad_lean(n), d_hess_lean(n);
      Falcata::CopyFromHostToCUDADevice<double>(d_scores.RawData(), scores.data(), n, __FILE__, __LINE__);

      ScopedPlan plan_guard;
      FalcataPlan::Mutable().gradient_fp64_lean = false;
      FalcataPlan::Mutable().grad_minmax_fuse = false;
      FalcataPlan::Mutable().quant_training = false;
      cuda_obj.GetGradients(d_scores.RawData(), d_grad_exact.RawData(), d_hess_exact.RawData());
      Falcata::SynchronizeCUDADevice(__FILE__, __LINE__);

      FalcataPlan::Mutable().gradient_fp64_lean = true;
      FalcataPlan::Mutable().grad_minmax_fuse = true;
      FalcataPlan::Mutable().quant_training = true;
      cuda_obj.GetGradients(d_scores.RawData(), d_grad_lean.RawData(), d_hess_lean.RawData());
      Falcata::SynchronizeCUDADevice(__FILE__, __LINE__);

      std::vector<score_t> h_ge(n), h_he(n), h_gl(n), h_hl(n);
      Falcata::CopyFromCUDADeviceToHost<score_t>(h_ge.data(), d_grad_exact.RawData(), n, __FILE__, __LINE__);
      Falcata::CopyFromCUDADeviceToHost<score_t>(h_he.data(), d_hess_exact.RawData(), n, __FILE__, __LINE__);
      Falcata::CopyFromCUDADeviceToHost<score_t>(h_gl.data(), d_grad_lean.RawData(), n, __FILE__, __LINE__);
      Falcata::CopyFromCUDADeviceToHost<score_t>(h_hl.data(), d_hess_lean.RawData(), n, __FILE__, __LINE__);

      const std::string tag = "poisson n=" + std::to_string(n) + (weighted ? " w" : " u");
      ExpectScoreArraysBitEqual(h_gl, h_ge, (tag + " grad").c_str());
      ExpectScoreArraysBitEqual(h_hl, h_he, (tag + " hess").c_str());
      VerifyPrecomputedBlockMinMax(cuda_obj, 0, d_grad_lean.RawData(), d_hess_lean.RawData(),
                                   h_gl, h_hl, n, tag.c_str());
    }
  }
}

TEST(CUDARegressionObjectivesChunk256, MultiRegressionL2Chunk256FusedMinMaxAndSkipHess) {
  const int target_counts[] = {2, 4, 8, 16};
  const data_size_t sizes[] = {1, 33, 1023, 1024, 1025};
  std::mt19937_64 rng(20261203ULL);
  std::normal_distribution<double> score_dist(0.0, 3.0);
  std::uniform_real_distribution<float> label_dist(-5.0f, 5.0f);
  std::uniform_real_distribution<float> weight_dist(0.2f, 4.0f);

  for (const int num_target : target_counts) {
    for (const bool weighted : {false, true}) {
      for (const data_size_t n : sizes) {
        const size_t total = static_cast<size_t>(n) * static_cast<size_t>(num_target);
        std::vector<double> scores1(total), scores2(total);
        std::vector<label_t> labels(total);
        std::vector<label_t> weights;
        if (weighted) weights.resize(n);
        for (size_t i = 0; i < total; ++i) {
          scores1[i] = score_dist(rng);
          scores2[i] = score_dist(rng) * 2.0 + 0.5;
          labels[i] = label_dist(rng);
        }
        if (weighted) {
          for (data_size_t i = 0; i < n; ++i) weights[i] = weight_dist(rng);
        }

        Config config;
        config.Set({{"objective", "multi_regression"}, {"num_class", std::to_string(num_target)}});
        Metadata metadata;
        metadata.Init(n, -1, -1);
        metadata.SetLabel(labels.data(), static_cast<data_size_t>(total));
        if (weighted) metadata.SetWeights(weights.data(), n);
        metadata.CreateCUDAMetadata(0);

        CUDAMultiRegressionL2 cuda_obj(config);
        cuda_obj.Init(metadata, n);

        CUDAVector<double> d_scores1(total), d_scores2(total);
        CUDAVector<score_t> d_grad(total), d_hess(total);
        Falcata::CopyFromHostToCUDADevice<double>(d_scores1.RawData(), scores1.data(), total, __FILE__, __LINE__);
        Falcata::CopyFromHostToCUDADevice<double>(d_scores2.RawData(), scores2.data(), total, __FILE__, __LINE__);

        ScopedPlan plan_guard;
        FalcataPlan::Mutable().grad_minmax_fuse = true;
        FalcataPlan::Mutable().quant_training = true;
        FalcataPlan::Mutable().const_hess_no_write = true;

        // Round 0 (writes hessians = 1.0f or weight) and Round 1 (skips constant hessian write when unweighted)
        for (int round = 0; round < 2; ++round) {
          const auto& cur_scores = round == 0 ? scores1 : scores2;
          const auto& d_cur = round == 0 ? d_scores1 : d_scores2;
          cuda_obj.GetGradients(d_cur.RawData(), d_grad.RawData(), d_hess.RawData());
          Falcata::SynchronizeCUDADevice(__FILE__, __LINE__);

          std::vector<score_t> h_grad(total), h_hess(total), ref_grad(total), ref_hess(total);
          Falcata::CopyFromCUDADeviceToHost<score_t>(h_grad.data(), d_grad.RawData(), total, __FILE__, __LINE__);
          Falcata::CopyFromCUDADeviceToHost<score_t>(h_hess.data(), d_hess.RawData(), total, __FILE__, __LINE__);

          // Reference matches GPU formula: static_cast<score_t>(score - label) * weight
          for (int k = 0; k < num_target; ++k) {
            const size_t off = static_cast<size_t>(k) * static_cast<size_t>(n);
            for (data_size_t i = 0; i < n; ++i) {
              const size_t idx = off + static_cast<size_t>(i);
              if (!weighted) {
                ref_grad[idx] = static_cast<score_t>(cur_scores[idx] - labels[idx]);
                ref_hess[idx] = 1.0f;
              } else {
                const score_t w = static_cast<score_t>(weights[i]);
                ref_grad[idx] = static_cast<score_t>(cur_scores[idx] - labels[idx]) * w;
                ref_hess[idx] = w;
              }
            }
          }
          const std::string tag = "multi_l2 T=" + std::to_string(num_target) +
                                  " n=" + std::to_string(n) +
                                  (weighted ? " w" : " u") +
                                  " r=" + std::to_string(round);
          ExpectScoreArraysBitEqual(h_grad, ref_grad, (tag + " grad").c_str());
          ExpectScoreArraysBitEqual(h_hess, ref_hess, (tag + " hess").c_str());
          for (int k = 0; k < num_target; ++k) {
            VerifyPrecomputedBlockMinMax(cuda_obj, k, d_grad.RawData(), d_hess.RawData(),
                                         h_grad, h_hess, n, tag.c_str());
          }
        }
      }
    }
  }
}

TEST(CUDARegressionObjectivesChunk256, L1HuberQuantileChunk256AndFusedMinMaxExact) {
  const data_size_t sizes[] = {1, 33, 1023, 1024, 1025};
  std::mt19937_64 rng(20261204ULL);
  std::normal_distribution<double> score_dist(0.0, 4.0);
  std::uniform_real_distribution<float> label_dist(-4.0f, 4.0f);
  std::uniform_real_distribution<float> weight_dist(0.3f, 2.7f);

  for (const bool weighted : {false, true}) {
    for (const data_size_t n : sizes) {
      std::vector<double> scores1(n), scores2(n);
      std::vector<label_t> labels(n);
      std::vector<label_t> weights;
      if (weighted) weights.resize(n);
      for (data_size_t i = 0; i < n; ++i) {
        scores1[i] = score_dist(rng);
        scores2[i] = score_dist(rng) + 1.0;
        labels[i] = label_dist(rng);
        if (weighted) weights[i] = weight_dist(rng);
      }
      // Hit exact diff == 0 and diff == +-alpha boundaries
      scores1[0] = static_cast<double>(labels[0]);
      if (n > 2) {
        scores1[1] = static_cast<double>(labels[1]) + 1.0;
        scores1[2] = static_cast<double>(labels[2]) - 1.0;
      }

      Metadata metadata;
      metadata.Init(n, -1, -1);
      metadata.SetLabel(labels.data(), n);
      if (weighted) metadata.SetWeights(weights.data(), n);
      metadata.CreateCUDAMetadata(0);

      CUDAVector<double> d_s1(n), d_s2(n);
      Falcata::CopyFromHostToCUDADevice<double>(d_s1.RawData(), scores1.data(), n, __FILE__, __LINE__);
      Falcata::CopyFromHostToCUDADevice<double>(d_s2.RawData(), scores2.data(), n, __FILE__, __LINE__);

      auto check_obj = [&](const std::string& obj_name, ObjectiveFunction& cuda_obj,
                           auto&& fill_ref) {
        CUDAVector<score_t> d_grad(n), d_hess(n);
        ScopedPlan plan_guard;
        FalcataPlan::Mutable().grad_minmax_fuse = true;
        FalcataPlan::Mutable().quant_training = true;
        FalcataPlan::Mutable().const_hess_no_write = true;

        for (int round = 0; round < 2; ++round) {
          const auto& s = round == 0 ? scores1 : scores2;
          const auto& d_s = round == 0 ? d_s1 : d_s2;
          cuda_obj.GetGradients(d_s.RawData(), d_grad.RawData(), d_hess.RawData());
          Falcata::SynchronizeCUDADevice(__FILE__, __LINE__);

          std::vector<score_t> h_grad(n), h_hess(n), ref_grad(n), ref_hess(n);
          Falcata::CopyFromCUDADeviceToHost<score_t>(h_grad.data(), d_grad.RawData(), n, __FILE__, __LINE__);
          Falcata::CopyFromCUDADeviceToHost<score_t>(h_hess.data(), d_hess.RawData(), n, __FILE__, __LINE__);
          fill_ref(s, &ref_grad, &ref_hess);

          const std::string tag = obj_name + " n=" + std::to_string(n) +
                                  (weighted ? " w" : " u") + " r=" + std::to_string(round);
          ExpectScoreArraysBitEqual(h_grad, ref_grad, (tag + " grad").c_str());
          ExpectScoreArraysBitEqual(h_hess, ref_hess, (tag + " hess").c_str());
          VerifyPrecomputedBlockMinMax(cuda_obj, 0, d_grad.RawData(), d_hess.RawData(),
                                       h_grad, h_hess, n, tag.c_str());
        }
      };

      {
        Config cfg;
        cfg.Set({{"objective", "regression_l1"}});
        CUDARegressionL1loss cu(cfg);
        RegressionL1loss cpu(cfg);
        cu.Init(metadata, n);
        cpu.Init(metadata, n);
        check_obj("l1", cu, [&](const std::vector<double>& s, std::vector<score_t>* g, std::vector<score_t>* h) {
          cpu.GetGradients(s.data(), g->data(), h->data());
        });
      }
      {
        const double alpha = 1.0;
        Config cfg;
        cfg.Set({{"objective", "huber"}, {"alpha", "1.0"}});
        CUDARegressionHuberLoss cu(cfg);
        cu.Init(metadata, n);
        check_obj("huber", cu, [&](const std::vector<double>& s, std::vector<score_t>* g, std::vector<score_t>* h) {
          for (data_size_t i = 0; i < n; ++i) {
            const double diff = s[i] - static_cast<double>(labels[i]);
            if (!weighted) {
              if (std::fabs(diff) <= alpha) {
                (*g)[i] = static_cast<score_t>(diff);
              } else {
                const score_t sign = static_cast<score_t>((diff > 0.0f) - (diff < 0.0f));
                (*g)[i] = static_cast<score_t>(sign * alpha);
              }
              (*h)[i] = 1.0f;
            } else {
              const score_t w = static_cast<score_t>(weights[i]);
              if (std::fabs(diff) <= alpha) {
                (*g)[i] = static_cast<score_t>(diff) * w;
              } else {
                const score_t sign = static_cast<score_t>((diff > 0.0f) - (diff < 0.0f));
                (*g)[i] = static_cast<score_t>(sign * alpha) * w;
              }
              (*h)[i] = w;
            }
          }
        });
      }
      {
        Config cfg;
        cfg.Set({{"objective", "quantile"}, {"alpha", "0.75"}});
        CUDARegressionQuantileloss cu(cfg);
        RegressionQuantileloss cpu(cfg);
        cu.Init(metadata, n);
        cpu.Init(metadata, n);
        check_obj("quantile", cu, [&](const std::vector<double>& s, std::vector<score_t>* g, std::vector<score_t>* h) {
          cpu.GetGradients(s.data(), g->data(), h->data());
        });
      }
    }
  }
}
