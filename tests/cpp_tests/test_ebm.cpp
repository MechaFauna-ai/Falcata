/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/ebm.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace Falcata {
namespace {

TEST(EBM, AdditiveRegressionAndExactLocalAdditivity) {
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::normal_distribution<double> noise(0.0, 0.05);

  const int64_t n_train = 1200;
  const int64_t n_test = 300;
  const int32_t p = 4;
  std::vector<float> x_tr(static_cast<size_t>(n_train * p));
  std::vector<double> y_tr(static_cast<size_t>(n_train));
  for (int64_t r = 0; r < n_train; ++r) {
    for (int32_t j = 0; j < p; ++j) x_tr[r * p + j] = dist(rng);
    const double x0 = x_tr[r * p + 0];
    const double x1 = x_tr[r * p + 1];
    y_tr[r] = 2.0 * std::sin(x0) + 0.5 * x1 * x1 + noise(rng);
  }

  std::vector<float> x_te(static_cast<size_t>(n_test * p));
  std::vector<double> y_te(static_cast<size_t>(n_test));
  for (int64_t r = 0; r < n_test; ++r) {
    for (int32_t j = 0; j < p; ++j) x_te[r * p + j] = dist(rng);
    const double x0 = x_te[r * p + 0];
    const double x1 = x_te[r * p + 1];
    y_te[r] = 2.0 * std::sin(x0) + 0.5 * x1 * x1;
  }

  EBMConfig cfg;
  cfg.objective = EBMObjective::kRegression;
  cfg.outer_bags = 4;
  cfg.max_rounds = 400;
  cfg.max_interactions = 0;
  cfg.learning_rate = 0.05;
  cfg.early_stopping_rounds = 40;
  cfg.seed = 7;

  std::unique_ptr<EBMModel> model;
  FitEBM(x_tr.data(), y_tr.data(), nullptr, n_train, p, cfg, &model);
  ASSERT_NE(model, nullptr);
  EXPECT_EQ(model->terms.size(), static_cast<size_t>(p));

  std::vector<double> preds(static_cast<size_t>(n_test));
  PredictEBM(*model, x_te.data(), n_test, p, true, false, 0, 2, preds.data());

  double mse = 0.0;
  for (int64_t r = 0; r < n_test; ++r) {
    const double d = preds[r] - y_te[r];
    mse += d * d;
  }
  mse /= static_cast<double>(n_test);
  EXPECT_LT(mse, 0.08);

  // Signal features 0 and 1 must dominate noise features 2 and 3
  EXPECT_GT(model->terms[0].importance, 5.0 * model->terms[2].importance);
  EXPECT_GT(model->terms[1].importance, 3.0 * model->terms[3].importance);

  // Exact local additivity: intercept + sum_t contrib[r, t] == raw_pred[r]
  std::vector<double> contribs(static_cast<size_t>(n_test * p));
  ExplainLocalEBM(*model, x_te.data(), n_test, p, false, 0, 2, contribs.data());
  for (int64_t r = 0; r < n_test; ++r) {
    double acc = model->intercept[0];
    for (int32_t t = 0; t < p; ++t) acc += contribs[r * p + t];
    EXPECT_NEAR(acc, preds[r], 1e-12);
  }
}

TEST(EBM, FastInteractionDetectionAndPurificationInvariance) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  const int64_t n = 2000;
  const int32_t p = 5;
  std::vector<float> x(static_cast<size_t>(n * p));
  std::vector<double> y(static_cast<size_t>(n));
  for (int64_t r = 0; r < n; ++r) {
    for (int32_t j = 0; j < p; ++j) x[r * p + j] = dist(rng);
    // Pure XOR / product interaction between features 1 and 3
    y[r] = 1.5 * x[r * p + 0] + 4.0 * x[r * p + 1] * x[r * p + 3];
  }

  EBMConfig cfg;
  cfg.objective = EBMObjective::kRegression;
  cfg.outer_bags = 3;
  cfg.max_rounds = 250;
  cfg.max_interaction_rounds = 250;
  cfg.max_interactions = 2;
  cfg.learning_rate = 0.05;
  cfg.interaction_learning_rate = 0.05;
  cfg.purify = true;
  cfg.seed = 99;

  std::unique_ptr<EBMModel> purified;
  FitEBM(x.data(), y.data(), nullptr, n, p, cfg, &purified);
  ASSERT_GT(purified->terms.size(), static_cast<size_t>(p));

  // Top FAST interaction must be (1, 3)
  const auto& top_inter = purified->terms[p];
  ASSERT_EQ(top_inter.features.size(), 2u);
  EXPECT_EQ(top_inter.features[0], 1);
  EXPECT_EQ(top_inter.features[1], 3);

  // Verify zero weighted mean for all 1D main effects and zero weighted row/col marginals for 2D
  for (int32_t f = 0; f < p; ++f) {
    const auto& term = purified->terms[f];
    double wf = 0.0, wsum = 0.0;
    for (int32_t b = 0; b < term.num_cells; ++b) {
      wf += term.bin_weights[b] * term.scores[b];
      wsum += term.bin_weights[b];
    }
    EXPECT_NEAR(wf / wsum, 0.0, 1e-10);
  }
  const int32_t bins_a = top_inter.bin_dims[0];
  const int32_t bb = top_inter.bin_dims[1];
  for (int32_t a = 0; a < bins_a; ++a) {
    double wf = 0.0, wsum = 0.0;
    for (int32_t b = 0; b < bb; ++b) {
      wf += top_inter.bin_weights[a * bb + b] * top_inter.scores[a * bb + b];
      wsum += top_inter.bin_weights[a * bb + b];
    }
    if (wsum > 0.0) {
      EXPECT_NEAR(wf / wsum, 0.0, 1e-9);
    }
  }
  for (int32_t b = 0; b < bb; ++b) {
    double wf = 0.0, wsum = 0.0;
    for (int32_t a = 0; a < bins_a; ++a) {
      wf += top_inter.bin_weights[a * bb + b] * top_inter.scores[a * bb + b];
      wsum += top_inter.bin_weights[a * bb + b];
    }
    if (wsum > 0.0) {
      EXPECT_NEAR(wf / wsum, 0.0, 1e-9);
    }
  }

  // Exact prediction invariance between purify=true and purify=false on unseen random test data
  cfg.purify = false;
  std::unique_ptr<EBMModel> unpurified;
  FitEBM(x.data(), y.data(), nullptr, n, p, cfg, &unpurified);

  const int64_t n_test = 250;
  std::vector<float> x_te(static_cast<size_t>(n_test * p));
  for (size_t i = 0; i < x_te.size(); ++i) x_te[i] = dist(rng);
  // Inject edge values including NaN and infinities
  x_te[0] = std::numeric_limits<float>::quiet_NaN();
  x_te[p + 1] = std::numeric_limits<float>::infinity();
  x_te[2 * p + 3] = -std::numeric_limits<float>::infinity();

  std::vector<double> p1(static_cast<size_t>(n_test));
  std::vector<double> p2(static_cast<size_t>(n_test));
  PredictEBM(*purified, x_te.data(), n_test, p, true, false, 0, 2, p1.data());
  PredictEBM(*unpurified, x_te.data(), n_test, p, true, false, 0, 2, p2.data());
  for (int64_t r = 0; r < n_test; ++r) {
    EXPECT_NEAR(p1[r], p2[r], 1e-11);
  }
}

TEST(EBM, BinaryMulticlassCategoricalMonotoneAndSerialization) {
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> u(-2.0f, 2.0f);

  // 1. Monotone regression check (+1 on feat 0, -1 on feat 1)
  const int64_t n = 1000;
  const int32_t p = 3;
  std::vector<float> x(static_cast<size_t>(n * p));
  std::vector<double> y(static_cast<size_t>(n));
  for (int64_t r = 0; r < n; ++r) {
    x[r * p + 0] = u(rng);
    x[r * p + 1] = u(rng);
    x[r * p + 2] = static_cast<float>(r % 5);  // categorical
    y[r] = 2.0 * x[r * p + 0] - 1.5 * x[r * p + 1] + ((r % 5) == 2 ? 3.0 : -0.5);
  }

  EBMConfig cfg;
  cfg.objective = EBMObjective::kRegression;
  cfg.outer_bags = 3;
  cfg.max_rounds = 200;
  cfg.max_interactions = 3;  // FAST must skip monotone feats 0 and 1
  cfg.learning_rate = 0.05;
  cfg.is_categorical = {0, 0, 1};
  cfg.monotone_constraints = {1, -1, 0};

  std::unique_ptr<EBMModel> m;
  FitEBM(x.data(), y.data(), nullptr, n, p, cfg, &m);
  // Only non-monotone feature is feat 2, so 0 interaction pairs can be selected
  EXPECT_EQ(m->terms.size(), static_cast<size_t>(p));

  const auto& s0 = m->terms[0].scores;
  const int32_t v0 = m->features[0].num_main_bins - 1;
  for (int32_t b = 1; b < v0; ++b) {
    EXPECT_GE(s0[b] + 1e-12, s0[b - 1]);
  }
  const auto& s1 = m->terms[1].scores;
  const int32_t v1 = m->features[1].num_main_bins - 1;
  for (int32_t b = 1; b < v1; ++b) {
    EXPECT_LE(s1[b] - 1e-12, s1[b - 1]);
  }

  // 2. Multiclass classification + serialization round-trip
  std::vector<double> y_mc(static_cast<size_t>(n));
  for (int64_t r = 0; r < n; ++r) {
    const float a = x[r * p + 0];
    const float b = x[r * p + 1];
    if (a + b > 0.8f) y_mc[r] = 2.0;
    else if (a - b > 0.2f) y_mc[r] = 1.0;
    else y_mc[r] = 0.0;
  }
  EBMConfig mc_cfg;
  mc_cfg.objective = EBMObjective::kMulticlass;
  mc_cfg.num_class = 3;
  mc_cfg.outer_bags = 2;
  mc_cfg.max_rounds = 150;
  mc_cfg.max_interaction_rounds = 80;
  mc_cfg.max_interactions = 1;
  mc_cfg.learning_rate = 0.08;
  mc_cfg.interaction_learning_rate = 0.08;
  mc_cfg.seed = 11;

  std::unique_ptr<EBMModel> mc_model;
  FitEBM(x.data(), y_mc.data(), nullptr, n, p, mc_cfg, &mc_model);
  std::vector<double> probs(static_cast<size_t>(n * 3));
  PredictEBM(*mc_model, x.data(), n, p, false, false, 0, 2, probs.data());
  int64_t correct = 0;
  for (int64_t r = 0; r < n; ++r) {
    const double sum_p = probs[r * 3 + 0] + probs[r * 3 + 1] + probs[r * 3 + 2];
    EXPECT_NEAR(sum_p, 1.0, 1e-12);
    int best = 0;
    if (probs[r * 3 + 1] > probs[r * 3 + best]) best = 1;
    if (probs[r * 3 + 2] > probs[r * 3 + best]) best = 2;
    if (best == static_cast<int>(y_mc[r])) ++correct;
  }
  EXPECT_GT(static_cast<double>(correct) / static_cast<double>(n), 0.88);

  // Serialize & deserialize round-trip
  std::string blob;
  SerializeEBM(*mc_model, &blob);
  EXPECT_EQ(blob.size(), ComputeEBMSerializedBytes(*mc_model));
  std::unique_ptr<EBMModel> loaded;
  DeserializeEBM(blob.data(), blob.size(), &loaded);
  std::vector<double> probs2(static_cast<size_t>(n * 3));
  PredictEBM(*loaded, x.data(), n, p, false, false, 0, 2, probs2.data());
  for (size_t i = 0; i < probs.size(); ++i) {
    EXPECT_DOUBLE_EQ(probs[i], probs2[i]);
  }

  // Corrupt buffer rejection
  std::string truncated = blob.substr(0, blob.size() / 2);
  std::unique_ptr<EBMModel> bad;
  EXPECT_THROW(DeserializeEBM(truncated.data(), truncated.size(), &bad), std::runtime_error);
}

TEST(EBM, PureXorInteractionCorrelatedPurificationFisherAndEdgeCases) {
  // 1. Balanced XOR pure interaction (Codex H1)
  {
    const std::vector<float> x = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
    const std::vector<double> y = {0.0, 1.0, 1.0, 0.0};
    EBMConfig cfg;
    cfg.outer_bags = 1;
    cfg.validation_size = 0.0;
    cfg.learning_rate = 1.0;
    cfg.interaction_learning_rate = 1.0;
    cfg.l2_reg = 0.0;
    cfg.min_samples_leaf = 1;
    cfg.min_hessian_leaf = 0.0;
    cfg.max_interactions = 1;
    cfg.max_rounds = 10;
    cfg.max_interaction_rounds = 10;

    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y.data(), nullptr, 4, 2, cfg, &m);
    ASSERT_EQ(m->terms.size(), 3u);
    std::vector<double> preds(4);
    PredictEBM(*m, x.data(), 4, 2, true, false, 0, 1, preds.data());
    for (int i = 0; i < 4; ++i) {
      EXPECT_NEAR(preds[i], y[i], 1e-9);
    }
  }

  // 2. Explicit interaction involving monotone feature must be rejected (Claude M1 / Codex H2)
  {
    const std::vector<float> x = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
    const std::vector<double> y = {1.0, 1.0, 0.0, 0.0};
    EBMConfig cfg;
    cfg.monotone_constraints = {1, 0};
    cfg.explicit_interactions = {{0, 1}};
    std::unique_ptr<EBMModel> m;
    EXPECT_THROW(FitEBM(x.data(), y.data(), nullptr, 4, 2, cfg, &m), std::runtime_error);
  }

  // 3. Strongly correlated 2x2 purification W = [[1000, 1], [1, 1000]] (Codex H3)
  {
    const std::vector<float> x = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
    const std::vector<double> y = {0.0, 1.0, 1.0, 2.0};  // purely additive: x0 + x1
    const std::vector<double> w = {1000.0, 1.0, 1.0, 1000.0};
    EBMConfig cfg;
    cfg.outer_bags = 1;
    cfg.validation_size = 0.0;
    cfg.max_rounds = 0;
    cfg.max_interaction_rounds = 20;
    cfg.interaction_learning_rate = 0.5;
    cfg.l2_reg = 0.0;
    cfg.min_samples_leaf = 1;
    cfg.min_hessian_leaf = 0.0;
    cfg.explicit_interactions = {{0, 1}};
    cfg.purify = true;

    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y.data(), w.data(), 4, 2, cfg, &m);
    const auto& inter = m->terms[2];
    const int32_t bins_a = inter.bin_dims[0];
    const int32_t bb = inter.bin_dims[1];
    for (int32_t a = 0; a < bins_a; ++a) {
      double wf = 0.0, wsum = 0.0;
      for (int32_t b = 0; b < bb; ++b) {
        wf += inter.bin_weights[a * bb + b] * inter.scores[a * bb + b];
        wsum += inter.bin_weights[a * bb + b];
      }
      if (wsum > 0.0) {
        EXPECT_NEAR(wf / wsum, 0.0, 1e-11);
      }
    }
    for (int32_t b = 0; b < bb; ++b) {
      double wf = 0.0, wsum = 0.0;
      for (int32_t a = 0; a < bins_a; ++a) {
        wf += inter.bin_weights[a * bb + b] * inter.scores[a * bb + b];
        wsum += inter.bin_weights[a * bb + b];
      }
      if (wsum > 0.0) {
        EXPECT_NEAR(wf / wsum, 0.0, 1e-11);
      }
    }
  }

  // 4. Exact Fisher categorical ordering with l2_reg=20 (Codex M1)
  {
    std::vector<float> x;
    std::vector<double> y;
    const int counts[4] = {1, 520, 14, 70};
    const double vals[4] = {-3.0, 6.0, -1.0, 5.0};
    for (int c = 0; c < 4; ++c) {
      for (int k = 0; k < counts[c]; ++k) {
        x.push_back(static_cast<float>(c));
        y.push_back(vals[c]);
      }
    }
    EBMConfig cfg;
    cfg.outer_bags = 1;
    cfg.validation_size = 0.0;
    cfg.max_rounds = 1;
    cfg.max_leaves = 2;
    cfg.learning_rate = 1.0;
    cfg.l2_reg = 20.0;
    cfg.min_samples_leaf = 1;
    cfg.min_hessian_leaf = 0.0;
    cfg.max_interactions = 0;
    cfg.is_categorical = {1};

    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y.data(), nullptr, static_cast<int64_t>(y.size()), 1, cfg, &m);
    const auto& sc = m->terms[0].scores;
    // Optimal Fisher partition groups {0, 2} together and {1, 3} together
    EXPECT_NEAR(sc[0], sc[2], 1e-12);
    EXPECT_NEAR(sc[1], sc[3], 1e-12);
    EXPECT_LT(sc[0], sc[1]);
  }

  // 5. Extreme weight cancellation [1e16, 1e16, 1, 1] produces finite predictions (Codex H6)
  {
    const std::vector<float> x = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
    const std::vector<double> y = {0.0, 0.0, 1.0, 1.0};
    const std::vector<double> w = {1e16, 1e16, 1.0, 1.0};
    EBMConfig cfg;
    cfg.outer_bags = 1;
    cfg.validation_size = 0.0;
    cfg.max_rounds = 0;
    cfg.max_interaction_rounds = 1;
    cfg.interaction_learning_rate = 1.0;
    cfg.l2_reg = 0.0;
    cfg.min_samples_leaf = 1;
    cfg.min_hessian_leaf = 0.0;
    cfg.explicit_interactions = {{0, 1}};
    cfg.purify = false;

    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y.data(), w.data(), 4, 2, cfg, &m);
    std::vector<double> preds(4);
    PredictEBM(*m, x.data(), 4, 2, true, false, 0, 1, preds.data());
    for (int i = 0; i < 4; ++i) {
      EXPECT_TRUE(std::isfinite(preds[i]));
      EXPECT_NEAR(preds[i], y[i], 1e-9);
    }
  }

  // 6. Missing-only split allowed under monotone constraints (Codex M3)
  {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> x = {0.0f, 0.0f, nan_v, nan_v};
    const std::vector<double> y = {0.0, 0.0, 1.0, 1.0};
    EBMConfig cfg;
    cfg.outer_bags = 1;
    cfg.validation_size = 0.0;
    cfg.max_rounds = 5;
    cfg.learning_rate = 1.0;
    cfg.l2_reg = 0.0;
    cfg.min_samples_leaf = 1;
    cfg.min_hessian_leaf = 0.0;
    cfg.max_interactions = 0;
    cfg.monotone_constraints = {1};

    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y.data(), nullptr, 4, 1, cfg, &m);
    std::vector<double> preds(4);
    PredictEBM(*m, x.data(), 4, 1, true, false, 0, 1, preds.data());
    EXPECT_NEAR(preds[0], 0.0, 1e-9);
    EXPECT_NEAR(preds[2], 1.0, 1e-9);
  }

  // 7. Tied-maximum quantile binning X=[0,1,2,2,2], max_bins=3 (Codex M4)
  {
    const std::vector<float> x = {0.0f, 1.0f, 2.0f, 2.0f, 2.0f};
    const std::vector<double> y = {0.0, 0.0, 1.0, 1.0, 1.0};
    EBMConfig cfg;
    cfg.outer_bags = 1;
    cfg.validation_size = 0.0;
    cfg.max_bins = 3;
    cfg.max_rounds = 5;
    cfg.learning_rate = 1.0;
    cfg.l2_reg = 0.0;
    cfg.min_samples_leaf = 1;
    cfg.min_hessian_leaf = 0.0;
    cfg.max_interactions = 0;

    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y.data(), nullptr, 5, 1, cfg, &m);
    std::vector<double> preds(5);
    PredictEBM(*m, x.data(), 5, 1, true, false, 0, 1, preds.data());
    EXPECT_NEAR(preds[0], 0.0, 1e-9);
    EXPECT_NEAR(preds[4], 1.0, 1e-9);
  }

  // 8. Zero-weight row cannot poison validation early stopping (Codex M5)
  {
    const std::vector<float> x = {0.0f, 0.0f, 0.5f, 1.0f, 1.0f};
    const std::vector<double> y = {0.0, 0.0, 0.0, 1.0, 1.0};
    const std::vector<double> w = {1.0, 1.0, 0.0, 1.0, 1.0};
    EBMConfig cfg;
    cfg.outer_bags = 1;
    cfg.validation_size = 0.2;
    cfg.max_rounds = 20;
    cfg.early_stopping_rounds = 10;
    cfg.learning_rate = 0.5;
    cfg.l2_reg = 0.0;
    cfg.min_samples_leaf = 1;
    cfg.min_hessian_leaf = 0.0;
    cfg.max_interactions = 0;
    cfg.seed = 42;

    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y.data(), w.data(), 5, 1, cfg, &m);
    std::vector<double> preds(5);
    PredictEBM(*m, x.data(), 5, 1, true, false, 0, 1, preds.data());
    EXPECT_LT(preds[0], 0.2);
    EXPECT_GT(preds[4], 0.8);
  }

  // 9. Non-finite model rejected on DeserializeEBM (Codex M8)
  {
    const std::vector<float> x = {0.0f, 1.0f, 2.0f, 3.0f};
    const std::vector<double> y = {0.0, 1.0, 2.0, 3.0};
    EBMConfig cfg;
    cfg.outer_bags = 1;
    cfg.validation_size = 0.0;
    cfg.max_rounds = 2;
    cfg.max_interactions = 0;
    cfg.min_samples_leaf = 1;
    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y.data(), nullptr, 4, 1, cfg, &m);
    m->intercept[0] = std::numeric_limits<double>::quiet_NaN();
    std::string blob;
    EXPECT_THROW(SerializeEBM(*m, &blob), std::runtime_error);
  }
}

TEST(EBMCore, RegressionTargetScaleInvarianceAndConstantTargets) {
  const int64_t nrow = 600;
  const int32_t ncol = 4;
  std::vector<float> x(static_cast<size_t>(nrow * ncol));
  std::vector<double> y_base(static_cast<size_t>(nrow));
  uint64_t st = 1494ULL;
  auto next_u = [&]() -> double {
    st ^= st >> 12;
    st ^= st << 25;
    st ^= st >> 27;
    return static_cast<double>((st * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0) - 0.5;
  };
  for (int64_t i = 0; i < nrow; ++i) {
    for (int32_t j = 0; j < ncol; ++j) {
      x[static_cast<size_t>(i * ncol + j)] = static_cast<float>(next_u() * 4.0);
    }
    const double x0 = x[static_cast<size_t>(i * ncol + 0)];
    const double x1 = x[static_cast<size_t>(i * ncol + 1)];
    const double x2 = x[static_cast<size_t>(i * ncol + 2)];
    y_base[static_cast<size_t>(i)] = x0 + x1 * x2 + 0.2 * next_u();
  }

  auto fit_scaled = [&](double scale, int32_t es_rounds, std::vector<double>* out_preds, int32_t* out_inter) {
    std::vector<double> y_s(static_cast<size_t>(nrow));
    for (int64_t i = 0; i < nrow; ++i) {
      y_s[static_cast<size_t>(i)] = y_base[static_cast<size_t>(i)] * scale;
    }
    EBMConfig cfg;
    cfg.outer_bags = 2;
    cfg.max_rounds = 200;
    cfg.max_interaction_rounds = 100;
    cfg.early_stopping_rounds = es_rounds;
    cfg.max_interactions = 2;
    cfg.seed = 1494;
    cfg.num_threads = 2;
    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y_s.data(), nullptr, nrow, ncol, cfg, &m);
    out_preds->assign(static_cast<size_t>(nrow), 0.0);
    PredictEBM(*m, x.data(), nrow, ncol, true, false, 0, 2, out_preds->data());
    for (double& v : *out_preds) v /= scale;
    int32_t n_inter = 0;
    for (const auto& t : m->terms) {
      if (t.features.size() == 2) ++n_inter;
    }
    *out_inter = n_inter;
  };

  std::vector<double> ref_preds;
  int32_t ref_inter = 0;
  fit_scaled(1.0, 25, &ref_preds, &ref_inter);
  EXPECT_EQ(ref_inter, 2);

  for (double scale : {1e8, 1e-4, 1e-6, 1e-8, 1e-12, 1e-24}) {
    std::vector<double> preds;
    int32_t n_inter = 0;
    fit_scaled(scale, 25, &preds, &n_inter);
    EXPECT_EQ(n_inter, ref_inter) << "scale=" << scale;
    double max_diff = 0.0;
    for (int64_t i = 0; i < nrow; ++i) {
      max_diff = std::max(max_diff, std::fabs(preds[static_cast<size_t>(i)] - ref_preds[static_cast<size_t>(i)]));
    }
    EXPECT_LT(max_diff, 1e-10) << "scale=" << scale;
  }

  // Constant targets across scales must produce a constant model with zero interactions.
  for (double c : {0.0, 1e-12, 1.0, 1e6 + 0.1, 1e8}) {
    std::vector<double> y_c(static_cast<size_t>(nrow), c);
    EBMConfig cfg;
    cfg.outer_bags = 2;
    cfg.max_rounds = 100;
    cfg.early_stopping_rounds = 20;
    cfg.max_interactions = 2;
    cfg.l2_reg = 0.0;
    cfg.seed = 1494;
    cfg.num_threads = 2;
    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y_c.data(), nullptr, nrow, ncol, cfg, &m);
    std::vector<double> preds(static_cast<size_t>(nrow), 0.0);
    PredictEBM(*m, x.data(), nrow, ncol, true, false, 0, 2, preds.data());
    for (const auto& t : m->terms) {
      EXPECT_EQ(t.features.size(), 1u) << "const=" << c;
    }
    for (int64_t i = 0; i < nrow; ++i) {
      EXPECT_NEAR(preds[static_cast<size_t>(i)], preds[0], 1e-12 * std::max(1.0, std::fabs(c))) << "const=" << c;
    }
  }

  // Perfectly additive y = x0 + x1 on a binary grid must select 0 spurious interactions at any scale.
  {
    const std::vector<float> x_add = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f,
        1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const std::vector<double> y_add = {0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0};
    for (double scale : {1.0, 1e-6, 1e-24}) {
      std::vector<double> ys = y_add;
      for (double& v : ys) v *= scale;
      EBMConfig cfg;
      cfg.num_threads = 1;
      cfg.outer_bags = 1;
      cfg.validation_size = 0.0;
      cfg.learning_rate = 1.0;
      cfg.interaction_learning_rate = 1.0;
      cfg.l2_reg = 0.0;
      cfg.max_rounds = 1;
      cfg.max_interaction_rounds = 1;
      std::unique_ptr<EBMModel> m;
      FitEBM(x_add.data(), ys.data(), nullptr, 8, 2, cfg, &m);
      EXPECT_EQ(m->terms.size(), 2u) << "spurious interaction at scale=" << scale;
    }
  }
}

}  // namespace
}  // namespace Falcata
