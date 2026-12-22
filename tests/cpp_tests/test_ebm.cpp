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

}  // namespace
}  // namespace Falcata
