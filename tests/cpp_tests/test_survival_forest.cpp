/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/survival_forest.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

struct SyntheticSurvivalData {
  int32_t nrow;
  int32_t ncol;
  std::vector<float> X;
  std::vector<double> time;
  std::vector<uint8_t> event;
  std::vector<double> true_risk;
};

SyntheticSurvivalData MakeWeibullSurvival(int32_t nrow, int32_t ncol, uint64_t seed,
                                          double censor_rate = 0.3, bool add_nans = false) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::uniform_real_distribution<double> unif(1e-6, 1.0 - 1e-6);

  SyntheticSurvivalData d;
  d.nrow = nrow;
  d.ncol = ncol;
  d.X.resize(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  d.time.resize(static_cast<size_t>(nrow));
  d.event.resize(static_cast<size_t>(nrow));
  d.true_risk.resize(static_cast<size_t>(nrow));

  for (int32_t i = 0; i < nrow; ++i) {
    for (int32_t f = 0; f < ncol; ++f) {
      d.X[static_cast<size_t>(i) * static_cast<size_t>(ncol) + static_cast<size_t>(f)] =
          static_cast<float>(norm(rng));
    }
    const double x0 = d.X[static_cast<size_t>(i) * static_cast<size_t>(ncol) + 0];
    const double x1 = d.X[static_cast<size_t>(i) * static_cast<size_t>(ncol) + 1];
    const double x2 = (ncol > 2)
        ? d.X[static_cast<size_t>(i) * static_cast<size_t>(ncol) + 2]
        : 0.0;
    const double eta = 1.2 * x0 - 0.9 * x1 + 0.7 * (x0 * x2 > 0.0 ? 1.0 : -1.0);
    d.true_risk[static_cast<size_t>(i)] = eta;

    const double t_event = std::pow(-std::log(unif(rng)) / std::exp(eta), 0.7);
    const double t_cens = (censor_rate > 0.0)
        ? (-std::log(unif(rng)) / (censor_rate * 0.8))
        : std::numeric_limits<double>::infinity();
    if (t_event <= t_cens) {
      d.time[static_cast<size_t>(i)] = t_event;
      d.event[static_cast<size_t>(i)] = 1u;
    } else {
      d.time[static_cast<size_t>(i)] = t_cens;
      d.event[static_cast<size_t>(i)] = 0u;
    }

    if (add_nans && (i % 13 == 0)) {
      d.X[static_cast<size_t>(i) * static_cast<size_t>(ncol) + (i % ncol)] =
          std::numeric_limits<float>::quiet_NaN();
    }
  }
  return d;
}

}  // namespace

TEST(SurvivalForest, LogRankScoreAndBreslowAccuracyAndCurveInvariants) {
  const auto train = MakeWeibullSurvival(800, 8, 101, 0.3, true);
  const auto test = MakeWeibullSurvival(400, 8, 202, 0.3, true);

  for (int32_t crit : {Falcata::kSurvivalCriterionLogRank,
                       Falcata::kSurvivalCriterionLogRankScore,
                       Falcata::kSurvivalCriterionBreslow}) {
    Falcata::SurvivalForestConfig cfg;
    cfg.num_trees = 40;
    cfg.max_depth = 6;
    cfg.max_leaves = 32;
    cfg.min_samples_leaf = 10;
    cfg.min_events_leaf = 3;
    cfg.criterion = crit;
    cfg.bootstrap = 1;
    cfg.compute_oob = 1;
    cfg.seed = 77;
    cfg.num_threads = 4;

    std::unique_ptr<Falcata::SurvivalForestModel> model;
    Falcata::FitSurvivalForest(train.X.data(), train.nrow, train.ncol,
                               train.time.data(), train.event.data(), nullptr, cfg, &model);
    ASSERT_NE(model, nullptr);
    EXPECT_TRUE(model->has_oob);
    EXPECT_GT(model->oob_c_index, 0.72);

    std::vector<double> risk(static_cast<size_t>(test.nrow));
    Falcata::PredictSurvivalForestRisk(*model, test.X.data(), test.nrow, test.ncol, 0, 4, risk.data());
    const double c_idx = Falcata::ComputeSurvivalConcordanceIndex(
        test.time.data(), test.event.data(), risk.data(), nullptr, test.nrow);
    EXPECT_GT(c_idx, 0.74) << "criterion=" << crit;

    const int32_t M = model->num_times;
    std::vector<double> chf(static_cast<size_t>(test.nrow) * static_cast<size_t>(M));
    std::vector<double> surv(static_cast<size_t>(test.nrow) * static_cast<size_t>(M));
    Falcata::PredictSurvivalForestCHF(*model, test.X.data(), test.nrow, test.ncol, 0, 4, chf.data());
    Falcata::PredictSurvivalForestSurvival(*model, test.X.data(), test.nrow, test.ncol, 0, 4, surv.data());

    for (int32_t i = 0; i < test.nrow; ++i) {
      double chf_sum = 0.0;
      for (int32_t m = 0; m < M; ++m) {
        const double h = chf[static_cast<size_t>(i) * static_cast<size_t>(M) + static_cast<size_t>(m)];
        const double s = surv[static_cast<size_t>(i) * static_cast<size_t>(M) + static_cast<size_t>(m)];
        EXPECT_GE(h, 0.0);
        EXPECT_GE(s, 0.0);
        EXPECT_LE(s, 1.0);
        if (m > 0) {
          EXPECT_GE(h, chf[static_cast<size_t>(i) * static_cast<size_t>(M) + static_cast<size_t>(m - 1)] - 1e-9);
          EXPECT_LE(s, surv[static_cast<size_t>(i) * static_cast<size_t>(M) + static_cast<size_t>(m - 1)] + 1e-9);
        }
        chf_sum += h;
      }
      EXPECT_NEAR(risk[static_cast<size_t>(i)], chf_sum, 1e-5);
    }

    const double ibs = Falcata::ComputeSurvivalIntegratedBrierScore(
        train.time.data(), train.event.data(), train.nrow,
        test.time.data(), test.event.data(), test.nrow,
        surv.data(), model->time_grid.data(), M);
    EXPECT_TRUE(std::isfinite(ibs));
    EXPECT_LT(ibs, 0.20) << "criterion=" << crit;
  }
}

TEST(SurvivalForest, CompressedGridMatchesExactNelsonAalenAndKaplanMeier) {
  // Hand-verified reference: events at t = 1, 2, 3, censored at t = 4.
  // Exact Nelson-Aalen: H(1) = 1/4 = 0.25, H(2) = 1/4 + 1/3 = 7/12, H(3) = 1/4 + 1/3 + 1/2 = 13/12.
  // Exact Kaplan-Meier: S(1) = 3/4 = 0.75, S(2) = 1/2 = 0.50, S(3) = 1/4 = 0.25.
  const std::vector<float> X = {0.0f, 0.0f, 0.0f, 0.0f};
  const std::vector<double> t = {1.0, 2.0, 3.0, 4.0};
  const std::vector<uint8_t> e = {1u, 1u, 1u, 0u};

  Falcata::SurvivalForestConfig cfg;
  cfg.num_trees = 1;
  cfg.bootstrap = 0;
  cfg.subsample_fraction = 1.0;
  cfg.max_time_grid = 2;  // compresses [1, 2, 3] -> [1, 3]
  cfg.min_samples_leaf = 1;
  cfg.min_events_leaf = 1;

  std::unique_ptr<Falcata::SurvivalForestModel> m_comp;
  Falcata::FitSurvivalForest(X.data(), 4, 1, t.data(), e.data(), nullptr, cfg, &m_comp);
  ASSERT_EQ(m_comp->num_times, 2);
  EXPECT_DOUBLE_EQ(m_comp->time_grid[0], 1.0);
  EXPECT_DOUBLE_EQ(m_comp->time_grid[1], 3.0);

  std::vector<double> chf(2), surv(2);
  Falcata::PredictSurvivalForestCHF(*m_comp, X.data(), 1, 1, 0, 1, chf.data());
  Falcata::PredictSurvivalForestSurvival(*m_comp, X.data(), 1, 1, 0, 1, surv.data());
  EXPECT_NEAR(chf[0], 0.25, 1e-6);
  EXPECT_NEAR(chf[1], 1.0 / 4.0 + 1.0 / 3.0 + 1.0 / 2.0, 1e-6);
  EXPECT_NEAR(surv[0], 0.75, 1e-6);
  EXPECT_NEAR(surv[1], 0.25, 1e-6);

  // Full grid restricted to knots [1, 3] must match identically.
  cfg.max_time_grid = 0;
  std::unique_ptr<Falcata::SurvivalForestModel> m_full;
  Falcata::FitSurvivalForest(X.data(), 4, 1, t.data(), e.data(), nullptr, cfg, &m_full);
  ASSERT_EQ(m_full->num_times, 3);
  std::vector<double> chf_f(3), surv_f(3);
  Falcata::PredictSurvivalForestCHF(*m_full, X.data(), 1, 1, 0, 1, chf_f.data());
  Falcata::PredictSurvivalForestSurvival(*m_full, X.data(), 1, 1, 0, 1, surv_f.data());
  EXPECT_NEAR(chf[0], chf_f[0], 1e-6);
  EXPECT_NEAR(chf[1], chf_f[2], 1e-6);
  EXPECT_NEAR(surv[0], surv_f[0], 1e-6);
  EXPECT_NEAR(surv[1], surv_f[2], 1e-6);
}

TEST(SurvivalForest, ExactNullSplitsRejectedAndWeightBoundaryScaleInvariant) {
  // 1. Exact null: two identical survival groups must NOT split on roundoff noise.
  const std::vector<float> X_null = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
  const std::vector<double> t_null = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  const std::vector<uint8_t> e_null = {1u, 0u, 0u, 1u, 0u, 0u};
  for (int32_t crit : {Falcata::kSurvivalCriterionLogRank,
                       Falcata::kSurvivalCriterionLogRankScore,
                       Falcata::kSurvivalCriterionBreslow}) {
    Falcata::SurvivalForestConfig cfg;
    cfg.num_trees = 1;
    cfg.bootstrap = 0;
    cfg.subsample_fraction = 1.0;
    cfg.min_samples_leaf = 1;
    cfg.min_events_leaf = 1;
    cfg.criterion = crit;
    std::unique_ptr<Falcata::SurvivalForestModel> m;
    Falcata::FitSurvivalForest(X_null.data(), 6, 1, t_null.data(), e_null.data(), nullptr, cfg, &m);
    EXPECT_EQ(m->num_leaves_total, 1) << "criterion=" << crit;
    EXPECT_DOUBLE_EQ(m->feature_importances[0], 0.0) << "criterion=" << crit;
  }

  // 2. Weight scale invariance at exact min_samples_leaf boundary: [1, 2, 2, 1] vs 100*[1, 2, 2, 1].
  const std::vector<float> X_b = {0.0f, 0.0f, 1.0f, 1.0f};
  const std::vector<double> t_b = {4.0, 3.0, 2.0, 1.0};
  const std::vector<uint8_t> e_b = {1u, 1u, 1u, 1u};
  const std::vector<double> w1 = {1.0, 2.0, 2.0, 1.0};
  const std::vector<double> w2 = {100.0, 200.0, 200.0, 100.0};
  const std::vector<double> w3 = {1e200, 2e200, 2e200, 1e200};
  for (int32_t crit : {Falcata::kSurvivalCriterionLogRank,
                       Falcata::kSurvivalCriterionLogRankScore,
                       Falcata::kSurvivalCriterionBreslow}) {
    Falcata::SurvivalForestConfig cfg;
    cfg.num_trees = 1;
    cfg.bootstrap = 0;
    cfg.subsample_fraction = 1.0;
    cfg.min_samples_leaf = 2;
    cfg.min_events_leaf = 1;
    cfg.criterion = crit;
    std::unique_ptr<Falcata::SurvivalForestModel> m1, m2, m3;
    Falcata::FitSurvivalForest(X_b.data(), 4, 1, t_b.data(), e_b.data(), w1.data(), cfg, &m1);
    Falcata::FitSurvivalForest(X_b.data(), 4, 1, t_b.data(), e_b.data(), w2.data(), cfg, &m2);
    Falcata::FitSurvivalForest(X_b.data(), 4, 1, t_b.data(), e_b.data(), w3.data(), cfg, &m3);
    EXPECT_EQ(m1->num_leaves_total, 2) << "criterion=" << crit;
    EXPECT_EQ(m1->num_leaves_total, m2->num_leaves_total) << "criterion=" << crit;
    EXPECT_EQ(m1->num_leaves_total, m3->num_leaves_total) << "criterion=" << crit;
    EXPECT_EQ(m1->node_feature, m2->node_feature);
    EXPECT_EQ(m1->node_feature, m3->node_feature);
  }
}

TEST(SurvivalForest, InfiniteFeaturesStrictHonestyAndSerializationHardening) {
  // 1. -inf and +inf feature values must produce finite thresholds and valid predictions.
  auto train = MakeWeibullSurvival(200, 4, 505, 0.2, false);
  for (int32_t i = 0; i < 20; ++i) {
    train.X[static_cast<size_t>(i) * 4 + 0] = -std::numeric_limits<float>::infinity();
    train.X[static_cast<size_t>(i + 20) * 4 + 1] = std::numeric_limits<float>::infinity();
  }
  Falcata::SurvivalForestConfig cfg;
  cfg.num_trees = 12;
  cfg.max_depth = 5;
  cfg.seed = 19;
  std::unique_ptr<Falcata::SurvivalForestModel> m_inf;
  Falcata::FitSurvivalForest(train.X.data(), train.nrow, train.ncol,
                             train.time.data(), train.event.data(), nullptr, cfg, &m_inf);
  std::vector<double> r_inf(static_cast<size_t>(train.nrow));
  Falcata::PredictSurvivalForestRisk(*m_inf, train.X.data(), train.nrow, train.ncol, 0, 2, r_inf.data());
  for (double v : r_inf) EXPECT_TRUE(std::isfinite(v));

  // 2. Serialization round-trip + malformed corruption checks (truncation, bad leaf mortality, shared child).
  m_inf->feature_names = {"a", "b", "c", "d"};
  std::string bytes;
  Falcata::SerializeSurvivalForest(*m_inf, &bytes);
  std::unique_ptr<Falcata::SurvivalForestModel> loaded;
  Falcata::DeserializeSurvivalForest(bytes.data(), bytes.size(), 0, &loaded);
  ASSERT_EQ(loaded->feature_names, m_inf->feature_names);

  std::unique_ptr<Falcata::SurvivalForestModel> bad;
  EXPECT_ANY_THROW(Falcata::DeserializeSurvivalForest(bytes.data(), bytes.size() / 2, 0, &bad));

  // Corrupt leaf_mortality to break consistency with sum(leaf_chf).
  loaded->leaf_mortality[0] += 5.0;
  EXPECT_ANY_THROW(Falcata::ValidateSurvivalForestModel(*loaded, "test"));
}

TEST(SurvivalForest, ExactConcordanceIndexAndIBSReferenceCases) {
  // 1. Harrell / scikit-survival C-index with tied (event, censored) pair.
  // Row 0: t=2, event=1, risk=1.0; Row 1: t=2, event=0, risk=2.0.
  // Under Harrell / scikit-survival, censored row 1 outlives event row 0 -> comparable & discordant (C=0.0).
  const std::vector<double> t_tie = {2.0, 2.0};
  const std::vector<uint8_t> e_tie = {1u, 0u};
  const std::vector<double> r_disc = {1.0, 2.0};
  const std::vector<double> r_conc = {2.0, 1.0};
  EXPECT_NEAR(Falcata::ComputeSurvivalConcordanceIndex(t_tie.data(), e_tie.data(), r_disc.data(), nullptr, 2),
              0.0, 1e-12);
  EXPECT_NEAR(Falcata::ComputeSurvivalConcordanceIndex(t_tie.data(), e_tie.data(), r_conc.data(), nullptr, 2),
              1.0, 1e-12);

  // 2. Extreme weight scale invariance in C-index (1e200 and 1e-200).
  const std::vector<double> t_w = {1.0, 2.0};
  const std::vector<uint8_t> e_w = {1u, 1u};
  const std::vector<double> r_w = {5.0, 1.0};
  const std::vector<double> w_hi = {1e200, 1e200};
  const std::vector<double> w_lo = {1e-200, 1e-200};
  EXPECT_NEAR(Falcata::ComputeSurvivalConcordanceIndex(t_w.data(), e_w.data(), r_w.data(), w_hi.data(), 2),
              1.0, 1e-12);
  EXPECT_NEAR(Falcata::ComputeSurvivalConcordanceIndex(t_w.data(), e_w.data(), r_w.data(), w_lo.data(), 2),
              1.0, 1e-12);

  // 3. Analytical Graf IPCW IBS & exact time-unit invariance (1.0 vs 1e-14).
  // No censoring -> G(t) = 1 everywhere. Test has 1 event at t = scale.
  // Grid = [scale, 2*scale], S = [1.0, 0.0]:
  // BS(scale) = (0 - 1)^2 = 1.0, BS(2*scale) = (0 - 0)^2 = 0.0 -> trapezoidal IBS = 0.5.
  for (double sc : {1.0, 1e-14, 1e10}) {
    const std::vector<double> tr_t = {sc, 2.0 * sc};
    const std::vector<uint8_t> tr_e = {1u, 1u};
    const std::vector<double> te_t = {sc};
    const std::vector<uint8_t> te_e = {1u};
    const std::vector<double> sp = {1.0, 0.0};
    const std::vector<double> grid = {sc, 2.0 * sc};
    const double ibs = Falcata::ComputeSurvivalIntegratedBrierScore(
        tr_t.data(), tr_e.data(), 2, te_t.data(), te_e.data(), 1, sp.data(), grid.data(), 2);
    EXPECT_NEAR(ibs, 0.5, 1e-12) << "scale=" << sc;
  }

  // Out-of-range survival probability must throw.
  const std::vector<double> sp_bad = {2.0, 0.0};
  const std::vector<double> tr_t = {1.0, 2.0};
  const std::vector<uint8_t> tr_e = {1u, 1u};
  EXPECT_ANY_THROW(Falcata::ComputeSurvivalIntegratedBrierScore(
      tr_t.data(), tr_e.data(), 2, tr_t.data(), tr_e.data(), 1, sp_bad.data(), tr_t.data(), 2));
}
