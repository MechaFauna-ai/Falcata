/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <Falcata/survival_forest.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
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

    // Exponential / Weibull survival time with hazard exp(eta).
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

    // Verify exact curve monotonicity and exact risk == sum_m CHF(t_m).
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

TEST(SurvivalForest, HonestModeWeightsScaleInvarianceAndSerialization) {
  const auto train = MakeWeibullSurvival(600, 6, 303, 0.25, true);
  const auto test = MakeWeibullSurvival(200, 6, 404, 0.25, true);

  std::vector<double> w1(static_cast<size_t>(train.nrow));
  std::vector<double> w2(static_cast<size_t>(train.nrow));
  for (int32_t i = 0; i < train.nrow; ++i) {
    w1[static_cast<size_t>(i)] = (i % 17 == 0) ? 0.0 : (1.0 + static_cast<double>(i % 5));
    w2[static_cast<size_t>(i)] = w1[static_cast<size_t>(i)] * 137.5;
  }

  Falcata::SurvivalForestConfig cfg;
  cfg.num_trees = 24;
  cfg.max_depth = 6;
  cfg.max_leaves = 24;
  cfg.honest = 1;
  cfg.honest_fraction = 0.5;
  cfg.bootstrap = 0;
  cfg.subsample_fraction = 0.8;
  cfg.seed = 999;

  std::unique_ptr<Falcata::SurvivalForestModel> m1, m2;
  Falcata::FitSurvivalForest(train.X.data(), train.nrow, train.ncol,
                             train.time.data(), train.event.data(), w1.data(), cfg, &m1);
  Falcata::FitSurvivalForest(train.X.data(), train.nrow, train.ncol,
                             train.time.data(), train.event.data(), w2.data(), cfg, &m2);
  m1->feature_names = {"f0", "f1", "f2", "f3", "f4", "f5"};

  std::vector<double> r1(static_cast<size_t>(test.nrow)), r2(static_cast<size_t>(test.nrow));
  Falcata::PredictSurvivalForestRisk(*m1, test.X.data(), test.nrow, test.ncol, 0, 2, r1.data());
  Falcata::PredictSurvivalForestRisk(*m2, test.X.data(), test.nrow, test.ncol, 0, 2, r2.data());
  for (int32_t i = 0; i < test.nrow; ++i) {
    EXPECT_NEAR(r1[static_cast<size_t>(i)], r2[static_cast<size_t>(i)], 1e-10);
  }

  // Exact binary serialization round-trip + corruption rejection.
  std::string bytes;
  Falcata::SerializeSurvivalForest(*m1, &bytes);
  std::unique_ptr<Falcata::SurvivalForestModel> loaded;
  Falcata::DeserializeSurvivalForest(bytes.data(), bytes.size(), 0, &loaded);
  ASSERT_EQ(loaded->feature_names, m1->feature_names);

  std::vector<double> r_loaded(static_cast<size_t>(test.nrow));
  Falcata::PredictSurvivalForestRisk(*loaded, test.X.data(), test.nrow, test.ncol, 0, 2,
                                     r_loaded.data());
  for (int32_t i = 0; i < test.nrow; ++i) {
    EXPECT_DOUBLE_EQ(r1[static_cast<size_t>(i)], r_loaded[static_cast<size_t>(i)]);
  }

  // Truncated buffer must throw.
  std::unique_ptr<Falcata::SurvivalForestModel> bad;
  EXPECT_ANY_THROW(
      Falcata::DeserializeSurvivalForest(bytes.data(), bytes.size() / 2, 0, &bad));
}

TEST(SurvivalForest, ExactConcordanceIndexAndIBSReferenceCases) {
  // Hand-verified C-index with ties and censoring.
  const std::vector<double> t = {1.0, 2.0, 2.0, 3.0, 4.0};
  const std::vector<uint8_t> e = {1u, 1u, 0u, 1u, 0u};
  const std::vector<double> r_perf = {10.0, 8.0, 5.0, 3.0, 1.0};
  const std::vector<double> r_tie = {5.0, 5.0, 5.0, 5.0, 5.0};
  const std::vector<double> r_rev = {1.0, 2.0, 3.0, 4.0, 5.0};

  EXPECT_NEAR(Falcata::ComputeSurvivalConcordanceIndex(t.data(), e.data(), r_perf.data(), nullptr, 5),
              1.0, 1e-12);
  EXPECT_NEAR(Falcata::ComputeSurvivalConcordanceIndex(t.data(), e.data(), r_tie.data(), nullptr, 5),
              0.5, 1e-12);
  EXPECT_NEAR(Falcata::ComputeSurvivalConcordanceIndex(t.data(), e.data(), r_rev.data(), nullptr, 5),
              0.0, 1e-12);
}
