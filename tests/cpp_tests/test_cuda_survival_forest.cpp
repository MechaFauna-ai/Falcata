/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/survival_forest.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

namespace {

void MakeData(int32_t nrow, int32_t ncol, uint64_t seed, bool add_nans,
              std::vector<float>* X, std::vector<double>* time, std::vector<uint8_t>* event) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::uniform_real_distribution<double> unif(1e-6, 1.0 - 1e-6);
  X->resize(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  time->resize(static_cast<size_t>(nrow));
  event->resize(static_cast<size_t>(nrow));
  for (int32_t i = 0; i < nrow; ++i) {
    for (int32_t f = 0; f < ncol; ++f) {
      (*X)[static_cast<size_t>(i) * static_cast<size_t>(ncol) + static_cast<size_t>(f)] =
          static_cast<float>(norm(rng));
    }
    const double eta = 1.1 * (*X)[static_cast<size_t>(i) * static_cast<size_t>(ncol) + 0] -
                       0.8 * (*X)[static_cast<size_t>(i) * static_cast<size_t>(ncol) + 1];
    const double te = -std::log(unif(rng)) / std::exp(eta);
    const double tc = -std::log(unif(rng)) / 0.35;
    if (te <= tc) {
      (*time)[static_cast<size_t>(i)] = te;
      (*event)[static_cast<size_t>(i)] = 1u;
    } else {
      (*time)[static_cast<size_t>(i)] = tc;
      (*event)[static_cast<size_t>(i)] = 0u;
    }
    if (add_nans && (i % 11 == 0)) {
      (*X)[static_cast<size_t>(i) * static_cast<size_t>(ncol) + (i % ncol)] =
          std::numeric_limits<float>::quiet_NaN();
    }
  }
}

}  // namespace

TEST(CUDASurvivalForest, ExactCpuCudaParityAllCriteriaHonestAndWeighted) {
  std::vector<float> X_tr, X_te;
  std::vector<double> t_tr, t_te;
  std::vector<uint8_t> e_tr, e_te;
  MakeData(600, 10, 111, true, &X_tr, &t_tr, &e_tr);
  MakeData(200, 10, 222, true, &X_te, &t_te, &e_te);

  std::vector<double> weights(static_cast<size_t>(600));
  for (int32_t i = 0; i < 600; ++i) {
    weights[static_cast<size_t>(i)] = (i % 23 == 0) ? 0.0 : (0.5 + static_cast<double>(i % 4));
  }

  struct Case {
    int32_t crit;
    int32_t bootstrap;
    int32_t honest;
    bool weighted;
  };
  const std::vector<Case> cases = {
      {Falcata::kSurvivalCriterionLogRank, 1, 0, false},
      {Falcata::kSurvivalCriterionLogRankScore, 1, 0, false},
      {Falcata::kSurvivalCriterionBreslow, 0, 1, false},
      {Falcata::kSurvivalCriterionLogRank, 1, 1, true},
      {Falcata::kSurvivalCriterionLogRankScore, 0, 1, true},
  };

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& cs = cases[ci];
    Falcata::SurvivalForestConfig cfg;
    cfg.num_trees = 16;
    cfg.max_depth = 6;
    cfg.max_leaves = 20;
    cfg.max_time_grid = 64;
    cfg.min_samples_leaf = 8;
    cfg.min_events_leaf = 2;
    cfg.criterion = cs.crit;
    cfg.bootstrap = cs.bootstrap;
    cfg.subsample_fraction = 0.75;
    cfg.honest = cs.honest;
    cfg.honest_fraction = 0.5;
    cfg.compute_oob = 1;
    cfg.seed = 42 + ci;
    cfg.num_threads = 4;

    const double* sw = cs.weighted ? weights.data() : nullptr;

    cfg.use_cuda = 0;
    std::unique_ptr<Falcata::SurvivalForestModel> cpu_m;
    Falcata::FitSurvivalForest(X_tr.data(), 600, 10, t_tr.data(), e_tr.data(), sw, cfg, &cpu_m);

    cfg.use_cuda = 1;
    std::unique_ptr<Falcata::SurvivalForestModel> gpu_m;
    Falcata::FitSurvivalForest(X_tr.data(), 600, 10, t_tr.data(), e_tr.data(), sw, cfg, &gpu_m);

    ASSERT_EQ(cpu_m->num_times, gpu_m->num_times);
    ASSERT_EQ(cpu_m->node_feature.size(), gpu_m->node_feature.size()) << "case=" << ci;
    EXPECT_EQ(cpu_m->node_feature, gpu_m->node_feature) << "case=" << ci;
    EXPECT_EQ(cpu_m->node_threshold, gpu_m->node_threshold) << "case=" << ci;
    EXPECT_EQ(cpu_m->node_default_left, gpu_m->node_default_left) << "case=" << ci;

    const int32_t M = cpu_m->num_times;
    std::vector<double> r_cpu(200), r_gpu(200);
    std::vector<double> chf_cpu(static_cast<size_t>(200) * static_cast<size_t>(M));
    std::vector<double> chf_gpu(static_cast<size_t>(200) * static_cast<size_t>(M));
    std::vector<double> surv_cpu(static_cast<size_t>(200) * static_cast<size_t>(M));
    std::vector<double> surv_gpu(static_cast<size_t>(200) * static_cast<size_t>(M));

    Falcata::PredictSurvivalForestRisk(*cpu_m, X_te.data(), 200, 10, 0, 4, r_cpu.data());
    Falcata::PredictSurvivalForestRisk(*gpu_m, X_te.data(), 200, 10, 1, 4, r_gpu.data());
    Falcata::PredictSurvivalForestCHF(*cpu_m, X_te.data(), 200, 10, 0, 4, chf_cpu.data());
    Falcata::PredictSurvivalForestCHF(*gpu_m, X_te.data(), 200, 10, 1, 4, chf_gpu.data());
    Falcata::PredictSurvivalForestSurvival(*cpu_m, X_te.data(), 200, 10, 0, 4, surv_cpu.data());
    Falcata::PredictSurvivalForestSurvival(*gpu_m, X_te.data(), 200, 10, 1, 4, surv_gpu.data());

    for (int32_t i = 0; i < 200; ++i) {
      EXPECT_NEAR(r_cpu[static_cast<size_t>(i)], r_gpu[static_cast<size_t>(i)], 1e-10) << "case=" << ci;
    }
    for (size_t k = 0; k < chf_cpu.size(); ++k) {
      EXPECT_NEAR(chf_cpu[k], chf_gpu[k], 1e-10) << "case=" << ci;
      EXPECT_NEAR(surv_cpu[k], surv_gpu[k], 1e-10) << "case=" << ci;
    }
    EXPECT_NEAR(cpu_m->oob_c_index, gpu_m->oob_c_index, 1e-10) << "case=" << ci;
  }
}

TEST(CUDASurvivalForest, BoundaryWeightsCompressedGridAndNullSplitsParity) {
  // Verify CUDA matches CPU identically on boundary weights [1, 2, 2, 1], compressed grids, and exact null.
  const std::vector<float> X_b = {0.0f, 0.0f, 1.0f, 1.0f};
  const std::vector<double> t_b = {4.0, 3.0, 2.0, 1.0};
  const std::vector<uint8_t> e_b = {1u, 1u, 1u, 1u};
  const std::vector<double> w1 = {1.0, 2.0, 2.0, 1.0};

  for (int32_t crit : {Falcata::kSurvivalCriterionLogRank,
                       Falcata::kSurvivalCriterionLogRankScore,
                       Falcata::kSurvivalCriterionBreslow}) {
    Falcata::SurvivalForestConfig cfg;
    cfg.num_trees = 1;
    cfg.bootstrap = 0;
    cfg.subsample_fraction = 1.0;
    cfg.min_samples_leaf = 2;
    cfg.min_events_leaf = 1;
    cfg.max_time_grid = 2;
    cfg.criterion = crit;

    cfg.use_cuda = 0;
    std::unique_ptr<Falcata::SurvivalForestModel> m_cpu;
    Falcata::FitSurvivalForest(X_b.data(), 4, 1, t_b.data(), e_b.data(), w1.data(), cfg, &m_cpu);

    cfg.use_cuda = 1;
    std::unique_ptr<Falcata::SurvivalForestModel> m_gpu;
    Falcata::FitSurvivalForest(X_b.data(), 4, 1, t_b.data(), e_b.data(), w1.data(), cfg, &m_gpu);

    EXPECT_EQ(m_cpu->num_leaves_total, 2) << "criterion=" << crit;
    EXPECT_EQ(m_gpu->num_leaves_total, 2) << "criterion=" << crit;
    EXPECT_EQ(m_cpu->leaf_chf, m_gpu->leaf_chf) << "criterion=" << crit;
    EXPECT_EQ(m_cpu->leaf_surv, m_gpu->leaf_surv) << "criterion=" << crit;
  }
}

TEST(CUDASurvivalForest, ConcurrentGpuPredictionIsThreadSafe) {
  std::vector<float> X_tr, X_te;
  std::vector<double> t_tr, t_te;
  std::vector<uint8_t> e_tr, e_te;
  MakeData(400, 8, 555, false, &X_tr, &t_tr, &e_tr);
  MakeData(128, 8, 666, false, &X_te, &t_te, &e_te);

  Falcata::SurvivalForestConfig cfg;
  cfg.num_trees = 20;
  cfg.max_depth = 5;
  cfg.use_cuda = 1;
  cfg.seed = 12;

  std::unique_ptr<Falcata::SurvivalForestModel> model;
  Falcata::FitSurvivalForest(X_tr.data(), 400, 8, t_tr.data(), e_tr.data(), nullptr, cfg, &model);

  std::vector<double> ref_risk(128);
  Falcata::PredictSurvivalForestRisk(*model, X_te.data(), 128, 8, 0, 2, ref_risk.data());

  constexpr int kThreads = 4;
  std::vector<std::vector<double>> outputs(kThreads, std::vector<double>(128));
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      Falcata::PredictSurvivalForestRisk(*model, X_te.data(), 128, 8, 1, 1, outputs[t].data());
    });
  }
  for (auto& th : threads) th.join();

  for (int t = 0; t < kThreads; ++t) {
    for (int i = 0; i < 128; ++i) {
      EXPECT_NEAR(outputs[t][static_cast<size_t>(i)], ref_risk[static_cast<size_t>(i)], 1e-10);
    }
  }
}

TEST(CUDASurvivalForest, TiedGroupsAcross256RowTileBoundariesParity) {
  // Stress Pass-1 segmented event scan and Pass-2 reverse group broadcast across 256-row tiles
  // with tied group lengths 255, 256, 257, 511, 512, 513, and 769 plus nonzero starting offsets
  // and a weighted censored-only multi-tile group following heavy event rows.
  const std::vector<int32_t> group_lengths = {17, 255, 256, 257, 511, 512, 513, 769, 29};
  int32_t nrow = 0;
  for (int32_t g : group_lengths) nrow += g;
  const int32_t ncol = 6;

  std::mt19937_64 rng(20261225);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::vector<float> X(static_cast<size_t>(nrow) * static_cast<size_t>(ncol));
  std::vector<double> time(static_cast<size_t>(nrow));
  std::vector<uint8_t> event(static_cast<size_t>(nrow));
  std::vector<double> weights(static_cast<size_t>(nrow));

  int32_t idx = 0;
  for (size_t gi = 0; gi < group_lengths.size(); ++gi) {
    const double t_val = static_cast<double>(group_lengths.size() - gi) * 10.0;
    const bool censored_only_group = (gi == 2 || gi == 5);
    for (int32_t k = 0; k < group_lengths[gi]; ++k, ++idx) {
      time[static_cast<size_t>(idx)] = t_val;
      event[static_cast<size_t>(idx)] = censored_only_group ? 0u : static_cast<uint8_t>((idx % 3 != 0) ? 1u : 0u);
      // Mix wide dynamic range weights to catch any prefix-subtraction rounding artifacts.
      weights[static_cast<size_t>(idx)] =
          (gi == 1 && k == group_lengths[gi] - 1) ? 1024.0 : (0.1 + 0.3 * static_cast<double>(idx % 5));
      for (int32_t f = 0; f < ncol; ++f) {
        double v = norm(rng);
        if (f == 0) v += (gi >= 4 ? 1.5 : -1.5);
        if (f == 1) v += (event[static_cast<size_t>(idx)] ? 0.8 : -0.8);
        X[static_cast<size_t>(idx) * static_cast<size_t>(ncol) + static_cast<size_t>(f)] = static_cast<float>(v);
      }
      if (idx % 37 == 0) {
        X[static_cast<size_t>(idx) * static_cast<size_t>(ncol) + (idx % ncol)] =
            std::numeric_limits<float>::quiet_NaN();
      }
    }
  }

  for (int32_t crit : {Falcata::kSurvivalCriterionLogRank,
                       Falcata::kSurvivalCriterionLogRankScore,
                       Falcata::kSurvivalCriterionBreslow}) {
    for (bool weighted : {false, true}) {
      Falcata::SurvivalForestConfig cfg;
      cfg.num_trees = 4;
      cfg.max_depth = 5;
      cfg.max_leaves = 16;
      cfg.min_samples_leaf = 10;
      cfg.min_events_leaf = 2;
      cfg.criterion = crit;
      cfg.bootstrap = 0;
      cfg.subsample_fraction = 1.0;
      cfg.honest = 0;
      cfg.seed = 99 + crit;
      cfg.num_threads = 4;

      const double* sw = weighted ? weights.data() : nullptr;

      cfg.use_cuda = 0;
      std::unique_ptr<Falcata::SurvivalForestModel> m_cpu;
      Falcata::FitSurvivalForest(X.data(), nrow, ncol, time.data(), event.data(), sw, cfg, &m_cpu);

      cfg.use_cuda = 1;
      std::unique_ptr<Falcata::SurvivalForestModel> m_gpu;
      Falcata::FitSurvivalForest(X.data(), nrow, ncol, time.data(), event.data(), sw, cfg, &m_gpu);

      ASSERT_EQ(m_cpu->node_feature.size(), m_gpu->node_feature.size())
          << "crit=" << crit << " weighted=" << weighted;
      EXPECT_EQ(m_cpu->node_feature, m_gpu->node_feature)
          << "crit=" << crit << " weighted=" << weighted;
      EXPECT_EQ(m_cpu->node_threshold, m_gpu->node_threshold)
          << "crit=" << crit << " weighted=" << weighted;
      EXPECT_EQ(m_cpu->node_default_left, m_gpu->node_default_left)
          << "crit=" << crit << " weighted=" << weighted;
      for (size_t k = 0; k < m_cpu->leaf_chf.size(); ++k) {
        EXPECT_NEAR(m_cpu->leaf_chf[k], m_gpu->leaf_chf[k], 1e-6)
            << "crit=" << crit << " weighted=" << weighted;
      }
    }
  }
}

TEST(CUDASurvivalForest, FewToManyEventTimesParity) {
  // The CUDA log-rank scorer goes group by group with few event times per row and row by row with many (#1626).
  // Cover one event time up to distinct times, with nodes on both sides of the switch in the same forest.
  const int32_t nrow = 3000;
  const int32_t ncol = 5;
  for (bool add_nans : {false, true}) {
    std::vector<float> X;
    std::vector<double> raw_time;
    std::vector<uint8_t> event;
    MakeData(nrow, ncol, 1626, add_nans, &X, &raw_time, &event);
    std::vector<double> weights(static_cast<size_t>(nrow));
    for (int32_t i = 0; i < nrow; ++i) weights[static_cast<size_t>(i)] = 0.5 + 0.3 * static_cast<double>(i % 5);
    std::vector<int32_t> order(static_cast<size_t>(nrow));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      return raw_time[static_cast<size_t>(a)] < raw_time[static_cast<size_t>(b)];
    });
    for (int32_t num_times : {1, 2, 30, 700, 1500, 3000}) {
      std::vector<double> time(static_cast<size_t>(nrow));
      for (int32_t k = 0; k < nrow; ++k) {
        time[static_cast<size_t>(order[static_cast<size_t>(k)])] =
            1.0 + static_cast<double>(static_cast<int64_t>(k) * num_times / nrow);
      }
      for (int32_t crit : {Falcata::kSurvivalCriterionLogRank, Falcata::kSurvivalCriterionBreslow}) {
        for (bool weighted : {false, true}) {
          Falcata::SurvivalForestConfig cfg;
          cfg.num_trees = 4;
          cfg.max_depth = 7;
          cfg.max_leaves = 40;
          cfg.min_samples_leaf = 10;
          cfg.min_events_leaf = 2;
          cfg.criterion = crit;
          cfg.seed = 7;
          cfg.num_threads = 4;
          const double* sw = weighted ? weights.data() : nullptr;
          std::unique_ptr<Falcata::SurvivalForestModel> m_cpu;
          std::unique_ptr<Falcata::SurvivalForestModel> m_gpu;
          cfg.use_cuda = 0;
          Falcata::FitSurvivalForest(X.data(), nrow, ncol, time.data(), event.data(), sw, cfg, &m_cpu);
          cfg.use_cuda = 1;
          Falcata::FitSurvivalForest(X.data(), nrow, ncol, time.data(), event.data(), sw, cfg, &m_gpu);

          SCOPED_TRACE(::testing::Message() << "num_times=" << num_times << " crit=" << crit
                                            << " weighted=" << weighted << " nans=" << add_nans);
          if (num_times > 2) {
            EXPECT_GT(m_cpu->node_feature.size(), static_cast<size_t>(cfg.num_trees) * 10);
          }
          EXPECT_EQ(m_cpu->node_feature, m_gpu->node_feature);
          EXPECT_EQ(m_cpu->node_threshold, m_gpu->node_threshold);
          EXPECT_EQ(m_cpu->node_default_left, m_gpu->node_default_left);
          for (int32_t f = 0; f < ncol; ++f) {
            const double ref = m_cpu->feature_importances[static_cast<size_t>(f)];
            EXPECT_NEAR(ref, m_gpu->feature_importances[static_cast<size_t>(f)], 1e-10 * (1.0 + ref));
          }
        }
      }
    }
  }
}

TEST(CUDASurvivalForest, SameSeedGivesTheSameForest) {
  // Histogram sums must not depend on the order of atomic additions. Importances are sums of raw split scores, so they
  // show a difference in the last bit.
  const int32_t nrow = 6000;
  const int32_t ncol = 6;
  std::mt19937 gen(5);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_real_distribution<double> unif(0.1, 2.0);
  std::vector<float> X(static_cast<size_t>(nrow) * ncol);
  for (float& x : X) x = norm(gen);
  std::vector<double> time(nrow);
  std::vector<double> weight(nrow);
  std::vector<uint8_t> event(nrow);
  for (int32_t i = 0; i < nrow; ++i) {
    time[i] = std::ceil(20.0 * unif(gen) * std::exp(-0.5 * X[static_cast<size_t>(i) * ncol]));
    event[i] = unif(gen) < 1.5 ? 1u : 0u;
    weight[i] = unif(gen);
  }
  for (int32_t criterion = 0; criterion < 5; ++criterion) {
    for (const double* w : {static_cast<const double*>(nullptr), static_cast<const double*>(weight.data())}) {
      Falcata::SurvivalForestConfig cfg;
      cfg.num_trees = 10;
      cfg.max_depth = 8;
      cfg.min_samples_leaf = 5;
      cfg.criterion = criterion;
      cfg.use_cuda = 1;
      std::unique_ptr<Falcata::SurvivalForestModel> first;
      std::unique_ptr<Falcata::SurvivalForestModel> again;
      Falcata::FitSurvivalForest(X.data(), nrow, ncol, time.data(), event.data(), w, cfg, &first);
      for (int repeat = 0; repeat < 3; ++repeat) {
        Falcata::FitSurvivalForest(X.data(), nrow, ncol, time.data(), event.data(), w, cfg, &again);
        EXPECT_EQ(first->node_threshold, again->node_threshold) << "criterion " << criterion;
        EXPECT_EQ(first->feature_importances, again->feature_importances) << "criterion " << criterion;
      }
    }
  }
}

TEST(CUDASurvivalForest, RoundingNeitherAddsNorBlocksSplits) {
  auto fit = [](const std::vector<float>& X, const std::vector<double>& time, const std::vector<uint8_t>& event,
                const double* weight, int32_t criterion, int32_t use_cuda) {
    Falcata::SurvivalForestConfig cfg;
    cfg.num_trees = 1;
    cfg.max_depth = 3;
    cfg.bootstrap = 0;
    cfg.subsample_fraction = 1.0;
    cfg.colsample_fraction = 1.0;
    cfg.min_samples_leaf = 10;
    cfg.min_events_leaf = 1;
    cfg.criterion = criterion;
    cfg.use_cuda = use_cuda;
    std::unique_ptr<Falcata::SurvivalForestModel> model;
    Falcata::FitSurvivalForest(X.data(), static_cast<int32_t>(X.size()), 1, time.data(), event.data(), weight, cfg,
                               &model);
    return model;
  };
  for (int32_t criterion = 0; criterion < 5; ++criterion) {
    // Two halves with the same three events each in 200,000 rows: the statistic is exactly 0, so nothing may split.
    const int32_t n = 200000;
    std::vector<float> X(n);
    std::vector<double> time(n, 1.0);
    std::vector<uint8_t> event(n, 0);
    for (int32_t i = 0; i < n; ++i) {
      X[i] = static_cast<float>(i % 2);
      event[i] = i < 6 ? 1u : 0u;
    }
    auto null_cpu = fit(X, time, event, nullptr, criterion, 0);
    auto null_gpu = fit(X, time, event, nullptr, criterion, 1);
    EXPECT_EQ(null_cpu->node_feature.size(), null_gpu->node_feature.size()) << "null split, criterion " << criterion;

    // The light half has exactly the smallest total weight that a leaf may have.
    const int32_t m = 80000;
    X.resize(m);
    time.resize(m);
    event.assign(m, 1u);
    std::vector<double> weight(m);
    for (int32_t i = 0; i < m; ++i) {
      const bool light = i % 2 == 0;
      X[i] = light ? 0.0f : 1.0f;
      time[i] = light ? 2.0 : 1.0;
      weight[i] = light ? 1.0 : 7999.0;
    }
    auto edge_cpu = fit(X, time, event, weight.data(), criterion, 0);
    auto edge_gpu = fit(X, time, event, weight.data(), criterion, 1);
    EXPECT_EQ(edge_cpu->node_feature.size(), edge_gpu->node_feature.size()) << "smallest leaf, criterion " << criterion;

    // The same for a light right child.
    X.assign(10000, 0.0f);
    time.assign(10000, 1.0);
    event.assign(10000, 1u);
    weight.assign(10000, 999.0 / 500.0);
    for (int32_t i = 0; i < 5000; ++i) {
      X[i] = 1.0f;
      time[i] = 2.0;
      weight[i] = 1.0 / 500.0;
    }
    auto right_cpu = fit(X, time, event, weight.data(), criterion, 0);
    auto right_gpu = fit(X, time, event, weight.data(), criterion, 1);
    EXPECT_EQ(right_cpu->node_feature.size(), right_gpu->node_feature.size()) << "right leaf, criterion " << criterion;
  }
}

TEST(CUDASurvivalForest, HugeMaxLeavesSmallDatasetNoOOM) {
  // Regression test: max_leaves=1<<20 on small data with max_depth=1 and ncol=1024 must bound
  // preallocation by reachable active nodes rather than attempting a ~28 GiB allocation.
  const int32_t nrow = 64;
  const int32_t ncol = 1024;
  std::vector<float> X;
  std::vector<double> time;
  std::vector<uint8_t> event;
  MakeData(nrow, ncol, 777, false, &X, &time, &event);

  Falcata::SurvivalForestConfig cfg;
  cfg.num_trees = 1;
  cfg.max_depth = 1;
  cfg.max_leaves = 1 << 20;
  cfg.colsample_fraction = 1.0;
  cfg.min_samples_leaf = 4;
  cfg.min_events_leaf = 1;
  cfg.bootstrap = 0;
  cfg.subsample_fraction = 1.0;
  cfg.seed = 42;
  cfg.num_threads = 4;

  cfg.use_cuda = 0;
  std::unique_ptr<Falcata::SurvivalForestModel> m_cpu;
  Falcata::FitSurvivalForest(X.data(), nrow, ncol, time.data(), event.data(), nullptr, cfg, &m_cpu);

  cfg.use_cuda = 1;
  std::unique_ptr<Falcata::SurvivalForestModel> m_gpu;
  Falcata::FitSurvivalForest(X.data(), nrow, ncol, time.data(), event.data(), nullptr, cfg, &m_gpu);

  EXPECT_EQ(m_cpu->node_feature, m_gpu->node_feature);
  EXPECT_EQ(m_cpu->node_threshold, m_gpu->node_threshold);
}

#endif  // USE_CUDA
