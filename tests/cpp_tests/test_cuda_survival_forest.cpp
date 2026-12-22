/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/survival_forest.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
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

#endif  // USE_CUDA
