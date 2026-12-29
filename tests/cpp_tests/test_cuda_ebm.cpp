/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include <Falcata/ebm.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <thread>
#include <vector>

namespace Falcata {
namespace {

TEST(CUDAEBM, CpuCudaParityRegressionBinaryMulticlassAndInteractions) {
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_real_distribution<double> wdist(0.5, 2.0);

  const int64_t n = 1500;
  const int32_t p = 6;
  std::vector<float> x(static_cast<size_t>(n * p));
  std::vector<double> w(static_cast<size_t>(n));
  std::vector<double> y_reg(static_cast<size_t>(n));
  std::vector<double> y_bin(static_cast<size_t>(n));
  std::vector<double> y_mc(static_cast<size_t>(n));

  for (int64_t r = 0; r < n; ++r) {
    for (int32_t j = 0; j < p; ++j) x[r * p + j] = dist(rng);
    x[r * p + 4] = static_cast<float>(r % 7);  // categorical feature
    if (r % 23 == 0) x[r * p + 2] = std::numeric_limits<float>::quiet_NaN();
    w[r] = wdist(rng);

    const double signal = 1.5 * x[r * p + 0] - 0.8 * x[r * p + 1] +
                          2.5 * x[r * p + 0] * x[r * p + 3] +
                          ((r % 7) == 3 ? 1.2 : -0.3);
    y_reg[r] = signal;
    y_bin[r] = (signal > 0.2) ? 1.0 : 0.0;
    y_mc[r] = (signal > 1.0) ? 2.0 : ((signal > -0.5) ? 1.0 : 0.0);
  }

  for (int obj_idx = 0; obj_idx < 3; ++obj_idx) {
    EBMConfig cfg;
    cfg.objective = static_cast<EBMObjective>(obj_idx);
    cfg.num_class = (obj_idx == 2) ? 3 : 1;
    cfg.outer_bags = 4;
    cfg.validation_size = 0.15;
    cfg.max_rounds = 120;
    cfg.max_interaction_rounds = 60;
    cfg.early_stopping_rounds = 25;
    cfg.max_interactions = 2;
    cfg.learning_rate = 0.05;
    cfg.interaction_learning_rate = 0.05;
    cfg.is_categorical = {0, 0, 0, 0, 1, 0};
    cfg.monotone_constraints = {0, -1, 0, 0, 0, 0};
    cfg.seed = 42 + static_cast<uint64_t>(obj_idx);

    const double* y_ptr = (obj_idx == 0) ? y_reg.data() : ((obj_idx == 1) ? y_bin.data() : y_mc.data());

    cfg.use_cuda = false;
    std::unique_ptr<EBMModel> m_cpu;
    FitEBM(x.data(), y_ptr, w.data(), n, p, cfg, &m_cpu);

    cfg.use_cuda = true;
    std::unique_ptr<EBMModel> m_gpu;
    FitEBM(x.data(), y_ptr, w.data(), n, p, cfg, &m_gpu);

    ASSERT_EQ(m_cpu->terms.size(), m_gpu->terms.size());
    for (size_t t = 0; t < m_cpu->terms.size(); ++t) {
      EXPECT_EQ(m_cpu->terms[t].features, m_gpu->terms[t].features);
    }

    const int32_t C = m_cpu->num_score_cols;
    std::vector<double> pred_cpu_on_cpu(static_cast<size_t>(n * C));
    std::vector<double> pred_gpu_on_cpu(static_cast<size_t>(n * C));
    std::vector<double> pred_gpu_on_gpu(static_cast<size_t>(n * C));
    PredictEBM(*m_cpu, x.data(), n, p, false, false, 0, 2, pred_cpu_on_cpu.data());
    PredictEBM(*m_gpu, x.data(), n, p, false, false, 0, 2, pred_gpu_on_cpu.data());
    PredictEBM(*m_gpu, x.data(), n, p, false, true, 0, 2, pred_gpu_on_gpu.data());

    // Exact parity between GPU predict and CPU predict on the SAME model
    for (size_t i = 0; i < pred_gpu_on_cpu.size(); ++i) {
      EXPECT_NEAR(pred_gpu_on_cpu[i], pred_gpu_on_gpu[i], 1e-12) << "obj=" << obj_idx;
    }

    // Tight numerical parity between CPU-trained and CUDA-trained models
    double max_diff = 0.0;
    for (size_t i = 0; i < pred_cpu_on_cpu.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(pred_cpu_on_cpu[i] - pred_gpu_on_gpu[i]));
    }
    EXPECT_LT(max_diff, 1e-5) << "obj=" << obj_idx << " max_diff=" << max_diff;

    // GPU local explanations match CPU local explanations & sum to raw predictions
    const int32_t T = static_cast<int32_t>(m_gpu->terms.size());
    std::vector<double> exp_cpu(static_cast<size_t>(n * T * C));
    std::vector<double> exp_gpu(static_cast<size_t>(n * T * C));
    std::vector<double> raw_gpu(static_cast<size_t>(n * C));
    ExplainLocalEBM(*m_gpu, x.data(), n, p, false, 0, 2, exp_cpu.data());
    ExplainLocalEBM(*m_gpu, x.data(), n, p, true, 0, 2, exp_gpu.data());
    PredictEBM(*m_gpu, x.data(), n, p, true, true, 0, 2, raw_gpu.data());

    for (size_t i = 0; i < exp_cpu.size(); ++i) {
      EXPECT_NEAR(exp_cpu[i], exp_gpu[i], 1e-12);
    }
    for (int64_t r = 0; r < n; ++r) {
      for (int32_t c = 0; c < C; ++c) {
        double acc = m_gpu->intercept[c];
        for (int32_t t = 0; t < T; ++t) {
          acc += exp_gpu[(r * T + t) * C + c];
        }
        EXPECT_NEAR(acc, raw_gpu[r * C + c], 1e-11);
      }
    }
  }
}

TEST(CUDAEBM, ConcurrentGpuQueriesAreThreadSafe) {
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const int64_t n = 400;
  const int32_t p = 4;
  std::vector<float> x(static_cast<size_t>(n * p));
  std::vector<double> y(static_cast<size_t>(n));
  for (int64_t r = 0; r < n; ++r) {
    for (int32_t j = 0; j < p; ++j) x[r * p + j] = dist(rng);
    y[r] = x[r * p + 0] - 2.0 * x[r * p + 1] + 3.0 * x[r * p + 2] * x[r * p + 3];
  }
  EBMConfig cfg;
  cfg.outer_bags = 2;
  cfg.max_rounds = 60;
  cfg.max_interaction_rounds = 30;
  cfg.max_interactions = 1;
  cfg.use_cuda = true;

  std::unique_ptr<EBMModel> model;
  FitEBM(x.data(), y.data(), nullptr, n, p, cfg, &model);

  std::vector<double> ref(static_cast<size_t>(n));
  PredictEBM(*model, x.data(), n, p, true, false, 0, 1, ref.data());

  std::vector<std::thread> threads;
  std::vector<std::vector<double>> outs(3, std::vector<double>(static_cast<size_t>(n)));
  for (int t = 0; t < 3; ++t) {
    threads.emplace_back([&, t]() {
      PredictEBM(*model, x.data(), n, p, true, true, 0, 1, outs[t].data());
    });
  }
  for (auto& th : threads) th.join();
  for (int t = 0; t < 3; ++t) {
    for (int64_t r = 0; r < n; ++r) {
      EXPECT_NEAR(outs[t][r], ref[r], 1e-12);
    }
  }
}

TEST(CUDAEBM, LargeOffsetTargetsPureXorAndExtremeWeights) {
  // 1. Large-offset regression y = 1e8 + {0, 1} must train accurately on GPU (Claude H1 / Codex H5)
  {
    const int64_t n = 200;
    std::vector<float> x(static_cast<size_t>(n));
    std::vector<double> y(static_cast<size_t>(n));
    for (int64_t r = 0; r < n; ++r) {
      x[r] = (r < n / 2) ? 0.0f : 1.0f;
      y[r] = 1e8 + ((r < n / 2) ? 0.0 : 1.0);
    }
    EBMConfig cfg;
    cfg.outer_bags = 2;
    cfg.validation_size = 0.15;
    cfg.max_rounds = 40;
    cfg.early_stopping_rounds = 15;
    cfg.learning_rate = 0.2;
    cfg.l2_reg = 0.0;
    cfg.min_samples_leaf = 1;
    cfg.max_interactions = 0;
    cfg.use_cuda = true;

    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y.data(), nullptr, n, 1, cfg, &m);
    std::vector<double> preds(static_cast<size_t>(n));
    PredictEBM(*m, x.data(), n, 1, true, true, 0, 1, preds.data());
    EXPECT_NEAR(preds[0], 1e8, 1e-2);
    EXPECT_NEAR(preds[n - 1], 1e8 + 1.0, 1e-2);
  }

  // 2. Balanced XOR pure interaction on GPU (Codex H1)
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
    cfg.use_cuda = true;

    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y.data(), nullptr, 4, 2, cfg, &m);
    ASSERT_EQ(m->terms.size(), 3u);
    std::vector<double> preds(4);
    PredictEBM(*m, x.data(), 4, 2, true, true, 0, 1, preds.data());
    for (int i = 0; i < 4; ++i) {
      EXPECT_NEAR(preds[i], y[i], 1e-6);
    }
  }

  // 3. Extreme weight imbalance [1e16, 1e16, 1, 1] triggers FP64 fallback cleanly with finite preds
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
    cfg.use_cuda = true;

    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y.data(), w.data(), 4, 2, cfg, &m);
    std::vector<double> preds(4);
    PredictEBM(*m, x.data(), 4, 2, true, true, 0, 1, preds.data());
    for (int i = 0; i < 4; ++i) {
      EXPECT_TRUE(std::isfinite(preds[i]));
      EXPECT_NEAR(preds[i], y[i], 1e-6);
    }
  }
}

TEST(CUDAEBMTest, RegressionTargetScaleInvarianceAndConstantTargets) {
  const int64_t nrow = 600;
  const int32_t ncol = 4;
  std::vector<float> x(static_cast<size_t>(nrow * ncol));
  std::vector<double> y_base(static_cast<size_t>(nrow));
  uint64_t st = 14940ULL;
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

  auto fit_scaled = [&](double scale, std::vector<double>* out_preds, int32_t* out_inter) {
    std::vector<double> y_s(static_cast<size_t>(nrow));
    for (int64_t i = 0; i < nrow; ++i) {
      y_s[static_cast<size_t>(i)] = y_base[static_cast<size_t>(i)] * scale;
    }
    EBMConfig cfg;
    cfg.outer_bags = 2;
    cfg.max_rounds = 200;
    cfg.max_interaction_rounds = 100;
    cfg.learning_rate = 0.05;
    cfg.interaction_learning_rate = 0.05;
    cfg.early_stopping_rounds = 25;
    cfg.max_interactions = 2;
    cfg.use_cuda = true;
    cfg.seed = 1494;
    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y_s.data(), nullptr, nrow, ncol, cfg, &m);
    out_preds->assign(static_cast<size_t>(nrow), 0.0);
    PredictEBM(*m, x.data(), nrow, ncol, true, true, 0, 1, out_preds->data());
    for (double& v : *out_preds) v /= scale;
    int32_t n_inter = 0;
    for (const auto& t : m->terms) {
      if (t.features.size() == 2) ++n_inter;
    }
    *out_inter = n_inter;
  };

  auto calc_r2 = [&](const std::vector<double>& preds) -> double {
    double mean_y = 0.0;
    for (double v : y_base) mean_y += v;
    mean_y /= static_cast<double>(nrow);
    double ss_res = 0.0;
    double ss_tot = 0.0;
    for (int64_t i = 0; i < nrow; ++i) {
      const double d = preds[static_cast<size_t>(i)] - y_base[static_cast<size_t>(i)];
      const double t = y_base[static_cast<size_t>(i)] - mean_y;
      ss_res += d * d;
      ss_tot += t * t;
    }
    return 1.0 - ss_res / ss_tot;
  };

  std::vector<double> ref_preds;
  int32_t ref_inter = 0;
  fit_scaled(1.0, &ref_preds, &ref_inter);
  const double ref_r2 = calc_r2(ref_preds);
  EXPECT_EQ(ref_inter, 2);
  EXPECT_GT(ref_r2, 0.85);

  for (double scale : {1e8, 1e-6, 1e-8, 1e-12, 1e-24}) {
    std::vector<double> preds;
    int32_t n_inter = 0;
    fit_scaled(scale, &preds, &n_inter);
    EXPECT_EQ(n_inter, ref_inter) << "scale=" << scale;
    EXPECT_NEAR(calc_r2(preds), ref_r2, 5e-3) << "scale=" << scale;
    double sum_sq = 0.0;
    for (int64_t i = 0; i < nrow; ++i) {
      const double d = preds[static_cast<size_t>(i)] - ref_preds[static_cast<size_t>(i)];
      sum_sq += d * d;
    }
    const double rmse_diff = std::sqrt(sum_sq / static_cast<double>(nrow));
    EXPECT_LT(rmse_diff, 1e-2) << "scale=" << scale;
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
    cfg.use_cuda = true;
    cfg.seed = 1494;
    std::unique_ptr<EBMModel> m;
    FitEBM(x.data(), y_c.data(), nullptr, nrow, ncol, cfg, &m);
    std::vector<double> preds(static_cast<size_t>(nrow), 0.0);
    PredictEBM(*m, x.data(), nrow, ncol, true, true, 0, 1, preds.data());
    for (const auto& t : m->terms) {
      EXPECT_EQ(t.features.size(), 1u) << "const=" << c;
    }
    for (int64_t i = 0; i < nrow; ++i) {
      EXPECT_NEAR(preds[static_cast<size_t>(i)], preds[0], 1e-12 * std::max(1.0, std::fabs(c))) << "const=" << c;
    }
  }
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
