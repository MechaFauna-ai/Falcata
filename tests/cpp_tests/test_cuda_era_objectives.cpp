/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <gtest/gtest.h>

#include <Falcata/config.h>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/dataset.h>
#include <Falcata/dataset_loader.h>
#include <Falcata/meta.h>
#include <Falcata/metric.h>
#include <Falcata/objective_function.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../../src/boosting/feature_neutral.hpp"
#include "../../src/metric/cuda/cuda_era_metric.hpp"
#include "../../src/metric/era_metric.hpp"
#include "../../src/objective/cuda/cuda_era_objective.hpp"
#include "../../src/objective/era_objective.hpp"

namespace Falcata {
namespace {

std::unique_ptr<Dataset> MakeSyntheticEraDataset(int32_t n_rows, int32_t n_feats, int32_t n_eras,
                                                 bool with_weights, bool include_degenerate_era,
                                                 uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> ndist(0.0, 1.0);
  std::uniform_real_distribution<double> udist(0.2, 2.5);

  Config cfg;
  cfg.max_bin = 63;
  cfg.min_data_in_bin = 1;
  cfg.device_type = "cuda";
  cfg.num_threads = 4;

  DatasetLoader loader(cfg, nullptr, 1, nullptr);
  std::vector<double> data(static_cast<size_t>(n_rows) * static_cast<size_t>(n_feats), 0.0);
  std::vector<label_t> labels(static_cast<size_t>(n_rows), 0.0f);
  std::vector<label_t> weights(static_cast<size_t>(n_rows), 1.0f);
  std::vector<int32_t> eras(static_cast<size_t>(n_rows), 0);

  for (int32_t i = 0; i < n_rows; ++i) {
    const int32_t e = i % n_eras;
    eras[static_cast<size_t>(i)] = e;
    const double base_sig = ndist(rng);
    for (int32_t f = 0; f < n_feats; ++f) {
      double v = (f == 0) ? base_sig : (0.6 * base_sig + 0.8 * ndist(rng));
      if (f == n_feats - 1) v = 3.14;  // constant feature (must be skipped by FeatureNeutralizer)
      data[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + static_cast<size_t>(f)] = v;
    }
    const double x0 = data[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + 0];
    const double x1 = data[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + 1];
    double y = 0.5 * x0 + 0.4 * (x0 * x1) + 0.3 * ndist(rng);
    if (include_degenerate_era && e == n_eras - 1) {
      y = 42.0;  // constant label in last era -> invalid era
    }
    labels[static_cast<size_t>(i)] = static_cast<label_t>(y);
    weights[static_cast<size_t>(i)] = with_weights ? static_cast<label_t>(udist(rng)) : 1.0f;
  }

  std::vector<std::vector<double>> sample_values(static_cast<size_t>(n_feats));
  std::vector<std::vector<int>> sample_indices(static_cast<size_t>(n_feats));
  for (int32_t f = 0; f < n_feats; ++f) {
    sample_values[static_cast<size_t>(f)].resize(static_cast<size_t>(n_rows));
    sample_indices[static_cast<size_t>(f)].resize(static_cast<size_t>(n_rows));
    for (int32_t i = 0; i < n_rows; ++i) {
      sample_values[static_cast<size_t>(f)][static_cast<size_t>(i)] =
          data[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + static_cast<size_t>(f)];
      sample_indices[static_cast<size_t>(f)][static_cast<size_t>(i)] = i;
    }
  }
  std::vector<double*> val_ptrs(static_cast<size_t>(n_feats));
  std::vector<int*> idx_ptrs(static_cast<size_t>(n_feats));
  std::vector<int> val_lens(static_cast<size_t>(n_feats), n_rows);
  for (int32_t f = 0; f < n_feats; ++f) {
    val_ptrs[static_cast<size_t>(f)] = sample_values[static_cast<size_t>(f)].data();
    idx_ptrs[static_cast<size_t>(f)] = sample_indices[static_cast<size_t>(f)].data();
  }
  std::unique_ptr<Dataset> ds(loader.ConstructFromSampleData(
      val_ptrs.data(), idx_ptrs.data(), n_feats, val_lens.data(),
      static_cast<size_t>(n_rows), n_rows, n_rows));
  for (int32_t i = 0; i < n_rows; ++i) {
    std::vector<double> row(static_cast<size_t>(n_feats));
    for (int32_t f = 0; f < n_feats; ++f) {
      row[static_cast<size_t>(f)] =
          data[static_cast<size_t>(i) * static_cast<size_t>(n_feats) + static_cast<size_t>(f)];
    }
    ds->PushOneRow(0, i, row);
  }
  ds->FinishLoad();
  ds->SetFloatField("label", labels.data(), n_rows);
  const_cast<Metadata&>(ds->metadata()).CreateCUDAMetadata(0);
  if (with_weights) {
    ds->SetFloatField("weight", weights.data(), n_rows);
  }
  ds->SetIntField("era", eras.data(), n_rows);
  return ds;
}

TEST(CUDAEraObjectives, CorrAndSharpeGradAndMetricParity) {
  for (bool with_weights : {false, true}) {
    const int32_t n_rows = 2400;
    const int32_t n_eras = 6;
    auto ds = MakeSyntheticEraDataset(n_rows, 8, n_eras, with_weights, true, 101u + (with_weights ? 1u : 0u));

    std::mt19937 rng(77u);
    std::normal_distribution<double> ndist(0.0, 0.7);
    std::vector<double> host_scores(static_cast<size_t>(n_rows));
    for (int32_t i = 0; i < n_rows; ++i) {
      const int32_t e = ds->metadata().eras()[i];
      // Make era 0 strongly correlated and era 1 weakly correlated so Sharpe weights differ noticeably.
      const double signal = (e == 0) ? 0.9 * static_cast<double>(ds->metadata().label()[i])
                                     : ((e == 1) ? 0.05 * static_cast<double>(ds->metadata().label()[i])
                                                 : 0.3 * static_cast<double>(ds->metadata().label()[i]));
      host_scores[static_cast<size_t>(i)] = signal + ndist(rng);
    }

    CUDAVector<double> cuda_scores;
    cuda_scores.InitFromHostVector(host_scores);

    for (const char* obj_name : {"era_corr", "era_sharpe"}) {
      Config cfg;
      cfg.objective = obj_name;
      cfg.era_corr_eps = 1e-2;
      cfg.era_sharpe_eps = 1e-2;
      cfg.era_sharpe_min_weight = 0.1;

      std::unique_ptr<EraObjective> cpu_obj(
          std::string(obj_name) == "era_sharpe"
              ? static_cast<EraObjective*>(new EraSharpeObjective(cfg))
              : static_cast<EraObjective*>(new EraCorrObjective(cfg)));
      std::unique_ptr<CUDAEraObjective> gpu_obj(
          std::string(obj_name) == "era_sharpe"
              ? static_cast<CUDAEraObjective*>(new CUDAEraSharpeObjective(cfg))
              : static_cast<CUDAEraObjective*>(new CUDAEraCorrObjective(cfg)));

      cpu_obj->Init(ds->metadata(), n_rows);
      gpu_obj->Init(ds->metadata(), n_rows);

      std::vector<score_t> cpu_g(static_cast<size_t>(n_rows), 0.0f);
      std::vector<score_t> cpu_h(static_cast<size_t>(n_rows), 0.0f);
      cpu_obj->GetGradients(host_scores.data(), cpu_g.data(), cpu_h.data());

      CUDAVector<score_t> cuda_g(static_cast<size_t>(n_rows));
      CUDAVector<score_t> cuda_h(static_cast<size_t>(n_rows));
      gpu_obj->GetGradients(cuda_scores.RawDataReadOnly(), cuda_g.RawData(), cuda_h.RawData());

      std::vector<score_t> gpu_g(static_cast<size_t>(n_rows), 0.0f);
      std::vector<score_t> gpu_h(static_cast<size_t>(n_rows), 0.0f);
      CopyFromCUDADeviceToHost<score_t>(gpu_g.data(), cuda_g.RawDataReadOnly(), gpu_g.size(), __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<score_t>(gpu_h.data(), cuda_h.RawDataReadOnly(), gpu_h.size(), __FILE__, __LINE__);

      double max_dg = 0.0;
      double max_dh = 0.0;
      double sum_h = 0.0;
      double expected_w = 0.0;
      for (int32_t i = 0; i < n_rows; ++i) {
        const int32_t e = ds->metadata().eras()[i];
        ASSERT_TRUE(std::isfinite(cpu_g[i]) && std::isfinite(cpu_h[i]));
        ASSERT_TRUE(std::isfinite(gpu_g[i]) && std::isfinite(gpu_h[i]));
        max_dg = std::max(max_dg, std::fabs(static_cast<double>(cpu_g[i]) - static_cast<double>(gpu_g[i])));
        max_dh = std::max(max_dh, std::fabs(static_cast<double>(cpu_h[i]) - static_cast<double>(gpu_h[i])));
        if (e == n_eras - 1) {
          EXPECT_FLOAT_EQ(cpu_g[i], 0.0f);
          EXPECT_FLOAT_EQ(cpu_h[i], 0.0f);
          EXPECT_FLOAT_EQ(gpu_g[i], 0.0f);
          EXPECT_FLOAT_EQ(gpu_h[i], 0.0f);
        } else {
          EXPECT_GT(cpu_h[i], 0.0f);
          sum_h += static_cast<double>(cpu_h[i]);
          expected_w += with_weights ? static_cast<double>(ds->metadata().weights()[i]) : 1.0;
        }
      }
      EXPECT_LT(max_dg, 1e-5) << "obj=" << obj_name << " with_weights=" << with_weights;
      EXPECT_LT(max_dh, 1e-5) << "obj=" << obj_name << " with_weights=" << with_weights;
      EXPECT_NEAR(sum_h, expected_w, 1e-2 * expected_w);
    }

    // Verify CPU vs CUDA metric parity for era_corr and era_sharpe.
    Config mcfg;
    EraCorrMetric cpu_mc(mcfg);
    CUDAEraCorrMetric gpu_mc(mcfg);
    EraSharpeMetric cpu_ms(mcfg);
    CUDAEraSharpeMetric gpu_ms(mcfg);
    cpu_mc.Init(ds->metadata(), n_rows);
    gpu_mc.Init(ds->metadata(), n_rows);
    cpu_ms.Init(ds->metadata(), n_rows);
    gpu_ms.Init(ds->metadata(), n_rows);

    const double mc_cpu = cpu_mc.Eval(host_scores.data(), nullptr)[0];
    const double mc_gpu = gpu_mc.Eval(cuda_scores.RawDataReadOnly(), nullptr)[0];
    const double ms_cpu = cpu_ms.Eval(host_scores.data(), nullptr)[0];
    const double ms_gpu = gpu_ms.Eval(cuda_scores.RawDataReadOnly(), nullptr)[0];
    EXPECT_NEAR(mc_cpu, mc_gpu, 1e-11);
    EXPECT_NEAR(ms_cpu, ms_gpu, 1e-11);
    EXPECT_GT(mc_cpu, 0.2);
    EXPECT_GT(ms_cpu, 0.5);
  }
}

TEST(CUDAEraObjectives, FeatureNeutralizerGlobalAndPerEraParity) {
  for (bool per_era : {false, true}) {
    for (bool with_weights : {false, true}) {
      const int32_t n_rows = 2500;
      const int32_t n_feats = 10;
      const int32_t n_eras = 5;
      auto ds = MakeSyntheticEraDataset(n_rows, n_feats, n_eras, with_weights, false,
                                        303u + (per_era ? 10u : 0u) + (with_weights ? 1u : 0u));

      Config cfg;
      cfg.feature_neutral_lambda = 1.5;
      cfg.feature_neutral_per_era = per_era;
      cfg.feature_neutral_max_features = 0;

      FeatureNeutralizer fn_cpu;
      fn_cpu.Init(ds.get(), cfg, false);
      FeatureNeutralizer fn_gpu;
      fn_gpu.Init(ds.get(), cfg, true);

      ASSERT_TRUE(fn_cpu.active());
      ASSERT_TRUE(fn_gpu.active());
      EXPECT_EQ(fn_cpu.num_selected_features(), n_feats - 1);  // constant feature skipped
      EXPECT_EQ(fn_gpu.num_selected_features(), n_feats - 1);

      std::mt19937 rng(99u);
      std::normal_distribution<double> ndist(5.0, 1.2);  // non-zero mean offset tests score centering
      std::vector<double> scores(static_cast<size_t>(n_rows));
      std::vector<score_t> init_g(static_cast<size_t>(n_rows));
      std::vector<score_t> init_h(static_cast<size_t>(n_rows));
      for (int32_t i = 0; i < n_rows; ++i) {
        scores[static_cast<size_t>(i)] = ndist(rng);
        init_g[static_cast<size_t>(i)] = static_cast<score_t>(scores[static_cast<size_t>(i)] - ds->metadata().label()[i]);
        init_h[static_cast<size_t>(i)] = with_weights ? ds->metadata().weights()[i] : 1.0f;
      }

      std::vector<score_t> cpu_g = init_g;
      std::vector<score_t> cpu_h = init_h;
      fn_cpu.ApplyCPU(scores.data(), cpu_g.data(), cpu_h.data());

      CUDAVector<double> cuda_scores;
      cuda_scores.InitFromHostVector(scores);
      CUDAVector<score_t> cuda_g;
      cuda_g.InitFromHostVector(init_g);
      CUDAVector<score_t> cuda_h;
      cuda_h.InitFromHostVector(init_h);
      fn_gpu.ApplyCUDA(cuda_scores.RawDataReadOnly(), cuda_g.RawData(), cuda_h.RawData());

      std::vector<score_t> gpu_g(static_cast<size_t>(n_rows));
      std::vector<score_t> gpu_h(static_cast<size_t>(n_rows));
      CopyFromCUDADeviceToHost<score_t>(gpu_g.data(), cuda_g.RawDataReadOnly(), gpu_g.size(), __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<score_t>(gpu_h.data(), cuda_h.RawDataReadOnly(), gpu_h.size(), __FILE__, __LINE__);

      double max_dg = 0.0;
      double max_dh = 0.0;
      for (int32_t i = 0; i < n_rows; ++i) {
        ASSERT_TRUE(std::isfinite(cpu_g[i]) && std::isfinite(cpu_h[i]));
        ASSERT_TRUE(std::isfinite(gpu_g[i]) && std::isfinite(gpu_h[i]));
        max_dg = std::max(max_dg, std::fabs(static_cast<double>(cpu_g[i]) - static_cast<double>(gpu_g[i])));
        max_dh = std::max(max_dh, std::fabs(static_cast<double>(cpu_h[i]) - static_cast<double>(gpu_h[i])));
        const double w = with_weights ? static_cast<double>(ds->metadata().weights()[i]) : 1.0;
        EXPECT_NEAR(static_cast<double>(cpu_h[i]), static_cast<double>(init_h[i]) + fn_cpu.hess_lambda() * w, 1e-4);
      }
      EXPECT_LT(max_dg, 1e-4) << "per_era=" << per_era << " with_weights=" << with_weights;
      EXPECT_LT(max_dh, 1e-5) << "per_era=" << per_era << " with_weights=" << with_weights;
    }
  }
}

TEST(CUDAEraObjectives, FiniteDifferenceGradientsAndMultiBlockEras) {
  // 1. Finite-difference verification of era_corr & era_sharpe (unclipped regime) gradient direction.
  const int32_t n_rows = 120;
  const int32_t n_eras = 3;
  auto ds = MakeSyntheticEraDataset(n_rows, 4, n_eras, true, false, 555u);
  std::mt19937 rng(888u);
  std::normal_distribution<double> ndist(0.0, 0.8);
  std::vector<double> scores(static_cast<size_t>(n_rows));
  for (int32_t i = 0; i < n_rows; ++i) {
    scores[static_cast<size_t>(i)] = 0.4 * static_cast<double>(ds->metadata().label()[i]) + ndist(rng);
  }

  auto eval_smooth_loss = [&](const std::vector<double>& s, bool is_sharpe, double corr_eps, double sharpe_eps) {
    const label_t* y = ds->metadata().label();
    const label_t* w = ds->metadata().weights();
    const data_size_t* eras = ds->metadata().eras();
    std::vector<double> rs;
    for (int32_t e = 0; e < n_eras; ++e) {
      double ws = 0.0, wy = 0.0, wtot = 0.0;
      for (int32_t i = 0; i < n_rows; ++i) {
        if (eras[i] != e) continue;
        const double wi = static_cast<double>(w[i]);
        wtot += wi;
        ws += wi * s[static_cast<size_t>(i)];
        wy += wi * static_cast<double>(y[i]);
      }
      const double sm = ws / wtot;
      const double ym = wy / wtot;
      double vs = 0.0, vy = 0.0, cov = 0.0;
      for (int32_t i = 0; i < n_rows; ++i) {
        if (eras[i] != e) continue;
        const double wi = static_cast<double>(w[i]);
        const double ds_i = s[static_cast<size_t>(i)] - sm;
        const double dy_i = static_cast<double>(y[i]) - ym;
        vs += wi * ds_i * ds_i;
        vy += wi * dy_i * dy_i;
        cov += wi * ds_i * dy_i;
      }
      const double sstd = std::hypot(std::sqrt(vs / wtot), corr_eps);
      const double ystd = std::sqrt(vy / wtot);
      rs.push_back((cov / wtot) / (sstd * ystd));
    }
    double mu = 0.0;
    for (double r : rs) mu += r;
    mu /= static_cast<double>(rs.size());
    if (!is_sharpe) return -mu;
    double vr = 0.0;
    for (double r : rs) vr += (r - mu) * (r - mu);
    vr /= static_cast<double>(rs.size());
    return -mu / std::hypot(std::sqrt(vr), sharpe_eps);
  };

  for (bool is_sharpe : {false, true}) {
    Config cfg;
    cfg.objective = is_sharpe ? "era_sharpe" : "era_corr";
    cfg.era_corr_eps = 0.1;
    cfg.era_sharpe_eps = 0.5;  // keeps all unclipped Sharpe weights positive so exact FD matches
    cfg.era_sharpe_min_weight = 0.0;
    std::unique_ptr<EraObjective> obj(
        is_sharpe ? static_cast<EraObjective*>(new EraSharpeObjective(cfg))
                  : static_cast<EraObjective*>(new EraCorrObjective(cfg)));
    obj->Init(ds->metadata(), n_rows);
    std::vector<score_t> g(static_cast<size_t>(n_rows), 0.0f);
    std::vector<score_t> h(static_cast<size_t>(n_rows), 0.0f);
    obj->GetGradients(scores.data(), g.data(), h.data());

    std::vector<double> fd(static_cast<size_t>(n_rows), 0.0);
    const double step = 1e-6;
    for (int32_t i = 0; i < n_rows; ++i) {
      std::vector<double> sp = scores;
      std::vector<double> sm = scores;
      sp[static_cast<size_t>(i)] += step;
      sm[static_cast<size_t>(i)] -= step;
      fd[static_cast<size_t>(i)] = (eval_smooth_loss(sp, is_sharpe, cfg.era_corr_eps, cfg.era_sharpe_eps) -
                                    eval_smooth_loss(sm, is_sharpe, cfg.era_corr_eps, cfg.era_sharpe_eps)) /
                                   (2.0 * step);
    }
    // Analytically normalized g must be strictly proportional (cosine > 0.999999) to exact finite differences.
    double dot = 0.0, ng = 0.0, nfd = 0.0;
    for (int32_t i = 0; i < n_rows; ++i) {
      const double gi = static_cast<double>(g[static_cast<size_t>(i)]);
      dot += gi * fd[static_cast<size_t>(i)];
      ng += gi * gi;
      nfd += fd[static_cast<size_t>(i)] * fd[static_cast<size_t>(i)];
    }
    const double cosine = dot / (std::sqrt(ng) * std::sqrt(nfd));
    EXPECT_GT(cosine, 0.999999) << "is_sharpe=" << is_sharpe;
  }

  // 2. Large multi-block eras (> 4,096 rows per era -> >= 4 GPU reduction blocks per era).
  const int32_t big_rows = 10000;
  const int32_t big_eras = 2;  // 5,000 rows per era -> 5 CUDA blocks per era
  auto big_ds = MakeSyntheticEraDataset(big_rows, 6, big_eras, true, false, 777u);
  std::vector<double> big_scores(static_cast<size_t>(big_rows));
  for (int32_t i = 0; i < big_rows; ++i) {
    big_scores[static_cast<size_t>(i)] = 0.3 * static_cast<double>(big_ds->metadata().label()[i]) + ndist(rng);
  }
  CUDAVector<double> cuda_big_scores;
  cuda_big_scores.InitFromHostVector(big_scores);

  Config bcfg;
  bcfg.objective = "era_sharpe";
  bcfg.feature_neutral_lambda = 2.0;
  bcfg.feature_neutral_per_era = true;
  EraSharpeObjective cpu_o(bcfg);
  CUDAEraSharpeObjective gpu_o(bcfg);
  cpu_o.Init(big_ds->metadata(), big_rows);
  gpu_o.Init(big_ds->metadata(), big_rows);

  std::vector<score_t> cg(static_cast<size_t>(big_rows)), ch(static_cast<size_t>(big_rows));
  cpu_o.GetGradients(big_scores.data(), cg.data(), ch.data());
  CUDAVector<score_t> dg(static_cast<size_t>(big_rows)), dh(static_cast<size_t>(big_rows));
  gpu_o.GetGradients(cuda_big_scores.RawDataReadOnly(), dg.RawData(), dh.RawData());

  FeatureNeutralizer fn_c, fn_g;
  fn_c.Init(big_ds.get(), bcfg, false);
  fn_g.Init(big_ds.get(), bcfg, true);
  fn_c.ApplyCPU(big_scores.data(), cg.data(), ch.data());
  fn_g.ApplyCUDA(cuda_big_scores.RawDataReadOnly(), dg.RawData(), dh.RawData());

  std::vector<score_t> gg(static_cast<size_t>(big_rows)), gh(static_cast<size_t>(big_rows));
  CopyFromCUDADeviceToHost<score_t>(gg.data(), dg.RawDataReadOnly(), gg.size(), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<score_t>(gh.data(), dh.RawDataReadOnly(), gh.size(), __FILE__, __LINE__);
  double max_dg = 0.0, max_dh = 0.0;
  for (int32_t i = 0; i < big_rows; ++i) {
    ASSERT_TRUE(std::isfinite(cg[i]) && std::isfinite(gg[i]));
    ASSERT_TRUE(std::isfinite(ch[i]) && std::isfinite(gh[i]));
    max_dg = std::max(max_dg, std::fabs(static_cast<double>(cg[i]) - static_cast<double>(gg[i])));
    max_dh = std::max(max_dh, std::fabs(static_cast<double>(ch[i]) - static_cast<double>(gh[i])));
  }
  EXPECT_LT(max_dg, 1e-4);
  EXPECT_LT(max_dh, 1e-5);
}

TEST(CUDAEraObjectives, OrthogonalCurvatureHessianRatioAndNegativeCorrFloor) {
  // 3 eras with distinct score scales and correlations, including r_e < 0 (floored at kCurvatureFloor).
  const int32_t per_era = 120;
  const int32_t n_eras = 3;
  const int32_t n_rows = per_era * n_eras;
  auto ds = MakeSyntheticEraDataset(n_rows, 4, n_eras, true, false, 909u);
  const label_t* labels = ds->metadata().label();
  const label_t* weights = ds->metadata().weights();
  const data_size_t* eras = ds->metadata().eras();

  std::mt19937 rng(42u);
  std::normal_distribution<double> ndist(0.0, 1.0);
  std::vector<double> scores(static_cast<size_t>(n_rows));
  for (int32_t i = 0; i < n_rows; ++i) {
    const int32_t e = eras[i];
    const double y = static_cast<double>(labels[i]);
    if (e == 0) {
      // Strong positive correlation, small score spread (~0.05)
      scores[static_cast<size_t>(i)] = 0.05 * (y + 0.3 * ndist(rng));
    } else if (e == 1) {
      // Moderate positive correlation, medium score spread (~0.5)
      scores[static_cast<size_t>(i)] = 0.3 * y + 0.5 * ndist(rng);
    } else {
      // Negative correlation (r_e < 0 -> must floor at kCurvatureFloor=0.05), large spread (~2.0)
      scores[static_cast<size_t>(i)] = -2.0 * y + 0.4 * ndist(rng);
    }
  }

  Config cfg;
  cfg.objective = "era_corr";
  cfg.era_corr_eps = 1e-2;
  EraCorrObjective cpu_obj(cfg);
  CUDAEraCorrObjective gpu_obj(cfg);
  cpu_obj.Init(ds->metadata(), n_rows);
  gpu_obj.Init(ds->metadata(), n_rows);

  std::vector<score_t> cg(static_cast<size_t>(n_rows)), ch(static_cast<size_t>(n_rows));
  cpu_obj.GetGradients(scores.data(), cg.data(), ch.data());

  CUDAVector<double> d_scores;
  d_scores.InitFromHostVector(scores);
  CUDAVector<score_t> dg(static_cast<size_t>(n_rows)), dh(static_cast<size_t>(n_rows));
  gpu_obj.GetGradients(d_scores.RawDataReadOnly(), dg.RawData(), dh.RawData());
  std::vector<score_t> gg(static_cast<size_t>(n_rows)), gh(static_cast<size_t>(n_rows));
  CopyFromCUDADeviceToHost<score_t>(gg.data(), dg.RawDataReadOnly(), gg.size(), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<score_t>(gh.data(), dh.RawDataReadOnly(), gh.size(), __FILE__, __LINE__);

  // Independently compute expected per-era (h_i / w_i) = (global_norm * W_tot / (E * W_e)) * max(r_e, 0.05) / sstd_e^2.
  double w_tot = 0.0;
  std::vector<double> era_w(n_eras, 0.0), era_curv(n_eras, 0.0), era_r(n_eras, 0.0);
  for (int32_t e = 0; e < n_eras; ++e) {
    double sw = 0.0, sy = 0.0, ss = 0.0;
    for (int32_t i = 0; i < n_rows; ++i) {
      if (eras[i] != e) continue;
      const double w = static_cast<double>(weights[i]);
      sw += w;
      sy += w * static_cast<double>(labels[i]);
      ss += w * scores[static_cast<size_t>(i)];
    }
    const double ym = sy / sw;
    const double sm = ss / sw;
    double vy = 0.0, vs = 0.0, cov = 0.0;
    for (int32_t i = 0; i < n_rows; ++i) {
      if (eras[i] != e) continue;
      const double w = static_cast<double>(weights[i]);
      const double dy = static_cast<double>(labels[i]) - ym;
      const double ds_val = scores[static_cast<size_t>(i)] - sm;
      vy += w * dy * dy;
      vs += w * ds_val * ds_val;
      cov += w * ds_val * dy;
    }
    const double ystd = std::sqrt(vy / sw);
    const double sstd = std::hypot(std::sqrt(vs / sw), cfg.era_corr_eps);
    const double r_e = (cov / sw) / (ystd * sstd);
    era_w[e] = sw;
    era_r[e] = r_e;
    era_curv[e] = std::max(r_e, 0.05) / (sstd * sstd);
    w_tot += sw;
  }
  EXPECT_GT(era_r[0], 0.5);
  EXPECT_LT(era_r[2], -0.5);  // Confirm era 2 exercises negative-correlation curvature floor

  const double base_scale = w_tot / static_cast<double>(n_eras);
  double raw_mass = 0.0;
  for (int32_t e = 0; e < n_eras; ++e) raw_mass += base_scale * era_curv[e];
  const double global_norm = w_tot / raw_mass;

  double sum_ch = 0.0, sum_gh = 0.0;
  for (int32_t i = 0; i < n_rows; ++i) {
    const int32_t e = eras[i];
    const double w = static_cast<double>(weights[i]);
    const double expected_h = global_norm * (base_scale / era_w[e]) * era_curv[e] * w;
    EXPECT_NEAR(static_cast<double>(ch[i]), expected_h, 1e-4 * expected_h);
    EXPECT_NEAR(static_cast<double>(gh[i]), expected_h, 1e-4 * expected_h);
    EXPECT_NEAR(static_cast<double>(cg[i]), static_cast<double>(gg[i]),
                1e-4 * std::max(1e-6, std::fabs(static_cast<double>(cg[i]))));
    sum_ch += static_cast<double>(ch[i]);
    sum_gh += static_cast<double>(gh[i]);
  }
  EXPECT_NEAR(sum_ch, w_tot, 1e-3 * w_tot);
  EXPECT_NEAR(sum_gh, w_tot, 1e-3 * w_tot);

  // Constant large offset initial scores across eras at min era_corr_eps=1e-12 must stay bit-aligned CPU vs CUDA.
  const int32_t off_n = 196;
  auto off_ds = MakeSyntheticEraDataset(off_n, 4, 2, false, false, 1234u);
  std::vector<double> off_scores(static_cast<size_t>(off_n), 0.0);
  for (int32_t i = 0; i < off_n; ++i) {
    off_scores[static_cast<size_t>(i)] = (off_ds->metadata().eras()[i] == 0) ? 1e6 : 0.0;
  }
  Config ocfg;
  ocfg.objective = "era_corr";
  ocfg.era_corr_eps = 1e-12;
  EraCorrObjective cpu_off(ocfg);
  CUDAEraCorrObjective gpu_off(ocfg);
  cpu_off.Init(off_ds->metadata(), off_n);
  gpu_off.Init(off_ds->metadata(), off_n);
  std::vector<score_t> ocg(static_cast<size_t>(off_n)), och(static_cast<size_t>(off_n));
  cpu_off.GetGradients(off_scores.data(), ocg.data(), och.data());
  CUDAVector<double> d_off_scores;
  d_off_scores.InitFromHostVector(off_scores);
  CUDAVector<score_t> odg(static_cast<size_t>(off_n)), odh(static_cast<size_t>(off_n));
  gpu_off.GetGradients(d_off_scores.RawDataReadOnly(), odg.RawData(), odh.RawData());
  std::vector<score_t> ogg(static_cast<size_t>(off_n)), ogh(static_cast<size_t>(off_n));
  CopyFromCUDADeviceToHost<score_t>(ogg.data(), odg.RawDataReadOnly(), ogg.size(), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<score_t>(ogh.data(), odh.RawDataReadOnly(), ogh.size(), __FILE__, __LINE__);
  for (int32_t i = 0; i < off_n; ++i) {
    EXPECT_NEAR(static_cast<double>(och[i]), 1.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(ogh[i]), 1.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(ocg[i]), static_cast<double>(ogg[i]), 1e-15);
  }

  // Metric translation invariance: 1e6 + 2^-21 * sign(y) and 5e-13 * sign(y) must both report exact r = 1.0,
  // while constant 1e6 must report exact r = 0.0 on both CPU and CUDA.
  Config mcfg;
  EraCorrMetric cpu_m(mcfg);
  CUDAEraCorrMetric gpu_m(mcfg);
  cpu_m.Init(off_ds->metadata(), off_n);
  gpu_m.Init(off_ds->metadata(), off_n);
  for (const auto& tc : std::vector<std::pair<double, double>>{{1e6, 0.0}, {1e6, std::ldexp(1.0, -21)}, {0.0, 5e-13}}) {
    std::vector<double> ms(static_cast<size_t>(off_n));
    for (int32_t i = 0; i < off_n; ++i) {
      ms[static_cast<size_t>(i)] = tc.first + tc.second * static_cast<double>(off_ds->metadata().label()[i]);
    }
    CUDAVector<double> d_ms;
    d_ms.InitFromHostVector(ms);
    const double cm = cpu_m.Eval(ms.data(), nullptr)[0];
    const double gm = gpu_m.Eval(d_ms.RawDataReadOnly(), nullptr)[0];
    const double expected_r = (tc.second == 0.0) ? 0.0 : 1.0;
    EXPECT_NEAR(cm, expected_r, 1e-6);
    EXPECT_NEAR(gm, expected_r, 1e-6);
  }
}

// The CUDA era metric copies all scores to the host only for objectives with a host-only output transform, and then
// calls ConvertOutput for every row. HOST_ONLY = true is the control: it takes that path.
template <bool HOST_ONLY>
class ConvertOutputProbe : public CUDAEraCorrObjective {
 public:
  using CUDAEraCorrObjective::CUDAEraCorrObjective;
  void ConvertOutput(const double* input, double* output) const override {
    ++num_calls;
    output[0] = input[0];
  }
  OutputTransform DescribeOutputTransform() const override {
    return HOST_ONLY ? OutputTransform{OutputTransformKind::kHostOnly, 1.0}
                     : CUDAEraCorrObjective::DescribeOutputTransform();
  }
  mutable int64_t num_calls = 0;
};

TEST(CUDAEraObjectives, MetricOfEraObjectiveStaysOnDevice) {
  const int32_t n = 4000;
  auto ds = MakeSyntheticEraDataset(n, 3, 5, true, false, 7);
  Config cfg;
  cfg.objective = "era_corr";
  ConvertOutputProbe<false> objective(cfg);
  ConvertOutputProbe<true> host_only(cfg);
  objective.Init(ds->metadata(), n);
  host_only.Init(ds->metadata(), n);
  CUDAEraCorrMetric metric(cfg);
  metric.Init(ds->metadata(), n);
  std::vector<double> scores(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) {
    scores[static_cast<size_t>(i)] = std::sin(0.37 * i) + 0.2 * static_cast<double>(ds->metadata().label()[i]);
  }
  CUDAVector<double> device_scores;
  device_scores.InitFromHostVector(scores);

  const double raw = metric.Eval(device_scores.RawDataReadOnly(), nullptr)[0];
  EXPECT_EQ(metric.Eval(device_scores.RawDataReadOnly(), &objective)[0], raw);
  EXPECT_EQ(objective.num_calls, 0);
  EXPECT_NEAR(metric.Eval(device_scores.RawDataReadOnly(), &host_only)[0], raw, 1e-12);
  EXPECT_GT(host_only.num_calls, 0);
}

TEST(CUDAEraObjectives, SingleTargetManyErasGPUCombineParityAndDeterminism) {
  // Exercises num_eras > kCombineBlockSize (600 > 256) so EraComputeGradParamsKernel runs multiple stride passes.
  const int32_t n_eras = 600;
  const int32_t n_rows = n_eras * 8;
  for (bool with_weights : {false, true}) {
    auto ds = MakeSyntheticEraDataset(n_rows, 4, n_eras, with_weights, true, 2026u + (with_weights ? 1u : 0u));
    std::mt19937 rng(404u);
    std::normal_distribution<double> ndist(0.0, 1.0);
    std::vector<double> scores(static_cast<size_t>(n_rows));
    for (int32_t i = 0; i < n_rows; ++i) {
      const int32_t e = ds->metadata().eras()[i];
      // Era 0 constant scores (zero prediction variance), era 1 large offset, others varied correlation.
      if (e == 0) {
        scores[static_cast<size_t>(i)] = 5.0;
      } else if (e == 1) {
        scores[static_cast<size_t>(i)] = 1e5 + 0.5 * static_cast<double>(ds->metadata().label()[i]);
      } else {
        const double sign = (e % 3 == 0) ? -0.4 : 0.6;
        scores[static_cast<size_t>(i)] = sign * static_cast<double>(ds->metadata().label()[i]) + ndist(rng);
      }
    }
    CUDAVector<double> d_scores;
    d_scores.InitFromHostVector(scores);

    for (const char* obj_name : {"era_corr", "era_sharpe"}) {
      Config cfg;
      cfg.objective = obj_name;
      std::unique_ptr<EraObjective> cpu_obj(
          std::string(obj_name) == "era_sharpe"
              ? static_cast<EraObjective*>(new EraSharpeObjective(cfg))
              : static_cast<EraObjective*>(new EraCorrObjective(cfg)));
      std::unique_ptr<CUDAEraObjective> gpu_obj(
          std::string(obj_name) == "era_sharpe"
              ? static_cast<CUDAEraObjective*>(new CUDAEraSharpeObjective(cfg))
              : static_cast<CUDAEraObjective*>(new CUDAEraCorrObjective(cfg)));
      cpu_obj->Init(ds->metadata(), n_rows);
      gpu_obj->Init(ds->metadata(), n_rows);

      std::vector<score_t> cg(static_cast<size_t>(n_rows)), ch(static_cast<size_t>(n_rows));
      cpu_obj->GetGradients(scores.data(), cg.data(), ch.data());

      CUDAVector<score_t> dg1(static_cast<size_t>(n_rows)), dh1(static_cast<size_t>(n_rows));
      CUDAVector<score_t> dg2(static_cast<size_t>(n_rows)), dh2(static_cast<size_t>(n_rows));
      gpu_obj->GetGradients(d_scores.RawDataReadOnly(), dg1.RawData(), dh1.RawData());
      gpu_obj->GetGradients(d_scores.RawDataReadOnly(), dg2.RawData(), dh2.RawData());

      std::vector<score_t> gg1(static_cast<size_t>(n_rows)), gh1(static_cast<size_t>(n_rows));
      std::vector<score_t> gg2(static_cast<size_t>(n_rows)), gh2(static_cast<size_t>(n_rows));
      CopyFromCUDADeviceToHost<score_t>(gg1.data(), dg1.RawDataReadOnly(), gg1.size(), __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<score_t>(gh1.data(), dh1.RawDataReadOnly(), gh1.size(), __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<score_t>(gg2.data(), dg2.RawDataReadOnly(), gg2.size(), __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<score_t>(gh2.data(), dh2.RawDataReadOnly(), gh2.size(), __FILE__, __LINE__);

      double max_dg = 0.0, max_dh = 0.0;
      for (int32_t i = 0; i < n_rows; ++i) {
        ASSERT_EQ(gg1[i], gg2[i]);
        ASSERT_EQ(gh1[i], gh2[i]);
        ASSERT_TRUE(std::isfinite(gg1[i]) && std::isfinite(gh1[i]));
        max_dg = std::max(max_dg, std::fabs(static_cast<double>(cg[i]) - static_cast<double>(gg1[i])));
        max_dh = std::max(max_dh, std::fabs(static_cast<double>(ch[i]) - static_cast<double>(gh1[i])));
      }
      EXPECT_LT(max_dg, 1e-4) << "obj=" << obj_name << " with_weights=" << with_weights;
      EXPECT_LT(max_dh, 1e-4) << "obj=" << obj_name << " with_weights=" << with_weights;
    }
  }
}

TEST(CUDAEraObjectives, MultiTargetPackedGPUCombineParityAndDeterminism) {
  // Multi-target (K=8, 320 eras > 256) with missing labels, 1-row era, constant-label era,
  // zero-variance predictions, weighted/unweighted rows, and an untrainable target.
  const int32_t n_eras = 320;
  const int32_t n_rows = n_eras * 6;
  const int K = 8;
  for (bool with_weights : {false, true}) {
    auto ds = MakeSyntheticEraDataset(n_rows, 4, n_eras, with_weights, false, 505u + (with_weights ? 1u : 0u));
    std::mt19937 rng(707u);
    std::normal_distribution<double> ndist(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // Override eras to include a 1-row era (last era) and build column-major [K, n_rows] labels with NaNs.
    std::vector<int32_t> eras(static_cast<size_t>(n_rows));
    for (int32_t i = 0; i < n_rows; ++i) {
      eras[static_cast<size_t>(i)] = (i == 0) ? (n_eras - 1) : (i % (n_eras - 1));
    }
    ds->SetIntField("era", eras.data(), n_rows);

    std::vector<label_t> labels(static_cast<size_t>(K) * static_cast<size_t>(n_rows), 0.0f);
    std::vector<double> scores(static_cast<size_t>(K) * static_cast<size_t>(n_rows), 0.0);
    for (int k = 0; k < K; ++k) {
      for (int32_t i = 0; i < n_rows; ++i) {
        const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(n_rows) + static_cast<size_t>(i);
        const int32_t e = eras[static_cast<size_t>(i)];
        if (k == K - 1) {
          // Untrainable target: all NaN labels.
          labels[idx] = std::numeric_limits<label_t>::quiet_NaN();
        } else if (e == n_eras - 2) {
          // Constant label era.
          labels[idx] = 3.0f;
        } else if (k > 0 && u01(rng) < 0.25) {
          labels[idx] = std::numeric_limits<label_t>::quiet_NaN();
        } else {
          labels[idx] = static_cast<label_t>(ndist(rng));
        }
        scores[idx] = (e == 0) ? 4.0 : (0.3 * static_cast<double>(std::isfinite(labels[idx]) ? labels[idx] : 0.0f) + ndist(rng));
      }
    }
    ds->SetFloatField("label", labels.data(), static_cast<int>(labels.size()));
    CUDAVector<double> d_scores;
    d_scores.InitFromHostVector(scores);

    for (const char* obj_name : {"era_corr", "era_sharpe"}) {
      Config cfg;
      cfg.objective = obj_name;
      cfg.num_class = K;
      std::unique_ptr<EraObjective> cpu_obj(
          std::string(obj_name) == "era_sharpe"
              ? static_cast<EraObjective*>(new EraSharpeObjective(cfg))
              : static_cast<EraObjective*>(new EraCorrObjective(cfg)));
      std::unique_ptr<CUDAEraObjective> gpu_obj(
          std::string(obj_name) == "era_sharpe"
              ? static_cast<CUDAEraObjective*>(new CUDAEraSharpeObjective(cfg))
              : static_cast<CUDAEraObjective*>(new CUDAEraCorrObjective(cfg)));
      cpu_obj->Init(ds->metadata(), n_rows);
      gpu_obj->Init(ds->metadata(), n_rows);

      const size_t total = static_cast<size_t>(K) * static_cast<size_t>(n_rows);
      std::vector<score_t> cg(total, 0.0f), ch(total, 0.0f);
      cpu_obj->GetGradients(scores.data(), cg.data(), ch.data());

      CUDAVector<score_t> dg1(total), dh1(total), dg2(total), dh2(total);
      gpu_obj->GetGradients(d_scores.RawDataReadOnly(), dg1.RawData(), dh1.RawData());
      gpu_obj->GetGradients(d_scores.RawDataReadOnly(), dg2.RawData(), dh2.RawData());

      std::vector<score_t> gg1(total), gh1(total), gg2(total), gh2(total);
      CopyFromCUDADeviceToHost<score_t>(gg1.data(), dg1.RawDataReadOnly(), total, __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<score_t>(gh1.data(), dh1.RawDataReadOnly(), total, __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<score_t>(gg2.data(), dg2.RawDataReadOnly(), total, __FILE__, __LINE__);
      CopyFromCUDADeviceToHost<score_t>(gh2.data(), dh2.RawDataReadOnly(), total, __FILE__, __LINE__);

      double max_dg = 0.0, max_dh = 0.0;
      for (size_t idx = 0; idx < total; ++idx) {
        ASSERT_EQ(gg1[idx], gg2[idx]);
        ASSERT_EQ(gh1[idx], gh2[idx]);
        ASSERT_TRUE(std::isfinite(gg1[idx]) && std::isfinite(gh1[idx]));
        max_dg = std::max(max_dg, std::fabs(static_cast<double>(cg[idx]) - static_cast<double>(gg1[idx])));
        max_dh = std::max(max_dh, std::fabs(static_cast<double>(ch[idx]) - static_cast<double>(gh1[idx])));
      }
      // Untrainable target (k = K - 1) must emit exact zeros.
      for (int32_t i = 0; i < n_rows; ++i) {
        const size_t idx = static_cast<size_t>(K - 1) * static_cast<size_t>(n_rows) + static_cast<size_t>(i);
        EXPECT_FLOAT_EQ(gg1[idx], 0.0f);
        EXPECT_FLOAT_EQ(gh1[idx], 0.0f);
      }
      EXPECT_LT(max_dg, 1e-4) << "obj=" << obj_name << " with_weights=" << with_weights;
      EXPECT_LT(max_dh, 1e-4) << "obj=" << obj_name << " with_weights=" << with_weights;
    }
  }
}

TEST(CUDAEraObjectives, SharpeIdenticalEraCorrelationsRemainNonZeroAndMatchCPU) {
  // Regression for 19 identical unweighted eras where r_e == 0.8 and a naive unshifted sum
  // can round mu_r 1 ULP below r_e, amplifying dr / sharpe_eps^2 and zeroing all Sharpe weights.
  const int32_t n_eras = 19;
  const int32_t n_rows = n_eras * 2;
  auto ds = MakeSyntheticEraDataset(n_rows, 2, n_eras, false, false, 1919u);
  std::vector<int32_t> eras(static_cast<size_t>(n_rows));
  std::vector<label_t> labels(static_cast<size_t>(n_rows));
  std::vector<double> scores(static_cast<size_t>(n_rows));
  for (int32_t e = 0; e < n_eras; ++e) {
    eras[static_cast<size_t>(2 * e)] = e;
    eras[static_cast<size_t>(2 * e + 1)] = e;
    labels[static_cast<size_t>(2 * e)] = -1.0f;
    labels[static_cast<size_t>(2 * e + 1)] = 1.0f;
    scores[static_cast<size_t>(2 * e)] = -4.0;
    scores[static_cast<size_t>(2 * e + 1)] = 4.0;
  }
  ds->SetIntField("era", eras.data(), n_rows);
  ds->SetFloatField("label", labels.data(), n_rows);

  Config cfg;
  cfg.objective = "era_sharpe";
  cfg.era_corr_eps = 3.0;
  cfg.era_sharpe_eps = 1e-12;
  cfg.era_sharpe_min_weight = 0.0;

  EraSharpeObjective cpu_obj(cfg);
  CUDAEraSharpeObjective gpu_obj(cfg);
  cpu_obj.Init(ds->metadata(), n_rows);
  gpu_obj.Init(ds->metadata(), n_rows);

  std::vector<score_t> cg(static_cast<size_t>(n_rows)), ch(static_cast<size_t>(n_rows));
  cpu_obj.GetGradients(scores.data(), cg.data(), ch.data());

  CUDAVector<double> d_scores;
  d_scores.InitFromHostVector(scores);
  CUDAVector<score_t> dg(static_cast<size_t>(n_rows)), dh(static_cast<size_t>(n_rows));
  gpu_obj.GetGradients(d_scores.RawDataReadOnly(), dg.RawData(), dh.RawData());
  std::vector<score_t> gg(static_cast<size_t>(n_rows)), gh(static_cast<size_t>(n_rows));
  CopyFromCUDADeviceToHost<score_t>(gg.data(), dg.RawDataReadOnly(), gg.size(), __FILE__, __LINE__);
  CopyFromCUDADeviceToHost<score_t>(gh.data(), dh.RawDataReadOnly(), gh.size(), __FILE__, __LINE__);

  for (int32_t i = 0; i < n_rows; ++i) {
    EXPECT_NEAR(static_cast<double>(ch[i]), 1.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(gh[i]), 1.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(cg[i]), static_cast<double>(gg[i]), 1e-5);
    EXPECT_NE(gg[i], 0.0f);
  }
}

TEST(CUDAEraObjectives, MultiStrideWarpCombineOver32BlocksPerEraAndZeroWeights) {
  // 40,000 rows per era -> 40 stats blocks per era (> kWarpSize = 32), exercising multiple warp strides
  // in EraCombineMeanKernel and EraCombineVarCovKernel, with K=2 targets, explicit zero weights,
  // and one target having only 1 valid era (untrainable for era_sharpe).
  const int32_t rows_per_era = 40000;
  const int32_t n_eras = 2;
  const int32_t n_rows = rows_per_era * n_eras;
  const int K = 2;
  auto ds = MakeSyntheticEraDataset(n_rows, 2, n_eras, true, false, 4040u);

  std::mt19937 rng(4242u);
  std::normal_distribution<double> ndist(0.0, 1.0);
  std::vector<label_t> weights(static_cast<size_t>(n_rows));
  std::vector<label_t> labels(static_cast<size_t>(K) * static_cast<size_t>(n_rows));
  std::vector<double> scores(static_cast<size_t>(K) * static_cast<size_t>(n_rows));
  for (int32_t i = 0; i < n_rows; ++i) {
    weights[static_cast<size_t>(i)] = (i % 7 == 0) ? 0.0f : static_cast<label_t>(0.5 + (i % 5) * 0.25);
    const int32_t e = ds->metadata().eras()[i];
    const double y0 = ndist(rng);
    labels[static_cast<size_t>(i)] = static_cast<label_t>(y0);
    // Target 1: era 1 has constant labels -> only 1 valid era (trainable for era_corr, untrainable for era_sharpe).
    labels[static_cast<size_t>(n_rows) + static_cast<size_t>(i)] =
        (e == 1) ? 5.0f : static_cast<label_t>(ndist(rng));
    scores[static_cast<size_t>(i)] = 0.25 * y0 + ndist(rng);
    scores[static_cast<size_t>(n_rows) + static_cast<size_t>(i)] = ndist(rng);
  }
  ds->SetFloatField("weight", weights.data(), n_rows);
  ds->SetFloatField("label", labels.data(), static_cast<int>(labels.size()));
  CUDAVector<double> d_scores;
  d_scores.InitFromHostVector(scores);

  for (const char* obj_name : {"era_corr", "era_sharpe"}) {
    Config cfg;
    cfg.objective = obj_name;
    cfg.num_class = K;
    std::unique_ptr<EraObjective> cpu_obj(
        std::string(obj_name) == "era_sharpe"
            ? static_cast<EraObjective*>(new EraSharpeObjective(cfg))
            : static_cast<EraObjective*>(new EraCorrObjective(cfg)));
    std::unique_ptr<CUDAEraObjective> gpu_obj(
        std::string(obj_name) == "era_sharpe"
            ? static_cast<CUDAEraObjective*>(new CUDAEraSharpeObjective(cfg))
            : static_cast<CUDAEraObjective*>(new CUDAEraCorrObjective(cfg)));
    cpu_obj->Init(ds->metadata(), n_rows);
    gpu_obj->Init(ds->metadata(), n_rows);

    const size_t total = static_cast<size_t>(K) * static_cast<size_t>(n_rows);
    std::vector<score_t> cg(total), ch(total);
    cpu_obj->GetGradients(scores.data(), cg.data(), ch.data());

    CUDAVector<score_t> dg(total), dh(total);
    gpu_obj->GetGradients(d_scores.RawDataReadOnly(), dg.RawData(), dh.RawData());
    std::vector<score_t> gg(total), gh(total);
    CopyFromCUDADeviceToHost<score_t>(gg.data(), dg.RawDataReadOnly(), total, __FILE__, __LINE__);
    CopyFromCUDADeviceToHost<score_t>(gh.data(), dh.RawDataReadOnly(), total, __FILE__, __LINE__);

    double max_dg = 0.0, max_dh = 0.0;
    for (size_t idx = 0; idx < total; ++idx) {
      ASSERT_TRUE(std::isfinite(gg[idx]) && std::isfinite(gh[idx]));
      const int32_t row = static_cast<int32_t>(idx % static_cast<size_t>(n_rows));
      if (weights[static_cast<size_t>(row)] == 0.0f) {
        EXPECT_FLOAT_EQ(gg[idx], 0.0f);
        EXPECT_FLOAT_EQ(gh[idx], 0.0f);
      }
      max_dg = std::max(max_dg, std::fabs(static_cast<double>(cg[idx]) - static_cast<double>(gg[idx])));
      max_dh = std::max(max_dh, std::fabs(static_cast<double>(ch[idx]) - static_cast<double>(gh[idx])));
    }
    if (std::string(obj_name) == "era_sharpe") {
      for (int32_t i = 0; i < n_rows; ++i) {
        EXPECT_FLOAT_EQ(gg[static_cast<size_t>(n_rows) + static_cast<size_t>(i)], 0.0f);
        EXPECT_FLOAT_EQ(gh[static_cast<size_t>(n_rows) + static_cast<size_t>(i)], 0.0f);
      }
    }
    EXPECT_LT(max_dg, 1e-4) << "obj=" << obj_name;
    EXPECT_LT(max_dh, 1e-4) << "obj=" << obj_name;
  }
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
