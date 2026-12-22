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

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
