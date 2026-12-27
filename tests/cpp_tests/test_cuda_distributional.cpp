/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <gtest/gtest.h>
#include <Falcata/boosting.h>
#include <Falcata/c_api.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/dataset_loader.h>
#include <Falcata/metric.h>
#include <Falcata/objective_function.h>
#include <Falcata/prediction_early_stop.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../src/boosting/cuda/cuda_predictor.hpp"
#include "../../src/objective/distributional_math.hpp"

namespace Falcata {
namespace {

std::unique_ptr<Dataset> BuildDistDataset(const std::vector<double>& features,
                                          const std::vector<label_t>& labels,
                                          int num_rows,
                                          int num_cols,
                                          const Config& cfg) {
  DatasetLoader loader(cfg, nullptr, 1, nullptr);
  std::vector<std::vector<double>> sample_values(static_cast<size_t>(num_cols));
  std::vector<std::vector<int>> sample_indices(static_cast<size_t>(num_cols));
  std::vector<double*> val_ptrs(static_cast<size_t>(num_cols));
  std::vector<int*> idx_ptrs(static_cast<size_t>(num_cols));
  std::vector<int> sizes(static_cast<size_t>(num_cols), num_rows);
  for (int f = 0; f < num_cols; ++f) {
    sample_values[f].resize(static_cast<size_t>(num_rows));
    sample_indices[f].resize(static_cast<size_t>(num_rows));
    for (int i = 0; i < num_rows; ++i) {
      sample_values[f][i] = features[static_cast<size_t>(i) * num_cols + f];
      sample_indices[f][i] = i;
    }
    val_ptrs[f] = sample_values[f].data();
    idx_ptrs[f] = sample_indices[f].data();
  }
  std::unique_ptr<Dataset> ds(loader.ConstructFromSampleData(
      val_ptrs.data(), idx_ptrs.data(), num_cols, sizes.data(),
      static_cast<size_t>(num_rows), num_rows, num_rows));
  std::vector<double> row_buf(static_cast<size_t>(num_cols));
  for (int i = 0; i < num_rows; ++i) {
    for (int f = 0; f < num_cols; ++f) {
      row_buf[f] = features[static_cast<size_t>(i) * num_cols + f];
    }
    ds->PushOneRow(0, i, row_buf);
  }
  ds->FinishLoad();
  ds->SetFloatField("label", labels.data(), num_rows);
  return ds;
}

TEST(CUDADistributional, AllFamiliesScalarAndVectorLeafAndCUDAPredict) {
  const int n = 384;
  const int p = 5;
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> uni(-1.5, 1.5);
  std::normal_distribution<double> norm(0.0, 1.0);

  std::vector<double> X(static_cast<size_t>(n) * p);
  std::vector<label_t> y_real(static_cast<size_t>(n));
  std::vector<label_t> y_pos(static_cast<size_t>(n));
  std::vector<label_t> y_cnt(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    for (int f = 0; f < p; ++f) {
      X[static_cast<size_t>(i) * p + f] = uni(rng);
    }
    const double x0 = X[static_cast<size_t>(i) * p];
    const double x1 = X[static_cast<size_t>(i) * p + 1];
    const double sigma = 0.25 + 1.0 * std::max(0.0, x0);
    y_real[static_cast<size_t>(i)] = static_cast<label_t>(1.5 * x0 - x1 + sigma * norm(rng));
    y_pos[static_cast<size_t>(i)] = static_cast<label_t>(std::exp(0.5 + 0.4 * x0 + 0.3 * norm(rng)));
    std::poisson_distribution<int> pdist(std::exp(0.8 + 0.5 * x0));
    y_cnt[static_cast<size_t>(i)] = static_cast<label_t>(pdist(rng));
  }

  const char* families[] = {"normal", "student_t", "laplace", "lognormal", "gamma", "negbin"};
  const char* modes[] = {"scalar", "vector_leaf"};

  for (const char* fam_c : families) {
    const std::string fam(fam_c);
    const int k_out = (fam == "student_t") ? 3 : 2;
    const auto& y = (fam == "lognormal" || fam == "gamma") ? y_pos : ((fam == "negbin") ? y_cnt : y_real);
    for (const char* mode_c : modes) {
      Config cfg;
      std::unordered_map<std::string, std::string> params = {
          {"objective", "distributional"},
          {"dist_family", fam},
          {"dist_scoring_rule", "nll"},
          {"dist_natural_gradient", "true"},
          {"tree_mode", mode_c},
          {"metric", "dist_nll"},
          {"device_type", "cuda"},
          {"num_leaves", "15"},
          {"min_data_in_leaf", "10"},
          {"learning_rate", "0.1"},
          {"num_iterations", "12"},
          {"verbose", "-1"},
          {"seed", "7"},
      };
      cfg.Set(params);
      auto ds = BuildDistDataset(X, y, n, p, cfg);
      std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
      obj->Init(ds->metadata(), ds->num_data());
      std::unique_ptr<Metric> metric(Metric::CreateMetric("dist_nll", cfg));
      metric->Init(ds->metadata(), ds->num_data());
      std::vector<const Metric*> metrics = {metric.get()};
      std::unique_ptr<Boosting> bst(Boosting::CreateBoosting(cfg.boosting, "", cfg.device_type, cfg.num_gpu));
      bst->Init(&cfg, ds.get(), obj.get(), metrics);

      double first_nll = 0.0;
      double last_nll = 0.0;
      for (int it = 0; it < 12; ++it) {
        ASSERT_FALSE(bst->TrainOneIter(nullptr, nullptr));
        const auto ev = bst->GetEvalAt(0);
        ASSERT_EQ(ev.size(), 1u);
        ASSERT_TRUE(std::isfinite(ev[0]));
        if (it == 0) first_nll = ev[0];
        last_nll = ev[0];
      }
      EXPECT_LT(last_nll, first_nll);

      // Compare CUDAPredictor normal predictions against CPU PredictInRange under BOTH
      // deterministic=false (exercises device-side ConvertDistributionalKernel) and deterministic=true.
      CUDAPredictor predictor;
      Boosting::PredictRange range = bst->ResolvePredictRange(0, -1, false);
      const PredictionEarlyStopInstance no_es = CreatePredictionEarlyStopInstance("none", PredictionEarlyStopConfig());
      std::vector<double> cpu_all(static_cast<size_t>(n) * k_out, 0.0);
      for (int i = 0; i < n; ++i) {
        bst->PredictInRange(X.data() + static_cast<size_t>(i) * p,
                            cpu_all.data() + static_cast<size_t>(i) * k_out, &no_es, range);
      }
      for (bool det : {false, true}) {
        std::vector<double> gpu_out(static_cast<size_t>(n) * k_out, 0.0);
        CUDAPredictRequest req;
        req.data = X.data();
        req.data_type = C_API_DTYPE_FLOAT64;
        req.num_row = n;
        req.num_col = p;
        req.row_stride = p;
        req.col_stride = 1;
        req.on_device = false;
        req.predict_type = C_API_PREDICT_NORMAL;
        req.device_id = 0;
        req.deterministic = det;
        req.out = gpu_out.data();
        CUDAPredictStats stats;
        predictor.Predict(bst.get(), range, req, &stats);

        for (int i = 0; i < n; ++i) {
          for (int c = 0; c < k_out; ++c) {
            const double cv = cpu_all[static_cast<size_t>(i) * k_out + c];
            const double gv = gpu_out[static_cast<size_t>(i) * k_out + c];
            ASSERT_TRUE(std::isfinite(gv));
            EXPECT_NEAR(cv, gv, 1e-10) << "fam=" << fam << " mode=" << mode_c << " det=" << det;
          }
          EXPECT_GT(cpu_all[static_cast<size_t>(i) * k_out + 1], 0.0);
          if (fam == "student_t") {
            EXPECT_GT(cpu_all[static_cast<size_t>(i) * k_out + 2], 2.0);
          } else if (fam == "gamma" || fam == "negbin") {
            EXPECT_GT(cpu_all[static_cast<size_t>(i) * k_out + 0], 0.0);
          }
        }
      }
    }
  }
}

TEST(CUDADistributional, FiniteDifferenceGradientChecksAllFamilies) {
  const double eps = 1e-6;
  const struct Case {
    DistFamily fam;
    DistScoringRule rule;
    int k;
    double y;
    double f[3];
  } cases[] = {
      {DistFamily::kNormal, DistScoringRule::kNLL, 2, 1.35, {0.4, -0.25, 0.0}},
      {DistFamily::kNormal, DistScoringRule::kCRPS, 2, -0.85, {0.3, 0.15, 0.0}},
      {DistFamily::kStudentT, DistScoringRule::kNLL, 3, 2.4, {-0.2, 0.1, 0.7}},
      {DistFamily::kLaplace, DistScoringRule::kNLL, 2, -1.7, {0.2, -0.3, 0.0}},
      {DistFamily::kLaplace, DistScoringRule::kCRPS, 2, 1.15, {-0.1, 0.2, 0.0}},
      {DistFamily::kLogNormal, DistScoringRule::kNLL, 2, 2.75, {0.5, -0.4, 0.0}},
      {DistFamily::kGamma, DistScoringRule::kNLL, 2, 3.2, {0.8, 0.9, 0.0}},
      {DistFamily::kNegBin, DistScoringRule::kNLL, 2, 5.0, {1.2, 0.6, 0.0}},
  };
  for (const auto& tc : cases) {
    for (int ng = 0; ng <= 1; ++ng) {
      score_t g[3] = {0.0f, 0.0f, 0.0f};
      score_t h[3] = {0.0f, 0.0f, 0.0f};
      DistGradHess(tc.fam, tc.rule, ng == 1, tc.y, tc.f, 1.0, g, h);
      for (int c = 0; c < tc.k; ++c) {
        ASSERT_TRUE(std::isfinite(g[c]));
        ASSERT_TRUE(std::isfinite(h[c]));
        EXPECT_GT(h[c], 0.0f);
        double fp[3] = {tc.f[0], tc.f[1], tc.f[2]};
        double fm[3] = {tc.f[0], tc.f[1], tc.f[2]};
        fp[c] += eps;
        fm[c] -= eps;
        const double lp = (tc.rule == DistScoringRule::kCRPS)
                              ? DistCRPSPointwise(tc.fam, tc.y, fp)
                              : DistNLLPointwise(tc.fam, tc.y, fp);
        const double lm = (tc.rule == DistScoringRule::kCRPS)
                              ? DistCRPSPointwise(tc.fam, tc.y, fm)
                              : DistNLLPointwise(tc.fam, tc.y, fm);
        const double fd = (lp - lm) / (2.0 * eps);
        EXPECT_NEAR(static_cast<double>(g[c]), fd, 1e-4 * (1.0 + std::abs(fd)))
            << "fam=" << static_cast<int>(tc.fam) << " rule=" << static_cast<int>(tc.rule)
            << " c=" << c << " ng=" << ng;
      }
    }
  }
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
