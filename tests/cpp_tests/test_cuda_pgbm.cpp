/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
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

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../src/boosting/cuda/cuda_predictor.hpp"

namespace Falcata {
namespace {

std::unique_ptr<Dataset> BuildPGBMDataset(const std::vector<double>& features,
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

void MakeHeteroscedasticData(int num_rows,
                             int num_cols,
                             uint32_t seed,
                             std::vector<double>* features,
                             std::vector<label_t>* labels) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> uni(-2.0, 2.0);
  std::normal_distribution<double> norm(0.0, 1.0);
  features->resize(static_cast<size_t>(num_rows) * num_cols);
  labels->resize(static_cast<size_t>(num_rows));
  for (int i = 0; i < num_rows; ++i) {
    for (int f = 0; f < num_cols; ++f) {
      (*features)[static_cast<size_t>(i) * num_cols + f] = uni(rng);
    }
    const double x0 = (*features)[static_cast<size_t>(i) * num_cols + 0];
    const double x1 = (*features)[static_cast<size_t>(i) * num_cols + 1];
    const double sigma = 0.15 + 1.4 * std::max(0.0, x0);
    (*labels)[static_cast<size_t>(i)] = static_cast<label_t>(2.0 * x0 - x1 + sigma * norm(rng));
  }
}

TEST(CUDAPGBM, LeafWiseAndObliviousParityAndPredictCUDA) {
  const int n = 512;
  const int p = 6;
  std::vector<double> X;
  std::vector<label_t> y;
  MakeHeteroscedasticData(n, p, 42, &X, &y);

  for (const char* growth : {"leafwise", "oblivious"}) {
    for (const char* quant : {"none", "fixedpoint"}) {
      Config cfg;
      std::unordered_map<std::string, std::string> params = {
          {"objective", "regression"},
          {"device_type", "cuda"},
          {"tree_growth", growth},
          {"quant_mode", quant},
          {"pgbm_leaf_variance", "true"},
          {"pgbm_tree_correlation", "0.05"},
          {"num_leaves", "15"},
          {"max_depth", "4"},
          {"min_data_in_leaf", "10"},
          {"learning_rate", "0.1"},
          {"lambda_l2", "1.0"},
          {"num_iterations", "15"},
          {"verbose", "-1"},
          {"seed", "7"},
      };
      cfg.Set(params);
      auto ds = BuildPGBMDataset(X, y, n, p, cfg);
      std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
      obj->Init(ds->metadata(), ds->num_data());
      std::vector<const Metric*> metrics;
      std::unique_ptr<Boosting> bst(Boosting::CreateBoosting(cfg.boosting, "", cfg.device_type, cfg.num_gpu));
      bst->Init(&cfg, ds.get(), obj.get(), metrics);

      for (int it = 0; it < 15; ++it) {
        ASSERT_FALSE(bst->TrainOneIter(nullptr, nullptr));
      }
      ASSERT_TRUE(bst->HasPGBMLeafVariance(0, 15));
      EXPECT_DOUBLE_EQ(bst->PGBMInitVar(), 0.0);
      EXPECT_DOUBLE_EQ(bst->DefaultPGBMTreeCorrelation(), 0.05);

      // Compare CPU PredictPGBMRow against CUDAPredictor::PredictPGBM.
      CUDAPredictor predictor;
      Boosting::PredictRange range = bst->ResolvePredictRange(0, -1, false);
      std::vector<double> gpu_out(static_cast<size_t>(n) * 2, 0.0);
      CUDAPredictRequest req;
      req.data = X.data();
      req.data_type = C_API_DTYPE_FLOAT64;
      req.num_row = n;
      req.num_col = p;
      req.row_stride = p;
      req.col_stride = 1;
      req.on_device = false;
      req.predict_type = C_API_PREDICT_LEAF_INDEX;
      req.device_id = 0;
      req.deterministic = true;
      req.out = gpu_out.data();
      CUDAPredictStats stats;
      predictor.PredictPGBM(bst.get(), range, 0.05, bst->PGBMInitVar(), false, req, &stats);

      double low_var_sum = 0.0;
      int low_cnt = 0;
      double high_var_sum = 0.0;
      int high_cnt = 0;
      for (int i = 0; i < n; ++i) {
        double cpu_mu = 0.0;
        double cpu_var = 0.0;
        bst->PredictPGBMRow(X.data() + static_cast<size_t>(i) * p, 0, -1, 0.05, bst->PGBMInitVar(), false,
                            &cpu_mu, &cpu_var);
        ASSERT_TRUE(std::isfinite(gpu_out[static_cast<size_t>(i) * 2]));
        ASSERT_TRUE(std::isfinite(gpu_out[static_cast<size_t>(i) * 2 + 1]));
        EXPECT_GE(gpu_out[static_cast<size_t>(i) * 2 + 1], 0.0);
        EXPECT_NEAR(cpu_mu, gpu_out[static_cast<size_t>(i) * 2], 1e-12);
        EXPECT_NEAR(cpu_var, gpu_out[static_cast<size_t>(i) * 2 + 1], 1e-12);
        if (X[static_cast<size_t>(i) * p] < -0.5) {
          low_var_sum += cpu_var;
          ++low_cnt;
        } else if (X[static_cast<size_t>(i) * p] > 0.5) {
          high_var_sum += cpu_var;
          ++high_cnt;
        }
      }
      // Heteroscedastic separation: high-noise region must have strictly higher predicted variance.
      EXPECT_GT(high_var_sum / high_cnt, low_var_sum / low_cnt);

      // Binary FALB roundtrip preserves leaf_var_, pgbm_init_var_, and pgbm_tree_correlation_.
      std::string falb = bst->SaveModelToBinary(0, -1, 0, true, true, false, 1);
      std::unique_ptr<Boosting> loaded(Boosting::CreateBoosting("gbdt", nullptr, "cpu", 1));
      ASSERT_TRUE(loaded->LoadModelFromBinary(falb.data(), falb.size()));
      ASSERT_TRUE(loaded->HasPGBMLeafVariance(0, 15));
      EXPECT_NEAR(loaded->PGBMInitVar(), bst->PGBMInitVar(), 1e-12);
      EXPECT_NEAR(loaded->DefaultPGBMTreeCorrelation(), 0.05, 1e-12);
      double loaded_mu = 0.0;
      double loaded_var = 0.0;
      loaded->PredictPGBMRow(X.data(), 0, -1, 0.05, loaded->PGBMInitVar(), false, &loaded_mu, &loaded_var);
      EXPECT_NEAR(loaded_mu, gpu_out[0], 1e-12);
      EXPECT_NEAR(loaded_var, gpu_out[1], 1e-12);
    }
  }
}

TEST(CUDAPGBM, PoissonLogNormalAndBinaryDeltaMethod) {
  const int n = 320;
  const int p = 4;
  std::vector<double> X(static_cast<size_t>(n) * p);
  std::vector<label_t> y_pois(static_cast<size_t>(n));
  std::vector<label_t> y_bin(static_cast<size_t>(n));
  std::mt19937 rng(123);
  std::uniform_real_distribution<double> uni(-1.5, 1.5);
  for (int i = 0; i < n; ++i) {
    for (int f = 0; f < p; ++f) {
      X[static_cast<size_t>(i) * p + f] = uni(rng);
    }
    const double eta = 0.5 + 0.6 * X[static_cast<size_t>(i) * p];
    std::poisson_distribution<int> pdist(std::exp(eta));
    y_pois[static_cast<size_t>(i)] = static_cast<label_t>(pdist(rng));
    std::bernoulli_distribution bdist(1.0 / (1.0 + std::exp(-eta)));
    y_bin[static_cast<size_t>(i)] = static_cast<label_t>(bdist(rng) ? 1.0f : 0.0f);
  }

  for (const char* obj_name_c : {"poisson", "binary"}) {
    const std::string obj_name(obj_name_c);
    Config cfg;
    std::unordered_map<std::string, std::string> params = {
        {"objective", obj_name},
        {"device_type", "cuda"},
        {"pgbm_leaf_variance", "true"},
        {"num_leaves", "8"},
        {"min_data_in_leaf", "10"},
        {"learning_rate", "0.1"},
        {"num_iterations", "10"},
        {"verbose", "-1"},
    };
    cfg.Set(params);
    const auto& y = (obj_name == "poisson") ? y_pois : y_bin;
    auto ds = BuildPGBMDataset(X, y, n, p, cfg);
    std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
    obj->Init(ds->metadata(), ds->num_data());
    std::vector<const Metric*> metrics;
    std::unique_ptr<Boosting> bst(Boosting::CreateBoosting(cfg.boosting, "", cfg.device_type, cfg.num_gpu));
    bst->Init(&cfg, ds.get(), obj.get(), metrics);
    for (int it = 0; it < 10; ++it) {
      ASSERT_FALSE(bst->TrainOneIter(nullptr, nullptr));
    }
    EXPECT_DOUBLE_EQ(bst->PGBMInitVar(), 0.0);

    CUDAPredictor predictor;
    Boosting::PredictRange range = bst->ResolvePredictRange(0, -1, false);
    std::vector<double> gpu_out(static_cast<size_t>(n) * 2, 0.0);
    CUDAPredictRequest req;
    req.data = X.data();
    req.data_type = C_API_DTYPE_FLOAT64;
    req.num_row = n;
    req.num_col = p;
    req.row_stride = p;
    req.col_stride = 1;
    req.on_device = false;
    req.predict_type = C_API_PREDICT_LEAF_INDEX;
    req.device_id = 0;
    req.deterministic = true;
    req.out = gpu_out.data();
    CUDAPredictStats stats;
    predictor.PredictPGBM(bst.get(), range, 0.03, 0.0, false, req, &stats);

    for (int i = 0; i < n; ++i) {
      double cpu_mu = 0.0;
      double cpu_var = 0.0;
      bst->PredictPGBMRow(X.data() + static_cast<size_t>(i) * p, 0, -1, 0.03, 0.0, false, &cpu_mu, &cpu_var);
      EXPECT_NEAR(cpu_mu, gpu_out[static_cast<size_t>(i) * 2], 1e-11);
      EXPECT_NEAR(cpu_var, gpu_out[static_cast<size_t>(i) * 2 + 1], 1e-11);
      EXPECT_GE(cpu_var, 0.0);
      if (obj_name == "poisson") {
        EXPECT_GT(cpu_mu, 0.0);
      } else {
        EXPECT_GE(cpu_mu, 0.0);
        EXPECT_LE(cpu_mu, 1.0);
      }
    }
  }
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
