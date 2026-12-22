/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <gtest/gtest.h>

#include <Falcata/boosting.h>
#include <Falcata/config.h>
#include <Falcata/dataset.h>
#include <Falcata/dataset_loader.h>
#include <Falcata/objective_function.h>
#include <Falcata/piecewise_linear_math.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace Falcata {
namespace {

TEST(PiecewiseLinearMath, CholeskyScoreAndSubBasisMatchClosedForm) {
  // Verify 2D ridge score b^T (A + Lambda)^{-1} b against explicit 2x2 closed form (CPU-only builds included).
  const int dim = 2;
  std::vector<double> stats(static_cast<size_t>(PLStrideForDim(dim)), 0.0);
  const double a00 = 50.0, a01 = 12.0, a11 = 100.0;
  const double b0 = -30.0, b1 = 20.0;
  stats[0] = 100.0;
  stats[1] = b1;
  stats[2] = a11;
  stats[3] = 100.0;
  stats[4 + PLTriIdx(dim, 0, 0)] = a00;
  stats[4 + PLTriIdx(dim, 0, 1)] = a01;
  stats[4 + PLTriIdx(dim, 1, 1)] = a11;
  stats[4 + PLTriSize(dim) + 0] = b0;
  stats[4 + PLTriSize(dim) + 1] = b1;

  const double inv_std[1] = {0.5};
  const double linear_lambda = 4.0;
  const double lambda_l2 = 1.0;
  const double sc = PLComputeLeafScore(dim, stats.data(), inv_std, linear_lambda, lambda_l2);

  const double r00 = a00 + linear_lambda * 0.25 + 1e-6 * a00;
  const double r11 = a11 + lambda_l2 + 1e-12;
  const double det = r00 * r11 - a01 * a01;
  const double expected = (r11 * b0 * b0 - 2.0 * a01 * b0 * b1 + r00 * b1 * b1) / det;
  EXPECT_NEAR(sc, expected, 1e-10);

  // Verify PLComputeSubBasisParentScore for dim=2 drops feature 0 and matches constant score.
  const double sub_sc = PLComputeSubBasisParentScore(dim, stats.data(), inv_std, linear_lambda, lambda_l2);
  EXPECT_NEAR(sub_sc, PLConstantLeafScore(b1, a11, lambda_l2), 1e-12);
}

#ifdef USE_CUDA

std::unique_ptr<Dataset> BuildPLDataset(const std::vector<double>& features,
                                        const std::vector<label_t>& labels,
                                        int num_rows,
                                        int num_cols,
                                        const std::vector<int>& cat_cols,
                                        const std::string& device_type,
                                        int max_bin = 63) {
  std::string cat_str;
  for (size_t i = 0; i < cat_cols.size(); ++i) {
    if (i > 0) cat_str += ",";
    cat_str += std::to_string(cat_cols[i]);
  }
  std::unordered_map<std::string, std::string> params = {
      {"max_bin", std::to_string(max_bin)},
      {"min_data_in_bin", "1"},
      {"linear_tree", "true"},
      {"device_type", device_type},
      {"num_threads", "4"},
      {"verbosity", "-1"},
  };
  if (!cat_str.empty()) {
    params["categorical_feature"] = cat_str;
  }
  Config cfg;
  cfg.Set(params);

  DatasetLoader loader(cfg, nullptr, 1, nullptr);
  std::vector<std::vector<double>> sample_values(static_cast<size_t>(num_cols));
  std::vector<std::vector<int>> sample_indices(static_cast<size_t>(num_cols));
  std::vector<double*> val_ptrs(static_cast<size_t>(num_cols));
  std::vector<int*> idx_ptrs(static_cast<size_t>(num_cols));
  std::vector<int> sizes(static_cast<size_t>(num_cols), num_rows);
  for (int f = 0; f < num_cols; ++f) {
    sample_values[static_cast<size_t>(f)].resize(static_cast<size_t>(num_rows));
    sample_indices[static_cast<size_t>(f)].resize(static_cast<size_t>(num_rows));
    for (int i = 0; i < num_rows; ++i) {
      sample_values[static_cast<size_t>(f)][static_cast<size_t>(i)] =
          features[static_cast<size_t>(i) * static_cast<size_t>(num_cols) + static_cast<size_t>(f)];
      sample_indices[static_cast<size_t>(f)][static_cast<size_t>(i)] = i;
    }
    val_ptrs[static_cast<size_t>(f)] = sample_values[static_cast<size_t>(f)].data();
    idx_ptrs[static_cast<size_t>(f)] = sample_indices[static_cast<size_t>(f)].data();
  }
  std::unique_ptr<Dataset> ds(loader.ConstructFromSampleData(
      val_ptrs.data(), idx_ptrs.data(), num_cols, sizes.data(),
      static_cast<size_t>(num_rows), num_rows, num_rows));
  std::vector<double> row_buf(static_cast<size_t>(num_cols));
  for (int i = 0; i < num_rows; ++i) {
    for (int f = 0; f < num_cols; ++f) {
      row_buf[static_cast<size_t>(f)] =
          features[static_cast<size_t>(i) * static_cast<size_t>(num_cols) + static_cast<size_t>(f)];
    }
    ds->PushOneRow(0, i, row_buf);
  }
  ds->FinishLoad();
  ds->SetFloatField("label", labels.data(), num_rows);
  if (device_type == std::string("cuda")) {
    const_cast<Metadata&>(ds->metadata()).CreateCUDAMetadata(0);
  }
  return ds;
}

TEST(CUDAPiecewiseLinearTree, CpuCudaParityNumericalCategoricalAndWideBins) {
  for (int cfg_idx = 0; cfg_idx < 3; ++cfg_idx) {
    const bool with_cat_and_nan = (cfg_idx == 1);
    const int max_bin = (cfg_idx == 2) ? 300 : 63;  // cfg_idx==2 exercises non-bucketed >256 bin GPU kernel
    const int n_rows = 1800;
    const int n_cols = 6;
    std::mt19937 rng(with_cat_and_nan ? 2027u : (cfg_idx == 2 ? 2028u : 2026u));
    std::normal_distribution<double> ndist(0.0, 1.0);
    std::uniform_int_distribution<int> cdist(0, 4);

    std::vector<double> features(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols));
    std::vector<label_t> labels(static_cast<size_t>(n_rows));
    for (int i = 0; i < n_rows; ++i) {
      const double x0 = ndist(rng);
      const double x1 = ndist(rng);
      const double x2 = ndist(rng);
      const double x3 = ndist(rng);
      const double x4 = ndist(rng);
      const double x5 = with_cat_and_nan
                            ? ((i % 29 == 0) ? std::numeric_limits<double>::quiet_NaN()
                                             : static_cast<double>(cdist(rng)))
                            : ndist(rng);
      features[static_cast<size_t>(i) * n_cols + 0] = x0;
      features[static_cast<size_t>(i) * n_cols + 1] = x1;
      features[static_cast<size_t>(i) * n_cols + 2] = (with_cat_and_nan && (i % 19 == 0)) ? std::numeric_limits<double>::quiet_NaN() : x2;
      features[static_cast<size_t>(i) * n_cols + 3] = x3;
      features[static_cast<size_t>(i) * n_cols + 4] = x4;
      features[static_cast<size_t>(i) * n_cols + 5] = x5;
      const double cat_eff = with_cat_and_nan ? (std::isnan(x5) ? 2.5 : ((x5 >= 2.5) ? 1.5 : -1.0)) : (0.3 * x5);
      labels[static_cast<size_t>(i)] = static_cast<label_t>(
          2.5 * x0 + 1.8 * std::fabs(x1) + 0.7 * (x2 * x3) + cat_eff + 0.1 * ndist(rng));
    }

    const std::vector<int> cats = with_cat_and_nan ? std::vector<int>{5} : std::vector<int>{};
    auto ds_cpu = BuildPLDataset(features, labels, n_rows, n_cols, cats, "cpu", max_bin);
    auto ds_gpu = BuildPLDataset(features, labels, n_rows, n_cols, cats, "cuda", max_bin);

    auto run_train = [&](const std::string& dev, const Dataset* ds) {
      std::string cat_str;
      for (size_t i = 0; i < cats.size(); ++i) {
        if (i > 0) cat_str += ",";
        cat_str += std::to_string(cats[i]);
      }
      std::unordered_map<std::string, std::string> params = {
          {"device_type", dev},
          {"objective", "regression"},
          {"linear_tree", "true"},
          {"linear_split_gain", "true"},
          {"linear_pl_max_features", "5"},
          {"linear_lambda", "0.05"},
          {"lambda_l2", "0.1"},
          {"num_leaves", "8"},
          {"min_data_in_leaf", "15"},
          {"learning_rate", "0.15"},
          {"num_iterations", "8"},
          {"max_bin", std::to_string(max_bin)},
          {"min_data_in_bin", "1"},
          {"deterministic", "true"},
          {"seed", "42"},
          {"num_threads", "4"},
          {"quant_mode", "none"},
          {"verbosity", "-1"},
      };
      if (!cat_str.empty()) {
        params["categorical_feature"] = cat_str;
      }
      Config cfg;
      cfg.Set(params);

      std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
      obj->Init(ds->metadata(), n_rows);
      std::unique_ptr<Boosting> boosting(Boosting::CreateBoosting(cfg.boosting, "", dev, 1));
      std::vector<const Metric*> metrics;
      boosting->Init(&cfg, ds, obj.get(), metrics);
      for (int it = 0; it < cfg.num_iterations; ++it) {
        boosting->TrainOneIter(nullptr, nullptr);
      }
      boosting->InitPredict(0, -1, false);
      std::vector<double> preds(static_cast<size_t>(n_rows));
      std::vector<double> row(static_cast<size_t>(n_cols));
      for (int i = 0; i < n_rows; ++i) {
        for (int f = 0; f < n_cols; ++f) {
          row[static_cast<size_t>(f)] = features[static_cast<size_t>(i) * n_cols + f];
        }
        double out = 0.0;
        boosting->Predict(row.data(), &out, nullptr);
        preds[static_cast<size_t>(i)] = out;
      }
      return preds;
    };

    const auto p_cpu = run_train("cpu", ds_cpu.get());
    const auto p_gpu = run_train("cuda", ds_gpu.get());
    double max_diff = 0.0;
    double mse_cpu = 0.0;
    for (int i = 0; i < n_rows; ++i) {
      ASSERT_TRUE(std::isfinite(p_cpu[static_cast<size_t>(i)]));
      ASSERT_TRUE(std::isfinite(p_gpu[static_cast<size_t>(i)]));
      max_diff = std::max(max_diff, std::fabs(p_cpu[static_cast<size_t>(i)] - p_gpu[static_cast<size_t>(i)]));
      const double err = p_cpu[static_cast<size_t>(i)] - static_cast<double>(labels[static_cast<size_t>(i)]);
      mse_cpu += err * err;
    }
    mse_cpu /= static_cast<double>(n_rows);
    EXPECT_LT(max_diff, 1e-4) << "with_cat_and_nan=" << with_cat_and_nan;
    EXPECT_LT(mse_cpu, 1.5) << "with_cat_and_nan=" << with_cat_and_nan;
  }
}

TEST(CUDAPiecewiseLinearTree, MultiWaveLargeDatasetCpuCudaParity) {
  // > 32,768 rows exercises multi-wave VRAM-bounded accumulation on GPU with mixed numeric/cat dims.
  const int n_rows = 36000;
  const int n_cols = 4;
  std::mt19937 rng(909u);
  std::normal_distribution<double> ndist(0.0, 1.0);
  std::uniform_int_distribution<int> cdist(0, 3);
  std::vector<double> features(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols));
  std::vector<label_t> labels(static_cast<size_t>(n_rows));
  for (int i = 0; i < n_rows; ++i) {
    const double x0 = ndist(rng);
    const double x1 = ndist(rng);
    const double x2 = ndist(rng);
    const double x3 = static_cast<double>(cdist(rng));
    features[static_cast<size_t>(i) * n_cols + 0] = x0;
    features[static_cast<size_t>(i) * n_cols + 1] = x1;
    features[static_cast<size_t>(i) * n_cols + 2] = x2;
    features[static_cast<size_t>(i) * n_cols + 3] = x3;
    labels[static_cast<size_t>(i)] = static_cast<label_t>(
        2.0 * x0 + std::fabs(x1) + 0.2 * x2 + (x3 >= 2.0 ? 0.8 : -0.8) + 0.05 * ndist(rng));
  }
  const std::vector<int> cats = {3};
  auto ds_cpu = BuildPLDataset(features, labels, n_rows, n_cols, cats, "cpu");
  auto ds_gpu = BuildPLDataset(features, labels, n_rows, n_cols, cats, "cuda");

  auto run_dev = [&](const std::string& dev, const Dataset* ds) {
    std::unordered_map<std::string, std::string> params = {
        {"device_type", dev},
        {"objective", "regression"},
        {"linear_tree", "true"},
        {"linear_split_gain", "true"},
        {"linear_pl_max_features", "4"},
        {"linear_lambda", "0.01"},
        {"num_leaves", "6"},
        {"min_data_in_leaf", "20"},
        {"learning_rate", "0.3"},
        {"num_iterations", "3"},
        {"max_bin", "63"},
        {"min_data_in_bin", "1"},
        {"categorical_feature", "3"},
        {"deterministic", "true"},
        {"quant_mode", "none"},
        {"seed", "7"},
        {"num_threads", "4"},
        {"verbosity", "-1"},
    };
    Config cfg;
    cfg.Set(params);
    std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
    obj->Init(ds->metadata(), n_rows);
    std::unique_ptr<Boosting> boosting(Boosting::CreateBoosting(cfg.boosting, "", dev, 1));
    std::vector<const Metric*> metrics;
    boosting->Init(&cfg, ds, obj.get(), metrics);
    for (int it = 0; it < cfg.num_iterations; ++it) {
      boosting->TrainOneIter(nullptr, nullptr);
    }
    boosting->InitPredict(0, -1, false);
    std::vector<double> preds(1000);
    std::vector<double> row(static_cast<size_t>(n_cols));
    for (int i = 0; i < 1000; ++i) {
      for (int f = 0; f < n_cols; ++f) row[static_cast<size_t>(f)] = features[static_cast<size_t>(i) * n_cols + f];
      double out = 0.0;
      boosting->Predict(row.data(), &out, nullptr);
      preds[static_cast<size_t>(i)] = out;
    }
    return preds;
  };

  const auto p_cpu = run_dev("cpu", ds_cpu.get());
  const auto p_gpu = run_dev("cuda", ds_gpu.get());
  double mse = 0.0;
  double max_diff = 0.0;
  for (int i = 0; i < 1000; ++i) {
    ASSERT_TRUE(std::isfinite(p_gpu[static_cast<size_t>(i)]));
    max_diff = std::max(max_diff, std::fabs(p_cpu[static_cast<size_t>(i)] - p_gpu[static_cast<size_t>(i)]));
    const double err = p_gpu[static_cast<size_t>(i)] - static_cast<double>(labels[static_cast<size_t>(i)]);
    mse += err * err;
  }
  mse /= 1000.0;
  EXPECT_LT(mse, 1.0);
  EXPECT_LT(max_diff, 1e-6);
}

#endif  // USE_CUDA

}  // namespace
}  // namespace Falcata
