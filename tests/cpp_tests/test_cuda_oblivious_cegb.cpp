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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../src/treelearner/oblivious_cegb.hpp"

namespace Falcata {
namespace {

std::unique_ptr<Dataset> BuildObliviousPenaltyDataset(const std::vector<double>& features,
                                                      const std::vector<label_t>& labels,
                                                      int num_rows,
                                                      int num_cols,
                                                      const std::vector<int>& cat_cols,
                                                      const std::string& device_type) {
  std::string cat_str;
  for (size_t i = 0; i < cat_cols.size(); ++i) {
    if (i > 0) cat_str += ",";
    cat_str += std::to_string(cat_cols[i]);
  }
  std::unordered_map<std::string, std::string> params = {
      {"max_bin", "63"},
      {"min_data_in_bin", "1"},
      {"device_type", device_type},
      {"num_threads", "4"},
      {"verbosity", "-1"},
  };
  if (!cat_str.empty()) {
    params["categorical_feature"] = cat_str;
  }
  Config cfg;
  ParameterAlias::KeyAliasTransform(&params);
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
#ifdef USE_CUDA
  if (device_type == std::string("cuda")) {
    const_cast<Metadata&>(ds->metadata()).CreateCUDAMetadata(0);
  }
#endif
  return ds;
}

TEST(ObliviousCEGBMath, FirstUseAndPerObjectBitsetTracking) {
  const int n_rows = 100;
  const int n_cols = 3;
  std::vector<double> feats(static_cast<size_t>(n_rows) * n_cols, 0.0);
  std::vector<label_t> labels(static_cast<size_t>(n_rows), 0.0f);
  for (int i = 0; i < n_rows; ++i) {
    feats[static_cast<size_t>(i) * n_cols + 0] = static_cast<double>(i);
    feats[static_cast<size_t>(i) * n_cols + 1] = static_cast<double>(i % 7);
    feats[static_cast<size_t>(i) * n_cols + 2] = static_cast<double>(i % 13);
    labels[static_cast<size_t>(i)] = static_cast<label_t>(i % 2);
  }
  auto ds = BuildObliviousPenaltyDataset(feats, labels, n_rows, n_cols, {}, "cpu");

  std::unordered_map<std::string, std::string> params = {
      {"penalties_coefficient", "2.0"},
      {"first_feature_use_penalties", "10.0,0.0,5.0"},
      {"per_object_feature_penalties", "0.0,0.5,1.0"},
      {"cegb_penalty_split", "0.1"},
      {"verbosity", "-1"},
  };
  Config cfg;
  ParameterAlias::KeyAliasTransform(&params);
  cfg.Set(params);

  ObliviousCEGBState state;
  state.Configure(&cfg, ds.get(), /*preserve_history=*/false);
  ASSERT_TRUE(state.IsActive());
  ASSERT_TRUE(state.HasLazy());

  // Bag 1: rows [0..39] (40 rows).
  std::vector<data_size_t> bag1(40);
  for (int i = 0; i < 40; ++i) bag1[static_cast<size_t>(i)] = i;
  state.BeginTree(bag1.data(), 40);
  // split_pen = 0.1 * 40 = 4.0; tradeoff = 2.0
  // f0: 2 * (4 + 10) = 28; f1: 2 * (4 + 0.5*40) = 48; f2: 2 * (4 + 5 + 1.0*40) = 98
  EXPECT_NEAR(state.PenaltyForFeature(0), 28.0, 1e-12);
  EXPECT_NEAR(state.PenaltyForFeature(1), 48.0, 1e-12);
  EXPECT_NEAR(state.PenaltyForFeature(2), 98.0, 1e-12);

  // Use f0 and f2 in tree 1 -> subsequent levels in tree 1 only pay split_pen.
  state.OnSplitSelected(0, bag1.data(), 40);
  state.OnSplitSelected(2, bag1.data(), 40);
  EXPECT_NEAR(state.PenaltyForFeature(0), 8.0, 1e-12);
  EXPECT_NEAR(state.PenaltyForFeature(2), 8.0, 1e-12);

  // Bag 2: rows [20..69] (50 rows: 20 overlap with bag1, 30 fresh rows).
  std::vector<data_size_t> bag2(50);
  for (int i = 0; i < 50; ++i) bag2[static_cast<size_t>(i)] = 20 + i;
  state.BeginTree(bag2.data(), 50);
  // split_pen = 0.1 * 50 = 5.0; tradeoff = 2.0
  // f0 already globally used -> 2 * 5 = 10
  // f1 never used -> 2 * (5 + 0.5*50) = 60
  // f2 already globally used, 30 fresh rows in bag2 -> 2 * (5 + 1.0*30) = 70
  EXPECT_NEAR(state.PenaltyForFeature(0), 10.0, 1e-12);
  EXPECT_NEAR(state.PenaltyForFeature(1), 60.0, 1e-12);
  EXPECT_NEAR(state.PenaltyForFeature(2), 70.0, 1e-12);

  // Configure with preserve_history=true keeps used_globally_ and lazy_row_used_.
  state.Configure(&cfg, ds.get(), /*preserve_history=*/true);
  state.BeginTree(bag2.data(), 50);
  EXPECT_NEAR(state.PenaltyForFeature(0), 10.0, 1e-12);
  EXPECT_NEAR(state.PenaltyForFeature(2), 70.0, 1e-12);

  // Configure with preserve_history=false clears history.
  state.Configure(&cfg, ds.get(), /*preserve_history=*/false);
  state.BeginTree(bag2.data(), 50);
  EXPECT_NEAR(state.PenaltyForFeature(0), 30.0, 1e-12);  // 2 * (5 + 10)
  EXPECT_NEAR(state.PenaltyForFeature(2), 120.0, 1e-12);  // 2 * (5 + 5 + 50)
}

#ifdef USE_CUDA

TEST(CUDAObliviousCEGB, CpuCudaExactParityAllPenaltyModes) {
  const int n_rows = 1200;
  const int n_cols = 6;
  std::mt19937 rng(202607u);
  std::normal_distribution<double> ndist(0.0, 1.0);
  std::uniform_int_distribution<int> cdist(0, 4);

  std::vector<double> features(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols));
  std::vector<label_t> labels(static_cast<size_t>(n_rows));
  for (int i = 0; i < n_rows; ++i) {
    const double x0 = ndist(rng);
    const double x1 = ndist(rng);
    const double x2 = (i % 17 == 0) ? std::numeric_limits<double>::quiet_NaN() : ndist(rng);
    const double x3 = ndist(rng);
    const double x4 = ndist(rng);
    const double x5 = static_cast<double>(cdist(rng));
    features[static_cast<size_t>(i) * n_cols + 0] = x0;
    features[static_cast<size_t>(i) * n_cols + 1] = x1;
    features[static_cast<size_t>(i) * n_cols + 2] = x2;
    features[static_cast<size_t>(i) * n_cols + 3] = x3;
    features[static_cast<size_t>(i) * n_cols + 4] = x4;
    features[static_cast<size_t>(i) * n_cols + 5] = x5;
    labels[static_cast<size_t>(i)] = static_cast<label_t>(
        2.0 * x0 + 1.5 * x1 + 1.2 * (std::isnan(x2) ? 0.5 : x2) + 0.9 * x3 + (x5 >= 2.5 ? 1.0 : -1.0));
  }

  const std::vector<int> cats = {5};
  auto ds_cpu = BuildObliviousPenaltyDataset(features, labels, n_rows, n_cols, cats, "cpu");
  auto ds_gpu = BuildObliviousPenaltyDataset(features, labels, n_rows, n_cols, cats, "cuda");

  auto run_dev = [&](const std::string& dev, const Dataset* ds, const std::string& quant_mode) {
    std::unordered_map<std::string, std::string> params = {
        {"device_type", dev},
        {"objective", "regression"},
        {"tree_growth", "oblivious"},
        {"max_depth", "4"},
        {"min_data_in_leaf", "15"},
        {"learning_rate", "0.15"},
        {"num_iterations", "10"},
        {"categorical_feature", "5"},
        {"penalties_coefficient", "1.5"},
        {"first_feature_use_penalties", "50000.0,15.0,0.0,0.0,0.0,5.0"},
        {"per_object_feature_penalties", "0.0,0.02,0.05,0.0,0.0,0.01"},
        {"cegb_penalty_split", "0.01"},
        {"quant_mode", quant_mode},
        {"seed", "42"},
        {"num_threads", "4"},
        {"verbosity", "-1"},
    };
    Config cfg;
    ParameterAlias::KeyAliasTransform(&params);
    cfg.Set(params);
    std::unique_ptr<ObjectiveFunction> obj(ObjectiveFunction::CreateObjectiveFunction(cfg.objective, cfg));
    obj->Init(ds->metadata(), n_rows);
    std::unique_ptr<Boosting> boosting(Boosting::CreateBoosting(cfg.boosting, "", dev, 1));
    std::vector<const Metric*> metrics;
    boosting->Init(&cfg, ds, obj.get(), metrics);
    for (int it = 0; it < cfg.num_iterations; ++it) {
      boosting->TrainOneIter(nullptr, nullptr);
    }
    // Feature 0 has huge first-use penalty (50000 * 1.5 = 75000), so it must never be used.
    const std::string model_str = boosting->SaveModelToString(0, -1, 0);
    EXPECT_EQ(model_str.find("split_feature=0 "), std::string::npos);
    boosting->InitPredict(0, -1, false);
    std::vector<double> preds(static_cast<size_t>(n_rows));
    std::vector<double> row(static_cast<size_t>(n_cols));
    for (int i = 0; i < n_rows; ++i) {
      for (int f = 0; f < n_cols; ++f) row[static_cast<size_t>(f)] = features[static_cast<size_t>(i) * n_cols + f];
      double out = 0.0;
      boosting->Predict(row.data(), &out, nullptr);
      preds[static_cast<size_t>(i)] = out;
    }
    return preds;
  };

  const auto p_cpu = run_dev("cpu", ds_cpu.get(), "none");
  const auto p_gpu_none = run_dev("cuda", ds_gpu.get(), "none");
  const auto p_gpu_fp = run_dev("cuda", ds_gpu.get(), "fixedpoint");

  double max_diff = 0.0;
  for (int i = 0; i < n_rows; ++i) {
    ASSERT_TRUE(std::isfinite(p_cpu[static_cast<size_t>(i)]));
    ASSERT_TRUE(std::isfinite(p_gpu_none[static_cast<size_t>(i)]));
    ASSERT_TRUE(std::isfinite(p_gpu_fp[static_cast<size_t>(i)]));
    max_diff = std::max(max_diff, std::fabs(p_cpu[static_cast<size_t>(i)] - p_gpu_none[static_cast<size_t>(i)]));
  }
  EXPECT_LT(max_diff, 1e-6);
}

#endif  // USE_CUDA

}  // namespace
}  // namespace Falcata
