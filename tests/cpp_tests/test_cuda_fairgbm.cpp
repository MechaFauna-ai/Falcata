/*!
 * Copyright (c) 2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifdef USE_CUDA

#include <gtest/gtest.h>
#include <Falcata/boosting.h>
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

namespace Falcata {
namespace {

std::unique_ptr<Dataset> BuildFairDataset(const std::vector<double>& features,
                                          const std::vector<label_t>& labels,
                                          const std::vector<data_size_t>& groups,
                                          const std::vector<label_t>& weights,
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
      row_buf[static_cast<size_t>(f)] = features[static_cast<size_t>(i) * num_cols + f];
    }
    ds->PushOneRow(0, i, row_buf);
  }
  ds->FinishLoad();
  ds->SetFloatField("label", labels.data(), num_rows);
  if (cfg.device_type == std::string("cuda")) {
    const_cast<Metadata&>(ds->metadata()).CreateCUDAMetadata(0);
  }
  // Mutate constraint_group and weights AFTER CreateCUDAMetadata to exercise live incremental CUDA sync.
  ds->SetIntField("constraint_group", groups.data(), num_rows);
  if (!weights.empty()) {
    ds->SetFloatField("weight", weights.data(), num_rows);
  }
  return ds;
}

TEST(CUDAFairGBM, CpuCudaParityAndSanitizer) {
  constexpr int kRows = 1200;
  constexpr int kCols = 8;
  std::mt19937 rng(2026);
  std::normal_distribution<double> norm(0.0, 1.0);
  std::uniform_real_distribution<double> unif(0.0, 1.0);

  std::vector<double> features(static_cast<size_t>(kRows) * kCols);
  std::vector<label_t> labels(static_cast<size_t>(kRows));
  std::vector<data_size_t> groups(static_cast<size_t>(kRows));
  std::vector<label_t> weights(static_cast<size_t>(kRows));

  for (int i = 0; i < kRows; ++i) {
    const int g = i % 4;
    groups[static_cast<size_t>(i)] = g;
    weights[static_cast<size_t>(i)] = static_cast<label_t>(0.5 + 1.5 * unif(rng));
    const double g_bias = (static_cast<double>(g) - 1.5) * 0.8;
    for (int j = 0; j < kCols; ++j) {
      features[static_cast<size_t>(i) * kCols + j] = norm(rng) + (j == 0 ? g_bias : 0.0);
    }
    const double logit = 1.0 * features[static_cast<size_t>(i) * kCols + 1] -
                         0.8 * features[static_cast<size_t>(i) * kCols + 2] + 0.9 * g_bias;
    const double prob = 1.0 / (1.0 + std::exp(-logit));
    labels[static_cast<size_t>(i)] = (unif(rng) < prob) ? 1.0f : 0.0f;
  }

  for (const std::string constraint : {"equalized_odds", "demographic_parity"}) {
    for (const bool use_weights : {false, true}) {
      std::unordered_map<std::string, std::string> base_params = {
          {"objective", "fairgbm"},
          {"fairness_constraint", constraint},
          {"fairness_multiplier_lr", "0.35"},
          {"fairness_threshold", "0.5"},
          {"fairness_dual_mode", use_weights ? "soft" : "hard"},
          {"metric", "binary_logloss,fpr_diff,fnr_diff,equalized_odds_diff,demographic_parity_diff"},
          {"num_leaves", "15"},
          {"learning_rate", "0.1"},
          {"seed", "11"},
          {"verbosity", "-1"},
      };

      auto cpu_params = base_params;
      cpu_params["device_type"] = "cpu";
      Config cpu_cfg;
      cpu_cfg.Set(cpu_params);

      auto gpu_params = base_params;
      gpu_params["device_type"] = "cuda";
      gpu_params["quant_mode"] = "none";
      gpu_params["cuda_plan"] = "auto,nonquant_deterministic:on";
      Config gpu_cfg;
      gpu_cfg.Set(gpu_params);

      const std::vector<label_t> w_arg = use_weights ? weights : std::vector<label_t>{};
      auto ds_cpu = BuildFairDataset(features, labels, groups, w_arg, kRows, kCols, cpu_cfg);
      auto ds_gpu = BuildFairDataset(features, labels, groups, w_arg, kRows, kCols, gpu_cfg);

      std::unique_ptr<ObjectiveFunction> obj_cpu(ObjectiveFunction::CreateObjectiveFunction(cpu_cfg.objective, cpu_cfg));
      obj_cpu->Init(ds_cpu->metadata(), kRows);
      std::unique_ptr<ObjectiveFunction> obj_gpu(ObjectiveFunction::CreateObjectiveFunction(gpu_cfg.objective, gpu_cfg));
      obj_gpu->Init(ds_gpu->metadata(), kRows);

      std::vector<std::unique_ptr<Metric>> metrics_cpu;
      std::vector<std::unique_ptr<Metric>> metrics_gpu;
      std::vector<const Metric*> m_cpu_ptrs;
      std::vector<const Metric*> m_gpu_ptrs;
      for (const auto& m_name : cpu_cfg.metric) {
        metrics_cpu.emplace_back(Metric::CreateMetric(m_name, cpu_cfg));
        metrics_cpu.back()->Init(ds_cpu->metadata(), kRows);
        m_cpu_ptrs.push_back(metrics_cpu.back().get());
        metrics_gpu.emplace_back(Metric::CreateMetric(m_name, gpu_cfg));
        metrics_gpu.back()->Init(ds_gpu->metadata(), kRows);
        m_gpu_ptrs.push_back(metrics_gpu.back().get());
      }

      std::unique_ptr<Boosting> bst_cpu(Boosting::CreateBoosting("gbdt", nullptr, "cpu", 1));
      bst_cpu->Init(&cpu_cfg, ds_cpu.get(), obj_cpu.get(), m_cpu_ptrs);
      std::unique_ptr<Boosting> bst_gpu(Boosting::CreateBoosting("gbdt", nullptr, "cuda", 1));
      bst_gpu->Init(&gpu_cfg, ds_gpu.get(), obj_gpu.get(), m_gpu_ptrs);

      for (int it = 0; it < 10; ++it) {
        ASSERT_FALSE(bst_cpu->TrainOneIter(nullptr, nullptr));
        ASSERT_FALSE(bst_gpu->TrainOneIter(nullptr, nullptr));
      }

      const auto eval_cpu = bst_cpu->GetEvalAt(0);
      const auto eval_gpu = bst_gpu->GetEvalAt(0);
      ASSERT_EQ(eval_cpu.size(), eval_gpu.size());
      for (size_t k = 0; k < eval_cpu.size(); ++k) {
        EXPECT_NEAR(eval_cpu[k], eval_gpu[k], 1e-6);
      }

      bst_cpu->InitPredict(0, -1, false);
      bst_gpu->InitPredict(0, -1, false);
      double max_diff = 0.0;
      double min_p = 1.0;
      double max_p = 0.0;
      for (int i = 0; i < 64; ++i) {
        double p_cpu = 0.0;
        double p_gpu = 0.0;
        bst_cpu->Predict(features.data() + static_cast<size_t>(i) * kCols, &p_cpu, nullptr);
        bst_gpu->Predict(features.data() + static_cast<size_t>(i) * kCols, &p_gpu, nullptr);
        ASSERT_TRUE(std::isfinite(p_cpu));
        ASSERT_TRUE(std::isfinite(p_gpu));
        max_diff = std::max(max_diff, std::fabs(p_cpu - p_gpu));
        min_p = std::min(min_p, p_gpu);
        max_p = std::max(max_p, p_gpu);
      }
      EXPECT_GT(max_p - min_p, 1e-2);
      EXPECT_LT(max_diff, 1e-6);
    }
  }
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
