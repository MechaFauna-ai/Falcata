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

std::unique_ptr<Dataset> MakeNesterovDataset(int num_data, int num_features, const Config& cfg,
                                             std::vector<double>* out_features,
                                             std::vector<label_t>* out_labels) {
  std::mt19937 rng(20260509);
  std::normal_distribution<double> norm_dist(0.0, 1.0);
  out_features->resize(static_cast<size_t>(num_data) * static_cast<size_t>(num_features));
  out_labels->resize(static_cast<size_t>(num_data));
  for (int i = 0; i < num_data; ++i) {
    for (int f = 0; f < num_features; ++f) {
      (*out_features)[static_cast<size_t>(i) * num_features + f] = norm_dist(rng);
    }
    const double x0 = (*out_features)[static_cast<size_t>(i) * num_features];
    const double x1 = (*out_features)[static_cast<size_t>(i) * num_features + 1];
    (*out_labels)[static_cast<size_t>(i)] = static_cast<label_t>(std::sin(x0) + 0.5 * x1 * x1 + 0.1 * norm_dist(rng));
  }

  DatasetLoader loader(cfg, nullptr, 1, nullptr);
  std::vector<std::vector<double>> sample_values(static_cast<size_t>(num_features));
  std::vector<std::vector<int>> sample_indices(static_cast<size_t>(num_features));
  std::vector<double*> val_ptrs(static_cast<size_t>(num_features));
  std::vector<int*> idx_ptrs(static_cast<size_t>(num_features));
  std::vector<int> sizes(static_cast<size_t>(num_features), num_data);
  for (int f = 0; f < num_features; ++f) {
    sample_values[f].resize(static_cast<size_t>(num_data));
    sample_indices[f].resize(static_cast<size_t>(num_data));
    for (int i = 0; i < num_data; ++i) {
      sample_values[f][i] = (*out_features)[static_cast<size_t>(i) * num_features + f];
      sample_indices[f][i] = i;
    }
    val_ptrs[f] = sample_values[f].data();
    idx_ptrs[f] = sample_indices[f].data();
  }
  std::unique_ptr<Dataset> ds(loader.ConstructFromSampleData(
      val_ptrs.data(), idx_ptrs.data(), num_features, sizes.data(),
      static_cast<size_t>(num_data), num_data, num_data));
  std::vector<double> row_buf(static_cast<size_t>(num_features));
  for (int i = 0; i < num_data; ++i) {
    for (int f = 0; f < num_features; ++f) {
      row_buf[static_cast<size_t>(f)] = (*out_features)[static_cast<size_t>(i) * num_features + f];
    }
    ds->PushOneRow(0, i, row_buf);
  }
  ds->FinishLoad();
  ds->SetFloatField("label", out_labels->data(), num_data);
  const_cast<Metadata&>(ds->metadata()).CreateCUDAMetadata(0);
  return ds;
}

TEST(CUDANesterovBoosting, CpuCudaParityAndSanitizer) {
  for (const std::string sched : {"nesterov", "constant"}) {
    std::unordered_map<std::string, std::string> base = {
        {"objective", "regression"},
        {"nesterov", "true"},
        {"nesterov_max_momentum", "0.6"},
        {"nesterov_schedule", sched},
        {"nesterov_restart", "true"},
        {"num_leaves", "15"},
        {"learning_rate", "0.05"},
        {"min_data_in_leaf", "10"},
        {"seed", "42"},
        {"verbosity", "-1"},
    };
    Config cpu_cfg;
    base["device_type"] = "cpu";
    cpu_cfg.Set(base);

    Config gpu_cfg;
    base["device_type"] = "cuda";
    base["quant_mode"] = "none";
    base["cuda_plan"] = "auto,nonquant_deterministic:on";
    gpu_cfg.Set(base);

    std::vector<double> feats_cpu, feats_gpu;
    std::vector<label_t> y_cpu, y_gpu;
    auto ds_cpu = MakeNesterovDataset(512, 6, cpu_cfg, &feats_cpu, &y_cpu);
    auto ds_gpu = MakeNesterovDataset(512, 6, gpu_cfg, &feats_gpu, &y_gpu);

    std::unique_ptr<ObjectiveFunction> obj_cpu(
        ObjectiveFunction::CreateObjectiveFunction(cpu_cfg.objective, cpu_cfg));
    std::unique_ptr<ObjectiveFunction> obj_gpu(
        ObjectiveFunction::CreateObjectiveFunction(gpu_cfg.objective, gpu_cfg));
    obj_cpu->Init(ds_cpu->metadata(), ds_cpu->num_data());
    obj_gpu->Init(ds_gpu->metadata(), ds_gpu->num_data());

    std::unique_ptr<Boosting> b_cpu(Boosting::CreateBoosting("gbdt", "", "cpu", 1));
    std::unique_ptr<Boosting> b_gpu(Boosting::CreateBoosting("gbdt", "", "cuda", 1));
    std::vector<const Metric*> metrics;
    b_cpu->Init(&cpu_cfg, ds_cpu.get(), obj_cpu.get(), metrics);
    b_gpu->Init(&gpu_cfg, ds_gpu.get(), obj_gpu.get(), metrics);

    for (int it = 0; it < 12; ++it) {
      ASSERT_FALSE(b_cpu->TrainOneIter(nullptr, nullptr));
      ASSERT_FALSE(b_gpu->TrainOneIter(nullptr, nullptr));
    }

    // Initialize prediction ranges explicitly (otherwise Predict() returns 0) and verify non-trivial parity
    b_cpu->InitPredict(0, -1, false);
    b_gpu->InitPredict(0, -1, false);
    double p_min = 1e30;
    double p_max = -1e30;
    for (int i = 0; i < 16; ++i) {
      double p_cpu = 0.0, p_gpu = 0.0;
      b_cpu->Predict(feats_cpu.data() + static_cast<size_t>(i) * 6, &p_cpu, nullptr);
      b_gpu->Predict(feats_gpu.data() + static_cast<size_t>(i) * 6, &p_gpu, nullptr);
      EXPECT_TRUE(std::isfinite(p_gpu));
      EXPECT_NEAR(p_gpu, p_cpu, 1e-5) << "sched=" << sched << " row=" << i;
      p_min = std::min(p_min, p_gpu);
      p_max = std::max(p_max, p_gpu);
    }
    EXPECT_GT(p_max - p_min, 0.2) << "Predictions must vary across rows";

    b_cpu->RollbackOneIter();
    b_gpu->RollbackOneIter();
    ASSERT_FALSE(b_cpu->TrainOneIter(nullptr, nullptr));
    ASSERT_FALSE(b_gpu->TrainOneIter(nullptr, nullptr));
    b_cpu->InitPredict(0, -1, false);
    b_gpu->InitPredict(0, -1, false);
    double p_cpu_rb = 0.0, p_gpu_rb = 0.0;
    b_cpu->Predict(feats_cpu.data(), &p_cpu_rb, nullptr);
    b_gpu->Predict(feats_gpu.data(), &p_gpu_rb, nullptr);
    EXPECT_NEAR(p_gpu_rb, p_cpu_rb, 1e-5) << "rollback parity sched=" << sched;
  }
}

}  // namespace
}  // namespace Falcata

#endif  // USE_CUDA
